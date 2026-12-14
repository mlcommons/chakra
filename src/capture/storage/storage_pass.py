# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Converter pass that turns the records of the storage capture hooks into typed storage nodes.

Use ``StoragePass`` as a pass of ``PyTorchConverter.convert``. It handles these record_function names:

- ``storage_op|...`` becomes a ``STORAGE_NODE``. ``Node.storage`` (``StorageInfo``) is filled from the typed attribute
  contract when ``storage_level`` is present.
- ``batch|...`` and the legacy ``dataloader_sync|...`` become a ``DATA_OP_NODE`` with ``DATA_OP_DATALOADER``.
- ``checkpoint|...`` becomes a ``DATA_OP_NODE`` with ``DATA_OP_CHECKPOINT``. It has no ``StorageInfo``.
- ``chakra_global_metadata|...`` is removed from the graph. Its fields go to the GlobalMetadata of the trace. The pass
  always adds ``storage_schema``, so the .et file names its format.
- A node with a ``storage_level`` attribute and any other name (for example a node from a kernel-level I/O tracer)
  becomes a ``STORAGE_NODE`` with ``StorageInfo`` from its attributes.

The contract fields are mapped one to one:

- storage_level: fs, page, block or device.
- All levels: idx and worker_id (the sample index and its worker).
- fs: fs_op, pathname, fd, offset, size_bytes and flags.
- page: page_op, inode, page_index and nr_pages.
- block: block_op, block_event, device, lba, nr_sectors and req_op_flags.
- device: no typed detail. The read stays in the attributes disk, opcode, slba and nlb.

The module also has ``bridge_thread_roots`` and ``cleanup_worker_proc_artifacts``. ``StoragePass`` does not call them.
"""

from __future__ import annotations

from typing import Dict

from chakra.schema.protobuf.et_def_pb2 import (
    DATA_OP_CHECKPOINT,
    DATA_OP_DATALOADER,
    DATA_OP_NODE,
    STORAGE_NODE,
    AttributeProto,
    Node,
)
from chakra.schema.protobuf.storage_pb2 import (
    STORAGE_LEVEL_BLOCK,
    STORAGE_LEVEL_DEVICE,
    STORAGE_LEVEL_FS,
    STORAGE_LEVEL_PAGE,
    BlockOp,
    FsOp,
    PageOp,
)

from ._patterns import decode_value

# Stamped into GlobalMetadata by apply_storage_pass. Bump on contract changes.
STORAGE_SCHEMA_VERSION = "typed-storage-v1"

_KIND_STORAGE = "storage_op"
_KIND_BATCH = "batch"
_KIND_CHECKPOINT = "checkpoint"
# The capture modules emit batch|... Only old captures have this head.
_KIND_DATALOADER_SYNC = "dataloader_sync"
_KIND_GLOBAL_METADATA = "chakra_global_metadata"
_PER_NODE_KINDS = (
    _KIND_STORAGE,
    _KIND_BATCH,
    _KIND_CHECKPOINT,
    _KIND_DATALOADER_SYNC,
)
_LIFT_KINDS = (_KIND_GLOBAL_METADATA,)
_ALL_KINDS = _PER_NODE_KINDS + _LIFT_KINDS

_LEVELS = {
    "fs": STORAGE_LEVEL_FS,
    "page": STORAGE_LEVEL_PAGE,
    "block": STORAGE_LEVEL_BLOCK,
    "device": STORAGE_LEVEL_DEVICE,
}
_FS_OPS = {
    "open": FsOp.FS_OP_OPEN,
    "close": FsOp.FS_OP_CLOSE,
    "read": FsOp.FS_OP_READ,
    "write": FsOp.FS_OP_WRITE,
    "pread": FsOp.FS_OP_PREAD,
    "pwrite": FsOp.FS_OP_PWRITE,
    "fsync": FsOp.FS_OP_FSYNC,
    "fdatasync": FsOp.FS_OP_FDATASYNC,
    "sync_file_range": FsOp.FS_OP_SYNC_FILE_RANGE,
}
_PAGE_OPS = {
    "add_to_cache": PageOp.PAGE_OP_ADD_TO_CACHE,
    "dirty": PageOp.PAGE_OP_DIRTY,
    "readahead_sync": PageOp.PAGE_OP_READAHEAD_SYNC,
    "readahead_async": PageOp.PAGE_OP_READAHEAD_ASYNC,
}
_BLOCK_OPS = {
    "read": BlockOp.BLOCK_OP_READ,
    "write": BlockOp.BLOCK_OP_WRITE,
    "flush": BlockOp.BLOCK_OP_FLUSH,
}
_BLOCK_EVENTS = {
    "queue": BlockOp.BLOCK_EVENT_QUEUE,
    "get": BlockOp.BLOCK_EVENT_GET,
    "insert": BlockOp.BLOCK_EVENT_INSERT,
    "dispatch": BlockOp.BLOCK_EVENT_DISPATCH,
    "complete": BlockOp.BLOCK_EVENT_COMPLETE,
}

_THREAD_ROOT_NAMES = (
    "[pytorch|profiler|execution_trace|thread]",
    "[pytorch|profiler|execution_graph|thread]",  # legacy
)


def _parse(name: str) -> tuple[str, dict[str, str]] | None:
    """Parse a structured record_function name. Return None when the name is not one of the known kinds."""
    if "|" not in name:
        return None
    head, _, rest = name.partition("|")
    if head not in _ALL_KINDS:
        return None
    fields: dict[str, str] = {}
    for part in rest.split("|"):
        if "=" not in part:
            return None
        k, _, v = part.partition("=")
        fields[k] = decode_value(v)
    return head, fields


def _set_attr_value(attr: AttributeProto, raw: str) -> None:
    """
    Type-coerce a string value into an AttributeProto value field.

    True/False -> bool_val
    Non-negative integers -> uint64_val
    Negative integers -> int64_val
    Anything else -> string_val (incl. URIs, op names, backend hints)
    """
    if raw in ("True", "False"):
        attr.bool_val = raw == "True"
        return
    try:
        i = int(raw)
        if i < 0:
            attr.int64_val = i
        else:
            attr.uint64_val = i
        return
    except ValueError:
        pass
    attr.string_val = raw


def _uint(fields: dict[str, str], key: str) -> int | None:
    raw = fields.get(key)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    # The field is unsigned. A negative value (for example size_bytes=-1, an unknown size) stays an attribute only.
    return value if value >= 0 else None


def _populate_storage_info(node: Node, fields: dict[str, str]) -> bool:  # noqa: C901 (one branch for each level)
    """
    Fill ``node.storage`` from the contract fields.

    Return False, and leave the node as it is, when there is no known ``storage_level``.
    """
    level = _LEVELS.get(fields.get("storage_level", ""))
    if level is None:
        return False
    node.storage.level = level
    if level == STORAGE_LEVEL_FS:
        fs = node.storage.fs
        fs.op = _FS_OPS.get(fields.get("fs_op", ""), FsOp.FS_OP_UNKNOWN)
        if "pathname" in fields:
            fs.pathname = fields["pathname"]
        for key in ("fd", "offset", "size_bytes", "flags"):
            v = _uint(fields, key)
            if v is not None:
                setattr(fs, key, v)
    elif level == STORAGE_LEVEL_PAGE:
        pg = node.storage.page
        pg.op = _PAGE_OPS.get(fields.get("page_op", ""), PageOp.PAGE_OP_UNKNOWN)
        for key in ("inode", "page_index", "nr_pages"):
            v = _uint(fields, key)
            if v is not None:
                setattr(pg, key, v)
    elif level == STORAGE_LEVEL_BLOCK:
        blk = node.storage.block
        blk.op = _BLOCK_OPS.get(fields.get("block_op", ""), BlockOp.BLOCK_OP_UNKNOWN)
        blk.queue_event = _BLOCK_EVENTS.get(fields.get("block_event", ""), BlockOp.BLOCK_EVENT_UNKNOWN)
        if "device" in fields:
            blk.device = fields["device"]
        for key in ("lba", "nr_sectors", "req_op_flags"):
            v = _uint(fields, key)
            if v is not None:
                setattr(blk, key, v)
    # STORAGE_LEVEL_DEVICE has no typed detail. The values stay in the attributes.
    return True


# The typed attribute contract keys, in canonical order. A kernel-level I/O tracer can write them as attributes of a
# host trace node. The converter copies only a fixed set of attributes, so ``contract_attr_protos`` copies these.
_CONTRACT_KEYS = (
    "storage_level",
    "idx",
    "worker_id",
    "fs_op",
    "pathname",
    "fd",
    "offset",
    "size_bytes",
    "flags",
    "page_op",
    "inode",
    "page_index",
    "nr_pages",
    "block_op",
    "block_event",
    "device",
    "lba",
    "nr_sectors",
    "req_op_flags",
    "disk",
    "opcode",
    "slba",
    "nlb",
)

# Block lifecycle timestamps: queue, get request, insert, issue and complete.
# The value 0 means that the tracer did not see this point of the lifecycle.
_BLOCK_TS_KEYS = (
    "ts_queue_ns",
    "ts_getrq_ns",
    "ts_insert_ns",
    "ts_issue_ns",
    "ts_complete_ns",
)


def contract_attr_protos(json_node) -> list[AttributeProto]:
    """
    Return an AttributeProto for each contract attribute and block timestamp that the JSON node has in its ``attrs``.

    The converter calls this for each node, so that the contract attributes reach the protobuf node.
    """
    out: list[AttributeProto] = []
    for key in _CONTRACT_KEYS + _BLOCK_TS_KEYS:
        val = json_node.attrs.get(key)
        if val is None:
            continue
        attr = AttributeProto(name=key)
        _set_attr_value(attr, str(val))
        out.append(attr)
    return out


def _attr_fields(node: Node) -> dict[str, str]:
    """Return the attributes of a node as {name: str(value)}."""
    out: dict[str, str] = {}
    for a in node.attr:
        which = a.WhichOneof("value")
        if which is None:
            continue
        out[a.name] = str(getattr(a, which))
    return out


def apply_storage_pass(node_map: Dict[int, Node]) -> dict[str, str]:
    """
    Type the storage nodes of ``node_map`` in place, and return the global metadata that the trace names.

    Change ``node_map`` in this way:

    - ``storage_op|...`` becomes a STORAGE_NODE. It gets StorageInfo when the contract fields are present. The fields
      of the name are appended as attributes.
    - ``batch|...`` and ``dataloader_sync|...`` become a DATA_OP_NODE with DATA_OP_DATALOADER. The fields are
      appended as attributes.
    - ``checkpoint|...`` becomes a DATA_OP_NODE with DATA_OP_CHECKPOINT. The fields are appended as attributes.
    - ``chakra_global_metadata|...`` is removed. Its fields are returned. The field ``worker_id`` is returned only
      when every such node has the same one.
    - A node with another name and a ``storage_level`` attribute becomes a STORAGE_NODE with StorageInfo from its
      attributes.

    Returns:
        The fields of the ``chakra_global_metadata|...`` nodes. The key ``storage_schema`` is always there, with the
        value STORAGE_SCHEMA_VERSION.
    """
    lifted_global: dict[str, str] = {"storage_schema": STORAGE_SCHEMA_VERSION}
    to_drop: list[int] = []
    global_worker_ids: list[str | None] = []

    for nid, n in node_map.items():
        parsed = _parse(n.name)
        if parsed is not None:
            kind, fields = parsed
            if kind == _KIND_GLOBAL_METADATA:
                global_worker_ids.append(fields.pop("worker_id", None))
                lifted_global.update(fields)
                to_drop.append(nid)
                continue
            if kind in (_KIND_BATCH, _KIND_DATALOADER_SYNC):
                n.type = DATA_OP_NODE
                n.data_op = DATA_OP_DATALOADER
            elif kind == _KIND_CHECKPOINT:
                n.type = DATA_OP_NODE
                n.data_op = DATA_OP_CHECKPOINT
            else:  # _KIND_STORAGE
                n.type = STORAGE_NODE
                _populate_storage_info(n, fields)
            for k, v in fields.items():
                attr = n.attr.add()
                attr.name = k
                _set_attr_value(attr, v)
            continue

        # The name is not a known kind. The node can still carry the contract as attributes.
        fields = _attr_fields(n)
        if "storage_level" in fields:
            n.type = STORAGE_NODE
            _populate_storage_info(n, fields)

    for nid in to_drop:
        del node_map[nid]

    # A merged trace has the node of main (no worker_id) and one node for each worker. Lift the
    # worker_id only when every node has the same one: the trace of one worker alone.
    if len(set(global_worker_ids)) == 1 and global_worker_ids[0] is not None:
        lifted_global["worker_id"] = global_worker_ids[0]

    return lifted_global


def bridge_thread_roots(node_map: Dict[int, Node]) -> int:
    """
    Link all thread roots of a trace to the one with the smallest id, so that the graph is one connected component.

    PyTorch creates a thread root for each OS thread. The converter adds data dependencies below each root, but not
    between roots. A trace with many threads is then many components. This adds a ``data_deps`` edge from each other
    thread root to the primary root. The primary root is the one with the smallest id, usually the main thread.

    The function adds no edge that is already there. It does nothing when there is at most one thread root.

    Returns:
        The number of edges added.
    """
    thread_roots = sorted(
        (n for n in node_map.values() if n.name in _THREAD_ROOT_NAMES),
        key=lambda n: n.id,
    )
    if len(thread_roots) <= 1:
        return 0
    primary = thread_roots[0]
    added = 0
    for tr in thread_roots[1:]:
        if primary.id in tr.data_deps:
            continue
        tr.data_deps.append(primary.id)
        added += 1
    return added


_WORKER_PROC_NAME_PREFIX = "[chakra_capture|worker_proc"


def cleanup_worker_proc_artifacts(node_map: Dict[int, Node]) -> int:
    """
    Make ``data_deps`` equal to ``ctrl_deps`` on each ``worker_proc`` node.

    The trace merge of the capture makes each DataLoader worker a child of the main process root. The converter then
    changes the dependencies in two wrong ways:

    - It chains sibling nodes in visit order. A worker root gets a data dependency on a node of the main process, for
      example the last node before it. The two nodes are in different OS processes and have no causal relation.
    - The parent in ``ctrl_deps`` does not reach ``data_deps``, so the worker root has no parent there.

    Copying ``ctrl_deps`` to ``data_deps`` removes the first problem and fixes the second.

    Returns:
        The number of ``worker_proc`` nodes whose ``data_deps`` changed.
    """
    edited = 0
    for n in node_map.values():
        if not n.name.startswith(_WORKER_PROC_NAME_PREFIX):
            continue
        desired = list(n.ctrl_deps)
        if list(n.data_deps) != desired:
            del n.data_deps[:]
            n.data_deps.extend(desired)
            edited += 1
    return edited


class StoragePass:
    """The storage pass as a ``ConverterPass`` of ``PyTorchConverter.convert``."""

    def node_attrs(self, json_node) -> list[AttributeProto]:
        return contract_attr_protos(json_node)

    def apply(self, node_map: Dict[int, Node]) -> dict[str, str]:
        return apply_storage_pass(node_map)
