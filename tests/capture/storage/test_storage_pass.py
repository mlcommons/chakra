# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for chakra.src.capture.storage.storage_pass."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    COMP_NODE,
    DATA_OP_CHECKPOINT,
    DATA_OP_DATALOADER,
    DATA_OP_NODE,
    METADATA_NODE,
    STORAGE_NODE,
    GlobalMetadata,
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
from chakra.src.capture.storage._patterns import encode
from chakra.src.capture.storage.storage_pass import (
    STORAGE_SCHEMA_VERSION,
    StoragePass,
    apply_storage_pass,
    bridge_thread_roots,
    cleanup_worker_proc_artifacts,
    contract_attr_protos,
)
from chakra.src.converter.converter_node import ConverterNode
from chakra.src.converter.pytorch_converter import PyTorchConverter
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd


def _node(id_: int, name: str, type_=COMP_NODE, **attrs) -> Node:
    """Build a Node with a name and typed attributes, as the converter builds it."""
    n = Node(id=id_, name=name, type=type_)
    for k, v in attrs.items():
        a = n.attr.add()
        a.name = k
        if isinstance(v, bool):
            a.bool_val = v
        elif isinstance(v, int):
            if v >= 0:
                a.uint64_val = v
            else:
                a.int64_val = v
        else:
            a.string_val = str(v)
    return n


def _attrs(node: Node) -> dict:
    out = {}
    for a in node.attr:
        f = a.WhichOneof("value")
        out[a.name] = getattr(a, f) if f is not None else None
    return out


def _map(*nodes: Node) -> dict[int, Node]:
    return {n.id: n for n in nodes}


# ---- name-kv path: storage_op → STORAGE_NODE + StorageInfo ----------------


def test_fs_read_marker_becomes_typed_storage_node():
    m = _map(
        _node(
            1,
            "storage_op|storage_level=fs|fs_op=read|func=read|"
            "pathname=file:///tmp/item.bin|size_bytes=4096|dataset_idx=7",
        )
    )
    apply_storage_pass(m)
    n = m[1]
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_FS
    assert n.storage.WhichOneof("detail") == "fs"
    assert n.storage.fs.op == FsOp.FS_OP_READ
    assert n.storage.fs.pathname == "file:///tmp/item.bin"
    assert n.storage.fs.size_bytes == 4096
    # The fields of the name are also appended as generic attributes.
    assert _attrs(n)["dataset_idx"] == 7


def test_fs_op_strings_map_to_enum():
    cases = {
        "open": FsOp.FS_OP_OPEN,
        "close": FsOp.FS_OP_CLOSE,
        "write": FsOp.FS_OP_WRITE,
        "pread": FsOp.FS_OP_PREAD,
        "pwrite": FsOp.FS_OP_PWRITE,
        "fsync": FsOp.FS_OP_FSYNC,
        "fdatasync": FsOp.FS_OP_FDATASYNC,
        "sync_file_range": FsOp.FS_OP_SYNC_FILE_RANGE,
        "bogus": FsOp.FS_OP_UNKNOWN,
    }
    for i, (op, want) in enumerate(cases.items(), start=1):
        n = _node(i, f"storage_op|storage_level=fs|fs_op={op}")
        apply_storage_pass({i: n})
        assert n.type == STORAGE_NODE
        assert n.storage.fs.op == want, op


def test_batch_kind_becomes_batch_node():
    m = _map(_node(1, "batch|func=ImageFolder.__getitem__|dataset_idx=42|worker_id=0"))
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op == DATA_OP_DATALOADER
    assert not m[1].HasField("storage")
    assert _attrs(m[1])["dataset_idx"] == 42


def test_dataloader_sync_head_becomes_batch_node():
    m = _map(_node(1, "dataloader_sync|batch_id=3"))
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op == DATA_OP_DATALOADER


def test_checkpoint_kind_unchanged_meaning():
    m = _map(
        _node(1, "checkpoint|uri=file:///tmp/ckpt.pt|func=torch.save|total_bytes=1048576|checkpoint_id=torch_save:5")
    )
    apply_storage_pass(m)
    assert m[1].type == DATA_OP_NODE
    assert m[1].data_op == DATA_OP_CHECKPOINT
    assert not m[1].HasField("storage")
    assert _attrs(m[1])["checkpoint_id"] == "torch_save:5"


def test_storage_op_without_level_stays_untyped_storage_node():
    # A name with the legacy key "op" and no storage_level makes a STORAGE_NODE without StorageInfo.
    m = _map(_node(1, "storage_op|op=mmap|uri=file:///tmp/x.npy"))
    apply_storage_pass(m)
    assert m[1].type == STORAGE_NODE
    assert not m[1].HasField("storage")


def test_unknown_pattern_left_alone():
    m = _map(_node(4, "aten::add"), _node(5, "ProfilerStep#3"))
    before = {nid: (n.name, n.type) for nid, n in m.items()}
    apply_storage_pass(m)
    after = {nid: (n.name, n.type) for nid, n in m.items()}
    assert before == after
    assert not m[4].HasField("storage")


def test_pass_preserves_node_id_for_dep_references():
    m = _map(
        _node(10, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x"),
        Node(id=11, name="follow", type=COMP_NODE, ctrl_deps=[10]),
    )
    apply_storage_pass(m)
    # The node is typed, but its id stays. The dependency edge is still valid.
    assert m[10].id == 10
    assert m[11].ctrl_deps == [10]


def test_metadata_typed_input_still_promotable_when_name_matches():
    # A node with a storage_op name is typed, even when its type was METADATA_NODE before.
    m = _map(_node(20, "storage_op|storage_level=fs|fs_op=read|pathname=file:///z", type_=METADATA_NODE))
    apply_storage_pass(m)
    assert m[20].type == STORAGE_NODE


def test_negative_int_kv_uses_int64_val():
    m = _map(_node(30, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x|dataset_idx=-1"))
    apply_storage_pass(m)
    assert _attrs(m[30])["dataset_idx"] == -1


def test_string_value_with_dots_and_slashes_stays_string():
    m = _map(_node(40, "storage_op|storage_level=fs|fs_op=read|pathname=s3://bucket/key"))
    apply_storage_pass(m)
    assert _attrs(m[40])["pathname"] == "s3://bucket/key"
    assert m[40].storage.fs.pathname == "s3://bucket/key"


# ---- attribute path: a node with another name and a storage_level attribute ----


def test_bpf_block_supernode_typed_from_attrs():
    n = _node(
        9,
        "BPF_BLOCK_IO|dev=259:0|idx=42|worker_id=0|op_id=5|bytes=4096|count=1",
        event_class="block_io",
        storage_level="block",
        block_op="read",
        block_event="complete",
        device="259:0",
        bytes=4096,
        count=1,
    )
    apply_storage_pass({9: n})
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_BLOCK
    assert n.storage.block.op == BlockOp.BLOCK_OP_READ
    assert n.storage.block.queue_event == BlockOp.BLOCK_EVENT_COMPLETE
    assert n.storage.block.device == "259:0"


def test_bpf_page_supernode_typed_from_attrs():
    n = _node(
        9,
        "BPF_MMAP_FILL|dev=259|idx=3|worker_id=0|op_id=1|bytes=8192|count=2",
        storage_level="page",
        page_op="add_to_cache",
        inode=131,
        nr_pages=2,
    )
    apply_storage_pass({9: n})
    assert n.storage.level == STORAGE_LEVEL_PAGE
    assert n.storage.page.op == PageOp.PAGE_OP_ADD_TO_CACHE
    assert n.storage.page.inode == 131
    assert n.storage.page.nr_pages == 2


def test_nvme_supernode_device_level_no_detail():
    n = _node(
        9, "BPF_NVME_IO|dev=nvme0n1|idx=-1|worker_id=-1|op_id=-1|bytes=512|count=1", storage_level="device", bytes=512
    )
    apply_storage_pass({9: n})
    assert n.type == STORAGE_NODE
    assert n.storage.level == STORAGE_LEVEL_DEVICE
    assert n.storage.WhichOneof("detail") is None


def test_contract_attrs_promote_common_and_device_fields(make_node):
    """
    The common fields (idx, worker_id) and the device fields (disk, opcode, slba, nlb) reach the protobuf attributes.

    The converter copies only a fixed set of attributes, so the contract must name these fields.
    """
    json_node = _json_node(
        make_node, storage_level="device", idx=42, worker_id=3, disk="nvme0n1", opcode=2, slba=345139872, nlb=31
    )
    promoted = {a.name: getattr(a, a.WhichOneof("value")) for a in contract_attr_protos(json_node)}
    assert promoted["idx"] == 42
    assert promoted["worker_id"] == 3
    assert promoted["disk"] == "nvme0n1"
    assert promoted["opcode"] == 2
    assert promoted["slba"] == 345139872
    assert promoted["nlb"] == 31


def test_plain_node_with_attrs_but_no_storage_level_untouched():
    n = _node(9, "aten::conv2d", tid=7, scope=0)
    apply_storage_pass({9: n})
    assert n.type == COMP_NODE
    assert not n.HasField("storage")


# ---- chakra_global_metadata lifting ----------------------------------------


def test_global_metadata_node_is_lifted_and_removed():
    m = _map(
        _node(100, "chakra_global_metadata|backend_type=nvmeof_tcp|target=127.0.0.1:4420"),
        _node(101, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x"),
    )
    lifted = apply_storage_pass(m)
    assert lifted["backend_type"] == "nvmeof_tcp"
    assert lifted["target"] == "127.0.0.1:4420"
    assert 100 not in m
    assert 101 in m
    assert m[101].type == STORAGE_NODE


def test_schema_stamp_present_even_without_metadata_node():
    lifted = apply_storage_pass({})
    assert lifted == {"storage_schema": STORAGE_SCHEMA_VERSION}


def test_per_node_attrs_do_not_carry_backend_type_or_target():
    """The capture writes backend_type and target once, in chakra_global_metadata, and not on each node."""
    m = _map(_node(300, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x|dataset_idx=0"))
    apply_storage_pass(m)
    a = _attrs(m[300])
    assert "backend_type" not in a
    assert "target" not in a
    assert a["dataset_idx"] == 0


def test_multiple_global_metadata_regions_merge():
    """With two metadata regions (the capture was enabled twice), the later value wins."""
    m = _map(
        _node(400, "chakra_global_metadata|backend_type=local_nvme"),
        _node(401, "chakra_global_metadata|backend_type=nvmeof_tcp|target=127.0.0.1:4420"),
    )
    lifted = apply_storage_pass(m)
    assert lifted["backend_type"] == "nvmeof_tcp"
    assert lifted["target"] == "127.0.0.1:4420"
    assert 400 not in m and 401 not in m


def test_global_metadata_of_main_and_two_workers_has_no_worker_id():
    m = _map(
        _node(500, "chakra_global_metadata|backend_type=local_nvme|rank=0"),
        _node(501, "chakra_global_metadata|backend_type=local_nvme|rank=0|worker_id=0"),
        _node(502, "chakra_global_metadata|backend_type=local_nvme|rank=0|worker_id=1"),
    )
    lifted = apply_storage_pass(m)
    assert "worker_id" not in lifted
    assert lifted["backend_type"] == "local_nvme"
    assert lifted["rank"] == "0"


def test_global_metadata_of_a_worker_only_trace_keeps_its_worker_id():
    m = _map(
        _node(510, "chakra_global_metadata|backend_type=local_nvme|worker_id=1"),
        _node(511, "chakra_global_metadata|rank=0|worker_id=1"),
    )
    lifted = apply_storage_pass(m)
    assert lifted["worker_id"] == "1"


def test_global_metadata_of_workers_with_different_ids_and_no_main_has_no_worker_id():
    m = _map(
        _node(520, "chakra_global_metadata|worker_id=0"),
        _node(521, "chakra_global_metadata|worker_id=1"),
    )
    assert "worker_id" not in apply_storage_pass(m)


# ---- bridge_thread_roots ----------------------------------------------------


def _thread_root(id_: int) -> Node:
    return Node(id=id_, name="[pytorch|profiler|execution_trace|thread]", type=COMP_NODE)


def test_bridge_no_op_when_no_thread_roots():
    m = _map(_node(1, "aten::empty"))
    added = bridge_thread_roots(m)
    assert added == 0
    assert list(m[1].data_deps) == []


def test_bridge_no_op_with_single_thread_root():
    m = _map(_thread_root(2), _node(3, "aten::empty"))
    added = bridge_thread_roots(m)
    assert added == 0
    assert list(m[2].data_deps) == []


def test_bridge_links_secondary_thread_root_to_primary():
    """With two thread roots, the second gets the id of the first in data_deps. The primary root has the smallest id."""
    m = _map(
        _thread_root(2),  # primary
        _thread_root(50),  # secondary
        _node(3, "aten::a"),
        _node(51, "aten::b"),
    )
    added = bridge_thread_roots(m)
    assert added == 1
    assert 2 in list(m[50].data_deps), m[50].data_deps
    assert list(m[2].data_deps) == []  # primary unchanged


def test_bridge_links_all_secondaries_when_more_than_two():
    m = _map(
        _thread_root(2),  # primary
        _thread_root(20),  # secondary
        _thread_root(40),  # tertiary
    )
    added = bridge_thread_roots(m)
    assert added == 2
    assert 2 in list(m[20].data_deps)
    assert 2 in list(m[40].data_deps)


def test_bridge_is_idempotent():
    """A second run adds no edge."""
    m = _map(
        _thread_root(2),
        _thread_root(20),
    )
    n1 = bridge_thread_roots(m)
    n2 = bridge_thread_roots(m)
    assert n1 == 1
    assert n2 == 0
    assert list(m[20].data_deps) == [2]


def test_bridge_handles_legacy_execution_graph_thread_root():
    """Older traces name the root [pytorch|profiler|execution_graph|thread]. Both names are thread roots."""
    m = _map(
        Node(id=2, name="[pytorch|profiler|execution_graph|thread]", type=COMP_NODE),
        Node(id=20, name="[pytorch|profiler|execution_trace|thread]", type=COMP_NODE),
    )
    added = bridge_thread_roots(m)
    assert added == 1
    # The primary root is id 2, the smallest. Root 20 gets the edge.
    assert list(m[20].data_deps) == [2]
    assert list(m[2].data_deps) == []


# ---- cleanup_worker_proc_artifacts ------------------------------------------


def _worker_proc(id_: int, wid: int = 0) -> Node:
    return Node(id=id_, name=f"[chakra_capture|worker_proc|wid={wid}]", type=COMP_NODE)


def test_cleanup_drops_spurious_data_dep_and_keeps_parent():
    """The cleanup removes an edge to a node of the main process and keeps the parent from ctrl_deps."""
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)  # the parent: the main thread root
    wp.data_deps.append(725)  # an edge to a node of the main process
    wp.data_deps.append(2)  # the edge to the parent
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 1
    assert list(m[726].data_deps) == [2]


def test_cleanup_adds_parent_when_data_deps_was_empty():
    """The parent edge is added to data_deps when data_deps is empty."""
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)  # the parent: the main thread root
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 1
    assert list(m[726].data_deps) == [2]


def test_cleanup_no_op_when_no_worker_proc():
    m = _map(_node(1, "aten::empty"))
    m[1].data_deps.append(42)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 0
    assert list(m[1].data_deps) == [42]


def test_cleanup_no_op_when_worker_proc_already_aligned():
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)
    wp.data_deps.append(2)
    m = _map(wp)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 0
    assert list(m[726].data_deps) == [2]


def test_cleanup_handles_multiple_workers():
    """Each worker_proc node is aligned on its own. Other nodes are not changed."""
    wp0 = _worker_proc(726, wid=0)
    wp0.ctrl_deps.append(2)
    wp0.data_deps.extend([725, 2])  # one wrong edge, one good edge
    wp1 = _worker_proc(877, wid=1)
    wp1.ctrl_deps.append(2)
    wp1.data_deps.extend([725, 876])  # two wrong edges, no parent
    other = _node(5, "aten::empty")
    other.data_deps.append(99)
    m = _map(wp0, wp1, other)
    edited = cleanup_worker_proc_artifacts(m)
    assert edited == 2
    assert list(m[726].data_deps) == [2]
    assert list(m[877].data_deps) == [2]  # the parent is added
    assert list(m[5].data_deps) == [99]  # not changed


def test_cleanup_is_idempotent():
    wp = _worker_proc(726)
    wp.ctrl_deps.append(2)
    wp.data_deps.extend([725, 2])
    m = _map(wp)
    n1 = cleanup_worker_proc_artifacts(m)
    n2 = cleanup_worker_proc_artifacts(m)
    assert n1 == 1
    assert n2 == 0
    assert list(m[726].data_deps) == [2]


# ---- the contract attributes that the converter copies ----------------------


def _json_node(make_node, **attrs) -> ConverterNode:
    """Return a host trace node, as the converter reads it, with these extra attributes."""
    data = make_node(3, "plain", 2)
    data["attrs"] += [{"name": k, "type": "string", "value": v} for k, v in attrs.items()]
    return ConverterNode("1.1.1-chakra.0.0.4", data)


def test_contract_attr_protos_passthrough(make_node):
    j = _json_node(
        make_node,
        storage_level="block",
        block_op="read",
        block_event="complete",
        device="259:0",
        unrelated="x",  # a field outside the contract must not pass
    )
    attrs = contract_attr_protos(j)
    assert [a.name for a in attrs] == ["storage_level", "block_op", "block_event", "device"]
    by_name = {a.name: a for a in attrs}
    assert by_name["storage_level"].string_val == "block"
    assert by_name["device"].string_val == "259:0"


def test_contract_attr_protos_numeric_coercion(make_node):
    j = _json_node(make_node, storage_level="page", page_op="add_to_cache", inode=131, nr_pages=2, worker_id=-1)
    by_name = {a.name: a for a in contract_attr_protos(j)}
    assert by_name["inode"].uint64_val == 131
    assert by_name["nr_pages"].uint64_val == 2
    assert by_name["worker_id"].int64_val == -1


def test_contract_attr_protos_passes_block_lifecycle_timestamps(make_node):
    stamps = {"ts_queue_ns": 100, "ts_getrq_ns": 110, "ts_insert_ns": 120, "ts_issue_ns": 130, "ts_complete_ns": 200}
    j = _json_node(make_node, storage_level="block", block_op="read", **stamps)
    by_name = {a.name: a for a in contract_attr_protos(j)}
    for key, want in stamps.items():
        assert by_name[key].uint64_val == want, key


def test_contract_attr_protos_of_a_node_without_contract_attributes_is_empty(make_node):
    assert contract_attr_protos(_json_node(make_node)) == []


def test_negative_size_bytes_is_an_attribute_and_not_a_typed_field():
    # torch.save writes size_bytes=-1 when the size is unknown. The uint64 field must stay unset.
    m = _map(_node(1, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x|size_bytes=-1"))
    apply_storage_pass(m)
    assert m[1].type == STORAGE_NODE
    assert m[1].storage.fs.size_bytes == 0
    assert _attrs(m[1])["size_bytes"] == -1


@pytest.mark.parametrize("name", ["batch|dl_kind", "storage_op|storage_level=fs|broken", "checkpoint|uri=a|"])
def test_a_name_with_a_field_that_has_no_equal_sign_is_left_alone(name):
    m = _map(_node(1, name))
    apply_storage_pass(m)
    assert m[1].type == COMP_NODE
    assert m[1].name == name
    assert not m[1].HasField("storage")


def test_true_and_false_in_a_name_become_bool_attributes():
    m = _map(_node(1, "storage_op|storage_level=fs|fs_op=fsync|sync=True|datasync=False"))
    apply_storage_pass(m)
    assert _attrs(m[1])["sync"] is True
    assert _attrs(m[1])["datasync"] is False


def test_a_typed_number_that_is_not_a_number_stays_an_attribute_and_not_a_typed_field():
    m = _map(_node(1, "storage_op|storage_level=fs|fs_op=pread|pathname=file:///x|offset=abc|size_bytes=10"))
    apply_storage_pass(m)
    assert m[1].storage.fs.offset == 0
    assert m[1].storage.fs.size_bytes == 10
    assert _attrs(m[1])["offset"] == "abc"


def test_block_numbers_from_the_attributes_are_typed():
    n = _node(
        9,
        "BPF_BLOCK_IO|dev=259:0",
        storage_level="block",
        block_op="write",
        block_event="queue",
        lba=2048,
        nr_sectors=8,
        req_op_flags=3,
    )
    apply_storage_pass({9: n})
    assert (n.storage.block.lba, n.storage.block.nr_sectors, n.storage.block.req_op_flags) == (2048, 8, 3)


def test_an_attribute_without_a_value_is_skipped_when_the_pass_reads_the_attributes():
    n = _node(9, "kernel_tracer", storage_level="fs", fs_op="read")
    n.attr.add().name = "empty"
    apply_storage_pass({9: n})
    assert n.type == STORAGE_NODE
    assert n.storage.fs.op == FsOp.FS_OP_READ


# ---- the schema slots that the pass writes ----------------------------------


def test_enum_slots_match_the_data_op_consolidation():
    assert (STORAGE_NODE, DATA_OP_NODE) == (8, 9)
    assert (DATA_OP_DATALOADER, DATA_OP_CHECKPOINT) == (1, 2)


def test_storage_and_data_op_are_one_oneof():
    n = Node(id=7, type=STORAGE_NODE)
    n.storage.level = STORAGE_LEVEL_FS
    assert n.WhichOneof("op_info") == "storage"
    n.data_op = DATA_OP_CHECKPOINT
    assert n.WhichOneof("op_info") == "data_op"
    assert not n.HasField("storage")


# ---- StoragePass ------------------------------------------------------------


def test_storage_pass_methods_call_the_functions(make_node):
    json_node = _json_node(make_node, storage_level="fs", idx=3)
    assert [a.name for a in StoragePass().node_attrs(json_node)] == ["storage_level", "idx"]
    m = _map(_node(1, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x"))
    assert StoragePass().apply(m) == {"storage_schema": STORAGE_SCHEMA_VERSION}
    assert m[1].type == STORAGE_NODE


def _convert(data: dict, tmp_path: Path, name: str, **kwargs) -> tuple[dict, dict[int, Node]]:
    """Convert a host trace and return the global metadata attributes by name and the nodes by id."""
    source = tmp_path / "host.json"
    source.write_text(json.dumps(data))
    out = tmp_path / name
    PyTorchConverter().convert(str(source), str(out), False, **kwargs)
    et = openFileRd(str(out))
    try:
        metadata = GlobalMetadata()
        assert decodeMessage(et, metadata)
        nodes = {}
        node = Node()
        while decodeMessage(et, node):
            nodes[node.id] = node
            node = Node()
    finally:
        et.close()
    return {a.name: a.string_val for a in metadata.attr}, nodes


def _storage_trace(make_trace_data, make_node) -> dict:
    return make_trace_data(
        nodes=[
            make_node(1, "[pytorch|profiler|execution_trace|process]", 1),
            make_node(2, "[pytorch|profiler|execution_trace|thread]", 1),
            make_node(3, "chakra_global_metadata|backend_type=local_nvme", 2),
            make_node(4, "storage_op|storage_level=fs|fs_op=read|pathname=file:///x|size_bytes=4096", 2),
            make_node(5, "batch|dl_kind=getitem|idx=0", 2),
        ]
    )


def _with_attrs(node: dict, **attrs) -> dict:
    node["attrs"] += [
        {"name": k, "type": "int64" if isinstance(v, int) else "string", "value": v} for k, v in attrs.items()
    ]
    return node


def test_converter_with_the_pass_writes_typed_nodes_and_global_metadata(make_trace_data, make_node, tmp_path):
    metadata, nodes = _convert(_storage_trace(make_trace_data, make_node), tmp_path, "typed.et", passes=[StoragePass()])
    assert nodes[4].type == STORAGE_NODE
    assert nodes[4].storage.fs.op == FsOp.FS_OP_READ
    assert nodes[4].storage.fs.size_bytes == 4096
    assert nodes[5].type == DATA_OP_NODE
    assert nodes[5].data_op == DATA_OP_DATALOADER
    assert 3 not in nodes
    assert metadata["storage_schema"] == STORAGE_SCHEMA_VERSION
    assert metadata["backend_type"] == "local_nvme"


def test_converter_without_the_pass_writes_no_typed_nodes(make_trace_data, make_node, tmp_path):
    metadata, nodes = _convert(_storage_trace(make_trace_data, make_node), tmp_path, "plain.et", passes=())
    assert not [n for n in nodes.values() if n.type in (STORAGE_NODE, DATA_OP_NODE)]
    assert "storage_schema" not in metadata
    assert 3 in nodes


def test_converter_types_a_node_from_its_attributes_and_keeps_worker_id(make_trace_data, make_node, tmp_path):
    data = _storage_trace(make_trace_data, make_node)
    data["nodes"].append(
        _with_attrs(make_node(6, "kernel_io", 2), storage_level="block", block_op="read", worker_id=-1)
    )
    _with_attrs(data["nodes"][4], worker_id=2)  # the plain batch node, with a worker id
    _, nodes = _convert(data, tmp_path, "typed.et", passes=[StoragePass()])
    assert nodes[6].type == STORAGE_NODE
    assert nodes[6].storage.level == STORAGE_LEVEL_BLOCK
    assert nodes[6].storage.block.op == BlockOp.BLOCK_OP_READ
    assert [a.int64_val for a in nodes[6].attr if a.name == "worker_id"] == [-1]
    assert [a.uint64_val for a in nodes[5].attr if a.name == "worker_id"] == [2]


def test_converter_does_not_fail_on_an_unknown_size(make_trace_data, make_node, tmp_path):
    data = _storage_trace(make_trace_data, make_node)
    data["nodes"][3]["name"] = "storage_op|storage_level=fs|fs_op=write|pathname=file:///x|size_bytes=-1"
    _, nodes = _convert(data, tmp_path, "unknown_size.et", passes=[StoragePass()])
    assert nodes[4].type == STORAGE_NODE
    assert [a.int64_val for a in nodes[4].attr if a.name == "size_bytes"] == [-1]


def test_a_path_with_a_pipe_and_a_percent_reaches_the_node_as_the_real_path():
    path = "/tmp/a|b%7Cc%25d.bin"
    name = encode("storage_op", storage_level="fs", fs_op="read", pathname=f"file://{path}")
    m = _map(_node(50, name))
    apply_storage_pass(m)
    assert _attrs(m[50])["pathname"] == f"file://{path}"
    assert m[50].storage.fs.pathname == f"file://{path}"
