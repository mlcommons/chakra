"""
Single-pass trace ingestion that builds the dictionaries rules read.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import logging
import operator
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast
from zlib import error as ZlibError

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import openFileRd
from google.protobuf.message import DecodeError

from .origin import GENERATED_HEADER_ATTRS, TraceOrigin, infer_origin
from .rule_config import Rule
from .rule_family import RuleFamily

# Failures that a damaged trace causes (a huge length prefix too); any other error is a linter bug
DECODE_ERRORS = (DecodeError, EOFError, ValueError, OSError, ZlibError, MemoryError, OverflowError)

if TYPE_CHECKING:
    from .parallel import ShardResult

LOG = logging.getLogger(__name__)

# Node count between progress callbacks
PROGRESS_STEP = 50_000

# Bytes read per block while counting nodes
SCAN_BLOCK = 1 << 22


def read_prefix(handle: BinaryIO) -> int | None:
    """
    Read one varint length prefix; None at a clean end of file.

    Raises EOFError when the file ends inside the prefix.
    """
    size = shift = 0
    while True:
        byte = handle.read(1)
        if not byte:
            if shift:
                raise EOFError("trace ends inside a length prefix")
            return None
        size |= (byte[0] & 0x7F) << shift
        if not byte[0] & 0x80:
            return size
        shift += 7
        if shift >= 64:
            raise ValueError("length prefix too long")


def read_message(handle: BinaryIO, message: Any) -> bool:
    """
    Read one length-prefixed message; False at the end marker or end of file.

    Raises EOFError when the file ends inside a prefix or a message, and
    ValueError when bytes follow a zero prefix, so a trace cut inside a
    message, or damaged, is reported as undecodable. A cut at a message
    boundary cannot be seen: the format holds no node count or end marker, so
    that trace reads as a shorter, complete one.
    """
    size = read_prefix(handle)
    if not size:
        if size == 0 and handle.read(1):
            raise ValueError("trace holds bytes after a zero length prefix")
        return False
    buf = handle.read(size)
    if len(buf) < size:
        raise EOFError("trace ends inside a node message")
    message.ParseFromString(buf)
    return True


def merge_nested(mine: dict, theirs: dict) -> dict:
    """Fold dictionaries of dictionaries; inner keys of the later span win."""
    for key, inner in theirs.items():
        mine.setdefault(key, {}).update(inner)
    return mine


def merge_counts(mine: Any, theirs: Any) -> Any:
    """Fold a Counter: counts add per key."""
    mine.update(theirs)
    return mine


def merge_disjoint(mine: dict, theirs: dict) -> dict:
    """Fold a dictionary keyed by node ID; a repeated key sends the scan to one pass."""
    if not mine.keys().isdisjoint(theirs):
        raise ShardConflict("a fact key repeats across shards; use mode `counter` for counts")
    mine.update(theirs)
    return mine


# How merge folds one field of a later span into the earlier one; every
# TraceIndex field declares a mode through `fact` or `own`
MERGE_MODES: dict[str, Callable[[Any, Any], Any]] = {
    "disjoint": merge_disjoint,
    "counter": merge_counts,
    "nested": merge_nested,
    "union": operator.or_,
    "extend": operator.add,
}

# Mode of the fields the first span owns, or that merge handles by hand
OWN = "own"

# Mode of the fields the builder sets before the shards merge; `adopt` keeps them
HELD = "held"


def fact(mode: str, factory: Callable[[], Any]) -> Any:
    """Declare a merged index field: its empty value and how spans fold."""
    if mode not in MERGE_MODES:
        raise ValueError(f"unknown merge mode {mode!r}; use one of {sorted(MERGE_MODES)}")
    return field(default_factory=factory, metadata={"merge": mode})


def held(**kwargs: Any) -> Any:
    """Declare an index field the builder sets itself, such as a header fact."""
    return field(metadata={"merge": HELD}, **kwargs)


def own(**kwargs: Any) -> Any:
    """Declare an index field that merge leaves to the first span."""
    return field(metadata={"merge": OWN}, **kwargs)


class ShardConflict(Exception):
    """Shards of one trace cannot merge into the index of a single pass."""


@dataclass
class TraceIndex:
    """Compact per-node facts, one dictionary per fact, keyed by node ID."""

    path: Path = held(default_factory=Path)
    expected_nodes: int | None = held(default=None)  # prescan count; None if unscannable
    header: dict[str, object] = held(default_factory=dict)
    # Attribute names whose values the index stores; `value` reads only these
    stored: frozenset[str] = held(default_factory=frozenset)
    node_type: dict[int, int] = fact("disjoint", dict)
    duration: dict[int, int] = fact("disjoint", dict)
    name: dict[int, str] = fact("disjoint", dict)
    ctrl_deps: dict[int, tuple[int, ...]] = fact("disjoint", dict)
    data_deps: dict[int, tuple[int, ...]] = fact("disjoint", dict)
    # Bit i is set when attribute attr_bits[i] is present on the node
    attr_mask: dict[int, int] = own(default_factory=dict)  # merge renumbers it
    attr_bits: dict[str, int] = own(default_factory=dict)  # merge extends it
    # Values of the attributes that families store, by attribute name then node ID
    values: dict[str, dict[int, object]] = fact("nested", dict)
    # Nodes with a wrongly typed or repeated attribute
    bad_attr: set[int] = fact("union", set)
    type_counts: Counter = fact("counter", Counter)
    # IDs that overwrote an earlier node; the index holds one node per ID
    duplicate_ids: list[int] = fact("extend", list)
    total: int = own(default=0)
    elapsed: float = own(default=0.0)
    error: Exception | None = held(default=None)  # why the file could not be read

    @property
    def origin(self) -> TraceOrigin:
        """Tell how the trace was produced, from its header and attribute names."""
        # The schema version is information only: generators write it too
        return infer_origin(self.attr_bits, any(name not in GENERATED_HEADER_ATTRS for name in self.header))

    def value(self, name: str, node_id: int, default: object = None) -> Any:
        """Return the stored value of an attribute on a node, or `default`."""
        if name not in self.stored:
            raise KeyError(f"attribute {name!r} is not in any family's stored_attrs")
        return self.values.get(name, {}).get(node_id, default)

    def merge(self, later: "TraceIndex") -> None:
        """
        Fold in the index of the next span of nodes, in file order.

        Raises `ShardConflict` when a node ID repeats across the spans; the
        caller then reads the file in one pass, which orders such repeats.
        """
        if not self.node_type.keys().isdisjoint(later.node_type):
            raise ShardConflict("node ID repeats across shards")
        # Bit numbers follow first sight of a name, so renumber the later masks
        bits = self.attr_bits
        for name in later.attr_bits:
            if name not in bits:
                bits[name] = len(bits)
        if any(bits[name] != bit for name, bit in later.attr_bits.items()):
            renumbered = {}
            for old in set(later.attr_mask.values()):
                new = 0
                for name, bit in later.attr_bits.items():
                    if old >> bit & 1:
                        new |= 1 << bits[name]
                renumbered[old] = new
            later.attr_mask = {n: renumbered[m] for n, m in later.attr_mask.items()}
        self.attr_mask.update(later.attr_mask)
        for item in fields(self):
            mode = item.metadata["merge"]
            if mode not in (OWN, HELD):
                setattr(self, item.name, MERGE_MODES[mode](getattr(self, item.name), getattr(later, item.name)))

    def has_attr(self, node_id: int, name: str) -> bool:
        """Tell whether the node carries the named attribute."""
        bit = self.attr_bits.get(name)
        return bit is not None and bool(self.attr_mask[node_id] >> bit & 1)


def _block_prefix(data: bytes, i: int) -> tuple[int, int]:
    """Decode the varint at `i`, stopping at the end of the block."""
    size = shift = 0
    while True:
        byte = data[i]
        i += 1
        size |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80 or i >= len(data):
            return size, i


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Decode one varint at pos; return it and the next position."""
    value = shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def is_header_wire(buf: bytes) -> bool:
    """Tell whether the first message is a header: fields 1 and 2 length-delimited, other fields skipped."""
    pos = 0
    try:
        while pos < len(buf):
            tag, pos = read_varint(buf, pos)
            wire = tag & 7
            # A node starts with a varint field 1 (its id); a header never does
            if tag >> 3 in (1, 2) and wire != 2:
                return False
            if wire == 0:
                _, pos = read_varint(buf, pos)
            elif wire == 1:
                pos += 8
            elif wire == 5:
                pos += 4
            elif wire == 2:
                size, pos = read_varint(buf, pos)
                pos += size
            else:
                return False
    except IndexError:
        return False
    return pos == len(buf)


class IndexBuilder:
    """Prescan a trace for its node count, then read it once into an index."""

    def __init__(
        self,
        path: Path,
        on_progress: Callable[[int, int], None] | None = None,
        families: Sequence[RuleFamily] = (),
    ) -> None:
        """
        Bind the trace path and optional collaborators.

        `on_progress` receives (nodes read, total) and needs the prescan.
        `families` receive every node through `add` during the single pass.
        """
        self.on_progress = on_progress
        # What the families declare: required value kinds, and values to store
        self.attr_kinds: dict[str, str] = {}
        self.stored_attrs: set[str] = set()
        for family in families:
            clash = {n for n, k in family.attr_kinds.items() if self.attr_kinds.setdefault(n, k) != k}
            if clash:
                raise TypeError(f"{type(family).__name__} declares conflicting kinds for {sorted(clash)}")
            self.stored_attrs |= family.stored_attrs
        self.families = tuple(f for f in families if f.reads_nodes())
        # Families to call per node type; filled on first sight of a type
        self.dispatch: dict[int, tuple[RuleFamily, ...]] = {}
        self.index = TraceIndex(path=path, stored=frozenset(self.stored_attrs))
        self.parallel = False  # true once a multiprocess read has been adopted
        # Attribute name to (bit, value kind, value store); see `plan_for`
        self.plan: dict[str, tuple[int, str | None, dict[int, object] | None]] = {}

    @staticmethod
    def count_nodes(path: Path) -> int | None:
        """
        Count the nodes of a trace from its length prefixes, decoding none.

        The first message is the metadata header, so it does not count.
        Returns None when the file cannot be scanned; lint_trace reports why.
        """
        count = skip = 0
        try:
            with openFileRd(str(path)) as raw:
                handle = cast(BinaryIO, raw)  # opened "rb", so reads give bytes
                data, i = handle.read(SCAN_BLOCK), 0
                while True:
                    if skip:
                        step = min(skip, len(data) - i)
                        i, skip = i + step, skip - step
                    if i >= len(data):
                        data, i = handle.read(SCAN_BLOCK), 0
                        if not data:
                            # A cut final message is not a whole node
                            return max(count - 1 - bool(skip), 0)
                        continue
                    if len(data) - i < 10:
                        # A varint may span two blocks; join them
                        data, i = data[i:] + handle.read(SCAN_BLOCK), 0
                    size, i = _block_prefix(data, i)
                    if size == 0:
                        if not count:
                            # An empty header is a zero prefix, not the end
                            count = 1
                            continue
                        return max(count - 1, 0)  # the decoder stops on size 0
                    count += 1
                    skip = size
        except (OSError, EOFError, IndexError, SystemExit):
            return None

    def prescan(self) -> None:
        """Count nodes from length prefixes, no decode."""
        index = self.index
        index.expected_nodes = self.count_nodes(index.path)

    def build(
        self,
        jobs: int = 1,
        rules: Mapping[str, Rule] | None = None,
    ) -> TraceIndex:
        """
        Decode every node once; a read failure leaves `error` on the index.

        `jobs` above 1 reads large traces with that many processes; each one
        builds fresh families from the `rules` settings.
        Any trouble in the parallel read falls back to one process.
        """
        try:
            # Opening here keeps the protobuf helper from printing, once per pass
            self.index.path.open("rb").close()
            if not (jobs > 1 and self.decode_parallel(jobs, rules or {})):
                self.decode()
        except SystemExit:  # the protobuf helper exits when a file will not open
            self.index.error = OSError(f"cannot open {self.index.path}")
        except DECODE_ERRORS as exc:
            self.index.error = exc
        return self.index

    def read_header(self, handle: BinaryIO) -> None:
        """Decode the first message, the metadata header, into the index."""
        index = self.index
        metadata = GlobalMetadata()
        # A generated trace writes an empty header as a zero length prefix
        size = read_prefix(handle)
        if size is None:
            raise EOFError("trace is empty; it has no metadata header")
        if size:
            buf = handle.read(size)
            if len(buf) < size:
                raise EOFError("trace ends inside the metadata header")
            metadata.ParseFromString(buf)
            # A node starts with a varint field, so a first message that is not
            # all length-delimited fields 1 and 2 is a node: the header is missing
            if not metadata.ListFields() or not is_header_wire(buf):
                raise ValueError("trace has no metadata header; the first message is not one")
        index.header = {a.name: _value(a) for a in metadata.attr}
        # The version is a field of the message, not an attribute
        if metadata.version:
            index.header["version"] = metadata.version

    def decode_parallel(self, jobs: int, rules: Mapping[str, Rule]) -> bool:
        """
        Read the nodes with worker processes; return False to read in one.

        The builder and its families change only after every shard merged, so
        a failed attempt leaves them clean for the one-pass reader.
        """
        from .parallel import MIN_PARALLEL_BYTES, RANGES_PER_JOB, scan_shards, split_trace

        index = self.index
        if index.path.stat().st_size < MIN_PARALLEL_BYTES:
            return False
        shards = split_trace(index.path, jobs * RANGES_PER_JOB)
        if not shards or len(shards) < 2:
            return False
        expected = sum(shard.nodes for shard in shards)
        if self.on_progress:
            index.expected_nodes = expected
        start = time.perf_counter()

        def report(done: int) -> None:
            if self.on_progress:
                self.on_progress(done, expected)

        try:
            results = scan_shards(index.path, shards, jobs, rules, report)
            merged = self.merge_shards(results, expected)
        except Exception as exc:  # noqa: BLE001 - the one-pass reader reports real defects
            LOG.debug("parallel read of %s failed (%s); reading in one process", index.path, exc)
            return False
        with openFileRd(str(index.path)) as raw:
            self.read_header(cast(BinaryIO, raw))
        self.adopt(merged)
        self.parallel = True
        index.elapsed = time.perf_counter() - start
        index.total = index.type_counts.total()
        return True

    def merge_shards(self, results: Iterable["ShardResult"], expected: int) -> "ShardResult":
        """Fold the shard results, given in file order, into the first one."""
        merged = None
        for result in results:
            if merged is None:
                merged = result
            else:
                merged.index.merge(result.index)
                for mine, theirs in zip(merged.families, result.families, strict=True):
                    if mine.reads_nodes():
                        mine.merge(theirs)
        if merged is None:
            raise ShardConflict("no shards")
        return merged

    def adopt(self, merged: "ShardResult") -> None:
        """Take the merged facts; fields declared with `held` stay as they are."""
        for item in fields(TraceIndex):
            if item.metadata["merge"] != HELD:
                setattr(self.index, item.name, getattr(merged.index, item.name))
        built = {type(f): f for f in merged.families}
        for family in self.families:
            family.merge(built[type(family)])

    def decode(self) -> None:
        """Decode every node exactly once; prescan only for progress."""
        index = self.index
        if self.on_progress:
            self.prescan()
        handle = openFileRd(str(index.path))
        try:
            self.read_nodes(handle)
        finally:
            handle.close()

    def read_nodes(self, handle: Any) -> None:
        """Read the header, then every node, from an open trace."""
        index = self.index
        # The first message is the metadata header, not a node
        self.read_header(cast(BinaryIO, handle))
        expected = index.expected_nodes
        start = time.perf_counter()
        seen = 0
        # A fresh Node per read; a reused upb Node grows its arena unbounded
        while True:
            node = Node()
            if not read_message(handle, node):
                break
            self.add(node)
            seen += 1
            # Progress needs the prescan total; skip it when unscannable
            if self.on_progress and expected and seen % PROGRESS_STEP == 0:
                self.on_progress(seen, expected)
        # Decode time only; the prescan runs before the timer starts
        index.elapsed = time.perf_counter() - start
        index.total = index.type_counts.total()

    def add(self, node: Node) -> None:
        """Copy the compact facts of one node into the index dictionaries."""
        index = self.index
        node_id = node.id
        index.type_counts[node.type] += 1
        # A repeated ID overwrites the earlier node; record it for DAG rules
        if node_id in index.node_type:
            index.duplicate_ids.append(node_id)
            # Drop the earlier node's stored values so they match the new mask
            for store in index.values.values():
                store.pop(node_id, None)
        index.node_type[node_id] = node.type
        index.duration[node_id] = node.duration_micros
        # Intern names so repeated operators share one string object
        index.name[node_id] = sys.intern(node.name)
        # Most nodes have no dependencies; skip building a tuple for them
        ctrl, data = node.ctrl_deps, node.data_deps
        if ctrl:
            index.ctrl_deps[node_id] = tuple(ctrl)
        else:
            index.ctrl_deps[node_id] = ()
        if data:
            index.data_deps[node_id] = tuple(data)
        else:
            index.data_deps[node_id] = ()
        # One pass over attributes: presence bits plus the few values rules read
        index.attr_mask[node_id] = self._add_attrs(node)
        families = self.dispatch.get(node.type)
        if families is None:
            families = self.dispatch[node.type] = tuple(
                f for f in self.families if f.node_types is None or node.type in f.node_types
            )
        for family in families:
            family.observe(node, index)

    def plan_for(self, name: str) -> tuple[int, str | None, dict[int, object] | None]:
        """Build, once per attribute name, everything the node loop needs."""
        bits = self.index.attr_bits
        if name not in bits:
            bits[name] = len(bits)
        store = self.index.values.setdefault(name, {}) if name in self.stored_attrs else None
        entry = (1 << bits[name], self.attr_kinds.get(name), store)
        self.plan[name] = entry
        return entry

    def _add_attrs(self, node: Node) -> int:
        """
        Record attribute facts of one node; return its presence mask.

        A stored attribute keeps its value when it has the declared kind; an
        empty string counts as absent.
        """
        index = self.index
        node_id = node.id
        mask = 0
        bad = False
        plan = self.plan
        attrs = node.attr
        for attr in attrs:
            name = attr.name
            bit, kind, store = plan.get(name) or self.plan_for(name)
            mask |= bit
            # Untracked attributes without a declared kind need no value read
            if not kind:
                continue
            which = attr.WhichOneof("value")
            bad |= which != kind
            if store is not None and which == kind:
                value = getattr(attr, kind)
                if kind == "string_val":
                    value = sys.intern(value)
                if value != "":
                    store[node_id] = value
        # A repeated name sets its bit twice, so the set bits fall short
        bad |= mask.bit_count() != len(attrs)
        if bad:
            index.bad_attr.add(node_id)
        return mask


def _value(attr: object) -> object:
    """Return the populated value of a Chakra attribute."""
    kind = attr.WhichOneof("value")  # type: ignore[attr-defined]
    return getattr(attr, kind) if kind else None
