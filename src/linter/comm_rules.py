"""
Communication rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Iterable
from typing import Any

from chakra.schema.protobuf.et_def_pb2 import (
    BARRIER,
    COMM_COLL_NODE,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    CollectiveCommType,
    Node,
)

from .index_builder import TraceIndex
from .io_fields import parse_io
from .rule_config import ERROR, INFO, WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import SampleMap, Samples


class CommRules(RuleFamily):
    """Missing communication attributes, zero sizes, absent device-side data."""

    prefix = "COM"
    attr_kinds = {**dict.fromkeys(("comm_type", "comm_size"), "int64_val"), "pg_name": "string_val"}
    stored_attrs = frozenset(("comm_type", "comm_size"))

    # Rule IDs; each names the `@rule` that declares it
    COM001 = "COM001"  # host-side comm operators, few device-side comm nodes
    COM002 = "COM002"  # missing comm_type
    COM003 = "COM003"  # missing comm_size
    COM004 = "COM004"  # missing pg_name
    COM005 = "COM005"  # missing comm_src
    COM006 = "COM006"  # missing comm_dst
    COM007 = "COM007"  # zero comm_size
    COM008 = "COM008"  # comm_type outside the schema enum
    COM009 = "COM009"  # collective count per comm_type
    COM010 = "COM010"  # negative comm_size
    COM011 = "COM011"  # implausibly large comm_size
    COM012 = "COM012"  # negative peer rank

    # Attributes every collective node must carry for replay
    COLL_ATTRS = ("comm_type", "comm_size", "pg_name")

    # Point-to-point nodes must declare a nonzero transfer size and both peers
    P2P_TYPES = (COMM_SEND_NODE, COMM_RECV_NODE)
    P2P_ATTRS = ("comm_size", "comm_src", "comm_dst")

    # comm_type values that the Chakra schema defines
    COMM_TYPES = frozenset(CollectiveCommType.values())

    # Largest plausible transfer of one node: 1 PiB; no job moves more in one call
    MAX_COMM_SIZE = 1 << 50

    # Peer attributes of a send or receive that must hold a rank, not a negative value
    PEER_ATTRS = ("comm_src", "comm_dst")

    # Value fields that hold an integer rank
    INT_KINDS = frozenset(("int32_val", "int64_val", "uint32_val", "uint64_val", "sint32_val", "sint64_val"))

    # Report order of node types
    TYPE_ORDER = (COMM_COLL_NODE, *P2P_TYPES)
    # Compute nodes are visited to find host-side communication operators
    node_types = frozenset((*TYPE_ORDER, COMP_NODE))

    # Name fragment of the host-side operator that launches a communication
    HOST_COMM_NAME = "record_param_comms"

    # Device-side communication nodes per host-side call below which device data is missing
    MIN_DEVICE_SHARE = 0.5

    # Host-side calls that move no data and need no device-side node
    HOST_NO_TRANSFER = frozenset({"wait", "barrier", "init"})

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no communication defects."""
        super().__init__(disabled)
        # Nodes missing each attribute or size, by (node type, name)
        self.missing: Counter = Counter()
        self.ids = SampleMap()
        self.device_comm = 0  # device-side communication nodes
        self.host_comm = 0  # host-side communication operators
        self.host_ids = Samples()

    @classmethod
    def host_call(cls, node: Node) -> str:
        """
        Name the call a host-side communication operator records.

        The operator lists a sequence ID (an int, or an [int, bool] pair), the
        process group, the rank and the call name; a leading tensor shifts
        them by one. Returns an empty string when the inputs do not say.
        """
        items = parse_io(node.inputs.values) or []
        first = items[0] if items else None
        seq_first = isinstance(first, int) or (isinstance(first, list) and len(first) == 2)
        name = items[(0 if seq_first else 1) + 3] if len(items) > (0 if seq_first else 1) + 3 else ""
        return "".join(c for c in name.lower() if c.isalpha()) if isinstance(name, str) else ""

    def node_defects(self, node: Node, index: TraceIndex) -> list[str]:
        """Name the attributes and values that a communication node lacks or gets wrong."""
        node_id = node.id
        coll = node.type == COMM_COLL_NODE
        required = self.COLL_ATTRS if coll else self.P2P_ATTRS
        missing = [name for name in required if not index.has_attr(node_id, name)]
        comm_type = index.value("comm_type", node_id)
        size = index.value("comm_size", node_id)
        # A barrier moves no data, so its zero size is expected
        if size == 0 and not (coll and comm_type == BARRIER):
            missing.append("zero_size")
        if size is not None and size < 0:
            missing.append("negative_size")
        if size is not None and size > self.MAX_COMM_SIZE:
            missing.append("huge_size")
        # A stored attribute that is present but has no value was written with the wrong type
        for name in ("comm_type", "comm_size"):
            if name in required and index.has_attr(node_id, name) and index.value(name, node_id) is None:
                missing.append(name)
        if not coll and self.negative_peer(node):
            missing.append("negative_peer")
        if coll and comm_type is not None and comm_type not in self.COMM_TYPES:
            missing.append("unknown_type")
        return missing

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record missing attributes and zero sizes of one communication node."""
        node_type, node_id = node.type, node.id
        if node_type == COMP_NODE:
            if self.HOST_COMM_NAME in index.name[node_id] and self.host_call(node) not in self.HOST_NO_TRANSFER:
                # A call of unknown kind counts, so a bad layout hides nothing
                self.host_comm += 1
                self.host_ids.keep(node_id)
            return
        self.device_comm += 1
        missing = self.node_defects(node, index)
        for name in missing:
            self.missing[node_type, name] += 1
            self.ids.add((node_type, name), node_id)

    @classmethod
    def negative_peer(cls, node: Node) -> bool:
        """Tell whether a peer attribute of the node holds a negative integer."""
        for attr in node.attr:
            kind = attr.WhichOneof("value")
            if attr.name in cls.PEER_ATTRS and kind in cls.INT_KINDS and getattr(attr, kind) < 0:
                return True
        return False

    def missing_hits(self, rule_id: str, key: str) -> list[Hit]:
        """List one hit per node type that lacks the named attribute."""
        return [
            Hit(rule_id, self.ids.get((t, key), []), {"count": self.missing[t, key]}, t)
            for t in self.TYPE_ORDER
            if self.missing[t, key]
        ]

    @rule(
        COM001,
        name="comm-no-device-data",
        severity=ERROR,
        message="host-side communication operators without enough device-side communication nodes",
        description=(
            "The trace holds host-side communication operators (record_param_comms) but fewer device-side "
            "communication nodes than half of those calls, so the Kineto device data for them is absent or "
            "mostly absent. One device node among many host calls does not clear the finding. Calls that "
            "move no data (wait, barrier, init) are not counted. The node attributes comm_type, comm_size and "
            "pg_name are "
            "missing, although the host-side inputs still record the call, the process group and the tensor "
            "shape and dtype. Simulation cannot model the communications, and analysis cannot "
            "attribute their execution time. Replay rebuilds a collective from the arguments that the "
            "host-side operator records, so it needs no device-side node; a reviewer confirms that the "
            "host-side arguments are complete. A coalesced or batched call can map several host-side calls to "
            "one device node, so a share below the limit may be legitimate there."
        ),
    )
    def no_device_data(self, index: TraceIndex) -> list[Hit]:
        """Report host-side communication operators that lack their device-side nodes."""
        if self.host_comm and self.device_comm < self.host_comm * self.MIN_DEVICE_SHARE:
            return [Hit(self.COM001, self.host_ids, {"count": self.host_comm}, COMP_NODE)]
        return []

    @rule(
        COM002,
        name="comm-missing-type",
        severity=ERROR,
        message="missing or mistyped comm_type attribute",
        description=(
            "A collective node lacks comm_type, or stores it with a type other than int64. Replay and "
            "simulation cannot tell which collective to run, such as all-reduce or all-gather."
        ),
    )
    def missing_type(self, index: TraceIndex) -> list[Hit]:
        """Report collectives without comm_type."""
        return self.missing_hits(self.COM002, "comm_type")

    @rule(
        COM003,
        name="comm-missing-size",
        severity=ERROR,
        message="missing or mistyped comm_size attribute",
        description=(
            "A collective, send or receive node lacks comm_size, or stores it with a type other than int64, such "
            "as a string. Replay and simulation cannot size the transfer."
        ),
    )
    def missing_size(self, index: TraceIndex) -> list[Hit]:
        """Report communication nodes without comm_size."""
        return self.missing_hits(self.COM003, "comm_size")

    @rule(
        COM004,
        name="comm-missing-pg-name",
        severity=WARNING,
        message="missing pg_name attribute",
        description=(
            "A collective node lacks the pg_name attribute, which names its process group. Consumers assume "
            "that all nodes participate in a single process group, so a run with several groups may be "
            "modeled incorrectly."
        ),
    )
    def missing_group(self, index: TraceIndex) -> list[Hit]:
        """Report collectives without pg_name."""
        return self.missing_hits(self.COM004, "pg_name")

    @rule(
        COM005,
        name="comm-missing-src",
        severity=ERROR,
        message="missing comm_src attribute",
        description=(
            "A send or receive node lacks comm_src. Replay and simulation cannot identify the sending peer. "
            "The PyTorch converter writes comm_size and pg_name on a send or receive but not comm_src, so a "
            "converted pipeline-parallel trace needs a producer that adds the peers."
        ),
    )
    def missing_source(self, index: TraceIndex) -> list[Hit]:
        """Report point-to-point nodes without comm_src."""
        return self.missing_hits(self.COM005, "comm_src")

    @rule(
        COM006,
        name="comm-missing-dst",
        severity=ERROR,
        message="missing comm_dst attribute",
        description=(
            "A send or receive node lacks comm_dst. Replay and simulation cannot identify the receiving peer. "
            "The PyTorch converter does not write comm_dst on a send or receive; see COM005."
        ),
    )
    def missing_destination(self, index: TraceIndex) -> list[Hit]:
        """Report point-to-point nodes without comm_dst."""
        return self.missing_hits(self.COM006, "comm_dst")

    @rule(
        COM007,
        name="comm-zero-size",
        severity=WARNING,
        message="zero comm_size",
        description=(
            "A communication node declares a comm_size of zero. The transfer adds no traffic to replay or "
            "simulation, and the size may be missing. A barrier moves no data, so it is exempt. Like the "
            "storage zero-size rules, this rule grades a "
            "zero as a warning; an absent comm_size is an error (COM003)."
        ),
    )
    def zero_size(self, index: TraceIndex) -> list[Hit]:
        """Report communication nodes that declare a size of zero."""
        return self.missing_hits(self.COM007, "zero_size")

    @rule(
        COM008,
        name="comm-unknown-type",
        severity=ERROR,
        message="comm_type is not a defined collective type",
        description=(
            "A collective node carries a comm_type that the Chakra schema does not define "
            "(CollectiveCommType). The converter derives the type from the kernel name and rejects an unknown "
            "name, so this value came from another producer. Replay and simulation cannot tell which "
            "collective to run."
        ),
    )
    def unknown_type(self, index: TraceIndex) -> list[Hit]:
        """Report collectives whose comm_type the schema does not define."""
        return self.missing_hits(self.COM008, "unknown_type")

    @rule(
        COM009,
        name="comm-type-count",
        severity=INFO,
        message="{type} collectives: {count}",
        description=(
            "The trace holds collective communication nodes. One row per comm_type reports how many "
            "collectives carry it, from the most to the least frequent. Values that the schema does not define "
            "appear by number; COM008 flags them. Collectives without comm_type do not appear; COM002 flags "
            "them. It informs only and lowers no consumer."
        ),
        noun=("collective", "collectives"),
    )
    def collective_type_counts(self, index: TraceIndex) -> list[Hit]:
        """Report the collective count of each comm_type present in the trace."""
        if index.error:
            return []
        comm_types: dict[int, Any] = index.values.get("comm_type", {})
        # Collectives without comm_type are skipped
        counts = Counter(
            comm_types[node_id]
            for node_id, t in index.node_type.items()
            if t == COMM_COLL_NODE and node_id in comm_types
        )
        return [
            Hit(self.COM009, [], {"type": self.comm_type_name(value), "count": count}, COMM_COLL_NODE)
            for value, count in counts.most_common()
        ]

    @rule(
        COM010,
        name="comm-negative-size",
        severity=ERROR,
        message="negative comm_size",
        description=(
            "A communication node declares a comm_size below zero. No transfer has a negative size, so the "
            "value is corrupt, and replay and simulation cannot size the transfer."
        ),
    )
    def negative_size(self, index: TraceIndex) -> list[Hit]:
        """Report communication nodes that declare a negative size."""
        return self.missing_hits(self.COM010, "negative_size")

    @rule(
        COM011,
        name="comm-implausible-size",
        severity=WARNING,
        message="comm_size above 1 PiB",
        description=(
            "A communication node declares a comm_size above 1 PiB (2^50 bytes). No job moves that much in "
            "one call, so the value is probably corrupt or in the wrong unit. Replay and simulation would "
            "size the transfer from it, and the simulator would model an impossible run time."
        ),
    )
    def implausible_size(self, index: TraceIndex) -> list[Hit]:
        """Report communication nodes that declare an implausibly large size."""
        return self.missing_hits(self.COM011, "huge_size")

    @rule(
        COM012,
        name="comm-negative-peer",
        severity=ERROR,
        message="negative comm_src or comm_dst",
        description=(
            "A send or receive node declares a negative peer rank in comm_src or comm_dst. A rank is never "
            "negative, so the value is corrupt. Replay and simulation cannot find the peer, and the transfer "
            "cannot pair with its counterpart. A send without a counterpart in the trace is not reported: "
            "a trace holds one rank, so the other end legitimately lives in another trace."
        ),
    )
    def negative_peer_rank(self, index: TraceIndex) -> list[Hit]:
        """Report point-to-point nodes with a negative peer rank."""
        return self.missing_hits(self.COM012, "negative_peer")

    @staticmethod
    def comm_type_name(value: int) -> str:
        """Return the schema name of a collective type, or its number if unknown."""
        try:
            return CollectiveCommType.Name(value)
        except ValueError:
            return str(value)

    def finish(self, index: TraceIndex) -> list[Hit]:
        """Run the checks, then group findings by node type in report order."""
        hits = super().finish(index)
        # Host-side operators (COMP_NODE) lead; communication types follow
        order = (COMP_NODE, *self.TYPE_ORDER)
        return sorted(hits, key=lambda h: order.index(h.node_type))
