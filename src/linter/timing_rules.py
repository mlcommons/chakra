"""
Timing rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import (
    COMM_COLL_NODE,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    Node,
)

from .index_builder import TraceIndex
from .kineto_rules import DEFAULT_STREAM
from .origin import TraceOrigin
from .rule_config import WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import SampleMap, Samples

# Share of zero-duration nodes above which timing is absent for a trace
ZERO_WARN_RATIO = 0.5

# Share above which timing is partial; healthy samples stay below 5%
ZERO_PARTIAL_RATIO = 0.05

# Node types whose durations must not all be zero
CHECKED_TYPES = {
    COMP_NODE: "compute",
    COMM_COLL_NODE: "collective",
    COMM_SEND_NODE: "send",
    COMM_RECV_NODE: "receive",
}


class TimingRules(RuleFamily):
    """Zero durations and missing start times of captured traces."""

    prefix = "TIM"
    attr_kinds = {"stream": "int64_val"}
    stored_attrs = frozenset(("stream",))

    # Rule IDs; each names the `@rule` that declares it
    TIM001 = "TIM001"  # no node has a duration
    TIM002 = "TIM002"  # some nodes lack a duration
    TIM003 = "TIM003"  # synthetic trace without durations
    TIM004 = "TIM004"  # node without a start time

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no timing data."""
        super().__init__(disabled)
        self.counted = 0  # nodes judged here: every node but metadata
        self.zero = 0  # nodes with zero duration
        self.zero_by_type: Counter = Counter()
        self.zero_node_ids = Samples()
        self.zero_type_ids = SampleMap()
        self.device = 0  # nodes on a device stream
        self.device_zero = 0  # device nodes with zero duration
        self.device_zero_ids = Samples()
        self.no_start = 0  # nodes whose start_time_micros is missing or 0
        self.no_start_ids = Samples()
        self.first_has_no_start = False  # the first node sits at 0, as in a relative trace

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record the duration and start time of one node."""
        # The metadata node describes the trace; it executes nothing
        if node.type == METADATA_NODE:
            return
        self.counted += 1
        if node.start_time_micros == 0:
            self.first_has_no_start = self.first_has_no_start or self.counted == 1
            self.no_start += 1
            self.no_start_ids.keep(node.id)
        on_device = index.value("stream", node.id, DEFAULT_STREAM) != DEFAULT_STREAM
        self.device += on_device
        if node.duration_micros == 0:
            if on_device:
                self.device_zero += 1
                self.device_zero_ids.keep(node.id)
            self.zero += 1
            self.zero_by_type[node.type] += 1
            self.zero_node_ids.keep(node.id)
            self.zero_type_ids.add(node.type, node.id)

    def absent_types(self, index: TraceIndex) -> list[tuple[int, int]]:
        """List (type, count) of checked types whose nodes all lack duration."""
        # A trace with no durations at all reports once, at trace level
        if index.origin is TraceOrigin.SYNTHETIC or self.zero == self.counted:
            return []
        # A type below the partial bar is as harmless as a few zero nodes
        return [
            (node_type, count)
            for node_type, count in index.type_counts.items()
            if node_type in CHECKED_TYPES
            and self.zero_by_type[node_type] == count
            and count / self.counted > ZERO_PARTIAL_RATIO
        ]

    def device_absent(self, index: TraceIndex) -> bool:
        """Tell whether every device node lacks a duration while host nodes have one."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.counted or self.zero == self.counted:
            return False
        return bool(self.device) and self.device_zero == self.device and self.device / self.counted > ZERO_PARTIAL_RATIO

    @rule(
        TIM001,
        name="timing-absent",
        severity=WARNING,
        message="zero duration; timing absent",
        description=(
            "Timing is absent. More than 50% of all nodes have zero duration, every node of one checked "
            "type does (compute, collective, send or receive), or every device node does (a node on a stream "
            "other than 0). A type or device group below 5% of the nodes does not count, as a few untimed "
            "nodes leave a trace healthy. The merge of host and device data likely did not complete. Analysis "
            "cannot use the trace, so it grades this rule as an error, and the simulator needs review. OPS004 "
            "reports compute nodes that lack both I/O and duration."
        ),
    )
    def timing_absent(self, index: TraceIndex) -> list[Hit]:
        """Report types with no durations first, then trace-wide absence."""
        if not self.counted:
            return []
        absent = self.absent_types(index)
        hits = [
            Hit(self.TIM001, self.zero_type_ids.get(t, []), {"count": count, "total": count}, t) for t, count in absent
        ]
        if self.device_absent(index):
            hits.append(Hit(self.TIM001, self.device_zero_ids, {"count": self.device_zero, "total": self.device}))
        if index.origin is TraceOrigin.SYNTHETIC:
            return hits
        ratio = {"count": self.zero, "total": self.counted}
        # Per-type reports already cover the trace; only a full-zero trace adds one
        if self.zero == self.counted or (not hits and self.zero / self.counted > ZERO_WARN_RATIO):
            hits.append(Hit(self.TIM001, self.zero_node_ids, ratio))
        return hits

    @rule(
        TIM002,
        name="timing-partial",
        severity=WARNING,
        message="zero duration; timing partial",
        description=(
            "Timing is partial. Between 5% and 50% of all nodes have zero duration; healthy traces stay at or "
            "below 5%. Analysis fidelity drops, while replay and simulation still work."
        ),
    )
    def timing_partial(self, index: TraceIndex) -> list[Hit]:
        """Report a share of zero durations between the partial and absent bars."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.counted:
            return []
        if self.absent_types(index) or self.device_absent(index):
            return []
        if self.zero / self.counted > ZERO_WARN_RATIO or self.zero / self.counted <= ZERO_PARTIAL_RATIO:
            return []
        return [Hit(self.TIM002, self.zero_node_ids, {"count": self.zero, "total": self.counted})]

    @rule(
        TIM003,
        name="synthetic-timing-unknown",
        severity=WARNING,
        message="zero duration on all nodes; modeled values unknown",
        description=(
            "A synthetic (generated) trace has zero duration on every node. The linter cannot tell whether "
            "the generator models durations, so a reviewer decides whether analysis applies."
        ),
    )
    def synthetic_timing(self, index: TraceIndex) -> list[Hit]:
        """Report a generated trace whose every duration is zero."""
        if index.origin is TraceOrigin.SYNTHETIC and self.counted and self.zero == self.counted:
            return [Hit(self.TIM003, self.zero_node_ids, {"count": self.zero, "total": self.counted})]
        return []

    @property
    def lone_first_node(self) -> bool:
        """True when only the first node is at 0, as a relative trace starts."""
        return self.no_start == 1 and self.first_has_no_start

    @rule(
        TIM004,
        name="start-time-missing",
        severity=WARNING,
        message="start_time_micros missing or 0",
        description=(
            "Some nodes of a captured trace have a start_time_micros that is missing or 0, while others carry one. "
            "The protobuf schema stores both cases as 0, so the linter cannot tell them apart. Analysis cannot "
            "place the node on the timeline or order it against other nodes. Replay and simulation do not use "
            "it. A trace in which no node has a start time is exempt, because the PyTorch converter never "
            "writes one. A first node at 0 is exempt, as a trace with relative timestamps starts at 0. Synthetic "
            "traces are exempt too, because generators often omit timestamps."
        ),
    )
    def start_time_missing(self, index: TraceIndex) -> list[Hit]:
        """Report nodes with no start time in a captured trace where others have one."""
        if (
            index.origin is TraceOrigin.SYNTHETIC
            or not self.no_start
            or self.no_start == self.counted
            or self.lone_first_node
        ):
            return []
        return [Hit(self.TIM004, self.no_start_ids, {"count": self.no_start, "total": self.counted})]
