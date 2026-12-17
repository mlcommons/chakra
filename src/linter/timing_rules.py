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
from .rule_family import First, Hit, RuleFamily, rule
from .sampling import SampleMap, Samples

# Share of zero-duration nodes above which timing is absent for a trace
ZERO_WARN_RATIO = 0.5

# Share above which timing is partial; healthy samples stay below 5%
ZERO_PARTIAL_RATIO = 0.05

# Longest plausible node, in microseconds: one day; real captures last seconds
MAX_NODE_MICROS = 86_400_000_000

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
    TIM005 = "TIM005"  # node starts before a node it depends on
    TIM006 = "TIM006"  # node starts after the capture ends
    TIM007 = "TIM007"  # node lasts longer than one day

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
        self.first_no_start = First()  # the first node sits at 0, as in a relative trace
        self.starts: dict[int, int] = {}  # start time of each node that has one
        self.late = 0  # nodes that start after finish_ts
        self.late_ids = Samples()
        self.long = 0  # nodes longer than one day
        self.long_ids = Samples()

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record the duration and start time of one node."""
        # The metadata node describes the trace; it executes nothing
        if node.type == METADATA_NODE:
            return
        self.counted += 1
        self.first_no_start.see(node.start_time_micros == 0)
        if node.start_time_micros == 0:
            self.no_start += 1
            self.no_start_ids.keep(node.id)
        else:
            self.starts[node.id] = node.start_time_micros
            finish = index.header.get("finish_ts")
            if isinstance(finish, int) and node.start_time_micros > finish:
                self.late += 1
                self.late_ids.keep(node.id)
        if node.duration_micros > MAX_NODE_MICROS:
            self.long += 1
            self.long_ids.keep(node.id)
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
        return self.no_start == 1 and bool(self.first_no_start.value)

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

    @rule(
        TIM005,
        name="start-before-dependency",
        severity=WARNING,
        message="node starts before a node it depends on",
        description=(
            "A node of a captured trace has a start_time_micros earlier than that of a node in its "
            "ctrl_deps or data_deps. A node cannot start before the node it waits for, so one of the two "
            "times is wrong. Analysis cannot order the nodes on the timeline or attribute the wait. Nodes "
            "without a start time (TIM004) are skipped. Replay and simulation do not use start times. "
            "Synthetic traces are exempt."
        ),
    )
    def start_before_dependency(self, index: TraceIndex) -> list[Hit]:
        """Report nodes that start before one of their dependencies."""
        if index.origin is TraceOrigin.SYNTHETIC:
            return []
        count, ids = 0, Samples()
        for node_id, start in self.starts.items():
            deps = index.ctrl_deps.get(node_id, ()) + index.data_deps.get(node_id, ())
            if any(start < self.starts.get(dep, 0) for dep in deps):
                count += 1
                ids.keep(node_id)
        return [Hit(self.TIM005, ids, {"count": count, "total": self.counted})] if count else []

    @rule(
        TIM006,
        name="start-after-capture",
        severity=WARNING,
        message="node starts after finish_ts",
        description=(
            "A node of a captured trace has a start_time_micros later than the finish_ts of the global "
            "metadata. The capture ended before the node began, so the node or the capture window is wrong. "
            "Analysis cannot place the node on the timeline. Replay and simulation do not use start times. "
            "Synthetic traces are exempt."
        ),
    )
    def start_after_capture(self, index: TraceIndex) -> list[Hit]:
        """Report nodes that start after the capture finished."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.late:
            return []
        return [Hit(self.TIM006, self.late_ids, {"count": self.late, "total": self.counted})]

    @rule(
        TIM007,
        name="duration-implausible",
        severity=WARNING,
        message="duration longer than one day",
        description=(
            "A node of a captured trace lasts longer than one day. A capture spans seconds to minutes, so the "
            "duration is corrupt, or in the wrong unit. Analysis totals and the simulator cost of the node are "
            "wrong. The capture window is not the limit, as the window of real traces can be shorter than "
            "their longest node. Replay does not use durations. Synthetic traces are exempt."
        ),
    )
    def duration_implausible(self, index: TraceIndex) -> list[Hit]:
        """Report nodes whose duration exceeds one day."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.long:
            return []
        return [Hit(self.TIM007, self.long_ids, {"count": self.long, "total": self.counted})]
