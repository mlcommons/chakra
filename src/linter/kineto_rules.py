"""
Kineto device-link rules fed by the single pass over a trace.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import METADATA_NODE, Node

from .index_builder import TraceIndex
from .origin import TraceOrigin
from .rule_config import WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import Samples, tally

# Stream that host (CPU) operators report; inferred from sample traces
DEFAULT_STREAM = 0


class KinetoRules(RuleFamily):
    """Device links of captured traces: streams and host parents."""

    prefix = "KIN"
    attr_kinds = {"stream": "int64_val", "is_cpu_op": "bool_val"}
    stored_attrs = frozenset(("stream", "is_cpu_op"))
    placeholders = {"stream": "Default stream ID (0) that host operators report."}

    # Rule IDs; each names the `@rule` that declares it
    KIN001 = "KIN001"  # no node runs on a device stream
    KIN002 = "KIN002"  # device node without host parent
    KIN003 = "KIN003"  # device node with several host parents
    KIN004 = "KIN004"  # device node without a stream attribute

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no stream data."""
        super().__init__(disabled)
        self.host_ids = Samples()  # nodes off any device stream
        self.device_parents: dict[int, tuple[int, ...]] = {}  # off the default stream
        self.unstreamed = Samples()  # device nodes (is_cpu_op false) with no stream attribute
        self.unstreamed_count = 0

    def facts(self, index: TraceIndex) -> dict[str, object]:
        """Supply the default stream to messages."""
        return {"stream": DEFAULT_STREAM}

    def add(self, node: Node, index: TraceIndex) -> None:
        """Record the stream and parents of one node."""
        # The metadata node describes the trace; it executes nothing
        if node.type == METADATA_NODE:
            return
        node_id = node.id
        # A mistyped stream reads as the default stream; ATT002 reports it
        stream = index.value("stream", node_id, DEFAULT_STREAM)
        # A converter before the stream attribute marked device nodes by is_cpu_op only
        if not index.has_attr(node_id, "stream") and index.value("is_cpu_op", node_id, True) is False:
            self.unstreamed.keep(node_id)
            self.unstreamed_count += 1
        if stream != DEFAULT_STREAM:
            self.device_parents[node_id] = index.ctrl_deps[node_id]
        else:
            self.host_ids.keep(node_id)

    @rule(
        KIN001,
        name="kineto-no-stream",
        severity=WARNING,
        message="no node runs on a device stream (no device data); disable KIN001 for CPU-only captures",
        description=(
            "No node runs on a device stream: every node has no stream attribute or reports the host stream "
            "(0), which the converter writes on every CPU operator. The trace holds no device data, so the "
            "host trace was not linked to the Kineto device trace. A genuine CPU-only capture also triggers "
            "this rule; disable it for such traces."
        ),
    )
    def no_streams(self, index: TraceIndex) -> list[Hit]:
        """Report a trace in which no node runs on a device stream."""
        # KIN004 explains a trace whose device nodes lack only the attribute
        if index.origin is TraceOrigin.SYNTHETIC or self.device_parents or self.unstreamed_count:
            return []
        return [Hit(self.KIN001, self.host_ids, {})]

    @rule(
        KIN004,
        name="kineto-no-stream-attr",
        severity=WARNING,
        message="device nodes carry no stream attribute; regenerate the trace with a current trace_link and converter",
        description=(
            "Nodes with is_cpu_op false (device kernels and copies) have no stream attribute and no node runs "
            "on a device stream. A converter from before the stream attribute wrote the trace, so device data "
            "exists but its streams and the dependencies between them are lost. KIN001 stays silent for such "
            "a trace. Regenerate the trace with the current trace_link and converter."
        ),
    )
    def device_nodes_without_stream(self, index: TraceIndex) -> list[Hit]:
        """Report device nodes that lack the stream attribute when no node has one."""
        if index.origin is TraceOrigin.SYNTHETIC or self.device_parents or not self.unstreamed_count:
            return []
        return [Hit(self.KIN004, self.unstreamed, {"count": self.unstreamed_count})]

    def parent_hit(self, rule_id: str, multi: bool, index: TraceIndex) -> list[Hit]:
        """Report device nodes with no host parent, or several."""
        if index.origin is TraceOrigin.SYNTHETIC or not self.device_parents:
            return []
        ids, device = index.ctrl_deps, self.device_parents

        def host_parents(parents: tuple[int, ...]) -> int:
            # A device node that parents a device node is not a host parent
            return sum(p in ids and p not in device for p in parents)

        if multi:
            count, sample = tally((n, host_parents(ps) > 1) for n, ps in device.items())
        else:
            count, sample = tally((n, host_parents(ps) == 0) for n, ps in device.items())
        return [Hit(rule_id, sample, {"count": count})] if count else []

    @rule(
        KIN002,
        name="kineto-orphan",
        severity=WARNING,
        message="device node has no host parent",
        description=(
            "A device node (a GPU operation on a stream other than 0) has no host parent in the trace, so it "
            "is an orphan; a parent that is itself a device node does not count. The link between host "
            "operator and device kernel is lost. TIM001 reports a trace "
            "without durations."
        ),
    )
    def orphan_device_nodes(self, index: TraceIndex) -> list[Hit]:
        """Report device nodes with no parent."""
        return self.parent_hit(self.KIN002, multi=False, index=index)

    @rule(
        KIN003,
        name="kineto-multi-parent",
        severity=WARNING,
        message="device node has multiple host parents",
        description=(
            "A device node has more than one host parent (a parent off the device streams). The link between "
            "host operator and device kernel "
            "is ambiguous. TIM001 reports a trace without durations."
        ),
    )
    def multi_parent_device_nodes(self, index: TraceIndex) -> list[Hit]:
        """Report device nodes with several parents."""
        return self.parent_hit(self.KIN003, multi=True, index=index)
