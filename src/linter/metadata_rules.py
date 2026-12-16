"""
Metadata rules fed by the single pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Iterable

from chakra.schema.protobuf.et_def_pb2 import Node, NodeType
from chakra.src.host_trace.versions import MIN_SUPPORTED, parse_schema

from .environment import chakra_version
from .index_builder import TraceIndex
from .origin import TraceOrigin
from .rule_config import ERROR, FATAL, INFO, WARNING
from .rule_family import Hit, RuleFamily, rule
from .sampling import SampleMap

# Types a node may carry; INVALID_NODE (0) is the value of an unset type
# Most rows of one rule that lists node types; the rest fold into one row
TYPE_ROWS = 25

KNOWN_TYPES = frozenset(NodeType.DESCRIPTOR.values_by_number) - {NodeType.INVALID_NODE}


class MetadataRules(RuleFamily):
    """Unreadable files, empty traces, unknown node types, and capture metadata."""

    # Leads the report: the fatal rules MET009 and MET010 run before the others
    prefix = "MET"
    gate = True
    placeholders = {
        "error": "Text of the exception that the protobuf decoder raised.",
        "version": "Version of the installed mlc-chakra package.",
        "start": "Value of the start_ts metadata attribute.",
        "finish": "Value of the finish_ts metadata attribute.",
        "value": "Value of the metadata attribute that the converter does not support.",
    }

    # Rule IDs; each names the `@rule` that declares it
    MET001 = "MET001"  # version: optional, no tool writes it
    MET002 = "MET002"  # schema
    MET003 = "MET003"  # pid
    MET004 = "MET004"  # time
    MET005 = "MET005"  # start_ts
    MET006 = "MET006"  # finish_ts
    MET007 = "MET007"  # finish_ts before start_ts
    MET008 = "MET008"  # schema the converter does not support
    MET009 = "MET009"  # file cannot be decoded
    MET010 = "MET010"  # trace holds no nodes
    MET011 = "MET011"  # node type unknown to the schema
    MET012 = "MET012"  # node count of a readable trace
    MET013 = "MET013"  # node count per node type
    MET014 = "MET014"  # no capture evidence: the trace reads as generated

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no unknown types."""
        super().__init__(disabled)
        self.type_ids = SampleMap()  # sample node IDs per unknown type

    def facts(self, index: TraceIndex) -> dict[str, object]:
        """Supply the capture times and the installed version to every message."""
        return {
            "start": index.header.get("start_ts"),
            "finish": index.header.get("finish_ts"),
            "version": chakra_version(),
        }

    def add(self, node: Node, index: TraceIndex) -> None:
        """Sample the nodes of a type that the schema does not define."""
        if node.type not in KNOWN_TYPES:
            self.type_ids.add(node.type, node.id)

    @staticmethod
    def schema_supported(value: str) -> bool:
        """Accept the schemas that the converter reads: parsable and not older than the first supported format."""
        try:
            return parse_schema(value).format >= MIN_SUPPORTED
        except ValueError:  # HostTraceError, or an int() that a hostile schema overflows
            return False

    # Global metadata attributes the PyTorch converter writes, by rule
    METADATA_ATTRS = {
        MET002: "schema",
        MET003: "pid",
        MET004: "time",
        MET005: "start_ts",
        MET006: "finish_ts",
    }

    def missing_attr(self, index: TraceIndex, rule_id: str) -> list[Hit]:
        """Report one converter attribute absent from a PyTorch header."""
        name = self.METADATA_ATTRS[rule_id]
        if index.origin is TraceOrigin.PYTORCH and name not in index.header:
            return [Hit(rule_id, [], {"name": name})]
        return []

    @rule(
        MET001,
        name="meta-missing-version",
        severity=INFO,
        message="global metadata version field carries no version",
        description=(
            "The global metadata of the trace carries no value in the `version` field. The field is optional and "
            "informational. The schema (`et_def.proto`, proto3) has no required fields, so an unset "
            "`version` decodes as an empty string and is a valid message. No tool in this repository "
            "reads the field. The PyTorch converter and the text converter never write it; only the "
            "synthetic trace generator writes it, as the fixed string 1.0.0. The schema does not "
            "document what the field holds: the Chakra schema version is the likely intent, not the "
            "tracer version. The tracer version is in the `schema` attribute (MET002). The rule "
            "informs and never lowers a verdict. A PyTorch-derived trace is exempt, because its "
            "converter never writes the field."
        ),
    )
    def missing_version(self, index: TraceIndex) -> list[Hit]:
        """Report a header that carries no schema version; the PyTorch converter writes none."""
        if "version" not in index.header and index.origin is not TraceOrigin.PYTORCH:
            return [Hit(self.MET001, [], {})]
        return []

    @rule(
        MET002,
        name="meta-missing-pytorch-schema",
        severity=WARNING,
        message="global metadata missing {name} attribute",
        description=(
            "The global metadata of a PyTorch-derived trace lacks the schema attribute, the version string of "
            "the PyTorch execution trace format (for example 1.1.1-chakra.0.0.4). The Chakra converter copies "
            "it from the host trace header. Reviewers cannot confirm which format produced the capture."
        ),
    )
    def missing_schema(self, index: TraceIndex) -> list[Hit]:
        """Report a PyTorch header without the schema attribute."""
        return self.missing_attr(index, self.MET002)

    @rule(
        MET003,
        name="meta-missing-pid",
        severity=WARNING,
        message="global metadata missing {name} attribute",
        description=(
            "The global metadata of a PyTorch-derived trace lacks the pid attribute, the process ID of the "
            "captured program. The Chakra converter copies it from the host trace header; the Kineto device "
            "trace carries the same pid. Analysis cannot tie the capture to its source process. Replay and "
            "simulation do not use it."
        ),
    )
    def missing_pid(self, index: TraceIndex) -> list[Hit]:
        """Report a PyTorch header without the pid attribute."""
        return self.missing_attr(index, self.MET003)

    @rule(
        MET004,
        name="meta-missing-time",
        severity=WARNING,
        message="global metadata missing {name} attribute",
        description=(
            "The global metadata of a PyTorch-derived trace lacks the time attribute, the wall-clock date and "
            "time of the capture (for example 2026-11-03 09:49:39). The Chakra converter copies it from the "
            "host trace header. Analysis cannot place the capture in time. Replay and simulation do not use "
            "it."
        ),
    )
    def missing_time(self, index: TraceIndex) -> list[Hit]:
        """Report a PyTorch header without the time attribute."""
        return self.missing_attr(index, self.MET004)

    @rule(
        MET005,
        name="meta-missing-start-ts",
        severity=WARNING,
        message="global metadata missing {name} attribute",
        description=(
            "The global metadata of a PyTorch-derived trace lacks the start_ts attribute, the start of the "
            "capture window in microseconds on the profiler clock. The Chakra converter copies it from the "
            "host trace header. Analysis cannot compute the capture duration. MET007 checks the order of "
            "start_ts and finish_ts."
        ),
    )
    def missing_start_ts(self, index: TraceIndex) -> list[Hit]:
        """Report a PyTorch header without the start_ts attribute."""
        return self.missing_attr(index, self.MET005)

    @rule(
        MET006,
        name="meta-missing-finish-ts",
        severity=WARNING,
        message="global metadata missing {name} attribute",
        description=(
            "The global metadata of a PyTorch-derived trace lacks the finish_ts attribute, the end of the "
            "capture window in microseconds on the profiler clock. The Chakra converter copies it from the "
            "host trace header. Analysis cannot compute the capture duration. MET007 checks the order of "
            "start_ts and finish_ts."
        ),
    )
    def missing_finish_ts(self, index: TraceIndex) -> list[Hit]:
        """Report a PyTorch header without the finish_ts attribute."""
        return self.missing_attr(index, self.MET006)

    @rule(
        MET007,
        name="meta-time-order",
        severity=WARNING,
        message="global metadata finish_ts {finish} precedes start_ts {start}",
        description=(
            "The finish_ts of a PyTorch-derived trace precedes its start_ts. The capture window is "
            "inconsistent, so timing analysis cannot rely on it."
        ),
    )
    def inverted_times(self, index: TraceIndex) -> list[Hit]:
        """Report a capture that finishes before it starts."""
        start, finish = index.header.get("start_ts"), index.header.get("finish_ts")
        if (
            index.origin is TraceOrigin.PYTORCH
            and isinstance(start, int)
            and isinstance(finish, int)
            and finish < start
        ):
            return [Hit(self.MET007, [], {"start": start, "finish": finish})]
        return []

    @rule(
        MET008,
        name="meta-unsupported-pytorch-schema",
        severity=WARNING,
        message="global metadata schema {value} is not supported by the converter",
        description=(
            "The schema attribute of a PyTorch-derived trace names a PyTorch execution trace format older than "
            "the first one the Chakra converter supports, or one that does not parse. A schema newer than "
            "the known ones passes, because the converter only warns about it. Readers may misread the "
            "attributes of a trace flagged here."
        ),
    )
    def unsupported_schema(self, index: TraceIndex) -> list[Hit]:
        """Report a schema value that the converter does not support."""
        value = index.header.get("schema")
        if index.origin is TraceOrigin.PYTORCH and isinstance(value, str) and not self.schema_supported(value):
            return [Hit(self.MET008, [], {"value": value})]
        return []

    @rule(
        MET009,
        name="decode-failure",
        severity=FATAL,
        required=True,
        message="decode failure: {error}",
        description=(
            "The Chakra protobuf decoder cannot read the file. Causes include a corrupt, truncated or "
            "non-Chakra file. Every use is unsuitable because no node can be read."
        ),
    )
    def decode_failure(self, index: TraceIndex) -> list[Hit]:
        """Report a file that the decoder could not read."""
        return [Hit(self.MET009, [], {"error": index.error})] if index.error else []

    @rule(
        MET010,
        name="empty-trace",
        severity=FATAL,
        required=True,
        message="trace holds a metadata header node but no other nodes",
        description=(
            "The trace holds a metadata header but no nodes. Consumers have nothing to replay, simulate or analyze."
        ),
    )
    def empty_trace(self, index: TraceIndex) -> list[Hit]:
        """Report a readable trace that holds no nodes."""
        operators = index.total - index.type_counts[NodeType.METADATA_NODE]
        return [Hit(self.MET010, [], {"count": 0})] if not index.error and operators <= 0 else []

    @rule(
        MET011,
        name="schema-unknown-type",
        severity=ERROR,
        message="node type {type} is unset or not in Chakra schema version {version}",
        description=(
            "A node carries a type that the installed mlc-chakra schema does not define, or leaves the type unset "
            "(INVALID_NODE, number 0). The trace likely "
            "comes from a newer or foreign schema. Consumers may misread the node, so no consumer is "
            "suitable."
        ),
    )
    def unknown_types(self, index: TraceIndex) -> list[Hit]:
        """Report each unknown node type with its node count."""
        unknown = [(t, count) for t, count in index.type_counts.most_common() if t not in KNOWN_TYPES]
        hits = [
            Hit(self.MET011, self.type_ids.get(t, []), {"type": t, "count": count}) for t, count in unknown[:TYPE_ROWS]
        ]
        # Types beyond the limit fold into one closing row
        rest = unknown[TYPE_ROWS:]
        if rest:
            hits.append(
                Hit(self.MET011, [], {"type": f"other ({len(rest):,} types)", "count": sum(c for _, c in rest)})
            )
        return hits

    @rule(
        MET012,
        name="node-count",
        severity=INFO,
        message="read and decoded {count} nodes with mlc-chakra {version}",
        description=(
            "The trace decoded and holds nodes. The row reports the node total and the installed mlc-chakra "
            "version that decoded it, not the version that wrote the trace. It informs only and lowers no "
            "consumer."
        ),
    )
    def node_count(self, index: TraceIndex) -> list[Hit]:
        """Report the node total of a trace that holds nodes."""
        return [Hit(self.MET012, [], {"count": index.total})] if not index.error and index.total else []

    @rule(
        MET013,
        name="node-type-count",
        severity=INFO,
        message="{type} nodes: {count}",
        description=(
            "The trace decoded and holds nodes. One row per node type reports how many nodes carry that "
            "type, from the most to the least frequent. Types that the schema does not define appear by "
            "number; MET011 flags them. It informs only and lowers no consumer."
        ),
    )
    def node_type_counts(self, index: TraceIndex) -> list[Hit]:
        """Report the node count of each type present in the trace."""
        if index.error:
            return []
        ranked = index.type_counts.most_common()
        hits = [Hit(self.MET013, [], {"type": self.type_name(t), "count": count}) for t, count in ranked[:TYPE_ROWS]]
        # Types beyond the limit fold into one closing row
        rest = ranked[TYPE_ROWS:]
        if rest:
            hits.append(
                Hit(self.MET013, [], {"type": f"other ({len(rest):,} types)", "count": sum(c for _, c in rest)})
            )
        return hits

    @rule(
        MET014,
        name="meta-no-capture-evidence",
        severity=INFO,
        message="no capture evidence: no PyTorch marker, device stream or capture header; reads as generated",
        description=(
            "The trace carries no PyTorch attribute (rf_id, tid), no stream attribute and no capture header "
            "attribute, so it reads as generated. The timing, device and operator checks skip a generated "
            "trace, because generators omit that data by design. A damaged capture that lost its attributes "
            "looks the same, so a use case that needs measured data grades this rule as an error; the others read "
            "it as information."
        ),
    )
    def no_capture_evidence(self, index: TraceIndex) -> list[Hit]:
        """Report a trace that reads as generated."""
        if index.error or not index.total or index.origin is not TraceOrigin.SYNTHETIC:
            return []
        return [Hit(self.MET014, [], {})]

    @staticmethod
    def type_name(node_type: int) -> str:
        """Return the schema name of a node type, or its number if unknown."""
        value = NodeType.DESCRIPTOR.values_by_number.get(node_type)
        return value.name if value else str(node_type)
