"""Helpers that build small generated traces and feed them to the linter."""

from collections.abc import Sequence
from functools import cache
from pathlib import Path

from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, AttributeProto, GlobalMetadata, Node
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.index_builder import IndexBuilder, TraceIndex
from chakra.src.linter.messages import Messages, rule_messages
from chakra.src.linter.rule_family import Hit, RuleFamily
from chakra.src.third_party.utils.protolib import encodeMessage


@cache
def default_messages() -> Messages:
    """Return the templates of the shipped rules, built once."""
    return rule_messages(shipped_rules())


def attr(name: str, value: object) -> AttributeProto:
    """Build an attribute whose value field follows the Python type."""
    if isinstance(value, bool):
        return AttributeProto(name=name, bool_val=value)
    if isinstance(value, str):
        return AttributeProto(name=name, string_val=value)
    return AttributeProto(name=name, int64_val=value)


def node(
    node_id: int, node_type: int = COMP_NODE, duration: int = 5, name: str = "n", start: int = 1, **attrs: object
) -> Node:
    """Build a node; keyword arguments become attributes."""
    built = Node(id=node_id, name=name, type=node_type, duration_micros=duration, start_time_micros=start)
    built.attr.extend(attr(k, v) for k, v in attrs.items())
    return built


def run(
    family: RuleFamily,
    nodes: list[Node],
    header: dict[str, object] | None = None,
    others: Sequence[RuleFamily] = (),
) -> tuple[list[Hit], TraceIndex]:
    """Feed nodes to the family through a builder; return its hits and index.

    `others` also read the nodes, so the index holds the attribute facts they declare.
    """
    builder = IndexBuilder(Path("t.et"), families=[family, *others])
    builder.index.header = {"pid": 1} if header is None else header
    for built in nodes:
        builder.add(built)
    index = builder.index
    index.total = index.type_counts.total()
    return family.finish(index), index


def write_trace(
    path: Path,
    nodes: list[Node],
    meta: list[AttributeProto] | None = None,
    version: str = "",
) -> Path:
    """Write a trace file; default metadata is a captured header (pid=1)."""
    header = [AttributeProto(name="pid", uint64_val=1)] if meta is None else meta
    with path.open("wb") as handle:
        encodeMessage(handle, GlobalMetadata(version=version, attr=header))
        for built in nodes:
            encodeMessage(handle, built)
    return path
