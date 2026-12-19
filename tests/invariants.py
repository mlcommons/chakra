from collections import deque
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from chakra.schema.protobuf.et_def_pb2 import GlobalMetadata
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd


@dataclass(frozen=True)
class TraceSummary:
    metadata: GlobalMetadata
    nodes: list[ChakraNode]


def read_et_trace(path: Path | str) -> TraceSummary:
    """Decode GlobalMetadata and all Node messages from a plain or gzipped .et file."""
    et = openFileRd(str(path))
    try:
        metadata = GlobalMetadata()
        assert decodeMessage(et, metadata), f"{path}: missing GlobalMetadata header"
        nodes: list[ChakraNode] = []
        node = ChakraNode()
        while decodeMessage(et, node):
            nodes.append(node)
            node = ChakraNode()
    finally:
        et.close()
    return TraceSummary(metadata=metadata, nodes=nodes)


def _assert_acyclic_data_deps(nodes: list[ChakraNode], source: Path | str) -> None:
    in_degree: dict[int, int] = {node.id: 0 for node in nodes}
    dependents: dict[int, list[int]] = {node.id: [] for node in nodes}
    for node in nodes:
        unique_deps = set(node.data_deps)
        in_degree[node.id] = len(unique_deps)
        for dep in unique_deps:
            dependents[dep].append(node.id)

    queue: deque[int] = deque(node_id for node_id, deg in in_degree.items() if deg == 0)
    visited = 0
    while queue:
        current = queue.popleft()
        visited += 1
        for dependent in dependents[current]:
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    if visited != len(nodes):
        cyclic_ids = sorted(node_id for node_id, deg in in_degree.items() if deg > 0)
        raise AssertionError(f"{source}: data_deps contains a cycle involving node ids {cyclic_ids[:10]}")


def assert_valid_et_trace(
    path: Path | str,
    *,
    allow_external_ctrl_dep_ids: Collection[int] = (0,),
    min_nodes: int = 1,
    require_data_deps: bool = False,
) -> TraceSummary:
    """Validate structural protobuf and DAG invariants on a .et trace file."""
    summary = read_et_trace(path)
    nodes = summary.nodes
    assert len(nodes) >= min_nodes, f"{path}: expected at least {min_nodes} node(s), got {len(nodes)}"

    seen_ids: set[int] = set()
    duplicate_ids: list[int] = []
    for node in nodes:
        if node.id in seen_ids:
            duplicate_ids.append(node.id)
        seen_ids.add(node.id)
    assert not duplicate_ids, f"{path}: duplicate node ids {sorted(set(duplicate_ids))[:10]}"

    empty_meta_attrs = [index for index, attr in enumerate(summary.metadata.attr) if not attr.name]
    assert not empty_meta_attrs, f"{path}: GlobalMetadata has empty attribute name at indices {empty_meta_attrs[:10]}"

    empty_node_attrs = [(node.id, index) for node in nodes for index, attr in enumerate(node.attr) if not attr.name]
    assert not empty_node_attrs, f"{path}: node attribute(s) with empty name {empty_node_attrs[:10]}"

    dangling_data = [(node.id, dep) for node in nodes for dep in node.data_deps if dep not in seen_ids]
    assert not dangling_data, f"{path}: dangling data_deps (node_id, dep_id): {dangling_data[:10]}"

    if require_data_deps:
        assert any(node.data_deps for node in nodes), f"{path}: expected at least one data_dep edge"

    allowed_ctrl_ids = seen_ids | set(allow_external_ctrl_dep_ids)
    dangling_ctrl = [(node.id, dep) for node in nodes for dep in node.ctrl_deps if dep not in allowed_ctrl_ids]
    assert not dangling_ctrl, f"{path}: dangling ctrl_deps (node_id, dep_id): {dangling_ctrl[:10]}"

    _assert_acyclic_data_deps(nodes, path)
    return summary
