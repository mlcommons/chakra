"""
Directed Acyclic Graph rules fed by the single pass over a trace.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

from collections.abc import Iterable, Mapping
from itertools import chain

from chakra.schema.protobuf.et_def_pb2 import Node

from .index_builder import TraceIndex
from .rule_config import ERROR
from .rule_family import Hit, RuleFamily, rule
from .sampling import Samples, tally


class DagRules(RuleFamily):
    """Duplicate IDs, dangling, self and repeated dependencies, cycles."""

    prefix = "DAG"
    placeholders = {"field": "Dependency field that holds the cycle: ctrl_deps or data_deps."}

    # Rule IDs; each names the `@rule` that declares it
    DAG001 = "DAG001"  # duplicate node ID
    DAG002 = "DAG002"  # dependency on a missing node
    DAG003 = "DAG003"  # node depends on itself
    DAG004 = "DAG004"  # repeated dependency ID
    DAG005 = "DAG005"  # dependency cycle
    DAG006 = "DAG006"  # cycle that needs both dependency fields

    @staticmethod
    def pending_counts(deps: Mapping[int, tuple[int, ...]]) -> dict[int, int]:
        """
        Run Kahn's algorithm; return the parents each node still waits on.

        `deps` maps each node ID to its parent IDs in one field. Parents that are
        missing or equal to the node are ignored; other rules report them.
        A node left waiting is in or behind a cycle.
        """
        pending: dict[int, int] = {}
        children: dict[int, list[int]] = {}
        for node_id, parents in deps.items():
            # One pass keeps the waiting count and the reverse edges together
            valid = [p for p in parents if p != node_id and p in deps]
            pending[node_id] = len(valid)
            for parent in valid:
                if parent in children:
                    children[parent].append(node_id)
                else:
                    children[parent] = [node_id]
        ready = [n for n, count in pending.items() if count == 0]
        while ready:
            for child in children.get(ready.pop(), ()):
                pending[child] -= 1
                if pending[child] == 0:
                    ready.append(child)
        return pending

    def count_blocked(self, deps: Mapping[int, tuple[int, ...]]) -> tuple[int, list[int]]:
        """Count the nodes in or behind a cycle; return (count, sample node IDs)."""
        return tally((n, count > 0) for n, count in self.pending_for(deps).items())

    def pending_for(self, deps: Mapping[int, tuple[int, ...]]) -> dict[int, int]:
        """Return `pending_counts` of one field graph, run once per graph."""
        cached = self._pending.get(id(deps))
        # The identity check guards against an ID that a freed graph left behind
        if cached is None or cached[0] is not deps:
            cached = self._pending[id(deps)] = (deps, self.pending_counts(deps))
        return cached[1]

    def blocked_set(self, deps: Mapping[int, tuple[int, ...]]) -> set[int]:
        """Return the nodes in or behind a cycle."""
        return {n for n, count in self.pending_for(deps).items() if count > 0}

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Start with no self-references and no repeated dependencies."""
        super().__init__(disabled)
        # Kahn results by graph identity; DAG005 and DAG006 share them
        self._pending: dict[int, tuple[Mapping[int, tuple[int, ...]], dict[int, int]]] = {}
        self.self_refs = 0
        self.self_ids = Samples()
        self.dup_edges = 0
        self.dup_edge_ids = Samples()
        # A dependency on a higher ID; without one a graph cannot hold a cycle
        self.forward_ctrl = False
        self.forward_data = False

    def add(self, node: Node, index: TraceIndex) -> None:
        """Count a node that lists itself or repeats a parent in one field."""
        # A node with no dependencies breaks neither rule
        if not (node.ctrl_deps or node.data_deps):
            return
        node_id = node.id
        self.forward_ctrl |= bool(node.ctrl_deps) and max(node.ctrl_deps) > node_id
        self.forward_data |= bool(node.data_deps) and max(node.data_deps) > node_id
        if self.DAG003 in self.enabled and (node_id in node.ctrl_deps or node_id in node.data_deps):
            self.self_refs += 1
            self.self_ids.keep(node_id)
        # Same ID in both fields is valid; repeats within one field are not
        if self.DAG004 in self.enabled and any(len(set(d)) != len(d) for d in (node.ctrl_deps, node.data_deps)):
            self.dup_edges += 1
            self.dup_edge_ids.keep(node_id)

    @rule(
        DAG001,
        name="dag-duplicate-node",
        severity=ERROR,
        message="node ID reuses an earlier node ID",
        description="Two or more nodes share one ID. Dependencies become ambiguous, so the graph cannot be trusted.",
    )
    def duplicate_nodes(self, index: TraceIndex) -> list[Hit]:
        """Report node IDs that appear more than once."""
        ids = Samples()
        for node_id in index.duplicate_ids:
            ids.keep(node_id)
        return [Hit(self.DAG001, ids, {"count": len(index.duplicate_ids)})] if ids else []

    @rule(
        DAG002,
        name="dag-dangling-dep",
        severity=ERROR,
        message="node references a missing node",
        noun=("dependency", "dependencies"),
        description=(
            "A node depends on an ID that no node carries. The rule checks every ID in both ctrl_deps and "
            "data_deps. Dependency 0 is excluded because it marks a root node: the converter writes it on the "
            "thread roots of real traces. The report shows the number of dangling dependencies. The missing "
            "parent breaks execution order."
        ),
    )
    def dangling_deps(self, index: TraceIndex) -> list[Hit]:
        """Report dependencies on IDs that no node carries."""
        edges = index.ctrl_deps
        # Dependency 0 marks a root node with no parent, not a real node
        dangling, ids = tally(
            (n, sum(bool(p) and p not in edges for p in chain(ctrl, index.data_deps[n]))) for n, ctrl in edges.items()
        )
        return [Hit(self.DAG002, ids, {"count": dangling})] if dangling else []

    @rule(
        DAG003,
        name="dag-self-dep",
        severity=ERROR,
        message="node references itself",
        description=(
            "A node lists its own ID as a dependency. The node can never become ready, so replay and simulation stall."
        ),
    )
    def self_deps(self, index: TraceIndex) -> list[Hit]:
        """Report nodes that list their own ID as a dependency."""
        return [Hit(self.DAG003, self.self_ids, {"count": self.self_refs})] if self.self_refs else []

    @rule(
        DAG004,
        name="dag-duplicate-dep",
        severity=ERROR,
        message="repeated dependency ID within ctrl_deps or within data_deps",
        description=(
            "A node repeats the same parent within ctrl_deps or within data_deps. The same parent once in "
            "each field is valid. The cycle check (DAG005) accepts a repeat, so the defect would pass "
            "unnoticed. A repeat signals a generator defect."
        ),
    )
    def repeated_deps(self, index: TraceIndex) -> list[Hit]:
        """Report nodes that repeat a parent within one field."""
        return [Hit(self.DAG004, self.dup_edge_ids, {"count": self.dup_edges})] if self.dup_edges else []

    @rule(
        DAG005,
        name="dag-cycle",
        severity=ERROR,
        message="in or blocked by a {field} cycle",
        description=(
            "Nodes form a dependency loop within ctrl_deps or within data_deps. The count includes nodes "
            "blocked behind the loop through the same field; a node that waits on the loop only through "
            "the other field is not counted. A cyclic graph has no valid execution order."
        ),
    )
    def cycles(self, index: TraceIndex) -> list[Hit]:
        """Report nodes in or behind a cycle; each field is its own graph."""
        hits: list[Hit] = []
        graphs = (
            ("ctrl_deps", index.ctrl_deps, self.forward_ctrl),
            ("data_deps", index.data_deps, self.forward_data),
        )
        for name, deps, forward in graphs:
            # Every parent ID below its child ID leaves no way to close a loop
            if not forward:
                continue
            stuck, ids = self.count_blocked(deps)
            if stuck:
                hits.append(Hit(self.DAG005, ids, {"count": stuck, "field": name}))
        return hits

    @rule(
        DAG006,
        name="dag-mixed-cycle",
        severity=ERROR,
        message="in or blocked by a cycle that needs both ctrl_deps and data_deps",
        description=(
            "Nodes form a loop only when ctrl_deps and data_deps count as one set of parent edges, such as "
            "node 1 with ctrl_deps [2] and node 2 with data_deps [1]. Neither field loops alone, so DAG005 "
            "stays silent. A consumer that waits on both fields deadlocks, so the trace is unusable for it. "
            "A loop inside one field reports under DAG005 only."
        ),
    )
    def mixed_cycles(self, index: TraceIndex) -> list[Hit]:
        """Report nodes in or behind a loop that spans both fields."""
        # Without a forward dependency in either field no loop can close
        if not (self.forward_ctrl or self.forward_data):
            return []
        # A loop within one field is DAG005's: leave its nodes out, so that an
        # independent mixed loop still reports
        single: set[int] = set()
        for deps in (index.ctrl_deps, index.data_deps):
            single |= self.blocked_set(deps)
        both = {
            n: tuple(p for p in (*ctrl, *index.data_deps.get(n, ())) if p not in single)
            for n, ctrl in index.ctrl_deps.items()
            if n not in single
        }
        # The merged graph is used once, so it stays out of the cache
        stuck, ids = tally((n, c > 0) for n, c in self.pending_counts(both).items())
        return [Hit(self.DAG006, ids, {"count": stuck})] if stuck else []
