"""TimingRules judges the durations and start times of a captured trace."""

from itertools import product
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMM_COLL_NODE, COMP_NODE, METADATA_NODE, Node
from chakra.src.linter import linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.index_builder import TraceIndex
from chakra.src.linter.rule_config import apply_overrides
from chakra.src.linter.timing_rules import CHECKED_TYPES, TimingRules
from families import node, write_trace


def write_timing_trace(path: Path, durations: list[tuple[int, int]], captured: bool = True) -> Path:
    """Write nodes from (type, duration) pairs; captured traces get a header."""
    nodes = [node(i, kind, micros) for i, (kind, micros) in enumerate(durations, 1)]
    return write_trace(path, nodes, None if captured else [])


def timing_gaps(tmp_path: Path, durations, captured: bool = True, disabled: tuple[str, ...] = ()) -> set[tuple]:
    """Return timing gaps as {(rule, node type)}."""
    rules = apply_overrides(shipped_rules(), [f"{rule}.enabled=false" for rule in disabled])
    result = linter.lint_trace(write_timing_trace(tmp_path / "t.et", durations, captured), rules)
    return {(g.rule, g.node_type) for g in result.gaps if g.rule in {"TIM001", "TIM002", "TIM003"}}


def mix_durations(zeros: int, total: int, node_type: int = COMP_NODE) -> list[tuple[int, int]]:
    """Return `total` nodes of one type, the first `zeros` with no duration."""
    return [(node_type, 0 if i < zeros else 5) for i in range(total)]


def test_all_zero_is_absent_at_trace_level(tmp_path) -> None:
    assert timing_gaps(tmp_path, mix_durations(10, 10)) == {("TIM001", None)}


def test_majority_zero_is_absent_at_trace_level(tmp_path) -> None:
    mixed = [(COMP_NODE, 0)] * 3 + [(COMP_NODE, 5)] * 2 + [(COMM_COLL_NODE, 5)] * 5
    # 3 of 10 zero, below the bar, but COMP is not entirely zero either
    assert timing_gaps(tmp_path, mixed) == {("TIM002", None)}
    assert timing_gaps(tmp_path, mix_durations(6, 10)) == {("TIM001", None)}


def test_type_wholly_zero_reports_that_type_only(tmp_path) -> None:
    # Per-type finding replaces the trace-level partial finding
    durations = [(COMP_NODE, 0)] * 3 + [(COMM_COLL_NODE, 5)] * 7
    assert timing_gaps(tmp_path, durations) == {("TIM001", COMP_NODE)}


def test_partial_share_between_the_bars(tmp_path) -> None:
    assert timing_gaps(tmp_path, mix_durations(1, 10)) == {("TIM002", None)}


def test_healthy_trace_reports_nothing(tmp_path) -> None:
    assert timing_gaps(tmp_path, mix_durations(1, 100)) == set()


def test_synthetic_all_zero_is_unknown(tmp_path) -> None:
    assert timing_gaps(tmp_path, mix_durations(10, 10), captured=False) == {("TIM003", None)}
    assert timing_gaps(tmp_path, mix_durations(5, 10), captured=False) == set()


def test_disabled_type_rule_still_suppresses_partial(tmp_path) -> None:
    durations = [(COMP_NODE, 0)] * 3 + [(COMM_COLL_NODE, 5)] * 7
    assert timing_gaps(tmp_path, durations, disabled=("TIM001",)) == set()


def test_metadata_node_is_not_judged(tmp_path) -> None:
    meta = [(METADATA_NODE, 0)]
    # One untimed metadata node does not make a timed trace partial
    assert timing_gaps(tmp_path, meta + [(COMP_NODE, 5)] * 9) == set()
    # Metadata plus all-zero nodes still reports absence, over the real nodes
    assert timing_gaps(tmp_path, meta + mix_durations(10, 10)) == {("TIM001", None)}
    # A trace of metadata alone has no nodes to judge
    assert timing_gaps(tmp_path, meta) == set()


@pytest.mark.parametrize("rule", ["TIM001", "TIM002", "TIM003"])
def test_family_owns_the_timing_rules(rule) -> None:
    assert rule in TimingRules.checks


# --- Exhaustive checks: every small trace shape against the rule text ---

OTHER = 99  # a node type outside CHECKED_TYPES


def run_timing(synthetic: bool, groups: dict[int, tuple[int, int]], disabled: frozenset[str] = frozenset()) -> list:
    """Feed {type: (nodes, zero-duration nodes)} to the family; return hits."""
    family = TimingRules(disabled)
    index = TraceIndex(header={} if synthetic else {"pid": 1}, stored=TimingRules.stored_attrs)
    node_id = 0
    for node_type, (count, zeros) in groups.items():
        index.type_counts[node_type] = count
        for i in range(count):
            node_id += 1
            family.add(
                Node(id=node_id, type=node_type, duration_micros=0 if i < zeros else 5, start_time_micros=1), index
            )
    index.total = node_id
    return family.finish(index) if node_id else []


def timing_spec(synthetic: bool, groups: dict[int, tuple[int, int]]) -> set[tuple[str, int | None]]:
    """State the findings the rule descriptions require."""
    total = sum(n for n, _ in groups.values())
    zero = sum(z for _, z in groups.values())
    if synthetic:
        # TIM003: a generated trace with zero duration on every node
        return {("TIM003", None)} if zero == total else set()
    found: set[tuple[str, int | None]] = set()
    # TIM001: a checked type whose nodes all lack duration, unless the
    # whole trace lacks it, which reports once at trace level
    # A type below 5% of the nodes does not count
    typed = {
        t for t, (n, z) in groups.items() if t in CHECKED_TYPES and n and z == n and zero != total and n / total > 0.05
    }
    found |= {("TIM001", t) for t in typed}
    # TIM001: most or all nodes lack duration; TIM002: 5% to 50% do
    if zero == total or (not typed and zero / total > 0.5):
        found.add(("TIM001", None))
    elif not typed and zero / total > 0.05:
        found.add(("TIM002", None))
    return found


def timing_shapes(counts: dict[int, list[int]]):
    """Yield every {type: (nodes, zeros)} over the given node counts."""
    options = [[(t, (n, z)) for n in ns for z in range(n + 1)] for t, ns in counts.items()]
    for combo in product(*options):
        groups = {t: nz for t, nz in combo if nz[0]}
        if groups:
            yield groups


@pytest.mark.parametrize("synthetic", [False, True])
def test_every_small_shape_matches_the_spec(synthetic) -> None:
    # Up to 3 nodes of each of 3 types; reaches the 50% boundary
    for groups in timing_shapes({COMP_NODE: [0, 1, 2, 3], COMM_COLL_NODE: [0, 1, 2, 3], OTHER: [0, 1, 2, 3]}):
        hits = {(h.rule, h.node_type) for h in run_timing(synthetic, groups)}
        assert hits == timing_spec(synthetic, groups), groups


@pytest.mark.parametrize("synthetic", [False, True])
def test_every_ratio_around_the_bars_matches_the_spec(synthetic) -> None:
    # 20, 40 and 100 nodes put exact 5% and 50% shares in reach
    for groups in timing_shapes({COMP_NODE: [1, 20, 40, 100], COMM_COLL_NODE: [0, 1, 20]}):
        hits = {(h.rule, h.node_type) for h in run_timing(synthetic, groups)}
        assert hits == timing_spec(synthetic, groups), groups


def test_hits_carry_their_counts_and_totals() -> None:
    groups = {COMP_NODE: (4, 4), COMM_COLL_NODE: (6, 0)}
    (hit,) = run_timing(False, groups)
    assert (hit.rule, hit.node_type, hit.values) == ("TIM001", COMP_NODE, {"count": 4, "total": 4})
    (hit,) = run_timing(False, {COMP_NODE: (10, 6)})
    assert (hit.rule, hit.values) == ("TIM001", {"count": 6, "total": 10})
    (hit,) = run_timing(False, {COMP_NODE: (10, 1)})
    assert (hit.rule, hit.values) == ("TIM002", {"count": 1, "total": 10})


def test_timing_sample_ids_keep_first_two_then_latest() -> None:
    (hit,) = run_timing(False, {COMP_NODE: (10, 6)})
    assert hit.ids == [1, 2, 6]
    (hit,) = run_timing(False, {COMP_NODE: (3, 1), COMM_COLL_NODE: (3, 0)})
    assert hit.ids == [1]


def test_at_most_one_trace_level_hit() -> None:
    for synthetic in (False, True):
        for groups in timing_shapes({COMP_NODE: [0, 1, 2, 3], COMM_COLL_NODE: [0, 1, 2, 3]}):
            levels = [h for h in run_timing(synthetic, groups) if h.node_type is None]
            assert len(levels) <= 1, groups


@pytest.mark.parametrize("off", ["TIM001", "TIM002", "TIM003"])
def test_disabled_timing_rule_emits_nothing_and_changes_no_other(off) -> None:
    for synthetic in (False, True):
        for groups in timing_shapes({COMP_NODE: [0, 1, 2, 3], COMM_COLL_NODE: [0, 1, 2, 3]}):
            hits = {(h.rule, h.node_type) for h in run_timing(synthetic, groups, frozenset({off}))}
            assert hits == {h for h in timing_spec(synthetic, groups) if h[0] != off}, (off, groups)


# --- Start time rule TIM004 ---


def start_gaps(tmp_path: Path, starts: list[int], captured: bool = True) -> list:
    """Return the TIM004 gaps of nodes with the given start times."""
    nodes = [node(i, start=start) for i, start in enumerate(starts, 1)]
    path = write_trace(tmp_path / "s.et", nodes, None if captured else [])
    return [g for g in linter.lint_trace(path).gaps if g.rule == "TIM004"]


def test_zero_start_time_is_reported(tmp_path) -> None:
    assert len(start_gaps(tmp_path, [0, 7, 0])) == 1


def test_nonzero_start_times_report_nothing(tmp_path) -> None:
    assert start_gaps(tmp_path, [3, 7]) == []


def test_synthetic_trace_is_exempt_from_start_time(tmp_path) -> None:
    assert start_gaps(tmp_path, [0, 0], captured=False) == []


# --- Device durations and the bars of a single type ---


def device_hits(kernel_zero: int, kernels: int = 20, hosts: int = 80, host_zero: int = 0) -> set[tuple]:
    """Feed host compute nodes and device kernels (stream 7); return {(rule, type)}."""
    family = TimingRules()
    index = TraceIndex(header={"pid": 1}, stored=TimingRules.stored_attrs)
    index.values["stream"] = {}
    for i in range(hosts + kernels):
        device = i >= hosts
        zero = i - hosts < kernel_zero if device else i < host_zero
        if device:
            index.values["stream"][i + 1] = 7
        index.type_counts[COMP_NODE] += 1
        family.add(Node(id=i + 1, type=COMP_NODE, duration_micros=0 if zero else 5, start_time_micros=1), index)
    index.total = hosts + kernels
    return {(h.rule, h.node_type) for h in family.finish(index)}


def test_every_device_kernel_without_duration_is_absent_timing() -> None:
    assert device_hits(kernel_zero=20) == {("TIM001", None)}
    # Healthy: a partial gap on the device is only partial
    assert device_hits(kernel_zero=3) == set()
    assert device_hits(kernel_zero=10) == {("TIM002", None)}


def test_a_single_untimed_node_of_a_small_type_leaves_a_trace_healthy(tmp_path) -> None:
    durations = [(COMP_NODE, 5)] * 99 + [(COMM_COLL_NODE, 0)]
    assert timing_gaps(tmp_path, durations) == set()


def test_a_trace_in_which_no_node_has_a_start_time_is_not_reported(tmp_path) -> None:
    # The PyTorch converter never writes start_time_micros
    assert start_gaps(tmp_path, [0, 0, 0]) == []
