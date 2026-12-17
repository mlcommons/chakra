"""Rules for corrupt communication values and inconsistent timing of captured traces."""

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    COMM_COLL_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    AttributeProto,
    Node,
)
from chakra.src.linter.comm_rules import CommRules
from chakra.src.linter.timing_rules import MAX_NODE_MICROS, TimingRules
from families import node, run

COLL = {"comm_type": 1, "comm_size": 8, "pg_name": "g"}
P2P = {"comm_size": 8, "comm_src": 0, "comm_dst": 1}


def comm_hits(*nodes: Node) -> dict[str, int]:
    """Run the comm family; return {rule: count} without the informational COM009."""
    hits, _ = run(CommRules(), list(nodes))
    return {h.rule: h.values["count"] for h in hits if h.rule != "COM009"}


def timing_hits(*nodes: Node, header: dict[str, object] | None = None) -> dict[str, int]:
    """Run the timing family; return {rule: count}."""
    hits, _ = run(TimingRules(), list(nodes), header)
    return {h.rule: h.values["count"] for h in hits}


def with_deps(built: Node, ctrl: tuple[int, ...] = (), data: tuple[int, ...] = ()) -> Node:
    """Give a node dependencies."""
    built.ctrl_deps.extend(ctrl)
    built.data_deps.extend(data)
    return built


# --- Communication -------------------------------------------------------


def test_string_comm_size_counts_as_missing() -> None:
    mistyped = node(1, COMM_COLL_NODE, **{**COLL, "comm_size": "1048576"})
    assert comm_hits(mistyped) == {"COM003": 1}


def test_string_comm_type_counts_as_missing() -> None:
    mistyped = node(1, COMM_COLL_NODE, **{**COLL, "comm_type": "ALL_REDUCE"})
    assert comm_hits(mistyped) == {"COM002": 1}


def test_absent_size_is_not_counted_twice() -> None:
    absent = node(1, COMM_COLL_NODE, comm_type=1, pg_name="g")
    assert comm_hits(absent) == {"COM003": 1}


@pytest.mark.parametrize(("size", "flagged"), [(1 << 50, False), ((1 << 50) + 1, True), (1 << 62, True)])
def test_size_above_one_pebibyte_is_implausible(size: int, flagged: bool) -> None:
    built = node(1, COMM_COLL_NODE, **{**COLL, "comm_size": size})
    assert comm_hits(built) == ({"COM011": 1} if flagged else {})


@pytest.mark.parametrize("peer", ["comm_src", "comm_dst"])
def test_negative_peer_rank_is_flagged(peer: str) -> None:
    src, dst = (-5, 1) if peer == "comm_src" else (0, -5)
    built = node(1, COMM_SEND_NODE, comm_size=8, comm_src=src, comm_dst=dst)
    assert comm_hits(built) == {"COM012": 1}


def test_peer_of_any_integer_kind_is_read() -> None:
    built = node(1, COMM_SEND_NODE, comm_size=8, comm_src=0, comm_dst=1)
    built.attr.remove(next(a for a in built.attr if a.name == "comm_dst"))
    built.attr.append(AttributeProto(name="comm_dst", int32_val=-5))
    assert comm_hits(built) == {"COM012": 1}


def test_valid_peers_and_unpaired_send_are_clean() -> None:
    # One trace holds one rank, so a send without a receive is legitimate
    assert comm_hits(node(1, COMM_SEND_NODE, comm_size=8, comm_src=0, comm_dst=1)) == {}


# --- Timing --------------------------------------------------------------


def test_start_before_dependency_is_flagged() -> None:
    parent = node(1, start=1000)
    child = with_deps(node(2, start=500), data=(1,))
    assert timing_hits(parent, child) == {"TIM005": 1}


def test_start_before_ctrl_parent_is_flagged() -> None:
    parent = node(1, start=1000)
    child = with_deps(node(2, start=999), ctrl=(1,))
    assert timing_hits(parent, child) == {"TIM005": 1}


def test_start_at_or_after_dependency_is_clean() -> None:
    parent = node(1, start=1000)
    same = with_deps(node(2, start=1000), data=(1,))
    later = with_deps(node(3, start=1001), ctrl=(1,))
    assert timing_hits(parent, same, later) == {}


def test_dependency_without_start_time_is_skipped() -> None:
    # TIM004 reports a missing start; ordering cannot judge it
    parent = node(1, start=0)
    child = with_deps(node(2, start=500), data=(1,))
    assert "TIM005" not in timing_hits(parent, child, node(3, start=7))


def test_forward_dependency_is_compared_too() -> None:
    early = with_deps(node(1, start=100), data=(2,))
    late = node(2, start=900)
    assert timing_hits(early, late) == {"TIM005": 1}


def test_start_after_finish_ts_is_flagged() -> None:
    header: dict[str, object] = {"pid": 1, "finish_ts": 10_000}
    assert timing_hits(node(1, start=10_001), node(2, start=10_000), header=header) == {"TIM006": 1}


def test_start_after_finish_is_clean_without_finish_ts() -> None:
    assert timing_hits(node(1, start=10**9)) == {}


def test_duration_above_one_day_is_flagged() -> None:
    assert timing_hits(node(1, duration=MAX_NODE_MICROS + 1), node(2)) == {"TIM007": 1}
    assert timing_hits(node(1, duration=MAX_NODE_MICROS), node(2)) == {}


def test_capture_window_does_not_limit_duration() -> None:
    # Real traces carry a window shorter than their longest node
    header: dict[str, object] = {"pid": 1, "start_ts": 1000, "finish_ts": 1713}
    assert timing_hits(node(1, duration=11_367), header=header) == {}


def test_synthetic_trace_is_exempt() -> None:
    header: dict[str, object] = {}
    huge = with_deps(node(2, COMP_NODE, duration=MAX_NODE_MICROS * 2, start=1), data=(1,))
    assert timing_hits(node(1, start=100), huge, header=header) == {}
