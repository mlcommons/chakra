"""KinetoRules judges the device links of a captured trace."""

from itertools import product

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, Node
from chakra.src.linter.kineto_rules import KinetoRules
from families import node, run

# A node: None (no stream data) or (stream, duration, parent IDs)
STREAMS = (0, 3)
DURATIONS = (0, 5)
PARENTS = ((), (1,), (9,), (1, 2))
NODE_OPTIONS = [None, *product(STREAMS, DURATIONS, PARENTS)]


def build(options: list) -> list:
    """Make nodes 1..n; a captured trace's host parent is node 1."""
    nodes = []
    for node_id, option in enumerate(options, 1):
        if option is None:
            nodes.append(node(node_id, duration=5))
        else:
            stream, duration, parents = option
            built = node(node_id, duration=duration, stream=stream)
            built.ctrl_deps.extend(parents)
            nodes.append(built)
    return nodes


def spec(options: list, header: bool) -> dict[str, int | None]:
    """State the findings the rule descriptions require."""
    streamed = [o for o in options if o is not None]
    # No capture marker, no PyTorch attribute, no stream: a generated trace
    if not header and not streamed:
        return {}
    ids = set(range(1, len(options) + 1))
    # Device nodes are those off the default stream; the rest are host nodes
    device = {i: o[2] for i, o in enumerate(options, 1) if o is not None and o[0] != 0}
    # A trace without a device node holds no device data, whatever streams it names
    if not device:
        return {"KIN001": None}
    found: dict[str, int | None] = {}
    host = ids - device.keys()
    orphans = sum(not any(p in host for p in parents) for parents in device.values())
    multi = sum(sum(p in host for p in parents) > 1 for parents in device.values())
    if orphans:
        found["KIN002"] = orphans
    if multi:
        found["KIN003"] = multi
    return found


def hits_of(options: list, header: bool) -> dict[str, int | None]:
    """Run the family; return {rule: count}."""
    hits, _ = run(KinetoRules(), build(options), {"pid": 1} if header else {})
    return {h.rule: h.values.get("count") for h in hits}


@pytest.mark.parametrize("header", [False, True])
def test_every_small_trace_matches_the_spec(header) -> None:
    for length in (1, 2, 3):
        pool = NODE_OPTIONS if length < 3 else NODE_OPTIONS[::3]
        for options in product(pool, repeat=length):
            assert hits_of(list(options), header) == spec(list(options), header), options


def test_a_host_only_trace_is_unlinked_even_when_every_node_names_stream_zero() -> None:
    # The converter writes stream 0 on every CPU operator
    assert hits_of([(0, 5, ()), (0, 5, (1,))], True) == {"KIN001": None}


def test_a_device_node_under_a_device_node_has_no_host_parent() -> None:
    options = [(0, 5, ()), (3, 5, (1,)), (3, 5, (2,))]
    hits, _ = run(KinetoRules(), build(options), {"pid": 1})
    assert {h.rule: h.ids for h in hits} == {"KIN002": [3]}


def test_parent_defects_do_not_depend_on_durations() -> None:
    for duration in (0, 5):
        assert hits_of([(3, duration, (9,))], True) == {"KIN002": 1}
        assert hits_of([(3, duration, (2, 3)), (0, duration, ()), (0, duration, ())], True) == {"KIN003": 1}


def test_sample_ids_for_each_rule() -> None:
    hits, _ = run(KinetoRules(), build([None, None]), {"pid": 1})
    assert hits[0].ids == [1, 2]
    hits, _ = run(KinetoRules(), build([(3, 0, (9,)), (3, 0, (9,))]), {"pid": 1})
    assert {h.rule: h.ids for h in hits} == {"KIN002": [1, 2]}


@pytest.mark.parametrize("off", ["KIN001", "KIN002", "KIN003"])
def test_disabled_rule_emits_nothing(off) -> None:
    for options in ([None], [(3, 0, (1, 2)), (3, 0, (9,))]):
        hits, _ = run(KinetoRules({off}), build(options), {"pid": 1})
        want = {k: v for k, v in spec(options, True).items() if k != off}
        assert {h.rule: h.values.get("count") for h in hits} == want


def legacy_device(node_id: int) -> Node:
    """Build a device node as a converter before the stream attribute wrote it."""
    return node(node_id, COMP_NODE, 7, "kernel", is_cpu_op=False)


def test_device_nodes_without_a_stream_attribute_are_named_not_called_no_device_data() -> None:
    hits = {h.rule: h for h in run(KinetoRules(), [node(1, is_cpu_op=True), legacy_device(2), legacy_device(3)])[0]}
    assert set(hits) == {"KIN004"}
    assert hits["KIN004"].values["count"] == 2


def test_a_cpu_only_capture_still_reports_no_device_data() -> None:
    assert {h.rule for h in run(KinetoRules(), [node(1, is_cpu_op=True)])[0]} == {"KIN001"}
