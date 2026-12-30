"""The family base class: self-merging state, declared placeholders, trace origin."""

from dataclasses import replace

import pytest
from chakra.src.linter import rule_family
from chakra.src.linter.dag_rules import DagRules
from chakra.src.linter.index_builder import IndexBuilder
from chakra.src.linter.kineto_rules import KinetoRules
from chakra.src.linter.origin import TraceOrigin, infer_origin
from chakra.src.linter.sampling import SampleMap, Samples
from families import node, run


def probe(prefix: str, rule_id: str, **body: object) -> type[rule_family.RuleFamily]:
    """Build a family with one rule and the given class attributes."""
    check = rule_family.rule(
        rule_id, name=f"{prefix.lower()}-probe", severity="error", message="m", description="Probe rule."
    )(lambda self, index: [])
    return type("Probe", (rule_family.RuleFamily,), {"prefix": prefix, "check": check, **body})


def test_samples_merge_like_one_pass() -> None:
    whole, early, late = Samples(), Samples(), Samples()
    for node_id in range(1, 9):
        whole.keep(node_id)
        (early if node_id <= 4 else late).keep(node_id)
    early.merge(late)
    assert early == whole == [1, 2, 8]


def test_sample_map_merges_per_key() -> None:
    mine, theirs = SampleMap(), SampleMap()
    mine.add("a", 1)
    theirs.add("a", 2)
    theirs.add("b", 3)
    mine.merge(theirs)
    assert mine == {"a": [1, 2], "b": [3]}


def test_family_merge_folds_every_accumulator() -> None:
    early, late = DagRules(), DagRules()
    early.self_refs, late.self_refs = 1, 2
    late.forward_data = True
    late.self_ids.keep(9)
    early.merge(late)
    assert (early.self_refs, early.forward_data, early.self_ids) == (3, True, [9])


def test_family_merge_skips_underscore_state_and_rejects_unknown_types() -> None:
    early, late = DagRules(), DagRules()
    early._cache, late._cache = "kept", "ignored"
    early.merge(late)
    assert early._cache == "kept"
    early.pending, late.pending = (1,), (2,)
    with pytest.raises(TypeError, match="pending"):
        early.merge(late)


def test_stored_attribute_needs_a_kind() -> None:
    with pytest.raises(TypeError, match="without declaring a kind"):
        probe("ZZZ", "ZZZ001", stored_attrs=frozenset(("x",)))


def test_family_placeholder_may_not_shadow_a_common_one() -> None:
    with pytest.raises(TypeError, match="placeholders"):
        probe("ZZZ", "ZZZ001", placeholders={"count": "Shadow."})


def test_family_message_may_use_only_declared_placeholders() -> None:
    with pytest.raises(TypeError, match=r"\{field\}"):
        type(
            "Probe",
            (rule_family.RuleFamily,),
            {
                "prefix": "ZZZ",
                "check": rule_family.rule(
                    "ZZZ001", name="zzz-probe", severity="error", message="{field}", description="Probe rule."
                )(lambda self, index: []),
            },
        )


def test_registry_rejects_a_reused_placeholder() -> None:
    reuse = probe("ZZZ", "ZZZ001", placeholders={"field": "Reused."})
    with pytest.raises(TypeError, match="placeholder field"):
        rule_family.check_families([DagRules, reuse])


@pytest.mark.parametrize(
    ("attrs", "header", "origin"),
    [
        ({"rf_id"}, False, TraceOrigin.PYTORCH),
        ({"tid", "stream"}, True, TraceOrigin.PYTORCH),
        ({"stream"}, False, TraceOrigin.CAPTURED),
        (set(), True, TraceOrigin.CAPTURED),
        ({"comm_size"}, False, TraceOrigin.SYNTHETIC),
    ],
)
def test_origin_is_inferred_from_markers_header_and_streams(attrs, header, origin) -> None:
    assert infer_origin(attrs, header) is origin


def test_index_reports_the_origin_of_its_nodes() -> None:
    _, index = run(KinetoRules(), [node(1, stream=7)], header={})
    assert index.origin is TraceOrigin.CAPTURED
    _, index = run(KinetoRules(), [node(1)], header={})
    assert index.origin is TraceOrigin.SYNTHETIC
    builder = IndexBuilder(index.path, families=[KinetoRules()])
    builder.add(node(1, rf_id=1))
    assert builder.index.origin is TraceOrigin.PYTORCH


def test_peak_folds_to_the_larger_maximum() -> None:
    early, late = rule_family.Peak(), rule_family.Peak()
    early.see(100)
    late.see(7)
    assert rule_family.merge_value(early, late).value == 100


def test_counter_adds_and_a_repeated_dict_key_is_rejected() -> None:
    from collections import Counter

    assert rule_family.merge_value(Counter(a=1), Counter(a=2)) == {"a": 3}
    assert rule_family.merge_value({1: "x"}, {2: "y"}) == {1: "x", 2: "y"}
    with pytest.raises(TypeError, match="repeat"):
        rule_family.merge_value({"a": 1}, {"a": 2})


def test_a_hit_of_another_rule_is_rejected() -> None:
    family = probe("PRB", "PRB001")()
    family.checks["PRB001"] = "stray"
    family.stray = lambda index: [rule_family.Hit("PRB002")]
    with pytest.raises(TypeError, match="PRB002"):
        family.finish(None)


def test_a_family_that_drops_disabled_is_rejected() -> None:
    class Forgetful(rule_family.RuleFamily):
        prefix = "FOR"

        @rule_family.rule("FOR001", name="for-probe", severity="error", message="m", description="Probe rule.")
        def check(self, index: object) -> list[rule_family.Hit]:
            return []

        def __init__(self, disabled: object = ()) -> None:
            super().__init__()

    rules = {"FOR001": Forgetful.rules["FOR001"]}
    with pytest.raises(TypeError, match="disabled"):
        rule_family.build_families([Forgetful], {"FOR001": replace(rules["FOR001"], enabled=False)})


def test_rule_arguments_must_be_sequences_and_pairs() -> None:
    with pytest.raises(TypeError, match="exempt"):
        rule_family.rule("PRB001", name="n", severity="error", message="m", description="d.", exempt=("aten::*"))
    with pytest.raises(TypeError, match="noun"):
        rule_family.rule("PRB001", name="n", severity="error", message="m", description="d.", noun="node")


def test_a_rule_name_repeats_inside_one_family() -> None:
    class Twice(rule_family.RuleFamily):
        prefix = "TWI"

        @rule_family.rule("TWI001", name="same", severity="error", message="m", description="One.")
        def first(self, index: object) -> list[rule_family.Hit]:
            return []

        @rule_family.rule("TWI002", name="same", severity="error", message="m", description="Two.")
        def second(self, index: object) -> list[rule_family.Hit]:
            return []

    with pytest.raises(TypeError, match="repeats rule name"):
        rule_family.check_families([Twice])


def test_index_value_rejects_an_undeclared_attribute() -> None:
    from chakra.src.linter.index_builder import TraceIndex

    index = TraceIndex(stored=frozenset({"rf_id"}))
    assert index.value("rf_id", 1, 0) == 0
    with pytest.raises(KeyError, match="foo_size"):
        index.value("foo_size", 1, 0)


def test_flagging_an_undeclared_rule_is_rejected() -> None:
    from chakra.src.linter.storage_rules import StorageRules

    with pytest.raises(KeyError, match="STO099"):
        StorageRules().flag("STO099", node(1))


def test_a_fact_key_that_repeats_across_shards_is_rejected() -> None:
    from chakra.src.linter.index_builder import ShardConflict, merge_disjoint

    with pytest.raises(ShardConflict):
        merge_disjoint({1: 1}, {1: 2})


def test_header_facts_survive_the_parallel_adopt(tmp_path, monkeypatch) -> None:
    from chakra.src.linter import parallel
    from chakra.src.linter.catalog import build_families, shipped_rules
    from chakra.src.linter.index_builder import IndexBuilder
    from families import write_trace
    from test_parallel_scan import random_nodes

    monkeypatch.setattr(parallel, "MIN_PARALLEL_BYTES", 0)
    path = write_trace(tmp_path / "t.et", random_nodes(600))
    builder = IndexBuilder(path, None, build_families(shipped_rules()))
    builder.build(3, shipped_rules())
    assert builder.parallel and builder.index.header and builder.index.stored
