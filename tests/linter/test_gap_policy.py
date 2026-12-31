"""Hits become gaps; the config file turns each gap into a level."""

from dataclasses import replace

import pytest
from chakra.src.linter import grading, linter, messages, rule_config
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import shipped_use_cases
from chakra.src.linter.rule_family import GradedHit, Hit
from families import default_messages


def gap(rule: str) -> grading.Finding:
    """Build the gap of a bare hit."""
    hit = GradedHit.of(Hit(rule, [1], {"count": 1, "total": 1, "family": "f"}), shipped_rules()[rule].severity)
    return grading.Finding.of(hit, messages.render(default_messages(), rule, facts={"schema": 0}, **hit.values))


def impacts(rule: str) -> dict[str, str]:
    """Return the non-READY impact of a bare gap per shipped grading."""
    found = gap(rule)
    result = grading.TraceResult()
    levels = {c: result.impact_of(c, found) for c in result.use_cases}
    return {c: level for c, level in levels.items() if level != "READY"}


def test_each_case_is_its_own_rule_with_a_flat_impact() -> None:
    assert impacts("OPS001") == {"replay": "REVIEW"}
    assert impacts("OPS005") == {"replay": "NOT SUITABLE"}
    assert impacts("OPS003") == {"replay": "NOT SUITABLE"}
    assert impacts("OPS006") == {"replay": "NOT SUITABLE"}
    assert impacts("OPS010") == {"replay": "NOT SUITABLE"}
    assert impacts("MET014") == {"analysis": "NOT SUITABLE"}
    assert impacts("COM010") == {"replay": "REVIEW", "simulator": "NOT SUITABLE", "analysis": "REVIEW"}
    assert impacts("KIN002") == {"simulator": "REVIEW", "analysis": "REVIEW"}
    assert impacts("KIN001") == {"simulator": "REVIEW", "analysis": "NOT SUITABLE"}
    assert impacts("TIM001") == {"simulator": "REVIEW", "analysis": "NOT SUITABLE"}


def test_a_mixed_cycle_blocks_every_use_case() -> None:
    assert impacts("DAG006") == {"replay": "NOT SUITABLE", "simulator": "NOT SUITABLE", "analysis": "NOT SUITABLE"}


def test_a_suitable_rule_at_warning_gives_review() -> None:
    assert impacts("TIM004") == {"analysis": "REVIEW"}
    assert impacts("COM007") == {"replay": "REVIEW", "simulator": "REVIEW", "analysis": "REVIEW"}


def test_every_gap_rule_is_read_by_at_least_one_use_case() -> None:
    result = grading.TraceResult()
    for rule in shipped_rules().values():
        if rule.is_gap() and rule.severity != "fatal":  # fatal stops the scan
            assert any(c.impact(rule.id, rule.severity) != "READY" for c in result.use_cases.values()), rule.id


def test_use_cases_load_in_order_with_stable_ids() -> None:
    shipped = grading.TraceResult().use_cases
    assert list(shipped) == ["replay", "simulator", "analysis"]
    assert [a.id for a in shipped.values()] == ["SUI001", "SUI002", "SUI003"]


def test_use_case_impact_is_no_longer_a_settable_field() -> None:
    with pytest.raises(rule_config.RuleConfigError, match="unknown field"):
        rule_config.apply_overrides(shipped_rules(), ["DAG001.use case_impact.replay=READY"])


@pytest.mark.parametrize("severity", ["info", "pass"])
def test_info_and_pass_hits_lower_no_use_case_level(tmp_path, severity) -> None:
    """Grading ignores info and pass hits, as it ignores a rule with no hit."""
    from families import node, write_trace

    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    assert linter.lint_trace(path).gaps  # the bare trace has gaps to ignore
    settings = [f"{rule.id}.severity={severity}" for rule in shipped_rules().values() if not rule.required]
    # A use case severity map regrades a rule on purpose, so the test drops the shipped maps
    plain = {k: replace(v, severity={}) for k, v in shipped_use_cases().items()}
    result = linter.lint_trace(path, rules=rule_config.apply_overrides(shipped_rules(), settings), use_cases=plain)
    assert not result.gaps
    assert all(result.status(c)[0] == grading.READY for c in result.use_cases)
    assert bool(result.findings) == (severity == "info")


def test_suffix_labels_samples_and_skips_a_count_the_message_states() -> None:
    from chakra.src.linter.messages import Message
    from chakra.src.linter.messages import sample_text as text

    assert text(Message("defect", 17), [9, 41, 65]) == "defect (17 nodes; samples 9, 41, 65)"
    assert text(Message("defect", 1), [9]) == "defect (1 node; sample 9)"
    assert text(Message("read 1,234 nodes", 1234), []) == "read 1,234 nodes"
    assert text(Message("1.1 nodes", 1), [4]) == "1.1 nodes (1 node; sample 4)"
    assert text(Message("defect"), [4, 5]) == "defect (samples 4, 5)"


def test_grade_sorts_hits_without_a_trace() -> None:
    rules = shipped_rules()
    hits = [
        GradedHit.of(Hit(rule, [1], {"count": 1, "total": 1, "family": "f"}), "info") for rule in ("OPS002", "TIM004")
    ]
    say = lambda hit: messages.render(default_messages(), hit.rule, facts={"schema": 0}, **hit.values)  # noqa: E731
    graded = grading.grade(hits, rules, shipped_use_cases(), say)
    # The hits arrive as OPS002, TIM004; grading lists them in catalog order
    assert [f.rule for f in graded.findings] == ["TIM004", "OPS002"]
    assert [n.rule for n in graded.notes] == ["TIM004", "OPS002"]
    assert [g.rule for g in graded.gaps] == ["TIM004"]  # analysis grades TIM004 as warning
