"""
Chakra trace linter: scan one trace and grade its findings per use case.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from .catalog import build_families, shipped_rules
from .grading import TraceResult, grade, run_checks
from .index_builder import IndexBuilder, TraceIndex
from .linter_config import UseCase, shipped_use_cases
from .messages import Message, render, rule_messages
from .rule_config import FATAL, Rule
from .rule_family import GradedHit, RuleFamily


def trace_facts(families: list[RuleFamily], index: TraceIndex) -> dict[str, object]:
    """Collect the trace-wide message values; a family supplies only its own placeholders."""
    facts: dict[str, object] = {"total": index.type_counts.total()}
    for family in families:
        supplied = family.facts(index)
        stray = sorted(supplied.keys() - family.placeholders.keys())
        if stray:
            raise TypeError(f"{type(family).__name__} supplies undeclared placeholders {stray}")
        facts.update(supplied)
    return {k: v for k, v in facts.items() if v is not None}


def lint_trace(
    path: Path | str,
    rules: Mapping[str, Rule] | None = None,
    use_cases: Mapping[str, UseCase] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    jobs: int = 1,
) -> TraceResult:
    """
    Scan one trace; the config file turns each finding into an impact.

    The trace origin (PyTorch capture or synthetic) is inferred from content.
    `rules` holds the effective rule settings, the shipped ones by default;
    a disabled rule reports nothing, and each rule's severity and message
    come from here. `use_cases` lists the rules each use case reads; the
    shipped file by default.
    `on_progress` receives (nodes read, total) every PROGRESS_STEP nodes; the
    total comes from a fast scan once the header decodes.
    `jobs` above 1 lets large traces decode in that many processes.
    """
    path = Path(path)
    rules = shipped_rules() if rules is None else rules
    use_cases = shipped_use_cases() if use_cases is None else use_cases
    # Registered families in report order: findings list in this order
    families = build_families(rules)
    index = IndexBuilder(path, on_progress, families).build(jobs, rules)
    for family in families:
        family.resolve(index)
    facts = trace_facts(families, index)
    result = TraceResult(
        use_cases=dict(use_cases),
        values=facts,
        total=index.type_counts.total(),
        type_counts=index.type_counts,
        elapsed=index.elapsed,
        origin=index.origin,
    )
    messages = rule_messages(rules)

    def say(hit: GradedHit) -> Message:
        return render(messages, hit.rule, facts=facts, noun=rules[hit.rule].noun, **hit.values)

    # A fatal hit from a gate family stops the scan before grading
    hits = run_checks(families, index, rules)
    fatal = [h for h in hits if h.severity == FATAL]
    if fatal:
        result.problems = [say(h) for h in fatal]
        result.fatal_rule = fatal[0].rule
        return result
    graded = grade(hits, rules, result.use_cases, say)
    result.findings, result.notes, result.gaps = graded.findings, graded.notes, graded.gaps
    return result
