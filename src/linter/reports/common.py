"""
Report pieces shared by the CLI, markdown and HTML renderers.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

from ..grading import NOT_SUITABLE, READY, REVIEW, Finding, TraceResult
from ..rule_config import ERROR, INFO, PASSED, WARNING


def paint(text: str, code: str, color: bool) -> str:
    """Wrap text in an ANSI style when color is on."""
    return f"\033[{code}m{text}\033[0m" if color else text


def plural(count: int, noun: str) -> str:
    """Format a count with its noun, adding an s unless the count is one."""
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def trace_findings(result: TraceResult) -> list[Finding]:
    """List every finding for one trace in catalog order."""
    if result.fatal_rule:
        return [Finding(result.fatal_rule, ERROR, result.problems[0])]
    return result.findings


def stylish_rows(result: TraceResult) -> list[tuple[str, str, str]]:
    """Return the code, state, and description cells for one trace."""
    return [(f.rule, f.severity, f.text()) for f in trace_findings(result)]


# Severity-column label for a trace with no findings
PASS_LABEL = "pass"


# ANSI style per finding severity
FINDING_STYLE = {ERROR: "31", WARNING: "33", INFO: "36", PASSED: "2"}


# Fixed column widths keep every trace aligned while output streams
CODE_WIDTH, SEVERITY_WIDTH = 6, len(WARNING)


# Severity cell and style per use case impact on the suitability rows
IMPACT_SEVERITY = {
    READY: (PASS_LABEL, "32"),
    REVIEW: (WARNING, "33"),
    NOT_SUITABLE: (ERROR, "31"),
}


def suitability_text(impact: str, use_case: str, rules: list[str]) -> str:
    """Phrase a use case's impact, naming the rules that cause it."""
    if impact == READY:
        return f"suitable for {use_case} use"
    verdict = {
        NOT_SUITABLE: "not suitable",
        REVIEW: "review needed",
    }[impact]
    return f"{verdict} for {use_case} use due to {', '.join(rules)}"


def gated_text(text: str, key: str, gate: str) -> str:
    """Mark the verdict of a use case that does not set the exit code."""
    return f"{text} (not gating)" if gate and key != gate else text


def block_rows(result: TraceResult, gate: str = "") -> list[tuple[str, str, str]]:
    """Return the CLI rows of one trace: findings, then suitability."""
    rows = stylish_rows(result)
    for use_case in result.use_cases.values():
        impact = result.status(use_case.key)[0]
        text = suitability_text(impact, use_case.name, result.causes(use_case.key))
        rows.append((use_case.id, IMPACT_SEVERITY[impact][0], gated_text(text, use_case.key, gate)))
    return rows


def verdict_findings(result: TraceResult, gate: str = "") -> list[Finding]:
    """List a finding for each use case that is not READY, with its causes."""
    findings = []
    for use_case in result.use_cases.values():
        impact = result.status(use_case.key)[0]
        if impact != READY:
            text = suitability_text(impact, use_case.name, result.causes(use_case.key))
            findings.append(Finding(use_case.id, IMPACT_SEVERITY[impact][0], gated_text(text, use_case.key, gate)))
    return findings
