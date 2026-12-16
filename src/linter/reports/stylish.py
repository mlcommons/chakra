"""
Stylish CLI output, after ESLint's format.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from pathlib import Path

from ..grading import NOT_SUITABLE, TraceResult
from ..messages import placeholder_text
from ..rule_config import ERROR, WARNING
from .common import (
    CODE_WIDTH,
    FINDING_STYLE,
    IMPACT_SEVERITY,
    SEVERITY_WIDTH,
    paint,
    plural,
    stylish_rows,
    suitability_text,
    trace_findings,
)


def row_line(code: str, state: str, text: str, style: str, color: bool) -> list[str]:
    """Render one CLI row: code, state, description; extra lines align."""
    head, *more = text.split("\n")
    code_cell = paint(code.ljust(CODE_WIDTH), "2", color)
    state_cell = paint(state.ljust(SEVERITY_WIDTH), style, color)
    indent = " " * (2 + CODE_WIDTH + 2 + SEVERITY_WIDTH + 2)
    first = f"  {code_cell}  {state_cell}  {head}"
    return [first, *(f"{indent}{line}" for line in more)]


def suitability_lines(result: TraceResult, color: bool, gate: str = "") -> list[str]:
    """Render one row per use case with its impact, causes, and ID; dim those that do not gate."""
    lines = []
    for use_case in result.use_cases.values():
        impact = result.status(use_case.key)[0]
        label, style = IMPACT_SEVERITY[impact]
        text = suitability_text(impact, use_case.name, result.causes(use_case.key))
        if gate and use_case.key != gate:
            style, text = "2", f"{text} (not gating)"
        lines += row_line(use_case.id, label, text, style, color)
    return lines


def stylish_block(
    trace: Path,
    result: TraceResult,
    color: bool,
    gate: str = "",
) -> list[str]:
    """Render one trace's path, node total, rules, then its suitability; `gate` names the gating use case."""
    lines = [paint(placeholder_text(trace), "4", color)]
    for code, severity, text in stylish_rows(result):
        lines += row_line(code, severity, text, FINDING_STYLE[severity], color)
    return [*lines, *suitability_lines(result, color, gate), ""]


def stylish_summary(results: list[tuple[Path, TraceResult]], color: bool, gate: str = "") -> str:
    """Total the problems, errors, and warnings across all traces; a failed gate never reads as clean."""
    counts = Counter(f.severity for _, r in results for f in trace_findings(r))
    total, traces = counts[ERROR] + counts[WARNING], plural(len(results), "trace")
    failed = sum(r.status(gate)[0] == NOT_SUITABLE for _, r in results) if gate else 0
    if not total and failed:
        # A use case can fail a trace on a rule that it grades above the global severity
        return paint(f"\u2716 {plural(failed, 'trace')} not suitable for {gate} (see the use case rows)", "1;31", color)
    if not total:
        return paint(f"No problems in {traces}", "32", color)
    summary = (
        f"\u2716 {plural(total, 'problem')} ({plural(counts[ERROR], ERROR)}, "
        f"{plural(counts[WARNING], WARNING)}) in {traces}"
    )
    return paint(summary, "1;31" if counts[ERROR] else "1;33", color)


def render_stylish(
    results: list[tuple[Path, TraceResult]],
    color: bool,
    gate: str = "",
) -> str:
    """Render findings grouped by trace, in ESLint's stylish format."""
    lines = [line for t, r in results for line in stylish_block(t, r, color, gate)]
    return "\n".join([*lines, stylish_summary(results, color, gate)])
