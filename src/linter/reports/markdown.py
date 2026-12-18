"""
Markdown report, one table per trace.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import html
import re
from collections import Counter
from collections.abc import Mapping
from datetime import date
from pathlib import Path

from markdown.extensions.toc import slugify as toc_slugify

from ..environment import chakra_version, package_version
from ..grading import READY, TraceResult
from ..linter_config import UseCase, shipped_use_cases
from ..rule_config import ERROR, Rule, disabled_rules
from ..sampling import SAMPLE_LIMIT
from .common import block_rows
from .html_page import html_block

# A ready status needs no reader attention; the rest are bold
PLAIN_STATUSES = {READY}


def cell(text: str) -> str:
    """Escape text for a markdown table cell; trace text must not become HTML."""
    escaped = html.escape(text, quote=False).replace("\\", "\\\\")
    # Brackets, bang and emphasis marks would turn trace text into links or images
    escaped = re.sub(r"([|\[\]()!`*_])", r"\\\1", escaped)
    return escaped.replace("\n", "<br>")


def status_cell(status: str) -> str:
    """Bold any status that needs reader attention."""
    if not status or status in PLAIN_STATUSES:
        return status
    return f"**{status}**"


def table(headers: list[str], body: list[list[str]]) -> list[str]:
    """Render a markdown table."""
    lines = [f"| {' | '.join(headers)} |", f"|{'|'.join('---' for _ in headers)}|"]
    lines += [f"| {' | '.join(row)} |" for row in body]
    return lines


def safe_name(trace: Path) -> str:
    """Return the file name with the characters that break Markdown replaced."""
    return re.sub(r"[`<>\[\]|\x00-\x1f\x7f]", "?", trace.name)


def trace_anchors(results: list[tuple[Path, TraceResult]], as_html: bool = False) -> list[str]:
    """Return the heading anchor of each trace section, in order; the HTML report uses the toc slug, GitHub its own."""
    joiner = "_" if as_html else "-"
    seen: Counter = Counter()
    anchors = []
    for trace, _ in results:
        slug = (
            toc_slugify(trace.name, "-") if as_html else re.sub(r"[^\w\- ]", "", trace.name.lower()).replace(" ", "-")
        )
        anchors.append(f"{slug}{joiner}{seen[slug]}" if seen[slug] else slug)
        seen[slug] += 1
    return anchors


def use_cases_of(results: list[tuple[Path, TraceResult]]) -> dict[str, UseCase]:
    """Return the use cases of the run; every trace shares one set."""
    return results[0][1].use_cases if results else shipped_use_cases()


def summary_lines(results: list[tuple[Path, TraceResult]], as_html: bool = False) -> list[str]:
    """Render one overview row per trace with an impact per use case."""
    body = []
    for (trace, result), anchor in zip(results, trace_anchors(results, as_html), strict=False):
        impacts = [result.status(c)[0] for c in result.use_cases]
        body.append(
            [
                f"[`{safe_name(trace)}`](#{anchor})",
                f"{result.total:,}",
            ]
            + [status_cell(impact) for impact in impacts]
        )
    headers = ["Trace", "Nodes", *(cell(c.name) for c in use_cases_of(results).values())]
    return [
        "## Summary",
        "",
        *table(headers, body),
        "",
        "Definitions appear in [Impact](#impact).",
        "",
    ]


# Plain-language overview shown before the summary
OVERVIEW = (
    "## Overview",
    "",
    "This report checks Chakra execution traces and states whether ",
    "users can rely on them for their intended work.",
    "",
    "- **Usability:** the linter grades each trace for three uses:",
    "  - `Replay`: re-execute the recorded operators on hardware.",
    "    Needs callable operators with reconstructable inputs (`op_schema` and",
    "    matching I/O) and communication attributes, read from the host-side",
    "    `record_param_comms` operators. Durations may be zero.",
    "  - `Simulator`: model execution time from the graph, without running anything.",
    "    Needs communication attributes and a duration or I/O size for each",
    "    compute node. Needs no `op_schema` or device link.",
    "  - `Analysis`: study the timing and structure of a captured run.",
    "    Needs nonzero durations, a device link and the capture metadata",
    "    (`pid`, `time`, `start_ts`, `finish_ts`). Needs no `op_schema`.",
    "- **How to read it:** the Summary lists one row per trace. Each trace",
    "  section repeats the CLI output: node ID, severity, message, and rule.",
    "  Every rule ID links to its description in [Rules](#rules).",
    "",
)


# Status meanings shown before the rule descriptions
IMPACT_LEGEND = (
    "## Impact",
    "",
    "- **Use case impact** (the worst applicable gap sets the impact)",
    "  - `READY`: fully usable; no gap affects the use.",
    "  - `REVIEW`: the linter cannot decide; a reviewer decides.",
    "  - `NOT SUITABLE`: a finding rules out the use.",
    "- **Severity** (trace rows)",
    "  - `error`: a finding that makes a use `NOT SUITABLE` when its use case requires the rule.",
    "  - `warning`: any other finding; a required rule gives `REVIEW`.",
    "  - `pass`: no gap affects the use.",
    f"- **Sample IDs:** up to {SAMPLE_LIMIT} affected node IDs to inspect.",
    "",
)


def rule_descriptions(rules: Mapping[str, Rule], use_cases: Mapping[str, UseCase]) -> list[str]:
    """Render one heading per rule; each ID link in a trace block lands here."""
    lines = ["## Rules", ""]
    for rule in rules.values():
        state = "enabled" if rule.enabled else "disabled"
        lines += [f"#### {rule.id}", "", f"- **State:** {state}"]
        lines += [f"- {rule.description}", ""]
    for use_case in use_cases.values():
        lines += [f"#### {use_case.id}", "", f"- {cell(use_case.description)}", ""]
    return lines


def markdown_block(trace: Path, result: TraceResult, gate: str = "") -> list[str]:
    """Render one trace as a table of CLI rows with linked rule IDs."""
    body = []
    for rule, severity, message in block_rows(result, gate):
        label = f"**{severity}**" if severity == ERROR else severity
        link = f"[`{rule}`](#{rule.lower()})" if rule else ""
        body.append([link, label, cell(message)])
    return [*table(["Code", "State", "Description"], body), ""]


def render_report(
    results: list[tuple[Path, TraceResult]],
    rules: Mapping[str, Rule],
    as_html: bool = False,
    gate: str = "",
) -> str:
    """Render the markdown report; as_html swaps in CLI-style trace blocks."""
    skipped = ", ".join(f"`{r}`" for r in sorted(disabled_rules(rules))) or "none"
    block = html_block if as_html else markdown_block
    lines = [
        "# Chakra Linter Report",
        "",
        f"- **Date:** {date.today().isoformat()}",
        f"- **mlc-chakra:** {chakra_version()}",
        f"- **protobuf:** {package_version('protobuf')}",
        f"- **Traces:** {len(results)}",
        f"- **Disabled rules:** {skipped}",
        "",
        *OVERVIEW,
        *summary_lines(results, as_html),
        "## Traces",
        "",
    ]
    for index, (trace, result) in enumerate(results):
        # Horizontal rule separates consecutive traces
        lines += ["---", ""] if index else []
        lines += [
            f"### `{safe_name(trace)}`",
            "",
            f"- **Nodes:** {result.total:,}",
            f"- **Scan time:** {result.elapsed:.2f}s",
            "",
        ]
        lines += [*block(trace, result, gate), "[Back to summary](#summary)", ""]
    lines += [*IMPACT_LEGEND, *rule_descriptions(rules, use_cases_of(results))]
    return "\n".join(lines)
