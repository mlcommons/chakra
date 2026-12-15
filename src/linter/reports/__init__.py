"""
Report renderers: markdown, HTML, stylish CLI, JSON and SARIF.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from ..grading import TraceResult
from ..rule_config import Rule
from .common import trace_findings
from .html_page import render_html
from .json_report import render_json
from .markdown import render_report
from .sarif import render_sarif
from .stylish import render_stylish, stylish_block, stylish_summary

__all__ = [
    "CLI_FORMATS",
    "REPORT_FORMATS",
    "stylish_block",
    "stylish_summary",
    "trace_findings",
]

# A format takes the results of the run and the effective rules
Results = list[tuple[Path, TraceResult]]
Renderer = Callable[[Results, Mapping[str, Rule]], str]

# CLI output formats a --cli-output file accepts
CLI_FORMATS: dict[str, Renderer] = {
    "text": lambda results, rules: render_stylish(results, False),
    "json": lambda results, rules: render_json(results),
    "sarif": render_sarif,
}

# Report formats a --report-output file accepts
REPORT_FORMATS: dict[str, Renderer] = {
    "markdown": lambda results, rules: render_report(results, rules),
    "html": lambda results, rules: render_html(render_report(results, rules, as_html=True)),
}
