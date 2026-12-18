"""
JSON report, after ESLint's json formatter.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import json
from pathlib import Path

from ..grading import TraceResult
from ..rule_config import ERROR, WARNING
from .common import trace_findings, verdict_findings

# Version of the entry layout; raise it when a key changes meaning
SCHEMA_VERSION = 1


def render_json(results: list[tuple[Path, TraceResult]], gate: str = "") -> str:
    """Render findings per trace, following ESLint's json formatter layout."""
    entries = []
    for trace, result in results:
        # The verdict rows carry the reasons that gate each use case
        traced = trace_findings(result)
        findings = [*traced, *verdict_findings(result, gate)]
        messages = [
            {
                "nodeId": f.ids[0] if f.ids else None,
                "sampleNodeIds": f.ids,
                "severity": f.severity,
                "message": str(f.label),
                "count": f.count,
                "ruleId": f.rule,
                # A fatal finding keeps ESLint's severity "error"; this flag tells it apart
                "fatal": f.rule == result.fatal_rule,
            }
            for f in findings
        ]
        entries.append(
            {
                "schemaVersion": SCHEMA_VERSION,
                "filePath": str(trace),
                "messages": messages,
                # The counts leave out the verdict rows, as the console summary does
                "errorCount": sum(f.severity == ERROR for f in traced),
                "warningCount": sum(f.severity == WARNING for f in traced),
                "suitability": {c: result.status(c)[0] for c in result.use_cases},
            }
        )
    return json.dumps(entries, indent=2)
