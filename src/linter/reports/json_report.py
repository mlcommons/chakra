"""
JSON report, after ESLint's json formatter.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import json
from pathlib import Path

from ..grading import TraceResult
from ..rule_config import ERROR, WARNING
from .common import trace_findings, verdict_findings

# Version of the entry layout; raise it when a key changes meaning
SCHEMA_VERSION = 1


def render_json(results: list[tuple[Path, TraceResult]]) -> str:
    """Render findings per trace, following ESLint's json formatter layout."""
    entries = []
    for trace, result in results:
        # The verdict rows carry the reasons that gate each use case
        findings = [*trace_findings(result), *verdict_findings(result)]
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
                "errorCount": sum(f.severity == ERROR for f in findings),
                "warningCount": sum(f.severity == WARNING for f in findings),
                "suitability": {c: result.status(c)[0] for c in result.use_cases},
            }
        )
    return json.dumps(entries, indent=2)
