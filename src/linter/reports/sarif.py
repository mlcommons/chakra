"""
SARIF 2.1.0 report for code-scanning dashboards.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote_from_bytes

from ..grading import Finding, TraceResult
from ..linter_config import UseCase
from ..rule_config import ERROR, FATAL, INFO, PASSED, Rule
from .common import trace_findings, verdict_findings

# SARIF 2.1.0 identifiers that code-scanning dashboards validate against
SARIF_VERSION = "2.1.0"


SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"


TOOL_NAME = "chakra-linter"


def artifact_uri(trace: Path) -> str:
    """Return a SARIF URI: relative paths as given, absolute as file URIs."""
    if trace.is_absolute():
        return trace.resolve().as_uri()
    # Raw bytes keep a name that is not UTF-8 from raising
    return quote_from_bytes(os.fsencode(trace.as_posix()))


def sarif_rule(rule: Rule) -> dict:
    """Describe one rule for the SARIF tool driver."""
    short = rule.description.split(". ")[0].rstrip(".") + "."
    return {
        "id": rule.id,
        "name": rule.name,
        "shortDescription": {"text": short},
        "fullDescription": {"text": rule.description},
        "defaultConfiguration": {"enabled": rule.enabled},
    }


def sarif_use_case_rule(use_case: UseCase) -> dict:
    """Describe one use case verdict (SUI*) for the SARIF tool driver."""
    return {
        "id": use_case.id,
        "name": use_case.name,
        "shortDescription": {"text": f"Suitability for {use_case.name} use."},
        "fullDescription": {"text": use_case.description},
    }


# SARIF allows only none, note, warning and error
SARIF_LEVEL = {INFO: "note", PASSED: "none", FATAL: ERROR}


def sarif_result(finding: Finding, uri: str, index: dict[str, int], level: str = "") -> dict:
    """Turn one finding into a SARIF result anchored on the trace file."""
    location: dict = {"physicalLocation": {"artifactLocation": {"uri": uri}}}
    if finding.ids:
        # Traces have no lines; the node ID is the logical location
        node = {"name": f"node {finding.ids[0]}", "kind": "element"}
        location["logicalLocations"] = [node]
    result = {
        "ruleId": finding.rule,
        "level": level or SARIF_LEVEL.get(finding.severity, finding.severity),
        "message": {"text": finding.text()},
        "locations": [location],
        "properties": {"sampleNodeIds": finding.ids},
    }
    if finding.rule in index:
        result["ruleIndex"] = index[finding.rule]
    return result


def render_sarif(
    results: list[tuple[Path, TraceResult]],
    rules: Mapping[str, Rule],
    gate: str = "",
) -> str:
    """Render findings as one SARIF 2.1.0 run for code-scanning dashboards."""
    use_cases = {uc.id: uc for _, result in results for uc in result.use_cases.values()}
    index = {rule_id: i for i, rule_id in enumerate([*rules, *use_cases])}
    artifacts, sarif_results = [], []
    for trace, result in results:
        uri = artifact_uri(trace)
        # A verdict of a use case that does not gate must not raise an alert
        quiet = {uc.id for uc in result.use_cases.values() if gate and uc.key != gate}
        suitability = {c: result.status(c)[0] for c in result.use_cases}
        artifacts.append({"location": {"uri": uri}, "properties": {"suitability": suitability}})
        sarif_results += [sarif_result(f, uri, index) for f in trace_findings(result)]
        sarif_results += [
            sarif_result(f, uri, index, "note" if f.rule in quiet else "") for f in verdict_findings(result, gate)
        ]
    driver = {
        "name": TOOL_NAME,
        "rules": [*(sarif_rule(rule) for rule in rules.values()), *map(sarif_use_case_rule, use_cases.values())],
    }
    run = {"tool": {"driver": driver}, "artifacts": artifacts, "results": sarif_results}
    log = {"$schema": SARIF_SCHEMA, "version": SARIF_VERSION, "runs": [run]}
    return json.dumps(log, indent=2)
