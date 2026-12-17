"""Report content for the text, JSON and SARIF formats."""

import json
from pathlib import Path

from chakra.schema.protobuf.et_def_pb2 import COMP_NODE
from chakra.src.linter import cli, linter, reports
from chakra.src.linter.catalog import shipped_rules
from families import node, write_trace

ARGS = ["--cli-color", "never"]
REGRADE = (
    'id = "SUI900"\nname = "Mine"\ndescription = "x"\n[suitable]\nrules = ["OPS002"]\n[severity]\nOPS002 = "error"\n'
)


def cut_trace(path: Path) -> Path:
    """Write a trace and cut its last bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, [node(1, rf_id=1), node(2, rf_id=2)])
    path.write_bytes(path.read_bytes()[:-3])
    return path


def sarif_of(tmp_path, case: str) -> tuple[int, dict]:
    trace = write_trace(tmp_path / "k.et", [node(1, is_cpu_op=False, name="kernel")])
    out = tmp_path / "o.sarif"
    argv = [str(trace), "--use-case", case, "--cli-output", str(out), "--cli-format", "sarif", *ARGS]
    return cli.main(argv), json.loads(out.read_text(encoding="utf-8"))


def test_sarif_paths_are_percent_encoded(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    log = reports.CLI_FORMATS["sarif"]([(Path("my trace.et"), result)], shipped_rules())
    assert "my%20trace.et" in log
    assert "my trace.et" not in log


def test_the_text_output_file_marks_a_non_gating_use_case(tmp_path) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    out = tmp_path / "out.txt"
    cli.main([str(trace), "--use-case", "replay", "--cli-output", str(out), "--cli-color", "never"])
    assert "(not gating)" in out.read_text(encoding="utf-8")


def test_the_json_report_marks_its_version_and_a_fatal_finding(tmp_path) -> None:
    bad = cut_trace(tmp_path / "cut.et")
    result = linter.lint_trace(bad)
    entry = json.loads(reports.CLI_FORMATS["json"]([(bad, result)], shipped_rules()))[0]
    assert entry["schemaVersion"] == 1
    assert entry["messages"][0]["fatal"] is True


def test_json_carries_the_reasons_of_a_verdict(tmp_path, capsys) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, COMP_NODE)])
    out = tmp_path / "r.json"
    code = cli.main([str(path), "--use-case", "replay", "--cli-format", "json", "--cli-output", str(out), *ARGS])
    entry = json.loads(out.read_text(encoding="utf-8"))[0]
    assert code == 1
    assert any(m["ruleId"] == "SUI001" and m["severity"] == "error" for m in entry["messages"])
    assert entry["errorCount"] >= 1


def test_the_sarif_level_is_valid_when_a_use_case_regrades_a_pass_rule() -> None:
    from chakra.src.linter.reports.sarif import SARIF_LEVEL

    assert set(SARIF_LEVEL.values()) <= {"none", "note", "warning", "error"}
    assert {"pass", "fatal"} <= set(SARIF_LEVEL)


def test_sarif_levels_are_valid_for_a_regraded_pass_rule(tmp_path) -> None:
    case = tmp_path / "mine.toml"
    case.write_text(REGRADE, encoding="utf-8")
    code, log = sarif_of(tmp_path, str(case))
    levels = {r["level"] for r in log["runs"][0]["results"]}
    assert code == 1
    assert levels <= {"none", "note", "warning", "error"}
    assert "pass" not in levels


def test_sarif_carries_the_verdict_that_gates(tmp_path) -> None:
    case = tmp_path / "mine.toml"
    case.write_text(REGRADE, encoding="utf-8")
    code, log = sarif_of(tmp_path, str(case))
    verdicts = [r for r in log["runs"][0]["results"] if r["ruleId"].startswith("SUI")]
    assert code == 1
    assert any(r["level"] == "error" and "OPS002" in r["message"]["text"] for r in verdicts)
