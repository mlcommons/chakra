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


def test_json_counts_leave_out_the_verdict_rows(tmp_path, capsys) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, COMP_NODE)])
    out = tmp_path / "r.json"
    cli.main([str(path), "--use-case", "replay", "--cli-format", "json", "--cli-output", str(out), *ARGS])
    entry = json.loads(out.read_text(encoding="utf-8"))[0]
    rules = [m for m in entry["messages"] if not m["ruleId"].startswith("SUI")]
    assert entry["errorCount"] == sum(m["severity"] == "error" for m in rules)
    assert entry["warningCount"] == sum(m["severity"] == "warning" for m in rules)
    summary = capsys.readouterr().out
    assert f"{entry['errorCount']} error" in summary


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


def run_formats(tmp_path) -> dict[str, str]:
    """Lint one trace to every output format; return the text of each."""
    path = write_trace(tmp_path / "t.et", [node(1, COMP_NODE)])
    outs = {"text": ("--cli-output", "c.txt"), "json": ("--cli-output", "c.json"), "sarif": ("--cli-output", "c.sarif")}
    texts = {}
    for fmt, (flag, name) in outs.items():
        cli.main([str(path), "--use-case", "replay", flag, str(tmp_path / name), "--cli-format", fmt, *ARGS])
        texts[fmt] = (tmp_path / name).read_text(encoding="utf-8")
    for fmt in ("markdown", "html"):
        out = tmp_path / f"r.{fmt}"
        cli.main([str(path), "--use-case", "replay", "--report-output", str(out), "--report-format", fmt, *ARGS])
        texts[fmt] = out.read_text(encoding="utf-8")
    return texts


def test_every_format_reports_the_same_rows_and_gating(tmp_path) -> None:
    texts = run_formats(tmp_path)
    entry = json.loads(texts["json"])[0]
    expected = [(m["ruleId"], m["severity"]) for m in entry["messages"]]
    level = {"note": "info"}
    sarif = json.loads(texts["sarif"])["runs"][0]["results"]
    # SARIF downgrades a verdict that does not gate, so no alert rises for it
    quiet = {m["ruleId"] for m in entry["messages"] if "(not gating)" in m["message"]}
    expected_sarif = [(r, "info" if r in quiet else sev) for r, sev in expected]
    assert [(r["ruleId"], level.get(r["level"], r["level"])) for r in sarif] == expected_sarif
    # The console file lists the same rule IDs in the same order
    assert [ln.split()[0] for ln in texts["text"].splitlines() if ln.startswith("  ")] == [r for r, _ in expected]
    # Only the chosen use case gates; every format says so on the other verdict rows
    marked = {m["ruleId"] for m in entry["messages"] if "(not gating)" in m["message"]}
    assert marked and "SUI001" not in marked
    assert {r["ruleId"] for r in sarif if "(not gating)" in r["message"]["text"]} == marked
    for fmt in ("text", "markdown", "html"):
        # The markdown cell escapes the parentheses
        lines = texts[fmt].replace("\\", "").splitlines()
        rows = {r: ln for r, _ in expected for ln in lines if r.startswith("SUI") and r in ln and "use" in ln}
        assert {r for r, ln in rows.items() if "(not gating)" in ln} == marked, fmt


def test_sarif_downgrades_the_verdicts_that_do_not_gate(tmp_path) -> None:
    case = tmp_path / "mine.toml"
    case.write_text(REGRADE, encoding="utf-8")
    code, log = sarif_of(tmp_path, str(case))
    run = log["runs"][0]
    verdicts = {r["ruleId"]: r["level"] for r in run["results"] if r["ruleId"].startswith("SUI")}
    assert code == 1
    assert verdicts["SUI900"] == "error"
    assert {level for rule, level in verdicts.items() if rule != "SUI900"} <= {"note"}


def test_sarif_declares_every_rule_it_emits(tmp_path) -> None:
    code, log = sarif_of(tmp_path, "replay")
    run = log["runs"][0]
    declared = [r["id"] for r in run["tool"]["driver"]["rules"]]
    assert code == 1
    assert {r["ruleId"] for r in run["results"]} <= set(declared)
    assert all(declared[r["ruleIndex"]] == r["ruleId"] for r in run["results"])


def test_sarif_encodes_a_relative_name_that_is_not_utf8(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1)]))
    log = reports.CLI_FORMATS["sarif"]([(Path("in/bad\udcff.et"), result)], shipped_rules())
    assert "in/bad%FF.et" in log


def test_lint_trace_accepts_a_path_given_as_text(tmp_path) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert linter.lint_trace(str(trace)).values == linter.lint_trace(trace).values


def test_a_negative_job_count_is_refused(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(trace), "--use-case", "replay", "--jobs", "-1", *ARGS]) == 2
    assert "--jobs" in capsys.readouterr().err
