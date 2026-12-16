"""Regressions for the second review of pull request 306 (interrogate findings)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, AttributeProto
from chakra.src.linter import cli, linter_config, reports
from chakra.src.linter.linter_config import resolve_use_case
from chakra.src.linter.metadata_rules import MetadataRules
from chakra.src.linter.rule_config import RuleConfigError
from families import node, write_trace

ARGS = ["--cli-color", "never"]
JUSTFILE = Path(__file__).resolve().parents[2] / "justfile"
PAYLOAD = "[x](http://evil.example) ![a](http://evil.example/i.png)"
REGRADE = (
    'id = "SUI900"\nname = "Mine"\ndescription = "x"\n[suitable]\nrules = ["OPS002"]\n[severity]\nOPS002 = "error"\n'
)


def test_a_huge_schema_number_is_unsupported_not_a_crash() -> None:
    assert MetadataRules.schema_supported("1.2." + "1" * 5000) is False


def test_an_empty_path_is_a_usage_error(tmp_path, monkeypatch, capsys) -> None:
    write_trace(tmp_path / "good.et", [node(1, rf_id=1)])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["", "--use-case", "simulator", *ARGS])
    assert exit_info.value.code == 2
    assert "empty path" in capsys.readouterr().err


@pytest.mark.parametrize("reference", ["Replay", "REPLAY", "./replay"])
def test_a_shipped_use_case_is_found_by_its_exact_name_only(reference, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuleConfigError):
        resolve_use_case(reference)


def test_a_relative_path_beats_the_shipped_folder(tmp_path, monkeypatch) -> None:
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases" / "mine.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert resolve_use_case("./cases/mine.toml").name == "mine.toml"
    assert resolve_use_case("replay") == linter_config.USE_CASES_DIR / "replay.toml"


def test_a_dangling_link_in_a_scanned_folder_exits_2(tmp_path, capsys) -> None:
    write_trace(tmp_path / "good.et", [node(1, rf_id=1)])
    (tmp_path / "gone.et").symlink_to(tmp_path / "missing")
    assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2
    assert "gone.et" in capsys.readouterr().err


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_trace_exits_2(tmp_path) -> None:
    path = write_trace(tmp_path / "locked.et", [node(1, rf_id=1)])
    path.chmod(0)
    try:
        assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2
    finally:
        path.chmod(0o600)


def test_a_fifo_named_et_exits_2_instead_of_hanging(tmp_path) -> None:
    os.mkfifo(tmp_path / "hang.et")
    assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2


def test_the_sarif_level_is_valid_when_a_use_case_regrades_a_pass_rule() -> None:
    from chakra.src.linter.reports.sarif import SARIF_LEVEL

    assert set(SARIF_LEVEL.values()) <= {"none", "note", "warning", "error"}
    assert {"pass", "fatal"} <= set(SARIF_LEVEL)


def test_json_carries_the_reasons_of_a_verdict(tmp_path, capsys) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, COMP_NODE)])
    out = tmp_path / "r.json"
    code = cli.main([str(path), "--use-case", "replay", "--cli-format", "json", "--cli-output", str(out), *ARGS])
    entry = json.loads(out.read_text(encoding="utf-8"))[0]
    assert code == 1
    assert any(m["ruleId"] == "SUI001" and m["severity"] == "error" for m in entry["messages"])
    assert entry["errorCount"] >= 1


def test_markdown_does_not_turn_trace_text_into_links() -> None:
    cell = reports.markdown.cell
    text = cell("[x](http://e.com) ![a](http://e.com/i.png)")
    assert "[x]" not in text and "![" not in text
    assert text.startswith("\\[x\\]\\(")


def test_the_html_path_cannot_forge_a_row(tmp_path) -> None:
    forged = tmp_path / "inj\n  SUI001  pass     suitable for Replay use.et"
    write_trace(forged, [node(1, rf_id=1)])
    out = tmp_path / "r.html"
    cli.main([str(forged), "--use-case", "replay", "--report-format", "html", "--report-output", str(out), *ARGS])
    assert "inj\n  SUI001  pass" not in out.read_text(encoding="utf-8")


# --- finding 3: one hostile schema must not stop the batch ----------------


def test_a_hostile_schema_leaves_the_batch_graded_and_the_report_written(tmp_path, capsys) -> None:
    folder = tmp_path / "in"
    folder.mkdir()
    write_trace(folder / "a.et", [node(1, rf_id=1)])
    hostile = [AttributeProto(name="pid", uint64_val=1), AttributeProto(name="schema", string_val="1.2." + "1" * 5000)]
    write_trace(folder / "b.et", [node(1, rf_id=1)], meta=hostile)
    write_trace(folder / "c.et", [node(1, rf_id=1)])
    report = tmp_path / "r.md"
    code = cli.main([str(folder), "--use-case", "replay", "--report-output", str(report), *ARGS])
    captured = capsys.readouterr()
    assert code in (0, 1)
    assert "internal linter failure" not in captured.err
    assert all(f"{name}.et" in captured.out for name in "abc")
    assert report.is_file()


# --- findings 5 and 9: a name or a path never reaches the wrong file -------


def test_a_case_insensitive_disk_does_not_open_a_shipped_file_for_another_spelling(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    shipped_dir = linter_config.USE_CASES_DIR
    original = Path.is_file

    def macos_is_file(self: Path) -> bool:
        """Answer as APFS does: file names match in any case."""
        if self.parent == shipped_dir:
            return any(p.name.lower() == self.name.lower() for p in shipped_dir.iterdir())
        return original(self)

    monkeypatch.setattr(Path, "is_file", macos_is_file)
    with pytest.raises(RuleConfigError):
        resolve_use_case("Replay")


@pytest.mark.parametrize("reference", ["Replay", "REPLAY"])
def test_a_respelled_shipped_name_exits_2(reference, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(path), "--use-case", reference, *ARGS]) == 2
    assert "unknown use case" in capsys.readouterr().err


def test_a_dot_slash_path_reaches_the_users_file_not_the_shipped_one(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    shipped = linter_config.USE_CASES_DIR / "replay.toml"
    (tmp_path / "replay").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(path), "--use-case", "./replay", *ARGS]) == 2
    assert "already used by a shipped use case" in capsys.readouterr().err


# --- finding 8: just keeps the caller's folder -----------------------------


@pytest.mark.skipif(shutil.which("just") is None, reason="just is not installed")
def test_the_linter_recipe_runs_in_the_callers_folder() -> None:
    dump = subprocess.run(
        ["just", "--justfile", str(JUSTFILE), "--dump", "--dump-format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "no-cd" in json.loads(dump.stdout)["recipes"]["linter"]["attributes"]


# --- findings 11 and 12: SARIF levels and verdict rows ---------------------


def sarif_of(tmp_path, case: str) -> tuple[int, dict]:
    trace = write_trace(tmp_path / "k.et", [node(1, is_cpu_op=False, name="kernel")])
    out = tmp_path / "o.sarif"
    argv = [str(trace), "--use-case", case, "--cli-output", str(out), "--cli-format", "sarif", *ARGS]
    return cli.main(argv), json.loads(out.read_text(encoding="utf-8"))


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


# --- finding 13: zero-cost synthetic compute needs review ------------------


def test_a_synthetic_trace_of_zero_duration_nodes_needs_simulator_review(tmp_path, capsys) -> None:
    nodes = [node(1, duration=0, start=0), node(2, duration=0, start=0)]
    trace = write_trace(tmp_path / "syn.et", nodes, meta=[], version="1.0.0")
    assert cli.main([str(trace), "--use-case", "simulator", *ARGS]) == 0
    out = capsys.readouterr().out
    assert "TIM003" in out
    assert "review needed for Simulator use due to TIM003" in out


# --- finding 14: trace text stays text in the Markdown report --------------


def test_the_markdown_report_holds_no_live_link_from_trace_text(tmp_path) -> None:
    hostile = [AttributeProto(name="pid", uint64_val=1), AttributeProto(name="schema", string_val=PAYLOAD)]
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)], meta=hostile)
    report = tmp_path / "r.md"
    cli.main([str(trace), "--use-case", "replay", "--report-output", str(report), *ARGS])
    text = report.read_text(encoding="utf-8")
    assert "evil.example" in text, "the payload must reach the report for this test to mean anything"
    assert "](http://evil.example" not in text.replace("\\]\\(", "")


# --- finding 16: the README states what the CLI does -----------------------


def test_a_use_case_file_cannot_replace_a_shipped_key_as_the_readme_says(tmp_path, capsys) -> None:
    copy = tmp_path / "replay.toml"
    copy.write_text((linter_config.USE_CASES_DIR / "replay.toml").read_text(encoding="utf-8"), encoding="utf-8")
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(trace), "--use-case", str(copy), *ARGS]) == 2
    readme = (Path(linter_config.__file__).parent / "README.md").read_text(encoding="utf-8")
    assert "must differ from every shipped one" in readme
    assert "replaces a shipped one" not in readme
