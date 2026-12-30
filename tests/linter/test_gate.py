"""The exit code gate: only NOT SUITABLE for the chosen use case returns 1."""

import os
from pathlib import Path

import pytest
from chakra.src.linter import cli
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter import lint_trace
from chakra.src.linter.reports import CLI_FORMATS, REPORT_FORMATS
from families import node, write_trace

HEAD = 'id = "SUI900"\nname = "Gate"\ndescription = "Gate text."\n'


# MET001 is info by default; raise it to a warning for the gate tests
WARN = ("--set", "MET001.severity=warning")


def use_case(tmp_path: Path, section: str) -> str:
    """Write a use case that lists MET001 under `section`; return its path."""
    path = tmp_path / "gate.toml"
    listing = f"[{section}]\nrules = ['MET001']\n" if section else ""
    path.write_text(HEAD + listing, encoding="utf-8")
    return str(path)


def run(tmp_path: Path, *extra: str) -> int:
    """Lint a trace that lacks the Chakra version (MET001)."""
    trace = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    return cli.main([str(trace), "--cli-color", "never", *extra])


def test_a_ready_verdict_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "")) == 0


def test_a_review_verdict_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "review"), *WARN) == 0


def test_a_warning_on_a_suitable_rule_is_review_and_returns_0(tmp_path) -> None:
    assert run(tmp_path, "--use-case", use_case(tmp_path, "suitable"), *WARN) == 0


def test_a_not_suitable_verdict_returns_1(tmp_path) -> None:
    path = use_case(tmp_path, "suitable")
    assert run(tmp_path, "--use-case", path, "--set", "MET001.severity=error") == 1


def test_an_error_finding_the_use_case_ignores_returns_0(tmp_path) -> None:
    path = use_case(tmp_path, "")
    assert run(tmp_path, "--use-case", path, "--set", "MET001.severity=error") == 0


def test_the_worst_trace_decides(tmp_path) -> None:
    path = use_case(tmp_path, "suitable")
    good = write_trace(tmp_path / "good.et", [node(1)])
    bad = write_trace(tmp_path / "bad.et", [])
    argv = [str(good), str(bad), "--use-case", path, "--cli-color", "never"]
    assert cli.main(argv) == cli.main([str(bad), "--use-case", path, "--cli-color", "never"])


def test_no_use_case_returns_2(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        run(tmp_path)
    assert exc.value.code == 2
    assert "--use-case" in capsys.readouterr().err


def test_an_unknown_use_case_returns_2(tmp_path, capsys) -> None:
    assert run(tmp_path, "--use-case", "nope") == 2
    assert "unknown use case" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--list-rules", "--list-use-cases"])
def test_the_listings_need_no_use_case(flag) -> None:
    assert cli.main([flag]) == 0


def gate_args(trace: Path) -> list[str]:
    """Arguments that gate one path on the replay use case."""
    return [str(trace), "--use-case", "replay", "--cli-color", "never"]


def test_a_folder_without_traces_returns_2(tmp_path, capsys) -> None:
    assert cli.main(gate_args(tmp_path)) == 2
    assert "no .et traces" in capsys.readouterr().err


def test_traces_only_in_subfolders_return_2_until_recursive(tmp_path) -> None:
    (tmp_path / "sub").mkdir()
    write_trace(tmp_path / "sub" / "t.et", [node(1)])
    assert cli.main(gate_args(tmp_path)) == 2
    assert cli.main([*gate_args(tmp_path), "--recursive"]) != 2


def test_a_missing_input_path_returns_2(tmp_path, capsys) -> None:
    assert cli.main(gate_args(tmp_path / "typo")) == 2
    assert "does not exist" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--report-output", "--cli-output"])
def test_an_unwritable_output_returns_2_before_the_scan(tmp_path, flag, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([*gate_args(trace), flag, str(tmp_path / "none" / "out.md")]) == 2
    assert "output folder" in capsys.readouterr().err


def test_a_report_path_that_names_a_trace_returns_2_and_keeps_the_trace(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    before = trace.read_bytes()
    assert cli.main([*gate_args(trace), "--report-output", str(trace)]) == 2
    assert "overwrite a trace" in capsys.readouterr().err
    assert trace.read_bytes() == before


def test_one_file_for_both_outputs_returns_2(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    out = str(tmp_path / "out.txt")
    assert cli.main([*gate_args(trace), "--report-output", out, "--cli-output", out]) == 2
    assert "same file" in capsys.readouterr().err


def test_cli_rows_mark_the_use_cases_that_do_not_gate(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    cli.main([*gate_args(trace)])
    rows = {line.split()[0]: line for line in capsys.readouterr().out.splitlines() if line.strip().startswith("SUI")}
    assert "(not gating)" not in rows["SUI001"]
    assert "(not gating)" in rows["SUI002"]
    assert "(not gating)" in rows["SUI003"]


@pytest.mark.parametrize("fmt", ["markdown", "html"])
def test_a_trace_name_that_is_not_utf8_keeps_its_verdict(tmp_path, fmt, capsys) -> None:
    folder = tmp_path / "in"
    folder.mkdir()
    trace = Path(os.fsdecode(os.fsencode(folder) + b"/bad\xff.et"))
    try:
        write_trace(trace, [node(1)])
    except OSError:  # macOS refuses a name that is not UTF-8
        pytest.skip("this file system refuses a non-UTF-8 file name")
    report = tmp_path / "r.out"
    code = cli.main([str(folder), "--use-case", "replay", "--report-output", str(report), "--report-format", fmt])
    assert code == 1
    assert "udcff" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["bad\udcff.et", "in/bad\udcff.et"])
@pytest.mark.parametrize("fmt", ["markdown", "html", "sarif"])
def test_a_trace_name_that_is_not_utf8_renders_in_memory(tmp_path, fmt, name) -> None:
    result = lint_trace(write_trace(tmp_path / "t.et", [node(1)]))
    render = {**REPORT_FORMATS, **CLI_FORMATS}[fmt]
    assert render([(Path(name), result)], shipped_rules())


def test_a_config_file_that_is_not_utf8_is_malformed_not_a_bug(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    config = tmp_path / "bad.toml"
    config.write_bytes(b'id = "SUI902"\nname = "\xff"\n')
    assert cli.main([str(trace), "--use-case", str(config)]) == 2
    assert "malformed" in capsys.readouterr().err
