"""CLI output formats, unreadable folders, damaged prefixes and hidden gate rows."""

import json
import os
import re
from pathlib import Path

import pytest
from chakra.src.linter import cli
from families import node, write_trace

BASE = ["--cli-color", "never"]
# A varint of 2**63 - 1 that no trace can honor, then one payload byte
HUGE_PREFIX = b"\xff" * 8 + b"\x3f" + b"x"
OVERFLOW_PREFIX = b"\xff" * 9 + b"\x7f" + b"x"
# Re-grades OPS002 (a pass-capable rule) to error for a custom use case
REGRADE = "\n".join(
    [
        'id = "SUI900"',
        'name = "Mine"',
        'description = "x"',
        "[suitable]",
        'rules = ["OPS002"]',
        "[severity]",
        'OPS002 = "error"',
        "",
    ]
)


def good_trace(folder: Path, name: str = "t.et") -> Path:
    folder.mkdir(exist_ok=True, parents=True)
    return write_trace(folder / name, [node(1), node(2)])


@pytest.mark.parametrize("fmt", ["json", "sarif"])
def test_cli_format_writes_a_parseable_file(tmp_path, fmt) -> None:
    out = tmp_path / f"out.{fmt}"
    argv = [str(good_trace(tmp_path)), "--use-case", "replay", "--cli-output", str(out), "--cli-format", fmt, *BASE]
    assert cli.main(argv) in (0, 1)
    assert json.loads(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("tail", [HUGE_PREFIX, OVERFLOW_PREFIX])
def test_a_huge_length_prefix_is_a_decode_failure_not_a_linter_bug(tmp_path, capsys, tail) -> None:
    trace = good_trace(tmp_path)
    trace.write_bytes(trace.read_bytes() + tail)
    assert cli.main([str(trace), "--use-case", "replay", *BASE]) == 1
    assert "internal linter failure" not in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs permission checks")
def test_an_unreadable_subfolder_stops_a_recursive_run(tmp_path, capsys) -> None:
    good_trace(tmp_path)
    sub = tmp_path / "sub"
    good_trace(sub)
    sub.chmod(0)
    try:
        code = cli.main([str(tmp_path), "--recursive", "--use-case", "simulator", *BASE])
    finally:
        sub.chmod(0o700)
    assert code == 2
    assert str(sub) in capsys.readouterr().err


def test_a_regraded_pass_rule_that_fails_the_gate_is_listed(tmp_path, capsys) -> None:
    case = tmp_path / "mine.toml"
    case.write_text(REGRADE, encoding="utf-8")
    trace = write_trace(tmp_path / "k.et", [node(1, is_cpu_op=False, name="kernel")])
    code = cli.main([str(trace), "--use-case", str(case), *BASE])
    assert code == 1
    assert "OPS002" in capsys.readouterr().out


@pytest.mark.parametrize(("fmt", "ext"), [("json", "json"), ("sarif", "sarif")])
def test_a_regraded_pass_rule_renders_in_every_format(tmp_path, fmt, ext) -> None:
    case = tmp_path / "mine.toml"
    case.write_text(REGRADE, encoding="utf-8")
    trace = write_trace(tmp_path / "k.et", [node(1, is_cpu_op=False, name="kernel")])
    out = tmp_path / f"o.{ext}"
    report = tmp_path / "r.html"
    argv = [str(trace), "--use-case", str(case), "--cli-output", str(out), "--cli-format", fmt]
    assert cli.main([*argv, "--report-output", str(report), "--report-format", "html", *BASE]) == 1
    assert "OPS002" in out.read_text(encoding="utf-8")


def test_a_failed_gate_never_prints_no_problems(tmp_path, capsys) -> None:
    # Analysis re-grades MET014 from info to error, so no row counts as a problem
    cpu = node(1, is_cpu_op=True, op_schema="aten::z() -> Tensor")
    trace = write_trace(tmp_path / "syn.et", [cpu], meta=[], version="1.0.0")
    assert cli.main([str(trace), "--use-case", "analysis", *BASE]) == 1
    summary = capsys.readouterr().out.strip().splitlines()[-1]
    assert "No problems" not in summary
    assert "not suitable for analysis" in summary


def test_a_trace_named_twice_is_graded_once(tmp_path) -> None:
    trace = good_trace(tmp_path)
    assert cli.collect_traces([tmp_path, trace, trace]) == [trace]


def test_cli_output_dash_is_refused_instead_of_written_to_a_file(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    argv = [str(good_trace(tmp_path)), "--use-case", "replay", "--cli-output", "-", *BASE]
    assert cli.main(argv) == 2
    assert not (tmp_path / "-").exists()
    assert "--cli-output" in capsys.readouterr().err


def test_a_zero_byte_file_is_a_decode_failure(tmp_path, capsys) -> None:
    trace = tmp_path / "e.et"
    trace.write_bytes(b"")
    assert cli.main([str(trace), "--use-case", "replay", *BASE]) == 1
    out = capsys.readouterr().out
    assert "MET009" in out
    assert "MET010" not in out


def test_html_summary_links_match_the_heading_ids_of_repeated_names(tmp_path) -> None:
    first, second = good_trace(tmp_path / "a"), good_trace(tmp_path / "b")
    report = tmp_path / "r.html"
    argv = [str(first), str(second), "--use-case", "replay", "--report-output", str(report)]
    cli.main([*argv, "--report-format", "html", *BASE])
    page = report.read_text(encoding="utf-8")
    links = set(re.findall(r'href="#([^"]+)"', page))
    ids = set(re.findall(r'id="([^"]+)"', page))
    assert links and links <= ids


def test_a_backslash_before_a_pipe_keeps_the_pipe_escaped() -> None:
    from chakra.src.linter.reports.markdown import cell

    # The backslash is escaped first, so the pipe still reads as cell text
    assert cell("a\\|b") == "a\\\\\\|b"
