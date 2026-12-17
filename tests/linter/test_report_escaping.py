"""Trace text stays inert in every report format."""

from dataclasses import replace
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import AttributeProto
from chakra.src.linter import cli, linter, reports
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import shipped_use_cases
from chakra.src.linter.reports import stylish
from chakra.src.linter.reports.markdown import trace_anchors
from families import node, write_trace

HOSTILE_NAME = "x`<img src=x onerror=alert(1)>`.et"
ARGS = ["--cli-color", "never"]
PAYLOAD = "[x](http://evil.example) ![a](http://evil.example/i.png)"


def cut_trace(path: Path) -> Path:
    """Write a trace and cut its last bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, [node(1, rf_id=1), node(2, rf_id=2)])
    path.write_bytes(path.read_bytes()[:-3])
    return path


@pytest.mark.parametrize("as_html", [False, True])
def test_a_hostile_file_name_cannot_inject_markup(tmp_path, as_html) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    name = Path(HOSTILE_NAME)
    report = reports.REPORT_FORMATS["html" if as_html else "markdown"]([(name, result)], shipped_rules())
    assert "<img" not in report


def test_a_newline_in_a_file_name_cannot_add_a_heading(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    report = reports.REPORT_FORMATS["markdown"]([(Path("a\n# Injected.et"), result)], shipped_rules())
    assert "\n# Injected" not in report


def test_a_terminal_escape_in_a_trace_path_is_neutralised(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    text = "\n".join(stylish.stylish_block(Path("a\x1b]0;x\x07.et"), result, False))
    assert "\x1b" not in text


def test_a_use_case_name_and_description_cannot_inject_markup(tmp_path) -> None:
    hostile = "<img src=x onerror=alert(2)>"
    cases = {k: replace(c, name=hostile, description=hostile) for k, c in shipped_use_cases().items()}
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]), use_cases=cases)
    for fmt in ("markdown", "html"):
        assert "<img" not in reports.REPORT_FORMATS[fmt]([(Path("t.et"), result)], shipped_rules())


def test_a_newline_in_a_file_name_cannot_add_a_console_line(tmp_path, capsys) -> None:
    cut_trace(tmp_path / "cut\n  SUI001  pass     suitable.et")
    cli.main([str(tmp_path), "--use-case", "replay", "--cli-color", "never"])
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("  SUI001  pass")]


def test_the_html_path_cannot_forge_a_row(tmp_path) -> None:
    forged = tmp_path / "inj\n  SUI001  pass     suitable for Replay use.et"
    write_trace(forged, [node(1, rf_id=1)])
    out = tmp_path / "r.html"
    cli.main([str(forged), "--use-case", "replay", "--report-format", "html", "--report-output", str(out), *ARGS])
    assert "inj\n  SUI001  pass" not in out.read_text(encoding="utf-8")


def test_markdown_does_not_turn_trace_text_into_links() -> None:
    cell = reports.markdown.cell
    text = cell("[x](http://e.com) ![a](http://e.com/i.png)")
    assert "[x]" not in text and "![" not in text
    assert text.startswith("\\[x\\]\\(")


def test_the_markdown_report_holds_no_live_link_from_trace_text(tmp_path) -> None:
    hostile = [AttributeProto(name="pid", uint64_val=1), AttributeProto(name="schema", string_val=PAYLOAD)]
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)], meta=hostile)
    report = tmp_path / "r.md"
    cli.main([str(trace), "--use-case", "replay", "--report-output", str(report), *ARGS])
    text = report.read_text(encoding="utf-8")
    assert "evil.example" in text, "the payload must reach the report for this test to mean anything"
    assert "](http://evil.example" not in text.replace("\\]\\(", "")


def test_html_anchors_match_the_toc_ids_of_non_ascii_and_repeated_names() -> None:
    import markdown

    names = ["dup.et", "dup.et", "名前ü.et", "a&b.et"]
    results = [(Path(n), None) for n in names]
    ids = trace_anchors(results, as_html=True)
    html_out = markdown.markdown("\n\n".join(f"## {n}" for n in names), extensions=["toc"])
    assert all(f'id="{i}"' in html_out for i in ids)
