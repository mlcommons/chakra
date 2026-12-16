"""Regressions for the must-fix findings of the review of pull request 306."""

import ast
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import DATA_OP_NODE, GlobalMetadata, Node
from chakra.src.linter import cli, index_builder, io_fields, linter, metadata_rules, new_rule, reports, rule_config
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.index_builder import is_header_wire
from chakra.src.linter.io_fields import parse_io
from chakra.src.linter.linter_config import shipped_use_cases
from chakra.src.linter.reports import stylish
from chakra.src.linter.reports.markdown import trace_anchors
from chakra.src.linter.rule_config import SEVERITIES
from families import node, write_trace

SOURCE = """
from .rule_family import Hit, RuleFamily, rule


class Mine(RuleFamily):
    prefix = "MIN"
"""
HOSTILE_NAME = "x`<img src=x onerror=alert(1)>`.et"


def cut_trace(path: Path) -> Path:
    """Write a trace and cut its last bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, [node(1, rf_id=1), node(2, rf_id=2)])
    path.write_bytes(path.read_bytes()[:-3])
    return path


@pytest.mark.parametrize("recursive", [False, True])
def test_a_trace_below_a_symlinked_folder_is_graded(tmp_path, recursive) -> None:
    (tmp_path / "in").mkdir()
    write_trace(tmp_path / "in" / "good.et", [node(1, rf_id=1)])
    cut_trace(tmp_path / "other" / "cut.et")
    (tmp_path / "in" / "link").symlink_to(tmp_path / "other", target_is_directory=True)
    argv = [str(tmp_path / "in"), "--use-case", "replay", "--cli-color", "never"]
    code = cli.main([*argv, "--recursive"] if recursive else argv)
    assert code == (1 if recursive else 2)


def test_a_symlink_loop_ends(tmp_path) -> None:
    write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    assert cli.collect_traces([tmp_path], recursive=True) == [tmp_path / "t.et"]


def test_a_linter_bug_exits_2_not_1(tmp_path, monkeypatch) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])

    def broken(*_args, **_kwargs):
        raise KeyError("bug")

    monkeypatch.setattr(cli, "lint_traces", broken)
    assert cli.main([str(trace), "--use-case", "replay", "--cli-color", "never"]) == 2


def test_a_linter_bug_in_the_decoder_is_not_a_trace_defect(tmp_path, monkeypatch) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])

    def broken(self):
        raise KeyError("bug")

    monkeypatch.setattr(index_builder.IndexBuilder, "decode", broken)
    with pytest.raises(KeyError):
        index_builder.IndexBuilder(trace).build()


def test_a_cut_trace_is_still_a_trace_defect(tmp_path) -> None:
    index = index_builder.IndexBuilder(cut_trace(tmp_path / "cut.et")).build()
    assert index.error is not None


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


@pytest.mark.parametrize("severity", [s for s in SEVERITIES if s != "fatal"])
def test_the_scaffold_imports_only_constants_that_exist(severity) -> None:
    source = new_rule.scaffold(SOURCE, "Mine", "MIN002", "min-x", "COMP_NODE", severity)
    tree = ast.parse(source)
    names = [
        a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "rule_config" for a in n.names
    ]
    assert names
    assert all(hasattr(rule_config, name) for name in names)


def test_deeply_nested_io_text_is_malformed_on_every_python() -> None:
    assert parse_io("[" * 5000 + "]" * 5000) is None
    assert parse_io("[[1, 2], [3]]") == [[1, 2], [3]]


# Findings F6 to F27 of the same review


def test_a_header_with_an_unknown_field_is_still_a_header() -> None:
    header = GlobalMetadata(version="0.0.4").SerializeToString()
    # Field 15, length-delimited, as a newer writer might add
    assert is_header_wire(header + bytes([0x7A, 0x01, 0x00]))
    # Unknown varint, fixed64 and fixed32 fields of a newer writer pass too
    assert is_header_wire(header + bytes([0x78, 0x05]))
    assert is_header_wire(header + bytes([0x79, *range(8)]))
    assert is_header_wire(header + bytes([0x7D, *range(4)]))
    # A node starts with a varint, so it is not a header
    assert not is_header_wire(bytes([0x08, 0x01]))


def test_sarif_paths_are_percent_encoded(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    log = reports.CLI_FORMATS["sarif"]([(Path("my trace.et"), result)], shipped_rules())
    assert "my%20trace.et" in log
    assert "my trace.et" not in log


def test_unknown_node_types_fold_into_one_row(tmp_path) -> None:
    nodes = [node(i, node_type=1000 + i) for i in range(1, 200)]
    result = linter.lint_trace(write_trace(tmp_path / "t.et", nodes))
    for rule_id in ("MET011", "MET013"):
        rows = [f for f in result.findings if f.rule == rule_id]
        assert 0 < len(rows) <= metadata_rules.TYPE_ROWS + 1


def test_kineto_no_stream_is_a_warning_by_default() -> None:
    assert shipped_rules()["KIN001"].severity == "warning"


def test_set_cannot_make_a_rule_fatal() -> None:
    with pytest.raises(rule_config.RuleConfigError):
        rule_config.apply_overrides(shipped_rules(), ["OPS001.severity=fatal"])


def test_an_emptied_exempt_list_can_be_set_again() -> None:
    rules = rule_config.apply_overrides(shipped_rules(), ["OPS001.exempt=", "OPS001.exempt=X*"])
    assert rules["OPS001"].exempt == ["X*"]


def test_an_unreadable_trace_reports_its_open_failure_once(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    trace.chmod(0)
    if os.access(trace, os.R_OK):
        pytest.skip("the user can read a file with mode 0")
    cli.main([str(trace), "--use-case", "replay", "--cli-color", "never"])
    assert "Failed to open" not in capsys.readouterr().out


def test_a_terminal_escape_in_a_trace_path_is_neutralised(tmp_path) -> None:
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]))
    text = "\n".join(stylish.stylish_block(Path("a\x1b]0;x\x07.et"), result, False))
    assert "\x1b" not in text


def test_a_single_node_at_time_zero_is_not_a_missing_start_time(tmp_path) -> None:
    nodes = [node(1, start=0, rf_id=1), node(2, start=10, rf_id=2), node(3, start=20, rf_id=3)]
    result = linter.lint_trace(write_trace(tmp_path / "t.et", nodes))
    assert "TIM004" not in {f.rule for f in result.findings}


def test_a_data_op_outside_the_enum_is_flagged(tmp_path) -> None:
    flagged = Node(id=1, type=DATA_OP_NODE, data_op=7)
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [flagged]))
    assert "STO012" in {f.rule for f in result.findings}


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


def test_a_failed_scaffold_leaves_every_file_unchanged(tmp_path, monkeypatch) -> None:
    before = {p: p.read_bytes() for p in new_rule.USE_CASES_DIR.glob("*.toml")}

    def broken(*_args):
        raise ValueError("no [review] table")

    monkeypatch.setattr(new_rule, "list_for_review", broken)
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-test-only-name", "COMP_NODE"])
    assert before == {p: p.read_bytes() for p in new_rule.USE_CASES_DIR.glob("*.toml")}


def test_a_use_case_name_and_description_cannot_inject_markup(tmp_path) -> None:
    hostile = "<img src=x onerror=alert(2)>"
    cases = {k: replace(c, name=hostile, description=hostile) for k, c in shipped_use_cases().items()}
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [node(1, rf_id=1)]), use_cases=cases)
    for fmt in ("markdown", "html"):
        assert "<img" not in reports.REPORT_FORMATS[fmt]([(Path("t.et"), result)], shipped_rules())


def test_a_lone_missing_start_among_absolute_times_is_flagged(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1, start=1_700_000_000), node(2, rf_id=2, start=0)])
    assert "TIM004" in {f.rule for f in linter.lint_trace(path).findings}


def test_quoted_brackets_do_not_count_as_nesting() -> None:
    assert parse_io('["' + "(" * 101 + '"]') == ["(" * 101]
    assert parse_io("['" + "\\'" + "(" * 101 + "']") is not None


def test_a_newline_in_a_file_name_cannot_add_a_console_line(tmp_path, capsys) -> None:
    cut_trace(tmp_path / "cut\n  SUI001  pass     suitable.et")
    cli.main([str(tmp_path), "--use-case", "replay", "--cli-color", "never"])
    assert not [line for line in capsys.readouterr().out.splitlines() if line.startswith("  SUI001  pass")]


def test_a_read_only_use_case_file_leaves_every_file_unchanged(monkeypatch) -> None:
    files = [Path(new_rule.__file__).with_name("dag_rules.py"), *new_rule.USE_CASES_DIR.glob("*.toml")]
    before = {p: p.read_bytes() for p in files}
    last = files[-1]
    real = Path.write_text

    def deny(self, *args, **kwargs):
        if self == last:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", deny)
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-test-only-name", "COMP_NODE"])
    monkeypatch.undo()
    assert before == {p: p.read_bytes() for p in files}


def test_deep_io_text_never_reaches_the_parsers(monkeypatch) -> None:
    """Python 3.11 parses depth 101 alike, so only this guard catches a revert in CI."""

    def parsed(*_args):
        raise AssertionError("deep text reached a parser")

    monkeypatch.setattr(io_fields.json, "loads", parsed)
    monkeypatch.setattr(io_fields, "literal_list", parsed)
    assert parse_io("[" * 101 + "]" * 101) is None


def test_a_folder_linked_twice_is_reported_under_the_first_name_in_order(tmp_path) -> None:
    (tmp_path / "real").mkdir()
    write_trace(tmp_path / "real" / "t.et", [node(1, rf_id=1)])
    (tmp_path / "blink").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "alink").symlink_to(tmp_path / "real", target_is_directory=True)
    assert cli.collect_traces([tmp_path], recursive=True) == [tmp_path / "alink" / "t.et"]


def test_html_anchors_match_the_toc_ids_of_non_ascii_and_repeated_names() -> None:
    import markdown

    names = ["dup.et", "dup.et", "名前ü.et", "a&b.et"]
    results = [(Path(n), None) for n in names]
    ids = trace_anchors(results, as_html=True)
    html_out = markdown.markdown("\n\n".join(f"## {n}" for n in names), extensions=["toc"])
    assert all(f'id="{i}"' in html_out for i in ids)
