"""Exit codes and fault isolation for linter bugs and bad traces."""

from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import AttributeProto
from chakra.src.linter import cli, index_builder
from families import node, write_trace

ARGS = ["--cli-color", "never"]


def cut_trace(path: Path) -> Path:
    """Write a trace and cut its last bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, [node(1, rf_id=1), node(2, rf_id=2)])
    path.write_bytes(path.read_bytes()[:-3])
    return path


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
