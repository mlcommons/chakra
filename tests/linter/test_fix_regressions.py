"""Regressions for the issues of the review of the linter branch."""

from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import AttributeProto
from chakra.src.linter import cli, linter, new_rule, parallel, reports
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.index_builder import IndexBuilder
from chakra.src.linter.messages import placeholder_text
from chakra.src.third_party.utils.protolib import encodeMessage
from families import node, write_trace

HOSTILE_SCHEMA = "<img src=x onerror=alert(1)> \x1b[2J\x1b]0;pwned\x07"


def hostile_trace(tmp_path: Path) -> Path:
    """Write a PyTorch-style trace whose schema value carries markup and escapes."""
    meta = [
        AttributeProto(name="schema", string_val=HOSTILE_SCHEMA),
        AttributeProto(name="pid", uint64_val=1),
    ]
    return write_trace(tmp_path / "t.et", [node(1, rf_id=1)], meta=meta, version="0.0.4")


def test_trace_text_cannot_inject_html_into_the_report(tmp_path) -> None:
    result = linter.lint_trace(hostile_trace(tmp_path))
    text = " ".join(f.text() for f in result.findings)
    assert "MET008" in {f.rule for f in result.findings}, "the probe must reach a message"
    assert "<img" in text
    rules = shipped_rules()
    for as_html in (False, True):
        report = reports.REPORT_FORMATS["html" if as_html else "markdown"]([(Path("t.et"), result)], rules)
        assert "<img" not in report


def test_trace_text_cannot_carry_control_characters() -> None:
    assert placeholder_text("a\x1b[2Jb\x07") == "a?[2Jb?"
    assert placeholder_text(1234) == "1,234"


def test_escapes_from_a_trace_do_not_reach_the_terminal(tmp_path, capsys) -> None:
    path = hostile_trace(tmp_path)
    cli.main([str(path), "--use-case", "replay", "--cli-color", "never"])
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out


def test_a_use_case_file_cannot_take_the_key_of_a_shipped_one(tmp_path, capsys) -> None:
    clone = tmp_path / "replay.toml"
    clone.write_text('id = "SUI900"\nname = "Mine"\ndescription = "Mine."\n', encoding="utf-8")
    path = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(path), "--use-case", str(clone)]) == 2
    assert "already used" in capsys.readouterr().err


def test_the_shipped_file_given_by_path_is_accepted(tmp_path) -> None:
    shipped = cli.USE_CASES_DIR / "replay.toml"
    path = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(path), "--use-case", str(shipped)]) in (0, 1)


def test_an_empty_use_case_mapping_is_not_replaced_by_the_shipped_ones(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1)])
    result = linter.lint_trace(path, use_cases={})
    assert result.use_cases == {}


def test_an_empty_header_trace_still_counts_its_nodes(tmp_path) -> None:
    path = tmp_path / "t.et"
    with path.open("wb") as handle:
        handle.write(b"\x00")
        for i in (1, 2, 3):
            encodeMessage(handle, node(i))
    assert IndexBuilder.count_nodes(path) == 3


def test_the_scaffold_names_a_review_list_it_cannot_find() -> None:
    with pytest.raises(ValueError, match="no \\[review\\]"):
        new_rule.list_for_review('id = "x"', "DAG002", "dag-x", "warning")
    with pytest.raises(ValueError, match="closing"):
        new_rule.list_for_review("[review]\nrules = [\n", "DAG002", "dag-x", "warning")


def test_the_scaffold_refuses_an_installed_package(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(new_rule, "__file__", str(tmp_path / "a" / "b" / "new_rule.py"))
    with pytest.raises(SystemExit) as stop:
        new_rule.main(["STO", "sto-probe", "STORAGE_NODE"])
    assert stop.value.code == 2
    assert "source checkout" in capsys.readouterr().err


def test_a_shard_is_decoded_from_a_mapped_range_without_a_copy(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in range(1, 400)])
    shards = parallel.split_trace(path, 4) or []
    assert len(shards) > 1
    seen = [parallel.scan_shard(path, s, shipped_rules()).index for s in shards]
    assert sum(len(i.node_type) for i in seen) == 399


def test_workers_never_run_ahead_of_the_window(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(parallel, "MIN_PARALLEL_BYTES", 0)
    path = write_trace(tmp_path / "t.et", [node(i) for i in range(1, 600)])
    shards = parallel.split_trace(path, 12) or []
    submitted: list[int] = []
    real = parallel.ProcessPoolExecutor.submit

    def counting(self, fn, *args):
        submitted.append(args[-1])
        return real(self, fn, *args)

    monkeypatch.setattr(parallel.ProcessPoolExecutor, "submit", counting)
    results = parallel.scan_shards(path, shards, 2, shipped_rules())
    first = next(results)
    assert first.index.node_type
    assert len(submitted) <= 2 * parallel.RANGES_PER_JOB + 1 < len(shards)
    assert len(list(results)) == len(shards) - 1
    assert sorted(submitted) == list(range(len(shards)))
