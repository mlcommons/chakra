"""Rule verdicts at the boundaries of trace data."""

from chakra.schema.protobuf.et_def_pb2 import DATA_OP_NODE, Node
from chakra.src.linter import cli, linter, metadata_rules
from chakra.src.linter.metadata_rules import MetadataRules
from families import node, write_trace

ARGS = ["--cli-color", "never"]


def test_unknown_node_types_fold_into_one_row(tmp_path) -> None:
    nodes = [node(i, node_type=1000 + i) for i in range(1, 200)]
    result = linter.lint_trace(write_trace(tmp_path / "t.et", nodes))
    for rule_id in ("MET011", "MET013"):
        rows = [f for f in result.findings if f.rule == rule_id]
        assert 0 < len(rows) <= metadata_rules.TYPE_ROWS + 1


def test_a_single_node_at_time_zero_is_not_a_missing_start_time(tmp_path) -> None:
    nodes = [node(1, start=0, rf_id=1), node(2, start=10, rf_id=2), node(3, start=20, rf_id=3)]
    result = linter.lint_trace(write_trace(tmp_path / "t.et", nodes))
    assert "TIM004" not in {f.rule for f in result.findings}


def test_a_lone_missing_start_among_absolute_times_is_flagged(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1, start=1_700_000_000), node(2, rf_id=2, start=0)])
    assert "TIM004" in {f.rule for f in linter.lint_trace(path).findings}


def test_a_data_op_outside_the_enum_is_flagged(tmp_path) -> None:
    flagged = Node(id=1, type=DATA_OP_NODE, data_op=7)
    result = linter.lint_trace(write_trace(tmp_path / "t.et", [flagged]))
    assert "STO012" in {f.rule for f in result.findings}


def test_a_synthetic_trace_of_zero_duration_nodes_needs_simulator_review(tmp_path, capsys) -> None:
    nodes = [node(1, duration=0, start=0), node(2, duration=0, start=0)]
    trace = write_trace(tmp_path / "syn.et", nodes, meta=[], version="1.0.0")
    assert cli.main([str(trace), "--use-case", "simulator", *ARGS]) == 0
    out = capsys.readouterr().out
    assert "TIM003" in out
    assert "review needed for Simulator use due to TIM003" in out


def test_a_huge_schema_number_is_unsupported_not_a_crash() -> None:
    assert MetadataRules.schema_supported("1.2." + "1" * 5000) is False
