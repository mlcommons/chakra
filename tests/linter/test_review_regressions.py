"""Gate regressions found by an adversarial review of the linter."""

import io
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, INVALID_NODE
from chakra.src.linter import cli, linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.io_fields import literal_list, parse_io
from chakra.src.linter.replay_rules import check_io
from chakra.src.third_party.utils.protolib import encodeMessage
from families import node, write_trace

PROBE = 'id = "SUI900"\nname = "Probe"\ndescription = "Probe text."\n'


def fired(path: Path) -> set[str]:
    result = linter.lint_trace(path, shipped_rules())
    return {f.rule for f in result.findings} | {result.fatal_rule}


def probe(tmp_path: Path, rules: str = "", severity: str = "") -> str:
    path = tmp_path / "probe.toml"
    listing = f"[suitable]\nrules = {rules}\n" if rules else ""
    path.write_text(PROBE + listing + (f"[severity]\n{severity}\n" if severity else ""), encoding="utf-8")
    return str(path)


def test_a_headerless_trace_is_a_decode_failure_for_any_first_node_name(tmp_path) -> None:
    for name in ("aten::add", "AllReduce", "matmul"):
        path = tmp_path / f"{name.replace(':', '_')}.et"
        with path.open("wb") as handle:
            for i in (1, 2, 3):
                encodeMessage(handle, node(i, name=name))
        assert "MET009" in fired(path), name


def test_an_upper_case_extension_is_collected(tmp_path) -> None:
    (tmp_path / "a.ET").write_bytes(b"")
    (tmp_path / "b.et").write_bytes(b"")
    assert [p.name for p in cli.collect_traces([tmp_path])] == ["a.ET", "b.et"]


def test_an_empty_folder_beside_a_good_trace_exits_2(tmp_path, capsys) -> None:
    good = write_trace(tmp_path / "t.et", [node(1)])
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main([str(good), str(empty), "--use-case", "replay"]) == 2
    assert "empty" in capsys.readouterr().err


def test_an_unset_node_type_is_flagged(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, INVALID_NODE), node(2, COMP_NODE)])
    assert "MET011" in fired(path)


def test_an_op_schema_without_a_signature_is_not_ready() -> None:
    probe_node = node(1)
    probe_node.inputs.values = "[1]"
    probe_node.inputs.shapes = "[[1]]"
    probe_node.inputs.types = "['Tensor']"
    probe_node.outputs.values = "[]"
    probe_node.outputs.shapes = "[]"
    probe_node.outputs.types = "[]"
    assert check_io(probe_node, "garbage") == "OPS008"


@pytest.mark.parametrize("text", ["{[1]: 2}", "[{[1]}]", "[" * 5000 + "]" * 5000])
def test_odd_io_text_is_malformed_not_a_crash(text) -> None:
    assert literal_list(text) is None
    assert parse_io(text) is None


def test_a_rules_table_severity_wins_over_the_use_case_regrade_as_set_does(tmp_path) -> None:
    dup = node(2)
    dup.data_deps.extend([1, 1])
    path = write_trace(tmp_path / "t.et", [node(1), dup])
    case = Path(probe(tmp_path, "['DAG004']", 'DAG004 = "error"'))
    assert cli.main([str(path), "--use-case", str(case), "--cli-color", "never"]) == 1
    # The table pins the severity as `--set` does, so the re-grade no longer gates
    case.write_text(case.read_text(encoding="utf-8") + '[rules.DAG004]\nseverity = "info"\n', encoding="utf-8")
    assert cli.main([str(path), "--use-case", str(case), "--cli-color", "never"]) == 0


def test_a_set_severity_wins_over_the_use_case_regrade(tmp_path) -> None:
    dup = node(2)
    dup.data_deps.extend([1, 1])
    path = write_trace(tmp_path / "t.et", [node(1), dup])
    args = [str(path), "--use-case", probe(tmp_path, "['DAG004']", 'DAG004 = "error"'), "--cli-color", "never"]
    assert cli.main(args) == 1
    assert cli.main([*args, "--set", "DAG004.severity=info"]) == 0


def test_a_use_case_file_cannot_reuse_a_shipped_id_or_name(tmp_path, capsys) -> None:
    path = tmp_path / "clone.toml"
    path.write_text('id = "SUI001"\nname = "Replay"\ndescription = "Clone."\n', encoding="utf-8")
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(trace), "--use-case", str(path)]) == 2
    assert "already used" in capsys.readouterr().err


def test_an_unencodable_console_does_not_change_the_exit_code(tmp_path, monkeypatch) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1), node(2)], meta=[])
    raw = io.BytesIO()
    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(raw, encoding="ascii"))
    assert cli.main([str(trace), "--use-case", probe(tmp_path), "--cli-color", "never"]) == 0


def test_converter_style_header_is_graded_as_synthetic(tmp_path) -> None:
    from chakra.schema.protobuf.et_def_pb2 import AttributeProto

    meta = [
        AttributeProto(name="schema", string_val="1.0.2-chakra.1.0.0"),
        AttributeProto(name="input_file", string_val="x"),
    ]
    path = write_trace(tmp_path / "t.et", [node(1)], meta=meta)
    assert linter.lint_trace(path, shipped_rules()).origin.value == "synthetic"


def test_a_trace_in_a_subfolder_is_never_skipped_without_a_word(tmp_path, capsys) -> None:
    write_trace(tmp_path / "good.et", [node(1)])
    (tmp_path / "sub").mkdir()
    bad = node(2)
    bad.ctrl_deps.append(3)
    other = node(3)
    other.ctrl_deps.append(2)
    write_trace(tmp_path / "sub" / "bad.et", [bad, other])
    args = [str(tmp_path), "--use-case", probe(tmp_path, "['DAG005']"), "--cli-color", "never"]
    assert cli.main(args) == 2
    assert "--recursive" in capsys.readouterr().err
    assert cli.main([*args, "--recursive"]) == 1


def test_a_repeated_node_id_drops_the_earlier_stored_attributes(tmp_path) -> None:
    path = write_trace(tmp_path / "dup.et", [node(5, scope=99), node(5)])
    index = linter.IndexBuilder(path, None, []).build(1, shipped_rules())
    assert not index.has_attr(5, "scope")
