"""A cut or damaged trace is a decode failure, never a shorter trace."""

from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import METADATA_NODE
from chakra.src.linter import linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.origin import TraceOrigin
from chakra.src.third_party.utils.protolib import encodeMessage
from families import node, write_trace


def rules_fired(path: Path) -> set[str]:
    """Lint the trace and return the IDs of its findings and its fatal rule."""
    result = linter.lint_trace(path, shipped_rules())
    return {f.rule for f in result.findings} | {result.fatal_rule}


def healthy(tmp_path: Path, count: int = 5) -> Path:
    return write_trace(tmp_path / "t.et", [node(i) for i in range(1, count + 1)])


def test_a_zero_byte_between_nodes_is_a_decode_failure(tmp_path) -> None:
    path = healthy(tmp_path)
    with path.open("ab") as handle:
        handle.write(b"\x00")
        encodeMessage(handle, node(9))
    assert "MET009" in rules_fired(path)


def test_a_trailing_zero_byte_is_an_end_marker(tmp_path) -> None:
    path = healthy(tmp_path)
    path.write_bytes(path.read_bytes() + b"\x00")
    assert "MET009" not in rules_fired(path)


def test_a_cut_inside_a_length_prefix_is_a_decode_failure(tmp_path) -> None:
    path = healthy(tmp_path)
    path.write_bytes(path.read_bytes() + b"\x80")
    assert "MET009" in rules_fired(path)


def test_a_trace_without_a_header_is_a_decode_failure(tmp_path) -> None:
    path = tmp_path / "t.et"
    with path.open("wb") as handle:
        for i in range(1, 4):
            encodeMessage(handle, node(i, name="", duration=0, start=0))
    assert "MET009" in rules_fired(path)


def test_an_empty_header_is_not_a_missing_header(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1), node(2)], [])
    assert "MET009" not in rules_fired(path)


def test_a_metadata_node_alone_is_an_empty_trace(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, METADATA_NODE)])
    assert "MET010" in rules_fired(path)


def test_a_metadata_node_beside_operators_is_not_empty(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, METADATA_NODE), node(2)])
    assert "MET010" not in rules_fired(path)


@pytest.mark.parametrize("version", ["", "1.0.0"])
def test_the_schema_version_does_not_change_the_origin(tmp_path, version) -> None:
    path = write_trace(tmp_path / "t.et", [node(1, duration=0, start=0)], [], version=version)
    assert linter.lint_trace(path, shipped_rules()).origin is TraceOrigin.SYNTHETIC
