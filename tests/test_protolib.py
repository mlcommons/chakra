import gzip
import io
import tempfile
import zlib
from pathlib import Path
from typing import Any

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    AttributeProto,
    GlobalMetadata,
    Int64List,
    Node,
    StringList,
)
from chakra.src.third_party.utils.protolib import decodeMessage, encodeMessage, openFileRd
from google.protobuf.message import DecodeError
from hypothesis import given, settings
from hypothesis import strategies as st

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_MAX = (1 << 64) - 1


def _write_trace(path: Path, metadata: GlobalMetadata, nodes: list[Node], *, compress: bool) -> None:
    opener: Any = gzip.open if compress else open
    with opener(path, "wb") as out:
        encodeMessage(out, metadata)
        for node in nodes:
            encodeMessage(out, node)


def _read_trace(path: Path) -> tuple[GlobalMetadata, list[Node]]:
    handle = openFileRd(str(path))
    try:
        metadata = GlobalMetadata()
        assert decodeMessage(handle, metadata)
        nodes: list[Node] = []
        node = Node()
        while decodeMessage(handle, node):
            nodes.append(node)
            node = Node()
        assert decodeMessage(handle, Node()) is False
    finally:
        handle.close()
    return metadata, nodes


@st.composite
def _attr_strategy(draw: st.DrawFn) -> AttributeProto:
    name = draw(st.text(min_size=1, max_size=24))
    kind = draw(st.sampled_from(["int64", "uint64", "string", "bool", "float", "int64_list", "string_list"]))
    if kind == "int64":
        return AttributeProto(name=name, int64_val=draw(st.integers(_INT64_MIN, _INT64_MAX)))
    if kind == "uint64":
        return AttributeProto(name=name, uint64_val=draw(st.integers(0, _UINT64_MAX)))
    if kind == "string":
        return AttributeProto(name=name, string_val=draw(st.text(max_size=40)))
    if kind == "bool":
        return AttributeProto(name=name, bool_val=draw(st.booleans()))
    if kind == "float":
        return AttributeProto(
            name=name,
            float_val=draw(st.floats(allow_nan=False, allow_infinity=False, width=32)),
        )
    if kind == "int64_list":
        values = draw(st.lists(st.integers(_INT64_MIN, _INT64_MAX), max_size=5))
        return AttributeProto(name=name, int64_list=Int64List(values=values))
    values = draw(st.lists(st.text(max_size=20), max_size=5))
    return AttributeProto(name=name, string_list=StringList(values=values))


@st.composite
def _node_strategy(draw: st.DrawFn) -> Node:
    # A proto3 Node with all default fields serializes to 0 bytes, which protolib treats as EOF.
    return Node(
        id=draw(st.integers(1, _UINT64_MAX)),
        name=draw(st.text(max_size=48)),
        data_deps=draw(st.lists(st.integers(0, 100_000), max_size=4)),
        ctrl_deps=draw(st.lists(st.integers(0, 100_000), max_size=4)),
        attr=draw(st.lists(_attr_strategy(), max_size=4)),
    )


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_roundtrip_plain_and_gzip_with_all_attribute_types(tmp_path: Path, compress: bool) -> None:
    path = tmp_path / ("trace.et.gz" if compress else "trace.et")
    metadata = GlobalMetadata(
        version="0.0.4",
        attr=[AttributeProto(name="schema", string_val="1.1.1-chakra.0.0.4")],
    )
    large_payload = "x" * 256
    nodes = [
        Node(
            id=1,
            name="op_small",
            ctrl_deps=[0],
            data_deps=[],
            attr=[
                AttributeProto(name="i64", int64_val=-42),
                AttributeProto(name="u64", uint64_val=99),
                AttributeProto(name="s", string_val="hello"),
                AttributeProto(name="b", bool_val=True),
                AttributeProto(name="f", float_val=1.5),
                AttributeProto(name="il", int64_list=Int64List(values=[-1, 0, 7])),
                AttributeProto(name="sl", string_list=StringList(values=["a", "b"])),
            ],
        ),
        Node(
            id=2,
            name=large_payload,
            ctrl_deps=[1],
            data_deps=[1],
            attr=[AttributeProto(name="payload", string_val=large_payload)],
        ),
    ]

    _write_trace(path, metadata, nodes, compress=compress)
    got_meta, got_nodes = _read_trace(path)

    assert got_meta == metadata
    assert got_nodes == nodes


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
@settings(max_examples=30, deadline=None)
@given(nodes=st.lists(_node_strategy(), min_size=1, max_size=4))
def test_roundtrip_property_for_arbitrary_nodes(compress: bool, nodes: list[Node]) -> None:
    metadata = GlobalMetadata(version="0.0.4", attr=[AttributeProto(name="tag", string_val="prop")])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("prop.et.gz" if compress else "prop.et")
        _write_trace(path, metadata, nodes, compress=compress)
        got_meta, got_nodes = _read_trace(path)

    assert got_meta == metadata
    assert got_nodes == nodes


def test_open_file_rd_exits_on_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.et"
    with pytest.raises(SystemExit) as exc_info:
        openFileRd(str(missing))
    assert exc_info.value.code == -1


def test_decode_message_on_empty_file_returns_false(tmp_path: Path) -> None:
    empty = tmp_path / "empty.et"
    empty.write_bytes(b"")
    handle = openFileRd(str(empty))
    try:
        assert decodeMessage(handle, GlobalMetadata()) is False
    finally:
        handle.close()


def test_decode_message_handles_corrupt_varint_and_zero_length() -> None:
    assert decodeMessage(io.BytesIO(b"\x00"), Node()) is False
    assert decodeMessage(io.BytesIO(b"\x80" * 10), Node()) is False
    assert decodeMessage(io.BytesIO(b"\x80\x80"), Node()) is False


def test_open_file_rd_rejects_corrupt_gzip_payload(tmp_path: Path) -> None:
    corrupt_gz = tmp_path / "corrupt.et.gz"
    corrupt_gz.write_bytes(b"\x1f\x8b\x08\x00" + b"\xff" * 32)
    with pytest.raises(zlib.error):
        openFileRd(str(corrupt_gz))


def test_decode_message_rejects_corrupt_protobuf_payload(tmp_path: Path) -> None:
    corrupt_et = tmp_path / "corrupt.et"
    corrupt_et.write_bytes(b"\x04\xff\xff\xff\xff")
    handle = openFileRd(str(corrupt_et))
    try:
        with pytest.raises(DecodeError):
            decodeMessage(handle, GlobalMetadata())
    finally:
        handle.close()


def test_decode_message_rejects_truncated_gzip_stream(tmp_path: Path) -> None:
    full_gz = tmp_path / "full.et.gz"
    metadata = GlobalMetadata(version="0.0.4")
    big_node = Node(id=1, name="".join(f"op_{i}_" for i in range(400)))
    _write_trace(full_gz, metadata, [big_node], compress=True)

    truncated_gz = tmp_path / "truncated.et.gz"
    raw = full_gz.read_bytes()
    truncated_gz.write_bytes(raw[: len(raw) // 2])

    handle = openFileRd(str(truncated_gz))
    try:
        assert decodeMessage(handle, GlobalMetadata()) is True
        with pytest.raises(EOFError):
            decodeMessage(handle, Node())
    finally:
        handle.close()
