import gzip
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    COMM_COLL_NODE,
    COMP_NODE,
    MEM_LOAD_NODE,
    GlobalMetadata,
)
from chakra.schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.jsonizer.jsonizer import main
from chakra.src.third_party.utils.protolib import encodeMessage as encode_message


def _write_et(
    path: Path,
    metadata: GlobalMetadata,
    nodes: list[ChakraNode],
    *,
    compress: bool = False,
) -> Path:
    opener = gzip.open if compress else open
    with opener(path, "wb") as handle:
        encode_message(handle, metadata)
        for node in nodes:
            encode_message(handle, node)
    return path


def _decode_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    index = 0
    length = len(text)
    while True:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        obj, index = decoder.raw_decode(text, index)
        objects.append(obj)
    return objects


def _sample_trace() -> tuple[GlobalMetadata, list[ChakraNode]]:
    metadata = GlobalMetadata(
        version="1.0.0",
        attr=[ChakraAttr(name="schema", string_val="1.0.2-chakra.1.0.0")],
    )
    nodes = [
        ChakraNode(
            id=1,
            name="fwd_linear",
            type=COMP_NODE,
            duration_micros=42,
            attr=[ChakraAttr(name="is_cpu_op", bool_val=False)],
        ),
        ChakraNode(
            id=2,
            name="allreduce",
            type=COMM_COLL_NODE,
            data_deps=[1],
            ctrl_deps=[1],
            attr=[ChakraAttr(name="comm_size", int64_val=4096)],
        ),
        ChakraNode(
            id=3,
            name="load_weights",
            type=MEM_LOAD_NODE,
            data_deps=[1, 2],
        ),
    ]
    return metadata, nodes


@pytest.mark.parametrize("compress", [False, True], ids=["plain", "gzip"])
def test_main_converts_et_to_concatenated_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compress: bool) -> None:
    metadata, nodes = _sample_trace()
    suffix = ".et.gz" if compress else ".et"
    et_path = _write_et(tmp_path / f"trace{suffix}", metadata, nodes, compress=compress)
    out_path = tmp_path / "trace.json"

    monkeypatch.setattr(
        sys,
        "argv",
        ["chakra_jsonizer", "--input_filename", str(et_path), "--output_filename", str(out_path)],
    )
    main()

    objects = _decode_json_objects(out_path.read_text())
    assert len(objects) == 4
    assert objects[0] == {
        "version": "1.0.0",
        "attr": [{"name": "schema", "stringVal": "1.0.2-chakra.1.0.0"}],
    }
    assert objects[1] == {
        "id": "1",
        "name": "fwd_linear",
        "type": "COMP_NODE",
        "durationMicros": "42",
        "attr": [{"name": "is_cpu_op", "boolVal": False}],
    }
    assert objects[2] == {
        "id": "2",
        "name": "allreduce",
        "type": "COMM_COLL_NODE",
        "dataDeps": ["1"],
        "ctrlDeps": ["1"],
        "attr": [{"name": "comm_size", "int64Val": "4096"}],
    }
    assert objects[3] == {
        "id": "3",
        "name": "load_weights",
        "type": "MEM_LOAD_NODE",
        "dataDeps": ["1", "2"],
    }


def test_main_missing_required_args_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["chakra_jsonizer"])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 2
    assert "--input_filename" in capsys.readouterr().err
