import sys
from pathlib import Path
from typing import Any

import graphviz
import networkx as nx
import pytest
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, GlobalMetadata
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.third_party.utils.protolib import encodeMessage as encode_message
from chakra.src.visualizer.visualizer import escape_label, main


def _write_sample_et(path: Path) -> Path:
    metadata = GlobalMetadata(version="1.0.0")
    nodes = [
        ChakraNode(id=1, name="op{0}(a)", type=COMP_NODE),
        ChakraNode(id=2, name="op<1>[b]", type=COMP_NODE, data_deps=[1]),
        ChakraNode(id=3, name="op|2&c-d", type=COMP_NODE, data_deps=[2], ctrl_deps=[1]),
    ]
    with open(path, "wb") as handle:
        encode_message(handle, metadata)
        for node in nodes:
            encode_message(handle, node)
    return path


def test_escape_label() -> None:
    assert escape_label("a{b}c") == "a\\{b\\}c"
    assert escape_label("a(b)c") == "a\\(b\\)c"
    assert escape_label("a<b>c") == "a\\<b\\>c"
    assert escape_label("a[b]c") == "a\\[b\\]c"
    assert escape_label("a|b&c-d") == "a\\|b\\&c\\-d"
    assert escape_label("plain_label_123") == "plain_label_123"


def test_main_graphml_writes_nodes_and_dependency_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    et_path = _write_sample_et(tmp_path / "trace.et")
    out_path = tmp_path / "graph.graphml"

    monkeypatch.setattr(
        sys,
        "argv",
        ["chakra_visualizer", "--input_filename", str(et_path), "--output_filename", str(out_path)],
    )
    main()

    graph = nx.read_graphml(out_path)
    assert set(graph.nodes) == {"1", "2", "3"}
    assert graph.nodes["1"]["label"] == "op{0}(a)"
    assert graph.nodes["2"]["label"] == "op<1>[b]"
    assert graph.nodes["3"]["label"] == "op|2&c-d"

    edges = {(u, v): data["dependency"] for u, v, data in graph.edges(data=True)}
    assert edges == {
        ("1", "2"): "data",
        ("2", "3"): "data",
        ("1", "3"): "control",
    }


@pytest.mark.parametrize(("ext", "expected_format"), [(".pdf", "pdf"), (".dot", "dot")])
def test_main_graphviz_emits_escaped_nodes_and_dependency_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
    expected_format: str,
) -> None:
    et_path = _write_sample_et(tmp_path / "trace.et")
    out_dir = tmp_path / f"nested{ext}_dir"
    out_dir.mkdir()
    out_path = out_dir / f"graph{ext}"

    recorded: list[tuple[str, str | None, str | None, bool]] = []

    def fake_render(
        self: graphviz.Digraph,
        filename: str | None = None,
        *_args: Any,
        format: str | None = None,
        cleanup: bool = False,
        **_kwargs: Any,
    ) -> str:
        recorded.append((self.source, filename, format, cleanup))
        return f"{filename}.{format}"

    monkeypatch.setattr(graphviz.Digraph, "render", fake_render)
    monkeypatch.setattr(
        sys,
        "argv",
        ["chakra_visualizer", "--input_filename", str(et_path), "--output_filename", str(out_path)],
    )
    main()

    assert len(recorded) == 1
    source, filename, fmt, cleanup = recorded[0]
    assert filename == str(out_path).removesuffix(ext)
    assert fmt == expected_format
    assert cleanup is True
    assert escape_label("op{0}(a)") in source
    assert escape_label("op<1>[b]") in source
    assert escape_label("op|2&c-d") in source
    assert "1 -> 2 [arrowhead=normal]" in source
    assert "2 -> 3 [arrowhead=normal]" in source
    assert "1 -> 3 [arrowhead=tee]" in source


def test_main_unknown_extension_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    et_path = _write_sample_et(tmp_path / "trace.et")
    out_path = tmp_path / "graph.svg"

    monkeypatch.setattr(
        sys,
        "argv",
        ["chakra_visualizer", "--input_filename", str(et_path), "--output_filename", str(out_path)],
    )
    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 2
    assert "Unknown output file extension" in capsys.readouterr().err
