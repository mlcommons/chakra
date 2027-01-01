import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch

import networkx as nx
from chakra.schema.protobuf.et_def_pb2 import COMP_NODE, GlobalMetadata, Node
from chakra.src.third_party.utils.protolib import encodeMessage as encode_message
from chakra.src.visualizer.visualizer import escape_label, main


def test_escape_label() -> None:
    """
    Tests the escape_label function.
    """
    assert escape_label("a{b}c") == "a\\{b\\}c"
    assert escape_label("a(b)c") == "a\\(b\\)c"
    assert escape_label("a<b>c") == "a\\<b\\>c"
    assert escape_label("a[b]c") == "a\\[b\\]c"
    assert escape_label("a|b&c-d") == "a\\|b\\&c\\-d"


@patch("chakra.src.visualizer.visualizer.open_file_rd")
@patch("chakra.src.visualizer.visualizer.decode_message")
@patch("chakra.src.visualizer.visualizer.graphviz.Digraph")
def test_main_pdf(mock_graphviz_digraph, mock_decode_message, mock_open_file_rd) -> None:
    """
    Tests the main function for PDF output.
    """
    with tempfile.NamedTemporaryFile(suffix=".pdf") as temp_output:
        args = argparse.Namespace(input_filename="input_file", output_filename=temp_output.name)
        mock_node = mock_open_file_rd.return_value
        mock_global_metadata = mock_open_file_rd.return_value

        mock_decode_message.side_effect = [mock_global_metadata, mock_node, False]

        with patch("argparse.ArgumentParser.parse_args", return_value=args):
            main()

        mock_open_file_rd.assert_called_with("input_file")
        mock_decode_message.assert_called()
        mock_graphviz_digraph.return_value.render.assert_called()


@patch("chakra.src.visualizer.visualizer.open_file_rd")
@patch("chakra.src.visualizer.visualizer.decode_message")
@patch("chakra.src.visualizer.visualizer.nx.write_graphml")
def test_main_graphml(mock_write_graphml, mock_decode_message, mock_open_file_rd) -> None:
    """
    Tests the main function for GraphML output.
    """
    with tempfile.NamedTemporaryFile(suffix=".graphml") as temp_output:
        args = argparse.Namespace(input_filename="input_file", output_filename=temp_output.name)
        mock_node = mock_open_file_rd.return_value
        mock_global_metadata = mock_open_file_rd.return_value

        mock_decode_message.side_effect = [mock_global_metadata, mock_node, False]

        with patch("argparse.ArgumentParser.parse_args", return_value=args):
            main()

        mock_open_file_rd.assert_called_with("input_file")
        mock_decode_message.assert_called()
        mock_write_graphml.assert_called()


def _write_graphml(tmp_path: Path, nodes: list[Node]) -> nx.Graph:
    """Write the nodes to an .et file, run the visualizer on it and read the GraphML output back."""
    et_path = tmp_path / "trace.et"
    graphml_path = tmp_path / "trace.graphml"
    with open(et_path, "wb") as et:
        encode_message(et, GlobalMetadata(version="0.0.4"))
        for node in nodes:
            encode_message(et, node)

    args = argparse.Namespace(input_filename=str(et_path), output_filename=str(graphml_path))
    with patch("argparse.ArgumentParser.parse_args", return_value=args):
        main()
    return nx.read_graphml(graphml_path)


def test_graphml_keeps_data_and_control_dependency_on_same_parent(tmp_path: Path) -> None:
    """
    Tests that a data and a control dependency on the same parent are both written, each with its own edge id.
    """
    graph = _write_graphml(
        tmp_path,
        [
            Node(id=1, name="parent", type=COMP_NODE),
            Node(id=2, name="child", type=COMP_NODE, data_deps=[1], ctrl_deps=[1]),
            Node(id=3, name="grandchild", type=COMP_NODE, data_deps=[2], ctrl_deps=[2]),
        ],
    )

    edges = sorted((src, dst, data["dependency"]) for src, dst, data in graph.edges(data=True))
    assert edges == [("1", "2", "control"), ("1", "2", "data"), ("2", "3", "control"), ("2", "3", "data")]
    assert isinstance(graph, nx.MultiDiGraph)
    assert len({key for _, _, key in graph.edges(keys=True)}) == 4


def test_graphml_without_shared_parent_reads_back_as_simple_graph(tmp_path: Path) -> None:
    """
    Tests that a trace without parallel dependencies still reads back as a plain directed graph.
    """
    graph = _write_graphml(
        tmp_path,
        [
            Node(id=1, name="root", type=COMP_NODE),
            Node(id=2, name="data_child", type=COMP_NODE, data_deps=[1]),
            Node(id=3, name="ctrl_child", type=COMP_NODE, data_deps=[2], ctrl_deps=[1]),
        ],
    )

    assert not graph.is_multigraph()
    assert dict(graph.nodes(data="label")) == {"1": "root", "2": "data_child", "3": "ctrl_child"}
    edges = {(src, dst): data["dependency"] for src, dst, data in graph.edges(data=True)}
    assert edges == {("1", "2"): "data", ("2", "3"): "data", ("1", "3"): "control"}
