import argparse
import re

import graphviz
import networkx as nx

from ...schema.protobuf.et_def_pb2 import GlobalMetadata, Node
from ..third_party.utils.protolib import decodeMessage as decode_message
from ..third_party.utils.protolib import openFileRd as open_file_rd


def escape_label(label: str) -> str:
    """
    Escapes special characters in labels for graph rendering.

    Args:
        label (str): The original label string.

    Returns:
        str: The escaped label string.
    """
    special_chars = "{}()<>\\[\\]|&-"
    return re.sub(f"([{special_chars}])", r"\\\1", label)


def main() -> None:
    """Generate an output graph file in the specified format (PDF, DOT, or GraphML)."""
    parser = argparse.ArgumentParser(description="Execution Trace Visualizer")
    parser.add_argument("--input_filename", type=str, required=True, help="Input Chakra execution trace filename")
    parser.add_argument(
        "--output_filename",
        type=str,
        required=True,
        help=(
            "Output graph filename. Supported extensions are pdf, dot, and graphml. "
            "Recommend using graphml for large graphs for rendering speed."
        ),
    )
    args = parser.parse_args()

    if not args.output_filename.endswith((".pdf", ".dot", ".graphml")):
        parser.error("Unknown output file extension. Must be one of pdf, dot, graphml.")

    et = open_file_rd(args.input_filename)
    try:
        node = Node()
        gm = GlobalMetadata()

        if args.output_filename.endswith((".pdf", ".dot")):
            f = graphviz.Digraph()
            decode_message(et, gm)
            while decode_message(et, node):
                escaped_label = escape_label(node.name)
                f.node(name=f"{node.id}", label=escaped_label, id=str(node.id), shape="record")

                for data_dep_id in node.data_deps:
                    f.edge(str(data_dep_id), str(node.id), arrowhead="normal")

                for ctrl_dep_id in node.ctrl_deps:
                    f.edge(str(ctrl_dep_id), str(node.id), arrowhead="tee")

            if args.output_filename.endswith(".pdf"):
                f.render(args.output_filename.removesuffix(".pdf"), format="pdf", cleanup=True)
            else:
                f.render(args.output_filename.removesuffix(".dot"), format="dot", cleanup=True)
        else:
            G = nx.DiGraph()
            decode_message(et, gm)
            while decode_message(et, node):
                G.add_node(node.id, label=node.name)

                for data_dep_id in node.data_deps:
                    G.add_edge(data_dep_id, node.id, dependency="data")

                for ctrl_dep_id in node.ctrl_deps:
                    G.add_edge(ctrl_dep_id, node.id, dependency="control")

            nx.write_graphml(G, args.output_filename)
    finally:
        et.close()


if __name__ == "__main__":
    main()
