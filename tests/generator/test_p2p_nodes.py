import sys
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import COMM_RECV_NODE, COMM_SEND_NODE, AttributeProto, GlobalMetadata, Node
from chakra.src.generator.generator import main
from chakra.src.linter import cli
from chakra.src.third_party.utils.protolib import decodeMessage as decode_message


def read_attrs(path: Path, node_type: int) -> dict[str, AttributeProto]:
    """Return the attributes of the only node in the trace."""
    node = Node()
    with path.open("rb") as et:
        assert decode_message(et, GlobalMetadata())
        assert decode_message(et, node)
        assert not decode_message(et, Node())
    assert node.type == node_type
    return {attr.name: attr for attr in node.attr}


@pytest.mark.parametrize("num_npus", [1, 4])
def test_send_and_recv_nodes_form_a_ring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_npus: int) -> None:
    """Each send matches the receive of its destination, and the simulator use case accepts both traces."""
    monkeypatch.chdir(tmp_path)
    argv = ["chakra_generator", "--num_npus", str(num_npus)]
    monkeypatch.setattr(sys, "argv", [*argv, "--default_tensor_size", "2048", "--default_comm_size", "4096"])
    main()

    traces = [f"one_comm_{kind}_node.{npu_id}.et" for kind in ("send", "recv") for npu_id in range(num_npus)]
    assert cli.main([*traces, "--use-case", "simulator"]) == 0

    for npu_id in range(num_npus):
        peer = (npu_id + 1) % num_npus
        send = read_attrs(tmp_path / f"one_comm_send_node.{npu_id}.et", COMM_SEND_NODE)
        recv = read_attrs(tmp_path / f"one_comm_recv_node.{peer}.et", COMM_RECV_NODE)
        for attrs in (send, recv):
            values = {name: attrs[name].int64_val for name in ("comm_size", "comm_src", "comm_dst", "comm_tag")}
            assert values == {"comm_size": 4096, "comm_src": npu_id, "comm_dst": peer, "comm_tag": 0}
            assert attrs["comm_size"].WhichOneof("value") == "int64_val"
            assert attrs["tensor_size"].uint64_val == 2048
