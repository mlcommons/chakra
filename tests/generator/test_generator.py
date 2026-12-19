import sys
from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    ALL_GATHER,
    ALL_REDUCE,
    ALL_TO_ALL,
    BARRIER,
    BROADCAST,
    COMM_COLL_NODE,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    MEM_LOAD_NODE,
    MEM_STORE_NODE,
    METADATA_NODE,
    REDUCE_SCATTER,
)
from chakra.schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.generator.generator import main

from tests.invariants import assert_valid_et_trace

EXPECTED_TOPOLOGIES = (
    "one_metadata_node_all_types",
    "one_remote_mem_load_node",
    "one_remote_mem_store_node",
    "one_comp_node",
    "two_comp_nodes_independent",
    "two_comp_nodes_dependent",
    "ALL_REDUCE",
    "ALL_TO_ALL",
    "ALL_GATHER",
    "REDUCE_SCATTER",
    "BROADCAST",
    "BARRIER",
    "one_comm_send_node",
    "one_comm_recv_node",
)


def _attrs(node: ChakraNode) -> dict[str, ChakraAttr]:
    return {attr.name: attr for attr in node.attr}


def test_generator_main_produces_valid_et_traces_for_all_topologies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_generator",
            "--num_npus",
            "2",
            "--default_runtime",
            "12",
            "--default_tensor_size",
            "2048",
            "--default_comm_size",
            "4096",
        ],
    )
    main()

    generated = sorted(p.name for p in tmp_path.glob("*.et"))
    expected_files = sorted(f"{name}.{npu}.et" for name in EXPECTED_TOPOLOGIES for npu in range(2))
    assert generated == expected_files

    for filename in expected_files:
        require_deps = filename.startswith("two_comp_nodes_dependent.")
        summary = assert_valid_et_trace(tmp_path / filename, min_nodes=1, require_data_deps=require_deps)
        assert summary.metadata.version == "1.0.0"

    meta_summary = assert_valid_et_trace(tmp_path / "one_metadata_node_all_types.0.et")
    assert len(meta_summary.nodes) == 1
    meta_node = meta_summary.nodes[0]
    assert meta_node.type == METADATA_NODE
    meta_attrs = _attrs(meta_node)
    assert len(meta_attrs) == 30
    assert meta_attrs["int64"].int64_val == 9876543210
    assert list(meta_attrs["bool_list"].bool_list.values) == [i % 2 == 0 for i in range(10)]
    assert meta_attrs["bytes"].bytes_val == b"12345"

    load_node = assert_valid_et_trace(tmp_path / "one_remote_mem_load_node.0.et").nodes[0]
    assert load_node.type == MEM_LOAD_NODE
    assert _attrs(load_node)["tensor_size"].uint64_val == 2048
    assert _attrs(load_node)["is_cpu_op"].bool_val is False

    store_node = assert_valid_et_trace(tmp_path / "one_remote_mem_store_node.0.et").nodes[0]
    assert store_node.type == MEM_STORE_NODE
    assert _attrs(store_node)["tensor_size"].uint64_val == 2048

    comp_node = assert_valid_et_trace(tmp_path / "one_comp_node.0.et").nodes[0]
    assert comp_node.type == COMP_NODE
    assert comp_node.duration_micros == 12

    indep_nodes = assert_valid_et_trace(tmp_path / "two_comp_nodes_independent.0.et").nodes
    assert len(indep_nodes) == 2
    assert all(node.duration_micros == 12 and list(node.data_deps) == [] for node in indep_nodes)

    for npu in range(2):
        dep_nodes = assert_valid_et_trace(tmp_path / f"two_comp_nodes_dependent.{npu}.et", require_data_deps=True).nodes
        assert len(dep_nodes) == 2
        parent, child = dep_nodes
        assert parent.duration_micros == 12
        assert child.duration_micros == 12
        assert list(parent.data_deps) == []
        assert list(child.data_deps) == [parent.id]

    collective_specs = [
        ("ALL_REDUCE", ALL_REDUCE, 4096),
        ("ALL_TO_ALL", ALL_TO_ALL, 4096),
        ("ALL_GATHER", ALL_GATHER, 4096),
        ("REDUCE_SCATTER", REDUCE_SCATTER, 4096),
        ("BROADCAST", BROADCAST, 4096),
        ("BARRIER", BARRIER, 0),
    ]
    for name, expected_comm_type, expected_size in collective_specs:
        coll_node = assert_valid_et_trace(tmp_path / f"{name}.0.et").nodes[0]
        assert coll_node.type == COMM_COLL_NODE
        assert coll_node.name == name
        assert _attrs(coll_node)["comm_type"].int64_val == expected_comm_type
        assert _attrs(coll_node)["comm_size"].int64_val == expected_size

    send_node = assert_valid_et_trace(tmp_path / "one_comm_send_node.0.et").nodes[0]
    assert send_node.type == COMM_SEND_NODE
    assert _attrs(send_node)["tensor_size"].uint64_val == 2048

    recv_node = assert_valid_et_trace(tmp_path / "one_comm_recv_node.0.et").nodes[0]
    assert recv_node.type == COMM_RECV_NODE
    assert _attrs(recv_node)["tensor_size"].uint64_val == 2048
