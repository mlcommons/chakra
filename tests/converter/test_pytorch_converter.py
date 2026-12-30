import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    ALL_GATHER,
    ALL_REDUCE,
    ALL_TO_ALL,
    BROADCAST,
    COMM_COLL_NODE,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    REDUCE_SCATTER,
)
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.converter.converter_node import ConverterNode, ConverterNodeType
from chakra.src.converter.pytorch_converter import PyTorchConverter
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.host_trace.trace import HostTrace
from chakra.src.trace_link.chakra_device_trace_loader import ChakraDeviceTraceLoader
from chakra.src.trace_link.trace_linker import TraceLinker


@pytest.fixture
def sample_pytorch_data() -> Dict:
    return {
        "schema": "1.0.2-chakra.0.0.4",
        "pid": 1234,
        "time": "2023-01-01 12:00:00",
        "start_ts": 1000,
        "finish_ts": 2000,
        "nodes": [
            {
                "id": 1,
                "name": "node1",
                "ctrl_deps": None,
                "exclusive_dur": 50,
                "inputs": {"values": "values", "shapes": "shapes", "types": "types"},
                "outputs": {"values": "values", "shapes": "shapes", "types": "types"},
                "attrs": [
                    {"name": "rf_id", "type": "uint64", "value": 0},
                    {"name": "fw_parent", "type": "uint64", "value": 0},
                    {"name": "seq_id", "type": "int64", "value": -1},
                    {"name": "scope", "type": "uint64", "value": 7},
                    {"name": "tid", "type": "uint64", "value": 1},
                    {"name": "fw_tid", "type": "uint64", "value": 0},
                    {"name": "op_schema", "type": "string", "value": ""},
                ],
            },
            {
                "id": 2,
                "name": "node2",
                "ctrl_deps": 1,
                "exclusive_dur": 30,
                "inputs": {"values": "values", "shapes": "shapes", "types": "types"},
                "outputs": {"values": "values", "shapes": "shapes", "types": "types"},
                "attrs": [
                    {"name": "rf_id", "type": "uint64", "value": 0},
                    {"name": "fw_parent", "type": "uint64", "value": 0},
                    {"name": "seq_id", "type": "int64", "value": -1},
                    {"name": "scope", "type": "uint64", "value": 7},
                    {"name": "tid", "type": "uint64", "value": 1},
                    {"name": "fw_tid", "type": "uint64", "value": 0},
                    {"name": "op_schema", "type": "string", "value": ""},
                ],
            },
        ],
    }


def _attr_map(node: ChakraNode) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for attr in node.attr:
        field = attr.WhichOneof("value")
        out[attr.name] = getattr(attr, field) if field is not None else None
    return out


def load_for_conversion(data: Dict) -> Tuple[Dict, Dict[int, ConverterNode]]:
    converter = PyTorchConverter()
    trace = HostTrace(data, node_class=ConverterNode)
    converter.register_converter_links(trace.nodes)
    return converter.read_metadata(trace), trace.nodes


def test_host_trace_metadata_and_nodes(sample_pytorch_data: Dict) -> None:
    json_metadata, json_node_map = load_for_conversion(sample_pytorch_data)

    assert json_metadata["schema"] == "1.0.2-chakra.0.0.4"
    assert json_metadata["pid"] == 1234
    assert json_metadata["time"] == "2023-01-01 12:00:00"
    assert json_metadata["start_ts"] == 1000
    assert json_metadata["finish_ts"] == 2000
    assert len(json_node_map) == 2
    assert json_node_map[1].id == 1
    assert json_node_map[2].id == 2


def test_convert_json_to_protobuf_nodes(sample_pytorch_data: Dict) -> None:
    converter = PyTorchConverter()
    _metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes: Dict[int, ChakraNode] = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)
    assert len(chakra_nodes) == 2
    assert chakra_nodes[1].id == 1
    assert chakra_nodes[2].id == 2
    assert list(chakra_nodes[2].ctrl_deps) == [1]


def linked_node(node_id: int, name: str, parent: Optional[int], ts: int, **fields) -> Dict:
    empty = {"values": [], "shapes": [], "types": []}
    attrs = [{"name": attr, "type": "uint64", "value": 0} for attr in ("rf_id", "fw_parent", "scope", "tid", "fw_tid")]
    attrs += [{"name": "seq_id", "type": "int64", "value": -1}, {"name": "op_schema", "type": "string", "value": ""}]
    return {
        "id": node_id,
        "name": name,
        "ctrl_deps": parent,
        "exclusive_dur": 10,
        "ts": ts,
        "inputs": empty,
        "outputs": empty,
        "attrs": attrs,
        **fields,
    }


def test_convert_ctrl_dep_to_data_dep(sample_pytorch_data: Dict) -> None:
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD_ANNOTATION, None, 0),
        linked_node(2, "aten::linear", 1, 10),
        linked_node(3, "aten::addmm", 2, 20),
        linked_node(4, "ampere_sgemm", 3, 25, cat="kernel", stream=7),
        linked_node(5, "aten::relu", 1, 30, inter_thread_dep=2),
        linked_node(6, "aten::copy_", 5, 40, inter_thread_dep=5, sync_dep=[4, 4]),
    ]
    converter = PyTorchConverter()
    _metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes: Dict[int, ChakraNode] = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)

    converter.convert_ctrl_dep_to_data_dep(json_node_map, chakra_nodes, chakra_nodes[1])

    assert list(chakra_nodes[1].data_deps) == []
    assert list(chakra_nodes[2].data_deps) == [1]
    assert list(chakra_nodes[3].data_deps) == [2]
    assert list(chakra_nodes[4].data_deps) == [3]
    assert list(chakra_nodes[5].data_deps) == [2, 3]
    assert list(chakra_nodes[6].data_deps) == [5, 4]


def test_convert_ctrl_dep_to_data_dep_starting_from_gpu_node(sample_pytorch_data: Dict) -> None:
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD_ANNOTATION, None, 0),
        linked_node(2, "aten::mm", 1, 10),
        linked_node(3, "ampere_sgemm", 2, 20, cat="kernel", stream=7),
    ]
    converter = PyTorchConverter()
    _metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes: Dict[int, ChakraNode] = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)

    converter.convert_ctrl_dep_to_data_dep(json_node_map, chakra_nodes, chakra_nodes[3])
    assert list(chakra_nodes[3].data_deps) == []


@pytest.fixture
def gpu_trace(sample_pytorch_data: Dict) -> Dict:
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD_ANNOTATION, None, 0),
        linked_node(2, "nccl:_all_gather_base", 1, 10),
        linked_node(3, "aten::mm", 1, 20),
        linked_node(4, "ncclDevKernel_AllGather_RING_LL", 2, 100, cat="kernel", stream=23),
        linked_node(5, "sm90_xmma_gemm", 3, 300, cat="kernel", stream=7, sync_dep=[4, 999]),
    ]
    return sample_pytorch_data


def _convert_and_decode(trace: Dict, tmp_path: Path, decode_et, *, simulate: bool = False) -> Dict[int, ChakraNode]:
    src = tmp_path / "input.json"
    dst = tmp_path / "output.et"
    src.write_text(json.dumps(trace))
    PyTorchConverter().convert(str(src), str(dst), simulate)
    _metadata, nodes = decode_et(dst)
    return {node.id: node for node in nodes}


def test_convert_keeps_cpu_chain_free_of_launched_gpu_nodes(gpu_trace: Dict, tmp_path: Path, decode_et) -> None:
    gpu_trace["nodes"].append(linked_node(6, "Memcpy DtoD", 2, 110, cat="gpu_memcpy", stream=7))
    nodes = _convert_and_decode(gpu_trace, tmp_path, decode_et)
    assert list(nodes[4].data_deps) == [2]
    assert list(nodes[6].data_deps) == [2]
    assert list(nodes[3].data_deps) == [2]


def test_convert_adds_cross_stream_dependencies_of_issue_215(
    sample_pytorch_data: Dict, tmp_path: Path, decode_et
) -> None:
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD_ANNOTATION, None, 0),
        linked_node(361, "aten::mm", 1, 10),
        linked_node(362, "ampere_sgemm", 361, 20, cat="kernel", stream=7),
        linked_node(369, "c10d::allgather_", 1, 30),
        linked_node(370, "ncclDevKernel_AllGather_RING_LL", 369, 40, cat="kernel", stream=23, sync_dep=[362]),
        linked_node(371, "aten::mm", 1, 50),
        linked_node(372, "ampere_sgemm", 371, 60, cat="kernel", stream=7, sync_dep=[370]),
    ]
    nodes = _convert_and_decode(sample_pytorch_data, tmp_path, decode_et)
    assert list(nodes[369].data_deps) == [361]
    assert list(nodes[371].data_deps) == [369]
    assert list(nodes[362].data_deps) == [361]
    assert set(nodes[370].data_deps) == {369, 362}
    assert set(nodes[372].data_deps) == {371, 370}


def test_convert_adds_cross_stream_dependency(gpu_trace: Dict, tmp_path: Path, decode_et) -> None:
    assert set(_convert_and_decode(gpu_trace, tmp_path, decode_et)[5].data_deps) == {3, 4}


@pytest.mark.parametrize(("prior_ts", "ts"), [(300, 100), (300, 300), (None, 300), (100, None)])
def test_convert_skips_sync_dependency_not_earlier(
    gpu_trace: Dict, prior_ts: Optional[int], ts: Optional[int], tmp_path: Path, decode_et
) -> None:
    gpu_trace["nodes"][3]["ts"] = prior_ts
    gpu_trace["nodes"][4]["ts"] = ts
    assert list(_convert_and_decode(gpu_trace, tmp_path, decode_et)[5].data_deps) == [3]


def test_convert_adds_gpu_to_cpu_sync_dependency(gpu_trace: Dict, tmp_path: Path, decode_et) -> None:
    gpu_trace["nodes"] += [
        linked_node(10, THREAD_ANNOTATION, None, 0),
        linked_node(11, "aten::item", 10, 200, sync_dep=[4]),
    ]
    assert set(_convert_and_decode(gpu_trace, tmp_path, decode_et)[11].data_deps) == {10, 4}


def test_write_chakra_et_round_trips_metadata_and_nodes(sample_pytorch_data: Dict, tmp_path: Path, decode_et) -> None:
    converter = PyTorchConverter()
    json_metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes: Dict[int, ChakraNode] = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)
    converter.convert_ctrl_dep_to_data_dep(json_node_map, chakra_nodes, chakra_nodes[1])

    out_path = tmp_path / "output.et"
    converter.write_protobuf_execution_trace(str(out_path), json_metadata, chakra_nodes)

    metadata, decoded_nodes = decode_et(out_path)
    meta_attrs = {a.name: getattr(a, a.WhichOneof("value")) for a in metadata.attr}
    assert meta_attrs == {
        "schema": "1.0.2-chakra.0.0.4",
        "pid": 1234,
        "time": "2023-01-01 12:00:00",
        "start_ts": 1000,
        "finish_ts": 2000,
    }
    assert [n.id for n in decoded_nodes] == [1, 2]
    assert [n.name for n in decoded_nodes] == ["node1", "node2"]
    assert [n.duration_micros for n in decoded_nodes] == [50, 30]
    assert list(decoded_nodes[1].data_deps) == [1]


@pytest.mark.parametrize(
    ("parent_name", "kernel_name", "cat", "expected_type"),
    [
        ("root", "## process_group:init ##", None, METADATA_NODE),
        ("nccl:all_reduce", "ncclKernel_AllReduce", "kernel", COMM_COLL_NODE),
        ("nccl:all_reduce", "ncclDevKernel_AllReduce_RING_LL", "kernel", COMM_COLL_NODE),
        ("c10d::all_reduce", "c10d::all_reduce", "kernel", COMP_NODE),
        ("root", "aten::linear", None, COMP_NODE),
        ("nccl:send", "ncclDevKernel_SendRecv(ncclDevComm*)", "kernel", COMM_SEND_NODE),
        ("nccl:recv", "ncclDevKernel_SendRecv(ncclDevComm*)", "kernel", COMM_RECV_NODE),
        ("nccl:all_to_all", "ncclDevKernel_SendRecv(ncclDevComm*)", "kernel", COMM_COLL_NODE),
        ("aten::custom", "ncclDevKernel_SendRecv(ncclDevComm*)", "kernel", COMM_COLL_NODE),
    ],
)
def test_get_protobuf_node_type_from_json_node(
    parent_name: str, kernel_name: str, cat: Optional[str], expected_type: int, make_node
) -> None:
    parent = ConverterNode("1.1.1-chakra.0.0.4", make_node(1, parent_name, 1))
    child = ConverterNode("1.1.1-chakra.0.0.4", make_node(2, kernel_name, 1, cat=cat))
    converter = PyTorchConverter()
    assert converter.get_protobuf_node_type_from_json_node({1: parent, 2: child}, child) == expected_type


@pytest.mark.parametrize(
    ("name", "expected_comm_type"),
    [
        ("allreduce", ALL_REDUCE),
        ("alltoall", ALL_TO_ALL),
        ("allgather", ALL_GATHER),
        ("reducescatter", REDUCE_SCATTER),
        ("broadcast", BROADCAST),
        ("ncclDevKernel_SendRecv(ncclDevComm*, unsigned long, ncclWork*)", ALL_TO_ALL),
    ],
)
def test_get_collective_comm_type(name: str, expected_comm_type: int) -> None:
    assert PyTorchConverter().get_collective_comm_type(name) == expected_comm_type


def test_get_collective_comm_type_raises_on_unrecognized_name() -> None:
    with pytest.raises(ValueError, match="does not correspond to a recognized collective communication type"):
        PyTorchConverter().get_collective_comm_type("ncclDevKernel_UnknownOp")


@pytest.mark.parametrize(
    ("inputs", "expected_bytes"),
    [
        (
            {"values": [[1, 2, 0, 1024, 4, "cuda:0"]], "shapes": [[32, 32]], "types": ["Tensor(float)"]},
            4096,
        ),
        (
            {
                "values": [[[1, 2, 0, 128, 4, "cuda:0"], [2, 3, 0, 256, 2, "cuda:0"]]],
                "shapes": [[[128], [256]]],
                "types": ["GenericList[Tensor(float)]"],
            },
            1024,
        ),
        (
            {
                "values": [[1, 2, 0, 64, 4, "cuda:0"], 42, "reduce_op"],
                "shapes": [[64], [], []],
                "types": ["Tensor(float)", "Int", "String"],
            },
            256,
        ),
        (
            {"values": [1, "none"], "shapes": [[], []], "types": ["Int", "String"]},
            0,
        ),
    ],
)
def test_converter_node_comm_size(inputs: Dict, expected_bytes: int, make_node) -> None:
    node = ConverterNode("1.1.1-chakra.0.0.4", make_node(3, "ncclDevKernel_AllReduce", 2, cat="kernel", inputs=inputs))
    assert node.comm_size == expected_bytes


@pytest.mark.parametrize(
    ("comm_op_name", "kernel_name", "pg_name", "expected_type", "expected_comm_type"),
    [
        ("nccl:all_reduce", "ncclDevKernel_AllReduce_RING_LL", "dp", COMM_COLL_NODE, ALL_REDUCE),
        ("nccl:all_to_all", "ncclDevKernel_SendRecv(ncclDevComm*)", "ep", COMM_COLL_NODE, ALL_TO_ALL),
        ("nccl:send", "ncclDevKernel_SendRecv(ncclDevComm*)", "pp", COMM_SEND_NODE, None),
        ("nccl:recv", "ncclDevKernel_SendRecv(ncclDevComm*)", "pp", COMM_RECV_NODE, None),
        ("nccl:recv", "ncclDevKernel_SendRecv(ncclDevComm*)", "", COMM_RECV_NODE, None),
    ],
)
def test_protobuf_comm_nodes_encode_comm_size_type_and_pg_name(
    comm_op_name: str,
    kernel_name: str,
    pg_name: str,
    expected_type: int,
    expected_comm_type: Optional[int],
    make_trace_data,
    make_node,
    tmp_path: Path,
    decode_et,
) -> None:
    tensor_inputs = {
        "values": [[1, 2, 0, 512, 4, "cuda:0"]],
        "shapes": [[512]],
        "types": ["Tensor(float)"],
        "strides": [[1]],
    }
    record_node = make_node(4, "record_param_comms", 3, ts=15, exclusive_dur=5)
    if pg_name:
        record_node["attrs"].append({"name": "pg_name", "type": "string", "value": pg_name})
    kernel_extra: Dict[str, object] = {
        "cat": "kernel",
        "ts": 20,
        "exclusive_dur": 10,
        "stream": 23,
        "inputs": tensor_inputs,
    }
    if expected_type == COMM_COLL_NODE and "SendRecv" not in kernel_name and pg_name:
        kernel_extra["pg_name"] = pg_name

    data = make_trace_data(
        nodes=[
            make_node(1, PROCESS_ANNOTATION, 1, ts=0),
            make_node(2, THREAD_ANNOTATION, 1, ts=0),
            make_node(3, comm_op_name, 2, ts=10),
            record_node,
            make_node(5, kernel_name, 4, **kernel_extra),
        ]
    )
    nodes = _convert_and_decode(data, tmp_path, decode_et)
    kernel = nodes[5]
    attrs = _attr_map(kernel)

    assert kernel.type == expected_type
    assert attrs["comm_size"] == 2048
    if expected_comm_type is not None:
        assert attrs["comm_type"] == expected_comm_type
    else:
        assert "comm_type" not in attrs
    if pg_name:
        assert attrs["pg_name"] == pg_name
    else:
        assert "pg_name" not in attrs


def test_optimizer_step_zeroes_duration_and_none_stream_omits_attr(make_node) -> None:
    opt = ConverterNode(
        "1.1.1-chakra.0.0.4", make_node(3, "Optimizer.step#Adam.step", 2, exclusive_dur=999, stream=None)
    )
    proto = PyTorchConverter().convert_json_to_protobuf_node({3: opt}, {}, opt)
    assert proto.duration_micros == 0
    assert "stream" not in _attr_map(proto)


def _chakra_node(node_id: int, name: str, deps: List[int], duration: int = 1) -> ChakraNode:
    node = ChakraNode()
    node.id = node_id
    node.name = name
    node.type = COMP_NODE
    node.duration_micros = duration
    node.data_deps.extend(deps)
    return node


def test_identify_cyclic_dependencies_accepts_diamond_dag() -> None:
    graph = {
        1: _chakra_node(1, "root", []),
        2: _chakra_node(2, "left", [1]),
        3: _chakra_node(3, "right", [1]),
        4: _chakra_node(4, "join", [2, 3]),
    }
    PyTorchConverter().identify_cyclic_dependencies(graph)


@pytest.mark.parametrize(
    ("graph_spec", "expected_cycle_member"),
    [
        ([(1, "a", [2]), (2, "b", [1])], "a"),
        ([(1, "a", [3]), (2, "b", [1]), (3, "c", [2])], "a"),
        ([(1, "self_loop", [1])], "self_loop"),
    ],
)
def test_identify_cyclic_dependencies_raises_on_cycles(graph_spec, expected_cycle_member: str, caplog) -> None:
    graph = {nid: _chakra_node(nid, name, deps) for nid, name, deps in graph_spec}
    with caplog.at_level(logging.ERROR), pytest.raises(Exception, match="Cyclic dependency detected"):
        PyTorchConverter().identify_cyclic_dependencies(graph)
    assert expected_cycle_member in caplog.text


def test_remove_dangling_nodes_prunes_only_isolated_nodes() -> None:
    nodes = {
        1: _chakra_node(1, "root", []),
        2: _chakra_node(2, "child", [1]),
        3: _chakra_node(3, "leaf", [2]),
        4: _chakra_node(4, "orphan_a", []),
        5: _chakra_node(5, "orphan_b", []),
    }
    pruned = PyTorchConverter().remove_dangling_nodes(nodes)
    assert sorted(pruned) == [1, 2, 3]
    assert sorted(PyTorchConverter().remove_dangling_nodes(pruned)) == [1, 2, 3]


def test_simulate_execution_runs_cpu_and_multi_stream_gpu_dag(make_node, caplog) -> None:
    json_node_map = {
        1: ConverterNode("1.1.1-chakra.0.0.4", make_node(1, THREAD_ANNOTATION, 1)),
        2: ConverterNode("1.1.1-chakra.0.0.4", make_node(2, "aten::mm", 1)),
        3: ConverterNode("1.1.1-chakra.0.0.4", make_node(3, "gemm_a", 2, cat="kernel", stream=7)),
        4: ConverterNode("1.1.1-chakra.0.0.4", make_node(4, "nccl_ag", 2, cat="kernel", stream=23)),
        5: ConverterNode("1.1.1-chakra.0.0.4", make_node(5, "gemm_b", 2, cat="kernel", stream=7)),
        6: ConverterNode("1.1.1-chakra.0.0.4", make_node(6, "ready_gpu", 1, cat="kernel", stream=99)),
        7: ConverterNode("1.1.1-chakra.0.0.4", make_node(7, "aten::item", 1)),
    }
    proto_map = {
        1: _chakra_node(1, THREAD_ANNOTATION, [], duration=1),
        2: _chakra_node(2, "aten::mm", [1], duration=2),
        3: _chakra_node(3, "gemm_a", [2], duration=3),
        4: _chakra_node(4, "nccl_ag", [2], duration=2),
        5: _chakra_node(5, "gemm_b", [2], duration=2),
        6: _chakra_node(6, "ready_gpu", [], duration=1),
        7: _chakra_node(7, "aten::item", [4], duration=1),
    }
    converter = PyTorchConverter()
    parent_to_children = converter.update_parent_to_children_map(proto_map)

    with caplog.at_level(logging.DEBUG):
        converter.simulate_execution(json_node_map, proto_map, parent_to_children)

    assert all(len(node.data_deps) == 0 for node in proto_map.values())
    assert "Issuing GPU Node ID 6 (ready_gpu) at 0us on stream 99" in caplog.text
    assert "Issuing GPU Node ID 3 (gemm_a) at 2us on stream 7" in caplog.text
    assert "Issuing GPU Node ID 4 (nccl_ag) at 2us on stream 23" in caplog.text
    assert "Issuing GPU Node ID 5 (gemm_b) at 5us on stream 7" in caplog.text
    assert "CPU Node ID 7 completed" in caplog.text


def test_simulate_execution_terminates_leaving_deadlocked_cycle_unresolved(make_node) -> None:
    json_node_map = {
        1: ConverterNode("1.1.1-chakra.0.0.4", make_node(1, "root", 1)),
        2: ConverterNode("1.1.1-chakra.0.0.4", make_node(2, "cycle_a", 1)),
        3: ConverterNode("1.1.1-chakra.0.0.4", make_node(3, "cycle_b", 1)),
    }
    proto_map = {
        1: _chakra_node(1, "root", [], duration=1),
        2: _chakra_node(2, "cycle_a", [1, 3], duration=1),
        3: _chakra_node(3, "cycle_b", [2], duration=1),
    }
    converter = PyTorchConverter()
    parent_to_children = converter.update_parent_to_children_map(proto_map)

    converter.simulate_execution(json_node_map, proto_map, parent_to_children)

    assert list(proto_map[1].data_deps) == []
    assert list(proto_map[2].data_deps) == [3]
    assert list(proto_map[3].data_deps) == [2]


def test_end_to_end_link_and_convert_multi_stream_nccl_stream_wait_and_sync_dep(
    make_trace_data, make_node, make_kineto_event, tmp_path: Path, decode_et
) -> None:
    ag_inputs = {
        "values": [[1, 2, 0, 512, 4, "cuda:0"]],
        "shapes": [[512]],
        "types": ["Tensor(float)"],
        "strides": [[1]],
    }
    host_data = make_trace_data(
        nodes=[
            make_node(1, PROCESS_ANNOTATION, 1),
            make_node(2, THREAD_ANNOTATION, 1),
            make_node(3, "nccl:_all_gather_base", 2, inputs=ag_inputs),
            make_node(4, "aten::mm", 2),
            make_node(5, "aten::item", 2),
        ]
    )
    device_events = [
        make_kineto_event("nccl:_all_gather_base", cat="cpu_op", ts=100, dur=40, tid=10, external_id=30, rf_id=3),
        make_kineto_event(
            "cudaLaunchKernel", cat="cuda_runtime", ts=110, dur=5, tid=10, external_id=30, correlation=100
        ),
        make_kineto_event(
            "ncclDevKernel_AllGather_RING_LL",
            cat="kernel",
            ts=120,
            dur=60,
            tid=23,
            external_id=30,
            stream=23,
            correlation=100,
            pg_name="tp_group",
        ),
        make_kineto_event(
            "Stream Wait Event",
            cat="cuda_sync",
            ts=155,
            dur=2,
            tid=7,
            stream=7,
            correlation=160,
            extra_args={"wait_on_stream": 23, "wait_on_cuda_event_record_corr_id": 150},
        ),
        make_kineto_event("aten::mm", cat="cpu_op", ts=160, dur=30, tid=10, external_id=40, rf_id=4),
        make_kineto_event(
            "cudaLaunchKernel", cat="cuda_runtime", ts=170, dur=5, tid=10, external_id=40, correlation=200
        ),
        make_kineto_event(
            "ampere_sgemm",
            cat="kernel",
            ts=200,
            dur=40,
            tid=7,
            external_id=40,
            stream=7,
            correlation=200,
        ),
        make_kineto_event("cudaStreamSynchronize", cat="cuda_runtime", ts=245, dur=10, tid=10, external_id=45),
        make_kineto_event("aten::item", cat="cpu_op", ts=260, dur=15, tid=10, external_id=50, rf_id=5),
    ]
    device_path = tmp_path / "device.json"
    device_path.write_text(json.dumps({"traceEvents": device_events}))

    linker = TraceLinker()
    host_ops = linker.collect_host_ops(HostTrace(host_data))
    (
        kineto_cpu_ops,
        kineto_tid_ops_map,
        kineto_tid_cpu_ops_map,
        kineto_correlation_cuda_runtime_map,
        kineto_gpu_ops,
        _arrow_map,
        _launch_map,
        process_start_ts,
        process_end_ts,
        thread_info,
        rf_id_map,
        sorted_cpu_ops,
        sorted_cpu_ts,
        external_id_map,
    ) = ChakraDeviceTraceLoader().load(str(device_path))

    linker.enforce_inter_thread_order(kineto_tid_cpu_ops_map)
    linker.enforce_sync_dep(external_id_map, sorted_cpu_ops, sorted_cpu_ts, kineto_tid_ops_map, sync_deps={45: [40]})
    linker.enforce_stream_wait_dep(kineto_gpu_ops, kineto_tid_ops_map)

    linked_data = linker.link_traces(
        host_data,
        host_ops,
        kineto_cpu_ops,
        sorted_cpu_ops,
        sorted_cpu_ts,
        kineto_correlation_cuda_runtime_map,
        rf_id_map,
        kineto_gpu_ops,
        thread_info,
        process_start_ts,
        process_end_ts,
        external_id_map,
    )
    linked_path = tmp_path / "linked.json"
    linker.dump_chakra_execution_trace_plus(linked_data, str(linked_path))

    et_path = tmp_path / "linked.et"
    PyTorchConverter().convert(str(linked_path), str(et_path), simulate=True)

    _metadata, proto_nodes = decode_et(et_path)
    by_name = {node.name: node for node in proto_nodes}

    ag_node = by_name["ncclDevKernel_AllGather_RING_LL"]
    gemm_node = by_name["ampere_sgemm"]
    mm_node = by_name["aten::mm"]
    item_node = by_name["aten::item"]

    ag_attrs = _attr_map(ag_node)
    assert ag_node.type == COMM_COLL_NODE
    assert ag_attrs["comm_type"] == ALL_GATHER
    assert ag_attrs["comm_size"] == 2048
    assert ag_attrs["pg_name"] == "tp_group"
    assert ag_attrs["stream"] == 23

    assert gemm_node.type == COMP_NODE
    assert _attr_map(gemm_node)["stream"] == 7
    assert set(gemm_node.data_deps) == {mm_node.id, ag_node.id}
    assert set(item_node.data_deps) == {mm_node.id, gemm_node.id}


@pytest.mark.parametrize("key", ["schema", "pid", "time", "start_ts", "finish_ts"])
def test_missing_metadata_key_is_an_error_naming_it(key: str, make_trace_data) -> None:
    data = make_trace_data()
    trace = HostTrace(data, node_class=ConverterNode)
    del trace.raw[key]
    with pytest.raises(HostTraceError, match=f"missing top-level key\\(s\\) {key}, which chakra_converter writes"):
        PyTorchConverter().read_metadata(trace)


def _convert_one(node_data: Dict) -> ChakraNode:
    node = ConverterNode("1.1.1-chakra.0.0.4", node_data)
    return PyTorchConverter().convert_json_to_protobuf_node({node.id: node}, {}, node)


@pytest.mark.parametrize("attr", ["rf_id", "fw_parent", "seq_id", "scope", "tid", "fw_tid", "op_schema"])
def test_converted_node_without_a_core_attribute_is_an_error_naming_it(attr: str, make_node) -> None:
    node_data = make_node(3, "linear", 2)
    node_data["attrs"] = [a for a in node_data["attrs"] if a["name"] != attr]
    with pytest.raises(
        HostTraceError, match=f"node 3 \\(linear\\): missing attribute\\(s\\) {attr}, which chakra_conv"
    ):
        _convert_one(node_data)


def test_converted_node_without_a_tensor_key_is_an_error_naming_it(make_node) -> None:
    node_data = make_node(3, "linear", 2)
    del node_data["outputs"]["shapes"]
    with pytest.raises(HostTraceError, match=r"node 3 \(linear\): outputs has no shapes, which chakra_converter needs"):
        _convert_one(node_data)


def test_null_attribute_is_converted_as_unset(make_node) -> None:
    node_data = make_node(3, "linear", 2)
    next(a for a in node_data["attrs"] if a["name"] == "tid")["value"] = None
    tid = next(a for a in _convert_one(node_data).attr if a.name == "tid")
    assert not tid.HasField("int64_val")


@pytest.mark.parametrize(
    ("name", "cat", "expected"),
    [
        ("## process_group:init ##", None, ConverterNodeType.METADATA),
        ("gemm", "kernel", ConverterNodeType.GPU_OP),
        ("aten::linear", None, ConverterNodeType.CPU_OP),
    ],
)
def test_converter_node_type(name: str, cat: Optional[str], expected: ConverterNodeType, make_node) -> None:
    node = ConverterNode("1.1.1-chakra.0.0.4", make_node(3, name, 2, cat=cat))
    assert node.op_type is expected
    assert node.is_cpu_op() is (expected is ConverterNodeType.CPU_OP)
    assert node.is_metadata_op() is (expected is ConverterNodeType.METADATA)


def test_trace_without_a_thread_root_gives_a_warning(make_trace_data, tmp_path: Path, caplog) -> None:
    data = make_trace_data()
    data["nodes"][1]["name"] = "[pytorch|profiler|execution_graph|thread]"
    source = tmp_path / "host.json"
    source.write_text(json.dumps(data))
    with caplog.at_level(logging.WARNING):
        PyTorchConverter().convert(str(source), str(tmp_path / "out.et"), False)
    assert "no thread root" in caplog.text


def test_sendrecv_kernel_gets_the_process_group_of_its_record_param_comms_parent(make_trace_data, make_node) -> None:
    data = make_trace_data(
        nodes=[
            make_node(1, PROCESS_ANNOTATION, 1),
            make_node(2, THREAD_ANNOTATION, 1),
            make_node(3, "nccl:send", 2),
            make_node(4, "record_param_comms", 3),
            make_node(5, "ncclDevKernel_SendRecv(ncclDevComm*, unsigned long, ncclWork*)", 4, cat="kernel"),
        ]
    )
    data["nodes"][3]["attrs"].append({"name": "pg_name", "type": "string", "value": "5"})
    converter = PyTorchConverter()
    trace = HostTrace(data, node_class=ConverterNode)
    converter.register_converter_links(trace.nodes)
    protobuf_nodes: Dict[int, ChakraNode] = {}
    converter.convert_json_to_protobuf_nodes(trace.nodes, protobuf_nodes)
    kernel = protobuf_nodes[5]
    assert kernel.type == COMM_SEND_NODE
    assert [a.string_val for a in kernel.attr if a.name == "pg_name"] == ["5"]
    assert trace.nodes[5].pg_name == ""
