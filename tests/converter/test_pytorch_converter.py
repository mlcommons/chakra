import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, mock_open, patch

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    ALL_GATHER,
    ALL_REDUCE,
    ALL_TO_ALL,
    BROADCAST,
    COMM_COLL_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
    METADATA_NODE,
    REDUCE_SCATTER,
    GlobalMetadata,
)
from chakra.schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.converter.converter_node import ConverterNode, ConverterNodeType
from chakra.src.converter.pytorch_converter import METADATA_KEYS, PyTorchConverter
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.host_trace.trace import HostTrace
from chakra.src.third_party.utils.protolib import decodeMessage, openFileRd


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


@pytest.fixture
def mock_chakra_node() -> ChakraNode:
    node = ChakraNode()
    node.id = 1
    node.name = "node1"
    node.type = COMP_NODE
    return node


def load_for_conversion(data: Dict) -> Tuple[Dict, Dict[int, ConverterNode]]:
    """Parse a host trace and add the converter's links, as PyTorchConverter.convert does."""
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
    json_metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)
    assert len(chakra_nodes) == 2
    assert chakra_nodes[1].id == 1
    assert chakra_nodes[2].id == 2


def test_convert_ctrl_dep_to_data_dep(sample_pytorch_data: Dict) -> None:
    converter = PyTorchConverter()
    json_metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)
    root_node = chakra_nodes[1]
    converter.convert_ctrl_dep_to_data_dep(json_node_map, chakra_nodes, root_node)
    assert root_node.data_deps == []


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


THREAD = "[pytorch|profiler|execution_trace|thread]"


@pytest.fixture
def gpu_trace(sample_pytorch_data: Dict) -> Dict:
    # FSDP: aten::mm on stream 7 waits for an AllGather on stream 23 through cudaStreamWaitEvent.
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD, None, 0),
        linked_node(2, "nccl:_all_gather_base", 1, 10),
        linked_node(3, "aten::mm", 1, 20),
        linked_node(4, "ncclDevKernel_AllGather_RING_LL", 2, 100, cat="kernel", stream=23),
        linked_node(5, "sm90_xmma_gemm", 3, 300, cat="kernel", stream=7, sync_dep=[4, 999]),
    ]
    return sample_pytorch_data


def converted_nodes(trace: Dict) -> Dict[int, ChakraNode]:
    converter = PyTorchConverter()
    with (
        patch.object(HostTrace, "from_file", return_value=HostTrace(trace, node_class=ConverterNode)),
        patch.object(converter, "write_protobuf_execution_trace") as write,
    ):
        converter.convert("input.json", "output.et", False)
    return write.call_args.args[2]


def test_convert_keeps_cpu_chain_free_of_launched_gpu_nodes(gpu_trace: Dict) -> None:
    gpu_trace["nodes"].append(linked_node(6, "Memcpy DtoD", 2, 110, cat="gpu_memcpy", stream=7))
    nodes = converted_nodes(gpu_trace)
    assert list(nodes[4].data_deps) == [2]
    assert list(nodes[6].data_deps) == [2]
    assert list(nodes[3].data_deps) == [2]


def test_convert_adds_cross_stream_dependencies_of_issue_215(sample_pytorch_data: Dict) -> None:
    sample_pytorch_data["nodes"] = [
        linked_node(1, THREAD, None, 0),
        linked_node(361, "aten::mm", 1, 10),
        linked_node(362, "ampere_sgemm", 361, 20, cat="kernel", stream=7),
        linked_node(369, "c10d::allgather_", 1, 30),
        linked_node(370, "ncclDevKernel_AllGather_RING_LL", 369, 40, cat="kernel", stream=23, sync_dep=[362]),
        linked_node(371, "aten::mm", 1, 50),
        linked_node(372, "ampere_sgemm", 371, 60, cat="kernel", stream=7, sync_dep=[370]),
    ]
    nodes = converted_nodes(sample_pytorch_data)
    assert list(nodes[369].data_deps) == [361]
    assert list(nodes[371].data_deps) == [369]
    assert list(nodes[362].data_deps) == [361]
    assert set(nodes[370].data_deps) == {369, 362}
    assert set(nodes[372].data_deps) == {371, 370}


def test_convert_adds_cross_stream_dependency(gpu_trace: Dict) -> None:
    assert set(converted_nodes(gpu_trace)[5].data_deps) == {3, 4}


@pytest.mark.parametrize("prior_ts, ts", [(300, 100), (300, 300), (None, 300), (100, None)])
def test_convert_skips_sync_dependency_not_earlier(gpu_trace: Dict, prior_ts, ts) -> None:
    gpu_trace["nodes"][3]["ts"] = prior_ts
    gpu_trace["nodes"][4]["ts"] = ts
    assert list(converted_nodes(gpu_trace)[5].data_deps) == [3]


def test_convert_adds_gpu_to_cpu_sync_dependency(gpu_trace: Dict) -> None:
    # Before the converter compared linked timestamps, it compared unset protobuf start times and dropped this edge.
    gpu_trace["nodes"] += [linked_node(10, THREAD, None, 0), linked_node(11, "aten::item", 10, 200, sync_dep=[4])]
    assert set(converted_nodes(gpu_trace)[11].data_deps) == {10, 4}


@patch("builtins.open", new_callable=mock_open)
def test_write_chakra_et(mock_file: MagicMock, sample_pytorch_data: Dict) -> None:
    converter = PyTorchConverter()
    json_metadata, json_node_map = load_for_conversion(sample_pytorch_data)
    chakra_nodes = {}
    converter.convert_json_to_protobuf_nodes(json_node_map, chakra_nodes)
    converter.write_protobuf_execution_trace("output.et", json_metadata, chakra_nodes)
    assert mock_file().write.called


@pytest.mark.parametrize(
    "pytorch_node_data, expected_type",
    [
        ({"name": "process_group:init", "is_gpu_op": False, "is_metadata_op": True}, METADATA_NODE),
        ({"name": "ncclKernel", "is_gpu_op": True, "is_metadata_op": False}, COMM_COLL_NODE),
        ({"name": "ncclDevKernel", "is_gpu_op": True, "is_metadata_op": False}, COMM_COLL_NODE),
        ({"name": "c10d::all_reduce", "is_gpu_op": True, "is_metadata_op": False}, COMP_NODE),
        ({"name": "other_op", "is_gpu_op": False, "is_metadata_op": False}, COMP_NODE),
    ],
)
def test_get_protobuf_node_type_from_json_node(pytorch_node_data: Dict, expected_type: int) -> None:
    # Create a mock ConverterNode with the required attributes
    pytorch_node = MagicMock(spec=ConverterNode)
    pytorch_node.name = pytorch_node_data["name"]
    pytorch_node.is_gpu_op = MagicMock(return_value=pytorch_node_data["is_gpu_op"])
    pytorch_node.is_metadata_op = MagicMock(return_value=pytorch_node_data["is_metadata_op"])

    # Create a mock json_node_map dictionary with actual ConverterNode instances
    mock_pytorch_node_data = {
        "id": 0,
        "name": "mock_node",
        "ctrl_deps": None,
        "exclusive_dur": 0,
        "inputs": {"values": [], "shapes": [], "types": []},
        "outputs": {"values": [], "shapes": [], "types": []},
        "attrs": [],
    }
    mock_pytorch_node = ConverterNode("1.0.2-chakra.0.0.4", mock_pytorch_node_data)
    json_node_map = {0: mock_pytorch_node, 1: pytorch_node}

    converter = PyTorchConverter()
    node_type = converter.get_protobuf_node_type_from_json_node(json_node_map, pytorch_node)
    assert node_type == expected_type


@pytest.mark.parametrize(
    "name, expected_comm_type",
    [
        ("allreduce", ALL_REDUCE),
        ("alltoall", ALL_TO_ALL),
        ("allgather", ALL_GATHER),
        ("reducescatter", REDUCE_SCATTER),
        ("broadcast", BROADCAST),
    ],
)
def test_get_collective_comm_type(name: str, expected_comm_type: int) -> None:
    converter = PyTorchConverter()
    comm_type = converter.get_collective_comm_type(name)
    assert comm_type == expected_comm_type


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
    with pytest.raises(
        HostTraceError, match="node 3 \\(linear\\): outputs has no shapes, which chakra_converter needs"
    ):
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
def test_converter_node_type(name, cat, expected, make_node) -> None:
    node = ConverterNode("1.1.1-chakra.0.0.4", make_node(3, name, 2, cat=cat))
    assert node.op_type is expected
    assert node.is_cpu_op() is (expected is ConverterNodeType.CPU_OP)
    assert node.is_metadata_op() is (expected is ConverterNodeType.METADATA)


def test_trace_without_a_thread_root_gives_a_warning(make_trace_data, tmp_path, caplog) -> None:
    data = make_trace_data()
    data["nodes"][1]["name"] = "[pytorch|profiler|execution_graph|thread]"  # the PyTorch 2.0 name: not a thread root
    source = tmp_path / "host.json"
    source.write_text(json.dumps(data))
    with caplog.at_level(logging.WARNING):
        PyTorchConverter().convert(str(source), str(tmp_path / "out.et"), False)
    assert "no thread root" in caplog.text


def test_sendrecv_kernel_gets_the_process_group_of_its_record_param_comms_parent(make_trace_data, make_node) -> None:
    # nccl:send (3) → record_param_comms with pg_name "5" (4) → SendRecv kernel without a pg_name of its own (5).
    data = make_trace_data(
        nodes=[
            make_node(1, "[pytorch|profiler|execution_trace|process]", 1),
            make_node(2, "[pytorch|profiler|execution_trace|thread]", 1),
            make_node(3, "nccl:send", 2),
            make_node(4, "record_param_comms", 3),
            make_node(5, "ncclDevKernel_SendRecv(ncclDevComm*, unsigned long, ncclWork*)", 4, cat="kernel"),
        ]
    )
    data["nodes"][3]["attrs"].append({"name": "pg_name", "type": "string", "value": "5"})
    converter = PyTorchConverter()
    trace = HostTrace(data, node_class=ConverterNode)
    converter.register_converter_links(trace.nodes)
    protobuf_nodes: Dict = {}
    converter.convert_json_to_protobuf_nodes(trace.nodes, protobuf_nodes)
    kernel = protobuf_nodes[5]
    assert kernel.type == COMM_SEND_NODE
    assert [a.string_val for a in kernel.attr if a.name == "pg_name"] == ["5"]
    assert trace.nodes[5].pg_name == ""  # the parsed value is never overwritten


class RecordingPass:
    """A converter pass that records its calls. It adds the attribute `marked` and the metadata key `marker`."""

    def __init__(self, name: str = "marker", value: str = "on", log: Optional[List[str]] = None) -> None:
        self.name = name
        self.value = value
        self.log = log if log is not None else []
        self.node_ids: List[int] = []
        self.map_ids: List[List[int]] = []

    def node_attrs(self, json_node: ConverterNode) -> List[ChakraAttr]:
        self.node_ids.append(json_node.id)
        return [ChakraAttr(name="marked", string_val=self.name)]

    def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
        self.map_ids.append(sorted(node_map))
        self.log.append(self.name)
        return {self.name: self.value}


def convert_file(data: Dict, tmp_path: Path, name: str, **kwargs) -> Path:
    source = tmp_path / "host.json"
    source.write_text(json.dumps(data))
    out = tmp_path / name
    PyTorchConverter().convert(str(source), str(out), False, **kwargs)
    return out


def read_et(path: Path) -> Tuple[List[ChakraAttr], List[ChakraNode]]:
    """Return the global metadata attributes, in file order, and the nodes of an .et file."""
    et = openFileRd(str(path))
    try:
        metadata = GlobalMetadata()
        assert decodeMessage(et, metadata)
        nodes = []
        node = ChakraNode()
        while decodeMessage(et, node):
            nodes.append(node)
            node = ChakraNode()
    finally:
        et.close()
    return list(metadata.attr), nodes


def test_global_metadata_without_passes_is_the_five_canonical_keys(make_trace_data, tmp_path) -> None:
    default = convert_file(make_trace_data(), tmp_path, "default.et")
    assert [a.name for a in read_et(default)[0]] == list(METADATA_KEYS)


def test_pass_that_changes_nothing_gives_the_same_file(make_trace_data, tmp_path) -> None:
    class Inert:
        def node_attrs(self, json_node: ConverterNode) -> List[ChakraAttr]:
            return []

        def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
            return {}

    default = convert_file(make_trace_data(), tmp_path, "default.et")
    empty = convert_file(make_trace_data(), tmp_path, "empty.et", passes=())
    inert = convert_file(make_trace_data(), tmp_path, "inert.et", passes=[Inert()])
    assert default.read_bytes() == empty.read_bytes() == inert.read_bytes()


def test_pass_gets_each_json_node_and_the_node_map_once(make_trace_data, tmp_path) -> None:
    recorder = RecordingPass()
    out = convert_file(make_trace_data(), tmp_path, "out.et", passes=[recorder])
    metadata, nodes = read_et(out)
    assert sorted(recorder.node_ids) == [1, 2, 3, 4, 5]
    assert recorder.map_ids == [[1, 2, 3, 4, 5]]
    assert nodes
    for node in nodes:
        assert [a.string_val for a in node.attr if a.name == "marked"] == ["marker"]
    assert [a.name for a in metadata] == [*METADATA_KEYS, "marker"]
    assert [a.string_val for a in metadata if a.name == "marker"] == ["on"]


def test_pass_cannot_overwrite_a_canonical_metadata_key(make_trace_data, tmp_path) -> None:
    class Overwriting(RecordingPass):
        def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
            return {"schema": "other", "pid": "7", "extra": "kept"}

    reference, _ = read_et(convert_file(make_trace_data(), tmp_path, "reference.et"))
    metadata, _ = read_et(convert_file(make_trace_data(), tmp_path, "out.et", passes=[Overwriting()]))
    names = [a.name for a in metadata]
    assert names == [*METADATA_KEYS, "extra"]
    assert metadata[:5] == reference
    assert metadata[5].string_val == "kept"


def test_passes_run_in_the_given_order(make_trace_data, tmp_path) -> None:
    log: List[str] = []
    first = RecordingPass("first", "1", log)
    second = RecordingPass("second", "2", log)
    out = convert_file(make_trace_data(), tmp_path, "out.et", passes=[first, second])
    metadata, nodes = read_et(out)
    assert log == ["first", "second"]
    assert [a.name for a in metadata][5:] == ["first", "second"]
    assert [a.string_val for a in nodes[0].attr if a.name == "marked"] == ["first", "second"]


def test_later_pass_wins_for_the_same_metadata_key(make_trace_data, tmp_path) -> None:
    first = RecordingPass("same", "1")
    second = RecordingPass("same", "2")
    metadata, _ = read_et(convert_file(make_trace_data(), tmp_path, "out.et", passes=[first, second]))
    assert [a.string_val for a in metadata if a.name == "same"] == ["2"]


def test_apply_runs_before_the_dependency_conversion_and_its_changes_are_written(make_trace_data, tmp_path) -> None:
    seen: List[bool] = []

    class Changing(RecordingPass):
        def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
            seen.append(any(len(node.data_deps) for node in node_map.values()))
            node_map[3].name += "_changed"
            node_map[4].attr.append(ChakraAttr(name="added", string_val="yes"))
            return {}

    _, nodes = read_et(convert_file(make_trace_data(), tmp_path, "out.et", passes=[Changing()]))
    by_id = {node.id: node for node in nodes}
    assert seen == [False]
    assert any(node.data_deps for node in nodes)  # the conversion ran after apply
    assert by_id[3].name == "linear_changed"
    assert [a.string_val for a in by_id[4].attr if a.name == "added"] == ["yes"]


def test_exception_of_a_pass_reaches_the_caller(make_trace_data, tmp_path) -> None:
    class Failing(RecordingPass):
        def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
            raise RuntimeError("pass failed")

    with pytest.raises(RuntimeError, match="pass failed"):
        convert_file(make_trace_data(), tmp_path, "out.et", passes=[Failing()])


def test_inter_thread_dep_on_a_node_that_a_pass_removed_is_dropped(make_trace_data, make_node, tmp_path) -> None:
    class Removing(RecordingPass):
        def apply(self, node_map: Dict[int, ChakraNode]) -> Dict[str, str]:
            del node_map[3]
            return {}

    data = make_trace_data()
    data["nodes"].append(make_node(6, "other", 2, inter_thread_dep=3))
    _, nodes = read_et(convert_file(data, tmp_path, "out.et", passes=[Removing()]))
    by_id = {node.id: node for node in nodes}
    assert 6 in by_id
    assert all(3 not in node.data_deps for node in nodes)
