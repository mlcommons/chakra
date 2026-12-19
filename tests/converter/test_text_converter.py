from pathlib import Path

import pytest
from chakra.schema.protobuf.et_def_pb2 import (
    ALL_GATHER,
    ALL_REDUCE,
    ALL_TO_ALL,
    COMM_COLL_NODE,
    COMP_NODE,
    REDUCE_SCATTER,
)
from chakra.schema.protobuf.et_def_pb2 import AttributeProto as ChakraAttr
from chakra.schema.protobuf.et_def_pb2 import Node as ChakraNode
from chakra.src.converter.text_converter import Layer, TextConverter

from tests.invariants import assert_valid_et_trace


def _layer_line(
    name: str,
    *,
    fwd_comp: int = 10,
    fwd_comm: str = "NONE",
    fwd_size: int = 0,
    ig_comp: int = 20,
    ig_comm: str = "NONE",
    ig_size: int = 0,
    wg_comp: int = 30,
    wg_comm: str = "ALLREDUCE",
    wg_size: int = 1024,
    update_time: int = 1,
) -> str:
    return (
        f"{name} -1 {fwd_comp} {fwd_comm} {fwd_size} "
        f"{ig_comp} {ig_comm} {ig_size} "
        f"{wg_comp} {wg_comm} {wg_size} {update_time}"
    )


def _write_text_workload(path: Path, header: str, layers: list[str]) -> Path:
    content = f"{header}\n{len(layers)}\n" + "\n".join(layers) + "\n"
    path.write_text(content)
    return path


def _attrs(node: ChakraNode) -> dict[str, ChakraAttr]:
    return {attr.name: attr for attr in node.attr}


def test_layer_parses_columns_and_rejects_malformed_line() -> None:
    layer = Layer(_layer_line("fc1", fwd_comp=15, fwd_comm="ALLGATHER", fwd_size=256, wg_comm="ALLREDUCE", wg_size=512))
    assert layer.name == "fc1"
    assert layer.fwd_comp_time == 15
    assert layer.fwd_comm_type == "ALLGATHER"
    assert layer.fwd_comm_size == 256
    assert layer.bwd_wg_comm_type == "ALLREDUCE"
    assert layer.bwd_wg_comm_size == 512

    with pytest.raises(ValueError, match="Cannot parse the following layer"):
        Layer("too few columns")


@pytest.mark.parametrize(
    ("comm_type", "expected"),
    [
        ("ALLREDUCE", ALL_REDUCE),
        ("ALLTOALL", ALL_TO_ALL),
        ("ALLGATHER", ALL_GATHER),
        ("REDUCESCATTER", REDUCE_SCATTER),
        ("NONE", 0),
        ("UNKNOWN", 0),
    ],
)
def test_get_comm_type_maps_supported_collectives(comm_type: str, expected: int) -> None:
    converter = TextConverter("in.txt", "out", num_npus=1, num_passes=1)
    assert converter.get_comm_type(comm_type) == expected


def test_convert_microbenchmark_emits_comm_nodes_and_metadata(tmp_path: Path) -> None:
    workload = _write_text_workload(
        tmp_path / "micro.txt",
        "MICRO",
        [
            _layer_line("l0", wg_comm="ALLREDUCE", wg_size=128),
            _layer_line("l1", wg_comm="ALLTOALL", wg_size=256),
            _layer_line("l2", wg_comm="ALLGATHER", wg_size=512),
            _layer_line("l3", wg_comm="REDUCESCATTER", wg_size=1024),
        ],
    )
    out_prefix = tmp_path / "micro_out"
    TextConverter(str(workload), str(out_prefix), num_npus=2, num_passes=2).convert()

    expected_types = [ALL_REDUCE, ALL_TO_ALL, ALL_GATHER, REDUCE_SCATTER] * 2
    expected_sizes = [128, 256, 512, 1024] * 2

    for npu_id in range(2):
        summary = assert_valid_et_trace(tmp_path / f"micro_out.{npu_id}.et", min_nodes=8)
        meta_attrs = {attr.name: attr.string_val for attr in summary.metadata.attr}
        assert meta_attrs["schema"] == "1.0.2-chakra.1.0.0"
        assert meta_attrs["input_file"] == workload.read_text()

        assert len(summary.nodes) == 8
        assert [node.type for node in summary.nodes] == [COMM_COLL_NODE] * 8
        assert [_attrs(node)["comm_type"].int64_val for node in summary.nodes] == expected_types
        assert [_attrs(node)["comm_size"].int64_val for node in summary.nodes] == expected_sizes


def test_convert_data_parallel_builds_forward_backward_and_cross_pass_deps(tmp_path: Path) -> None:
    workload = _write_text_workload(
        tmp_path / "data.txt",
        "DATA",
        [
            _layer_line("l0", fwd_comp=10, ig_comp=20, wg_comp=30, wg_comm="ALLREDUCE", wg_size=1024),
            _layer_line("l1", fwd_comp=15, ig_comp=25, wg_comp=35, wg_comm="ALLREDUCE", wg_size=2048),
        ],
    )
    out_prefix = tmp_path / "data_out"
    TextConverter(str(workload), str(out_prefix), num_npus=2, num_passes=2).convert()

    for npu_id in range(2):
        summary = assert_valid_et_trace(tmp_path / f"data_out.{npu_id}.et", require_data_deps=True)
        nodes = summary.nodes
        assert len(nodes) == 14

        p1_l0_fwd, p1_l1_fwd, p1_l1_wg, p1_l1_comm, p1_l1_ig, p1_l0_wg, p1_l0_comm = nodes[:7]
        p2_l0_fwd, p2_l1_fwd = nodes[7], nodes[8]

        assert list(p1_l0_fwd.data_deps) == []
        assert list(p1_l1_fwd.data_deps) == [p1_l0_fwd.id]
        assert list(p1_l1_wg.data_deps) == [p1_l1_fwd.id]
        assert list(p1_l1_comm.data_deps) == [p1_l1_wg.id]
        assert list(p1_l1_ig.data_deps) == [p1_l1_wg.id]
        assert list(p1_l0_wg.data_deps) == [p1_l1_ig.id]
        assert list(p1_l0_comm.data_deps) == [p1_l0_wg.id]

        assert list(p2_l0_fwd.data_deps) == [p1_l0_comm.id]
        assert set(p2_l1_fwd.data_deps) == {p2_l0_fwd.id, p1_l1_comm.id}


def test_convert_model_parallel_builds_expected_dag(tmp_path: Path) -> None:
    workload = _write_text_workload(
        tmp_path / "model.txt",
        "MODEL",
        [
            _layer_line("l0", fwd_comm="ALLGATHER", fwd_size=512, ig_comm="REDUCESCATTER", ig_size=512, wg_comm="NONE"),
            _layer_line(
                "l1", fwd_comm="ALLGATHER", fwd_size=1024, ig_comm="REDUCESCATTER", ig_size=1024, wg_comm="NONE"
            ),
        ],
    )
    out_prefix = tmp_path / "model_out"
    TextConverter(str(workload), str(out_prefix), num_npus=2, num_passes=2).convert()

    for npu_id in range(2):
        summary = assert_valid_et_trace(tmp_path / f"model_out.{npu_id}.et", require_data_deps=True)
        nodes = summary.nodes
        assert len(nodes) == 18

        p1_l0_fwd, p1_l0_fcomm, p1_l1_fwd, p1_l1_fcomm = nodes[:4]
        p1_l1_ig, p1_l1_icomm, p1_l1_wg, p1_l0_ig, p1_l0_wg = nodes[4:9]
        p2_l0_fwd = nodes[9]

        assert list(p1_l0_fwd.data_deps) == []
        assert list(p1_l0_fcomm.data_deps) == [p1_l0_fwd.id]
        assert list(p1_l1_fwd.data_deps) == [p1_l0_fcomm.id]
        assert list(p1_l1_ig.data_deps) == [p1_l1_fcomm.id]
        assert list(p1_l1_icomm.data_deps) == [p1_l1_ig.id]
        assert list(p1_l1_wg.data_deps) == [p1_l1_ig.id]
        assert set(p1_l0_ig.data_deps) == {p1_l1_wg.id, p1_l1_icomm.id}
        assert list(p1_l0_wg.data_deps) == [p1_l0_ig.id]
        assert list(p2_l0_fwd.data_deps) == [p1_l0_wg.id]


@pytest.mark.parametrize(
    ("parallelism", "expected_ig_comm_name"),
    [
        ("HYBRID_DATA_MODEL", "COMM_COLL_NODE_l1_IG_COMM__REDUCESCATTER"),
        ("HYBRID_MODEL_DATA", "COMM_COLL_NODE_l1_REDUCESCATTER"),
    ],
)
def test_convert_hybrid_data_and_model_parallel(tmp_path: Path, parallelism: str, expected_ig_comm_name: str) -> None:
    workload = _write_text_workload(
        tmp_path / f"{parallelism.lower()}.txt",
        parallelism,
        [
            _layer_line("l0", fwd_comm="ALLGATHER", fwd_size=256, ig_comm="REDUCESCATTER", ig_size=256, wg_size=512),
            _layer_line("l1", fwd_comm="ALLGATHER", fwd_size=256, ig_comm="REDUCESCATTER", ig_size=256, wg_size=512),
        ],
    )
    out_prefix = tmp_path / f"{parallelism.lower()}_out"
    TextConverter(str(workload), str(out_prefix), num_npus=2, num_passes=2).convert()

    for npu_id in range(2):
        summary = assert_valid_et_trace(tmp_path / f"{parallelism.lower()}_out.{npu_id}.et", require_data_deps=True)
        assert len(summary.nodes) == 22
        node_names = [node.name for node in summary.nodes]
        assert expected_ig_comm_name in node_names
        assert sum(node.type == COMP_NODE for node in summary.nodes) == 12
        assert sum(node.type == COMM_COLL_NODE for node in summary.nodes) == 10


@pytest.mark.parametrize("parallelism", ["HYBRID_DLRM", "HYBRID_DLRM_ENHANCED"])
def test_convert_hybrid_dlrm_variants(tmp_path: Path, parallelism: str) -> None:
    workload = _write_text_workload(
        tmp_path / f"{parallelism.lower()}.txt",
        f"{parallelism} 1",
        [
            _layer_line("emb", fwd_comm="ALLTOALL", fwd_size=512, ig_comm="ALLTOALL", ig_size=512, wg_comm="NONE"),
            _layer_line("bot1", fwd_comm="NONE", ig_comm="NONE", wg_comm="ALLREDUCE", wg_size=1024),
            _layer_line("top1", fwd_comm="NONE", ig_comm="NONE", wg_comm="ALLREDUCE", wg_size=1024),
            _layer_line("top2", fwd_comm="NONE", ig_comm="NONE", wg_comm="ALLREDUCE", wg_size=1024),
        ],
    )
    out_prefix = tmp_path / f"{parallelism.lower()}_out"
    TextConverter(str(workload), str(out_prefix), num_npus=2, num_passes=2).convert()

    for npu_id in range(2):
        summary = assert_valid_et_trace(tmp_path / f"{parallelism.lower()}_out.{npu_id}.et", require_data_deps=True)
        by_name: dict[str, list[ChakraNode]] = {}
        for node in summary.nodes:
            by_name.setdefault(node.name, []).append(node)

        p1_emb_fwd, p2_emb_fwd = by_name["COMP_NODE_emb_FWD"]
        p1_emb_fwd_a2a, _ = by_name["COMM_COLL_NODE_emb_ALLTOALL"][:2]
        p1_bot1_fwd, p2_bot1_fwd = by_name["COMP_NODE_bot1_FWD"]
        p1_bot1_wg_comm, _ = by_name["COMM_COLL_NODE_bot1_ALLREDUCE"]
        p1_emb_wg, _ = by_name["COMP_NODE_emb_BWD_WG"]
        p1_emb_ig_a2a = by_name["COMM_COLL_NODE_emb_ALLTOALL"][1]

        assert set(p1_bot1_fwd.data_deps) == {p1_emb_fwd.id, p1_emb_fwd_a2a.id}
        assert p1_emb_ig_a2a.id in p1_emb_wg.data_deps
        assert list(p2_emb_fwd.data_deps) == [p1_emb_wg.id]
        assert p1_bot1_wg_comm.id in p2_bot1_fwd.data_deps


def test_convert_unsupported_parallelism_raises_value_error(tmp_path: Path) -> None:
    workload = _write_text_workload(tmp_path / "bad.txt", "PIPELINE", [_layer_line("l0")])
    converter = TextConverter(str(workload), str(tmp_path / "bad_out"), num_npus=1, num_passes=1)
    with pytest.raises(ValueError, match="Unsupported parallelism type, PIPELINE"):
        converter.convert()
