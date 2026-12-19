import copy
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.host_trace.node import HostNode
from chakra.src.host_trace.reader import GZIP_MAGIC, read_trace_json
from chakra.src.host_trace.trace import HostTrace
from chakra.src.trace_link.kineto_operator import KinetoOperator
from chakra.src.trace_link.trace_linker import TraceLinker
from chakra.src.trace_link.unique_id_assigner import UniqueIdAssigner
from hta.analyzers.critical_path_analysis import CPEdgeType


@pytest.fixture
def trace_linker() -> TraceLinker:
    return TraceLinker()


def _install_fake_hta(monkeypatch: pytest.MonkeyPatch, analysis_result, raw_events=None, error=None) -> None:
    class FakeTraceAnalysis:
        def __init__(self, trace_dir: str, trace_files: dict) -> None:
            self.trace_dir = trace_dir
            self.trace_files = trace_files
            self.t = SimpleNamespace(get_raw_trace_for_one_rank=self._raw_trace)

        def _raw_trace(self, rank: int) -> dict:
            assert rank in self.trace_files
            return {"traceEvents": raw_events or {}}

        def critical_path_analysis(self, rank: int, annotation: str, instance_id: int):
            assert rank in self.trace_files
            assert annotation
            assert instance_id >= 0
            if error is not None:
                raise error
            return analysis_result

    monkeypatch.setattr("chakra.src.trace_link.trace_linker.TraceAnalysis", FakeTraceAnalysis)


def _fake_cp_graph(edges: list[tuple[CPEdgeType, int, int]]) -> SimpleNamespace:
    edge_objs = [SimpleNamespace(type=edge_type, pair=(src, dst)) for edge_type, src, dst in edges]
    return SimpleNamespace(
        critical_path_edges_set=edge_objs,
        get_events_for_edge=lambda edge: edge.pair,
    )


def test_initialization(trace_linker: TraceLinker) -> None:
    assert isinstance(trace_linker.id_assigner, UniqueIdAssigner)


def test_link_traces_builds_linked_graph_without_mutating_host_trace(
    trace_linker: TraceLinker, make_trace_data, make_node, make_kineto_event
) -> None:
    raw_host = make_trace_data(
        nodes=[
            make_node(1, PROCESS_ANNOTATION, 1),
            make_node(2, THREAD_ANNOTATION, 1),
            make_node(3, "nccl:_all_gather_base", 2),
            make_node(4, "aten::mm", 2),
            make_node(5, "aten::item", 2),
        ]
    )
    snapshot = copy.deepcopy(raw_host)
    host_ops = trace_linker.collect_host_ops(HostTrace(raw_host))

    cpu_ag = KinetoOperator(
        make_kineto_event("nccl:_all_gather_base", cat="cpu_op", ts=100, dur=40, tid=10, external_id=30, rf_id=3)
    )
    cpu_mm = KinetoOperator(
        make_kineto_event("aten::mm", cat="cpu_op", ts=150, dur=30, tid=10, external_id=40, rf_id=4)
    )
    cpu_item = KinetoOperator(
        make_kineto_event("aten::item", cat="cpu_op", ts=320, dur=10, tid=20, external_id=50, rf_id=5)
    )
    cpu_item.inter_thread_dep = 4

    launch_ag = KinetoOperator(
        make_kineto_event(
            "cudaLaunchKernel", cat="cuda_runtime", ts=110, dur=5, tid=10, external_id=30, correlation=101
        )
    )
    launch_mm = KinetoOperator(
        make_kineto_event(
            "cudaLaunchKernel", cat="cuda_runtime", ts=160, dur=5, tid=10, external_id=40, correlation=102
        )
    )

    gpu_ag = KinetoOperator(
        make_kineto_event(
            "ncclDevKernel_AllGather_RING_LL",
            cat="kernel",
            ts=120,
            dur=50,
            tid=23,
            external_id=30,
            stream=23,
            correlation=101,
            pg_name="tp",
        )
    )
    gpu_mm = KinetoOperator(
        make_kineto_event(
            "ampere_sgemm",
            cat="kernel",
            ts=200,
            dur=40,
            tid=7,
            external_id=40,
            stream=7,
            correlation=102,
        )
    )
    gpu_mm.stream_wait_dep.append(gpu_ag)
    gpu_mm.sync_dep.append(cpu_item)

    kineto_cpu_ops = [cpu_ag, cpu_mm, cpu_item]
    sorted_cpu_ops = sorted(kineto_cpu_ops, key=lambda op: op.timestamp)
    sorted_cpu_ts = [op.timestamp for op in sorted_cpu_ops]

    linked = trace_linker.link_traces(
        raw_host,
        host_ops,
        kineto_cpu_ops,
        sorted_cpu_ops,
        sorted_cpu_ts,
        {101: launch_ag, 102: launch_mm},
        {3: cpu_ag, 4: cpu_mm, 5: cpu_item},
        [gpu_ag, gpu_mm],
        {10: (100, 180), 20: (320, 330)},
        100,
        330,
        {30: cpu_ag, 40: cpu_mm, 50: cpu_item},
    )

    assert raw_host == snapshot
    nodes_by_name = {node["name"]: node for node in linked["nodes"]}
    assert set(nodes_by_name) == {
        PROCESS_ANNOTATION,
        THREAD_ANNOTATION,
        "nccl:_all_gather_base",
        "aten::mm",
        "aten::item",
        "ncclDevKernel_AllGather_RING_LL",
        "ampere_sgemm",
    }

    ag_host = nodes_by_name["nccl:_all_gather_base"]
    mm_host = nodes_by_name["aten::mm"]
    item_host = nodes_by_name["aten::item"]
    ag_kernel = nodes_by_name["ncclDevKernel_AllGather_RING_LL"]
    mm_kernel = nodes_by_name["ampere_sgemm"]

    assert ag_host["ts"] == 100
    assert ag_host["inclusive_dur"] == 40
    assert mm_host["ts"] == 150
    assert item_host["inter_thread_dep"] == mm_host["id"]
    assert ag_kernel["ctrl_deps"] == ag_host["id"]
    assert ag_kernel["pg_name"] == "tp"
    assert ag_kernel["stream"] == 23
    assert mm_kernel["ctrl_deps"] == mm_host["id"]
    assert "pg_name" not in mm_kernel
    assert mm_kernel["sync_dep"] == [ag_kernel["id"]]
    assert item_host["sync_dep"] == [mm_kernel["id"]]
    assert all("stream_wait_dep" not in node for node in linked["nodes"])


def test_process_thread_inter_thread_order_groups_by_gap_threshold(
    trace_linker: TraceLinker, make_kineto_event
) -> None:
    t1_op1 = KinetoOperator(make_kineto_event("t1_op1", ts=100, dur=20, tid=1, rf_id=10))
    t1_op2 = KinetoOperator(make_kineto_event("t1_op2", ts=400, dur=20, tid=1, rf_id=11))
    t2_op1 = KinetoOperator(make_kineto_event("t2_op1", ts=150, dur=30, tid=2, rf_id=20))
    t2_op2 = KinetoOperator(make_kineto_event("t2_op2", ts=200, dur=20, tid=2, rf_id=21))
    t2_op3 = KinetoOperator(make_kineto_event("t2_op3", ts=500, dur=20, tid=2, rf_id=22))

    ops_by_tid = {1: [t1_op1, t1_op2], 2: [t2_op3, t2_op1, t2_op2]}
    trace_linker.process_thread_inter_thread_order(2, ops_by_tid[2], ops_by_tid, threshold=100)

    assert t2_op1.inter_thread_dep == 10
    assert t2_op2.inter_thread_dep == 10
    assert t2_op3.inter_thread_dep == 11


def test_enforce_inter_thread_order_across_threads(trace_linker: TraceLinker, make_kineto_event) -> None:
    t1_early = KinetoOperator(make_kineto_event("t1_early", ts=100, dur=10, tid=1, rf_id=1))
    t1_late = KinetoOperator(make_kineto_event("t1_late", ts=2000, dur=10, tid=1, rf_id=2))
    t2_mid = KinetoOperator(make_kineto_event("t2_mid", ts=500, dur=10, tid=2, rf_id=3))

    result = trace_linker.enforce_inter_thread_order({1: [t1_early, t1_late], 2: [t2_mid]}, threshold=1000)

    assert result[1][0].inter_thread_dep is None
    assert result[2][0].inter_thread_dep == 1
    assert result[1][1].inter_thread_dep == 3


def test_enforce_inter_thread_order_propagates_worker_exception(
    trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch, make_kineto_event
) -> None:
    def boom(*_args, **_kwargs) -> None:
        raise RuntimeError("inter-thread worker failed")

    monkeypatch.setattr(trace_linker, "process_thread_inter_thread_order", boom)
    op = KinetoOperator(make_kineto_event("op", ts=10, dur=5, tid=1, rf_id=1))

    with pytest.raises(RuntimeError, match="inter-thread worker failed"):
        trace_linker.enforce_inter_thread_order({1: [op]})


@pytest.mark.parametrize(
    ("trace_events", "edges", "expected_result"),
    [
        (
            {0: {"args": {"External id": 1}, "name": "event_0"}, 1: {"args": {"External id": 2}, "name": "event_1"}},
            [(CPEdgeType.SYNC_DEPENDENCY, 0, 1)],
            {2: [1]},
        ),
        (
            {
                0: {"args": {"External id": 1}, "name": "event_0"},
                1: {"args": {"External id": 2}, "name": "event_1"},
                2: {"args": {"External id": 3}, "name": "event_2"},
            },
            [(CPEdgeType.SYNC_DEPENDENCY, 0, 2), (CPEdgeType.SYNC_DEPENDENCY, 1, 2)],
            {3: [1, 2]},
        ),
        (
            {
                0: {"args": {"External id": 1}, "name": "event_0"},
                1: {"args": {"External id": 2}, "name": "event_1"},
                2: {"args": {}, "name": "event_2"},
            },
            [(CPEdgeType.SYNC_DEPENDENCY, 0, 1), (CPEdgeType.SYNC_DEPENDENCY, 1, 2)],
            {2: [1]},
        ),
        (
            {
                0: {"args": {"External id": 5}, "name": "same_ext_start"},
                1: {"args": {"External id": 5}, "name": "same_ext_end"},
                2: {"args": {"External id": 6}, "name": "non_sync_end"},
            },
            [(CPEdgeType.SYNC_DEPENDENCY, 0, 1), (CPEdgeType.DEPENDENCY, 0, 2)],
            {},
        ),
    ],
)
def test_load_sync_dependencies_success(
    trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch, trace_events, edges, expected_result
) -> None:
    _install_fake_hta(monkeypatch, (_fake_cp_graph(edges), True), raw_events=trace_events)
    assert trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0) == expected_result


def test_load_sync_dependencies_failure(trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_hta(monkeypatch, (_fake_cp_graph([]), False))
    assert trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0) == {}


def test_load_sync_dependencies_without_annotation(
    trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    _install_fake_hta(monkeypatch, None)
    with caplog.at_level(logging.WARNING):
        result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)
    assert result == {}
    assert "ProfilerStep" in caplog.text


def test_load_sync_dependencies_handles_invalid_graph_value_error(
    trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    _install_fake_hta(monkeypatch, None, error=ValueError("invalid cp graph"))
    with caplog.at_level(logging.ERROR):
        result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)
    assert result == {}
    assert "invalid cp graph" in caplog.text


def test_load_sync_dependencies_missing_external_id(trace_linker: TraceLinker, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_events = {0: {"args": {"External id": 1}, "name": "s"}, 1: {"args": {}, "name": "e"}}
    _install_fake_hta(monkeypatch, (_fake_cp_graph([(CPEdgeType.SYNC_DEPENDENCY, 0, 1)]), True), raw_events=raw_events)
    assert trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0) == {}


def test_process_thread_sync_dep_populates_start_op_sync_dep(trace_linker: TraceLinker, make_kineto_event) -> None:
    start_gpu_1 = KinetoOperator(make_kineto_event("kernel_1", cat="kernel", ts=100, dur=40, tid=7, external_id=10))
    start_gpu_2 = KinetoOperator(make_kineto_event("kernel_2", cat="kernel", ts=110, dur=30, tid=7, external_id=11))
    sync_wait = KinetoOperator(
        make_kineto_event("cudaStreamSynchronize", cat="cuda_runtime", ts=150, tid=1, external_id=20)
    )
    cpu_before = KinetoOperator(make_kineto_event("aten::before", cat="cpu_op", ts=120, tid=1, external_id=15))
    cpu_next = KinetoOperator(make_kineto_event("aten::item", cat="cpu_op", ts=200, tid=1, external_id=25))
    cpu_later = KinetoOperator(make_kineto_event("aten::later", cat="cpu_op", ts=300, tid=1, external_id=30))

    sorted_cpu_ops = [cpu_before, cpu_next, cpu_later]
    sorted_cpu_ts = [op.timestamp for op in sorted_cpu_ops]
    ext_map = {10: start_gpu_1, 11: start_gpu_2, 20: sync_wait, 15: cpu_before, 25: cpu_next, 30: cpu_later}
    sync_deps = {20: [10, 11, 999]}

    trace_linker.process_thread_sync_dep(ext_map, sorted_cpu_ops, sorted_cpu_ts, 1, [sync_wait, cpu_before], sync_deps)

    assert start_gpu_1.sync_dep == [cpu_next]
    assert start_gpu_2.sync_dep == [cpu_next]
    assert cpu_before.sync_dep == []
    assert cpu_next.sync_dep == []


def test_process_thread_sync_dep_skips_when_no_later_cpu_op(trace_linker: TraceLinker, make_kineto_event) -> None:
    start_gpu = KinetoOperator(make_kineto_event("kernel_1", cat="kernel", ts=100, tid=7, external_id=10))
    sync_wait = KinetoOperator(
        make_kineto_event("cudaStreamSynchronize", cat="cuda_runtime", ts=500, tid=1, external_id=20)
    )
    cpu_before = KinetoOperator(make_kineto_event("aten::before", cat="cpu_op", ts=120, tid=1, external_id=15))

    trace_linker.process_thread_sync_dep(
        {10: start_gpu, 20: sync_wait},
        [cpu_before],
        [cpu_before.timestamp],
        1,
        [sync_wait],
        {20: [10]},
    )
    assert start_gpu.sync_dep == []


def test_enforce_sync_dep_wires_dependencies_across_threads(trace_linker: TraceLinker, make_kineto_event) -> None:
    start_gpu = KinetoOperator(make_kineto_event("kernel_1", cat="kernel", ts=100, tid=7, external_id=10))
    sync_wait = KinetoOperator(
        make_kineto_event("cudaDeviceSynchronize", cat="cuda_runtime", ts=150, tid=2, external_id=20)
    )
    cpu_after = KinetoOperator(make_kineto_event("aten::next", cat="cpu_op", ts=200, tid=2, external_id=25))

    trace_linker.enforce_sync_dep(
        {10: start_gpu, 20: sync_wait, 25: cpu_after},
        [cpu_after],
        [cpu_after.timestamp],
        {2: [sync_wait, cpu_after], 7: [start_gpu]},
        {20: [10]},
    )

    assert start_gpu.sync_dep == [cpu_after]


@pytest.mark.parametrize(
    ("op_ts", "cpu_timestamps", "expected_index"),
    [
        (100, [50, 150], 1),
        (100, [50, 150, 200], 1),
        (100, [50, 75], None),
        (100, [50, 100, 150], 2),
        (100, [], None),
    ],
)
def test_find_closest_start_kineto_op(
    trace_linker: TraceLinker, op_ts: int, cpu_timestamps: list[int], expected_index
) -> None:
    op = KinetoOperator({"ts": op_ts})
    sorted_cpu_ops = [KinetoOperator({"ts": ts, "name": f"cpu_{ts}"}) for ts in cpu_timestamps]
    result = trace_linker.find_closest_start_kineto_op(op, sorted_cpu_ops, cpu_timestamps)
    if expected_index is not None:
        assert result is sorted_cpu_ops[expected_index]
    else:
        assert result is None


@pytest.mark.parametrize(
    ("exclude_tid", "timestamp", "expected_rf_id"),
    [
        (1, 175, 2),
        (2, 125, 1),
        (2, 50, None),
        (1, 50, None),
    ],
)
def test_find_last_cpu_node_before_timestamp(
    trace_linker: TraceLinker, make_kineto_event, exclude_tid: int, timestamp: int, expected_rf_id
) -> None:
    ops_by_tid = {
        1: [
            KinetoOperator(make_kineto_event("op1", cat="cpu_op", ts=100, tid=1, rf_id=1)),
            KinetoOperator(make_kineto_event("launch", cat="cuda_runtime", ts=120, tid=1, rf_id=99)),
        ],
        2: [
            KinetoOperator(make_kineto_event("op2", cat="user_annotation", ts=150, tid=2, rf_id=2)),
            KinetoOperator(make_kineto_event("op3", cat="cpu_op", ts=200, tid=2, rf_id=3)),
        ],
    }
    assert trace_linker.find_last_cpu_node_before_timestamp(ops_by_tid, exclude_tid, timestamp) == expected_rf_id


def test_add_thread_and_process_annotations_inserts_and_sorts(trace_linker: TraceLinker, make_kineto_event) -> None:
    existing_t1 = KinetoOperator(make_kineto_event("aten::add", ts=120, dur=20, tid=1, rf_id=1))
    kineto_cpu_ops, sorted_cpu_ops, sorted_cpu_ts = trace_linker.add_thread_and_process_annotations(
        [existing_t1],
        [existing_t1],
        [120],
        {1: (100, 200), 2: (150, 250)},
        50,
        300,
    )

    assert [op.name for op in kineto_cpu_ops] == [
        PROCESS_ANNOTATION,
        THREAD_ANNOTATION,
        "aten::add",
        THREAD_ANNOTATION,
    ]
    assert sorted_cpu_ts == [50, 100, 120, 150]
    assert [op.timestamp for op in sorted_cpu_ops] == [50, 100, 120, 150]


def test_group_gpu_ops_by_cpu_launchers_groups_and_warns_on_orphans(
    trace_linker: TraceLinker, make_kineto_event, caplog
) -> None:
    cpu_1 = KinetoOperator(make_kineto_event("aten::mm", ts=100, dur=30, tid=1, external_id=10))
    cpu_2 = KinetoOperator(make_kineto_event("aten::add", ts=200, dur=30, tid=2, external_id=20))

    launch_1 = KinetoOperator(
        make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=110, tid=1, external_id=10, correlation=123)
    )
    launch_2 = KinetoOperator(
        make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=210, tid=2, external_id=20, correlation=456)
    )

    gpu_1 = KinetoOperator(
        make_kineto_event("gemm_1", cat="kernel", ts=150, tid=7, external_id=10, stream=7, correlation=123)
    )
    gpu_2 = KinetoOperator(
        make_kineto_event("add_2", cat="kernel", ts=250, tid=7, external_id=20, stream=7, correlation=456)
    )
    gpu_orphan = KinetoOperator(
        make_kineto_event("orphan_kernel", cat="kernel", ts=260, tid=7, external_id=99, stream=7, correlation=999)
    )

    sorted_cpu_ops = [cpu_1, cpu_2]
    sorted_cpu_ts = [op.timestamp for op in sorted_cpu_ops]

    with caplog.at_level(logging.WARNING):
        result = trace_linker.group_gpu_ops_by_cpu_launchers(
            [gpu_1, gpu_2, gpu_orphan],
            {123: launch_1, 456: launch_2},
            sorted_cpu_ops,
            sorted_cpu_ts,
        )

    assert result == {10: [gpu_1], 20: [gpu_2]}
    assert "Orphaned GPU operator" in caplog.text


def test_find_parent_cpu_op_matches_and_sets_gpu_tid(trace_linker: TraceLinker, make_kineto_event) -> None:
    cpu_other_tid = KinetoOperator(make_kineto_event("other", ts=90, tid=2, external_id=10))
    cpu_match = KinetoOperator(make_kineto_event("aten::mm", ts=95, tid=1, external_id=10))
    launch = KinetoOperator(make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=100, tid=1, correlation=123))
    gpu_op = KinetoOperator(make_kineto_event("gemm", cat="kernel", ts=150, tid=7, external_id=10, correlation=123))

    parent = trace_linker.find_parent_cpu_op(gpu_op, {123: launch}, [cpu_other_tid, cpu_match], [90, 95])

    assert parent is cpu_match
    assert gpu_op.tid == 1


def test_find_parent_cpu_op_returns_none_when_correlation_or_preceding_cpu_missing(
    trace_linker: TraceLinker, make_kineto_event, caplog
) -> None:
    launch = KinetoOperator(make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=50, tid=1, correlation=123))
    cpu_later = KinetoOperator(make_kineto_event("later", ts=100, tid=1, external_id=10))
    gpu_missing_corr = KinetoOperator(make_kineto_event("k1", cat="kernel", ts=60, external_id=10, correlation=999))
    gpu_no_earlier_cpu = KinetoOperator(make_kineto_event("k2", cat="kernel", ts=60, external_id=10, correlation=123))

    with caplog.at_level(logging.WARNING):
        assert trace_linker.find_parent_cpu_op(gpu_missing_corr, {123: launch}, [cpu_later], [100]) is None
        assert trace_linker.find_parent_cpu_op(gpu_no_earlier_cpu, {123: launch}, [cpu_later], [100]) is None

    assert "No CUDA runtime operator found for correlation ID 999" in caplog.text
    assert "No parent CPU operator found for GPU operator 'k2'" in caplog.text


def test_find_closest_op_skips_nccl_coalesced_for_nccl_gpu_ops(trace_linker: TraceLinker, make_kineto_event) -> None:
    cpu_nccl = KinetoOperator(make_kineto_event("nccl:all_reduce", ts=90, tid=1, external_id=10))
    cpu_coalesced = KinetoOperator(make_kineto_event("nccl:coalesced", ts=95, tid=1, external_id=10))
    nccl_gpu = KinetoOperator(
        make_kineto_event("ncclDevKernel_AllReduce_RING_LL", cat="kernel", ts=120, tid=1, external_id=10)
    )
    regular_gpu = KinetoOperator(make_kineto_event("ampere_sgemm", cat="kernel", ts=120, tid=1, external_id=10))

    sorted_cpu = [cpu_nccl, cpu_coalesced]
    sorted_ts = [90, 95]

    assert trace_linker.find_closest_op(nccl_gpu, sorted_cpu, sorted_ts, 100) is cpu_nccl
    assert trace_linker.find_closest_op(regular_gpu, sorted_cpu, sorted_ts, 100) is cpu_coalesced


def test_find_closest_op_falls_back_to_tid_only_match(trace_linker: TraceLinker, make_kineto_event) -> None:
    cpu_same_tid = KinetoOperator(make_kineto_event("aten::linear", ts=90, tid=1, external_id=10))
    cpu_other_tid = KinetoOperator(make_kineto_event("aten::other", ts=95, tid=2, external_id=99))
    gpu_op = KinetoOperator(make_kineto_event("gemm", cat="kernel", ts=120, tid=1, external_id=99))
    gpu_unmatched_tid = KinetoOperator(make_kineto_event("gemm", cat="kernel", ts=120, tid=3, external_id=99))

    sorted_cpu = [cpu_same_tid, cpu_other_tid]
    sorted_ts = [90, 95]

    assert trace_linker.find_closest_op(gpu_op, sorted_cpu, sorted_ts, 100) is cpu_same_tid
    assert trace_linker.find_closest_op(gpu_unmatched_tid, sorted_cpu, sorted_ts, 100) is None


def test_link_ops_links_host_gpu_and_inter_thread_dep(trace_linker: TraceLinker, make_node, make_kineto_event) -> None:
    prev_host = HostNode("1.1.1-chakra.0.0.4", make_node(42, "prev_op", 2))
    host_op = HostNode("1.1.1-chakra.0.0.4", make_node(3, "aten::mm", 2))

    prev_kineto = KinetoOperator(make_kineto_event("prev_op", ts=50, dur=20, tid=1, rf_id=1))
    prev_kineto.host_op = prev_host

    kineto_op = KinetoOperator(make_kineto_event("aten::mm", ts=100, dur=80, tid=2, external_id=30, rf_id=3))
    kineto_op.exclusive_dur = 50
    kineto_op.inter_thread_dep = 1

    gpu_1 = KinetoOperator(make_kineto_event("gemm_1", cat="kernel", ts=120, stream=7))
    gpu_2 = KinetoOperator(make_kineto_event("gemm_2", cat="kernel", ts=140, stream=7))

    result = trace_linker.link_ops(
        host_op,
        kineto_op,
        {30: [gpu_1, gpu_2]},
        {1: prev_kineto, 3: kineto_op},
        {30: kineto_op},
    )

    assert result == ([gpu_1, gpu_2], 80, 50, 100, 42)
    assert kineto_op.host_op is host_op
    assert [gpu.parent_host_op_id for gpu in (gpu_1, gpu_2)] == [3, 3]


def test_link_ops_with_no_gpu_ops(trace_linker: TraceLinker, make_node, make_kineto_event) -> None:
    host_op = HostNode("1.1.1-chakra.0.0.4", make_node(1, "aten::add", 1))
    kineto_op = KinetoOperator(make_kineto_event("aten::add", ts=123456, dur=100, tid=1, external_id=1, rf_id=1))
    kineto_op.exclusive_dur = 50

    assert trace_linker.link_ops(host_op, kineto_op, {}, {}, {}) == ([], 100, 50, 123456, None)
    assert kineto_op.host_op is host_op


def test_get_inter_thread_dep(trace_linker: TraceLinker, make_node, make_kineto_event) -> None:
    linked_dep = KinetoOperator(make_kineto_event("dep", rf_id=1))
    linked_dep.host_op = HostNode("1.1.1-chakra.0.0.4", make_node(42, "dep", 1))
    unlinked_dep = KinetoOperator(make_kineto_event("unlinked", rf_id=2))

    op_with_linked = KinetoOperator(make_kineto_event("a"))
    op_with_linked.inter_thread_dep = 1
    op_with_unlinked = KinetoOperator(make_kineto_event("b"))
    op_with_unlinked.inter_thread_dep = 2
    op_without = KinetoOperator(make_kineto_event("c"))

    rf_map = {1: linked_dep, 2: unlinked_dep}
    assert trace_linker.get_inter_thread_dep(op_with_linked, rf_map) == 42
    assert trace_linker.get_inter_thread_dep(op_with_unlinked, rf_map) is None
    assert trace_linker.get_inter_thread_dep(op_without, rf_map) is None


def test_link_gpu_ops_sets_parent_host_op_id(trace_linker: TraceLinker, make_node, make_kineto_event) -> None:
    host_op = HostNode("1.1.1-chakra.0.0.4", make_node(123, "aten::mm", 2))
    gpu_1 = KinetoOperator(make_kineto_event("gemm_1", cat="kernel"))
    gpu_2 = KinetoOperator(make_kineto_event("gemm_2", cat="kernel"))

    trace_linker.link_gpu_ops(host_op, [gpu_1, gpu_2])

    assert gpu_1.parent_host_op_id == 123
    assert gpu_2.parent_host_op_id == 123


def test_map_host_to_device_ops_skips_unmatched_host_op(trace_linker: TraceLinker, make_node) -> None:
    host_op = HostNode("1.1.1-chakra.0.0.4", make_node(3, "aten::mm", 2))
    mapped = trace_linker.map_host_to_device_ops(
        [host_op],
        [],
        [],
        [],
        {},
        {},
        [],
        {},
    )
    assert mapped == ({}, {}, {}, {}, {})


def test_construct_et_plus_data_propagates_sync_dep_and_remaps_ids(
    trace_linker: TraceLinker, make_node, make_kineto_event
) -> None:
    raw = {
        "nodes": [
            make_node(10, "aten::mm", 10),
            make_node(20, "aten::item", 10),
        ]
    }
    target_host = HostNode("1.1.1-chakra.0.0.4", raw["nodes"][1])
    target_kineto = KinetoOperator(make_kineto_event("aten::item", ts=300))
    target_kineto.host_op = target_host

    unlinked_src = KinetoOperator(make_kineto_event("unlinked_kernel", cat="kernel", ts=50, stream=23))
    gpu = KinetoOperator(make_kineto_event("ampere_sgemm", cat="kernel", ts=120, dur=40, stream=7))
    gpu.sync_dep.append(target_kineto)
    gpu.stream_wait_dep.append(unlinked_src)

    data = trace_linker.construct_et_plus_data(
        raw,
        {10: [gpu]},
        {10: 50, 20: 15},
        {10: 30, 20: 15},
        {10: 100, 20: 300},
        {10: 10},
    )

    by_name = {n["name"]: n for n in data["nodes"]}
    mm = by_name["aten::mm"]
    item = by_name["aten::item"]
    kernel = by_name["ampere_sgemm"]

    assert mm["inclusive_dur"] == 50
    assert mm["exclusive_dur"] == 30
    assert mm["inter_thread_dep"] == mm["id"]
    assert item["inter_thread_dep"] is None
    assert item["ctrl_deps"] == mm["id"]
    assert kernel["ctrl_deps"] == mm["id"]
    assert item["sync_dep"] == [kernel["id"]]
    assert "sync_dep" not in kernel
    assert "sync_dep_to" not in kernel


@pytest.mark.parametrize("dst_first", [False, True])
def test_construct_et_plus_data_adds_stream_wait_dep(trace_linker: TraceLinker, dst_first: bool) -> None:
    host_trace_data = {"nodes": [{"id": 1, "inputs": [], "outputs": []}, {"id": 2, "inputs": [], "outputs": []}]}
    src = KinetoOperator({"cat": "kernel", "name": "ncclDevKernel_AllGather", "ts": 100, "args": {"stream": 23}})
    dst = KinetoOperator({"cat": "kernel", "name": "gemm", "ts": 300, "args": {"stream": 7}})
    dst.stream_wait_dep.append(src)
    launched = {1: [dst], 2: [src]} if dst_first else {1: [src], 2: [dst]}

    data = trace_linker.construct_et_plus_data(host_trace_data, launched, {}, {}, {}, {})

    nodes = {node["id"]: node for node in data["nodes"]}
    assert nodes[dst.et_id]["sync_dep"] == [src.et_id]
    assert "sync_dep" not in nodes[src.et_id]
    assert all("stream_wait_dep" not in node for node in data["nodes"])


def kineto_gpu_op(stream: int, correlation: int) -> KinetoOperator:
    return KinetoOperator(
        {"cat": "kernel", "name": f"kernel_{correlation}", "args": {"stream": stream, "correlation": correlation}}
    )


def stream_wait_event(stream: int = 24, wait_on_stream: int = 20, record_correlation: int = 1385) -> KinetoOperator:
    args = {
        "stream": stream,
        "wait_on_stream": wait_on_stream,
        "wait_on_cuda_event_record_corr_id": record_correlation,
        "correlation": 1389,
    }
    return KinetoOperator({"cat": "cuda_sync", "name": "Stream Wait Event", "tid": stream, "args": args})


@pytest.fixture
def stream_wait_gpu_ops():
    return {
        name: kineto_gpu_op(stream, correlation)
        for name, stream, correlation in [
            ("recorded", 20, 27),
            ("after_record", 20, 1386),
            ("before_wait", 24, 1300),
            ("waiting", 24, 1413),
            ("later", 24, 1500),
        ]
    }


def test_enforce_stream_wait_dep(trace_linker: TraceLinker, stream_wait_gpu_ops) -> None:
    ops = stream_wait_gpu_ops
    no_stream_op = KinetoOperator({"cat": "kernel", "name": "no_stream", "args": {"correlation": 1}})
    trace_linker.enforce_stream_wait_dep(
        [*ops.values(), no_stream_op], {24: [stream_wait_event(), stream_wait_event()]}
    )
    assert {name: op.stream_wait_dep for name, op in ops.items() if op.stream_wait_dep} == {
        "waiting": [ops["recorded"]]
    }


@pytest.mark.parametrize(
    "wait",
    [
        stream_wait_event(record_correlation=-1),
        stream_wait_event(record_correlation=20),
        stream_wait_event(stream=20),
        stream_wait_event(stream=25),
    ],
)
def test_enforce_stream_wait_dep_without_operator_pair(trace_linker: TraceLinker, stream_wait_gpu_ops, wait) -> None:
    trace_linker.enforce_stream_wait_dep(list(stream_wait_gpu_ops.values()), {wait.tid: [wait]})
    assert not any(op.stream_wait_dep for op in stream_wait_gpu_ops.values())


def test_process_dependent_gpu_ops_preserves_fields_and_comms_pg_name(
    trace_linker: TraceLinker, make_kineto_event
) -> None:
    cpu_op = {"id": 1, "inputs": ["input1", "input2"], "outputs": ["output1"]}
    late_regular = KinetoOperator(
        make_kineto_event("ampere_sgemm", cat="kernel", ts=300, dur=120, stream=2, pg_name="ignored")
    )
    late_regular.exclusive_dur = 100
    early_nccl = KinetoOperator(
        make_kineto_event(
            "ncclDevKernel_AllReduce_RING_LL", cat="kernel", ts=200, dur=100, stream=1, pg_name="dp_group"
        )
    )
    early_nccl.exclusive_dur = 80

    updated_gpu_ops = trace_linker.process_dependent_gpu_ops(cpu_op, 1, {1: [late_regular, early_nccl]})

    assert [op["name"] for op in updated_gpu_ops] == ["ncclDevKernel_AllReduce_RING_LL", "ampere_sgemm"]
    assert updated_gpu_ops[0]["id"] == early_nccl.et_id
    assert updated_gpu_ops[1]["id"] == late_regular.et_id
    assert updated_gpu_ops[0]["id"] != updated_gpu_ops[1]["id"]
    assert updated_gpu_ops[0]["ctrl_deps"] == 1
    assert updated_gpu_ops[0]["inputs"] == ["input1", "input2"]
    assert updated_gpu_ops[0]["outputs"] == ["output1"]
    assert updated_gpu_ops[0]["inclusive_dur"] == 100
    assert updated_gpu_ops[0]["exclusive_dur"] == 80
    assert updated_gpu_ops[0]["ts"] == 200
    assert updated_gpu_ops[0]["stream"] == 1
    assert updated_gpu_ops[0]["pg_name"] == "dp_group"
    assert "pg_name" not in updated_gpu_ops[1]


def test_dump_chakra_execution_trace_plus_writes_sorted_json_and_metadata_only(
    trace_linker: TraceLinker, tmp_path: Path
) -> None:
    out_file = tmp_path / "output.json"
    trace_linker.dump_chakra_execution_trace_plus({"nodes": [{"id": 2}, {"id": 1}]}, str(out_file))
    assert json.loads(out_file.read_text()) == {"nodes": [{"id": 1}, {"id": 2}]}

    meta_only = tmp_path / "meta_only.json"
    trace_linker.dump_chakra_execution_trace_plus({"schema": "1.1.1-chakra.0.0.4"}, str(meta_only))
    assert json.loads(meta_only.read_text()) == {"schema": "1.1.1-chakra.0.0.4"}


@pytest.mark.parametrize("name", ["linked.json", "linked.json.gz"])
def test_dumped_trace_is_read_back_by_the_reader(name: str, trace_linker: TraceLinker, tmp_path: Path) -> None:
    data = {"schema": "1.1.1-chakra.0.0.4", "nodes": [{"id": 2}, {"id": 1}]}
    path = tmp_path / name
    trace_linker.dump_chakra_execution_trace_plus(data, str(path))
    assert (path.read_bytes()[:2] == GZIP_MAGIC) is name.endswith("gz")
    assert read_trace_json(str(path)) == {"schema": "1.1.1-chakra.0.0.4", "nodes": [{"id": 1}, {"id": 2}]}


def _host_node(node_id: int, name: str, parent: int) -> dict:
    io = {"values": [], "shapes": [], "types": []}
    return {
        "id": node_id,
        "name": name,
        "ctrl_deps": parent,
        "inputs": io,
        "outputs": io,
        "attrs": [{"name": "rf_id", "type": "uint64", "value": node_id}],
    }


def test_collect_host_ops_are_the_nodes_under_the_process_root_sorted_by_id(trace_linker: TraceLinker) -> None:
    nodes = [
        _host_node(3, "op_b", 2),
        _host_node(1, PROCESS_ANNOTATION, 1),
        _host_node(2, THREAD_ANNOTATION, 1),
        _host_node(4, "op_a", 2),
    ]
    trace = HostTrace({"schema": "1.0.2-chakra.0.0.4", "nodes": nodes})

    result = trace_linker.collect_host_ops(trace)

    assert [op.id for op in result] == [1, 2, 3, 4]


@pytest.mark.parametrize("rf_id", ["missing", None], ids=["missing", "null"])
def test_collect_host_ops_requires_rf_id(rf_id, trace_linker: TraceLinker, make_trace_data) -> None:
    data = make_trace_data()
    attrs = data["nodes"][3]["attrs"]
    if rf_id == "missing":
        attrs[:] = [a for a in attrs if a["name"] != "rf_id"]
    else:
        next(a for a in attrs if a["name"] == "rf_id")["value"] = None
    with pytest.raises(HostTraceError, match=r"node 4 \(addmm\): rf_id is missing or null"):
        trace_linker.collect_host_ops(HostTrace(data))


def test_collect_host_ops_warns_about_the_nodes_it_leaves_out(
    trace_linker: TraceLinker, make_trace_data, make_node, caplog
) -> None:
    data = make_trace_data()
    data["nodes"] += [make_node(7, "orphan", 999), make_node(8, "in_cycle", 9), make_node(9, "in_cycle", 8)]
    with caplog.at_level(logging.WARNING):
        ops = trace_linker.collect_host_ops(HostTrace(data))
    assert [op.id for op in ops] == [1, 2, 3, 4, 5]
    assert "3 of 8 nodes are not under the process root" in caplog.text
    assert "ids 7, 8, 9" in caplog.text


def test_collect_host_ops_gives_no_warning_for_a_clean_trace(
    trace_linker: TraceLinker, make_trace_data, caplog
) -> None:
    with caplog.at_level(logging.WARNING):
        trace_linker.collect_host_ops(HostTrace(make_trace_data()))
    assert not caplog.records
