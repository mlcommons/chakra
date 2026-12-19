import gzip
import json
from pathlib import Path

import pytest
from chakra.src.trace_link.chakra_device_trace_loader import ChakraDeviceTraceLoader
from chakra.src.trace_link.kineto_operator import KinetoOperator


@pytest.fixture
def trace_loader() -> ChakraDeviceTraceLoader:
    return ChakraDeviceTraceLoader()


@pytest.mark.parametrize(
    ("kineto_ops", "expected_exclusive_durs"),
    [
        (
            [
                {"ts": 100, "dur": 10},
                {"ts": 105, "dur": 3},
                {"ts": 108, "dur": 1},
            ],
            [6, 3, 1],
        ),
        (
            [
                {"ts": 100, "dur": 20},
                {"ts": 105, "dur": 5},
                {"ts": 110, "dur": 5},
                {"ts": 130, "dur": 4},
            ],
            [10, 5, 5, 4],
        ),
    ],
)
def test_calculate_exclusive_dur(trace_loader: ChakraDeviceTraceLoader, kineto_ops, expected_exclusive_durs) -> None:
    kineto_tid_cpu_ops_map = {1: [KinetoOperator(op) for op in kineto_ops]}
    trace_loader.calculate_exclusive_dur(kineto_tid_cpu_ops_map)

    assert [op.exclusive_dur for op in kineto_tid_cpu_ops_map[1]] == expected_exclusive_durs


def test_calculate_exclusive_dur_raises_on_negative_duration(trace_loader: ChakraDeviceTraceLoader) -> None:
    op = KinetoOperator({"cat": "cpu_op", "name": "bad_op", "ts": 100, "dur": -5, "tid": 1})
    with pytest.raises(ValueError, match="Duration cannot be less than zero"):
        trace_loader.calculate_exclusive_dur({1: [op]})


@pytest.mark.parametrize(
    ("intervals", "expected_result"),
    [
        ([(1, 3), (2, 6), (8, 10), (15, 18)], [(1, 6), (8, 10), (15, 18)]),
        ([(1, 4), (4, 5)], [(1, 5)]),
        ([], []),
        ([(1, 2), (2, 3), (3, 4)], [(1, 4)]),
        ([(1, 5), (2, 6), (6, 8), (7, 9)], [(1, 9)]),
    ],
)
def test_merge_overlapping_intervals(intervals, expected_result) -> None:
    assert ChakraDeviceTraceLoader.merge_overlapping_intervals(intervals) == expected_result


@pytest.mark.parametrize("filename", ["device.json", "device.json.gz"])
def test_load_categorizes_synthetic_trace_and_computes_bounds(
    trace_loader: ChakraDeviceTraceLoader,
    make_kineto_event,
    tmp_path: Path,
    filename: str,
) -> None:
    events = [
        make_kineto_event("aten::mm", cat="cpu_op", ts=200, dur=40, tid=10, external_id=20, rf_id=4),
        make_kineto_event("ProfilerStep#1", cat="user_annotation", ts=50, dur=300, tid=10, external_id=1, rf_id=1),
        make_kineto_event("forward", cat="user_annotation", ts=100, dur=80, tid=10, external_id=10, rf_id=2),
        make_kineto_event("aten::add", cat="cpu_op", ts=110, dur=30, tid=10, external_id=11, rf_id=3),
        make_kineto_event(
            "cudaLaunchKernel", cat="cuda_runtime", ts=120, dur=5, tid=10, external_id=11, correlation=50
        ),
        make_kineto_event("hipLaunchKernel", cat="cuda_runtime", ts=210, dur=5, tid=10, external_id=20, correlation=60),
        make_kineto_event(
            "ncclDevKernel_AllReduce_RING_LL",
            cat="kernel",
            ts=150,
            dur=25,
            tid=23,
            external_id=11,
            stream=23,
            correlation=50,
            pg_name="dp",
        ),
        make_kineto_event(
            "Memcpy DtoD", cat="gpu_memcpy", ts=220, dur=15, tid=7, external_id=20, stream=7, correlation=60
        ),
        make_kineto_event("ac2g", cat="ac2g", ph="s", ts=120, dur=0, tid=10, event_id=501),
        make_kineto_event("ac2g", cat="ac2g", ph="f", ts=150, dur=0, tid=23, event_id=502),
        make_kineto_event(
            "Stream Wait Event",
            cat="cuda_sync",
            ts=215,
            dur=2,
            tid=7,
            stream=7,
            correlation=55,
            extra_args={"wait_on_stream": 23, "wait_on_cuda_event_record_corr_id": 52},
        ),
    ]
    trace_path = tmp_path / filename
    payload = json.dumps({"traceEvents": events})
    if filename.endswith(".gz"):
        with gzip.open(trace_path, "wt", encoding="utf-8") as fh:
            fh.write(payload)
    else:
        trace_path.write_text(payload)

    (
        kineto_cpu_ops,
        kineto_tid_ops_map,
        kineto_tid_cpu_ops_map,
        kineto_correlation_cuda_runtime_map,
        kineto_gpu_ops,
        kineto_id_arrow_op_map,
        kineto_id_cuda_launch_op_map,
        process_start_time,
        process_end_time,
        thread_info,
        rf_id_map,
        sorted_cpu_ops,
        sorted_cpu_op_ts,
        external_id_map,
    ) = trace_loader.load(str(trace_path))

    assert [op.name for op in kineto_cpu_ops] == ["forward", "aten::add", "aten::mm"]
    assert [op.exclusive_dur for op in kineto_tid_cpu_ops_map[10]] == [50, 30, 40]
    assert sorted(kineto_correlation_cuda_runtime_map) == [50, 60]
    assert kineto_correlation_cuda_runtime_map[50].name == "cudaLaunchKernel"
    assert kineto_correlation_cuda_runtime_map[60].name == "hipLaunchKernel"
    assert set(kineto_id_cuda_launch_op_map) == {11, 20}
    assert [op.name for op in kineto_gpu_ops] == ["ncclDevKernel_AllReduce_RING_LL", "Memcpy DtoD"]
    assert kineto_gpu_ops[0].pg_name == "dp"
    assert sorted(kineto_id_arrow_op_map) == [501, 502]
    assert any(op.is_stream_wait_event() for op in kineto_tid_ops_map[7])
    assert process_start_time == 50
    assert process_end_time == 350
    assert thread_info[10] == [50, 350]
    assert thread_info[7] == [215, 235]
    assert sorted(rf_id_map) == [2, 3, 4]
    assert [op.timestamp for op in sorted_cpu_ops] == [100, 110, 200]
    assert sorted_cpu_op_ts == [100, 110, 200]
    assert external_id_map[10].name == "forward"
    assert external_id_map[20].name == "Memcpy DtoD"


def test_construct_dev_data_structures_rejects_duplicate_launch_correlation(
    trace_loader: ChakraDeviceTraceLoader, make_kineto_event
) -> None:
    ops = [
        KinetoOperator(make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=10, correlation=77, external_id=1)),
        KinetoOperator(make_kineto_event("cudaLaunchKernel", cat="cuda_runtime", ts=20, correlation=77, external_id=2)),
    ]
    with pytest.raises(ValueError, match="Duplicate correlation ID 77"):
        trace_loader.construct_dev_data_structures(ops, "dup.json")


def test_construct_dev_data_structures_rejects_ac2g_without_id(
    trace_loader: ChakraDeviceTraceLoader, make_kineto_event
) -> None:
    ops = [KinetoOperator(make_kineto_event("ac2g", cat="ac2g", ph="s", ts=10))]
    with pytest.raises(KeyError, match="'id' field is None"):
        trace_loader.construct_dev_data_structures(ops, "missing_id.json")


def test_construct_dev_data_structures_rejects_ac2g_invalid_phase(
    trace_loader: ChakraDeviceTraceLoader, make_kineto_event
) -> None:
    ops = [KinetoOperator(make_kineto_event("ac2g", cat="ac2g", ph="X", ts=10, event_id=1))]
    with pytest.raises(AssertionError):
        trace_loader.construct_dev_data_structures(ops, "bad_phase.json")


def test_construct_dev_data_structures_handles_none_tid(
    trace_loader: ChakraDeviceTraceLoader, make_kineto_event
) -> None:
    op = KinetoOperator(make_kineto_event("meta", cat="Trace", ts=10, dur=5, tid=None))
    dev_data = trace_loader.construct_dev_data_structures([op], "edge.json")
    assert dev_data["kineto_thread_info"] == {}
    assert dev_data["kineto_external_id_to_kineto_op_map"] == {-1: op}


def test_load_raises_when_trace_events_key_is_missing(trace_loader: ChakraDeviceTraceLoader, tmp_path: Path) -> None:
    bad_trace = tmp_path / "missing_events.json"
    bad_trace.write_text(json.dumps({"schemaVersion": 1}))
    with pytest.raises(KeyError, match="traceEvents"):
        trace_loader.load(str(bad_trace))
