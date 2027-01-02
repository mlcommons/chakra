"""
The time a CPU operator spends blocked in a CUDA call becomes a dependency on the GPU operator it waited for.

Each test builds a small Kineto trace and loads it the way chakra_trace_link does. Times are in microseconds.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

import pytest
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.host_trace.trace import HostTrace
from chakra.src.trace_link.chakra_device_trace_loader import ChakraDeviceTraceLoader
from chakra.src.trace_link.kineto_operator import KinetoOperator
from chakra.src.trace_link.trace_linker import TraceLinker

THREAD = 11
STREAM = 7


def cpu_op(name: str, ts: float, dur: float, rf_id: Optional[int], tid: int = THREAD) -> Dict[str, Any]:
    """Return a CPU operator event. Its external ID is its record function ID, as in the tests' host traces."""
    args = {} if rf_id is None else {"Record function id": rf_id, "External id": rf_id}
    return {"cat": "cpu_op", "name": name, "ph": "X", "ts": ts, "dur": dur, "tid": tid, "args": args}


def cuda_call(name: str, ts: float, dur: float, launcher: int = 0, tid: int = THREAD) -> Dict[str, Any]:
    """Return a CUDA runtime call event. `launcher` is the external ID of the CPU operator that makes the call."""
    args = {"correlation": int(ts), "External id": launcher}
    return {"cat": "cuda_runtime", "name": name, "ph": "X", "ts": ts, "dur": dur, "tid": tid, "args": args}


def gpu_op(
    name: str, ts: float, dur: float, launch_ts: int = 0, launcher: int = 0, cat: str = "kernel", stream: int = STREAM
) -> Dict[str, Any]:
    """Return a GPU operator event, launched by the CUDA call that starts at `launch_ts` in operator `launcher`."""
    args = {"stream": stream, "correlation": launch_ts, "External id": launcher}
    return {"cat": cat, "name": name, "ph": "X", "ts": ts, "dur": dur, "tid": stream, "args": args}


def item_trace(
    sync_call: str = "cudaStreamSynchronize", sync_dur: float = 800, ids: Tuple[int, int, int] = (1, 2, 3)
) -> List[Dict[str, Any]]:
    """
    Return the events of `y.item()` followed by an add, as Kineto records them.

    aten::item (1000-1900) calls aten::_local_scalar_dense (1010-1890), which starts the copy to the host and then
    synchronizes from 1040 on. The GPU finishes a kernel queued earlier at 1730 and the copy at 1835. The thread's
    next operator, aten::add, starts at 2000. `ids` are the record function IDs of the three CPU operators.
    """
    item, scalar, add = ids
    return [
        cpu_op("aten::item", 1000, 900, rf_id=item),
        cpu_op("aten::_local_scalar_dense", 1010, 880, rf_id=scalar),
        cuda_call("cudaMemcpyAsync", 1020, 10, launcher=scalar),
        cuda_call(sync_call, 1040, sync_dur, launcher=scalar),
        gpu_op("gemm", 1030, 700),
        gpu_op("Memcpy DtoH (Device -> Pageable)", 1735, 100, launch_ts=1020, launcher=scalar, cat="gpu_memcpy"),
        cpu_op("aten::add", 2000, 50, rf_id=add),
    ]


def blocking_copy_trace() -> List[Dict[str, Any]]:
    """
    Return the events of `y.cpu()` into pageable memory followed by an add, as Kineto records them.

    aten::copy_ (1010-1890) makes one copy call from 1040 to 1840, which returns only when its copy has run. The GPU
    finishes a kernel queued earlier at 1730 and the copy at 1835. A kernel on another stream finishes at 1838.
    """
    return [
        cpu_op("aten::copy_", 1010, 880, rf_id=2),
        cuda_call("cudaMemcpyAsync", 1040, 800),
        gpu_op("gemm", 1030, 700),
        gpu_op("Memcpy DtoH (Device -> Pageable)", 1735, 100, launch_ts=1040, cat="gpu_memcpy"),
        gpu_op("other_stream", 1800, 38, stream=STREAM + 1),
        cpu_op("aten::add", 2000, 50, rf_id=3),
    ]


def load(events: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, KinetoOperator]]:
    """Load the events as chakra_trace_link does. Return the loader's data and the CPU and GPU operators by name."""
    loader = ChakraDeviceTraceLoader()
    ops = sorted((KinetoOperator(event) for event in events), key=lambda op: op.timestamp)
    dev_data = loader.construct_dev_data_structures(ops, "device.json")
    loader.calculate_exclusive_dur(dev_data["kineto_tid_cpu_ops_map"])
    named = [op for op in ops if op.is_cpu_op() or op.is_gpu_op()]
    by_name = {op.name: op for op in named}
    assert len(by_name) == len(named), "the tests look operators up by name, so names must be unique"
    return dev_data, by_name


def run(dev_data: Dict[str, Any], host_rf_ids: Optional[Set[int]] = None) -> None:
    """Run enforce_blocking_call_dep. By default the host trace has every CPU operator with a record function ID."""
    if host_rf_ids is None:
        host_rf_ids = {op.rf_id for op in dev_data["kineto_cpu_ops"] if op.rf_id is not None}
    TraceLinker().enforce_blocking_call_dep(dev_data["kineto_tid_ops_map"], dev_data["kineto_gpu_ops"], host_rf_ids)


def enforce(events: List[Dict[str, Any]]) -> Dict[str, KinetoOperator]:
    """Load the events, run enforce_blocking_call_dep on them, and return the CPU and GPU operators by name."""
    dev_data, ops = load(events)
    run(dev_data)
    return ops


def sync_deps(ops: Dict[str, KinetoOperator]) -> Dict[str, List[str]]:
    """Return, for each GPU operator with dependents, the names of the CPU operators that wait for it."""
    return {name: [dep.name for dep in op.sync_dep] for name, op in ops.items() if op.sync_dep}


def test_blocked_time_becomes_a_dependency_on_the_gpu_op_the_call_waited_for(caplog) -> None:
    with caplog.at_level("INFO"):
        ops = enforce(item_trace())

    # The call waited from 1040 until the copy finished at 1835: 795 us of the 880 us were not host work.
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 85
    assert ops["aten::_local_scalar_dense"].inclusive_dur == 880
    # Only the operator that made the call changes: its caller keeps its own 20 us.
    assert ops["aten::item"].exclusive_dur == 20
    # The copy finished last during the call, so the thread's next operator waits for it, not for the kernel.
    assert sync_deps(ops) == {"Memcpy DtoH (Device -> Pageable)": ["aten::add"]}
    assert "Blocking CUDA calls: 1 turned into dependencies (795 us)." in caplog.text


def test_a_blocking_copy_waited_for_the_copy_it_launched() -> None:
    ops = enforce(blocking_copy_trace())
    # The copy finished at 1835. The kernel on the other stream finished later, at 1838, but the call did not wait
    # for it.
    assert ops["aten::copy_"].exclusive_dur == 85
    assert sync_deps(ops) == {"Memcpy DtoH (Device -> Pageable)": ["aten::add"]}


def test_a_copy_call_whose_copy_ran_after_it_returned_is_left_as_it_is() -> None:
    # A copy into pinned memory does not block. This call took long for another reason.
    events = blocking_copy_trace()
    events[3] = gpu_op("Memcpy DtoH (Device -> Pinned)", 1900, 10, launch_ts=1040, cat="gpu_memcpy")
    ops = enforce(events)
    assert ops["aten::copy_"].exclusive_dur == 880
    assert sync_deps(ops) == {}


def test_operators_without_correlation_ids_are_not_taken_for_a_call_and_its_copy() -> None:
    events = [
        cpu_op("aten::mul", 1010, 880, rf_id=2),
        cuda_call("cudaStreamSynchronize", 1040, 800),
        gpu_op("first", 1030, 700),
        gpu_op("before_the_call", 900, 100),
        cpu_op("aten::add", 2000, 50, rf_id=3),
    ]
    for event in events:
        event["args"].pop("correlation", None)
    ops = enforce(events)
    assert sync_deps(ops) == {"first": ["aten::add"]}


def test_a_long_call_that_does_not_wait_for_gpu_work_is_left_as_it_is() -> None:
    ops = enforce(item_trace(sync_call="cudaLaunchKernel"))
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 880
    assert sync_deps(ops) == {}


def test_a_short_wait_becomes_a_dependency_too() -> None:
    # `y.item()` on an idle GPU: the copy runs at once, and the synchronize (1033-1041) waits 3 us for it.
    events = [
        cpu_op("aten::_local_scalar_dense", 1010, 50, rf_id=2),
        cuda_call("cudaMemcpyAsync", 1020, 10),
        cuda_call("cudaStreamSynchronize", 1033, 8),
        gpu_op("Memcpy DtoH (Device -> Pageable)", 1032, 4, launch_ts=1020, cat="gpu_memcpy"),
        cpu_op("aten::add", 1100, 50, rf_id=3),
    ]
    ops = enforce(events)
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 50 - 3
    assert sync_deps(ops) == {"Memcpy DtoH (Device -> Pageable)": ["aten::add"]}


@pytest.mark.parametrize(
    ("gpu_ts", "gpu_dur"), [(900, 140), (1700, 200)], ids=["finished_as_the_call_started", "still_running_at_return"]
)
def test_a_call_during_which_no_gpu_op_finished_is_left_as_it_is(gpu_ts: float, gpu_dur: float, caplog) -> None:
    # The call lasts from 1040 to 1840.
    events = item_trace()
    events[4:6] = [gpu_op("gemm", gpu_ts, gpu_dur)]
    with caplog.at_level("INFO"):
        ops = enforce(events)
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 880
    assert sync_deps(ops) == {}
    assert "Blocking CUDA calls" not in caplog.text


def test_each_call_takes_the_time_from_the_cpu_op_that_made_it() -> None:
    events = [
        # A call in a top-level operator, waiting until 1400.
        cpu_op("first", 1000, 500, rf_id=1),
        cuda_call("cudaStreamSynchronize", 1010, 400),
        gpu_op("kernel_1", 1005, 395),
        # torch.cuda.synchronize() from Python: the call is in no CPU operator. It waits until 1890.
        cuda_call("cudaDeviceSynchronize", 1600, 300),
        gpu_op("kernel_2", 1590, 300),
        # A call in a nested operator, waiting until 2690.
        cpu_op("outer", 2000, 1000, rf_id=2),
        cpu_op("inner", 2100, 700, rf_id=3),
        cuda_call("cudaStreamSynchronize", 2200, 500),
        gpu_op("kernel_3", 2150, 540),
        cpu_op("last", 3100, 50, rf_id=4),
    ]
    ops = enforce(events)
    durations = {name: op.exclusive_dur for name, op in ops.items() if op.is_cpu_op()}
    assert durations == {"first": 500 - 390, "outer": 300, "inner": 700 - 490, "last": 50}
    assert sync_deps(ops) == {"kernel_1": ["outer"], "kernel_2": ["outer"], "kernel_3": ["last"]}


def test_a_call_at_the_end_of_the_thread_removes_the_time_without_a_dependency() -> None:
    ops = enforce(item_trace()[:-1])
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 85
    assert sync_deps(ops) == {}


def test_the_dependency_goes_to_the_next_cpu_op_of_the_thread_that_the_host_trace_has() -> None:
    events = item_trace()
    events += [
        cpu_op("other_thread", 1900, 10, rf_id=7, tid=THREAD + 1),
        cpu_op("not_in_the_host_trace", 1950, 10, rf_id=8),
    ]
    dev_data, ops = load(events)
    run(dev_data, host_rf_ids={1, 2, 3, 7})
    assert sync_deps(ops) == {"Memcpy DtoH (Device -> Pageable)": ["aten::add"]}


def test_the_time_comes_out_of_the_cpu_op_of_the_calling_thread() -> None:
    # An operator of another thread spans the call too. It did not make the call.
    events = [*item_trace(), cpu_op("other_thread", 1030, 850, rf_id=7, tid=THREAD + 1)]
    ops = enforce(events)
    assert ops["other_thread"].exclusive_dur == 850
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 85


def test_two_blocking_calls_in_one_cpu_op_both_move() -> None:
    # A blocking copy (1040-1300) that waits for its copy, then a synchronize (1310-1840) that waits for a kernel.
    events = [
        cpu_op("aten::_local_scalar_dense", 1010, 880, rf_id=2),
        cuda_call("cudaMemcpyAsync", 1040, 260),
        cuda_call("cudaStreamSynchronize", 1310, 530),
        gpu_op("copy", 1200, 90, launch_ts=1040, cat="gpu_memcpy"),
        gpu_op("kernel", 1300, 500),
        cpu_op("aten::add", 2000, 50, rf_id=3),
    ]
    ops = enforce(events)
    # 1040 to 1290 and 1310 to 1800 were waits.
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 880 - 250 - 490
    assert sync_deps(ops) == {"copy": ["aten::add"], "kernel": ["aten::add"]}


def test_an_existing_dependency_is_not_added_again() -> None:
    dev_data, ops = load(item_trace())
    # The critical path analysis already found this dependency, from a CUDA sync event.
    ops["Memcpy DtoH (Device -> Pageable)"].sync_dep.append(ops["aten::add"])
    run(dev_data)
    assert sync_deps(ops) == {"Memcpy DtoH (Device -> Pageable)": ["aten::add"]}


def test_the_exclusive_duration_does_not_go_below_zero() -> None:
    dev_data, ops = load(item_trace())
    # Less than the 795 us wait. Well-nested operators cannot give this; overlapping ones could.
    ops["aten::_local_scalar_dense"].exclusive_dur = 700
    run(dev_data)
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 0


def test_times_with_nanosecond_fractions_give_a_duration_with_nanosecond_fractions() -> None:
    # Timestamps of a real trace: the difference of two such floats has noise far below a nanosecond.
    base = 2835153634000.0
    events = [
        cpu_op("aten::_local_scalar_dense", base + 700.118, 314.669, rf_id=2),
        cuda_call("cudaStreamSynchronize", base + 742.251, 124.885),
        gpu_op("Memcpy DtoH (Device -> Pinned)", base + 864.015, 2.368, cat="gpu_memcpy"),
    ]
    ops = enforce(events)
    assert ops["aten::_local_scalar_dense"].exclusive_dur == 190.537


def test_linked_trace_has_the_shorter_duration_and_the_sync_dependency(make_trace_data, make_node) -> None:
    """Through link_traces: the host node loses the wait, and the next host node depends on the GPU node."""
    # conftest's nodes have rf_id equal to their id. The ids have gaps, so the linker gives every node a new one.
    host = HostTrace(
        make_trace_data(
            [
                make_node(1, PROCESS_ANNOTATION, 1),
                make_node(2, THREAD_ANNOTATION, 1),
                make_node(30, "aten::item", 2),
                make_node(40, "aten::_local_scalar_dense", 30),
                make_node(50, "aten::add", 2),
            ]
        )
    )
    events = item_trace(ids=(30, 40, 50))
    del events[4]  # The kernel queued earlier has no launching call in this trace.
    dev_data, _ = load(events)
    linker = TraceLinker()
    host_ops = linker.collect_host_ops(host)
    run(dev_data, host_rf_ids={op.rf_id for op in host_ops if op.rf_id is not None})
    sorted_cpu_ops = sorted(dev_data["kineto_cpu_ops"], key=lambda op: op.timestamp)

    linked = linker.link_traces(
        host.raw,
        host_ops,
        dev_data["kineto_cpu_ops"],
        sorted_cpu_ops,
        [op.timestamp for op in sorted_cpu_ops],
        dev_data["kineto_correlation_cuda_runtime_map"],
        dev_data["kineto_rf_id_to_kineto_op_map"],
        dev_data["kineto_gpu_ops"],
        dev_data["kineto_thread_info"],
        dev_data["kineto_process_start_time"],
        dev_data["kineto_process_end_time"],
        dev_data["kineto_external_id_to_kineto_op_map"],
    )

    nodes = {node["name"]: node for node in linked["nodes"]}
    copy = nodes["Memcpy DtoH (Device -> Pageable)"]
    assert nodes["aten::_local_scalar_dense"]["exclusive_dur"] == 85
    assert nodes["aten::_local_scalar_dense"]["inclusive_dur"] == 880
    assert copy["ctrl_deps"] == nodes["aten::_local_scalar_dense"]["id"]
    assert nodes["aten::add"]["id"] != 50
    assert nodes["aten::add"]["sync_dep"] == [copy["id"]]
    assert [name for name, node in nodes.items() if "sync_dep" in node] == ["aten::add"]
