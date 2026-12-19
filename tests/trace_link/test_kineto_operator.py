import pytest
from chakra.src.trace_link.kineto_operator import KinetoOperator


@pytest.fixture
def sample_operator_data():
    return {
        "cat": "Kernel",
        "name": "cudaLaunchKernel",
        "ph": "X",
        "dur": 100,
        "ts": 1590000000,
        "tid": 1234,
        "args": {
            "External id": "123",
            "Ev Idx": "456",
            "stream": 7,
            "Record function id": 12,
            "correlation": 99,
            "Process Group Name": "dp_group",
            "wait_on_stream": 20,
            "wait_on_cuda_event_record_corr_id": 55,
        },
    }


def test_init_kineto_operator(sample_operator_data) -> None:
    operator = KinetoOperator(sample_operator_data)
    assert operator.category == "Kernel"
    assert operator.name == "cudaLaunchKernel"
    assert operator.phase == "X"
    assert operator.inclusive_dur == 100
    assert operator.exclusive_dur == 100
    assert operator.timestamp == 1590000000
    assert operator.external_id == 123
    assert operator.ev_idx == 456
    assert operator.tid == 1234
    assert operator.stream == 7
    assert operator.rf_id == 12
    assert operator.correlation == 99
    assert operator.pg_name == "dp_group"
    assert operator.wait_on_stream == 20
    assert operator.wait_on_event_record_correlation == 55
    assert operator.host_op is None
    assert operator.parent_host_op_id is None
    assert operator.inter_thread_dep is None
    assert operator.sync_dep == []
    assert operator.stream_wait_dep == []
    assert operator.et_id is None


def test_init_kineto_operator_defaults() -> None:
    operator = KinetoOperator({})
    assert operator.id is None
    assert operator.category == ""
    assert operator.name == ""
    assert operator.phase is None
    assert operator.inclusive_dur == 0
    assert operator.exclusive_dur == 0
    assert operator.timestamp == 0
    assert operator.external_id == -1
    assert operator.ev_idx == -1
    assert operator.tid == 0
    assert operator.stream is None
    assert operator.rf_id is None
    assert operator.correlation == -1
    assert operator.pg_name is None
    assert operator.wait_on_stream is None
    assert operator.wait_on_event_record_correlation is None


def test_repr_method(sample_operator_data) -> None:
    operator = KinetoOperator(sample_operator_data)
    operator.sync_dep.append(KinetoOperator({"id": 77}))
    expected_repr = (
        "KinetoOperator(id=None, category=Kernel, name=cudaLaunchKernel, phase=X, "
        "inclusive_dur=100, exclusive_dur=100, timestamp=1590000000, external_id=123, ev_idx=456, "
        "tid=1234, parent_host_op_id=None, inter_thread_dep=None, sync_dep=[77], stream=7, rf_id=12, "
        "correlation=99)"
    )
    assert repr(operator) == expected_repr


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("cpu_op", True),
        ("user_annotation", True),
        ("ProfilerStep", False),
        ("cuda_runtime", False),
        ("cuda_driver", False),
    ],
)
def test_is_cpu_op(category: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event("someOperation", cat=category))
    assert operator.is_cpu_op() is expected


@pytest.mark.parametrize(("name", "expected"), [("ProfilerStep#3", False), ("aten::add", True)])
def test_is_cpu_op_ignores_profiler_steps_by_name(name: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event(name, cat="cpu_op"))
    assert operator.is_cpu_op() is expected


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("cuda_runtime", True),
        ("kernel", False),
        ("cuda_driver", False),
        ("cpu_op", False),
    ],
)
def test_is_cuda_runtime_op(category: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event("someOperation", cat=category))
    assert operator.is_cuda_runtime_op() is expected


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("cuda_driver", True),
        ("kernel", False),
        ("cuda_runtime", False),
        ("cpu_op", False),
    ],
)
def test_is_cuda_driver_op(category: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event("someOperation", cat=category))
    assert operator.is_cuda_driver_op() is expected


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("ac2g", True),
        ("kernel", False),
        ("cuda_runtime", False),
        ("cpu_op", False),
    ],
)
def test_is_ac2g_op(category: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event("someOperation", cat=category))
    assert operator.is_ac2g_op() is expected


@pytest.mark.parametrize(
    ("category", "name", "expected"),
    [
        ("cuda_driver", "cuLaunchKernel", True),
        ("cuda_driver", "cuLaunchKernelEx", True),
        ("cuda_driver", "cudaLaunchKernel", True),
        ("cuda_driver", "cudaLaunchKernelExC", True),
        ("cuda_driver", "cudaLaunchCooperativeKernel", True),
        ("cuda_runtime", "cuLaunchKernel", True),
        ("cuda_runtime", "cuLaunchKernelEx", True),
        ("cuda_runtime", "cudaLaunchKernel", True),
        ("cuda_runtime", "cudaLaunchKernelExC", True),
        ("cuda_runtime", "cudaLaunchCooperativeKernel", True),
        ("cuda_runtime", "cudaMemcpy", True),
        ("cuda_runtime", "cudaMemcpyAsync", True),
        ("cuda_runtime", "cudaMemcpyFromSymbol", True),
        ("cuda_runtime", "cudaMemcpyToSymbol", True),
        ("cuda_runtime", "hipLaunchKernel", True),
        ("cuda_runtime", "hipExtLaunchKernel", True),
        ("cuda_runtime", "hipExtModuleLaunchKernel", True),
        ("cuda_runtime", "hipModuleLaunchKernel", True),
        ("cuda_runtime", "hipMemcpyWithStream", True),
        ("cuda_runtime", "hipMemcpyAsync", True),
        ("cuda_driver", "hipLaunchKernel", True),
        ("cuda_driver", "hipExtModuleLaunchKernel", True),
        ("cpu_op", "cudaLaunchKernel", False),
        ("cpu_op", "hipLaunchKernel", False),
        ("cuda_runtime", "someOtherOperation", False),
        ("some_other_category", "cudaLaunchKernel", False),
    ],
)
def test_is_kernel_launch_op(category: str, name: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event(name, cat=category))
    assert operator.is_kernel_launch_op() is expected


@pytest.mark.parametrize(
    ("category", "expected"),
    [
        ("kernel", True),
        ("gpu_memcpy", True),
        ("cuda_runtime", False),
        ("cpu_op", False),
    ],
)
def test_is_gpu_op(category: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event("someOperation", cat=category))
    assert operator.is_gpu_op() is expected


@pytest.mark.parametrize(
    ("category", "name", "expected"),
    [
        ("cuda_sync", "Stream Wait Event", True),
        ("cuda_sync", "Event Sync", False),
        ("cuda_runtime", "Stream Wait Event", False),
        ("kernel", "Stream Wait Event", False),
    ],
)
def test_is_stream_wait_event(category: str, name: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event(name, cat=category))
    assert operator.is_stream_wait_event() is expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ncclDevKernel_AllReduce_Sum_f32_RING_LL", True),
        ("ncclDevKernel_SendRecv(ncclDevComm*, unsigned long, ncclWork*)", True),
        ("ncclDevKernel_AllGather_RING_LL", True),
        ("ncclKernel_AllReduce", False),
        ("ampere_sgemm_128x64_nn", False),
    ],
)
def test_is_inter_gpu_comms_op(name: str, expected: bool, make_kineto_event) -> None:
    operator = KinetoOperator(make_kineto_event(name, cat="kernel"))
    assert operator.is_inter_gpu_comms_op() is expected
