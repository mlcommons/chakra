import logging
from unittest.mock import MagicMock, patch

import pytest
from chakra.src.host_trace.errors import HostTraceError
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION
from chakra.src.host_trace.node import HostNode
from chakra.src.host_trace.reader import GZIP_MAGIC, read_trace_json
from chakra.src.host_trace.trace import HostTrace
from chakra.src.trace_link.kineto_operator import KinetoOperator
from chakra.src.trace_link.trace_linker import TraceLinker
from chakra.src.trace_link.unique_id_assigner import UniqueIdAssigner
from hta.analyzers.critical_path_analysis import CPEdgeType, CPGraph


@pytest.fixture
def trace_linker():
    return TraceLinker()


def test_initialization(trace_linker):
    assert isinstance(trace_linker.id_assigner, UniqueIdAssigner)


@patch("chakra.src.trace_link.trace_linker.TraceLinker.construct_et_plus_data")
@patch("chakra.src.trace_link.trace_linker.TraceLinker.add_thread_and_process_annotations")
@patch("chakra.src.trace_link.trace_linker.TraceLinker.map_host_to_device_ops")
def test_link_traces(mock_map_ops, mock_add_annotations, mock_construct_et_plus, trace_linker):
    mock_add_annotations.return_value = ([], [], [])
    mock_map_ops.return_value = ({}, {}, {}, {}, {})
    mock_construct_et_plus.return_value = {}

    host_ops = [MagicMock(spec=HostNode)]
    kineto_cpu_ops = [MagicMock(spec=KinetoOperator)]
    sorted_kineto_cpu_ops = [MagicMock(spec=KinetoOperator)]
    sorted_kineto_cpu_op_ts = [100]
    kineto_correlation_cuda_runtime_map = {1: MagicMock(spec=KinetoOperator)}
    kineto_rf_id_to_kineto_op_map = {1: MagicMock(spec=KinetoOperator)}
    kineto_gpu_ops = [MagicMock(spec=KinetoOperator)]
    kineto_thread_info = {1: (100, 200)}
    kineto_process_start_time = 50
    kineto_process_end_time = 300
    kineto_external_id_to_kineto_op_map = {1: MagicMock(spec=KinetoOperator)}

    trace_linker.link_traces(
        {"nodes": []},
        host_ops,
        kineto_cpu_ops,
        sorted_kineto_cpu_ops,
        sorted_kineto_cpu_op_ts,
        kineto_correlation_cuda_runtime_map,
        kineto_rf_id_to_kineto_op_map,
        kineto_gpu_ops,
        kineto_thread_info,
        kineto_process_start_time,
        kineto_process_end_time,
        kineto_external_id_to_kineto_op_map,
    )

    mock_add_annotations.assert_called_once()
    mock_map_ops.assert_called_once()
    mock_construct_et_plus.assert_called_once()


@patch("chakra.src.trace_link.trace_linker.TraceLinker.find_last_cpu_node_before_timestamp")
def test_process_thread_inter_thread_order(mock_find_last, trace_linker):
    mock_op1 = MagicMock(spec=KinetoOperator)
    mock_op1.timestamp = 100
    mock_op1.inclusive_dur = 50
    mock_op1.tid = 1
    mock_op1.name = "op1"
    mock_op1.rf_id = 1

    mock_op2 = MagicMock(spec=KinetoOperator)
    mock_op2.timestamp = 200
    mock_op2.inclusive_dur = 50
    mock_op2.tid = 1
    mock_op2.name = "op2"
    mock_op2.rf_id = 2

    ops_by_tid = {1: [mock_op1, mock_op2]}
    trace_linker.process_thread_inter_thread_order(1, [mock_op1, mock_op2], ops_by_tid, 1000)

    mock_find_last.assert_called()


@patch("concurrent.futures.Future.result")
def test_enforce_inter_thread_order_exception(mock_future_result, trace_linker):
    mock_future_result.side_effect = Exception("Test Exception")
    kineto_tid_cpu_ops_map = {1: [MagicMock(spec=KinetoOperator)]}

    with (
        patch("chakra.src.trace_link.trace_linker.TraceLinker.process_thread_inter_thread_order"),
        pytest.raises(Exception, match="Test Exception"),
    ):
        trace_linker.enforce_inter_thread_order(kineto_tid_cpu_ops_map)


@pytest.mark.parametrize(
    ("trace_events", "critical_path_edges", "expected_result"),
    [
        (
            {0: {"args": {"External id": 1}, "name": "event_0"}, 1: {"args": {"External id": 2}, "name": "event_1"}},
            [(0, 1)],
            {2: [1]},
        ),
        (
            {
                0: {"args": {"External id": 1}, "name": "event_0"},
                1: {"args": {"External id": 2}, "name": "event_1"},
                2: {"args": {"External id": 3}, "name": "event_2"},
            },
            [(0, 2), (1, 2)],
            {3: [1, 2]},
        ),
        (
            {
                0: {"args": {"External id": 1}, "name": "event_0"},
                1: {"args": {"External id": 2}, "name": "event_1"},
                2: {"args": {}, "name": "event_2"},
            },
            [(0, 1), (1, 2)],
            {2: [1]},
        ),
    ],
)
@patch("hta.trace_analysis.TraceAnalysis.critical_path_analysis")
@patch("hta.trace_analysis.Trace")
def test_load_sync_dependencies_success(
    mock_trace, mock_critical_path_analysis, trace_linker, trace_events, critical_path_edges, expected_result
):
    # Mock the Trace instance and its methods
    mock_trace_instance = mock_trace.return_value
    mock_trace_instance.is_parsed = True
    mock_trace_instance.get_raw_trace_for_one_rank.return_value = {"traceEvents": trace_events}
    mock_cp_graph = MagicMock(spec=CPGraph)
    mock_cp_graph.critical_path_edges_set = [MagicMock(type=CPEdgeType.SYNC_DEPENDENCY) for _ in critical_path_edges]
    mock_cp_graph.get_events_for_edge.side_effect = critical_path_edges
    mock_critical_path_analysis.return_value = (mock_cp_graph, True)

    # Call the method
    result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)

    # Assert the expected result
    assert result == expected_result


@patch("hta.trace_analysis.TraceAnalysis.critical_path_analysis")
@patch("hta.trace_analysis.Trace")
def test_load_sync_dependencies_failure(mock_trace, mock_critical_path_analysis, trace_linker):
    # Mock the Trace instance and its methods to return failure
    mock_trace_instance = mock_trace.return_value
    mock_trace_instance.is_parsed = True
    mock_cp_graph = MagicMock(spec=CPGraph)
    mock_cp_graph.critical_path_edges_set = []
    mock_critical_path_analysis.return_value = (mock_cp_graph, False)

    # Call the method
    result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)

    # Assert the expected result
    assert result == {}


@patch("hta.trace_analysis.TraceAnalysis.critical_path_analysis")
@patch("hta.trace_analysis.Trace")
def test_load_sync_dependencies_without_annotation(mock_trace, mock_critical_path_analysis, trace_linker, caplog):
    # HTA returns None, not a (graph, success) pair, when the trace has no event for the annotation.
    mock_trace.return_value.is_parsed = True
    mock_critical_path_analysis.return_value = None

    with caplog.at_level(logging.WARNING):
        result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)

    assert result == {}
    assert "ProfilerStep" in caplog.text


@patch("hta.trace_analysis.TraceAnalysis.critical_path_analysis")
@patch("hta.trace_analysis.Trace")
def test_load_sync_dependencies_missing_external_id(mock_trace, mock_critical_path_analysis, trace_linker):
    # Mock the Trace instance and its methods
    mock_trace_instance = mock_trace.return_value
    mock_trace_instance.is_parsed = True
    mock_trace_instance.get_raw_trace_for_one_rank.return_value = {
        "traceEvents": {0: {"args": {"External id": 1}}, 1: {"args": {}}}
    }
    mock_cp_graph = MagicMock(spec=CPGraph)
    mock_cp_graph.critical_path_edges_set = [MagicMock(type=CPEdgeType.SYNC_DEPENDENCY)]
    mock_cp_graph.get_events_for_edge.return_value = (0, 1)
    mock_critical_path_analysis.return_value = (mock_cp_graph, True)

    # Call the method
    result = trace_linker.load_sync_dependencies(0, "kineto_file.json", "ProfilerStep", 0)

    # Assert the expected result
    assert result == {}


@pytest.mark.parametrize(
    ("sync_deps", "current_tid", "ops_by_tid", "expected_sync_deps"),
    [
        (
            {1: [10, 20], 2: [30, 40]},
            1,
            {
                1: [KinetoOperator({"external_id": 1}), KinetoOperator({"external_id": 2})],
                2: [KinetoOperator({"external_id": 3})],
            },
            {1: [10, 20], 2: [30, 40]},
        ),
        (
            {1: [10], 2: [20, 30], 3: [40]},
            2,
            {
                1: [KinetoOperator({"external_id": 1})],
                2: [KinetoOperator({"external_id": 2}), KinetoOperator({"external_id": 3})],
            },
            {2: [20, 30], 3: [40]},
        ),
        (
            {},
            1,
            {
                1: [KinetoOperator({"external_id": 1}), KinetoOperator({"external_id": 2})],
            },
            {},
        ),
    ],
)
def test_process_thread_sync_dep(sync_deps, current_tid, ops_by_tid, expected_sync_deps, trace_linker):
    trace_linker.process_thread_sync_dep({}, ops_by_tid, [], current_tid, ops_by_tid[current_tid], sync_deps)

    for op in ops_by_tid.get(current_tid, []):
        assert op.sync_dep == expected_sync_deps.get(op.external_id, [])


@pytest.mark.parametrize(
    ("op", "sorted_kineto_cpu_ops", "sorted_kineto_cpu_op_ts", "expected_result"),
    [
        # Case 1: One operator after the given timestamp
        (
            MagicMock(spec=KinetoOperator, timestamp=100),
            [MagicMock(spec=KinetoOperator, timestamp=50), MagicMock(spec=KinetoOperator, timestamp=150)],
            [50, 150],
            1,  # index of the expected result in sorted_kineto_cpu_ops
        ),
        # Case 2: Multiple operators after the given timestamp
        (
            MagicMock(spec=KinetoOperator, timestamp=100),
            [
                MagicMock(spec=KinetoOperator, timestamp=50),
                MagicMock(spec=KinetoOperator, timestamp=150),
                MagicMock(spec=KinetoOperator, timestamp=200),
            ],
            [50, 150, 200],
            1,  # index of the expected result in sorted_kineto_cpu_ops
        ),
        # Case 3: No operators after the given timestamp
        (
            MagicMock(spec=KinetoOperator, timestamp=100),
            [MagicMock(spec=KinetoOperator, timestamp=50), MagicMock(spec=KinetoOperator, timestamp=75)],
            [50, 75],
            None,  # No result expected
        ),
        # Case 4: Operator with exact timestamp
        (
            MagicMock(spec=KinetoOperator, timestamp=100),
            [
                MagicMock(spec=KinetoOperator, timestamp=50),
                MagicMock(spec=KinetoOperator, timestamp=100),
                MagicMock(spec=KinetoOperator, timestamp=150),
            ],
            [50, 100, 150],
            2,  # index of the expected result in sorted_kineto_cpu_ops
        ),
        # Case 5: Empty list of operators
        (
            MagicMock(spec=KinetoOperator, timestamp=100),
            [],
            [],
            None,  # No result expected
        ),
    ],
)
def test_find_closest_start_kineto_op(
    op, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts, expected_result, trace_linker
):
    result = trace_linker.find_closest_start_kineto_op(op, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts)
    if expected_result is not None:
        assert result == sorted_kineto_cpu_ops[expected_result]
    else:
        assert result is None


@pytest.mark.parametrize(
    ("ops_by_tid", "exclude_tid", "timestamp", "expected_result"),
    [
        (
            {
                1: [MagicMock(spec=KinetoOperator, timestamp=100, category="cpu_op", rf_id=1)],
                2: [
                    MagicMock(spec=KinetoOperator, timestamp=150, category="cpu_op", rf_id=2),
                    MagicMock(spec=KinetoOperator, timestamp=200, category="cpu_op", rf_id=3),
                ],
            },
            1,
            175,
            2,
        ),
        (
            {
                1: [MagicMock(spec=KinetoOperator, timestamp=100, category="cpu_op", rf_id=1)],
                2: [
                    MagicMock(spec=KinetoOperator, timestamp=150, category="cpu_op", rf_id=2),
                    MagicMock(spec=KinetoOperator, timestamp=200, category="cpu_op", rf_id=3),
                ],
            },
            2,
            125,
            1,
        ),
        (
            {
                1: [MagicMock(spec=KinetoOperator, timestamp=100, category="cpu_op", rf_id=1)],
                2: [
                    MagicMock(spec=KinetoOperator, timestamp=150, category="cpu_op", rf_id=2),
                    MagicMock(spec=KinetoOperator, timestamp=200, category="cpu_op", rf_id=3),
                ],
            },
            2,
            50,
            None,
        ),
        (
            {
                1: [MagicMock(spec=KinetoOperator, timestamp=100, category="cpu_op", rf_id=1)],
                2: [
                    MagicMock(spec=KinetoOperator, timestamp=150, category="cpu_op", rf_id=2),
                    MagicMock(spec=KinetoOperator, timestamp=200, category="cpu_op", rf_id=3),
                ],
            },
            1,
            50,
            None,
        ),
    ],
)
def test_find_last_cpu_node_before_timestamp(ops_by_tid, exclude_tid, timestamp, expected_result, trace_linker):
    result = trace_linker.find_last_cpu_node_before_timestamp(ops_by_tid, exclude_tid, timestamp)
    assert result == expected_result


def test_add_thread_and_process_annotations(trace_linker):
    kineto_cpu_ops = []
    sorted_kineto_cpu_ops = []
    sorted_kineto_cpu_op_ts = []
    kineto_thread_info = {1: (100, 200), 2: (150, 250)}
    kineto_process_start_time = 50
    kineto_process_end_time = 300

    kineto_cpu_ops, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts = trace_linker.add_thread_and_process_annotations(
        kineto_cpu_ops,
        sorted_kineto_cpu_ops,
        sorted_kineto_cpu_op_ts,
        kineto_thread_info,
        kineto_process_start_time,
        kineto_process_end_time,
    )

    assert len(kineto_cpu_ops) == 3
    assert kineto_cpu_ops[0].name == PROCESS_ANNOTATION
    assert kineto_cpu_ops[1].name == THREAD_ANNOTATION
    assert kineto_cpu_ops[2].name == THREAD_ANNOTATION

    assert len(sorted_kineto_cpu_ops) == 3
    assert sorted_kineto_cpu_ops[0].timestamp == kineto_cpu_ops[0].timestamp
    assert sorted_kineto_cpu_ops[1].timestamp == kineto_cpu_ops[1].timestamp
    assert sorted_kineto_cpu_ops[2].timestamp == kineto_cpu_ops[2].timestamp

    assert len(sorted_kineto_cpu_op_ts) == 3
    assert sorted_kineto_cpu_op_ts[0] == kineto_cpu_ops[0].timestamp
    assert sorted_kineto_cpu_op_ts[1] == kineto_cpu_ops[1].timestamp
    assert sorted_kineto_cpu_op_ts[2] == kineto_cpu_ops[2].timestamp


def test_group_gpu_ops_by_cpu_launchers(trace_linker):
    kineto_gpu_op1 = MagicMock(spec=KinetoOperator)
    kineto_gpu_op1.correlation = 123
    kineto_gpu_op1.name = "gpu_op1"
    kineto_gpu_op1.timestamp = 150
    kineto_gpu_op1.tid = 1

    kineto_gpu_op2 = MagicMock(spec=KinetoOperator)
    kineto_gpu_op2.correlation = 456
    kineto_gpu_op2.name = "gpu_op2"
    kineto_gpu_op2.timestamp = 250
    kineto_gpu_op2.tid = 2

    kineto_runtime_op1 = MagicMock(spec=KinetoOperator)
    kineto_runtime_op1.external_id = "cpu_op1"
    kineto_runtime_op1.timestamp = 100
    kineto_runtime_op1.tid = 1
    kineto_runtime_op1.name = "runtime_op1"
    kineto_runtime_op1.correlation = 123

    kineto_runtime_op2 = MagicMock(spec=KinetoOperator)
    kineto_runtime_op2.external_id = "cpu_op2"
    kineto_runtime_op2.timestamp = 200
    kineto_runtime_op2.tid = 2
    kineto_runtime_op2.name = "runtime_op2"
    kineto_runtime_op2.correlation = 456

    kineto_correlation_cuda_runtime_map = {123: kineto_runtime_op1, 456: kineto_runtime_op2}
    sorted_kineto_cpu_ops = [kineto_runtime_op1, kineto_runtime_op2]
    sorted_kineto_cpu_op_ts = [kineto_runtime_op1.timestamp, kineto_runtime_op2.timestamp]

    with patch.object(trace_linker, "find_parent_cpu_op", side_effect=[kineto_runtime_op1, kineto_runtime_op2]):
        result = trace_linker.group_gpu_ops_by_cpu_launchers(
            [kineto_gpu_op1, kineto_gpu_op2],
            kineto_correlation_cuda_runtime_map,
            sorted_kineto_cpu_ops,
            sorted_kineto_cpu_op_ts,
        )

    assert result == {"cpu_op1": [kineto_gpu_op1], "cpu_op2": [kineto_gpu_op2]}


@patch("chakra.src.trace_link.trace_linker.TraceLinker.find_closest_op")
def test_find_parent_cpu_op(mock_find_closest_op, trace_linker):
    kineto_gpu_op = MagicMock(spec=KinetoOperator)
    kineto_gpu_op.correlation = 123
    kineto_gpu_op.name = "gpu_op"

    kineto_runtime_op = MagicMock(spec=KinetoOperator)
    kineto_runtime_op.timestamp = 100
    kineto_runtime_op.tid = 1
    kineto_runtime_op.name = "runtime_op"

    kineto_correlation_cuda_runtime_map = {123: kineto_runtime_op}

    mock_find_closest_op.return_value = kineto_runtime_op

    sorted_kineto_cpu_ops = [MagicMock(spec=KinetoOperator)]
    sorted_kineto_cpu_op_ts = [100]

    result = trace_linker.find_parent_cpu_op(
        kineto_gpu_op, kineto_correlation_cuda_runtime_map, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts
    )

    assert result == kineto_runtime_op
    mock_find_closest_op.assert_called_once_with(
        kineto_gpu_op, sorted_kineto_cpu_ops, sorted_kineto_cpu_op_ts, kineto_runtime_op.timestamp
    )


@pytest.mark.parametrize(
    (
        "host_op",
        "kineto_op",
        "expected_linked_gpu_ops",
        "expected_inclusive_dur",
        "expected_exclusive_dur",
        "expected_timestamp",
        "expected_inter_thread_dep",
    ),
    [
        (
            MagicMock(spec=HostNode, id=1),
            MagicMock(
                spec=KinetoOperator,
                external_id="1",
                inclusive_dur=100,
                exclusive_dur=50,
                timestamp=123456,
                host_op=None,
            ),
            [MagicMock(spec=KinetoOperator)],
            100,
            50,
            123456,
            None,
        ),
        (
            MagicMock(spec=HostNode, id=2),
            MagicMock(
                spec=KinetoOperator,
                external_id="2",
                inclusive_dur=200,
                exclusive_dur=150,
                timestamp=223456,
                host_op=None,
            ),
            [MagicMock(spec=KinetoOperator), MagicMock(spec=KinetoOperator)],
            200,
            150,
            223456,
            42,
        ),
    ],
)
@patch.object(TraceLinker, "get_inter_thread_dep")
@patch.object(TraceLinker, "link_gpu_ops")
def test_link_ops(
    mock_link_gpu_ops,
    mock_get_inter_thread_dep,
    trace_linker,
    host_op,
    kineto_op,
    expected_linked_gpu_ops,
    expected_inclusive_dur,
    expected_exclusive_dur,
    expected_timestamp,
    expected_inter_thread_dep,
):
    mock_get_inter_thread_dep.return_value = expected_inter_thread_dep

    cpu_external_id_to_gpu_ops_map = {kineto_op.external_id: expected_linked_gpu_ops}
    kineto_rf_id_to_kineto_op_map = {1: MagicMock(spec=KinetoOperator, host_op=MagicMock(id=42))}
    kineto_external_id_to_kineto_op_map = {
        2: MagicMock(spec=KinetoOperator, host_op=MagicMock(id=3)),
        3: MagicMock(spec=KinetoOperator, host_op=MagicMock(id=4)),
    }

    result = trace_linker.link_ops(
        host_op,
        kineto_op,
        cpu_external_id_to_gpu_ops_map,
        kineto_rf_id_to_kineto_op_map,
        kineto_external_id_to_kineto_op_map,
    )

    assert result == (
        expected_linked_gpu_ops,
        expected_inclusive_dur,
        expected_exclusive_dur,
        expected_timestamp,
        expected_inter_thread_dep,
    )
    mock_link_gpu_ops.assert_called_once_with(host_op, expected_linked_gpu_ops)


def test_link_ops_with_no_gpu_ops(trace_linker):
    host_op = MagicMock(spec=HostNode, id=1)
    kineto_op = MagicMock(
        spec=KinetoOperator,
        external_id="1",
        inclusive_dur=100,
        exclusive_dur=50,
        timestamp=123456,
        host_op=None,
        inter_thread_dep=None,
        sync_dep=[],
    )

    cpu_external_id_to_gpu_ops_map = {}
    kineto_rf_id_to_kineto_op_map = {}
    kineto_external_id_to_kineto_op_map = {}

    result = trace_linker.link_ops(
        host_op,
        kineto_op,
        cpu_external_id_to_gpu_ops_map,
        kineto_rf_id_to_kineto_op_map,
        kineto_external_id_to_kineto_op_map,
    )

    assert result == ([], 100, 50, 123456, None)


def test_get_inter_thread_dep(trace_linker):
    kineto_op = MagicMock(spec=KinetoOperator)
    kineto_op.inter_thread_dep = 1
    inter_thread_dep_kineto_op = MagicMock(spec=KinetoOperator)
    inter_thread_dep_kineto_op.host_op = MagicMock(id=42)

    kineto_rf_id_to_kineto_op_map = {1: inter_thread_dep_kineto_op}

    result = trace_linker.get_inter_thread_dep(kineto_op, kineto_rf_id_to_kineto_op_map)
    assert result == 42


def test_get_inter_thread_dep_none(trace_linker):
    kineto_op = MagicMock(spec=KinetoOperator)
    kineto_op.inter_thread_dep = None

    kineto_rf_id_to_kineto_op_map = {}

    result = trace_linker.get_inter_thread_dep(kineto_op, kineto_rf_id_to_kineto_op_map)
    assert result is None


def test_link_gpu_ops(trace_linker):
    # Create a mock PyTorch operator
    host_op = MagicMock(spec=HostNode)
    host_op.id = 123

    # Create mock Kineto GPU operators
    kineto_gpu_op1 = MagicMock(spec=KinetoOperator)
    kineto_gpu_op2 = MagicMock(spec=KinetoOperator)
    kineto_gpu_ops = [kineto_gpu_op1, kineto_gpu_op2]

    # Call the method
    trace_linker.link_gpu_ops(host_op, kineto_gpu_ops)


@patch("chakra.src.trace_link.trace_linker.TraceLinker.process_op_and_dependents")
def test_construct_et_plus_data(mock_process_op_and_dependents, trace_linker):
    host_trace_data = {"nodes": [{"id": 1}, {"id": 2}]}
    mock_process_op_and_dependents.side_effect = lambda x, *_args: [{"id": x["id"] + 2}]

    host_op_id_to_kineto_ops_map = {1: [], 2: []}
    host_op_id_to_inclusive_dur_map = {1: 100, 2: 200}
    host_op_id_to_exclusive_dur_map = {1: 50, 2: 150}
    host_op_id_to_timestamp_map = {1: 1000, 2: 2000}
    host_op_id_to_inter_thread_dep_map = {1: None, 2: None}

    pytorch_et_plus_data = trace_linker.construct_et_plus_data(
        host_trace_data,
        host_op_id_to_kineto_ops_map,
        host_op_id_to_inclusive_dur_map,
        host_op_id_to_exclusive_dur_map,
        host_op_id_to_timestamp_map,
        host_op_id_to_inter_thread_dep_map,
    )

    assert pytorch_et_plus_data["nodes"] == [{"id": 1}, {"id": 2}, {"id": 3}, {"id": 4}]


@pytest.mark.parametrize("dst_first", [False, True])
def test_construct_et_plus_data_adds_stream_wait_dep(trace_linker, dst_first):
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
    # Field values from a CUDA trace in HTA's tests (critical_path/cuda_event_sync_multi_stream).
    args = {
        "stream": stream,
        "wait_on_stream": wait_on_stream,
        "wait_on_cuda_event_record_corr_id": record_correlation,
        "correlation": 1389,
    }
    return KinetoOperator({"cat": "cuda_sync", "name": "Stream Wait Event", "tid": stream, "args": args})


@pytest.fixture
def stream_wait_gpu_ops():
    # Launch order: 27 (stream 20), 1300 (24), record 1385 on 20, 1386 (20), wait 1389 on 24, 1413 (24), 1500 (24).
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


def test_enforce_stream_wait_dep(trace_linker, stream_wait_gpu_ops):
    ops = stream_wait_gpu_ops
    trace_linker.enforce_stream_wait_dep(list(ops.values()), {24: [stream_wait_event(), stream_wait_event()]})
    assert {name: op.stream_wait_dep for name, op in ops.items() if op.stream_wait_dep} == {
        "waiting": [ops["recorded"]]
    }


@pytest.mark.parametrize(
    "wait",
    [
        stream_wait_event(record_correlation=-1),  # The event was recorded before the trace started.
        stream_wait_event(record_correlation=20),  # No operator on stream 20 before the record.
        stream_wait_event(stream=20),  # A stream waiting on its own event.
        stream_wait_event(stream=25),  # No operator on the waiting stream after the wait.
    ],
)
def test_enforce_stream_wait_dep_without_operator_pair(trace_linker, stream_wait_gpu_ops, wait):
    trace_linker.enforce_stream_wait_dep(list(stream_wait_gpu_ops.values()), {wait.tid: [wait]})
    assert not any(op.stream_wait_dep for op in stream_wait_gpu_ops.values())


@pytest.mark.parametrize(
    ("orig_op_id", "cpu_op", "kineto_gpu_ops", "expected_ids", "expected_fields"),
    [
        (
            1,
            {
                "id": 1,
                "inputs": ["input1", "input2"],
                "outputs": ["output1"],
            },
            [
                {
                    "timestamp": 200,
                    "category": "gpu_op",
                    "name": "gpu_op1",
                    "phase": "X",
                    "inclusive_dur": 100,
                    "exclusive_dur": 80,
                    "stream": 1,
                },
                {
                    "timestamp": 300,
                    "category": "gpu_op",
                    "name": "gpu_op2",
                    "phase": "X",
                    "inclusive_dur": 120,
                    "exclusive_dur": 100,
                    "stream": 2,
                },
            ],
            [100, 101],
            [
                {
                    "ctrl_deps": 1,
                    "inputs": ["input1", "input2"],
                    "outputs": ["output1"],
                },
                {
                    "ctrl_deps": 1,
                    "inputs": ["input1", "input2"],
                    "outputs": ["output1"],
                },
            ],
        ),
    ],
)
def test_process_dependent_gpu_ops(trace_linker, orig_op_id, cpu_op, kineto_gpu_ops, expected_ids, expected_fields):
    # Create mock dependent GPU operators
    kineto_gpu_op_objects = []
    for gpu_op_data in kineto_gpu_ops:
        gpu_op = MagicMock(spec=KinetoOperator)
        gpu_op.timestamp = gpu_op_data["timestamp"]
        gpu_op.category = gpu_op_data["category"]
        gpu_op.name = gpu_op_data["name"]
        gpu_op.phase = gpu_op_data["phase"]
        gpu_op.inclusive_dur = gpu_op_data["inclusive_dur"]
        gpu_op.exclusive_dur = gpu_op_data["exclusive_dur"]
        gpu_op.stream = gpu_op_data["stream"]
        gpu_op.pg_name = gpu_op_data.get("pg_name", None)
        gpu_op.sync_dep = []
        gpu_op.stream_wait_dep = []
        kineto_gpu_op_objects.append(gpu_op)

    host_op_id_to_kineto_ops_map = {orig_op_id: kineto_gpu_op_objects}

    # Override the generate_new_id method to return the expected IDs
    original_generate_new_id = trace_linker.id_assigner.generate_new_id
    trace_linker.id_assigner.generate_new_id = MagicMock(side_effect=expected_ids)

    # Call the method
    updated_gpu_ops = trace_linker.process_dependent_gpu_ops(cpu_op, orig_op_id, host_op_id_to_kineto_ops_map)

    # Restore the original generate_new_id method
    trace_linker.id_assigner.generate_new_id = original_generate_new_id

    # Assert the new GPU operators have the updated IDs and fields
    assert len(updated_gpu_ops) == len(kineto_gpu_ops)
    for i, updated_gpu_op in enumerate(updated_gpu_ops):
        assert updated_gpu_op["id"] == expected_ids[i]
        assert updated_gpu_op["ctrl_deps"] == expected_fields[i]["ctrl_deps"]
        assert updated_gpu_op["inputs"] == expected_fields[i]["inputs"]
        assert updated_gpu_op["outputs"] == expected_fields[i]["outputs"]
        assert updated_gpu_op["cat"] == kineto_gpu_op_objects[i].category
        assert updated_gpu_op["name"] == kineto_gpu_op_objects[i].name
        assert updated_gpu_op["ph"] == kineto_gpu_op_objects[i].phase
        assert updated_gpu_op["inclusive_dur"] == kineto_gpu_op_objects[i].inclusive_dur
        assert updated_gpu_op["exclusive_dur"] == kineto_gpu_op_objects[i].exclusive_dur
        assert updated_gpu_op["ts"] == kineto_gpu_op_objects[i].timestamp
        assert updated_gpu_op["stream"] == kineto_gpu_op_objects[i].stream
        if kineto_gpu_op_objects[i].is_inter_gpu_comms_op() and kineto_gpu_op_objects[i].pg_name is not None:
            assert updated_gpu_op["pg_name"] == kineto_gpu_op_objects[i].pg_name


def test_process_dependent_gpu_ops_shallow_copy(trace_linker):
    """process_dependent_gpu_ops should shallow-copy cpu_op rather than deep-copying nested values."""
    attrs = [{"name": "op_schema", "type": "string", "value": "aten::mm"}]
    inputs = {"values": [1, 2], "shapes": [[4, 4]], "types": ["Tensor(float)"]}
    outputs = {"values": [3], "shapes": [[4, 4]], "types": ["Tensor(float)"]}
    cpu_op = {
        "id": 1,
        "name": "aten::mm",
        "ctrl_deps": 0,
        "inputs": inputs,
        "outputs": outputs,
        "attrs": attrs,
        "cat": "cpu_op",
        "ph": "X",
        "ts": 100,
        "inclusive_dur": 50,
        "exclusive_dur": 50,
    }

    gpu_op = MagicMock(spec=KinetoOperator)
    gpu_op.timestamp = 110
    gpu_op.category = "kernel"
    gpu_op.name = "gemm_kernel"
    gpu_op.phase = "X"
    gpu_op.inclusive_dur = 20
    gpu_op.exclusive_dur = 20
    gpu_op.stream = 7
    gpu_op.pg_name = None
    gpu_op.is_inter_gpu_comms_op.return_value = False
    gpu_op.sync_dep = []
    gpu_op.stream_wait_dep = []

    updated_gpu_ops = trace_linker.process_dependent_gpu_ops(cpu_op, 1, {1: [gpu_op]})

    assert len(updated_gpu_ops) == 1
    new_gpu_op = updated_gpu_ops[0]
    assert new_gpu_op is not cpu_op
    assert new_gpu_op["attrs"] is attrs
    # Top-level fields on cpu_op must remain untouched
    assert cpu_op["id"] == 1
    assert cpu_op["name"] == "aten::mm"
    assert "stream" not in cpu_op


def test_process_dependent_gpu_ops_does_not_mutate_cpu_sync_deps(trace_linker):
    """Pre-existing sync_dep and sync_dep_to lists on cpu_op must not be shared with or mutated by GPU ops."""
    cpu_sync_dep = [99]
    cpu_sync_dep_to = [88]
    host_trace_data = {
        "nodes": [
            {"id": 1, "inputs": [], "outputs": [], "sync_dep": cpu_sync_dep, "sync_dep_to": cpu_sync_dep_to},
            {"id": 2, "inputs": [], "outputs": []},
        ]
    }
    src = KinetoOperator({"cat": "kernel", "name": "ncclDevKernel_AllGather", "ts": 100, "args": {"stream": 23}})
    dst = KinetoOperator({"cat": "kernel", "name": "gemm", "ts": 300, "args": {"stream": 7}})
    dst.stream_wait_dep.append(src)
    sync_target = MagicMock(spec=KinetoOperator)
    sync_target.host_op = MagicMock(id=2)
    dst.sync_dep.append(sync_target)

    data = trace_linker.construct_et_plus_data(host_trace_data, {1: [dst], 2: [src]}, {}, {}, {}, {})

    nodes = {node["id"]: node for node in data["nodes"]}
    assert cpu_sync_dep == [99]
    assert cpu_sync_dep_to == [88]
    assert nodes[dst.et_id]["sync_dep"] == [src.et_id]
    assert "sync_dep_to" not in nodes[dst.et_id]


@patch("builtins.open", new_callable=MagicMock)
@patch("json.dump")
def test_dump_chakra_execution_trace_plus(mock_json_dump, mock_open, trace_linker):
    trace_linker.pytorch_et_plus_data = {"nodes": [{"id": 1}, {"id": 2}]}
    trace_linker.dump_chakra_execution_trace_plus(trace_linker.pytorch_et_plus_data, "output.json")

    mock_open.assert_called_once_with("output.json", "w")
    mock_open.return_value.__enter__.assert_called_once()
    mock_open.return_value.__exit__.assert_called_once()
    mock_json_dump.assert_called_once_with(
        {"nodes": [{"id": 1}, {"id": 2}]}, mock_open.return_value.__enter__(), indent=4
    )


@pytest.mark.parametrize("name", ["linked.json", "linked.json.gz"])
def test_dumped_trace_is_read_back_by_the_reader(name, trace_linker, tmp_path) -> None:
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


def test_collect_host_ops_are_the_nodes_under_the_process_root_sorted_by_id(trace_linker) -> None:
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
def test_collect_host_ops_requires_rf_id(rf_id, trace_linker, make_trace_data) -> None:
    data = make_trace_data()
    attrs = data["nodes"][3]["attrs"]
    if rf_id == "missing":
        attrs[:] = [a for a in attrs if a["name"] != "rf_id"]
    else:
        next(a for a in attrs if a["name"] == "rf_id")["value"] = None
    with pytest.raises(HostTraceError, match="node 4 \\(addmm\\): rf_id is missing or null"):
        trace_linker.collect_host_ops(HostTrace(data))


def test_collect_host_ops_warns_about_the_nodes_it_leaves_out(trace_linker, make_trace_data, make_node, caplog) -> None:
    data = make_trace_data()
    data["nodes"] += [make_node(7, "orphan", 999), make_node(8, "in_cycle", 9), make_node(9, "in_cycle", 8)]
    with caplog.at_level(logging.WARNING):
        ops = trace_linker.collect_host_ops(HostTrace(data))
    assert [op.id for op in ops] == [1, 2, 3, 4, 5]
    assert "3 of 8 nodes are not under the process root" in caplog.text
    assert "ids 7, 8, 9" in caplog.text


def test_collect_host_ops_gives_no_warning_for_a_clean_trace(trace_linker, make_trace_data, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        trace_linker.collect_host_ops(HostTrace(make_trace_data()))
    assert not caplog.records
