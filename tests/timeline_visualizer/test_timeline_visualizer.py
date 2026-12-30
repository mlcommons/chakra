import json
import logging
import sys
from pathlib import Path

import pytest
from chakra.src.timeline_visualizer import timeline_visualizer
from chakra.src.timeline_visualizer.timeline_visualizer import (
    TID,
    get_tid,
    get_trace_events,
    is_comm_node,
    is_comp_node,
    is_local_mem_node,
    is_remote_mem_node,
    main,
    parse_event,
)


def _clear_timeline_logger_handlers() -> None:
    logger = logging.getLogger(timeline_visualizer.__file__)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


@pytest.mark.parametrize(
    ("node_name", "expected_tid"),
    [
        ("MEM_LOAD_NODE_LOCAL_MEMORY_0", TID.LOCAL_MEMORY),
        ("MEM_STORE_NODE_LOCAL_MEMORY_1", TID.LOCAL_MEMORY),
        ("MEM_LOAD_NODE_REMOTE_MEMORY_2", TID.REMOTE_MEMORY),
        ("MEM_STORE_NODE_REMOTE_MEMORY_3", TID.REMOTE_MEMORY),
        ("COMP_NODE_layer0_FWD", TID.COMP),
        ("COMM_SEND_NODE_0", TID.COMM),
        ("COMM_RECV_NODE_1", TID.COMM),
        ("COMM_COLL_NODE_ALLREDUCE", TID.COMM),
    ],
)
def test_node_classifiers_and_get_tid(node_name: str, expected_tid: TID) -> None:
    assert get_tid(node_name) == expected_tid
    assert is_local_mem_node(node_name) is (expected_tid == TID.LOCAL_MEMORY)
    assert is_remote_mem_node(node_name) is (expected_tid == TID.REMOTE_MEMORY)
    assert is_comp_node(node_name) is (expected_tid == TID.COMP)
    assert is_comm_node(node_name) is (expected_tid == TID.COMM)


def test_get_tid_raises_on_unknown_node_type() -> None:
    with pytest.raises(ValueError, match="Node type cannot be identified from MYSTERY_NODE"):
        get_tid("MYSTERY_NODE")


def test_parse_event_valid_and_invalid_lines() -> None:
    parsed = parse_event("issue,npu_id=1,curr_cycle=2500,node_id=7,node_name=COMP_NODE_fc1\n")
    assert parsed == ("issue", 1, 2500, 7, "COMP_NODE_fc1")

    with pytest.raises(ValueError, match="Cannot parse the following event"):
        parse_event("issue,npu_id=not_an_int,curr_cycle=10,node_id=1,node_name=COMP_NODE")


def test_get_trace_events_rejects_unsupported_trace_type(tmp_path: Path) -> None:
    timeline = tmp_path / "bad_type.txt"
    timeline.write_text("reissue,npu_id=0,curr_cycle=100,node_id=1,node_name=COMP_NODE_0\n")

    with pytest.raises(ValueError, match="Unsupported trace_type, reissue"):
        get_trace_events(str(timeline), num_npus=1, npu_frequency=1000)


def test_main_generates_chrome_trace_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    timeline_path = tmp_path / "timeline.txt"
    timeline_path.write_text(
        "\n".join(
            [
                "# header line ignored",
                "issue,npu_id=0,curr_cycle=1000000,node_id=1,node_name=MEM_LOAD_NODE_LOCAL_MEMORY_0",
                "callback,npu_id=0,curr_cycle=1500000,node_id=1,node_name=MEM_LOAD_NODE_LOCAL_MEMORY_0",
                "issue,npu_id=0,curr_cycle=1500000,node_id=2,node_name=MEM_STORE_NODE_REMOTE_MEMORY_1",
                "callback,npu_id=0,curr_cycle=2000000,node_id=2,node_name=MEM_STORE_NODE_REMOTE_MEMORY_1",
                "issue,npu_id=0,curr_cycle=2000000,node_id=3,node_name=COMP_NODE_layer0",
                "issue,npu_id=1,curr_cycle=2000000,node_id=4,node_name=COMM_COLL_NODE_allreduce",
                "callback,npu_id=0,curr_cycle=3000000,node_id=3,node_name=COMP_NODE_layer0",
                "callback,npu_id=1,curr_cycle=4500000,node_id=4,node_name=COMM_COLL_NODE_allreduce",
            ]
        )
        + "\n"
    )
    output_path = tmp_path / "chrome_trace.json"
    log_path = tmp_path / "timeline.log"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_timeline_visualizer",
            "--input_filename",
            str(timeline_path),
            "--output_filename",
            str(output_path),
            "--num_npus",
            "2",
            "--npu_frequency",
            "1000",
            "--log_filename",
            str(log_path),
        ],
    )
    try:
        main()
    finally:
        _clear_timeline_logger_handlers()

    payload = json.loads(output_path.read_text())
    assert payload["meta_user"] == "aras"
    assert payload["meta_cpu_count"] == 2
    events = payload["traceEvents"]
    assert len(events) == 4
    assert all(event["ph"] == "X" and event["dur"] >= 0 for event in events)
    assert events == [
        {
            "pid": 0,
            "tid": TID.LOCAL_MEMORY,
            "ts": 1.0,
            "dur": 0.5,
            "ph": "X",
            "name": "MEM_LOAD_NODE_LOCAL_MEMORY_0",
            "args": {"ms": 0.5},
        },
        {
            "pid": 0,
            "tid": TID.REMOTE_MEMORY,
            "ts": 1.5,
            "dur": 0.5,
            "ph": "X",
            "name": "MEM_STORE_NODE_REMOTE_MEMORY_1",
            "args": {"ms": 0.5},
        },
        {
            "pid": 0,
            "tid": TID.COMP,
            "ts": 2.0,
            "dur": 1.0,
            "ph": "X",
            "name": "COMP_NODE_layer0",
            "args": {"ms": 1.0},
        },
        {
            "pid": 1,
            "tid": TID.COMM,
            "ts": 2.0,
            "dur": 2.5,
            "ph": "X",
            "name": "COMM_COLL_NODE_allreduce",
            "args": {"ms": 2.5},
        },
    ]


def test_main_invalid_node_type_logs_error_and_exits_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    timeline_path = tmp_path / "invalid.txt"
    timeline_path.write_text(
        "issue,npu_id=0,curr_cycle=100,node_id=1,node_name=UNKNOWN_KIND\n"
        "callback,npu_id=0,curr_cycle=200,node_id=1,node_name=UNKNOWN_KIND\n"
    )
    output_path = tmp_path / "out.json"
    log_path = tmp_path / "error.log"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chakra_timeline_visualizer",
            "--input_filename",
            str(timeline_path),
            "--output_filename",
            str(output_path),
            "--num_npus",
            "1",
            "--npu_frequency",
            "1000",
            "--log_filename",
            str(log_path),
        ],
    )
    try:
        with pytest.raises(SystemExit) as exc_info:
            main()
    finally:
        _clear_timeline_logger_handlers()

    assert exc_info.value.code == 1
    assert not output_path.exists()
    assert "Node type cannot be identified from UNKNOWN_KIND" in log_path.read_text()
