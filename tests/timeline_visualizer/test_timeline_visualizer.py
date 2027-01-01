from pathlib import Path

import pytest
from chakra.src.timeline_visualizer.timeline_visualizer import TID, get_trace_events


@pytest.mark.parametrize(
    ("npu_frequency", "expected_ts", "expected_dur"),
    [
        (1000, 2000.0, 1000.0),
        (500, 4000.0, 2000.0),
    ],
)
def test_get_trace_events_writes_ts_and_dur_in_microseconds(
    tmp_path: Path, npu_frequency: int, expected_ts: float, expected_dur: float
) -> None:
    """The Chrome trace event format reads ts and dur in microseconds. args.ms stays in milliseconds."""
    timeline = tmp_path / "timeline.csv"
    timeline.write_text(
        "issue,npu_id=0,curr_cycle=2000000,node_id=1,node_name=COMP_NODE_0\n"
        "callback,npu_id=0,curr_cycle=3000000,node_id=1,node_name=COMP_NODE_0\n"
    )

    events = get_trace_events(str(timeline), num_npus=1, npu_frequency=npu_frequency)

    assert events == [
        {
            "pid": 0,
            "tid": TID.COMP,
            "ts": expected_ts,
            "dur": expected_dur,
            "ph": "X",
            "name": "COMP_NODE_0",
            "args": {"ms": expected_dur / 1_000},
        }
    ]
