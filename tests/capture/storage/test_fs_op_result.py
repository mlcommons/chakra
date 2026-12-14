# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for chakra.src.capture.storage.fs_op_result -- one node per fs call."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chakra.src.capture.storage import trace_merge
from chakra.src.capture.storage.fs_op_result import fold_fs_op_results

_PROC_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_NAME = "[pytorch|profiler|execution_trace|thread]"

# The main process's own getitem (a loader without workers), so worker_id is -1.
GETITEM = "batch|dl_kind=getitem|idx=3|worker_id=-1|func=Ds.__getitem__|op_id=1"
OPEN = "storage_op|storage_level=fs|fs_op=open|func=builtins.open|pathname=file:///d/a|flags=0|idx=3"
READ_SPAN = "storage_op|storage_level=fs|fs_op=read|func=read|pathname=file:///d/a|offset=0|idx=3"
READ_RESULT = "storage_op|storage_level=fs|fs_op=result|size_bytes=4096"
READ_FOLDED = READ_SPAN + "|size_bytes=4096"
PREAD_SPAN = "storage_op|storage_level=fs|fs_op=pread|func=os.pread|pathname=file:///d/a|fd=7|offset=8192"
PREAD_RESULT = "storage_op|storage_level=fs|fs_op=result|size_bytes=0"
PREAD_FOLDED = PREAD_SPAN + "|size_bytes=0"
# A capture from before fs calls were spans: the byte count is on the read itself.
LEGACY_READ = "storage_op|storage_level=fs|fs_op=read|func=read|pathname=file:///d/a|offset=0|size_bytes=4096"


def _node(node_id: int, name: str, ctrl: int) -> dict:
    return {"id": node_id, "name": name, "ctrl_deps": ctrl, "inputs": {}, "outputs": {}, "attrs": []}


def _roots() -> list[dict]:
    return [_node(1, _PROC_NAME, -1), _node(2, _THREAD_NAME, 1)]


def test_merge_leaves_one_node_per_fs_call_carrying_size_bytes(tmp_path):
    nodes = _roots() + [
        _node(3, GETITEM, 2),
        _node(4, OPEN, 3),
        _node(5, READ_SPAN, 3),
        _node(6, READ_RESULT, 5),
        _node(7, PREAD_SPAN, 3),
        _node(8, PREAD_RESULT, 7),
        _node(9, LEGACY_READ, 3),
    ]
    (tmp_path / "host_rank0.json").write_text(json.dumps({"schema": "1.1.1-chakra.0.0.4", "nodes": nodes}))

    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    by_id = {node["id"]: node for node in merged["nodes"]}
    assert sorted(by_id) == [1, 2, 3, 4, 5, 7, 9]
    assert (by_id[4]["name"], by_id[5]["name"], by_id[7]["name"], by_id[9]["name"]) == (
        OPEN,
        READ_FOLDED,
        PREAD_FOLDED,
        LEGACY_READ,
    )
    assert {by_id[i]["ctrl_deps"] for i in (4, 5, 7, 9)} == {3}


def test_a_span_without_a_result_keeps_its_fields():
    nodes = _roots() + [_node(3, GETITEM, 2), _node(4, READ_SPAN, 3)]

    assert fold_fs_op_results(nodes) == 0
    assert [node["name"] for node in nodes][2:] == [GETITEM, READ_SPAN]


@pytest.mark.parametrize(
    "extra, match",
    [
        ([_node(4, READ_RESULT, 3)], r"result marker 4 is not nested in an fs storage_op"),
        ([_node(4, READ_RESULT, 99)], r"result marker 4 is not nested in an fs storage_op"),
        ([_node(4, LEGACY_READ, 3), _node(5, READ_RESULT, 4)], r"marker 5's span 4 already has size_bytes"),
        (
            [_node(4, READ_SPAN, 3), _node(5, READ_RESULT, 4), _node(6, READ_RESULT, 4)],
            r"fs span 4 has two result markers: nodes 5 and 6",
        ),
        (
            [_node(4, READ_SPAN, 3), _node(5, "storage_op|storage_level=fs|fs_op=result", 4)],
            r"result marker 5 must carry exactly",
        ),
        ([_node(4, READ_SPAN, 3), _node(5, READ_RESULT + "|offset=0", 4)], r"result marker 5 must carry exactly"),
        (
            [_node(4, READ_SPAN, 3), _node(5, READ_RESULT, 4), _node(6, "aten::empty", 5)],
            r"node 6 is a ctrl child of fs result marker 5",
        ),
    ],
)
def test_fold_rejects_a_malformed_result(extra, match):
    nodes = _roots() + [_node(3, GETITEM, 2)] + extra
    with pytest.raises(ValueError, match=match):
        fold_fs_op_results(nodes)
