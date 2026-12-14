# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for chakra.src.capture.storage.trace_merge — merge per-process host JSONs
into one host JSON per rank.

Synthetic host JSONs (with the same shape ExecutionTraceObserver writes)
let us assert on node count, id collision avoidance, renaming, and
reparenting without spinning up real workers.
"""

from __future__ import annotations

import base64
import json
import warnings
from pathlib import Path

import pytest
from chakra.src.capture.storage import trace_merge

_PROC_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_NAME = "[pytorch|profiler|execution_trace|thread]"


def _empty_main(path: Path):
    """Minimal valid main host JSON: process+thread roots only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 1,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 1,
                "nodes": [
                    {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                ],
            }
        )
    )


def _worker_with_events(path: Path, n_events: int = 2):
    """Worker host JSON: process+thread roots + n_events child nodes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = [
        {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
        {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
    ]
    for i in range(n_events):
        nodes.append(
            {
                "id": 3 + i,
                "name": f"storage_op|op=read|dataset_idx={i}",
                "ctrl_deps": 2,
                "inputs": {},
                "outputs": {},
                "attrs": [],
            }
        )
    path.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 100,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 1,
                "nodes": nodes,
            }
        )
    )


def test_merge_per_rank_no_workers_just_copies(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    p = Path(out)
    assert p.name == "host_rank0_merged.json"
    merged = json.loads(p.read_text())
    assert len(merged["nodes"]) == 2  # main only


def test_merge_per_rank_keeps_workers_as_sibling_thread_roots(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w0.json", n_events=2)
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w1.json", n_events=2)
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    merged = json.loads(Path(out).read_text())
    nodes = merged["nodes"]

    # Total: main(2) + worker0(4: proc + thread + 2 events) + worker1(4) = 10
    assert len(nodes) == 10, [n["name"] for n in nodes]

    ids = [n["id"] for n in nodes]
    assert len(set(ids)) == len(ids), f"duplicate ids: {ids}"

    # One canonical process root remains (main's); worker procs are renamed.
    proc_roots = [n for n in nodes if n["name"] == _PROC_NAME]
    assert len(proc_roots) == 1
    main_proc_root_id = proc_roots[0]["id"]

    # Three canonical thread roots survive: main + one per worker. Each is an
    # independent root, so chakra gives it its own parallel data_deps spine.
    thread_roots = [n for n in nodes if n["name"] == _THREAD_NAME]
    assert len(thread_roots) == 3, [(n["id"], n["ctrl_deps"]) for n in thread_roots]

    # Two renamed worker_proc roots, each reparented under the main PROCESS
    # root (a sibling of the main thread root, not a child of it -- under the
    # main thread root they would be swallowed into main's single spine).
    wpr = [n for n in nodes if n["name"].startswith("[chakra_capture|worker_proc|wid=")]
    assert len(wpr) == 2
    for n in wpr:
        assert n["ctrl_deps"] == main_proc_root_id

    # Split the thread roots: main is parented under the process root, each
    # worker thread root under a (renamed) worker_proc.
    worker_proc_ids = {n["id"] for n in wpr}
    main_thread_roots = [n for n in thread_roots if n["ctrl_deps"] == main_proc_root_id]
    worker_thread_roots = [n for n in thread_roots if n["ctrl_deps"] in worker_proc_ids]
    assert len(main_thread_roots) == 1
    assert len(worker_thread_roots) == 2

    # Each worker thread root has its events as descendants.
    for n in worker_thread_roots:
        descendants = [x for x in nodes if x["ctrl_deps"] == n["id"]]
        assert len(descendants) == 2, descendants


def test_merge_all_handles_multi_rank(tmp_path):
    for r in (0, 1):
        _empty_main(tmp_path / f"host_rank{r}.json")
        for w in (0, 1):
            _worker_with_events(tmp_path / f"host_rank{r}_l0_i0_w{w}.json", n_events=2)
    paths = trace_merge.merge_all(str(tmp_path))
    assert sorted(Path(p).name for p in paths) == [
        "host_rank0_merged.json",
        "host_rank1_merged.json",
    ]
    for p in paths:
        merged = json.loads(Path(p).read_text())
        assert len(merged["nodes"]) == 10


def test_merge_per_rank_missing_main_raises(tmp_path):
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w0.json")
    try:
        trace_merge.merge_per_rank(str(tmp_path), 0)
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError when main host JSON is missing")


def test_merge_rejects_a_main_marker_named_worker_zero(tmp_path):
    # Captures made before the main process was worker_id=-1 named a
    # worker-less loader's getitem markers worker_id=0.
    main = tmp_path / "host_rank0.json"
    _empty_main(main)
    doc = json.loads(main.read_text())
    doc["nodes"].append(
        {
            "id": 3,
            "name": "batch|dl_kind=getitem|idx=0|worker_id=0|op_id=1",
            "ctrl_deps": 2,
            "inputs": {},
            "outputs": {},
            "attrs": [],
        }
    )
    main.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="predates main-process worker_id=-1"):
        trace_merge.merge_per_rank(str(tmp_path), 0)


def _recipe_name(recipe: dict, loader: int = 0) -> str:
    return f"batch|dl_kind=recipe|loader={loader}|recipe_b64={base64.b64encode(json.dumps(recipe).encode()).decode()}"


def _main_with_marks(path: Path, names: list[str]):
    """Main host JSON: process+thread roots, then one node under the thread root for each name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = [
        {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
        {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
    ]
    for i, name in enumerate(names):
        nodes.append({"id": 3 + i, "name": name, "ctrl_deps": 2, "inputs": {}, "outputs": {}, "attrs": []})
    path.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 1,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 1,
                "nodes": nodes,
            }
        )
    )


def _main_with_sync(path: Path, epoch_sizes: list[int], recipe: dict | None = None):
    """Main host JSON: process+thread roots, an optional recipe marker, then per
    epoch an iter marker followed by that epoch's consume markers (the main-side
    batch nodes the merge pairs each produce against), the order dataloader_tracker
    emits them in. Epoch ``i`` is iterator ``i`` of loader 0, and its seq counts from 0."""
    names = []
    if recipe is not None:
        names.append(_recipe_name(recipe))
    for iterator, size in enumerate(epoch_sizes):
        names.append(_iter(iterator))
        for seq in range(size):
            names.append(_consume(iterator, seq))
    _main_with_marks(path, names)


def _round_robin(wid: int, num_workers: int, produced_sizes: list[int]) -> list[tuple[int, int]]:
    """Return the (iterator, seq) keys of worker ``wid``: task ``seq`` goes to worker ``seq % num_workers``."""
    return [
        (iterator, seq)
        for iterator, size in enumerate(produced_sizes)
        for seq in range(size)
        if seq % num_workers == wid
    ]


def _worker_with_sync(path: Path, wid: int, produces: list[tuple[int, int]], loader: int = 0):
    """Worker host JSON: process+thread roots + one batch_produce region for each
    (iterator, seq) key of one loader, each containing two storage_op descendants (open + close) to model the
    open/read/close + transform subtree the real ETObserver produces. The
    test asserts the pairing edge lands on the LAST descendant of each
    batch_produce, not on the produce node itself.

    Mirrors batch_sync._produce_marker: ``batch|dl_kind=produce|loader=..|iterator=..|seq=..|worker_id=..``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nodes = [
        {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
        {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
    ]
    next_id = 3
    for iterator, seq in produces:
        bs_id = next_id
        nodes.append(
            {
                "id": bs_id,
                "name": _produce(iterator, seq, wid, loader),
                "ctrl_deps": 2,
                "inputs": {},
                "outputs": {},
                "attrs": [],
            }
        )
        nodes.append(
            {
                "id": bs_id + 1,
                "name": "storage_op|op=open",
                "ctrl_deps": bs_id,
                "inputs": {},
                "outputs": {},
                "attrs": [],
            }
        )
        nodes.append(
            {
                "id": bs_id + 2,
                "name": "storage_op|op=close",
                "ctrl_deps": bs_id,
                "inputs": {},
                "outputs": {},
                "attrs": [],
            }
        )
        next_id = bs_id + 3
    path.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 100 + wid,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 1,
                "nodes": nodes,
            }
        )
    )


def _iter(iterator: int, loader: int = 0) -> str:
    return f"batch|dl_kind=iter|loader={loader}|epoch={iterator}|iterator={iterator}"


def _consume(iterator: int, seq: int, loader: int = 0) -> str:
    return f"batch|dl_kind=consume|loader={loader}|iterator={iterator}|seq={seq}"


def _produce(iterator: int, seq: int, wid: int, loader: int = 0) -> str:
    return f"batch|dl_kind=produce|loader={loader}|iterator={iterator}|seq={seq}|worker_id={wid}"


def _write_sync_rank(
    tmp_path: Path,
    epoch_sizes: list[int],
    num_workers: int,
    recipe: dict | None = None,
    produced_sizes: list[int] | None = None,
) -> None:
    """Write a main file and one round robin file for each worker. ``produced_sizes`` is how many batches each
    iterator produced: it is ``epoch_sizes`` unless the epoch ended early."""
    _main_with_sync(tmp_path / "host_rank0.json", epoch_sizes=epoch_sizes, recipe=recipe)
    for wid in range(num_workers):
        produces = _round_robin(wid, num_workers, produced_sizes or epoch_sizes)
        _worker_with_sync(tmp_path / f"host_rank0_l0_i0_w{wid}.json", wid=wid, produces=produces)


def _node_with_rf_id(nid: int, name: str, ctrl: int, rf_id: int) -> dict:
    return {
        "id": nid,
        "name": name,
        "ctrl_deps": ctrl,
        "inputs": {},
        "outputs": {},
        "attrs": [{"name": "rf_id", "type": "uint64", "value": rf_id}],
    }


def test_merge_backfills_timing_from_kineto(tmp_path):
    """Our ETObserver build writes no per-node ts/dur. trace_merge should
    read the matching kineto chrome trace and copy ts + dur onto each
    node whose rf_id appears in kineto's "Record function id". Result:
    each correlated node carries ``ts`` and ``exclusive_dur``, which
    chakra_converter then promotes to ``start_time_micros`` and
    ``duration_micros`` on the protobuf node."""
    # Main host JSON: 2 timed nodes (rf_id=10, 11) under a thread root.
    (tmp_path / "host_rank0.json").write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 1,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 100,
                "nodes": [
                    {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                    _node_with_rf_id(3, "aten::empty", ctrl=2, rf_id=10),
                    _node_with_rf_id(4, "aten::copy_", ctrl=3, rf_id=11),
                ],
            }
        )
    )
    # Kineto chrome trace for main: rf_id=10 had dur=42 at ts=1000; rf_id=11
    # had dur=99 at ts=1050.
    (tmp_path / "device_rank0.json").write_text(
        json.dumps(
            {
                "baseTimeNanoseconds": 5_000_000_000,
                "traceEvents": [
                    {
                        "ph": "X",
                        "name": "aten::empty",
                        "pid": 1,
                        "tid": 1,
                        "ts": 1000,
                        "dur": 42,
                        "args": {"Record function id": 10},
                    },
                    {
                        "ph": "X",
                        "name": "aten::copy_",
                        "pid": 1,
                        "tid": 1,
                        "ts": 1050,
                        "dur": 99,
                        "args": {"Record function id": 11},
                    },
                ],
            }
        )
    )

    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    merged = json.loads(Path(out).read_text())
    by_id = {n["id"]: n for n in merged["nodes"]}
    assert by_id[3].get("exclusive_dur") == 42
    assert by_id[3].get("ts") == 1000
    assert by_id[4].get("exclusive_dur") == 99
    assert by_id[4].get("ts") == 1050
    assert merged["kineto_base_time_ns"] == 5_000_000_000


def _timed_trace(path: Path, rf_id: int, pid: int):
    """Host JSON with process+thread roots and one node carrying ``rf_id``."""
    path.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": pid,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 100,
                "nodes": [
                    {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                    _node_with_rf_id(3, "aten::empty", ctrl=2, rf_id=rf_id),
                ],
            }
        )
    )


def _kineto_trace(path: Path, base_time_ns: int, rf_id: int, ts: float, dur: float):
    path.write_text(
        json.dumps(
            {
                "baseTimeNanoseconds": base_time_ns,
                "traceEvents": [
                    {
                        "ph": "X",
                        "name": "aten::empty",
                        "pid": 1,
                        "tid": 1,
                        "ts": ts,
                        "dur": dur,
                        "args": {"Record function id": rf_id},
                    },
                ],
            }
        )
    )


def test_merge_puts_worker_timing_on_the_main_base(tmp_path):
    """A worker whose kineto file has a different base than main's has its ts
    re-expressed against main's base, so one clock origin covers the merged
    trace: worker base 7 s, main base 5 s, so the worker's ts of 100 us becomes
    2 s + 100 us after main's base."""
    _timed_trace(tmp_path / "host_rank0.json", rf_id=10, pid=1)
    _kineto_trace(tmp_path / "device_rank0.json", 5_000_000_000, rf_id=10, ts=1000, dur=42)
    _timed_trace(tmp_path / "host_rank0_l0_i0_w0.json", rf_id=20, pid=100)
    _kineto_trace(tmp_path / "device_rank0_l0_i0_w0.json", 7_000_000_000, rf_id=20, ts=100, dur=5)

    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    assert merged["kineto_base_time_ns"] == 5_000_000_000
    timed = sorted((n["ts"], n["exclusive_dur"]) for n in merged["nodes"] if "ts" in n)
    assert timed == [(1000, 42), (2_000_100, 5)]


def test_merge_rejects_a_kineto_trace_without_a_base(tmp_path):
    _timed_trace(tmp_path / "host_rank0.json", rf_id=10, pid=1)
    (tmp_path / "device_rank0.json").write_text(json.dumps({"traceEvents": []}))
    with pytest.raises(ValueError, match="baseTimeNanoseconds"):
        trace_merge.merge_per_rank(str(tmp_path), 0)


@pytest.mark.parametrize("name", ["device_rank0.json", "device_rank0_l0_i0_w0.json"])
def test_merge_names_a_device_file_that_is_not_valid_json(tmp_path, name):
    _write_sync_rank(tmp_path, epoch_sizes=[2], num_workers=2)
    (tmp_path / name).write_text('{"traceEvents": [')
    with pytest.raises(ValueError, match=name) as raised:
        trace_merge.merge_per_rank(str(tmp_path), 0)
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)


def test_merge_no_chrome_trace_keeps_nodes_untimed(tmp_path):
    """When the per-process kineto chrome trace is missing, enrichment
    is a no-op — no exclusive_dur is added, merge still succeeds."""
    (tmp_path / "host_rank0.json").write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 1,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 100,
                "nodes": [
                    {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                    _node_with_rf_id(3, "aten::empty", ctrl=2, rf_id=10),
                ],
            }
        )
    )
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    merged = json.loads(Path(out).read_text())
    by_id = {n["id"]: n for n in merged["nodes"]}
    assert "exclusive_dur" not in by_id[3]
    assert "ts" not in by_id[3]
    assert merged["kineto_base_time_ns"] is None


def test_merge_times_workers_without_a_main_kineto_trace(tmp_path):
    """A worker with its own kineto file is timed even when main wrote none.
    With no main base to shift onto, the worker's ts of 100 us stays relative
    to its own base, and the merged trace records no base."""
    _timed_trace(tmp_path / "host_rank0.json", rf_id=10, pid=1)
    _timed_trace(tmp_path / "host_rank0_l0_i0_w0.json", rf_id=20, pid=100)
    _kineto_trace(tmp_path / "device_rank0_l0_i0_w0.json", 7_000_000_000, rf_id=20, ts=100, dur=5)

    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    assert merged["kineto_base_time_ns"] is None
    timed = [(n["ts"], n["exclusive_dur"]) for n in merged["nodes"] if "ts" in n]
    assert timed == [(100, 5)]
    main_node = {n["id"]: n for n in merged["nodes"]}[3]
    assert "ts" not in main_node and "exclusive_dur" not in main_node


def _named(nodes: list[dict], prefix: str, loader: int = 0) -> dict[tuple[int, int], dict]:
    """Return the marker nodes of one loader whose name starts with ``prefix``, by (iterator, seq)."""
    found = {}
    for n in nodes:
        if n["name"].startswith(prefix):
            fields = dict(p.split("=", 1) for p in n["name"].split("|")[1:])
            if int(fields["loader"]) == loader:
                found[(int(fields["iterator"]), int(fields["seq"]))] = n
    return found


def _last_descendant(nodes: list[dict], start_id: int) -> int:
    max_id = start_id
    stack = [c["id"] for c in nodes if c.get("ctrl_deps") == start_id]
    while stack:
        x = stack.pop()
        if x > max_id:
            max_id = x
        stack.extend(c["id"] for c in nodes if c.get("ctrl_deps") == x)
    return max_id


def test_merge_pairs_batch_sync_round_robin(tmp_path):
    """With 2 workers and 6 batches, each main-side consume pairs with the
    batch_produce of the same (iterator, seq) -- worker 0 produces even seqs, worker 1 odd.
    The pairing is encoded as inter_thread_dep on each consume node pointing to the
    LAST descendant of its batch_produce -- the data-return direction (consume
    cannot complete until open+read+close+transforms in the produce subtree have
    finished).  chakra_converter promotes inter_thread_dep into data_deps; the
    resulting edge points worker -> main."""
    _write_sync_rank(tmp_path, epoch_sizes=[6], num_workers=2)
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    nodes = json.loads(Path(out).read_text())["nodes"]
    produces = _named(nodes, "batch|dl_kind=produce|")
    consumes = _named(nodes, "batch|dl_kind=consume|")

    assert sorted(consumes) == [(0, seq) for seq in range(6)]
    for key, consume in consumes.items():
        produce = produces[key]
        expected_end_marker = _last_descendant(nodes, produce["id"])
        # Must NOT just be the produce node id itself -- that would mean "consume
        # waits only for the wrapper to open", missing the open/read/close subtree.
        assert expected_end_marker != produce["id"]
        assert consume.get("inter_thread_dep") == expected_end_marker, (key, consume)
        assert f"worker_id={key[1] % 2}" in produce["name"]


def _prefetch_deps(
    tmp_path: Path,
    epoch_sizes: list[int],
    num_workers: int,
    recipe: dict | None = None,
    produced_sizes: list[int] | None = None,
) -> dict[tuple[int, int], str | None]:
    """Merge a synthetic rank and return each produce's prefetch dependency as the
    name of the main-side marker it points at (an iter or a consume marker), by (iterator, seq)."""
    _write_sync_rank(tmp_path, epoch_sizes, num_workers, recipe=recipe, produced_sizes=produced_sizes)
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    name_by_id = {n["id"]: n["name"] for n in nodes}
    return {
        key: name_by_id.get(n.get("inter_thread_dep")) for key, n in _named(nodes, "batch|dl_kind=produce|").items()
    }


def test_merge_prefetch_edges_single_epoch(tmp_path):
    """2 workers, default prefetch_factor=2 -> window 4, one epoch of 6 batches.
    The iterator queues batches 0-3 when it opens; consuming batch K queues K+4."""
    deps = _prefetch_deps(tmp_path, epoch_sizes=[6], num_workers=2)
    assert deps == {
        (0, 0): _iter(0),
        (0, 1): _iter(0),
        (0, 2): _iter(0),
        (0, 3): _iter(0),
        (0, 4): _consume(0, 0),
        (0, 5): _consume(0, 1),
    }


def test_merge_prefetch_window_restarts_each_epoch(tmp_path):
    """Window smaller than an epoch: 2 workers, prefetch_factor=1 -> window 2, two
    epochs of 4 batches. Each epoch's iterator queues its own first 2 batches, so
    epoch 1's batches 2, 3 wait for epoch 1's consumes 0, 1, and its first two for epoch 1's iter."""
    deps = _prefetch_deps(
        tmp_path,
        epoch_sizes=[4, 4],
        num_workers=2,
        recipe={"prefetch_factor": 1, "num_workers": 2},
    )
    assert deps == {
        (0, 0): _iter(0),
        (0, 1): _iter(0),
        (0, 2): _consume(0, 0),
        (0, 3): _consume(0, 1),
        (1, 0): _iter(1),
        (1, 1): _iter(1),
        (1, 2): _consume(1, 0),
        (1, 3): _consume(1, 1),
    }


def test_merge_prefetch_window_larger_than_an_epoch(tmp_path):
    """Window larger than an epoch: 2 workers, prefetch_factor=4 -> window 8, three
    epochs of 4 batches. Every batch is in its iterator's first window, so each
    waits for its own epoch's iter and none for a consume of an earlier epoch."""
    deps = _prefetch_deps(
        tmp_path,
        epoch_sizes=[4, 4, 4],
        num_workers=2,
        recipe={"prefetch_factor": 4, "num_workers": 2},
    )
    assert deps == {(i, seq): _iter(i) for i in range(3) for seq in range(4)}


def test_merge_pairs_an_odd_epoch_by_iterator_and_seq(tmp_path):
    """3 batches on 2 workers, 2 epochs: worker 0 fetches tasks 0 and 2 of each epoch, worker 1 task 1.
    The numbers restart in each iterator, so every consume still finds its produce, and
    the window of 2 gives each epoch its own prefetch edges."""
    recipe = {"prefetch_factor": 1, "num_workers": 2}
    _write_sync_rank(tmp_path, epoch_sizes=[3, 3], num_workers=2, recipe=recipe)
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    consumes = _named(nodes, "batch|dl_kind=consume|")
    produces = _named(nodes, "batch|dl_kind=produce|")
    assert sorted(consumes) == sorted(produces) == [(i, seq) for i in range(2) for seq in range(3)]
    for key, consume in consumes.items():
        assert consume["inter_thread_dep"] == _last_descendant(nodes, produces[key]["id"])
    name_by_id = {n["id"]: n["name"] for n in nodes}
    assert {k: name_by_id[p["inter_thread_dep"]] for k, p in produces.items()} == {
        (0, 0): _iter(0),
        (0, 1): _iter(0),
        (0, 2): _consume(0, 0),
        (1, 0): _iter(1),
        (1, 1): _iter(1),
        (1, 2): _consume(1, 0),
    }


def test_merge_keeps_the_prefetch_edge_of_a_produce_that_no_consume_matches(tmp_path):
    """An epoch left early: main consumed 1 batch, the workers fetched 6. The merge passes.
    A produce whose consume slot is missing waits for the iter marker instead."""
    deps = _prefetch_deps(
        tmp_path,
        epoch_sizes=[1],
        produced_sizes=[6],
        num_workers=2,
        recipe={"prefetch_factor": 1, "num_workers": 2},
    )
    assert deps == {
        (0, 0): _iter(0),
        (0, 1): _iter(0),
        (0, 2): _consume(0, 0),
        (0, 3): _iter(0),  # consume (0, 1) does not exist
        (0, 4): _iter(0),
        (0, 5): _iter(0),
    }


def test_merge_gives_no_data_edge_to_a_consume_without_a_produce(tmp_path):
    _main_with_sync(tmp_path / "host_rank0.json", epoch_sizes=[2], recipe={"num_workers": 2, "prefetch_factor": 2})
    _worker_with_sync(tmp_path / "host_rank0_l0_i0_w0.json", wid=0, produces=[(0, 0)])
    _worker_with_sync(tmp_path / "host_rank0_l0_i0_w1.json", wid=1, produces=[])
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    consumes = _named(nodes, "batch|dl_kind=consume|")
    assert "inter_thread_dep" in consumes[(0, 0)]
    assert "inter_thread_dep" not in consumes[(0, 1)]


def test_merge_gives_no_prefetch_edge_without_an_iter_marker(tmp_path):
    _write_sync_rank(tmp_path, epoch_sizes=[2], num_workers=2)
    _rewrite(
        tmp_path / "host_rank0.json",
        lambda doc: doc.update(nodes=[n for n in doc["nodes"] if "dl_kind=iter" not in n["name"]]),
    )
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    assert [n.get("inter_thread_dep") for n in _named(nodes, "batch|dl_kind=produce|").values()] == [None, None]
    assert all("inter_thread_dep" in n for n in _named(nodes, "batch|dl_kind=consume|").values())


def test_the_edge_count_is_the_number_of_edges_set():
    def node(node_id, name, parent):
        return {"id": node_id, "name": name, "ctrl_deps": parent}

    nodes = [
        node(1, _iter(0), -1),
        node(2, _consume(0, 0), -1),
        node(3, _consume(0, 1), -1),  # no produce: no data edge
        node(4, _produce(0, 0, 0), -1),
        node(5, "storage_op|op=read", 4),
        node(6, _produce(0, 5, 1), -1),  # no consume of its own: its prefetch edge stays
    ]
    assert trace_merge._pair_batch_sync_edges(nodes, {0: {"num_workers": 2, "prefetch_factor": 2}}, {}) == 3
    by_id = {n["id"]: n for n in nodes}
    assert by_id[2]["inter_thread_dep"] == 5
    assert "inter_thread_dep" not in by_id[3]
    assert by_id[4]["inter_thread_dep"] == 1
    assert by_id[6]["inter_thread_dep"] == 3  # window 4: it waits for consume (0, 1)


def test_a_consume_without_a_seq_gets_no_edge_and_the_merge_passes():
    """A loader that returns batches out of order marks its consume with no seq. A produce keeps its prefetch edge."""

    def node(node_id, name, parent):
        return {"id": node_id, "name": name, "ctrl_deps": parent}

    nodes = [
        node(1, _iter(0), -1),
        node(2, "batch|dl_kind=consume|loader=0|iterator=0", -1),
        node(3, _produce(0, 0, 0), -1),
        node(4, "storage_op|op=read", 3),
    ]
    assert trace_merge._pair_batch_sync_edges(nodes, {0: {"num_workers": 2, "prefetch_factor": 2}}, {}) == 1
    by_id = {n["id"]: n for n in nodes}
    assert "inter_thread_dep" not in by_id[2]
    assert by_id[3]["inter_thread_dep"] == 1


def test_the_edge_count_is_zero_for_a_loader_without_workers():
    nodes = [{"id": 1, "name": _iter(0), "ctrl_deps": -1}, {"id": 2, "name": _produce(0, 0, -1), "ctrl_deps": -1}]
    assert trace_merge._pair_batch_sync_edges(nodes, {0: {"num_workers": 0, "prefetch_factor": None}}, {0: 2}) == 0
    assert "inter_thread_dep" not in nodes[1]


def test_merge_keeps_primary_thread_root_and_folds_handoff(tmp_path):
    """Each worker JSON may contain multiple thread roots (kineto emits one
    per OS thread that fires a RecordFunction — e.g. the DataLoader's
    tensor-handoff thread in addition to the worker's main thread). The
    worker's primary thread stays a canonical thread root (its own parallel
    spine); any secondary thread is renamed so chakra's ``is_root_node`` skips
    it, and reparented under the primary thread root so its subtree folds into
    that worker's spine instead of becoming a disjoint component."""
    _empty_main(tmp_path / "host_rank0.json")
    # Worker JSON with TWO thread roots (main thread + a secondary thread
    # that has its own [pytorch|profiler|execution_trace|thread] node).
    bad = tmp_path / "host_rank0_l0_i0_w0.json"
    bad.write_text(
        json.dumps(
            {
                "schema": "1.1.1-chakra.0.0.4",
                "pid": 100,
                "time": "now",
                "start_ts": 0,
                "finish_ts": 1,
                "nodes": [
                    {"id": 1, "name": _PROC_NAME, "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 2, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                    {
                        "id": 3,
                        "name": "storage_op|op=read|dataset_idx=0",
                        "ctrl_deps": 2,
                        "inputs": {},
                        "outputs": {},
                        "attrs": [],
                    },
                    {"id": 4, "name": _THREAD_NAME, "ctrl_deps": 1, "inputs": {}, "outputs": {}, "attrs": []},
                    {"id": 5, "name": "aten::empty", "ctrl_deps": 4, "inputs": {}, "outputs": {}, "attrs": []},
                ],
            }
        )
    )
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    merged = json.loads(Path(out).read_text())
    nodes = merged["nodes"]

    # Two canonical thread roots survive: the main trace's and the worker's
    # primary thread (each gets its own spine).
    canonical_thread_roots = [n for n in nodes if n["name"] == _THREAD_NAME]
    assert len(canonical_thread_roots) == 2, [(n["id"], n["ctrl_deps"]) for n in canonical_thread_roots]

    # The worker's primary thread root is the canonical thread root parented
    # under the renamed worker_proc.
    wproc_id = next(n["id"] for n in nodes if n["name"] == "[chakra_capture|worker_proc|wid=0]")
    primary = [n for n in canonical_thread_roots if n["ctrl_deps"] == wproc_id]
    assert len(primary) == 1, [n["name"] for n in nodes]

    # Worker's secondary thread is renamed to worker_handoff (not skipped) and
    # folded under the primary thread root so its subtree joins that spine.
    handoffs = [n for n in nodes if n["name"].startswith("[chakra_capture|worker_handoff|wid=0|tid=")]
    assert len(handoffs) == 1, [n["name"] for n in nodes]
    assert handoffs[0]["ctrl_deps"] == primary[0]["id"]


def test_merge_skips_orphan_worker_without_proc_or_thread_root(tmp_path):
    """A pathological worker file lacking the synthetic roots is skipped,
    not crashed. The merged file then equals the main trace."""
    _empty_main(tmp_path / "host_rank0.json")
    bad = tmp_path / "host_rank0_l0_i0_w0.json"
    bad.write_text(
        json.dumps(
            {
                "schema": "x",
                "pid": 0,
                "time": "",
                "start_ts": 0,
                "finish_ts": 0,
                "nodes": [{"id": 1, "name": "junk", "ctrl_deps": -1, "inputs": {}, "outputs": {}, "attrs": []}],
            }
        )
    )
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    merged = json.loads(Path(out).read_text())
    assert len(merged["nodes"]) == 2  # main only — bad worker skipped


def test_merge_preserves_batch_produce_markers(tmp_path):
    """The batch_produce markers are emitted canonical at the source (batch_sync),
    so the merge carries them through unchanged (ids rebased, names/attrs intact) --
    there is no batch-grouping rename at merge time.  With 2 workers x 3 fetches the
    global seqs are the round-robin 0..5, worker 0 producing the even ones."""
    _write_sync_rank(tmp_path, epoch_sizes=[6], num_workers=2)
    out = trace_merge.merge_per_rank(str(tmp_path), 0)
    nodes = json.loads(Path(out).read_text())["nodes"]

    produce = {}
    for n in nodes:
        if n["name"].startswith("batch|dl_kind=produce|"):
            kv = dict(p.split("=") for p in n["name"].split("|")[1:])
            assert kv["loader"] == "0"
            produce[(int(kv["worker_id"]), int(kv["iterator"]), int(kv["seq"]))] = n
    # Task seq goes to worker seq % 2: worker 0 -> even, worker 1 -> odd.
    assert set(produce) == {(0, 0, 0), (1, 0, 1), (0, 0, 2), (1, 0, 3), (0, 0, 4), (1, 0, 5)}


def test_merge_prefetch_uses_recipe_prefetch_factor(tmp_path):
    """The prefetch window uses the loader's real prefetch_factor from the recipe
    marker, not the hardcoded default of 2.  With prefetch_factor=1, num_workers=2
    the window is 2, so batch_produce[K+2] (not [K+4]) waits for consume[K]."""
    deps = _prefetch_deps(
        tmp_path,
        epoch_sizes=[6],
        num_workers=2,
        recipe={"prefetch_factor": 1, "num_workers": 2},
    )
    assert deps == {
        (0, 0): _iter(0),
        (0, 1): _iter(0),
        (0, 2): _consume(0, 0),
        (0, 3): _consume(0, 1),
        (0, 4): _consume(0, 2),
        (0, 5): _consume(0, 3),
    }


def test_merge_prefetch_window_uses_the_recipe_workers_when_a_worker_file_is_missing(tmp_path):
    """The recipe says 2 workers, and only worker 0 left a file. The window stays 1 * 2 = 2, not 1 * 1."""
    _write_sync_rank(tmp_path, epoch_sizes=[4], num_workers=2, recipe={"prefetch_factor": 1, "num_workers": 2})
    (tmp_path / "host_rank0_l0_i0_w1.json").unlink()
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    name_by_id = {n["id"]: n["name"] for n in nodes}
    deps = {k: name_by_id[n["inter_thread_dep"]] for k, n in _named(nodes, "batch|dl_kind=produce|").items()}
    assert deps == {(0, 0): _iter(0), (0, 2): _consume(0, 0)}


def test_merge_prefetch_window_counts_the_worker_files_without_a_recipe(tmp_path):
    """Without a recipe the window is 2 * the number of merged worker files: 4 for 2 files."""
    deps = _prefetch_deps(tmp_path, epoch_sizes=[5], num_workers=2)
    assert deps[(0, 3)] == _iter(0)
    assert deps[(0, 4)] == _consume(0, 0)


@pytest.mark.parametrize(
    ("value", "kind"),
    [(True, "bool"), (5, "uint64"), (0, "uint64"), (-5, "int64"), (1.5, "double"), ("x", "string"), (None, "string")],
)
def test_the_attr_type_follows_the_python_type(value, kind):
    assert trace_merge._infer_chakra_attr_type(value) == kind


def _rewrite(path: Path, edit) -> None:
    """Load the host JSON at ``path``, let ``edit`` change the document, and save it."""
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))


def _node(node_id: int, name: str, ctrl: int) -> dict:
    return {"id": node_id, "name": name, "ctrl_deps": ctrl, "inputs": {}, "outputs": {}, "attrs": []}


def test_merge_rejects_a_worker_marker_that_names_another_worker(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    worker = tmp_path / "host_rank0_l0_i0_w0.json"
    _worker_with_events(worker, n_events=0)
    _rewrite(worker, lambda doc: doc["nodes"].append(_node(3, "batch|dl_kind=getitem|idx=0|worker_id=5|op_id=1", 2)))
    with pytest.raises(ValueError, match="names worker_id=5 but was recorded by the process with worker_id=0"):
        trace_merge.merge_per_rank(str(tmp_path), 0)


def test_merge_rejects_a_main_trace_without_a_process_root(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _rewrite(tmp_path / "host_rank0.json", lambda doc: doc["nodes"].pop(0))
    with pytest.raises(ValueError, match="has no process root"):
        trace_merge.merge_per_rank(str(tmp_path), 0)


def test_merge_ignores_a_file_that_only_looks_like_a_worker_file(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    (tmp_path / "host_rank0_l0_i0_wstray.json").write_text("this is not json")
    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())
    assert len(merged["nodes"]) == 2


def test_merge_skips_a_worker_file_without_nodes(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w0.json", n_events=0)
    _rewrite(tmp_path / "host_rank0_l0_i0_w0.json", lambda doc: doc.update(nodes=[]))
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w1.json", n_events=1)
    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())
    assert len(merged["nodes"]) == 2 + 3  # main, and the roots and the event of worker 1
    assert [n["name"] for n in merged["nodes"] if n["name"].startswith("[chakra_capture|worker_proc|")] == [
        "[chakra_capture|worker_proc|wid=1]"
    ]


def test_merge_keeps_a_negative_parent_of_a_worker_node_as_it_is(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    worker = tmp_path / "host_rank0_l0_i0_w0.json"
    _worker_with_events(worker, n_events=0)

    def edit(doc):
        doc["nodes"][1]["ctrl_deps"] = -1  # the thread root has no parent
        doc["nodes"].append(_node(3, "aten::orphan", -1))

    _rewrite(worker, edit)
    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())
    by_name = {n["name"]: n for n in merged["nodes"]}
    assert by_name["aten::orphan"]["ctrl_deps"] == -1
    assert [n["ctrl_deps"] for n in merged["nodes"] if n["name"] == _THREAD_NAME][1:] == [-1]


def test_merge_all_merges_only_the_ranks_that_have_a_main_file(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _empty_main(tmp_path / "host_rank2.json")
    _worker_with_events(tmp_path / "host_rank1_l0_i0_w0.json")  # rank 1 has a worker file and no main file
    paths = trace_merge.merge_all(str(tmp_path))
    assert [Path(p).name for p in paths] == ["host_rank0_merged.json", "host_rank2_merged.json"]
    assert not (tmp_path / "host_rank1_merged.json").exists()


def test_merge_raises_a_value_error_that_names_a_main_file_that_is_not_json(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    main = tmp_path / "host_rank0.json"
    main.write_text(main.read_text()[:60])
    with pytest.raises(ValueError, match=r"host_rank0\.json") as raised:
        trace_merge.merge_per_rank(str(tmp_path), 0)
    assert isinstance(raised.value.__cause__, json.JSONDecodeError)


def test_merge_skips_a_worker_file_that_is_not_json_and_warns(tmp_path):
    # A worker that died leaves a host file without its closing brackets.
    _empty_main(tmp_path / "host_rank0.json")
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w0.json")
    _worker_with_events(tmp_path / "host_rank0_l0_i0_w1.json", n_events=1)
    broken = tmp_path / "host_rank0_l0_i0_w0.json"
    broken.write_text(broken.read_text()[:60])

    with pytest.warns(UserWarning, match=r"host_rank0_l0_i0_w0\.json.*worker trace is skipped"):
        merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())

    assert [n["name"] for n in merged["nodes"] if n["name"].startswith("[chakra_capture|worker_proc|")] == [
        "[chakra_capture|worker_proc|wid=1]"
    ]
    assert len(merged["nodes"]) == 2 + 3  # main, and the roots and the event of worker 1


def test_recipe_marker_without_a_recipe_field_gives_no_recipe():
    nodes = [{"name": "batch|dl_kind=recipe|loader=0|other=1"}, {"name": "aten::add"}]
    assert trace_merge._recipes_from_nodes(nodes) == {}


def test_merge_times_only_the_complete_events_that_carry_a_record_function_id(tmp_path):
    _timed_trace(tmp_path / "host_rank0.json", rf_id=10, pid=1)
    # An extra host node has an rf_id that kineto has no event for.
    _rewrite(tmp_path / "host_rank0.json", lambda doc: doc["nodes"].append(_node_with_rf_id(4, "aten::mm", 2, 99)))
    (tmp_path / "device_rank0.json").write_text(
        json.dumps(
            {
                "baseTimeNanoseconds": 5_000_000_000,
                "traceEvents": [
                    {"ph": "M", "name": "process_name", "args": {"Record function id": 10, "name": "x"}},
                    {"ph": "X", "name": "no_args", "ts": 7, "dur": 7},
                    {"ph": "X", "name": "no_id", "ts": 8, "dur": 8, "args": {}},
                    {"ph": "X", "name": "aten::empty", "ts": 1000, "dur": 42, "args": {"Record function id": 10}},
                ],
            }
        )
    )
    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())
    by_id = {n["id"]: n for n in merged["nodes"]}
    assert (by_id[3]["ts"], by_id[3]["exclusive_dur"]) == (1000, 42)
    assert "ts" not in by_id[4]
    assert "exclusive_dur" not in by_id[4]


def test_merge_pairs_a_consume_with_the_deepest_descendant_of_its_produce(tmp_path):
    _main_with_sync(tmp_path / "host_rank0.json", epoch_sizes=[1])
    worker = tmp_path / "host_rank0_l0_i0_w0.json"
    _worker_with_sync(worker, wid=0, produces=[(0, 0)])
    # Ids are 3 produce, 4 open, 5 close. Node 6 is a child of open, so it is a grandchild of the produce.
    _rewrite(worker, lambda doc: doc["nodes"].append(_node(6, "storage_op|op=read", 4)))
    merged = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())
    by_name = {n["name"]: n for n in merged["nodes"]}
    consume = by_name[_consume(0, 0)]
    assert consume["inter_thread_dep"] == by_name["storage_op|op=read"]["id"]


# --- two loaders in one process ----------------------------------------------------------


def _loader_nodes(loader: int, first_id: int, consumes: int, produces: int, worker_id: int) -> list[dict]:
    """The marks of one loader's single iterator 0: iter, consumes, and produces that have one child each."""
    nodes = [{"id": first_id, "name": _iter(0, loader), "ctrl_deps": -1}]
    for seq in range(consumes):
        nodes.append({"id": first_id + 1 + seq, "name": _consume(0, seq, loader), "ctrl_deps": -1})
    for seq in range(produces):
        produce_id = first_id + 20 + 2 * seq
        nodes.append({"id": produce_id, "name": _produce(0, seq, worker_id, loader), "ctrl_deps": -1})
        nodes.append({"id": produce_id + 1, "name": "storage_op|op=read", "ctrl_deps": produce_id})
    return nodes


def test_two_loaders_with_the_same_iterator_and_seq_pair_with_their_own_marks():
    """Loader 0 has window 2 (2 workers, prefetch_factor 1). Loader 1 has window 4 (2 workers, prefetch_factor 2)."""
    nodes = _loader_nodes(0, 100, consumes=4, produces=4, worker_id=0) + _loader_nodes(
        1, 200, consumes=4, produces=4, worker_id=1
    )
    recipes = {0: {"num_workers": 2, "prefetch_factor": 1}, 1: {"num_workers": 2, "prefetch_factor": 2}}
    assert trace_merge._pair_batch_sync_edges(nodes, recipes, {}) == 16
    by_id = {n["id"]: n for n in nodes}
    for loader, first_id in ((0, 100), (1, 200)):
        for seq in range(4):
            produce_id = first_id + 20 + 2 * seq
            assert by_id[first_id + 1 + seq]["inter_thread_dep"] == produce_id + 1, (loader, seq)
    # Window 2: produce 2 waits for consume 0 of loader 0. Window 4: produce 2 waits for the iter of loader 1.
    assert by_id[124]["inter_thread_dep"] == 101
    assert by_id[224]["inter_thread_dep"] == 200
    assert by_id[120]["inter_thread_dep"] == 100
    assert by_id[220]["inter_thread_dep"] == 200
    # No edge crosses loaders.
    for node in nodes:
        dependency = node.get("inter_thread_dep")
        if dependency is not None:
            assert dependency // 100 == node["id"] // 100, node


def test_the_first_loader_without_workers_does_not_take_the_edges_of_the_second_loader(tmp_path):
    """The eval loader (loader 0, no workers) runs first. The train loader (loader 1, 2 workers) keeps its edges."""
    eval_recipe = {"num_workers": 0, "prefetch_factor": None}
    train_recipe = {"num_workers": 2, "prefetch_factor": 2}
    names = [_recipe_name(eval_recipe, 0), _iter(0, 0)]
    for seq in range(2):
        names += [_produce(0, seq, -1, 0), _consume(0, seq, 0)]
    names += [_recipe_name(train_recipe, 1), _iter(0, 1)]
    names += [_consume(0, seq, 1) for seq in range(6)]
    _main_with_marks(tmp_path / "host_rank0.json", names)
    for wid in range(2):
        produces = [(0, seq) for seq in range(6) if seq % 2 == wid]
        _worker_with_sync(tmp_path / f"host_rank0_l1_i0_w{wid}.json", wid=wid, produces=produces, loader=1)
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    name_by_id = {n["id"]: n["name"] for n in nodes}

    train_produces = _named(nodes, "batch|dl_kind=produce|", loader=1)
    train_consumes = _named(nodes, "batch|dl_kind=consume|", loader=1)
    assert len(train_consumes) == 6
    for key, consume in train_consumes.items():
        assert consume["inter_thread_dep"] == _last_descendant(nodes, train_produces[key]["id"]), key
    assert {k: name_by_id[n["inter_thread_dep"]] for k, n in train_produces.items()} == {
        (0, 0): _iter(0, 1),
        (0, 1): _iter(0, 1),
        (0, 2): _iter(0, 1),
        (0, 3): _iter(0, 1),
        (0, 4): _consume(0, 0, 1),
        (0, 5): _consume(0, 1, 1),
    }
    for mark in ("consume", "produce", "iter"):
        for n in nodes:
            if n["name"].startswith(f"batch|dl_kind={mark}|loader=0|"):
                assert "inter_thread_dep" not in n, n["name"]


def test_a_loader_without_a_recipe_uses_the_count_of_its_own_worker_files():
    # Loader 1 has no recipe: the recipe of loader 0 does not apply to it.
    recipes = {0: {"num_workers": 0, "prefetch_factor": None}}
    assert trace_merge._pair_batch_sync_edges(_loader_nodes(1, 200, 1, 1, 0), recipes, {1: 2}) == 2
    assert trace_merge._pair_batch_sync_edges(_loader_nodes(1, 200, 1, 1, 0), recipes, {}) == 0


@pytest.mark.parametrize(
    "name",
    [
        "batch|dl_kind=iter|epoch=0|iterator=0",
        "batch|dl_kind=consume|iterator=0|seq=0",
        "batch|dl_kind=consume|iterator=0",
        "batch|dl_kind=produce|iterator=0|seq=0|worker_id=0",
        "batch|dl_kind=consume|loader=0|seq=0",
        "batch|dl_kind=produce|loader=0|seq=0|worker_id=0",
    ],
)
def test_a_batch_mark_without_loader_or_iterator_raises_a_value_error_that_names_it(name):
    nodes = [{"id": 1, "name": name, "ctrl_deps": -1}]
    with pytest.raises(ValueError, match="older than") as excinfo:
        trace_merge._pair_batch_sync_edges(nodes, {}, {0: 2})
    assert name in str(excinfo.value)
    assert "Make the capture again" in str(excinfo.value)


def test_a_recipe_mark_without_a_loader_raises_a_value_error_that_names_it():
    name = "batch|dl_kind=recipe|recipe_b64=e30="
    with pytest.raises(ValueError, match="older than") as excinfo:
        trace_merge._recipes_from_nodes([{"id": 1, "name": name, "ctrl_deps": -1}])
    assert name in str(excinfo.value)


def test_the_merge_raises_a_value_error_for_a_capture_made_before_the_loader_field(tmp_path):
    _write_sync_rank(tmp_path, epoch_sizes=[2], num_workers=2)
    _rewrite(
        tmp_path / "host_rank0.json",
        lambda doc: doc["nodes"].append(_node(99, "batch|dl_kind=consume|iterator=0|seq=0", 2)),
    )
    with pytest.raises(ValueError, match="older than"):
        trace_merge.merge_per_rank(str(tmp_path), 0)


def test_a_batch_name_that_is_not_a_mark_is_ignored():
    nodes = [_node(1, "batch|not a mark", 0)]
    assert trace_merge._batch_marks_by_key(nodes) == ({}, {}, {})


def test_two_marks_with_the_same_key_get_no_edge_and_one_warning_names_the_key():
    nodes = _loader_nodes(0, 100, consumes=2, produces=2, worker_id=0)
    nodes.append({"id": 300, "name": _consume(0, 0, 0), "ctrl_deps": -1})  # a second consume with the key (0, 0, 0)
    nodes.append({"id": 301, "name": _consume(0, 0, 0), "ctrl_deps": -1})  # and a third
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        added = trace_merge._pair_batch_sync_edges(nodes, {0: {"num_workers": 2, "prefetch_factor": 2}}, {})
    assert [str(w.message) for w in caught] == ["two consume markers have the key (0, 0, 0): the key gets no edge"]
    by_id = {n["id"]: n for n in nodes}
    assert all("inter_thread_dep" not in by_id[i] for i in (101, 300, 301))
    assert by_id[102]["inter_thread_dep"] == 123  # the other consume keeps its edge
    assert added == 3  # the data-return edge of consume 1, and the prefetch edges of the 2 produces


def test_a_worker_file_with_the_old_name_raises_a_value_error_that_names_it(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _worker_with_events(tmp_path / "host_rank0_w0.json")
    with pytest.raises(ValueError, match=r"host_rank0_w0\.json") as excinfo:
        trace_merge.merge_per_rank(str(tmp_path), 0)
    assert "capture again" in str(excinfo.value)


def test_an_old_worker_file_of_another_rank_does_not_stop_the_merge_of_this_rank(tmp_path):
    _empty_main(tmp_path / "host_rank0.json")
    _worker_with_events(tmp_path / "host_rank1_w0.json")
    assert Path(trace_merge.merge_per_rank(str(tmp_path), 0)).name == "host_rank0_merged.json"


def test_a_loader_without_a_recipe_counts_the_distinct_worker_ids_of_its_own_files(tmp_path):
    """Loader 0 has 2 iterators of 2 workers: 4 files and 2 worker ids, so its window is 4 with the default
    prefetch_factor 2. Loader 1 has 1 worker file: its window is 2. Neither loader has a recipe."""
    names = [_iter(0, 0)] + [_consume(0, seq, 0) for seq in range(6)]
    names += [_iter(0, 1)] + [_consume(0, seq, 1) for seq in range(4)]
    _main_with_marks(tmp_path / "host_rank0.json", names)
    for iterator in range(2):
        for wid in range(2):
            produces = [(0, seq) for seq in range(6) if seq % 2 == wid] if iterator == 0 else []
            path = tmp_path / f"host_rank0_l0_i{iterator}_w{wid}.json"
            _worker_with_sync(path, wid=wid, produces=produces, loader=0)
    _worker_with_sync(tmp_path / "host_rank0_l1_i0_w0.json", wid=0, produces=[(0, seq) for seq in range(4)], loader=1)
    nodes = json.loads(Path(trace_merge.merge_per_rank(str(tmp_path), 0)).read_text())["nodes"]
    name_by_id = {n["id"]: n["name"] for n in nodes}

    first = _named(nodes, "batch|dl_kind=produce|", loader=0)
    assert name_by_id[first[(0, 3)]["inter_thread_dep"]] == _iter(0, 0)
    assert name_by_id[first[(0, 4)]["inter_thread_dep"]] == _consume(0, 0, 0)
    second = _named(nodes, "batch|dl_kind=produce|", loader=1)
    assert name_by_id[second[(0, 1)]["inter_thread_dep"]] == _iter(0, 1)
    assert name_by_id[second[(0, 2)]["inter_thread_dep"]] == _consume(0, 0, 1)
