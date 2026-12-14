# Copyright (c) 2026 Keysight Technologies, Inc.

"""Run the storage capture with real DataLoader worker processes.

Each test starts ``_capture_child.py`` in a child interpreter. The child runs one
scenario with 2 ``fork`` workers and prints what it saw as the last line of its output.
The test then reads the files that the child wrote.

A hang is a failure: the child gets a time limit and the test fails with the output.
"""

from __future__ import annotations

import json
import multiprocessing
import subprocess
import sys
from pathlib import Path
from typing import Any

import _capture_child
import networkx
import pytest
from chakra.src.capture.storage._patterns import name_worker_id, parse
from chakra.src.capture.storage.storage_pass import StoragePass
from chakra.src.capture.storage.trace_merge import MAIN_PROCESS_WORKER_ID
from chakra.src.converter.pytorch_converter import PyTorchConverter
from chakra.src.host_trace.names import PROCESS_ANNOTATION, THREAD_ANNOTATION

from tests.test_pipeline_outputs import decode_et

_TIMEOUT_SECONDS = 120
_NUM_ITEMS = 8
_NUM_BATCHES = 4
_MAIN_PROCESS = MAIN_PROCESS_WORKER_ID

pytestmark = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason=f"the platform {sys.platform} has no fork start method, and the workers need it",
)


def _run_child(scenario: str, out: Path) -> subprocess.CompletedProcess[str]:
    """Run one scenario in a child interpreter. Return the finished child."""
    command = [sys.executable, str(_capture_child.CHILD_PATH), scenario, str(out)]
    try:
        (done,) = _capture_child.run_children([command], timeout=_TIMEOUT_SECONDS)
    except _capture_child.ChildHang as hang:
        pytest.fail(f"scenario {scenario!r} hung\n{hang}")
    assert done.returncode == 0, f"scenario {scenario!r} exited with {done.returncode}\nstderr:\n{done.stderr}"
    return done


def _run_scenario(scenario: str, out: Path) -> dict[str, Any]:
    """Run one scenario in a child interpreter. Return what the child printed on its last line."""
    return _capture_child.last_json_line(_run_child(scenario, out).stdout)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _marks(nodes: list[dict], dl_kind: str) -> list[dict[str, str]]:
    """Return the fields of every ``batch|dl_kind=<dl_kind>`` marker, in node order."""
    return [fields for node in nodes if (fields := _mark_fields(node, dl_kind)) is not None]


def _mark_fields(node: dict, dl_kind: str) -> dict[str, str] | None:
    """Return the fields of the node when it is a ``batch|dl_kind=<dl_kind>`` marker, else None."""
    parsed = parse(node["name"])
    if parsed is not None and parsed[0] == "batch" and parsed[1].get("dl_kind") == dl_kind:
        return parsed[1]
    return None


def _marks_with_nodes(nodes: list[dict], dl_kind: str) -> list[tuple[dict, dict[str, str]]]:
    """Return each ``batch|dl_kind=<dl_kind>`` node with its fields, in node order."""
    return [(node, fields) for node in nodes if (fields := _mark_fields(node, dl_kind)) is not None]


def _process_ids(nodes: list[dict]) -> set[int]:
    """Return the worker_id of every process that has a node: from the name, or from the stamped attr."""
    ids = set()
    for node in nodes:
        named = name_worker_id(node)
        if named is not None:
            ids.add(named)
            continue
        ids.update(attr["value"] for attr in node["attrs"] if attr["name"] == "worker_id")
    return ids


def _worker_id(node: dict) -> int:
    """Return the worker_id of the process that ran the node: from its name, or from the stamped attr."""
    named = name_worker_id(node)
    if named is not None:
        return named
    (value,) = (attr["value"] for attr in node["attrs"] if attr["name"] == "worker_id")
    return value


def _storage_ops(nodes: list[dict]) -> list[tuple[dict, dict[str, str]]]:
    """Return every ``storage_op`` node with its parsed fields, in node order."""
    found = []
    for node in nodes:
        parsed = parse(node["name"])
        if parsed is not None and parsed[0] == "storage_op":
            found.append((node, parsed[1]))
    return found


_Key = tuple[int, int]  # (iterator, seq)
_PREFETCH_WINDOW = 4  # prefetch_factor 2 * 2 workers


def _by_key(nodes: list[dict], dl_kind: str, loader: int = 0) -> dict[_Key, dict]:
    """Return the ``produce`` or ``consume`` node of each (iterator, seq) key of a loader. A key has one node."""
    found: dict[_Key, dict] = {}
    for node in nodes:
        mark = _mark_fields(node, dl_kind)
        if mark is not None and int(mark["loader"]) == loader:
            key = (int(mark["iterator"]), int(mark["seq"]))
            assert key not in found, f"two {dl_kind} nodes with the key {key}"
            found[key] = node
    return found


def _iter_nodes(nodes: list[dict], loader: int = 0) -> dict[int, dict]:
    """Return the ``iter`` node of each iterator of one loader."""
    return {
        int(m["iterator"]): node
        for node in nodes
        if (m := _mark_fields(node, "iter")) is not None and int(m["loader"]) == loader
    }


def _subtree_ids(nodes: list[dict], root_id: int) -> set[int]:
    """Return the id of the node and the ids of all its descendants."""
    children: dict[int, list[int]] = {}
    for node in nodes:
        children.setdefault(node["ctrl_deps"], []).append(node["id"])
    found, stack = set(), [root_id]
    while stack:
        current = stack.pop()
        found.add(current)
        stack.extend(children.get(current, []))
    return found


def _assert_data_edge(nodes: list[dict], consume: dict, produce: dict) -> None:
    """The consume depends on the last node (the highest id) of the subtree of its produce."""
    subtree = _subtree_ids(nodes, produce["id"])
    assert consume["inter_thread_dep"] == max(subtree)
    assert len(subtree) > 1  # the produce has nodes under it: the edge is not on the mark itself


def _assert_prefetch_edges(nodes: list[dict], loader: int = 0) -> None:
    """Every produce of the loader, also one without a consume, has the prefetch edge that the window rule gives."""
    consumes = _by_key(nodes, "consume", loader)
    iters = _iter_nodes(nodes, loader)
    for (iterator, seq), produce in _by_key(nodes, "produce", loader).items():
        expected = iters[iterator]
        if seq >= _PREFETCH_WINDOW and (iterator, seq - _PREFETCH_WINDOW) in consumes:
            expected = consumes[(iterator, seq - _PREFETCH_WINDOW)]
        assert produce["inter_thread_dep"] == expected["id"], (iterator, seq)


def _worker_file(kind: str, worker: int, loader: int = 0, iterator: int = 0) -> str:
    """Return the name of the host or device file of a worker of rank 0."""
    return f"{kind}_rank0_l{loader}_i{iterator}_w{worker}.json"


def _assert_worker_files_parse(out: Path, loader: int = 0) -> None:
    for kind in ("host", "device"):
        for worker in (0, 1):
            _load(out / _worker_file(kind, worker, loader))


@pytest.mark.integration
def test_normal_run_merges_both_workers(tmp_path):
    seen = _run_scenario("normal", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert seen["batches"] == _NUM_BATCHES
    assert seen["files"] == [
        "device_rank0.json",
        _worker_file("device", 0),
        _worker_file("device", 1),
        "host_rank0.json",
        "host_rank0_l0_i0_w0.json",
        "host_rank0_l0_i0_w1.json",
        "host_rank0_merged.json",
    ]
    _assert_worker_files_parse(tmp_path)

    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS, 0, 1}
    getitems = _marks(nodes, "getitem")
    assert sorted(int(m["idx"]) for m in getitems) == list(range(_NUM_ITEMS))
    # Round robin: batch K goes to worker K mod 2, and a batch has 2 items.
    assert {int(m["idx"]): int(m["worker_id"]) for m in getitems} == {idx: (idx // 2) % 2 for idx in range(_NUM_ITEMS)}
    # One loader in the process: every mark has loader number 0.
    for dl_kind in ("recipe", "iter", "consume", "produce"):
        assert {m["loader"] for m in _marks(nodes, dl_kind)} == {"0"}, dl_kind
    assert [(int(m["iterator"]), int(m["seq"])) for m in _marks(nodes, "consume")] == [
        (0, seq) for seq in range(_NUM_BATCHES)
    ]
    assert sorted((int(m["iterator"]), int(m["seq"])) for m in _marks(nodes, "produce")) == [
        (0, seq) for seq in range(_NUM_BATCHES)
    ]
    assert [(int(m["epoch"]), int(m["iterator"])) for m in _marks(nodes, "iter")] == [(0, 0)]
    assert len(_marks(nodes, "recipe")) == 1

    # Each item is read in its worker: one open, one read and one close of its file. Each worker
    # fetches each of its indexes once, and an item has one read call, so the counts are exact.
    ops = _storage_ops(nodes)
    assert len(ops) == 3 * _NUM_ITEMS
    for idx in range(_NUM_ITEMS):
        mine = [(node, fields) for node, fields in ops if fields["idx"] == str(idx)]
        assert [fields["fs_op"] for _, fields in mine] == ["open", "read", "close"]
        assert {_worker_id(node) for node, _ in mine} == {(idx // 2) % 2}
        assert {fields["pathname"].endswith(f"/data/{idx}.bin") for _, fields in mine} == {True}
        assert mine[1][1]["size_bytes"] == "16"

    # The merge takes the timestamp and the duration of each worker node from the kineto trace
    # of its worker. A storage op runs on the main thread of the worker, so kineto sees it.
    for node, _ in ops:
        assert node["ts"] > 0
        assert node["exclusive_dur"] > 0

    # Each consume mark depends on the last node under its produce: the same batch, in the worker
    # that made it. Its id is not below the id of the produce mark.
    produces = _by_key(nodes, "produce")
    node_by_id = {node["id"]: node for node in nodes}
    for key, consume in _by_key(nodes, "consume").items():
        _assert_data_edge(nodes, consume, produces[key])
        assert _worker_id(node_by_id[consume["inter_thread_dep"]]) == _worker_id(produces[key]) == key[1] % 2
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_early_stop_merges_and_keeps_the_batches_that_main_never_consumed(tmp_path):
    seen = _run_scenario("early_stop", tmp_path)

    assert seen["error"] is None
    assert seen["batches"] == 1
    assert seen["items"] == [0, 1]
    assert seen["not_restored"] == []
    _assert_worker_files_parse(tmp_path)
    main_nodes = _load(tmp_path / "host_rank0.json")["nodes"]
    assert [(int(m["iterator"]), int(m["seq"])) for m in _marks(main_nodes, "consume")] == [(0, 0)]

    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    assert seen["merged"] == ["host_rank0_merged.json"]
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    consumes = _by_key(nodes, "consume")
    produces = _by_key(nodes, "produce")
    # Consume 0 has a data-return edge into its produce subtree. The workers also fetched the
    # batches that main never consumed: their produces are in the trace. How many they fetched
    # before main stopped them depends on timing: the queue holds 4 tasks, and main queues one more
    # after batch 0. So the count is a range, and the rest of the asserts hold for any count.
    assert list(consumes) == [(0, 0)]
    assert (0, 0) in produces
    _assert_data_edge(nodes, consumes[(0, 0)], produces[(0, 0)])
    assert 1 <= len(produces) <= _PREFETCH_WINDOW + 1
    assert all(iterator == 0 for iterator, _ in produces)
    for (_, seq), produce in produces.items():
        assert _worker_id(produce) == seq % 2
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_persistent_workers_keep_one_set_of_files_over_two_epochs(tmp_path):
    seen = _run_scenario("persistent", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    assert seen["batches"] == 2 * _NUM_BATCHES
    assert sorted(seen["items"]) == sorted(list(range(_NUM_ITEMS)) * 2)
    assert [name for name in seen["files"] if "_w" in name] == [
        _worker_file("device", 0),
        _worker_file("device", 1),
        _worker_file("host", 0),
        _worker_file("host", 1),
    ]
    _assert_worker_files_parse(tmp_path)

    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS, 0, 1}
    getitems = _marks(nodes, "getitem")
    assert sorted(int(m["idx"]) for m in getitems) == sorted(list(range(_NUM_ITEMS)) * 2)
    assert [(int(m["epoch"]), int(m["iterator"])) for m in _marks(nodes, "iter")] == [(0, 0), (1, 1)]
    # The numbers restart in each iterator.
    keys = [(iterator, seq) for iterator in range(2) for seq in range(_NUM_BATCHES)]
    assert [(int(m["iterator"]), int(m["seq"])) for m in _marks(nodes, "consume")] == keys
    assert sorted(_by_key(nodes, "produce")) == keys
    assert len(_marks(nodes, "recipe")) == 1
    produces = _by_key(nodes, "produce")
    for key, consume in _by_key(nodes, "consume").items():
        _assert_data_edge(nodes, consume, produces[key])
        assert _worker_id(produces[key]) == key[1] % 2
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_a_warmup_epoch_before_the_profiler_does_not_use_up_the_one_time_marks(tmp_path):
    seen = _run_scenario("warmup_epoch", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    assert seen["batches"] == _NUM_BATCHES

    merged = _load(tmp_path / "host_rank0_merged.json")
    nodes = merged["nodes"]
    assert len(_marks(nodes, "recipe")) == 1
    assert [(int(m["epoch"]), int(m["iterator"])) for m in _marks(nodes, "iter")] == [(1, 1)]
    # Main sends its own metadata node (no worker_id), next to the node of each worker.
    metadata = [
        fields
        for node in nodes
        if (parsed := parse(node["name"])) and parsed[0] == "chakra_global_metadata"
        for fields in [parsed[1]]
    ]
    assert any("worker_id" not in fields for fields in metadata), metadata


@pytest.mark.integration
def test_getitem_error_in_a_worker_reaches_main(tmp_path):
    seen = _run_scenario("getitem_error", tmp_path)

    assert seen["error"]["type"] == "ValueError"
    assert "chakra test error at index 5" in seen["error"]["text"]
    # Index 5 is in batch 2, and worker 0 fetches batch 2.
    assert "Caught ValueError in DataLoader worker process 0" in seen["error"]["text"]
    assert seen["items"] == [0, 1, 2, 3]
    assert seen["not_restored"] == []

    # The worker that raised goes on and finalizes its files, so every file parses.
    _assert_worker_files_parse(tmp_path)
    _load(tmp_path / "host_rank0.json")

    # The merge passes. All 4 tasks were queued at the start, so the workers fetched all 4 batches,
    # also batch 2 that raised and batch 3 behind it. Main consumed batches 0 and 1 only.
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    assert seen["merged"] == ["host_rank0_merged.json"]
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    consumes = _by_key(nodes, "consume")
    produces = _by_key(nodes, "produce")
    assert list(consumes) == [(0, 0), (0, 1)]
    assert sorted(produces) == [(0, seq) for seq in range(_NUM_BATCHES)]
    for key, consume in consumes.items():
        _assert_data_edge(nodes, consume, produces[key])
        assert _worker_id(produces[key]) == key[1] % 2
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_worker_that_dies_raises_in_main_and_does_not_hang(tmp_path):
    seen = _run_scenario("worker_dies", tmp_path)

    assert seen["error"]["type"] == "RuntimeError"
    assert "exited unexpectedly" in seen["error"]["text"]
    # The child kills worker 0 only after main got batch 0 and is in the consume loop. So main
    # gets 1 or 2 batches before the error:
    #   1 batch: main sees the death of worker 0 before it reads batch 1 of worker 1.
    #   2 batches: main reads batch 1 first. Batch 2 is the batch of worker 0 that never comes,
    #     and batch 3 of worker 1 is held back, because the loader gives the batches in order.
    # Batch 0 always comes, so 0 batches cannot occur.
    assert seen["batches"] in (1, 2)
    assert seen["items"] == [0, 1, 2, 3][: 2 * seen["batches"]]
    assert seen["not_restored"] == []

    # Index 5 is in batch 2, and worker 0 fetches it, so worker 0 dies. Its host file has no
    # closing brackets and does not parse, and it wrote no device file. Worker 1 and main finish
    # their files.
    assert _worker_file("device", 0) not in seen["files"]
    with pytest.raises(json.JSONDecodeError):
        _load(tmp_path / _worker_file("host", 0))
    _load(tmp_path / _worker_file("host", 1))
    _load(tmp_path / _worker_file("device", 1))
    _load(tmp_path / "host_rank0.json")

    # The merge skips the file of worker 0 and says so. The rest of the rank is merged.
    assert seen["merge_error"] is None
    assert seen["merged"] == ["host_rank0_merged.json"]
    (warning,) = seen["merge_warnings"]
    assert _worker_file("host", 0) in warning
    assert "worker trace is skipped" in warning
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS, 1}
    produces = _by_key(nodes, "produce")
    # Worker 1 fetches the odd seqs. It has fetched seq 1 for sure when main is in the loop and
    # seq 3 unless main stopped the workers first, so the set is a range.
    assert (0, 1) in produces
    assert {seq for _, seq in produces} <= {1, 3}
    assert all(_worker_id(node) == 1 for node in produces.values())
    # A consume of worker 1 has its data-return edge. A consume of the dead worker 0 has no produce, so no edge.
    consumes = _by_key(nodes, "consume")
    assert len(consumes) == seen["batches"]
    for key, consume in consumes.items():
        if key[1] % 2 == 1:
            _assert_data_edge(nodes, consume, produces[key])
        else:
            assert "inter_thread_dep" not in consume
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_iterable_dataset_pairs_each_consume_with_the_produce_of_its_worker(tmp_path):
    seen = _run_scenario("iterable", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert seen["batches"] == _NUM_BATCHES
    _assert_worker_files_parse(tmp_path)
    _load(tmp_path / "host_rank0.json")

    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    assert seen["merged"] == ["host_rank0_merged.json"]
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    consumes = _by_key(nodes, "consume")
    produces = _by_key(nodes, "produce")
    assert len(consumes) == _NUM_BATCHES
    # Each worker fetches its 2 batches, then fetches once more and gets StopIteration. The fetch
    # patch marks that fetch as a produce, and main never consumes it: 2 produces without a consume.
    assert len(produces) == _NUM_BATCHES + 2
    assert len(set(produces) - set(consumes)) == 2
    assert set(consumes) <= set(produces)
    # Worker w holds the items w, w + 2, ...: an even item came from worker 0 and an odd item from worker 1.
    # Main got the batches in the order of the consume marks, 2 items in each.
    for index, (key, consume) in enumerate(consumes.items()):
        batch_items = seen["items"][2 * index : 2 * index + 2]
        assert len({item % 2 for item in batch_items}) == 1
        assert _worker_id(produces[key]) == batch_items[0] % 2
        _assert_data_edge(nodes, consume, produces[key])
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_odd_epochs_of_persistent_workers_pair_by_iterator_and_seq(tmp_path):
    seen = _run_scenario("odd_epoch", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["batches"] == 6
    assert sorted(seen["items"]) == sorted(list(range(6)) * 2)
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    keys = [(iterator, seq) for iterator in range(2) for seq in range(3)]
    consumes = _by_key(nodes, "consume")
    produces = _by_key(nodes, "produce")
    assert sorted(consumes) == sorted(produces) == keys
    # A guess that counts over the life of the worker would give worker 0 the seqs 0, 2, 4, 6 in
    # a row, and so would number the second epoch wrong. The numbers restart in each iterator:
    # task seq goes to worker seq % 2 in both epochs, and a batch has the items 2 * seq and 2 * seq + 1.
    getitems = _marks_with_nodes(nodes, "getitem")
    for key, consume in consumes.items():
        _assert_data_edge(nodes, consume, produces[key])
        assert _worker_id(produces[key]) == key[1] % 2
        subtree = _subtree_ids(nodes, produces[key]["id"])
        assert sorted(int(m["idx"]) for node, m in getitems if node["id"] in subtree) == [2 * key[1], 2 * key[1] + 1]
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_unbalanced_iterable_pairs_each_consume_with_the_worker_that_made_its_items(tmp_path):
    seen = _run_scenario("unbalanced_iterable", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == list(range(_capture_child.UNBALANCED_NUM_ITEMS))
    assert seen["batches"] == 6
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    consumes = _by_key(nodes, "consume")
    produces = _by_key(nodes, "produce")
    assert len(consumes) == 6
    assert set(consumes) <= set(produces)
    # Worker 0 has the items 0 and 1: 1 batch. Worker 1 has the items 2 to 11: 5 batches. After
    # worker 0 ends, it gets no more tasks, so the task indexes that worker 1 gets after that are
    # not the indexes of a round robin (a count of the fetches of each worker would number the
    # last batches of worker 1 wrong). The test does not fix the seqs, because they depend on
    # when main sees the end of worker 0. It checks the owner of each batch through its
    # items instead: the item values that main received (2 in each batch, in the order of the consume
    # marks) and the worker_id that the produce carries.
    for index, (key, consume) in enumerate(consumes.items()):
        batch_items = seen["items"][2 * index : 2 * index + 2]
        owner = 0 if batch_items[0] < 2 else 1
        assert [item < 2 for item in batch_items] == [owner == 0] * 2
        assert _worker_id(produces[key]) == owner
        _assert_data_edge(nodes, consume, produces[key])
    assert sorted(_worker_id(produces[key]) for key in consumes) == [0, 1, 1, 1, 1, 1]
    _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_a_loader_that_is_not_in_order_has_no_data_edge_on_its_consumes(tmp_path):
    seen = _run_scenario("out_of_order", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["batches"] == _NUM_BATCHES
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))  # every item reaches main once
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    consumes = _marks_with_nodes(nodes, "consume")
    assert len(consumes) == _NUM_BATCHES
    produces = _by_key(nodes, "produce")
    assert sorted(produces) == [(0, seq) for seq in range(_NUM_BATCHES)]
    if seen["out_of_order"]:
        # A torch with in_order=False: the loader returns batches as they arrive, so a consume has no seq.
        assert all("seq" not in fields for _, fields in consumes)
        assert all("inter_thread_dep" not in node for node, _ in consumes)
        # The 4 batches fit in the prefetch window: each produce waits for the iter marker.
        iter_id = _iter_nodes(nodes)[0]["id"]
        assert all(produce["inter_thread_dep"] == iter_id for produce in produces.values())
    else:
        # A torch without the argument always returns batches in order: the normal rules hold.
        by_key = _by_key(nodes, "consume")
        assert sorted(by_key) == sorted(produces)
        for key, consume in by_key.items():
            _assert_data_edge(nodes, consume, produces[key])
        _assert_prefetch_edges(nodes)


@pytest.mark.integration
def test_two_loaders_in_one_process_keep_their_own_edges(tmp_path):
    seen = _run_scenario("two_loaders", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["eval_items"]) == sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    assert seen["merged"] == ["host_rank0_merged.json"]
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    # Loader 0 is the eval loader (no workers), loader 1 is the train loader (2 workers). Both
    # write the keys (0, 0) to (0, 3). The eval marks come first in the trace.
    assert sorted(int(m["loader"]) for m in _marks(nodes, "recipe")) == [0, 1]
    keys = [(0, seq) for seq in range(_NUM_BATCHES)]
    for dl_kind in ("consume", "produce"):
        for loader in (0, 1):
            assert sorted(_by_key(nodes, dl_kind, loader)) == keys, (dl_kind, loader)
    eval_consumes = _by_key(nodes, "consume", 0)
    eval_produces = _by_key(nodes, "produce", 0)
    train_consumes = _by_key(nodes, "consume", 1)
    train_produces = _by_key(nodes, "produce", 1)
    assert [_worker_id(node) for node in eval_produces.values()] == [_MAIN_PROCESS] * _NUM_BATCHES

    # Every train consume has its data-return edge into the produce subtree of the train loader,
    # in the worker that made the batch.
    node_by_id = {node["id"]: node for node in nodes}
    for key, consume in train_consumes.items():
        _assert_data_edge(nodes, consume, train_produces[key])
        assert _worker_id(node_by_id[consume["inter_thread_dep"]]) == _worker_id(train_produces[key]) == key[1] % 2
    _assert_prefetch_edges(nodes, loader=1)

    # The eval loader has no workers: none of its nodes has an edge, and no edge points at one of them.
    eval_ids = {
        node["id"] for node in (*eval_consumes.values(), *eval_produces.values(), *_iter_nodes(nodes, 0).values())
    }
    assert all("inter_thread_dep" not in node_by_id[i] for i in eval_ids)
    edges = {node["id"]: node["inter_thread_dep"] for node in nodes if "inter_thread_dep" in node}
    train_ids = {node["id"] for node in (*train_consumes.values(), *train_produces.values())}
    assert set(edges) == train_ids
    assert not set(edges.values()) & eval_ids


_PROFILER_WARNING = "forked while the profiler was active"


def _assert_no_worker_data(nodes: list[dict], iterator: int) -> None:
    """The iterator has consume marks without an edge, and no produce marks."""
    consumes = [fields for fields in _marks(nodes, "consume") if int(fields["iterator"]) == iterator]
    assert len(consumes) == _NUM_BATCHES
    assert not [fields for fields in _marks(nodes, "produce") if int(fields["iterator"]) == iterator]
    for node, fields in _marks_with_nodes(nodes, "consume"):
        if int(fields["iterator"]) == iterator:
            assert "inter_thread_dep" not in node


@pytest.mark.integration
def test_workers_that_fork_in_the_second_epoch_record_nothing_and_warn(tmp_path):
    done = _run_child("nonpersistent_two_epochs", tmp_path)
    seen = _capture_child.last_json_line(done.stdout)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert seen["batches"] == 2 * _NUM_BATCHES
    assert sorted(seen["items"]) == sorted(list(range(_NUM_ITEMS)) * 2)
    assert done.stderr.count(_PROFILER_WARNING) == _capture_child.NUM_WORKERS  # one for each worker
    # The workers of the second epoch forked with the profiler active: they wrote no file, and
    # they did not write into the main trace. The workers of the first epoch wrote their files.
    assert [name for name in seen["files"] if "_w" in name] == [
        _worker_file("device", 0),
        _worker_file("device", 1),
        _worker_file("host", 0),
        _worker_file("host", 1),
    ]
    _load(tmp_path / "host_rank0.json")
    _assert_worker_files_parse(tmp_path)

    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    produces = _by_key(nodes, "produce")
    # Iterator 0 has its data edge on every consume. Iterator 1 has consume marks without an edge.
    consumes = _by_key(nodes, "consume")
    assert sorted(consumes) == [(iterator, seq) for iterator in range(2) for seq in range(_NUM_BATCHES)]
    for key, consume in consumes.items():
        if key[0] == 0:
            _assert_data_edge(nodes, consume, produces[key])
    _assert_no_worker_data(nodes, 1)


@pytest.mark.integration
def test_workers_of_the_first_iter_in_the_profiler_record_nothing_and_warn(tmp_path):
    done = _run_child("first_iter_inside_profiler", tmp_path)
    seen = _capture_child.last_json_line(done.stdout)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert done.stderr.count(_PROFILER_WARNING) == _capture_child.NUM_WORKERS  # one for each worker
    assert [name for name in seen["files"] if "_w" in name] == []
    _load(tmp_path / "host_rank0.json")

    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    assert _process_ids(nodes) == {_MAIN_PROCESS}
    _assert_no_worker_data(nodes, 0)


@pytest.mark.integration
def test_two_loaders_with_workers_keep_their_own_worker_files(tmp_path):
    seen = _run_scenario("two_worker_loaders", tmp_path)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == sorted(seen["second_items"]) == list(range(_NUM_ITEMS))
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    host_files = sorted(name for name in seen["files"] if name.startswith("host_rank0_l"))
    assert host_files == [_worker_file("host", worker, loader) for loader in range(2) for worker in range(2)]
    for loader in range(2):
        _assert_worker_files_parse(tmp_path, loader)

    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    keys = [(0, seq) for seq in range(_NUM_BATCHES)]
    for loader in range(2):
        produces = _by_key(nodes, "produce", loader)
        consumes = _by_key(nodes, "consume", loader)
        assert sorted(produces) == sorted(consumes) == keys, loader
        for key, consume in consumes.items():
            _assert_data_edge(nodes, consume, produces[key])
            assert _worker_id(produces[key]) == key[1] % 2
        _assert_prefetch_edges(nodes, loader)


@pytest.mark.integration
def test_spawn_workers_record_nothing_and_warn(tmp_path):
    done = _run_child("spawn_workers", tmp_path)
    seen = _capture_child.last_json_line(done.stdout)

    assert seen["error"] is None
    assert seen["not_restored"] == []
    assert sorted(seen["items"]) == list(range(_NUM_ITEMS))
    assert done.stderr.count("supports only the fork start method") == _capture_child.NUM_WORKERS  # one for each worker
    assert [name for name in seen["files"] if "_w" in name] == []
    assert seen["merge_error"] is None
    assert seen["merge_warnings"] == []
    nodes = _load(tmp_path / "host_rank0_merged.json")["nodes"]
    _assert_no_worker_data(nodes, 0)


# The converter removes the process root and the worker_proc nodes (they have no data dependency). It keeps the
# ctrl_deps of their children, so those ctrl_deps name a node that is not in the file.
_REMOVED_ROOT_PREFIXES = (PROCESS_ANNOTATION, "[chakra_capture|worker_proc")


def _converted_worker_id(node: dict) -> int:
    """Return the worker_id attribute of a node of a converted file. The converter types it int64 or uint64."""
    (attr,) = (a for a in node["attr"] if a["name"] == "worker_id")
    return int(attr.get("int64_val", attr.get("uint64_val")))


def _dependency_graph(nodes: list[dict]) -> tuple[networkx.DiGraph, list[tuple[int, str, int]]]:
    """Return the graph of a converted file and its dangling dependencies.

    The graph has one node for each file node and an edge dep -> node for each ctrl_deps and data_deps entry that
    names a file node. A dangling dependency is (node id, field, dependency id) of an entry that names no file node.
    """
    ids = {int(node["id"]) for node in nodes}
    graph = networkx.DiGraph()
    graph.add_nodes_from(ids)
    dangling = []
    for node in nodes:
        for field in ("ctrl_deps", "data_deps"):
            for dep in map(int, node.get(field, [])):
                if dep in ids:
                    graph.add_edge(dep, int(node["id"]), field=field)
                else:
                    dangling.append((int(node["id"]), field, dep))
    return graph, dangling


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["normal", "two_worker_loaders"])
def test_converted_merged_trace_is_one_acyclic_graph_with_cross_process_edges(scenario, tmp_path):
    """Convert the merged trace of a real capture with the storage pass. Check the dependency graph of the .et file.

    The graph has an edge for each ctrl_deps and data_deps entry. The test checks that:
    - no data_deps entry names a missing node, and a ctrl_deps entry names a missing node only when the node that
      has the entry is a thread root and the missing node is a removed root (a process root or a worker_proc node);
    - the graph of ctrl_deps and data_deps has no cycle;
    - the graph of the data_deps edges only (all nodes kept) is one weakly connected component, because a simulator
      follows only data_deps;
    - the main process has a data_deps entry that names a node of each worker (the batch edge), and each worker has
      one that names a node of the main process: the worker ids seen in each direction are {0, 1}. A node is of a
      worker when its worker_id attribute is not the main process id.
    """
    _run_scenario(scenario, tmp_path)
    merged = tmp_path / "host_rank0_merged.json"
    et = tmp_path / "merged.et"
    PyTorchConverter().convert(str(merged), str(et), False, passes=[StoragePass()])
    nodes = decode_et(et)["nodes"]
    graph, dangling = _dependency_graph(nodes)

    names = {int(n["id"]): n["name"] for n in nodes}
    removed = {n["id"] for n in _load(merged)["nodes"] if n["name"].startswith(_REMOVED_ROOT_PREFIXES)}
    bad = [d for d in dangling if d[1] == "data_deps" or names[d[0]] != THREAD_ANNOTATION or d[2] not in removed]
    assert bad == []
    assert networkx.is_directed_acyclic_graph(graph)
    data_graph = networkx.DiGraph([(u, v) for u, v, f in graph.edges(data="field") if f == "data_deps"])
    data_graph.add_nodes_from(graph)
    components = sorted(networkx.weakly_connected_components(data_graph), key=len, reverse=True)
    assert len(components) == 1, [(len(c), sorted(names[i] for i in c)[:3]) for c in components]

    process = {int(n["id"]): _converted_worker_id(n) for n in nodes}
    data_edges = [(u, v) for u, v in data_graph.edges]
    main_on_worker = {process[u] for u, v in data_edges if process[u] != _MAIN_PROCESS and process[v] == _MAIN_PROCESS}
    worker_on_main = {process[v] for u, v in data_edges if process[u] == _MAIN_PROCESS and process[v] != _MAIN_PROCESS}
    assert main_on_worker == {0, 1}
    assert worker_on_main == {0, 1}
