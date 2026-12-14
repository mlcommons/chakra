# Copyright (c) 2026 Keysight Technologies, Inc.

"""Run the storage capture on a real 2-rank DDP group (gloo, CPU) with real DataLoader workers.

The test starts one child interpreter for each rank, at the same time. Both ranks write
into the same folder. The parent merges each rank after both children have ended.
"""

from __future__ import annotations

import base64
import json
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

import _capture_child
import pytest
from chakra.src.capture.storage._patterns import KIND_GLOBAL_METADATA, parse
from chakra.src.capture.storage.trace_merge import merge_per_rank

_TIMEOUT_SECONDS = 180
_WORLD_SIZE = 2
_NUM_ITEMS = 8

pytestmark = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason=f"the platform {sys.platform} has no fork start method, and the workers need it",
)


def _run_ranks(out: Path, init_method: str) -> list[dict[str, Any]]:
    """Start both ranks together. Return what each rank printed on its last line."""
    commands = [
        [sys.executable, str(_capture_child.CHILD_PATH), "ddp", str(out), "--init-method", init_method]
    ] * _WORLD_SIZE
    envs = [{**os.environ, "RANK": str(rank), "WORLD_SIZE": str(_WORLD_SIZE)} for rank in range(_WORLD_SIZE)]
    try:
        done = _capture_child.run_children(commands, envs=envs, timeout=_TIMEOUT_SECONDS)
    except _capture_child.ChildHang as hang:
        pytest.fail(f"the ranks hung\n{hang}")
    seen = []
    for rank, result in enumerate(done):
        assert result.returncode == 0, f"rank {rank} exited with {result.returncode}\nstderr:\n{result.stderr}"
        seen.append(_capture_child.last_json_line(result.stdout))
    return seen


def _global_metadata(path: Path) -> list[dict[str, str]]:
    """Return the rank and the world size of each ``chakra_global_metadata`` node of a host file."""
    found = []
    for node in json.loads(path.read_text())["nodes"]:
        parsed = parse(node["name"])
        if parsed is not None and parsed[0] == KIND_GLOBAL_METADATA:
            found.append({key: parsed[1].get(key, "") for key in ("rank", "world_size")})
    return found


def _batch_marks(merged: Path, dl_kind: str) -> list[dict[str, str]]:
    """Return the fields of every ``batch|dl_kind=<dl_kind>`` marker of a merged trace, in node order."""
    found = []
    for node in json.loads(merged.read_text())["nodes"]:
        parsed = parse(node["name"])
        if parsed is not None and parsed[0] == "batch" and parsed[1].get("dl_kind") == dl_kind:
            found.append(parsed[1])
    return found


def _recipe(merged: Path) -> dict[str, Any]:
    """Read the recipe from the one recipe marker of a merged trace."""
    (marker,) = _batch_marks(merged, "recipe")
    return json.loads(base64.b64decode(marker["recipe_b64"]))


@pytest.mark.integration
def test_two_ranks_write_and_merge_their_own_traces(tmp_path):
    out = tmp_path / "out"
    init_method = f"file://{tmp_path / 'rendezvous'}"

    seen = _run_ranks(out, init_method)

    for rank in range(_WORLD_SIZE):
        assert seen[rank]["error"] is None
        assert seen[rank]["not_restored"] == []
        for name in (
            f"host_rank{rank}.json",
            f"host_rank{rank}_l0_i0_w0.json",
            f"host_rank{rank}_l0_i0_w1.json",
        ):
            # The rank tracker sets the rank and the world size. The main file and each worker file
            # say so in their metadata region. A worker gets the rank from the main process.
            assert _global_metadata(out / name) == [{"rank": str(rank), "world_size": str(_WORLD_SIZE)}], name
    # The ranks share the sampler. Rank r gets the indexes r, r + 2, r + 4, ...
    assert seen[0]["items"] == [0, 2, 4, 6]
    assert seen[1]["items"] == [1, 3, 5, 7]
    assert sorted(seen[0]["items"] + seen[1]["items"]) == list(range(_NUM_ITEMS))

    for rank in range(_WORLD_SIZE):
        merged = Path(merge_per_rank(str(out), rank))
        assert merged.name == f"host_rank{rank}_merged.json"
        # The trace of rank r holds the items of its own shard, and nothing else.
        assert sorted(int(m["idx"]) for m in _batch_marks(merged, "getitem")) == seen[rank]["items"]
        # A rank has 4 items: 2 batches, one for each worker. Each consume pairs with the produce of
        # the same (loader, iterator, seq), and the numbers start at 0 on each rank.
        assert {m["loader"] for m in _batch_marks(merged, "consume") + _batch_marks(merged, "produce")} == {"0"}
        keys = [("0", "0"), ("0", "1")]
        assert [(m["iterator"], m["seq"]) for m in _batch_marks(merged, "consume")] == keys
        assert sorted((m["iterator"], m["seq"], m["worker_id"]) for m in _batch_marks(merged, "produce")) == [
            ("0", "0", "0"),
            ("0", "1", "1"),
        ]
        nodes = json.loads(merged.read_text())["nodes"]
        consumes = [n for n in nodes if "dl_kind=consume|" in n["name"]]
        assert len(consumes) == 2
        assert all("inter_thread_dep" in n for n in consumes)
        assert _recipe(merged) == {
            "batch_size": 2,
            "num_workers": 2,
            "prefetch_factor": 2,
            "dataset_type": "ItemDataset",
            "pin_memory": False,
            "world_size": _WORLD_SIZE,
            "sampler_type": "DistributedSampler",
            "sampler_shuffle": False,
            "sampler_seed": 0,
            "sampler_drop_last": False,
        }
