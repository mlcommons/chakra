# Copyright (c) 2026 Keysight Technologies, Inc.

"""Child interpreter for the worker and DDP integration tests.

It runs one scenario of the storage capture with real DataLoader worker processes.
It prints one line of JSON as its last line of output. The line tells what the
child observed. The exit code is 0 when the scenario ran as designed, also when
the point of the scenario is an error that the main process caught.

Usage: _capture_child.py SCENARIO OUTPUT_DIR [--init-method URL]

The test modules also import ``run_children`` from here. It starts the children in their own
process groups, so that a hang can kill the DataLoader workers too.
"""

from __future__ import annotations

import argparse
import builtins
import inspect
import io
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import warnings
from contextlib import suppress
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from chakra.src.capture.storage.dataloader_tracker import make_worker_init_fn
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from chakra.src.capture.storage.rank_tracker import install_rank_tracker, uninstall_rank_tracker
from torch.distributed.checkpoint import state_dict_saver
from torch.profiler import ExecutionTraceObserver, ProfilerActivity
from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset, get_worker_info
from torch.utils.data._utils import fetch, worker

NUM_ITEMS = 8
BATCH_SIZE = 2
NUM_WORKERS = 2
BAD_INDEX = 5
DEAD_INDEX = 5
ERROR_TEXT = "chakra test error at index 5"
ITEM_BYTES = 16
# The items of the unbalanced iterable: worker 0 has the first 2, worker 1 has the rest.
UNBALANCED_NUM_ITEMS = 12
# Main creates this file in the output folder when it is inside the consume loop.
SENTINEL_NAME = "main_in_loop"
SENTINEL_WAIT_SECONDS = 30
# The path of this file, for the tests that start it in a child interpreter.
CHILD_PATH = Path(__file__)


def last_json_line(stdout: str) -> Any:
    """Return the JSON value that a child printed on the last line of its output."""
    return json.loads(stdout.strip().splitlines()[-1])


class ItemDataset(Dataset):
    """Read the small file of the index from the ``data`` folder. Return the index as a tensor."""

    def __init__(self, out: Path, num_items: int = NUM_ITEMS) -> None:
        self._data = out / "data"
        self._num_items = num_items

    def __len__(self) -> int:
        return self._num_items

    def __getitem__(self, idx: int) -> torch.Tensor:
        with open(self._data / f"{idx}.bin", "rb") as handle:
            content = handle.read()
        assert len(content) == ITEM_BYTES
        return torch.tensor([idx])


class FailingDataset(ItemDataset):
    """Raise a ValueError for one index."""

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx == BAD_INDEX:
            raise ValueError(ERROR_TEXT)
        return super().__getitem__(idx)


class DyingDataset(ItemDataset):
    """Kill the worker process for one index, but only after main is in the consume loop."""

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx == DEAD_INDEX:
            # Torch raises an error in main at any bytecode when a worker dies. Main must be
            # in the consume loop then, where the scenario catches the error. This wait
            # synchronises the scenario. It is not a retry.
            sentinel = _sentinel(self._data.parent)
            deadline = time.monotonic() + SENTINEL_WAIT_SECONDS
            while not sentinel.exists():
                if time.monotonic() > deadline:
                    raise RuntimeError(f"main did not create {sentinel.name} in {SENTINEL_WAIT_SECONDS} s")
                time.sleep(0.01)
            os._exit(3)
        return super().__getitem__(idx)


class ShardedIterable(IterableDataset):
    """Give each worker its own items, so that no item is produced twice."""

    def __iter__(self):
        info = get_worker_info()
        assert info is not None
        for idx in range(info.id, NUM_ITEMS, info.num_workers):
            yield torch.tensor([idx])


class UnbalancedIterable(IterableDataset):
    """Give worker 0 the items 0 and 1 (1 batch), and worker 1 the items 2 to 11 (5 batches)."""

    def __iter__(self):
        info = get_worker_info()
        assert info is not None
        for idx in range(0, 2) if info.id == 0 else range(2, UNBALANCED_NUM_ITEMS):
            yield torch.tensor([idx])


def _sentinel(out: Path) -> Path:
    return out / SENTINEL_NAME


def _write_items(out: Path) -> None:
    """Write the file of each index. Two ranks write the same content, so each file is replaced as a whole."""
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    for idx in range(NUM_ITEMS):
        temporary = data / f"{idx}.{os.getpid()}.tmp"
        temporary.write_bytes(bytes([idx]) * ITEM_BYTES)
        os.replace(temporary, data / f"{idx}.bin")


def _symbols() -> dict[str, object]:
    """Return every symbol that the capture patches. The patched_symbols fixture of conftest calls this function."""
    symbols = {
        "builtins.open": builtins.open,
        "io.open": io.open,
        "os.open": os.open,
        "os.fsync": os.fsync,
        "os.pread": os.pread,
        "os.pwrite": os.pwrite,
        "torch.save": torch.save,
        "torch.load": torch.load,
        "dcp.save": dcp.save,
        "state_dict_saver.save": state_dict_saver.save,
        "DataLoader.__iter__": DataLoader.__iter__,
        "worker._worker_loop": worker._worker_loop,
        "_MapDatasetFetcher.fetch": fetch._MapDatasetFetcher.fetch,
        "_IterableDatasetFetcher.fetch": fetch._IterableDatasetFetcher.fetch,
    }
    fdatasync = getattr(os, "fdatasync", None)
    if fdatasync is not None:
        symbols["os.fdatasync"] = fdatasync
    return symbols


def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _consume(it: Any, observed: dict[str, Any], *, stop_after: int | None = None, sentinel: Path | None = None) -> None:
    """Read batches from ``it``. Record each item, and an error that the loader raises.

    When ``sentinel`` is given, create that file after the first batch.
    """
    batches = 0
    try:
        for batch in it:
            observed["items"].extend(int(v) for v in batch.flatten())
            batches += 1
            if sentinel is not None and batches == 1:
                sentinel.touch()
            if stop_after is not None and batches >= stop_after:
                break
    except Exception as exc:
        observed["error"] = {"type": type(exc).__name__, "text": str(exc)}
    observed["batches"] += batches


def _capture(
    out: Path,
    dataset: Dataset,
    *,
    persistent: bool = False,
    epochs: int = 1,
    stop_after: int | None = None,
    sampler: Any = None,
    wrap: bool = True,
    sentinel: Path | None = None,
    in_order: bool = True,
    start_method: str = "fork",
    first_iter_in_profiler: bool = False,
    warmup_epoch: bool = False,
) -> dict[str, Any]:
    """Run the capture flow for one process. Return what it observed.

    ``in_order=False`` is passed to the loader only when this torch has the argument.
    The child reports in ``out_of_order`` whether the loader returns batches as they arrive.
    ``first_iter_in_profiler`` makes the first ``iter()`` run inside the profile block: the workers
    then fork while the main profiler is active.
    ``warmup_epoch`` reads one full epoch before the profiler starts. The profiled epoch then
    runs on a new iterator of the same loader. Use it with ``persistent=True``.
    """
    rank = _rank()
    observed: dict[str, Any] = {
        "items": [],
        "batches": 0,
        "error": None,
        "merge_error": None,
        "merge_warnings": [],
        "merged": None,
        "out_of_order": False,
    }
    loader_options: dict[str, Any] = {}
    if not in_order and "in_order" in inspect.signature(DataLoader.__init__).parameters:
        loader_options["in_order"] = False
        observed["out_of_order"] = True
    _write_items(out)
    before = _symbols()
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        loader = DataLoader(
            wrap_dataset(dataset) if wrap else dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            multiprocessing_context=start_method,
            persistent_workers=persistent,
            worker_init_fn=make_worker_init_fn(str(out)),
            **loader_options,
        )
        # Pre-spawn the workers BEFORE the main observer is registered.
        it = None if first_iter_in_profiler else iter(loader)
        if warmup_epoch:
            _consume(it, {"items": [], "batches": 0, "error": None})
            it = None
        et = ExecutionTraceObserver()
        et.register_callback(str(out / f"host_rank{rank}.json"))
        prof = torch.profiler.profile(activities=[ProfilerActivity.CPU], execution_trace_observer=et)
        with prof:
            for epoch in range(epochs):
                if it is None or epoch > 0:
                    it = iter(loader)
                _consume(it, observed, stop_after=stop_after, sentinel=sentinel)
                if observed["error"] is not None:
                    # Reap the workers now, inside the profiler. Torch's SIGCHLD handler can
                    # raise in main until the workers are gone.
                    it._inner._shutdown_workers()
                    break
        prof.export_chrome_trace(str(out / f"device_rank{rank}.json"))
        # Make the workers exit now, so that each one finalizes its files before the merge.
        assert it is not None, "a scenario has at least one epoch"
        it._inner._shutdown_workers()
    finally:
        disable_storage_capture()
    after = _symbols()
    observed["not_restored"] = sorted(name for name, symbol in before.items() if after[name] is not symbol)
    return observed


def _two_loaders(out: Path) -> dict[str, Any]:
    """Run an eval loader without workers, then a train loader with 2 workers, in one process.

    Both loaders read the same items, so their marks have the same (iterator, seq) keys. The eval
    loader gets loader number 0 and the train loader gets 1. Main calls ``iter()`` on the eval
    loader first, then on the train loader (it forks the workers) before the main observer exists.
    The eval loader runs a full pass first, then the train loader.
    """
    rank = _rank()
    observed: dict[str, Any] = {
        "items": [],
        "batches": 0,
        "error": None,
        "merge_error": None,
        "merge_warnings": [],
        "merged": None,
        "out_of_order": False,
        "eval_items": [],
    }
    eval_seen: dict[str, Any] = {"items": [], "batches": 0, "error": None}
    _write_items(out)
    before = _symbols()
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        eval_loader = DataLoader(wrap_dataset(ItemDataset(out)), batch_size=BATCH_SIZE, num_workers=0)
        train_loader = DataLoader(
            wrap_dataset(ItemDataset(out)),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            multiprocessing_context="fork",
            worker_init_fn=make_worker_init_fn(str(out)),
        )
        eval_it = iter(eval_loader)
        # Pre-spawn the workers BEFORE the main observer is registered.
        train_it = iter(train_loader)
        et = ExecutionTraceObserver()
        et.register_callback(str(out / f"host_rank{rank}.json"))
        prof = torch.profiler.profile(activities=[ProfilerActivity.CPU], execution_trace_observer=et)
        with prof:
            _consume(eval_it, eval_seen)
            _consume(train_it, observed)
        prof.export_chrome_trace(str(out / f"device_rank{rank}.json"))
        # Make the workers exit now, so that each one finalizes its files before the merge.
        train_it._inner._shutdown_workers()
    finally:
        disable_storage_capture()
    after = _symbols()
    observed["not_restored"] = sorted(name for name, symbol in before.items() if after[name] is not symbol)
    observed["eval_items"] = eval_seen["items"]
    observed["error"] = observed["error"] or eval_seen["error"]
    return observed


def _two_worker_loaders(out: Path) -> dict[str, Any]:
    """Run two persistent loaders with 2 workers each. Call ``iter()`` on both before the main observer.

    Both loaders read the same items. The loader numbers are 0 and 1. Main then reads the first
    loader to its end, and then the second one, inside the profiler.
    """
    rank = _rank()
    observed: dict[str, Any] = {
        "items": [],
        "batches": 0,
        "error": None,
        "merge_error": None,
        "merge_warnings": [],
        "merged": None,
        "out_of_order": False,
        "second_items": [],
    }
    second_seen: dict[str, Any] = {"items": [], "batches": 0, "error": None}
    _write_items(out)
    before = _symbols()
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        loaders = [
            DataLoader(
                wrap_dataset(ItemDataset(out)),
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                multiprocessing_context="fork",
                persistent_workers=True,
                worker_init_fn=make_worker_init_fn(str(out)),
            )
            for _ in range(2)
        ]
        # Pre-spawn the workers of both loaders BEFORE the main observer is registered.
        first_it, second_it = (iter(loader) for loader in loaders)
        et = ExecutionTraceObserver()
        et.register_callback(str(out / f"host_rank{rank}.json"))
        prof = torch.profiler.profile(activities=[ProfilerActivity.CPU], execution_trace_observer=et)
        with prof:
            _consume(first_it, observed)
            _consume(second_it, second_seen)
        prof.export_chrome_trace(str(out / f"device_rank{rank}.json"))
        # Make the workers exit now, so that each one finalizes its files before the merge.
        first_it._inner._shutdown_workers()
        second_it._inner._shutdown_workers()
    finally:
        disable_storage_capture()
    after = _symbols()
    observed["not_restored"] = sorted(name for name, symbol in before.items() if after[name] is not symbol)
    observed["second_items"] = second_seen["items"]
    observed["error"] = observed["error"] or second_seen["error"]
    return observed


def _merge(out: Path, observed: dict[str, Any]) -> None:
    """Merge the traces. Report the merged files, the error if any, and the text of each warning."""
    from chakra.src.capture.storage.trace_merge import merge_all

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            observed["merged"] = [Path(p).name for p in merge_all(str(out))]
        except Exception as exc:
            observed["merge_error"] = {"type": type(exc).__name__, "text": str(exc)}
    observed["merge_warnings"] = [str(w.message) for w in caught]


def _ddp_capture(out: Path) -> dict[str, Any]:
    """Run the capture flow of one DDP rank. Its sampler gives it its own shard."""
    dataset = ItemDataset(out)
    sampler = DistributedSampler(dataset, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=False)
    observed = _capture(out, dataset, sampler=sampler)
    dist.barrier()
    return observed


_SCENARIOS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "normal": lambda out: _capture(out, ItemDataset(out)),
    "early_stop": lambda out: _capture(out, ItemDataset(out), stop_after=1),
    "persistent": lambda out: _capture(out, ItemDataset(out), persistent=True, epochs=2),
    "getitem_error": lambda out: _capture(out, FailingDataset(out)),
    "worker_dies": lambda out: _capture(out, DyingDataset(out), sentinel=_sentinel(out)),
    "iterable": lambda out: _capture(out, ShardedIterable(), wrap=False),
    # 3 batches on 2 workers, so the second epoch starts on the other worker if the numbers do not restart.
    "odd_epoch": lambda out: _capture(out, ItemDataset(out, num_items=6), persistent=True, epochs=2),
    "unbalanced_iterable": lambda out: _capture(out, UnbalancedIterable(), wrap=False),
    "out_of_order": lambda out: _capture(out, ItemDataset(out), in_order=False),
    "two_loaders": _two_loaders,
    "two_worker_loaders": _two_worker_loaders,
    # The second epoch forks new workers inside the profiler.
    "nonpersistent_two_epochs": lambda out: _capture(out, ItemDataset(out), epochs=2),
    # One full epoch before the profiler starts, then one epoch inside it.
    "warmup_epoch": lambda out: _capture(out, ItemDataset(out), persistent=True, warmup_epoch=True),
    "first_iter_inside_profiler": lambda out: _capture(out, ItemDataset(out), first_iter_in_profiler=True),
    "spawn_workers": lambda out: _capture(out, ItemDataset(out), start_method="spawn"),
    "ddp": _ddp_capture,
}


def _run(scenario: str, out: Path, init_method: str | None) -> dict[str, Any]:
    if scenario not in _SCENARIOS:
        raise SystemExit(f"unknown scenario: {scenario}")
    ddp = scenario == "ddp"
    if ddp:
        assert init_method is not None
        install_rank_tracker()
        dist.init_process_group(
            backend="gloo",
            rank=_rank(),
            world_size=int(os.environ["WORLD_SIZE"]),
            init_method=init_method,
            timeout=timedelta(seconds=60),
        )
    try:
        observed = _SCENARIOS[scenario](out)
    finally:
        if ddp:
            dist.destroy_process_group()
            uninstall_rank_tracker()
    # Each rank of a DDP run merges in the test, after both ranks have ended.
    if not ddp:
        _merge(out, observed)
    observed["scenario"] = scenario
    observed["files"] = sorted(p.name for p in out.iterdir() if p.is_file())
    return observed


class ChildHang(Exception):
    """A child did not end in time. The message holds the output that the children wrote."""


def run_children(
    commands: list[list[str]], *, envs: list[dict[str, str]] | None = None, timeout: float
) -> list[subprocess.CompletedProcess[str]]:
    """Run the commands together, each in its own process group. Return one result for each.

    On a timeout, kill every process group, with the DataLoader workers in it, then raise
    ``ChildHang``. A worker holds the pipes of its child, so a plain ``kill`` can leave
    ``communicate`` waiting for ever.
    """
    processes = [
        subprocess.Popen(
            command,
            env=None if envs is None else envs[i],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        for i, command in enumerate(commands)
    ]
    deadline = time.monotonic() + timeout
    results = []
    try:
        for process in processes:
            stdout, stderr = process.communicate(timeout=max(deadline - time.monotonic(), 0))
            results.append(subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr))
    except subprocess.TimeoutExpired:
        for process in processes:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        rest = []
        try:
            for process in processes:
                rest.append(process.communicate(timeout=10))
        except subprocess.TimeoutExpired:
            raise ChildHang(f"no child ended in {timeout} s, and the children did not end after the kill") from None
        raise ChildHang(f"no child ended in {timeout} s\n(stdout, stderr) of each child:\n{rest!r}") from None
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario")
    parser.add_argument("output_dir")
    parser.add_argument("--init-method", default=None)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        observed = _run(args.scenario, out, args.init_method)
    except Exception:
        traceback.print_exc()
        return 1
    sys.stdout.flush()
    print(json.dumps(observed), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
