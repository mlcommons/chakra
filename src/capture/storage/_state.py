# Copyright (c) 2026 Keysight Technologies, Inc.

"""Thread-local state used across overlay hooks."""

from __future__ import annotations

import itertools as _itertools
import threading
from contextlib import contextmanager
from typing import Iterator

_local = threading.local()


def _ensure() -> None:
    if not hasattr(_local, "batch_id"):
        _local.batch_id = None
    if not hasattr(_local, "dataset_idx"):
        _local.dataset_idx = None
    if not hasattr(_local, "suppressed_depth"):
        _local.suppressed_depth = 0
    if not hasattr(_local, "checkpoint_depth"):
        _local.checkpoint_depth = 0
    if not hasattr(_local, "rank"):
        _local.rank = None
    if not hasattr(_local, "world_size"):
        _local.world_size = None
    if not hasattr(_local, "worker_id"):
        _local.worker_id = None


def set_batch_id(v: int | None) -> None:
    _ensure()
    _local.batch_id = v


def get_batch_id() -> int | None:
    _ensure()
    return _local.batch_id


def set_dataset_idx(v: int | None) -> None:
    _ensure()
    _local.dataset_idx = v


def get_dataset_idx() -> int | None:
    _ensure()
    return _local.dataset_idx


def capture_suppressed() -> bool:
    _ensure()
    return _local.suppressed_depth > 0


@contextmanager
def suppress_capture() -> Iterator[None]:
    _ensure()
    _local.suppressed_depth += 1
    try:
        yield
    finally:
        _local.suppressed_depth -= 1


def in_checkpoint() -> bool:
    """Return True while a checkpoint_region is open on this thread."""
    _ensure()
    return _local.checkpoint_depth > 0


@contextmanager
def checkpoint_scope() -> Iterator[None]:
    """
    Mark the calling thread as being inside a checkpoint save.

    Thread-local, and the DCP writer runs its write loop on the calling thread at
    its default thread_count=1, so the writes a save issues see the scope that
    save opened.
    """
    _ensure()
    _local.checkpoint_depth += 1
    try:
        yield
    finally:
        _local.checkpoint_depth -= 1


def set_rank(v: int | None) -> None:
    _ensure()
    _local.rank = v


def get_rank() -> int | None:
    _ensure()
    return _local.rank


def set_world_size(v: int | None) -> None:
    _ensure()
    _local.world_size = v


def get_world_size() -> int | None:
    _ensure()
    return _local.world_size


def set_worker_id(v: int | None) -> None:
    _ensure()
    _local.worker_id = v


def get_worker_id() -> int | None:
    _ensure()
    return _local.worker_id


# Module-local op_id counter — assigned to each storage_op_region, batch_region
# and checkpoint_region call.
# Process-local; workers fork after this is initialized so each worker
# starts fresh from whatever value the parent had at fork time. Workers and
# main never share IDs because (worker_id, op_id) is the key a mark listener
# should use, not op_id alone.
_op_id_counter = _itertools.count()


def next_op_id() -> int:
    return next(_op_id_counter)


# Process-wide trace identity set by enable_storage_capture. Not thread-local:
# every thread of the process writes the same backend hint and target.
_backend_hint: str | None = None
_target: str | None = None


def set_trace_identity(backend_hint: str | None, target: str | None) -> None:
    global _backend_hint, _target
    _backend_hint = backend_hint
    _target = target


def get_backend_hint() -> str | None:
    return _backend_hint


def get_target() -> str | None:
    return _target


# True in a DataLoader worker that records no storage data. The worker loop sets it. Process-wide, not
# thread-local: a worker process has one capture state.
_worker_capture_off = False


def set_worker_capture_off(v: bool) -> None:
    global _worker_capture_off
    _worker_capture_off = v


def worker_capture_off() -> bool:
    return _worker_capture_off


class BatchPosition:
    """
    The process-local numbers of the batch that this process fetches now.

    A worker gets the iterator number and the task index from its index queue wrapper.
    Main sets all three before each ``next()`` of a loader without workers. Main also sets
    the loader number and the iterator number before ``iter()``: torch forks the workers
    inside ``iter()``, and a forked worker inherits them. A worker serves one loader for
    its whole life, so it keeps the loader number. ``loader_count`` is the count of loaders
    that called ``iter()`` in this process. Not thread-local.
    """

    __slots__ = ("loader", "iterator", "task", "loader_count")

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.loader = 0
        self.iterator = 0
        self.task = 0
        self.loader_count = 0


batch_position = BatchPosition()
