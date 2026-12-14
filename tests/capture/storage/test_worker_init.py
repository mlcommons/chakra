# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for make_worker_init_fn and the per-worker profile() entry.

The actual fork-into-worker-process behaviour is exercised in the
integration tests; these unit tests mock ExecutionTraceObserver and
torch.profiler.profile to verify the wiring (path computation, state
stashing, init order).
"""

from __future__ import annotations

import pickle
from unittest.mock import MagicMock

from chakra.src.capture.storage import dataloader_tracker
from chakra.src.capture.storage._state import batch_position, set_rank, set_worker_capture_off


def _patch_for_worker_init(monkeypatch):
    """Mock ExecutionTraceObserver + profile so __call__ doesn't actually
    register C-level state. Returns (fake_et, fake_prof) so tests can
    assert on calls."""
    fake_et = MagicMock()
    fake_prof = MagicMock()
    fake_prof.__enter__ = MagicMock(return_value=fake_prof)
    fake_prof.__exit__ = MagicMock(return_value=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker.ExecutionTraceObserver",
        lambda: fake_et,
    )
    monkeypatch.setattr(
        "torch.profiler.profile",
        lambda *a, **_kw: fake_prof,
    )
    return fake_et, fake_prof


def test_make_worker_init_fn_returns_none_when_dir_is_none():
    assert dataloader_tracker.make_worker_init_fn(None) is None


def test_make_worker_init_fn_returns_callable(tmp_path):
    init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
    assert callable(init)
    assert isinstance(init, dataloader_tracker._WorkerInitFn)


def test_worker_init_fn_is_picklable(tmp_path):
    """DataLoader's spawn / forkserver start methods pickle the
    worker_init_fn. Closures over locals don't pickle; only top-level
    classes do. Round-trip through pickle to verify."""
    init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
    raw = pickle.dumps(init)
    restored = pickle.loads(raw)
    assert isinstance(restored, dataloader_tracker._WorkerInitFn)
    assert callable(restored)


def test_worker_init_fn_registers_observer_at_per_worker_path(
    tmp_path,
    monkeypatch,
):
    fake_et, fake_prof = _patch_for_worker_init(monkeypatch)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", None, raising=False)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", None, raising=False)

    init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
    init(0)  # simulate DataLoader calling our init in a worker

    fake_et.register_callback.assert_called_once()
    args, _ = fake_et.register_callback.call_args
    # In single-process (no DDP) rank defaults to 0.
    assert args[0].endswith("host_rank0_l0_i0_w0.json"), args[0]
    assert tmp_path.as_posix() in args[0]
    fake_prof.__enter__.assert_called_once()


def test_worker_init_fn_includes_rank_in_paths(tmp_path, monkeypatch):
    fake_et, fake_prof = _patch_for_worker_init(monkeypatch)

    set_rank(2)
    try:
        init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
        init(1)
    finally:
        set_rank(None)

    args, _ = fake_et.register_callback.call_args
    assert args[0].endswith("host_rank2_l0_i0_w1.json"), args[0]


def test_worker_init_fn_stashes_profile_globals(tmp_path, monkeypatch):
    """_patched_worker_loop reads _WORKER_PROFILE + _WORKER_DEVICE_PATH
    at finally time. Verify __call__ sets them."""
    fake_et, fake_prof = _patch_for_worker_init(monkeypatch)

    init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
    init(0)

    assert dataloader_tracker._WORKER_PROFILE is fake_prof
    assert dataloader_tracker._WORKER_DEVICE_PATH is not None
    assert dataloader_tracker._WORKER_DEVICE_PATH.endswith("device_rank0_l0_i0_w0.json")


def test_worker_init_fn_sets_worker_id(tmp_path, monkeypatch):
    """Worker_id should be set in thread-local state so the worker's
    chakra_global_metadata region carries it."""
    _patch_for_worker_init(monkeypatch)

    from chakra.src.capture.storage._state import get_worker_id, set_worker_id

    set_worker_id(None)
    init = dataloader_tracker.make_worker_init_fn(str(tmp_path))
    try:
        init(7)
        assert get_worker_id() == 7
    finally:
        set_worker_id(None)


def test_worker_init_fn_names_the_files_by_the_loader_and_the_iterator_of_the_fork(tmp_path, monkeypatch):
    """A forked worker inherits the loader number and the iterator number of the iter() call that made it."""
    fake_et, _ = _patch_for_worker_init(monkeypatch)
    batch_position.loader = 2
    batch_position.iterator = 3

    dataloader_tracker.make_worker_init_fn(str(tmp_path))(1)

    args, _ = fake_et.register_callback.call_args
    assert args[0].endswith("host_rank0_l2_i3_w1.json"), args[0]
    assert dataloader_tracker._WORKER_DEVICE_PATH.endswith("device_rank0_l2_i3_w1.json")


def test_worker_init_fn_does_nothing_when_the_worker_capture_is_off(tmp_path, monkeypatch):
    fake_et, fake_prof = _patch_for_worker_init(monkeypatch)
    monkeypatch.setattr(dataloader_tracker, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dataloader_tracker, "_WORKER_DEVICE_PATH", None)
    out = tmp_path / "out"
    set_worker_capture_off(True)

    dataloader_tracker.make_worker_init_fn(str(out))(0)

    fake_et.register_callback.assert_not_called()
    fake_prof.__enter__.assert_not_called()
    assert dataloader_tracker._WORKER_PROFILE is None
    assert dataloader_tracker._WORKER_DEVICE_PATH is None
    assert not out.exists()
