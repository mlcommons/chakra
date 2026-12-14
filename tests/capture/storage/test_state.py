# Copyright (c) 2026 Keysight Technologies, Inc.

import threading

import pytest
from chakra.src.capture.storage import _emit
from chakra.src.capture.storage._state import (
    capture_suppressed,
    get_backend_hint,
    get_batch_id,
    get_dataset_idx,
    get_target,
    set_batch_id,
    set_dataset_idx,
    set_trace_identity,
    set_worker_id,
    suppress_capture,
)

# Read at import, before the autouse fixture patches it.
_REAL_PROFILER_ACTIVE = _emit._profiler_active


def test_batch_id_default_is_none():
    assert get_batch_id() is None


def test_set_and_get_batch_id():
    set_batch_id(7)
    assert get_batch_id() == 7
    set_batch_id(None)
    assert get_batch_id() is None


def test_dataset_idx_default_is_none():
    assert get_dataset_idx() is None


def test_set_and_get_dataset_idx():
    set_dataset_idx(42)
    try:
        assert get_dataset_idx() == 42
    finally:
        set_dataset_idx(None)


def test_suppress_capture_is_a_context_manager():
    assert capture_suppressed() is False
    with suppress_capture():
        assert capture_suppressed() is True
    assert capture_suppressed() is False


def test_state_is_thread_local():
    # set in a worker thread should not affect main thread's view
    set_batch_id(1)
    assert get_batch_id() == 1

    seen_in_worker: list = []

    def worker():
        seen_in_worker.append(get_batch_id())
        set_batch_id(99)
        seen_in_worker.append(get_batch_id())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen_in_worker == [None, 99]
    assert get_batch_id() == 1
    set_batch_id(None)


@pytest.fixture
def fresh_metadata_flag():
    """Start with no trace identity and no metadata region emitted, as after a new enable. Give the identity back."""
    identity = (get_backend_hint(), get_target())
    set_trace_identity(None, None)
    _emit.reset_global_metadata_flag()
    yield
    set_trace_identity(*identity)
    _emit.reset_global_metadata_flag()


def _call_storage_op_call():
    with _emit.storage_op_call(storage_level="fs", fs_op="read"):
        pass


def _call_emit_fs_op_result():
    _emit.emit_fs_op_result(10)


def _call_emit_checkpoint():
    _emit.emit_checkpoint(uri="file:///a", func="torch.save")


def _call_emit_batch():
    _emit.emit_batch(dl_kind="iter")


def _call_storage_op_region():
    with _emit.storage_op_region(storage_level="fs", fs_op="write"):
        pass


def _call_batch_region():
    with _emit.batch_region(dl_kind="getitem", idx=1):
        pass


def _call_checkpoint_region():
    with _emit.checkpoint_region(uri="file:///a", func="torch.save"):
        pass


_EMITTERS = [
    _call_storage_op_call,
    _call_emit_fs_op_result,
    _call_emit_checkpoint,
    _call_emit_batch,
    _call_storage_op_region,
    _call_batch_region,
    _call_checkpoint_region,
]


@pytest.mark.parametrize("emitter", _EMITTERS)
@pytest.mark.usefixtures("fresh_metadata_flag")
def test_a_suppressed_emit_sends_no_region_and_no_mark(monkeypatch, capture_record_function, recorder, emitter):
    captured = capture_record_function(monkeypatch)
    with suppress_capture():
        emitter()
    assert captured.names() == []
    assert recorder.seen == []


# Not _call_emit_fs_op_result: alone it has no enclosing fs span, so names() raises ValueError in the fold.
@pytest.mark.parametrize("emitter", [e for e in _EMITTERS if e is not _call_emit_fs_op_result])
@pytest.mark.usefixtures("fresh_metadata_flag")
def test_an_emit_that_is_not_suppressed_sends_a_region(monkeypatch, capture_record_function, emitter):
    captured = capture_record_function(monkeypatch)
    emitter()
    assert any(name.split("|")[0] in ("storage_op", "batch", "checkpoint") for name in captured.names())


@pytest.mark.usefixtures("fresh_metadata_flag")
def test_the_metadata_region_carries_the_worker_id(monkeypatch, capture_record_function):
    captured = capture_record_function(monkeypatch)
    set_worker_id(3)
    try:
        _emit.emit_batch(dl_kind="iter")
    finally:
        set_worker_id(None)
    metadata = [name for name in captured.names() if name.startswith("chakra_global_metadata|")]
    assert metadata == ["chakra_global_metadata|worker_id=3"]


@pytest.mark.usefixtures("fresh_metadata_flag")
def test_an_emit_after_a_suppressed_one_still_sends_the_metadata_region(monkeypatch, capture_record_function):
    captured = capture_record_function(monkeypatch)
    set_worker_id(1)
    try:
        with suppress_capture():
            _emit.emit_batch(dl_kind="iter")
        assert captured.names() == []
        _emit.emit_batch(dl_kind="iter")
    finally:
        set_worker_id(None)
    assert captured.names()[0] == "chakra_global_metadata|worker_id=1"


@pytest.mark.usefixtures("fresh_metadata_flag")
def test_no_metadata_region_is_sent_while_no_profiler_is_active_and_the_flag_stays_unset(
    monkeypatch, capture_record_function
):
    captured = capture_record_function(monkeypatch)
    monkeypatch.setattr(_emit, "_profiler_active", lambda: False)
    set_worker_id(2)
    try:
        _emit._ensure_global_metadata_emitted()
        assert captured.names() == []
        assert _emit._local.global_emitted is False
    finally:
        set_worker_id(None)


@pytest.mark.usefixtures("fresh_metadata_flag")
def test_the_metadata_region_is_sent_by_the_first_emit_after_a_profiler_starts(monkeypatch, capture_record_function):
    captured = capture_record_function(monkeypatch)
    active = [False]
    monkeypatch.setattr(_emit, "_profiler_active", lambda: active[0])
    set_worker_id(2)
    try:
        _emit.emit_batch(dl_kind="iter")  # warm-up: no profiler
        active[0] = True
        _emit.emit_batch(dl_kind="iter")
        _emit.emit_batch(dl_kind="iter")
    finally:
        set_worker_id(None)
    metadata = [name for name in captured.names() if name.startswith("chakra_global_metadata|")]
    assert metadata == ["chakra_global_metadata|worker_id=2"]
    assert _emit._local.global_emitted is True


def test_the_profiler_is_active_only_inside_a_profile_block(monkeypatch):
    from torch.profiler import ProfilerActivity, profile

    monkeypatch.setattr(_emit, "_profiler_active", _REAL_PROFILER_ACTIVE)
    assert _emit._profiler_active() is False
    with profile(activities=[ProfilerActivity.CPU]):
        assert _emit._profiler_active() is True
    assert _emit._profiler_active() is False


def test_the_profiler_is_active_in_a_thread_that_did_not_enter_the_profile(monkeypatch):
    from torch.profiler import ProfilerActivity, profile

    monkeypatch.setattr(_emit, "_profiler_active", _REAL_PROFILER_ACTIVE)
    seen = []
    with profile(activities=[ProfilerActivity.CPU]):
        thread = threading.Thread(target=lambda: seen.append(_emit._profiler_active()))
        thread.start()
        thread.join()
    assert seen == [True]
    assert _emit._profiler_active() is False
