# Copyright (c) 2026 Keysight Technologies, Inc.

"""_patched_worker_loop must only finalize a worker's OWN ETObserver.

When a framework builds its own DataLoader with num_workers>0 and does NOT
install our worker_init_fn (e.g. NeMo/Megatron), the forked workers inherit
the main process's ETObserver. If the worker-loop wrapper then calls the
ET-observer C primitives, it dumps that inherited observer into the main
process's host JSON — appending a second partial trace after the main
process's own dump, which fails to parse with "Extra data". So the
finalize is gated on the worker having registered its own profile.
"""

import chakra.src.capture.storage.dataloader_tracker as dlt
import pytest
from chakra.src.capture.storage import _state


def _wire(monkeypatch):
    calls = []
    monkeypatch.setattr(dlt, "_disable_execution_trace_observer", lambda: calls.append("disable"))
    monkeypatch.setattr(dlt, "_remove_execution_trace_observer", lambda: calls.append("remove"))
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: "ret")
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: False)  # a test of an active profiler patches it again
    return calls


def test_inherited_observer_not_finalized(monkeypatch):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    ret = dlt._patched_worker_loop()
    assert ret == "ret"
    assert calls == []  # must NOT touch the inherited main-process observer


def test_own_observer_is_finalized(monkeypatch):
    calls = _wire(monkeypatch)

    class _FakeProf:
        def stop_trace(self):
            pass

        def export_chrome_trace(self, path):
            pass

    monkeypatch.setattr(dlt, "_WORKER_PROFILE", _FakeProf())
    monkeypatch.setattr(dlt, "_WORKER_DEVICE_PATH", None)
    dlt._patched_worker_loop()
    assert calls == ["disable", "remove"]


def test_worker_that_inherits_an_active_profiler_turns_its_capture_off(monkeypatch):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: True)
    loop_args = []
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", lambda *a, **k: loop_args.append((a, k)) or "ret")
    with pytest.warns(RuntimeWarning, match="forked while the profiler was active") as caught:
        ret = dlt._patched_worker_loop("dataset", "index_queue")
    assert ret == "ret"
    assert len(caught) == 1
    assert "persistent_workers=True" in str(caught[0].message)
    # It disables the inherited observer so that it stops writing into the main trace. It never removes it.
    assert calls == ["disable"]
    assert _state.worker_capture_off() is True
    assert len(loop_args) == 1  # the loop still runs


def test_worker_without_an_active_profiler_keeps_its_capture_on(monkeypatch, recwarn):
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dlt._emit, "_profiler_active", lambda: False)
    dlt._patched_worker_loop()
    assert calls == []
    assert _state.worker_capture_off() is False
    assert not recwarn.list


def test_spawned_worker_runs_the_torch_loop_and_turns_its_capture_off(monkeypatch):
    """In a spawned child the module is new: it has no original loop. The torch loop is the original there."""
    calls = _wire(monkeypatch)
    monkeypatch.setattr(dlt, "_ORIG_WORKER_LOOP", None)
    monkeypatch.setattr(dlt, "_WORKER_PROFILE", None)
    seen = []
    monkeypatch.setattr(dlt._torch_worker_mod, "_worker_loop", lambda *a, **k: seen.append((a, k)) or "torch loop")
    with pytest.warns(RuntimeWarning, match="only the fork start method") as caught:
        ret = dlt._patched_worker_loop("dataset", "index_queue", key=1)
    assert ret == "torch loop"
    assert len(caught) == 1
    assert seen == [(("dataset", "index_queue"), {"key": 1})]  # the arguments are as they came
    assert calls == []
    assert _state.worker_capture_off() is True
