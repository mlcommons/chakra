# Copyright (c) 2026 Keysight Technologies, Inc.

"""Fixtures for the storage capture tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from chakra.src.capture.storage import _state, marks
from chakra.src.capture.storage.fs_op_result import fold_fs_op_results

# torch is the optional ``capture`` extra. Without it, collect none of these tests, except the storage pass tests:
# the pass needs no torch.
if importlib.util.find_spec("torch") is None:
    collect_ignore = [p.name for p in Path(__file__).parent.glob("test_*.py") if p.name != "test_storage_pass.py"]


@pytest.fixture(autouse=True)
def _reset_capture_state():
    """Reset the state that a test can leave behind. It does not uninstall a hook: a hook that stays is a test bug."""
    yield
    _state.set_trace_identity(None, None)
    _state.set_worker_id(None)
    _state.set_rank(None)
    _state.set_world_size(None)
    _state.set_batch_id(None)
    _state.batch_position.reset()
    _state.set_worker_capture_off(False)


@pytest.fixture(autouse=True)
def _profiler_is_active(monkeypatch):
    """Let the tests that fake ``record_function`` see an active profiler. A no-profiler test patches it back."""
    if importlib.util.find_spec("torch") is not None:
        monkeypatch.setattr("chakra.src.capture.storage._emit._profiler_active", lambda: True)


class _MarkRecorder(marks.Listener):
    def __init__(self):
        self.seen: list[tuple] = []

    def on_enter(self, kind, ident, fields):
        self.seen.append(("enter", kind, ident))

    def on_exit(self, kind, ident, fields):
        self.seen.append(("exit", kind, ident))


@pytest.fixture
def recorder():
    """Record the mark events that the test sends."""
    recorder = _MarkRecorder()
    marks.subscribe(recorder)
    yield recorder
    marks.unsubscribe(recorder)


class CapturedNames:
    """The names of every record_function the capture entered, in emit order.

    The names are read after ``trace_merge``'s fold of fs call results. Nesting is recorded as ctrl_deps,
    so a result emitted outside its call's span fails the fold the way it fails a merge.
    """

    def __init__(self) -> None:
        self._nodes: list[dict] = []
        self._open_ids: list[int] = []

    def record_function(self, name: str):
        captured = self

        class _Region:
            def __enter__(self):
                node_id = len(captured._nodes) + 1
                parent_id = captured._open_ids[-1] if captured._open_ids else -1
                captured._nodes.append({"id": node_id, "name": name, "ctrl_deps": parent_id})
                captured._open_ids.append(node_id)
                return self

            def __exit__(self, *exc):
                captured._open_ids.pop()
                return False

        return _Region()

    def open_names(self) -> list[str]:
        """The names of the regions entered and not yet exited, outermost first."""
        return [self._nodes[node_id - 1]["name"] for node_id in self._open_ids]

    def names(self) -> list[str]:
        nodes = [dict(node) for node in self._nodes]
        fold_fs_op_results(nodes)
        return [node["name"] for node in nodes]

    def __iter__(self):
        return iter(self.names())

    def __len__(self) -> int:
        return len(self.names())

    def __eq__(self, other) -> bool:
        return self.names() == list(other)

    def __repr__(self) -> str:
        return repr(self.names())


def _capture_record_function(monkeypatch) -> CapturedNames:
    """Route the capture's record_function through a CapturedNames and return it."""
    captured = CapturedNames()
    monkeypatch.setattr("chakra.src.capture.storage._emit.record_function", captured.record_function)
    return captured


@pytest.fixture
def capture_record_function():
    """Return the function that stands in for ``torch.profiler.record_function``: call it with ``monkeypatch``."""
    return _capture_record_function


def _patched_symbols() -> dict[str, object]:
    """Return every symbol that the capture patches, by name. ``os.fdatasync`` is there only where it exists."""
    import _capture_child  # needs torch, so import it here and not at module level

    return _capture_child._symbols()


@pytest.fixture
def patched_symbols():
    """Return the function that reads every patched symbol: call it before and after, then compare."""
    return _patched_symbols
