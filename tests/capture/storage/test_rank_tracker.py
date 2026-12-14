# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for rank_tracker — wraps torch.distributed.init_process_group
and destroy_process_group to maintain a thread-local rank/world_size
that storage events pick up.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch.distributed as dist
from chakra.src.capture.storage import rank_tracker
from chakra.src.capture.storage._state import get_rank, get_world_size, set_rank


@pytest.fixture(autouse=True)
def _ensure_uninstalled():
    rank_tracker.uninstall_rank_tracker()
    yield
    rank_tracker.uninstall_rank_tracker()


def test_install_is_idempotent():
    rank_tracker.install_rank_tracker()
    rank_tracker.install_rank_tracker()  # second call should not raise


def test_uninstall_is_idempotent():
    rank_tracker.uninstall_rank_tracker()
    rank_tracker.install_rank_tracker()
    rank_tracker.uninstall_rank_tracker()
    rank_tracker.uninstall_rank_tracker()  # second uninstall, no-op


def test_init_process_group_populates_rank_state():
    rank_tracker.install_rank_tracker()
    # Patch rank_tracker._ORIG_INIT directly: the wrapper calls _ORIG_INIT
    # (captured at install time, real torch function). For this unit test
    # we don't want to actually init a process group.
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: None),
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", lambda: 2),
        patch.object(dist, "get_world_size", lambda: 4),
    ):
        rank_tracker._wrapped_init(backend="gloo")
        assert get_rank() == 2
        assert get_world_size() == 4


def test_destroy_process_group_clears_rank_state():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: None),
        patch.object(rank_tracker, "_ORIG_DESTROY", lambda *a, **_kw: None),
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", lambda: 0),
        patch.object(dist, "get_world_size", lambda: 1),
    ):
        rank_tracker._wrapped_init(backend="gloo")
        assert get_rank() == 0
        rank_tracker._wrapped_destroy()
        assert get_rank() is None
        assert get_world_size() is None


def test_rank_state_default_is_none():
    assert get_rank() is None
    assert get_world_size() is None


def _raise(*args, **kwargs):
    raise RuntimeError("no rank yet")


def test_init_process_group_leaves_the_rank_unset_when_no_group_is_ready():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: "done"),
        patch.object(dist, "is_initialized", lambda: False),
    ):
        assert rank_tracker._wrapped_init(backend="gloo") == "done"
    assert get_rank() is None
    assert get_world_size() is None


def test_init_process_group_returns_its_result_when_the_rank_cannot_be_read():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "_ORIG_INIT", lambda *a, **_kw: "done"),
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", _raise),
    ):
        assert rank_tracker._wrapped_init(backend="gloo") == "done"
    assert get_rank() is None


def test_init_without_an_original_function_returns_none():
    rank_tracker.install_rank_tracker()
    with patch.object(rank_tracker, "_ORIG_INIT", None), patch.object(dist, "is_initialized", lambda: False):
        assert rank_tracker._wrapped_init() is None


def test_install_reads_the_rank_of_a_group_that_exists_already():
    with (
        patch.object(dist, "is_initialized", lambda: True),
        patch.object(dist, "get_rank", lambda: 3),
        patch.object(dist, "get_world_size", lambda: 8),
    ):
        rank_tracker.install_rank_tracker()
        assert (get_rank(), get_world_size()) == (3, 8)
    rank_tracker.uninstall_rank_tracker()
    assert (get_rank(), get_world_size()) == (None, None)


def test_install_ignores_a_group_whose_rank_cannot_be_read():
    with patch.object(dist, "is_initialized", lambda: True), patch.object(dist, "get_rank", _raise):
        rank_tracker.install_rank_tracker()
    assert get_rank() is None


def test_destroy_runs_the_original_when_the_state_cannot_be_cleared():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "set_rank", _raise),
        patch.object(rank_tracker, "_ORIG_DESTROY", lambda *a, **_kw: "destroyed"),
    ):
        assert rank_tracker._wrapped_destroy() == "destroyed"


def test_destroy_raises_when_the_state_cannot_be_cleared_and_there_is_no_original():
    rank_tracker.install_rank_tracker()
    with (
        patch.object(rank_tracker, "set_rank", _raise),
        patch.object(rank_tracker, "_ORIG_DESTROY", None),
        pytest.raises(RuntimeError, match="no rank yet"),
    ):
        rank_tracker._wrapped_destroy()


def test_destroy_without_an_original_function_clears_the_state_and_returns_none():
    rank_tracker.install_rank_tracker()
    with patch.object(rank_tracker, "_ORIG_DESTROY", None):
        set_rank(2)
        assert rank_tracker._wrapped_destroy() is None
    assert get_rank() is None


def test_a_real_single_process_group_sets_and_clears_the_rank(tmp_path):
    rank_tracker.install_rank_tracker()
    try:
        dist.init_process_group(backend="gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'rendezvous'}")
        try:
            assert (get_rank(), get_world_size()) == (0, 1)
        finally:
            dist.destroy_process_group()
        assert (get_rank(), get_world_size()) == (None, None)
        assert not dist.is_initialized()
    finally:
        if dist.is_initialized():
            rank_tracker._ORIG_DESTROY()
