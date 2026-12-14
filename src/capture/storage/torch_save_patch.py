# Copyright (c) 2026 Keysight Technologies, Inc.

"""Monkey-patches torch.save / torch.load to emit checkpoint + storage_op regions."""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch

from ._emit import (
    checkpoint_region,
    emit_checkpoint,
    storage_op_region,
)
from ._state import (
    capture_suppressed,
    in_checkpoint,
    suppress_capture,
)

_ORIG_SAVE: Any = None
_ORIG_LOAD: Any = None
_INSTALLED = False
# Module-level counter so each torch.save call gets a unique checkpoint_id
# even when multiple saves go to the same path. itertools.count is thread-safe
# under CPython's GIL. Format: "torch_save:N" so the source is grep-able.
_CHECKPOINT_COUNTER = itertools.count()


def _path_of(f) -> str | bytes:
    if isinstance(f, (str, bytes, os.PathLike)):
        return os.fspath(f)
    name = getattr(f, "name", None)
    return str(name) if name is not None else "<file-like>"


def _patched_save(obj, f, *args, **kwargs):
    if capture_suppressed():
        return _ORIG_SAVE(obj, f, *args, **kwargs)
    if in_checkpoint():
        # torch.distributed.checkpoint calls torch.save once per write item into a
        # stream it already opened. Pass through: the writes the save issues on that
        # stream are captured by the posix hook and land under the enclosing region on
        # their own.
        return _ORIG_SAVE(obj, f, *args, **kwargs)
    path = _path_of(f)
    uri = f"file://{path}"
    cid = f"torch_save:{next(_CHECKPOINT_COUNTER)}"
    # Bracket the save in a checkpoint_region with a child typed fs_op=write
    # region so any nested storage events from torch.serialization appear as
    # descendants in the dep graph.
    # checkpoint_id stamps all three so a converter can group by it when a path is overwritten.
    try:
        with (
            checkpoint_region(uri=uri, func="torch.save", checkpoint_id=cid),
            storage_op_region(
                storage_level="fs", fs_op="write", func="torch.save", pathname=uri, sync=True, checkpoint_id=cid
            ),
        ):
            return _ORIG_SAVE(obj, f, *args, **kwargs)
    finally:
        # Post-write metadata marker (zero-duration; nothing nested under it). A failed save
        # sends it too: the merge needs one marker for each region.
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        emit_checkpoint(uri=uri, func="torch.save", total_bytes=size, checkpoint_id=cid)


def _patched_load(f, *args, **kwargs):
    if capture_suppressed():
        return _ORIG_LOAD(f, *args, **kwargs)
    path = _path_of(f)
    try:
        size = os.path.getsize(path)
    except OSError:
        size = -1
    # Nested file ops are suppressed (suppress_capture below); this region
    # stands for the whole load.
    with (
        storage_op_region(
            storage_level="fs", fs_op="read", func="torch.load", pathname=f"file://{path}", size_bytes=size
        ),
        suppress_capture(),
    ):
        return _ORIG_LOAD(f, *args, **kwargs)


def install_torch_save_patch() -> bool:
    """
    Patch torch.save and torch.load.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_SAVE, _ORIG_LOAD, _INSTALLED
    if _INSTALLED:
        return False
    _ORIG_SAVE = torch.save
    _ORIG_LOAD = torch.load
    torch.save = _patched_save  # type: ignore[assignment]
    torch.load = _patched_load  # type: ignore[assignment]
    _INSTALLED = True
    return True


def uninstall_torch_save_patch() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    torch.save = _ORIG_SAVE  # type: ignore[assignment]
    torch.load = _ORIG_LOAD  # type: ignore[assignment]
    _INSTALLED = False
