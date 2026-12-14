# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Monkey-patches torch.distributed.checkpoint.save to emit a checkpoint region.

The torch.save hook covers a single-process save of a whole object. Real
distributed training checkpoints through torch.distributed.checkpoint (DCP)
instead: every rank writes its own shard file, in parallel, into one checkpoint
directory. That path never reaches the torch.save hook in a useful shape -- DCP
calls torch.save once per write item into a stream it already opened, so the
hook would see hundreds of per-tensor "checkpoints" and no single save.

This module brackets the whole dcp.save call in one checkpoint region instead.
Inside it the per-item torch.save calls pass through (see torch_save_patch), and
the shard file's open / write / fsync / close land under the region as ordinary
fs storage_ops, because DCP opens its stream through pathlib -- which the posix
hook intercepts -- and writes to it from Python.

Current limitations -- both are the same defect, and both are measured, not
predicted. The checkpoint scope in _state is thread-local, so it does not reach
threads the save itself spawns:

  - thread_count > 1 on the FileSystemWriter fragments one logical save into one
    checkpoint region PER WRITER THREAD, because each writer thread misses the
    scope and its first per-item torch.save opens a region of its own. Measured
    at thread_count=4: 4 checkpoint regions and 4 ET thread roots instead of 1.
    The fs detail itself survives -- the same 157 sized write markers appear at
    thread_count=1 and at 4 -- so what is lost is attribution, not volume.
  - dcp.async_save stages the state dict and writes from a background executor
    thread. It is closer to working than the above: the bracket lands correctly,
    because async_save calls save() on that executor thread and this patch
    replaces the module attribute. Measured: 1 checkpoint region carrying all
    157 sized writes, on 2 ET thread roots.

Multiple ET thread roots are NOT fatal on their own -- trace_merge keeps one per
DataLoader worker on purpose, so each gets an independent data_deps spine. What
is unhandled is a secondary thread root inside MAIN's trace: trace_merge only
remaps the workers'.

Fixing both means making the checkpoint scope follow a save across the threads
it spawns, and extending trace_merge's secondary-thread-root remapping to main.
Until then, use the FileSystemWriter defaults (thread_count=1, sync_files=True),
which is what a bare dcp.save(state, checkpoint_id=path) already builds.

sync_files matters for a different reason and should not be turned off: it
fsyncs in the caller's context, which is the only reason a checkpoint's block
I/O is attributable at all. Buffered writeback is issued by kernel flusher
threads, which are outside the capture's tracked pids.
"""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import state_dict_saver

from ._emit import checkpoint_region, emit_checkpoint
from ._state import capture_suppressed, get_rank

_ORIG_DCP_SAVE: Any = None
_INSTALLED = False
# Module-level counter; ids are "dcp_save:N".
_CHECKPOINT_COUNTER = itertools.count()

# DCP names each rank's shard "__<rank>_<n>.distcp" (filesystem.py
# _StoragePrefix / DEFAULT_SUFFIX) and the coordinator rank additionally writes
# the checkpoint-wide ".metadata".
_SHARD_SUFFIX = ".distcp"
_METADATA_NAME = ".metadata"
_COORDINATOR_RANK = 0


def _target_dir(kwargs) -> str | None:
    """
    Return the checkpoint directory a dcp.save call writes into, or None.

    Either passed directly as checkpoint_id, or carried by the storage_writer
    the caller supplied instead.
    """
    checkpoint_id = kwargs.get("checkpoint_id")
    if checkpoint_id is not None:
        return os.fspath(checkpoint_id)
    writer = kwargs.get("storage_writer")
    path = getattr(writer, "path", None)
    return os.fspath(path) if path is not None else None


def _this_rank() -> int:
    rank = get_rank()
    return int(os.environ.get("RANK", "0")) if rank is None else rank


def _bytes_written(directory: str | None, rank: int) -> int:
    """
    Bytes THIS rank wrote into the checkpoint directory, or -1 if unknown.

    Per-rank rather than per-checkpoint: the marker rides in a per-rank trace,
    so summing the whole directory would report every rank's traffic on each of
    them.
    """
    if directory is None:
        return -1
    prefix = f"__{rank}_"
    total = 0
    try:
        for name in os.listdir(directory):
            is_shard = name.startswith(prefix) and name.endswith(_SHARD_SUFFIX)
            is_metadata = name == _METADATA_NAME and rank == _COORDINATOR_RANK
            if is_shard or is_metadata:
                total += os.path.getsize(os.path.join(directory, name))
    except OSError:
        return -1
    return total


def _patched_dcp_save(*args, **kwargs):
    if capture_suppressed():
        return _ORIG_DCP_SAVE(*args, **kwargs)
    directory = _target_dir(kwargs)
    uri = f"file://{directory}" if directory is not None else "file:///<unknown>"
    cid = f"dcp_save:{next(_CHECKPOINT_COUNTER)}"
    try:
        with checkpoint_region(uri=uri, func="dcp.save", checkpoint_id=cid):
            return _ORIG_DCP_SAVE(*args, **kwargs)
    finally:
        # Post-write metadata marker (zero-duration), like the torch.save hook's. A failed save
        # sends it too: the merge needs one marker for each region.
        emit_checkpoint(
            uri=uri, func="dcp.save", checkpoint_id=cid, total_bytes=_bytes_written(directory, _this_rank())
        )


def install_dcp_patch() -> bool:
    """
    Patch both the package attribute and the module that defines it.

    A caller that imported `save` from either one is covered.

    Return True when this call installed the patch, False when it was installed before.
    """
    global _ORIG_DCP_SAVE, _INSTALLED
    if _INSTALLED:
        return False
    _ORIG_DCP_SAVE = state_dict_saver.save
    dcp.save = _patched_dcp_save  # type: ignore[assignment]
    state_dict_saver.save = _patched_dcp_save  # type: ignore[assignment]
    _INSTALLED = True
    return True


def uninstall_dcp_patch() -> None:
    global _INSTALLED
    if not _INSTALLED:
        return
    dcp.save = _ORIG_DCP_SAVE  # type: ignore[assignment]
    state_dict_saver.save = _ORIG_DCP_SAVE  # type: ignore[assignment]
    _INSTALLED = False
