# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Wraps Dataset.__getitem__ to emit a ``batch|dl_kind=getitem|idx=...`` region.

The region uses ``batch_region`` (spanning context manager) — the inner
``self._inner[idx]`` call runs INSIDE the region, so any nested ``open``/
``read``/``close`` events emitted by ``posix_fallback`` or the file proxy
become descendants in the ET dep graph (their ``ctrl_deps`` point at this
node). A converter can read these regions as dataloader data operations.
"""

from __future__ import annotations

from torch.utils.data import Dataset

from . import marks
from ._emit import batch_region
from ._state import capture_suppressed, get_worker_id, set_dataset_idx


class _WrappedDataset(Dataset):
    def __init__(self, inner: Dataset):
        self._inner = inner

    def __len__(self):
        return len(self._inner)  # type: ignore[arg-type]

    def __getitem__(self, idx):
        if capture_suppressed():
            return self._inner[idx]
        set_dataset_idx(idx)
        func = f"{type(self._inner).__name__}.__getitem__"
        # -1 is the main process (a loader without workers).
        wid = get_worker_id()
        worker_id = -1 if wid is None else wid
        marks.enter("getitem", idx, worker_id=worker_id)
        try:
            with batch_region(dl_kind="getitem", idx=idx, worker_id=worker_id, func=func):
                return self._inner[idx]
        finally:
            marks.exit("getitem", idx, worker_id=worker_id)
            set_dataset_idx(None)


def wrap_dataset(ds: Dataset) -> Dataset:
    """Return a wrapper around `ds` that announces each __getitem__ to the trace."""
    return _WrappedDataset(ds)
