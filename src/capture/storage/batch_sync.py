# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Capture the DataLoader worker->main batch handoff for the trace.

Multi-process DataLoader assigns batches to workers in round-robin order. Main puts a
task ``(task index, batch indexes)`` on an ``index_queue``. The assigned worker reads it,
runs ``fetcher.fetch(indices)``, and puts the result on a ``data_queue``. The hand-off is
invisible to ``ExecutionTraceObserver`` because each side records into its own host JSON.

One monkey-patch makes the worker side visible: wrapping the fetcher's fetch call
with a batch_produce region

    ``batch|dl_kind=produce|loader=<L>|iterator=<I>|seq=<S>|worker_id=<W>``

``<L>`` is the loader number: the order in which this process first called ``iter()``
on its loaders, from 0. ``<I>`` is the iterator number: the count of ``iter()`` calls
on that loader, from 0. ``<S>`` is the task index in that iterator. The worker does
not count or guess these numbers. It reads them from ``_state.batch_position``. The index queue wrapper of
dataloader_tracker sets the state from each task that the worker takes from its queue.
In the main process (``num_workers=0``), the main side sets the state.

The main-side ``consume`` marker carries the same three numbers. trace_merge pairs each
``consume`` with the ``produce`` of the same ``(loader, iterator, seq)`` after merging the
per-process host JSONs and sets ``inter_thread_dep`` so the chakra ET shows the
IPC causality. ``consume`` is the main-side batch node, so the pairing anchors
on it directly. A ``produce`` with no ``consume`` is a fetch that main never used
(an epoch left early, an error, or the end of an ``IterableDataset``).
"""

from __future__ import annotations

import os
from typing import Any

import torch.utils.data._utils.fetch as _fetch_mod
from torch.profiler import record_function
from torch.utils.data import get_worker_info

from ._patterns import KIND_BATCH, encode
from ._state import batch_position


def _maybe_wrap_fetcher_dataset(fetcher) -> None:
    """
    Wrap the fetcher's dataset in place, if the opt-in environment variable is set.

    Opt-in (``CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET``): each ``__getitem__``
    then emits the per-sample marker + ``batch|func=…__getitem__`` region. For frameworks that build the dataset
    internally and never call ``wrap_dataset`` (NeMo/Megatron): the marker makes
    the page faults raised *inside* an eager ``__getitem__`` (e.g. Megatron's
    ``torch.from_numpy(text)`` copy of the mmap'd tokens) attributable to that
    getitem, so block/page events link to the dataloader instead of only to the
    process root node that ExecutionTraceObserver writes. Idempotent; no-op for workloads that already
    ``wrap_dataset`` (their dataset is already a ``_WrappedDataset``).
    """
    if not os.environ.get("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET"):
        return
    from .dataset_wrapper import _WrappedDataset, wrap_dataset

    ds = getattr(fetcher, "dataset", None)
    if ds is None or isinstance(ds, _WrappedDataset):
        return
    fetcher.dataset = wrap_dataset(ds)


_INSTALLED = False
_ORIG_MAP_FETCH: Any = None
_ORIG_ITER_FETCH: Any = None


def _produce_marker() -> str:
    """
    Return the batch_produce marker for the fetch that this process runs now.

    It is dl_kind=produce with the loader number, the iterator number, the task index
    in that iterator, and the owning worker_id. The numbers come from the process state, which the index
    queue wrapper (worker) or the loader wrapper (main process) keeps. Without worker
    info, the main process fetches and worker_id is -1.
    """
    info = get_worker_info()
    wid = -1 if info is None else info.id
    return encode(
        KIND_BATCH,
        dl_kind="produce",
        loader=batch_position.loader,
        iterator=batch_position.iterator,
        seq=batch_position.task,
        worker_id=wid,
    )


def _patched_map_fetch(self, possibly_batched_index):
    _maybe_wrap_fetcher_dataset(self)
    with record_function(_produce_marker()):
        return _ORIG_MAP_FETCH(self, possibly_batched_index)


def _patched_iter_fetch(self, possibly_batched_index):
    _maybe_wrap_fetcher_dataset(self)
    with record_function(_produce_marker()):
        return _ORIG_ITER_FETCH(self, possibly_batched_index)


def install() -> bool:
    """
    Install the fetcher monkey-patches (map + iterable).

    Return True when this call installed them, False when they were installed before.
    """
    global _INSTALLED, _ORIG_MAP_FETCH, _ORIG_ITER_FETCH
    if _INSTALLED:
        return False
    _ORIG_MAP_FETCH = _fetch_mod._MapDatasetFetcher.fetch
    _ORIG_ITER_FETCH = _fetch_mod._IterableDatasetFetcher.fetch
    _fetch_mod._MapDatasetFetcher.fetch = _patched_map_fetch
    _fetch_mod._IterableDatasetFetcher.fetch = _patched_iter_fetch
    _INSTALLED = True
    return True


def uninstall() -> None:
    """Restore the patched methods. Idempotent."""
    global _INSTALLED
    if not _INSTALLED:
        return
    _fetch_mod._MapDatasetFetcher.fetch = _ORIG_MAP_FETCH
    _fetch_mod._IterableDatasetFetcher.fetch = _ORIG_ITER_FETCH
    _INSTALLED = False
