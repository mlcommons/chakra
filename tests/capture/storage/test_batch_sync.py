# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for the worker-side batch_produce marker (chakra.src.capture.storage.batch_sync).

The worker fetch region is emitted canonical at its source: a batch_produce marker
carrying the loader number, the iterator number, the task index in that iterator and the owning worker_id
(no rename at merge time).
"""

from __future__ import annotations

from types import SimpleNamespace

import chakra.src.capture.storage.batch_sync as batch_sync
import pytest
import torch
from chakra.src.capture.storage._state import batch_position
from chakra.src.capture.storage.dataset_wrapper import _WrappedDataset, wrap_dataset
from torch.utils.data import DataLoader, Dataset, IterableDataset


class _FakeWorkerInfo:
    def __init__(self, wid: int, num_workers: int):
        self.id = wid
        self.num_workers = num_workers


def test_produce_marker_carries_the_iterator_number_and_the_task_index(monkeypatch):
    # Worker 1 of 4. The state is the one the index queue wrapper keeps: loader 3, iterator 2, task 6.
    monkeypatch.setattr(batch_sync, "get_worker_info", lambda: _FakeWorkerInfo(1, 4))
    batch_position.loader = 3
    batch_position.iterator = 2
    batch_position.task = 6
    assert batch_sync._produce_marker() == "batch|dl_kind=produce|loader=3|iterator=2|seq=6|worker_id=1"
    # The marker reads the state. It does not count the fetches itself.
    assert batch_sync._produce_marker() == "batch|dl_kind=produce|loader=3|iterator=2|seq=6|worker_id=1"
    batch_position.task = 7
    assert batch_sync._produce_marker() == "batch|dl_kind=produce|loader=3|iterator=2|seq=7|worker_id=1"


def test_produce_marker_in_the_main_process_uses_worker_minus_one(monkeypatch):
    # No worker info (num_workers=0): the main process fetches. Its state sets the numbers.
    monkeypatch.setattr(batch_sync, "get_worker_info", lambda: None)
    batch_position.loader = 1
    batch_position.iterator = 1
    batch_position.task = 3
    assert batch_sync._produce_marker() == "batch|dl_kind=produce|loader=1|iterator=1|seq=3|worker_id=-1"


class _Toy(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, idx):
        return torch.tensor([idx])


class _Stream(IterableDataset):
    def __iter__(self):
        yield from (torch.tensor([i]) for i in range(4))


class _Names:
    """Stands in for record_function and keeps the names."""

    def __init__(self):
        self.names: list[str] = []

    def __call__(self, name):
        self.names.append(name)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def installed(monkeypatch):
    names = _Names()
    monkeypatch.setattr(batch_sync, "record_function", names)
    assert batch_sync.install() is True
    try:
        yield names
    finally:
        batch_sync.uninstall()


@pytest.mark.parametrize(
    ("dataset", "fetches"),
    # An iterable dataset needs one more fetch to find that the stream has ended.
    [(_Toy(), 2), (_Stream(), 3)],
    ids=["map", "iterable"],
)
def test_a_loader_without_workers_fetches_inside_a_produce_region(installed, dataset, fetches):
    loader = DataLoader(dataset, batch_size=2, num_workers=0)
    assert [batch.flatten().tolist() for batch in loader] == [[0, 1], [2, 3]]
    # The tracker is not installed here, so the state stays at loader 0, iterator 0, task 0.
    assert installed.names == ["batch|dl_kind=produce|loader=0|iterator=0|seq=0|worker_id=-1"] * fetches


def test_install_twice_returns_false_and_uninstall_twice_restores_once():
    original = (
        batch_sync._fetch_mod._MapDatasetFetcher.fetch,
        batch_sync._fetch_mod._IterableDatasetFetcher.fetch,
    )
    assert batch_sync.install() is True
    try:
        assert batch_sync.install() is False
        assert batch_sync._fetch_mod._MapDatasetFetcher.fetch is batch_sync._patched_map_fetch
    finally:
        batch_sync.uninstall()
    batch_sync.uninstall()
    assert (
        batch_sync._fetch_mod._MapDatasetFetcher.fetch,
        batch_sync._fetch_mod._IterableDatasetFetcher.fetch,
    ) == original


def test_the_fetcher_dataset_stays_as_it_is_without_the_opt_in_variable(monkeypatch):
    monkeypatch.delenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", raising=False)
    inner = _Toy()
    fetcher = SimpleNamespace(dataset=inner)
    batch_sync._maybe_wrap_fetcher_dataset(fetcher)
    assert fetcher.dataset is inner


def test_the_opt_in_variable_wraps_the_fetcher_dataset_once(monkeypatch):
    monkeypatch.setenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", "1")
    inner = _Toy()
    fetcher = SimpleNamespace(dataset=inner)
    batch_sync._maybe_wrap_fetcher_dataset(fetcher)
    wrapped = fetcher.dataset
    assert isinstance(wrapped, _WrappedDataset)
    assert wrapped._inner is inner
    batch_sync._maybe_wrap_fetcher_dataset(fetcher)
    assert fetcher.dataset is wrapped


def test_the_opt_in_variable_keeps_a_dataset_that_is_already_wrapped(monkeypatch):
    monkeypatch.setenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", "1")
    wrapped = wrap_dataset(_Toy())
    fetcher = SimpleNamespace(dataset=wrapped)
    batch_sync._maybe_wrap_fetcher_dataset(fetcher)
    assert fetcher.dataset is wrapped


def test_the_opt_in_variable_ignores_a_fetcher_without_a_dataset(monkeypatch):
    monkeypatch.setenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", "1")
    fetcher = SimpleNamespace()
    batch_sync._maybe_wrap_fetcher_dataset(fetcher)
    assert not hasattr(fetcher, "dataset")


def test_the_iterable_fetch_wraps_the_fetcher_dataset_when_the_opt_in_variable_is_set(installed, monkeypatch):
    from torch.utils.data._utils.fetch import _IterableDatasetFetcher

    monkeypatch.setenv("CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET", "1")
    inner = _Stream()
    fetcher = _IterableDatasetFetcher(inner, True, torch.utils.data.default_collate, False)
    assert fetcher.dataset is inner
    batch = fetcher.fetch([0, 1])
    assert batch.flatten().tolist() == [0, 1]
    assert isinstance(fetcher.dataset, _WrappedDataset)
    assert fetcher.dataset._inner is inner
    assert installed.names == ["batch|dl_kind=produce|loader=0|iterator=0|seq=0|worker_id=-1"]
