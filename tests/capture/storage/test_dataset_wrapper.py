# Copyright (c) 2026 Keysight Technologies, Inc.

import contextlib
import warnings

import pytest
import torch
from chakra.src.capture.storage._state import suppress_capture
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from torch.utils.data import DataLoader, Dataset


class _Toy(Dataset):
    def __init__(self):
        self.calls = 0

    def __len__(self):
        return 10

    def __getitem__(self, idx):
        self.calls += 1
        return torch.tensor([idx])


def _captured_record_function_names(monkeypatch):
    captured = []

    class _RFCtx:
        def __init__(self, name):
            captured.append(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        "chakra.src.capture.storage._emit.record_function",
        lambda name: _RFCtx(name),
    )
    return captured


def test_wrap_emits_canonical_getitem_region(monkeypatch):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    out = ds[3]
    assert int(out.item()) == 3
    # Canonical getitem marker: dl_kind=getitem + the sample idx.
    assert any("batch|dl_kind=getitem" in n for n in captured), captured
    assert any("idx=3" in n for n in captured), captured
    # func attr names the user dataset's __getitem__ method qualified with
    # the inner Dataset class.
    assert any("func=_Toy.__getitem__" in n for n in captured), captured


def test_wrap_passes_through_len(monkeypatch):
    ds = wrap_dataset(_Toy())
    assert len(ds) == 10


def test_wrap_sets_thread_local_dataset_idx_during_call(monkeypatch):
    from chakra.src.capture.storage._state import get_dataset_idx

    seen: list = []

    class _Probe(Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            seen.append(get_dataset_idx())
            return idx

    ds = wrap_dataset(_Probe())
    ds[7]
    assert seen == [7]


def test_a_suppressed_getitem_returns_the_item_and_sends_nothing(monkeypatch, recorder):
    captured = _captured_record_function_names(monkeypatch)
    ds = wrap_dataset(_Toy())
    with suppress_capture():
        out = ds[4]
    assert int(out.item()) == 4
    assert captured == []
    assert recorder.seen == []


class _Broken(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, idx):
        raise KeyError(f"no sample {idx}")


def test_a_getitem_that_raises_reaches_the_caller_and_sends_the_exit_marks(monkeypatch, recorder):
    from chakra.src.capture.storage._state import get_dataset_idx

    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Broken()), batch_size=2, num_workers=0)
    with pytest.raises(KeyError, match="no sample 0"):
        next(iter(loader))
    kinds = [(event, kind) for event, kind, _ in recorder.seen]
    assert kinds[0] == ("enter", "getitem")
    assert ("exit", "getitem") in kinds
    assert kinds.count(("enter", "op")) == kinds.count(("exit", "op")) == 1
    assert kinds.count(("enter", "getitem")) == kinds.count(("exit", "getitem"))
    assert get_dataset_idx() is None


def test_an_early_stop_of_the_loop_leaves_the_loader_usable(monkeypatch, recorder):
    from chakra.src.capture.storage._state import get_dataset_idx

    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Toy()), batch_size=2, num_workers=0)
    for batch in loader:
        assert batch.flatten().tolist() == [0, 1]
        break
    # The capture state is clean after the break: no dataset idx, and every enter has its exit.
    assert get_dataset_idx() is None
    enters = [(kind, ident) for event, kind, ident in recorder.seen if event == "enter"]
    exits = [(kind, ident) for event, kind, ident in recorder.seen if event == "exit"]
    assert enters
    assert sorted(enters) == sorted(exits)
    again = [batch.flatten().tolist() for batch in loader]
    assert again == [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


class _Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        yield from (torch.tensor([i]) for i in range(4))


def test_an_iterable_dataset_passes_through_a_loader_without_workers(monkeypatch):
    import chakra.src.capture.storage.batch_sync as batch_sync
    from chakra.src.capture.storage.dataloader_tracker import (
        install_dataloader_tracker,
        uninstall_dataloader_tracker,
    )

    captured = _captured_record_function_names(monkeypatch)
    monkeypatch.setattr(batch_sync, "record_function", lambda name: contextlib.nullcontext(captured.append(name)))
    install_dataloader_tracker()
    assert batch_sync.install() is True
    try:
        loader = DataLoader(_Stream(), batch_size=2, num_workers=0)
        batches = [batch.flatten().tolist() for batch in loader]
    finally:
        batch_sync.uninstall()
        uninstall_dataloader_tracker()
    assert batches == [[0, 1], [2, 3]]
    # The loader fetches once more to find the end of the stream: 3 produce markers for 2 batches.
    produce = [n for n in captured if "dl_kind=produce" in n]
    assert produce == [f"batch|dl_kind=produce|loader=0|iterator=0|seq={seq}|worker_id=-1" for seq in range(3)]
    assert len([n for n in captured if "dl_kind=consume" in n]) == 2, captured


def test_a_loader_with_pin_memory_and_no_workers_returns_the_batches(monkeypatch, recorder):
    # A platform without CUDA can warn that pin_memory has no effect. Any other warning is a failure.
    _captured_record_function_names(monkeypatch)
    loader = DataLoader(wrap_dataset(_Toy()), batch_size=5, num_workers=0, pin_memory=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batches = [batch.flatten().tolist() for batch in loader]
    assert batches == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    assert all("pin_memory" in str(w.message) for w in caught), [str(w.message) for w in caught]
    assert ("enter", "getitem", 0) in recorder.seen
