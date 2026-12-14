# Copyright (c) 2026 Keysight Technologies, Inc.

import base64
import contextlib
import inspect
import json
import queue

import chakra.src.capture.storage.batch_sync as batch_sync
import chakra.src.capture.storage.dataloader_tracker as dt
import pytest
import torch
import torch.utils.data._utils.worker as torch_worker
from chakra.src.capture.storage._patterns import KIND_BATCH, encode
from chakra.src.capture.storage._state import batch_position, get_batch_id
from chakra.src.capture.storage.dataloader_tracker import (
    install_dataloader_tracker,
    uninstall_dataloader_tracker,
)
from torch.utils.data import DataLoader, Dataset, DistributedSampler


@pytest.fixture
def no_active_profiler(monkeypatch):
    """Run the worker loop wrapper as a worker that did not inherit an active profiler."""
    monkeypatch.setattr(dt._emit, "_profiler_active", lambda: False)


class _Toy(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, idx):
        return torch.tensor([idx])


def test_batch_id_increments_across_iterations():
    install_dataloader_tracker()
    try:
        seen_inside = []

        class _Spy(Dataset):
            def __len__(self):
                return 8

            def __getitem__(self, idx):
                seen_inside.append((idx, get_batch_id()))
                return torch.tensor([idx])

        loader = DataLoader(_Spy(), batch_size=4, num_workers=0)
        for _ in loader:
            pass
    finally:
        uninstall_dataloader_tracker()
    batch_ids = [b for _, b in seen_inside]
    assert batch_ids == [0, 0, 0, 0, 1, 1, 1, 1], seen_inside


def test_install_uninstall_idempotent():
    install_dataloader_tracker()
    install_dataloader_tracker()
    uninstall_dataloader_tracker()
    uninstall_dataloader_tracker()


class _RecipeDataset(Dataset):
    """A dataset exposing replay_kwargs, so recipe_json builds a full recipe.
    Not wrapped via wrap_dataset here: this test exercises the iterator emit
    sequence, not the getitem/marker path (covered by test_dataset_wrapper)."""

    def __len__(self):
        return 16

    def __getitem__(self, idx):
        return torch.tensor([idx])

    @property
    def replay_kwargs(self):
        return {"root": "/x", "max_samples": 0}


def test_emits_recipe_iter_consume_sequence(monkeypatch):
    calls = []
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))

    install_dataloader_tracker()
    try:
        dataset = _RecipeDataset()
        # num_replicas/rank explicit -> no process group needed. drop_last over
        # 16 samples / 2 replicas = 8 per rank; batch_size 4 -> 2 batches/epoch.
        sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=False, drop_last=True, seed=0)
        loader = DataLoader(dataset, batch_size=4, sampler=sampler, num_workers=0)
        for epoch in (0, 1):
            sampler.set_epoch(epoch)
            for _ in loader:
                pass
    finally:
        uninstall_dataloader_tracker()

    # Project each emit to (dl_kind, loader, epoch, iterator, seq). The iterator number counts the
    # iter() calls on the loader, and seq is the task index in that iterator, so epoch 1's
    # consumes restart at seq 0 under iterator 1 (the merge pairs them with the produce
    # marks of the same loader, iterator and seq).
    sequence = [(c.get("dl_kind"), c.get("loader"), c.get("epoch"), c.get("iterator"), c.get("seq")) for c in calls]
    assert sequence == [
        ("recipe", 0, None, None, None),
        ("iter", 0, 0, 0, None),
        ("consume", 0, None, 0, 0),
        ("consume", 0, None, 0, 1),
        ("iter", 0, 1, 1, None),
        ("consume", 0, None, 1, 0),
        ("consume", 0, None, 1, 1),
    ]

    # Recipe emitted exactly once, carrying a full 11-key JSON (base64-encoded).
    recipes = [c for c in calls if c["dl_kind"] == "recipe"]
    assert len(recipes) == 1
    recipe = json.loads(base64.b64decode(recipes[0]["recipe_b64"]).decode())
    assert recipe["dataset_type"] == "_RecipeDataset"
    assert recipe["world_size"] == 2
    assert set(recipe) == {
        "batch_size",
        "num_workers",
        "prefetch_factor",
        "dataset_type",
        "pin_memory",
        "world_size",
        "sampler_type",
        "sampler_shuffle",
        "sampler_seed",
        "sampler_drop_last",
        "dataset_kwargs",
    }


def test_the_recipe_waits_for_an_active_profiler(monkeypatch):
    calls = []
    active = [False]
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))
    monkeypatch.setattr(dt._emit, "_profiler_active", lambda: active[0])

    install_dataloader_tracker()
    try:
        loader = DataLoader(_RecipeDataset(), batch_size=4, num_workers=0)
        for _ in loader:  # warm-up epoch: no profiler
            pass
        assert [c for c in calls if c["dl_kind"] == "recipe"] == []
        assert not getattr(loader, "_chakra_capture_recipe_emitted", False)
        active[0] = True
        for _ in loader:
            pass
        for _ in loader:
            pass
    finally:
        uninstall_dataloader_tracker()

    assert len([c for c in calls if c["dl_kind"] == "recipe"]) == 1
    assert loader._chakra_capture_recipe_emitted is True


def test_install_swaps_worker_loop():
    """install_dataloader_tracker must replace torch.utils.data._utils.worker
    ._worker_loop with the patched wrapper. Workers exit via os._exit()
    which skips Python atexit, so this monkey-patch is the only reliable
    finalization hook."""
    import torch.utils.data._utils.worker as _w
    from chakra.src.capture.storage import dataloader_tracker

    orig = _w._worker_loop
    install_dataloader_tracker()
    try:
        assert _w._worker_loop is dataloader_tracker._patched_worker_loop, "install did not swap _worker_loop"
    finally:
        uninstall_dataloader_tracker()
    assert _w._worker_loop is orig, "uninstall did not restore _worker_loop"


@pytest.mark.usefixtures("no_active_profiler")
def test_patched_worker_loop_calls_finalizers_in_order(monkeypatch):
    """The patched worker_loop's finally block runs:
      1. prof.stop_trace() (kineto finalize)
      2. prof.export_chrome_trace(device_path)
      3. _disable_execution_trace_observer
      4. _remove_execution_trace_observer
    even if the inner _worker_loop raises.
    """
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    fake_prof = MagicMock()
    fake_orig_loop = MagicMock()

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", fake_prof, raising=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", "/tmp/dev_w0.json", raising=False
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", fake_orig_loop)

    disable_calls: list = []
    remove_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer",
        lambda: remove_calls.append(True),
    )

    dataloader_tracker._patched_worker_loop("arg1", kw="kw1")

    fake_orig_loop.assert_called_once_with("arg1", kw="kw1")
    fake_prof.stop_trace.assert_called_once()
    fake_prof.export_chrome_trace.assert_called_once_with("/tmp/dev_w0.json")
    assert len(disable_calls) == 1
    assert len(remove_calls) == 1


@pytest.mark.usefixtures("no_active_profiler")
def test_patched_worker_loop_finalizers_run_even_on_exception(monkeypatch):
    """If the original _worker_loop raises, finalizers must still run."""
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    fake_prof = MagicMock()

    def _raising_loop(*a, **_kw):
        raise RuntimeError("simulated")

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", fake_prof, raising=False)
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", "/tmp/dev_w0.json", raising=False
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", _raising_loop)

    disable_calls: list = []
    remove_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer",
        lambda: remove_calls.append(True),
    )

    with contextlib.suppress(RuntimeError):
        dataloader_tracker._patched_worker_loop()

    fake_prof.stop_trace.assert_called_once()
    assert len(disable_calls) == 1
    assert len(remove_calls) == 1


@pytest.mark.usefixtures("no_active_profiler")
def test_patched_worker_loop_no_op_when_no_profile(monkeypatch):
    """If _WORKER_PROFILE is None (no worker_init_fn fired), the whole
    finalize path — stop_trace, chrome-trace export, and disable — is
    skipped: this worker armed no observer, so there is nothing to clear."""
    from chakra.src.capture.storage import dataloader_tracker

    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_PROFILE", None, raising=False)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._WORKER_DEVICE_PATH", None, raising=False)
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._ORIG_WORKER_LOOP", lambda *a, **_kw: None)

    disable_calls: list = []
    monkeypatch.setattr(
        "chakra.src.capture.storage.dataloader_tracker._disable_execution_trace_observer",
        lambda: disable_calls.append(True),
    )
    monkeypatch.setattr("chakra.src.capture.storage.dataloader_tracker._remove_execution_trace_observer", lambda: None)

    dataloader_tracker._patched_worker_loop()
    assert len(disable_calls) == 0  # nothing armed -> nothing disabled


def test_the_wrapped_iterator_is_its_own_iterator():
    install_dataloader_tracker()
    try:
        iterator = iter(DataLoader(_Toy(), batch_size=4, num_workers=0))
        assert iter(iterator) is iterator
        assert [batch.flatten().tolist() for batch in iterator] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    finally:
        uninstall_dataloader_tracker()


def _finalize_with(monkeypatch, fake_prof):
    """Run the patched worker loop with ``fake_prof`` as the worker profile. Return the C primitive calls."""
    calls: list[str] = []
    monkeypatch.setattr(dt, "_WORKER_PROFILE", fake_prof)
    monkeypatch.setattr(dt, "_WORKER_DEVICE_PATH", "device_rank0_w0.json")
    monkeypatch.setattr(dt, "_ORIG_WORKER_LOOP", lambda *a, **_kw: "ret")
    monkeypatch.setattr(dt, "_disable_execution_trace_observer", lambda: calls.append("disable"))
    monkeypatch.setattr(dt, "_remove_execution_trace_observer", lambda: calls.append("remove"))
    return calls


@pytest.mark.usefixtures("no_active_profiler")
def test_a_failing_stop_trace_warns_and_the_export_still_runs(monkeypatch):
    from unittest.mock import MagicMock

    fake_prof = MagicMock()
    fake_prof.stop_trace.side_effect = RuntimeError("stop failed")
    calls = _finalize_with(monkeypatch, fake_prof)

    with pytest.warns(RuntimeWarning, match=r"stop_trace.*device_rank0_w0\.json.*stop failed"):
        assert dt._patched_worker_loop() == "ret"

    fake_prof.export_chrome_trace.assert_called_once_with("device_rank0_w0.json")
    assert calls == ["disable", "remove"]


@pytest.mark.usefixtures("no_active_profiler")
def test_a_failing_export_warns_and_the_observer_is_still_removed(monkeypatch):
    from unittest.mock import MagicMock

    fake_prof = MagicMock()
    fake_prof.export_chrome_trace.side_effect = RuntimeError("export failed")
    calls = _finalize_with(monkeypatch, fake_prof)

    with pytest.warns(RuntimeWarning, match=r"export_chrome_trace.*device_rank0_w0\.json.*export failed"):
        assert dt._patched_worker_loop() == "ret"

    fake_prof.stop_trace.assert_called_once_with()
    assert calls == ["disable", "remove"]


@pytest.mark.usefixtures("no_active_profiler")
def test_the_worker_loop_finishes_the_other_steps_when_stop_trace_and_export_fail(monkeypatch):
    from unittest.mock import MagicMock

    fake_prof = MagicMock()
    fake_prof.stop_trace.side_effect = RuntimeError("stop failed")
    fake_prof.export_chrome_trace.side_effect = RuntimeError("export failed")
    calls = _finalize_with(monkeypatch, fake_prof)

    with pytest.warns(RuntimeWarning) as caught:
        assert dt._patched_worker_loop() == "ret"

    assert len(caught) == 2
    fake_prof.stop_trace.assert_called_once_with()
    fake_prof.export_chrome_trace.assert_called_once_with("device_rank0_w0.json")
    assert calls == ["disable", "remove"]


@pytest.mark.usefixtures("no_active_profiler")
def test_the_worker_loop_removes_the_observer_when_disable_fails(monkeypatch):
    from unittest.mock import MagicMock

    from chakra.src.capture.storage import dataloader_tracker

    calls: list[str] = []

    def _fail():
        raise RuntimeError("disable failed")

    monkeypatch.setattr(dataloader_tracker, "_WORKER_PROFILE", MagicMock())
    monkeypatch.setattr(dataloader_tracker, "_WORKER_DEVICE_PATH", None)
    monkeypatch.setattr(dataloader_tracker, "_ORIG_WORKER_LOOP", lambda *a, **_kw: "ret")
    monkeypatch.setattr(dataloader_tracker, "_disable_execution_trace_observer", _fail)
    monkeypatch.setattr(dataloader_tracker, "_remove_execution_trace_observer", lambda: calls.append("remove"))

    assert dataloader_tracker._patched_worker_loop() == "ret"
    assert calls == ["remove"]


# --- the index queue wrapper -------------------------------------------------------------


class _FakeQueue:
    """Stands in for the index queue: ``get`` returns the items in turn."""

    custom = "from the real queue"

    def __init__(self, *items):
        self._items = list(items)
        self.get_calls: list[tuple] = []

    def get(self, *args, **kwargs):
        self.get_calls.append((args, kwargs))
        item = self._items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_the_queue_wrapper_sets_the_task_index_from_a_task_tuple():
    task = (7, [1, 2])
    wrapper = dt._IndexQueueSpy(_FakeQueue(task))
    assert wrapper.get(timeout=5.0) is task
    assert batch_position.task == 7
    assert batch_position.iterator == 0


def test_the_queue_wrapper_adds_one_to_the_iterator_number_on_a_resume():
    resume = torch_worker._ResumeIteration(123)
    wrapper = dt._IndexQueueSpy(_FakeQueue(resume, (0, [0]), resume))
    batch_position.task = 9
    assert wrapper.get() is resume
    assert batch_position.iterator == 1
    assert batch_position.task == 9  # a resume has no task
    wrapper.get()
    assert wrapper.get() is resume
    assert batch_position.iterator == 2


def test_the_queue_wrapper_ignores_the_stop_signal():
    batch_position.iterator = 3
    batch_position.task = 4
    wrapper = dt._IndexQueueSpy(_FakeQueue(None))
    assert wrapper.get() is None
    assert (batch_position.iterator, batch_position.task) == (3, 4)


def test_the_queue_wrapper_passes_the_arguments_the_errors_and_the_attributes_on():
    real = _FakeQueue(queue.Empty(), (1, [0]))
    wrapper = dt._IndexQueueSpy(real)
    with pytest.raises(queue.Empty):
        wrapper.get(timeout=5.0)
    wrapper.get(True, timeout=1.0)
    assert real.get_calls == [((), {"timeout": 5.0}), ((True,), {"timeout": 1.0})]
    assert wrapper.custom == "from the real queue"
    assert batch_position.task == 1


def test_index_queue_is_the_third_parameter_of_the_installed_worker_loop():
    # The patched worker loop reads the queue by position: this guards a change of torch.
    parameters = list(inspect.signature(torch_worker._worker_loop).parameters)
    assert parameters[2] == "index_queue"


def _spy_on_worker_loop(monkeypatch):
    seen = []
    monkeypatch.setattr(dt, "_WORKER_PROFILE", None)
    monkeypatch.setattr(dt, "_ORIG_WORKER_LOOP", lambda *a, **kw: seen.append((a, kw)))
    return seen


@pytest.mark.usefixtures("no_active_profiler")
def test_the_worker_loop_gets_the_wrapped_queue_as_a_positional_argument(monkeypatch):
    seen = _spy_on_worker_loop(monkeypatch)
    real = _FakeQueue((2, [0]))
    dt._patched_worker_loop("kind", "holder", real, "data_queue")
    ((args, kwargs),) = seen
    assert args[:2] == ("kind", "holder")
    assert args[3] == "data_queue"
    assert isinstance(args[2], dt._IndexQueueSpy)
    assert args[2].get() == (2, [0])
    assert kwargs == {}


@pytest.mark.usefixtures("no_active_profiler")
def test_the_worker_loop_gets_the_wrapped_queue_as_a_keyword_argument(monkeypatch):
    seen = _spy_on_worker_loop(monkeypatch)
    real = _FakeQueue((2, [0]))
    dt._patched_worker_loop("kind", index_queue=real, data_queue="data_queue")
    ((args, kwargs),) = seen
    assert args == ("kind",)
    assert set(kwargs) == {"index_queue", "data_queue"}
    assert isinstance(kwargs["index_queue"], dt._IndexQueueSpy)
    assert kwargs["index_queue"].get() == (2, [0])


# --- the batch numbers of the main side --------------------------------------------------


class _Marks:
    """The names of the batch marks of both sides, in the order they happen."""

    def __init__(self, monkeypatch):
        self.names: list[str] = []
        monkeypatch.setattr(dt, "emit_batch", lambda **fields: self.names.append(encode(KIND_BATCH, **fields)))
        monkeypatch.setattr(batch_sync, "record_function", self)

    def __call__(self, name):
        self.names.append(name)
        return contextlib.nullcontext()

    def of(self, dl_kind):
        return [
            n.split("|", 1)[1] for n in self.names if f"dl_kind={dl_kind}|" in n or n.endswith(f"dl_kind={dl_kind}")
        ]


def test_two_iterators_and_two_loaders_without_workers_keep_their_own_numbers(monkeypatch):
    marks = _Marks(monkeypatch)
    install_dataloader_tracker()
    assert batch_sync.install() is True
    try:
        loader_a = DataLoader(_Toy(), batch_size=4, num_workers=0)
        loader_b = DataLoader(_Toy(), batch_size=4, num_workers=0)
        first = iter(loader_a)  # iterator 0 of loader A
        second = iter(loader_a)  # iterator 1 of loader A
        other = iter(loader_b)  # loader 1, iterator 0: the iterator count is per loader
        # Use them in turn. Each next() must set the numbers of its own iterator.
        next(first)
        next(second)
        next(other)
        next(first)
    finally:
        batch_sync.uninstall()
        uninstall_dataloader_tracker()

    assert marks.of("iter") == [
        "dl_kind=iter|loader=0|epoch=0|iterator=0",
        "dl_kind=iter|loader=0|epoch=1|iterator=1",
        "dl_kind=iter|loader=1|epoch=0|iterator=0",
    ]
    assert marks.of("produce") == [
        "dl_kind=produce|loader=0|iterator=0|seq=0|worker_id=-1",
        "dl_kind=produce|loader=0|iterator=1|seq=0|worker_id=-1",
        "dl_kind=produce|loader=1|iterator=0|seq=0|worker_id=-1",
        "dl_kind=produce|loader=0|iterator=0|seq=1|worker_id=-1",
    ]
    assert marks.of("consume") == [
        "dl_kind=consume|loader=0|iterator=0|seq=0",
        "dl_kind=consume|loader=0|iterator=1|seq=0",
        "dl_kind=consume|loader=1|iterator=0|seq=0",
        "dl_kind=consume|loader=0|iterator=0|seq=1",
    ]


def test_two_loaders_get_the_numbers_0_and_1_and_a_second_iter_keeps_the_number(monkeypatch):
    monkeypatch.setattr(dt, "_ORIG_ITER", lambda loader: _NoRcvd())
    loader_a = DataLoader(_Toy(), batch_size=4, num_workers=0)
    loader_b = DataLoader(_Toy(), batch_size=4, num_workers=0)
    dt._wrapped_iter(loader_a)
    dt._wrapped_iter(loader_b)
    dt._wrapped_iter(loader_a)
    assert (loader_a._chakra_capture_loader_number, loader_b._chakra_capture_loader_number) == (0, 1)
    dt._wrapped_iter(DataLoader(_Toy(), batch_size=4, num_workers=0))
    assert batch_position.loader == 2


class _FakeInner:
    """A multi-process iterator: ``_rcvd_idx`` is the index of the next task to return."""

    def __init__(self, rcvd_after_each):
        self._after = list(rcvd_after_each)
        self._rcvd_idx = 0

    def __next__(self):
        self._rcvd_idx = self._after.pop(0)
        return "batch"


class _NoRcvd:
    def __init__(self):
        self.calls = 0

    def __next__(self):
        self.calls += 1
        return "batch"


class _NotANumber:
    _rcvd_idx = "x"

    def __next__(self):
        return "batch"


def _consumes(monkeypatch, inner, nexts):
    calls = []
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))
    monkeypatch.setattr(dt, "_ORIG_ITER", lambda loader: inner)
    wrapped = dt._wrapped_iter(DataLoader(_Toy(), batch_size=4, num_workers=0))
    for _ in range(nexts):
        next(wrapped)
    return [c["seq"] for c in calls if c["dl_kind"] == "consume"]


def test_the_consume_seq_is_the_task_index_the_inner_iterator_returned(monkeypatch):
    # After task 0 and task 1 the index is 1 and 2. An iterable dataset that ended in one worker
    # skips a task, so the third batch is task 3 (index 4 after it).
    assert _consumes(monkeypatch, _FakeInner([1, 2, 4]), nexts=3) == [0, 1, 3]


def test_the_consume_of_a_multi_process_loader_that_is_not_in_order_has_no_seq(monkeypatch):
    calls = []
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))
    monkeypatch.setattr(dt, "_ORIG_ITER", lambda loader: _FakeInner([1, 3]))
    loader = DataLoader(_Toy(), batch_size=4, num_workers=2)
    loader.in_order = False  # a torch without the argument has no such attribute: set it as a newer torch does
    wrapped = dt._wrapped_iter(loader)
    next(wrapped)
    next(wrapped)
    assert [c for c in calls if c["dl_kind"] == "consume"] == [
        {"dl_kind": "consume", "loader": 0, "iterator": 0},
        {"dl_kind": "consume", "loader": 0, "iterator": 0},
    ]


def test_the_consume_of_a_loader_without_workers_has_a_seq_even_when_it_is_not_in_order(monkeypatch):
    loader = DataLoader(_Toy(), batch_size=4, num_workers=0)
    loader.in_order = False
    calls = []
    monkeypatch.setattr(dt, "emit_batch", lambda **fields: calls.append(fields))
    monkeypatch.setattr(dt, "_ORIG_ITER", lambda loader: _NoRcvd())
    next(dt._wrapped_iter(loader))
    assert [c["seq"] for c in calls if c["dl_kind"] == "consume"] == [0]


def test_the_consume_seq_falls_back_to_the_batch_count_without_a_task_index(monkeypatch):
    assert _consumes(monkeypatch, _NoRcvd(), nexts=3) == [0, 1, 2]
    assert _consumes(monkeypatch, _NotANumber(), nexts=2) == [0, 1]


def test_the_loader_and_iterator_numbers_are_set_before_the_original_iter_runs(monkeypatch):
    # Torch forks the workers inside the original __iter__. A worker gets the numbers at that moment.
    seen = []

    def orig_iter(loader):
        seen.append((batch_position.loader, batch_position.iterator))
        return _NoRcvd()

    monkeypatch.setattr(dt, "_ORIG_ITER", orig_iter)
    loader = DataLoader(_Toy(), batch_size=4, num_workers=0)
    dt._wrapped_iter(loader)
    dt._wrapped_iter(loader)
    dt._wrapped_iter(DataLoader(_Toy(), batch_size=4, num_workers=0))
    assert seen == [(0, 0), (0, 1), (1, 0)]
