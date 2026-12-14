# Copyright (c) 2026 Keysight Technologies, Inc.

"""End-to-end smoke: run a tiny PyTorch loop with overlay enabled and assert
that the captured Kineto trace JSON contains overlay-emitted user_annotation
events with the expected name patterns."""

import json
import threading

import torch
from chakra.src.capture.storage import _emit
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from torch.utils.data import DataLoader, Dataset

# Read at import, before the autouse fixture patches it.
_REAL_PROFILER_ACTIVE = _emit._profiler_active


class _ToyDataset(Dataset):
    def __init__(self, root):
        self._root = root
        for i in range(8):
            (root / f"x{i}.bin").write_bytes(b"abcd" * 16)

    def __len__(self):
        return 8

    def __getitem__(self, idx):
        with open(self._root / f"x{idx}.bin", "rb") as f:
            data = f.read()
        return torch.tensor(list(data[:8]), dtype=torch.uint8)


def test_smoke_overlay_emits_storage_ops(tmp_path):
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        ds = wrap_dataset(_ToyDataset(tmp_path))
        loader = DataLoader(ds, batch_size=4, num_workers=0)

        trace_path = tmp_path / "device_0.json"
        ckpt_path = tmp_path / "ckpt.pt"

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            for batch in loader:
                _ = batch.float().mean()
            torch.save({"step": 1}, ckpt_path)
        prof.export_chrome_trace(trace_path.as_posix())
    finally:
        disable_storage_capture()

    data = json.loads(trace_path.read_text())
    names = [e.get("name", "") for e in data["traceEvents"]]
    storage_ops = [n for n in names if n.startswith("storage_op|")]
    checkpoint_evts = [n for n in names if n.startswith("checkpoint|")]
    dataset_reads = [n for n in names if n.startswith("batch|") and "dl_kind=getitem" in n]
    saves = [n for n in storage_ops if "fs_op=write" in n]

    # 8 dataset items, 1 checkpoint shard, 1 checkpoint marker.
    assert len(dataset_reads) >= 8, f"got dataset_reads={dataset_reads!r}"
    assert len(saves) >= 1, f"got saves={saves!r}"
    assert len(checkpoint_evts) >= 1, f"got checkpoint_evts={checkpoint_evts!r}"


def test_inner_storage_ops_are_nested_under_dataset_region(tmp_path):  # noqa: C901 (copied test with several loops)
    """The dataset wrapper's batch|... region must enclose any
    open/read/close that fire during __getitem__, so the host trace's
    ctrl_deps point those inner ops at the dataset region (not at a
    sibling parent)."""
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        ds = wrap_dataset(_ToyDataset(tmp_path))
        loader = DataLoader(ds, batch_size=2, num_workers=0)
        host_path = tmp_path / "host_0.json"

        et_obs = torch.profiler.ExecutionTraceObserver()
        et_obs.register_callback(host_path.as_posix())
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            execution_trace_observer=et_obs,
        ):
            for _ in loader:
                pass
    finally:
        disable_storage_capture()

    host = json.loads(host_path.read_text())
    nodes = host["nodes"]
    by_id = {n["id"]: n for n in nodes}

    def is_dataset_region(name: str) -> bool:
        # canonical getitem region: dl_kind=getitem, no pathname (no file behind it)
        return name.startswith("batch|") and "dl_kind=getitem" in name

    def is_inner_read(name: str) -> bool:
        return (
            name.startswith("storage_op|storage_level=fs|fs_op=read|") and "pathname=" in name and "size_bytes=" in name
        )

    def is_inner_open(name: str) -> bool:
        return name.startswith("storage_op|storage_level=fs|fs_op=open|") and "pathname=" in name

    inner_ops = [n for n in nodes if is_inner_read(n["name"]) or is_inner_open(n["name"])]
    assert inner_ops, "expected at least one inner storage op in host trace"

    # ctrl_deps may be a single int (most chakra hosts) or a list.
    def parents_of(n):
        cd = n.get("ctrl_deps", [])
        if isinstance(cd, int):
            return [cd]
        return list(cd)

    for op in inner_ops:
        # Walk up the ctrl_deps chain until we hit the nearest enclosing getitem region.
        seen: set[int] = set()
        cur_ids = parents_of(op)
        found = False
        while cur_ids and not found:
            next_level: list[int] = []
            for pid in cur_ids:
                if pid in seen or pid not in by_id:
                    continue
                seen.add(pid)
                pn = by_id[pid]
                if is_dataset_region(pn["name"]):
                    found = True
                    break
                next_level.extend(parents_of(pn))
            cur_ids = next_level
        assert found, (
            f"inner op {op['name']!r} (id={op['id']}) has no ancestor dataset region; ctrl_deps chain: {parents_of(op)}"
        )


def test_the_one_time_marks_are_sent_when_the_loop_runs_in_a_thread_that_did_not_enter_the_profiler(
    monkeypatch, tmp_path
):
    """The profiler flag is per thread; the trace observer records every thread."""
    monkeypatch.setattr(_emit, "_profiler_active", _REAL_PROFILER_ACTIVE)
    host_path = tmp_path / "host_0.json"
    enable_storage_capture(backend_hint="local_tmpfs")
    try:
        loader = DataLoader(wrap_dataset(_ToyDataset(tmp_path)), batch_size=4, num_workers=0)
        et_obs = torch.profiler.ExecutionTraceObserver()
        et_obs.register_callback(host_path.as_posix())

        def _train():
            for _ in loader:
                pass

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], execution_trace_observer=et_obs):
            thread = threading.Thread(target=_train)
            thread.start()
            thread.join()
    finally:
        disable_storage_capture()

    names = [n["name"] for n in json.loads(host_path.read_text())["nodes"]]
    assert len([n for n in names if n.startswith("batch|") and "dl_kind=recipe" in n]) == 1
    assert len([n for n in names if n.startswith("chakra_global_metadata|")]) == 1
