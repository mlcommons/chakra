# Copyright (c) 2026 Keysight Technologies, Inc.

"""Demo-style end-to-end: enable → train on disk I/O → merge → StoragePass convert.

Mirrors the kaitrace ``storage_capture_demo`` path in one pytest: synthetic
on-disk dataset, short train loop with a checkpoint, host ET, ``merge_all``,
then ``PyTorchConverter`` with ``StoragePass``. Asserts typed storage and
data-op nodes in the ``.et`` file.

Worker-process merge is covered by ``test_workers_integration`` (child
interpreter). This test stays in-process with ``num_workers=0`` so it is
stable under pytest on macOS.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from chakra.schema.protobuf.et_def_pb2 import (
    DATA_OP_CHECKPOINT,
    DATA_OP_DATALOADER,
    DATA_OP_NODE,
    STORAGE_NODE,
)
from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from chakra.src.capture.storage.storage_pass import StoragePass
from chakra.src.capture.storage.trace_merge import merge_all
from chakra.src.converter.pytorch_converter import PyTorchConverter
from torch.utils.data import DataLoader, Dataset

from tests.test_pipeline_outputs import decode_et

_NUM_ITEMS = 16
_ITEM_BYTES = 256
_BATCH_SIZE = 4
_STEPS = 4


class _SyntheticImageDataset(Dataset):
    """Small on-disk files, like an image dataset, so capture sees real open/read."""

    def __init__(self, root: Path, n: int = _NUM_ITEMS, item_bytes: int = _ITEM_BYTES) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.n = n
        self.item_bytes = item_bytes
        for i in range(n):
            path = self.root / f"item_{i:04d}.bin"
            if not path.exists() or path.stat().st_size != item_bytes:
                path.write_bytes(b"\x00" * item_bytes)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        path = self.root / f"item_{idx:04d}.bin"
        with open(path, "rb") as handle:
            data = handle.read()
        x = torch.tensor(list(data[:64]), dtype=torch.uint8).float() / 255.0
        y = idx % 10
        return x, y


class _ToyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(64, 32)
        self.l2 = nn.Linear(32, 10)

    def forward(self, x):
        return self.l2(torch.relu(self.l1(x)))


def _node_type(node: dict) -> int | None:
    value = node.get("type")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        mapping = {
            "STORAGE_NODE": STORAGE_NODE,
            "DATA_OP_NODE": DATA_OP_NODE,
        }
        return mapping.get(value)
    return None


def _data_op(node: dict) -> int | None:
    value = node.get("data_op")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        mapping = {
            "DATA_OP_DATALOADER": DATA_OP_DATALOADER,
            "DATA_OP_CHECKPOINT": DATA_OP_CHECKPOINT,
        }
        return mapping.get(value)
    return None


def test_storage_capture_demo_enable_train_merge_convert(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    out = tmp_path / "out"
    out.mkdir()
    host_trace = out / "host_rank0.json"
    ckpt_path = out / "ckpt_rank0.pt"

    torch.autograd.set_multithreading_enabled(False)

    enable_storage_capture(
        backend_hint="local_tmpfs",
        dataset_root=str(data_root),
        checkpoint_root=str(out),
    )
    try:
        ds = wrap_dataset(_SyntheticImageDataset(data_root))
        loader = DataLoader(ds, batch_size=_BATCH_SIZE, num_workers=0, shuffle=False)
        it = iter(loader)

        model = _ToyMLP()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        crit = nn.CrossEntropyLoss()

        et_obs = torch.profiler.ExecutionTraceObserver()
        et_obs.register_callback(host_trace.as_posix())

        steps_done = 0
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            execution_trace_observer=et_obs,
        ):
            for _ in range(_STEPS):
                try:
                    x, y = next(it)
                except StopIteration:
                    it = iter(loader)
                    x, y = next(it)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
                steps_done += 1
            torch.save({"step": steps_done, "state_dict": model.state_dict()}, ckpt_path.as_posix())
    finally:
        disable_storage_capture()

    assert host_trace.is_file(), "main host ET missing"
    assert ckpt_path.is_file(), "checkpoint missing"

    merged = merge_all(str(out))
    assert merged, "merge_all returned no files"
    merged_path = Path(merged[0])
    assert merged_path.name == "host_rank0_merged.json"
    assert merged_path.is_file()

    et_path = out / "trace.et"
    PyTorchConverter().convert(str(merged_path), str(et_path), False, passes=[StoragePass()])
    assert et_path.is_file()

    decoded = decode_et(et_path)
    nodes = decoded["nodes"]
    storage = [n for n in nodes if _node_type(n) == STORAGE_NODE]
    dataloader = [n for n in nodes if _node_type(n) == DATA_OP_NODE and _data_op(n) == DATA_OP_DATALOADER]
    checkpoint = [n for n in nodes if _node_type(n) == DATA_OP_NODE and _data_op(n) == DATA_OP_CHECKPOINT]

    assert storage, "expected STORAGE_NODE entries after StoragePass"
    assert dataloader, "expected DATA_OP_DATALOADER nodes"
    assert checkpoint, "expected DATA_OP_CHECKPOINT nodes"
