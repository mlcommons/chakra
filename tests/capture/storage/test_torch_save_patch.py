# Copyright (c) 2026 Keysight Technologies, Inc.

import io

import pytest
import torch
from chakra.src.capture.storage import torch_save_patch
from chakra.src.capture.storage._patterns import parse
from chakra.src.capture.storage._state import suppress_capture
from chakra.src.capture.storage.checkpoint_total import fold_checkpoint_totals
from chakra.src.capture.storage.torch_save_patch import (
    install_torch_save_patch,
    uninstall_torch_save_patch,
)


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


def test_save_emits_checkpoint_and_storage_write(monkeypatch, tmp_path):
    captured = _captured_record_function_names(monkeypatch)
    install_torch_save_patch()
    try:
        target = tmp_path / "ckpt.pt"
        torch.save({"x": torch.zeros(4)}, target.as_posix())
    finally:
        uninstall_torch_save_patch()
    assert any(n.startswith("checkpoint|") for n in captured), captured
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=write|") for n in captured), captured
    assert any("func=torch.save" in n for n in captured if n.startswith("checkpoint|")), captured
    assert any("func=torch.save" in n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=write|")), (
        captured
    )


def test_load_emits_storage_read(monkeypatch, tmp_path):
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.zeros(4)}, target.as_posix())  # unpatched first
    captured = _captured_record_function_names(monkeypatch)
    install_torch_save_patch()
    try:
        torch.load(target.as_posix(), weights_only=False)
    finally:
        uninstall_torch_save_patch()
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=read|") for n in captured), captured
    assert any("func=torch.load" in n for n in captured), captured


def test_install_then_uninstall_is_idempotent():
    install_torch_save_patch()
    install_torch_save_patch()
    uninstall_torch_save_patch()
    uninstall_torch_save_patch()


@pytest.fixture
def patched():
    install_torch_save_patch()
    try:
        yield
    finally:
        uninstall_torch_save_patch()


@pytest.mark.usefixtures("patched")
def test_a_suppressed_save_and_load_send_nothing_and_return_the_result(monkeypatch, tmp_path):
    captured = _captured_record_function_names(monkeypatch)
    target = tmp_path / "ckpt.pt"
    with suppress_capture():
        torch.save({"x": torch.arange(3)}, target.as_posix())
        loaded = torch.load(target.as_posix(), weights_only=False)
    assert loaded["x"].tolist() == [0, 1, 2]
    assert captured == []


@pytest.mark.usefixtures("patched")
def test_a_save_to_a_buffer_has_no_file_size(monkeypatch):
    # A buffer has no name and no size on disk: the path is a placeholder and the size is -1.
    captured = _captured_record_function_names(monkeypatch)
    buffer = io.BytesIO()
    torch.save({"x": torch.arange(3)}, buffer)
    buffer.seek(0)
    assert torch.load(buffer, weights_only=False)["x"].tolist() == [0, 1, 2]
    assert any("uri=file://<file-like>" in n and "func=torch.save" in n for n in captured), captured
    assert any(n.startswith("checkpoint|") and "total_bytes=-1" in n for n in captured), captured
    assert any("func=torch.load" in n and "pathname=file://<file-like>" in n and "size_bytes=-1" in n for n in captured)


def test_the_path_of_an_open_file_is_its_name(tmp_path):
    with open(tmp_path / "ckpt.pt", "wb") as handle:
        assert torch_save_patch._path_of(handle) == str(tmp_path / "ckpt.pt")


def test_the_path_of_a_buffer_is_a_placeholder():
    assert torch_save_patch._path_of(io.BytesIO()) == "<file-like>"


@pytest.mark.usefixtures("patched")
def test_a_save_that_is_called_inside_a_checkpoint_passes_through(monkeypatch, tmp_path):
    from chakra.src.capture.storage._state import checkpoint_scope

    captured = _captured_record_function_names(monkeypatch)
    target = tmp_path / "ckpt.pt"
    with checkpoint_scope():
        torch.save({"x": torch.arange(2)}, target.as_posix())
    assert captured == []
    assert torch.load(target.as_posix(), weights_only=False)["x"].tolist() == [0, 1]


@pytest.mark.usefixtures("patched")
def test_a_hooked_save_and_load_work_with_no_profiler_active(tmp_path):
    target = tmp_path / "ckpt.pt"
    torch.save({"x": torch.arange(5)}, target.as_posix())
    assert torch.load(target.as_posix(), weights_only=False)["x"].tolist() == [0, 1, 2, 3, 4]


@pytest.mark.usefixtures("patched")
def test_a_failed_save_raises_its_error_and_still_sends_the_total_bytes_marker(
    monkeypatch, capture_record_function, tmp_path
):
    captured = capture_record_function(monkeypatch)
    target = tmp_path / "missing_dir" / "ckpt.pt"
    with pytest.raises((OSError, RuntimeError)) as failure:
        torch.save({"x": torch.arange(3)}, target.as_posix())
    assert "missing_dir" in str(failure.value)
    checkpoints = [parse(n)[1] for n in captured.names() if n.startswith("checkpoint|")]
    (region,) = [f for f in checkpoints if "op_id" in f]
    (marker,) = [f for f in checkpoints if "total_bytes" in f]
    assert marker["checkpoint_id"] == region["checkpoint_id"]
    assert marker["total_bytes"] == "-1"


@pytest.mark.usefixtures("patched")
def test_a_failed_save_raises_the_error_of_the_original_save(monkeypatch, tmp_path):
    error = RuntimeError("the save failed")

    def _failing_save(*args, **kwargs):
        raise error

    monkeypatch.setattr(torch_save_patch, "_ORIG_SAVE", _failing_save)
    with pytest.raises(RuntimeError) as failure:
        torch.save({"x": torch.arange(3)}, (tmp_path / "ckpt.pt").as_posix())
    assert failure.value is error


@pytest.mark.usefixtures("patched")
def test_the_region_and_marker_of_a_failed_save_fold_in_the_merge(monkeypatch, capture_record_function, tmp_path):
    captured = capture_record_function(monkeypatch)
    with pytest.raises((OSError, RuntimeError)):
        torch.save({"x": torch.arange(3)}, (tmp_path / "missing_dir" / "ckpt.pt").as_posix())
    nodes = [dict(node) for node in captured._nodes]
    assert fold_checkpoint_totals(nodes) == 1
    (region,) = [n for n in nodes if n["name"].startswith("checkpoint|")]
    assert parse(region["name"])[1]["total_bytes"] == "-1"
