# Copyright (c) 2026 Keysight Technologies, Inc.

import builtins
import io
import os as _os
import subprocess
import sys
from typing import Any

import pytest
from chakra.src.capture.storage import marks, posix_fallback
from chakra.src.capture.storage._patterns import parse
from chakra.src.capture.storage._state import checkpoint_scope, set_dataset_idx, suppress_capture
from chakra.src.capture.storage.enable import disable_storage_capture, enable_storage_capture
from chakra.src.capture.storage.posix_fallback import (
    _mode_flags,
    install_posix_fallback,
    uninstall_posix_fallback,
)


def test_open_outside_dataset_emits_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "f.txt"
    p.write_text("x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    assert captured == []


def test_open_inside_dataset_emits_storage_op(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "f.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(2)
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert any(n.startswith("storage_op|storage_level=fs|fs_op=open|") for n in captured), captured
    # PathLike resolves to a real file:// URI, never the <fd> placeholder.
    assert any(f"pathname=file://{p}" in n for n in captured), captured
    assert not any("pathname=file:///<fd>" in n for n in captured), captured
    # The current sample index rides the marker as `idx` (canonical), not dataset_idx.
    assert any("|idx=2" in n for n in captured), captured
    assert not any("dataset_idx=" in n for n in captured), captured


def test_open_of_a_path_with_a_pipe_does_not_raise(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "a|b.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(0)
    try:
        with open(p, "rb") as fh:
            assert fh.read() == b"hello"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert any(f"pathname=file://{tmp_path}/a%7Cb.txt|" in n for n in captured), captured


def test_open_with_string_path_resolves_uri(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "g.txt"
    p.write_text("y")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(3)
    try:
        with open(str(p), "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert any(f"pathname=file://{p}" in n for n in captured), captured


def test_read_emits_storage_op_with_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "h.bin"
    payload = b"abcd" * 16  # 64 bytes
    p.write_bytes(payload)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(4)
    try:
        with open(p, "rb") as fh:
            data = fh.read()
            assert data == payload
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=read|") and "size_bytes=" in n]
    assert any(f"size_bytes={len(payload)}" in n for n in reads), reads
    assert any(f"pathname=file://{p}" in n for n in reads), reads
    # func attr distinguishes which Python file method produced the event.
    assert any("func=read" in n for n in reads), reads


def test_func_attr_distinguishes_read_read1_readinto(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "rmix.bin"
    p.write_bytes(b"x" * 32)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(20)
    try:
        with open(p, "rb") as fh:
            fh.read1(8)
            fh.readinto(bytearray(8))
            fh.read(8)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    funcs = []
    for n in captured:
        if n.startswith("storage_op|storage_level=fs|fs_op=read|"):
            for part in n.split("|")[1:]:
                if part.startswith("func="):
                    funcs.append(part[len("func=") :])
                    break
    assert "read" in funcs, funcs
    assert "read1" in funcs, funcs
    assert "readinto" in funcs, funcs


def test_open_emits_func_builtins_open(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "o.bin"
    p.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(21)
    try:
        with open(p, "rb"):
            pass
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    opens = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=open|")]
    assert any("func=builtins.open" in n for n in opens), opens


@pytest.mark.parametrize(
    "mode, flags",
    [
        ("r", _os.O_RDONLY),
        ("rb", _os.O_RDONLY),
        ("rt", _os.O_RDONLY),
        ("r+b", _os.O_RDWR),
        ("wb", _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC),
        ("w+", _os.O_RDWR | _os.O_CREAT | _os.O_TRUNC),
        ("ab", _os.O_WRONLY | _os.O_CREAT | _os.O_APPEND),
        ("a+b", _os.O_RDWR | _os.O_CREAT | _os.O_APPEND),
        ("xb", _os.O_WRONLY | _os.O_CREAT | _os.O_EXCL),
        ("x+", _os.O_RDWR | _os.O_CREAT | _os.O_EXCL),
    ],
)
def test_mode_flags_match_the_open_2_flags_fileio_builds(mode, flags):
    assert _mode_flags(mode) == flags


@pytest.mark.parametrize("mode", ["", "b", "rw", "wa", 3])
def test_mode_flags_is_none_for_a_mode_open_rejects(mode):
    assert _mode_flags(mode) is None


def test_open_emits_flags_from_the_mode(monkeypatch, tmp_path, capture_record_function):
    written = tmp_path / "w.bin"
    read = tmp_path / "r.bin"
    read.write_bytes(b"x")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(22)
    try:
        # pathlib.Path.open reaches the patch through io.open, with the mode positional.
        with written.open("wb"):
            pass
        with open(read, mode="rb"):
            pass
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    opens = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=open|")]
    assert len(opens) == 2, opens
    assert f"|flags={_os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC}|" in opens[0] + "|", opens
    assert "|flags=0|" in opens[1] + "|", opens


def test_partial_read_emits_actual_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "i.bin"
    p.write_bytes(b"x" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(5)
    try:
        with open(p, "rb") as fh:
            chunk = fh.read(40)
            assert len(chunk) == 40
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=read|") and "size_bytes=" in n]
    assert any("size_bytes=40" in n for n in reads), reads


def _op_fields(captured, fs_op):
    """The parsed field dicts of every captured marker with this fs_op."""
    out = []
    for name in captured:
        parts = name.split("|")
        if parts[0] != "storage_op":
            continue
        fields = dict(part.split("=", 1) for part in parts[1:] if "=" in part)
        if fields.get("fs_op") == fs_op:
            out.append(fields)
    return out


def test_sequential_reads_emit_advancing_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "seq.bin"
    p.write_bytes(b"x" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(30)
    try:
        with open(p, "rb") as fh:
            fh.read(40)
            fh.read(30)
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f.get("offset"), f.get("size_bytes")) for f in reads] == [
        ("0", "40"),
        ("40", "30"),
        ("70", "30"),
    ], reads


def test_read_after_seek_emits_the_seek_target(monkeypatch, tmp_path, capture_record_function):
    """The parquet access shape: seek to a byte range, then read it."""
    p = tmp_path / "seek.bin"
    p.write_bytes(b"y" * 100)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(31)
    try:
        with open(p, "rb") as fh:
            fh.seek(64)
            fh.read(16)
            fh.seek(-8, _os.SEEK_END)
            fh.read(8)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f.get("offset"), f.get("size_bytes")) for f in reads] == [
        ("64", "16"),
        ("92", "8"),
    ], reads


def test_read1_and_readinto_emit_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "mixoff.bin"
    p.write_bytes(b"z" * 32)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(32)
    try:
        with open(p, "rb") as fh:
            fh.read1(8)
            fh.readinto(bytearray(8))
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert [(f["func"], f.get("offset")) for f in reads] == [
        ("read1", "0"),
        ("readinto", "8"),
    ], reads


def test_writes_emit_advancing_offsets(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "woff.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(33)
    try:
        with open(p, "wb") as fh:
            fh.write(b"abcde")
            fh.write(b"fgh")
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    writes = _op_fields(captured, "write")
    assert [(f.get("offset"), f.get("size_bytes")) for f in writes] == [
        ("0", "5"),
        ("5", "3"),
    ], writes


def test_text_mode_read_omits_offset(monkeypatch, tmp_path, capture_record_function):
    """A text handle's tell() is an opaque decoder cookie, not a byte offset,
    so no offset is reported rather than a misleading one."""
    p = tmp_path / "t.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(34)
    try:
        with open(p, "r") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert reads, captured
    assert all("offset" not in f for f in reads), reads


def test_unseekable_read_omits_offset(monkeypatch, tmp_path, capture_record_function):
    """A pipe has no position; tell() raises ESPIPE and no offset is reported."""
    read_fd, write_fd = _os.pipe()
    _os.write(write_fd, b"abc")
    _os.close(write_fd)
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(35)
    try:
        with open(read_fd, "rb") as fh:
            assert fh.read() == b"abc"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    reads = _op_fields(captured, "read")
    assert reads, captured
    assert all("offset" not in f for f in reads), reads


def test_with_block_emits_close(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "wb.bin"
    p.write_bytes(b"abc")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(99)
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    closes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=close|")]
    assert len(closes) == 1, captured


def test_close_emits_storage_op(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "j.bin"
    p.write_bytes(b"k")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(6)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the test calls close() itself)
        fh.read()
        fh.close()
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    closes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=close|")]
    assert len(closes) >= 1, captured


def test_write_emits_storage_op_with_byte_count(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "k.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(7)
    payload = b"hello world"
    try:
        with open(p, "wb") as fh:
            fh.write(payload)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    writes = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=write|") and "size_bytes=" in n]
    assert any(f"size_bytes={len(payload)}" in n for n in writes), writes


def test_traced_file_falls_back_to_inner_attr(monkeypatch, tmp_path, capture_record_function):
    """Methods not on the proxy (e.g. seek, tell) pass through to the inner file."""
    p = tmp_path / "m.bin"
    p.write_bytes(b"0123456789")
    capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(8)
    try:
        with open(p, "rb") as fh:
            fh.seek(5)
            assert fh.tell() == 5
            assert fh.read() == b"56789"
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()


def test_install_uninstall_idempotent():
    install_posix_fallback()
    install_posix_fallback()
    uninstall_posix_fallback()
    uninstall_posix_fallback()
    # builtins.open must be the original after uninstall
    assert builtins.open.__module__ == "io" or builtins.open.__name__ == "open"


def test_os_fsync_emits_typed_marker(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "s.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(11)
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x" * 8)
        _os.fsync(fd)
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    syncs = [n for n in captured if n.startswith("storage_op|storage_level=fs|fs_op=fsync|")]
    assert len(syncs) == 1, captured
    assert any("func=os.fsync" in n for n in syncs)
    assert any("fd=" in n for n in syncs)


def test_os_pread_pwrite_emit_offset_and_size(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "pp.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    set_dataset_idx(12)
    try:
        fd = _os.open(str(p), _os.O_RDWR)
        data = _os.pread(fd, 4, 8)
        assert data == b"89ab"
        n = _os.pwrite(fd, b"ZZ", 2)
        assert n == 2
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    preads = [n for n in captured if "fs_op=pread|" in n]
    pwrites = [n for n in captured if "fs_op=pwrite|" in n]
    assert any("size_bytes=4" in n and "offset=8" in n for n in preads), preads
    assert any("size_bytes=2" in n and "offset=2" in n for n in pwrites), pwrites


def test_each_fs_call_runs_inside_its_own_span(monkeypatch, tmp_path, capture_record_function):
    """A node's start and duration are the call's own only if the call runs while its
    span is open."""
    p = tmp_path / "s.bin"
    p.write_bytes(b"0123456789")
    captured = capture_record_function(monkeypatch)
    fs_ops_open_during = {}

    def _fs_ops_open():
        return [parse(name)[1]["fs_op"] for name in captured.open_names()]

    class _RecordingFile(io.BytesIO):
        def read(self, size=-1):
            fs_ops_open_during["read"] = _fs_ops_open()
            return super().read(size)

        def close(self):
            fs_ops_open_during["close"] = _fs_ops_open()
            super().close()

    def _open(file, *args, **kwargs):
        fs_ops_open_during["open"] = _fs_ops_open()
        return _RecordingFile(b"0123456789")

    real_pread = _os.pread

    def _pread(fd, n, offset):
        fs_ops_open_during["pread"] = _fs_ops_open()
        return real_pread(fd, n, offset)

    monkeypatch.setattr(builtins, "open", _open)
    monkeypatch.setattr(_os, "pread", _pread)
    install_posix_fallback()
    set_dataset_idx(1)
    try:
        fh = open(p, "rb")  # noqa: SIM115 (the test calls close() itself)
        fh.read(4)
        fh.close()
        fd = _os.open(str(p), _os.O_RDONLY)
        _os.pread(fd, 2, 0)
        _os.close(fd)
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()
    assert fs_ops_open_during == {"open": ["open"], "read": ["read"], "close": ["close"], "pread": ["pread"]}


def test_os_fd_ops_outside_dataset_emit_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "q.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback()
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x")
        _os.fsync(fd)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    assert captured == []


def _record_scope_inode_calls(monkeypatch):
    calls = []

    class _Recorder(marks.Listener):
        def on_scope(self, kind, fields):
            if kind == "inode":
                calls.append((fields["dev"], fields["ino"]))

    monkeypatch.setattr(marks, "_listeners", (_Recorder(),))
    return calls


def test_open_under_dataset_root_seeds_inode(monkeypatch, tmp_path):
    p = tmp_path / "under.bin"
    p.write_bytes(b"x" * 16)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_open_outside_dataset_root_seeds_nothing(monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"y" * 8)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(root))
    try:
        with open(outside, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    assert calls == [], calls


def test_os_open_under_dataset_root_seeds_inode(monkeypatch, tmp_path):
    p = tmp_path / "fd_under.bin"
    p.write_bytes(b"z" * 4)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        fd = _os.open(str(p), _os.O_RDONLY)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_scope_inode_seeded_even_outside_dataset_region(monkeypatch, tmp_path):
    """An mmap-style dataset opens its file once outside any per-sample
    region; the inode must still be seeded into the scope."""
    p = tmp_path / "mmap.bin"
    p.write_bytes(b"m" * 32)
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    # No set_dataset_idx — emit early-returns, but scoping must still fire.
    try:
        with open(p, "rb") as fh:
            fh.read()
    finally:
        uninstall_posix_fallback()
    st = _os.stat(p)
    assert calls == [(st.st_dev, st.st_ino)], calls


def test_install_that_fails_half_way_patches_nothing(monkeypatch):
    # os.pread is read last. A missing one must not leave the earlier symbols patched.
    originals = (builtins.open, io.open, _os.open, _os.fsync)
    monkeypatch.delattr(_os, "pread")
    with pytest.raises(AttributeError):
        install_posix_fallback()
    assert (builtins.open, io.open, _os.open, _os.fsync) == originals


@pytest.fixture
def installed_in_dataset():
    """Install the hook and set a dataset index, so that every open returns a traced file."""
    install_posix_fallback()
    set_dataset_idx(1)
    try:
        yield
    finally:
        set_dataset_idx(None)
        uninstall_posix_fallback()


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_traced_file_that_is_used_while_capture_is_suppressed_sends_nothing(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "s.bin"
    p.write_bytes(b"0123456789abcdef")
    captured = capture_record_function(monkeypatch)
    with open(p, "r+b") as fh:
        before = len(captured)
        with suppress_capture():
            assert fh.read(2) == b"01"
            assert fh.read1(2) == b"23"
            buf = bytearray(2)
            assert fh.readinto(buf) == 2
            assert bytes(buf) == b"45"
            assert fh.write(b"ZZ") == 2
            fh.close()
        assert len(captured) == before
    assert fh.closed
    assert p.read_bytes() == b"012345ZZ89abcdef"


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_text_traced_file_iterates_over_its_lines(tmp_path):
    p = tmp_path / "lines.txt"
    p.write_text("a\nb\nc\n")
    with open(p) as fh:
        assert list(fh) == ["a\n", "b\n", "c\n"]


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_suppressed_open_returns_the_plain_file_and_sends_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "s.txt"
    p.write_text("hello")
    captured = capture_record_function(monkeypatch)
    with suppress_capture(), open(p) as fh:
        assert not isinstance(fh, posix_fallback._TracedFile)
        assert fh.read() == "hello"
    assert captured == []


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_suppressed_os_open_and_fd_calls_send_nothing(monkeypatch, tmp_path, capture_record_function):
    p = tmp_path / "fd.bin"
    p.write_bytes(b"0123456789")
    captured = capture_record_function(monkeypatch)
    with suppress_capture():
        fd = _os.open(str(p), _os.O_RDWR)
        try:
            assert _os.pread(fd, 3, 2) == b"234"
            assert _os.pwrite(fd, b"ZZ", 0) == 2
            _os.fsync(fd)
        finally:
            _os.close(fd)
    assert captured == []
    assert p.read_bytes() == b"ZZ23456789"


@pytest.mark.usefixtures("installed_in_dataset")
def test_an_open_with_a_bad_mode_raises_and_sends_the_open_without_flags(
    monkeypatch, tmp_path, capture_record_function
):
    # This records the current behaviour: a span is sent for an open that fails in mode parsing. Not a requirement.
    p = tmp_path / "m.txt"
    p.write_text("x")
    captured = capture_record_function(monkeypatch)
    with pytest.raises(ValueError), open(p, "rw"):
        pass
    opens = _op_fields(captured, "open")
    assert len(opens) == 1
    assert "flags" not in opens[0]
    assert opens[0]["idx"] == "1"


def test_the_path_of_a_closed_fd_is_none(tmp_path):
    # macOS has no /proc, and Linux has no link for a closed fd. Both raise OSError.
    fd = _os.open(str(tmp_path / "c.txt"), _os.O_WRONLY | _os.O_CREAT)
    _os.close(fd)
    assert posix_fallback._fd_path(fd) is None


def test_an_fd_call_without_a_dataset_index_sends_no_idx_in_unconditional_mode(
    monkeypatch, tmp_path, capture_record_function
):
    p = tmp_path / "u.bin"
    captured = capture_record_function(monkeypatch)
    install_posix_fallback(unconditional=True)
    try:
        fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT)
        _os.write(fd, b"x")
        _os.fsync(fd)
        _os.close(fd)
    finally:
        uninstall_posix_fallback()
    syncs = _op_fields(captured, "fsync")
    assert len(syncs) == 1
    assert "idx" not in syncs[0]


def test_os_fdatasync_is_patched_and_given_back_where_it_exists(monkeypatch, tmp_path, capture_record_function):
    # macOS has no os.fdatasync. A fake that is set before the install stands in for it.
    synced: list[int] = []
    os_module: Any = _os  # os has no fdatasync attribute on macOS, so the type checker must not see one
    monkeypatch.setattr(os_module, "fdatasync", synced.append, raising=False)
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)
    captured = capture_record_function(monkeypatch)
    fake = os_module.fdatasync
    install_posix_fallback(unconditional=True)
    try:
        assert os_module.fdatasync is not fake
        fd = _os.open(str(tmp_path / "d.bin"), _os.O_WRONLY | _os.O_CREAT)
        try:
            os_module.fdatasync(fd)
            with suppress_capture():
                os_module.fdatasync(fd)
        finally:
            _os.close(fd)
    finally:
        uninstall_posix_fallback()
    assert synced == [fd, fd]
    assert os_module.fdatasync is fake
    syncs = _op_fields(captured, "fdatasync")
    assert len(syncs) == 1
    assert syncs[0]["func"] == "os.fdatasync"
    assert syncs[0]["fd"] == str(fd)


def test_install_and_uninstall_work_on_a_platform_without_fdatasync(monkeypatch):
    monkeypatch.delattr(_os, "fdatasync", raising=False)
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)
    install_posix_fallback()
    try:
        assert not hasattr(_os, "fdatasync")
    finally:
        uninstall_posix_fallback()
    assert not hasattr(_os, "fdatasync")


def test_uninstall_does_not_put_back_an_fdatasync_that_an_earlier_install_saved(monkeypatch):
    os_module: Any = _os
    monkeypatch.setattr(posix_fallback, "_ORIG_OS_FDATASYNC", None)  # the test gives back the real value
    monkeypatch.setattr(os_module, "fdatasync", lambda fd: None, raising=False)
    install_posix_fallback()
    uninstall_posix_fallback()
    monkeypatch.delattr(os_module, "fdatasync", raising=False)
    install_posix_fallback()
    uninstall_posix_fallback()
    assert not hasattr(os_module, "fdatasync")


def test_the_inode_scope_skips_a_file_that_is_not_a_path(monkeypatch, tmp_path):
    fd = _os.open(str(tmp_path / "n.bin"), _os.O_WRONLY | _os.O_CREAT)  # opened before the install: not seeded
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        posix_fallback._maybe_scope_inode(fd, fd)
    finally:
        uninstall_posix_fallback()
        _os.close(fd)
    assert calls == []


@pytest.mark.parametrize("fd_obj", [object(), -1], ids=["no fileno", "bad fd"])
def test_the_inode_scope_ignores_a_failure_to_read_the_inode(monkeypatch, tmp_path, fd_obj):
    calls = _record_scope_inode_calls(monkeypatch)
    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        posix_fallback._maybe_scope_inode(str(tmp_path / "x.bin"), fd_obj)
    finally:
        uninstall_posix_fallback()
    assert calls == []


def test_a_path_is_in_no_root_when_no_root_is_set(tmp_path):
    assert posix_fallback._in_scoped_root(str(tmp_path)) is False


def test_a_path_is_in_no_root_when_it_cannot_be_read_as_a_path(tmp_path):
    class _BadPath:
        def __fspath__(self):
            raise RuntimeError("no path")

    install_posix_fallback(dataset_root=str(tmp_path))
    try:
        assert posix_fallback._in_scoped_root(_BadPath()) is False
        assert posix_fallback._in_scoped_root(3) is False
        assert posix_fallback._in_scoped_root(str(tmp_path / "in.bin")) is True
        assert posix_fallback._in_scoped_root(str(tmp_path) + "-other/in.bin") is False
    finally:
        uninstall_posix_fallback()


@pytest.mark.usefixtures("installed_in_dataset")
def test_an_attribute_that_is_set_on_a_traced_file_is_set_on_the_inner_file(tmp_path):
    p = tmp_path / "attr.bin"
    p.write_bytes(b"x")
    with open(p, "rb") as handle:
        fh: Any = handle  # the proxy has attributes that the type of open() does not know
        fh.custom = 5
        assert fh._inner.custom == 5
        assert fh.custom == 5


@pytest.mark.usefixtures("installed_in_dataset")
def test_a_hooked_open_works_with_no_profiler_active(tmp_path):
    p = tmp_path / "plain.bin"
    with open(p, "wb") as fh:
        assert fh.write(b"abc") == 3
    with open(p, "rb") as fh:
        assert fh.read() == b"abc"


@pytest.mark.integration
def test_first_emit_with_only_the_posix_hook_imported_does_not_import_enable(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"abc")
    code = (
        "import sys\n"
        "import torch\n"
        "from chakra.src.capture.storage.posix_fallback import install_posix_fallback, uninstall_posix_fallback\n"
        "install_posix_fallback(unconditional=True)\n"
        "assert 'chakra.src.capture.storage.enable' not in sys.modules\n"
        "with torch.profiler.profile():\n"
        f"    with open({str(p)!r}, 'rb') as fh:\n"
        "        assert fh.read() == b'abc'\n"
        "assert 'chakra.src.capture.storage.enable' not in sys.modules\n"
        "uninstall_posix_fallback()\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


def _write_file(path) -> None:
    with open(path, "wb") as handle:
        handle.write(b"ckpt")


def test_a_file_written_in_a_checkpoint_is_captured_when_no_root_is_set(monkeypatch, tmp_path, capture_record_function):
    tmp_path = tmp_path.resolve()  # the capture names the real path
    captured = capture_record_function(monkeypatch)
    enable_storage_capture()
    try:
        with checkpoint_scope():
            _write_file(tmp_path / "in.bin")
        _write_file(tmp_path / "out.bin")
    finally:
        disable_storage_capture()
    pathnames = [parse(n)[1]["pathname"] for n in captured.names() if n.startswith("storage_op|")]
    assert pathnames, captured
    assert all(p == f"file://{tmp_path}/in.bin" for p in pathnames), pathnames
    assert {parse(n)[1]["fs_op"] for n in captured.names() if n.startswith("storage_op|")} >= {"open", "write"}


def test_a_file_outside_the_dataset_root_is_captured_in_a_checkpoint_and_not_outside_it(
    monkeypatch, tmp_path, capture_record_function
):
    tmp_path = tmp_path.resolve()  # the capture names the real path
    root = tmp_path / "dataset"
    root.mkdir()
    captured = capture_record_function(monkeypatch)
    enable_storage_capture(dataset_root=str(root))
    try:
        with checkpoint_scope():
            _write_file(tmp_path / "in.bin")
        _write_file(tmp_path / "out.bin")
    finally:
        disable_storage_capture()
    pathnames = {parse(n)[1]["pathname"] for n in captured.names() if n.startswith("storage_op|")}
    assert pathnames == {f"file://{tmp_path}/in.bin"}
