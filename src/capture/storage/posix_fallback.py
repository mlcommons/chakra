# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Patch builtins.open and os fd calls to emit typed storage_op markers.

builtins.open emits storage_op|storage_level=fs|fs_op=open inside dataset
regions. The returned file handle is wrapped, so later read()/write()/close()
calls also surface as storage_op events (with actual byte counts in size_bytes).

read()/write() take no offset argument -- the position is held in the fd -- so
the proxy reads it off the handle before the call and emits it as `offset`,
alongside the size. Without it a consumer cannot tell where in the file the
access landed, and a replayer reissuing the event as a pread has nothing but 0
to aim at.

``builtins.open`` and ``io.open`` are separate module bindings to the same
function object, so patching only the first misses every caller that reaches the
other -- notably ``pathlib.Path.open``, which calls ``io.open`` directly and is
how torch.distributed.checkpoint opens its shard files. Both are patched.

Also patches os.open (the lower-level fd-returning syscall wrapper) for
workloads that bypass builtins.open — notably any O_DIRECT path, since
builtins.open doesn't expose O_DIRECT and code that needs cache bypass
goes straight to os.open. The os.open hook emits an fs_op=open
marker with the resolved path so the chakra graph still records the
syscall; the resulting integer fd isn't proxied (no _TracedFile wrap
possible since fds aren't objects we can intercept method calls on).
For read tracking on fd-based access, the chakra wrap_dataset region
around __getitem__ still scopes the BLKIO that fires during os.read.
"""

from __future__ import annotations

import builtins
import io
import os
from typing import Any

from . import marks
from ._emit import emit_fs_op_result, storage_op_call
from ._state import (
    capture_suppressed,
    get_dataset_idx,
    in_checkpoint,
    suppress_capture,
)


def _traced_call(fields, call, size_of=None):
    """
    Run ``call()`` with capture suppressed, inside a span of ``fields``.

    The node times the call itself. ``size_of(result)`` gives the byte count for a call that
    learns it only on return; it becomes the span's ``size_bytes`` at merge. ``fields``
    None runs the call untraced.
    """
    if fields is None:
        with suppress_capture():
            return call()
    with storage_op_call(**fields):
        with suppress_capture():
            result = call()
        if size_of is not None:
            emit_fs_op_result(size_of(result))
    return result


def _data_len(data) -> int:
    """Byte count of a read()'s return value (None from a non-blocking read)."""
    return len(data) if data is not None else 0


_ORIG_OPEN: Any = None
_ORIG_IO_OPEN: Any = None
_ORIG_OS_OPEN: Any = None
_ORIG_OS_FSYNC: Any = None
_ORIG_OS_FDATASYNC: Any = None
_ORIG_OS_PREAD: Any = None
_ORIG_OS_PWRITE: Any = None
_INSTALLED = False
# When True, the posix hook emits on every open()/read()/write()/close(),
# not just inside a dataset_idx region. Required for non-dataset-wrapped
# workloads (e.g. NeMo-driven mlperf) where the interesting I/O happens
# during framework setup, outside any per-sample region.
_UNCONDITIONAL = False

# Absolute path prefix of the dataset; when set, every file opened under it
# has its inode sent to the mark listeners (an "inode" scope mark)
# so that a tracer that listens to marks keeps that file's page-cache I/O. Independent of
# dataset_idx / _UNCONDITIONAL: an mmap-backed dataset opens its file once
# (outside any per-sample region) and the scope must still cover it.
_DATASET_ROOT: str | None = None

# Absolute path prefix of the checkpoint directory. Used for attribution.
_CHECKPOINT_ROOT: str | None = None


def _scoped_roots() -> tuple[str, ...]:
    """Return the configured path prefixes that capture is restricted to, if any."""
    return tuple(root for root in (_DATASET_ROOT, _CHECKPOINT_ROOT) if root is not None)


# OS open flags per builtins.open() mode character, as constructed by io.FileIO
_MODE_CHAR_FLAGS = {
    "r": os.O_RDONLY,
    "w": os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    "a": os.O_WRONLY | os.O_CREAT | os.O_APPEND,
    "x": os.O_WRONLY | os.O_CREAT | os.O_EXCL,
}


def _mode_flags(mode) -> int | None:
    """
    Return the OS open flags io.FileIO uses for a builtins.open() `mode`.

    '+' changes the access mode to O_RDWR. Derive the flags from the mode string
    rather than fcntl(F_GETFL) on the opened fd, which omits
    O_CREAT/O_TRUNC/O_EXCL. Return None for a mode the real open rejects.
    """
    if not isinstance(mode, str):
        return None
    kinds = [c for c in mode if c in _MODE_CHAR_FLAGS]
    if len(kinds) != 1:
        return None
    flags = _MODE_CHAR_FLAGS[kinds[0]]
    if "+" in mode:
        flags = (flags & ~os.O_ACCMODE) | os.O_RDWR
    return flags


def _uri_for(file) -> str:
    """
    Resolve `open()`'s first arg into a file:// URI.

    Accepts str, bytes, and os.PathLike (which covers pathlib.Path). Falls
    back to a synthetic placeholder for integer file descriptors and
    file-like objects.
    """
    if isinstance(file, (str, bytes, os.PathLike)):
        return f"file://{os.fspath(file)}"
    return "file:///<fd>"


class _TracedFile:
    """
    Transparent proxy around a file object.

    Intercepts the read/write surface to emit ``storage_op`` regions with actual
    byte counts; passes every other attribute through to the wrapped file via
    ``__getattr__``.
    """

    __slots__ = ("_inner", "_uri")

    def __init__(self, inner, uri: str):
        # Use object.__setattr__ to bypass our own __setattr__ proxy.
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_uri", uri)

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, _exc_type, exc, _tb):
        # Route through self.close() so the close emit fires for `with` users
        # too (not just for code that explicitly calls fh.close()).
        self.close()
        return False

    def __iter__(self):
        return iter(self._inner)

    def _position(self) -> int | None:
        """
        Byte offset the next read/write will start at, or None when the handle has no byte offset to report.

        None covers three cases, all of which must stay unreported rather than
        default to 0: an unseekable stream (pipe, socket, some FUSE mounts)
        raises OSError; a closed handle raises ValueError; and a text-mode
        handle's tell() returns an opaque decoder cookie, not a position.
        """
        inner = self._inner
        if isinstance(inner, io.TextIOBase):
            return None
        try:
            return int(inner.tell())
        except (OSError, ValueError, AttributeError):
            return None

    def _fields(self, *, op: str, func: str, offset: int | None = None) -> dict[str, object]:
        """Return the span fields of one proxy call."""
        fields: dict[str, object] = {
            "storage_level": "fs",
            "fs_op": op,
            "func": func,
            "pathname": self._uri,
        }
        if offset is not None:
            fields["offset"] = int(offset)
        didx = get_dataset_idx()
        if didx is not None:
            fields["idx"] = didx
        return fields

    def read(self, size=-1):
        if capture_suppressed():
            return self._inner.read(size)
        return _traced_call(
            self._fields(op="read", func="read", offset=self._position()), lambda: self._inner.read(size), _data_len
        )

    def read1(self, size=-1):
        if capture_suppressed():
            return self._inner.read1(size)
        return _traced_call(
            self._fields(op="read", func="read1", offset=self._position()), lambda: self._inner.read1(size), _data_len
        )

    def readinto(self, buf):
        if capture_suppressed():
            return self._inner.readinto(buf)
        return _traced_call(
            self._fields(op="read", func="readinto", offset=self._position()),
            lambda: self._inner.readinto(buf),
            lambda n: int(n or 0),
        )

    def write(self, b):
        if capture_suppressed():
            return self._inner.write(b)
        fallback_len = len(b) if hasattr(b, "__len__") else 0
        return _traced_call(
            self._fields(op="write", func="write", offset=self._position()),
            lambda: self._inner.write(b),
            lambda n: int(n) if n is not None else fallback_len,
        )

    def close(self):
        if capture_suppressed():
            return self._inner.close()
        return _traced_call(self._fields(op="close", func="close"), self._inner.close)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


def _maybe_scope_inode(file, fd_obj) -> None:
    """
    Send the inode of an opened file to the mark listeners, if it is under a scoped root.

    If `file` resolves to a path under a scoped root, send the opened file's
    (st_dev, st_ino) to the mark listeners as an "inode" scope mark.
    fd_obj is the just-opened object: a file object (has .fileno()) or an int
    fd. Best-effort and silent on any failure — scoping is an optimization,
    never a correctness dependency.

    A checkpoint file must be seeded on the open that CREATES it: the page
    events it drives (writeback_dirty) are gated on the inode scope, and unlike
    a dataset file it does not exist to be seeded ahead of time.
    """
    try:
        if not _in_scoped_root(file):
            return
        fd = fd_obj if isinstance(fd_obj, int) else fd_obj.fileno()
        st = os.fstat(fd)
        with suppress_capture():
            marks.scope("inode", dev=st.st_dev, ino=st.st_ino)
    except Exception:
        # Runs after the open already succeeded: nothing here may break the open.
        pass


def _in_scoped_root(file) -> bool:
    """Return True when `file` resolves to a path under one of the configured roots."""
    roots = _scoped_roots()
    if not roots:
        return False
    if not isinstance(file, (str, bytes, os.PathLike)):
        return False
    try:
        # os.fsdecode normalizes bytes paths to str so the prefix compare
        # against the (str) roots never hits a str/bytes type mismatch.
        path = os.fsdecode(os.path.abspath(os.fspath(file)))
    except Exception:
        return False
    return any(path == root or path.startswith(root + os.sep) for root in roots)


def _should_emit(file) -> bool:
    """
    Decide whether to emit a storage_op for `file`.

    Always emit inside a checkpoint save: the shard writes of a save land under its
    region, with or without a configured root. Outside a save, when a dataset_root or a
    checkpoint_root is configured, capture is SCOPED to files under them (the
    dataloader's dataset, the checkpoints it writes) — framework noise (.py
    imports, shared libs, site-packages) is skipped. With neither, fall back to
    dataset-region / unconditional mode.
    """
    if in_checkpoint():
        return True
    if _scoped_roots():
        return _in_scoped_root(file)
    return get_dataset_idx() is not None or _UNCONDITIONAL


def _patched_open(file, *args, **kwargs):
    if capture_suppressed():
        return _ORIG_OPEN(file, *args, **kwargs)
    didx = get_dataset_idx()
    if not _should_emit(file):
        with suppress_capture():
            inner = _ORIG_OPEN(file, *args, **kwargs)
        _maybe_scope_inode(file, inner)
        return inner
    uri = _uri_for(file)
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": "open",
        "func": "builtins.open",
        "pathname": uri,
    }
    flags = _mode_flags(args[0] if args else kwargs.get("mode", "r"))
    if flags is not None:
        fields["flags"] = flags
    if didx is not None:
        fields["idx"] = didx
    inner = _traced_call(fields, lambda: _ORIG_OPEN(file, *args, **kwargs))
    _maybe_scope_inode(file, inner)
    return _TracedFile(inner, uri)


def _patched_os_open(path, flags, *args, **kwargs):
    """Emit a typed fs_op=open event for low-level os.open() calls."""
    if capture_suppressed():
        return _ORIG_OS_OPEN(path, flags, *args, **kwargs)
    didx = get_dataset_idx()
    if not _should_emit(path):
        with suppress_capture():
            fd = _ORIG_OS_OPEN(path, flags, *args, **kwargs)
        _maybe_scope_inode(path, fd)
        return fd
    uri = _uri_for(path)
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": "open",
        "func": "os.open",
        "pathname": uri,
        "flags": flags,
    }
    if didx is not None:
        fields["idx"] = didx
    fd = _traced_call(fields, lambda: _ORIG_OS_OPEN(path, flags, *args, **kwargs))
    _maybe_scope_inode(path, fd)
    return fd


def _fd_path(fd: int) -> str | None:
    """
    Return the local path of an fd, or None.

    Best-effort fd → local path via /proc (Linux). None on macOS / closed
    fds / non-file fds. Costs one readlink syscall per marker emission — fine
    at fsync frequency; if pread-heavy paths (dcp.load) ever dominate, resolve
    at open instead.
    """
    try:
        return os.readlink(f"/proc/self/fd/{int(fd)}")
    except OSError:
        return None


def _fd_pathname(fd: int) -> str:
    """Return the fd's file:// pathname, or a placeholder when it cannot be resolved (see _fd_path)."""
    path = _fd_path(fd)
    return f"file://{path}" if path is not None else "file:///<fd>"


def _fd_op_fields(op: str, func: str, fd: int, **extra) -> dict[str, object] | None:
    """
    Return span fields for an fd-level syscall, or None when it is not captured.

    Same gating as the open hooks, applied to the path the fd resolves to, or to
    the fd itself when the path cannot be resolved. The current dataset index is
    attached when present.
    """
    path = _fd_path(fd)
    didx = get_dataset_idx()
    if not _should_emit(path if path is not None else fd):
        return None
    fields: dict[str, object] = {
        "storage_level": "fs",
        "fs_op": op,
        "func": func,
        "pathname": _fd_pathname(fd),
        "fd": int(fd),
    }
    fields.update(extra)
    if didx is not None:
        fields["idx"] = didx
    return fields


def _patched_os_fsync(fd):
    if capture_suppressed():
        return _ORIG_OS_FSYNC(fd)
    return _traced_call(_fd_op_fields("fsync", "os.fsync", fd), lambda: _ORIG_OS_FSYNC(fd))


def _patched_os_fdatasync(fd):
    if capture_suppressed():
        return _ORIG_OS_FDATASYNC(fd)
    return _traced_call(_fd_op_fields("fdatasync", "os.fdatasync", fd), lambda: _ORIG_OS_FDATASYNC(fd))


def _patched_os_pread(fd, n, offset):
    if capture_suppressed():
        return _ORIG_OS_PREAD(fd, n, offset)
    return _traced_call(
        _fd_op_fields("pread", "os.pread", fd, offset=int(offset)), lambda: _ORIG_OS_PREAD(fd, n, offset), len
    )


def _patched_os_pwrite(fd, data, offset):
    if capture_suppressed():
        return _ORIG_OS_PWRITE(fd, data, offset)
    return _traced_call(
        _fd_op_fields("pwrite", "os.pwrite", fd, offset=int(offset)), lambda: _ORIG_OS_PWRITE(fd, data, offset), int
    )


def install_posix_fallback(
    *, unconditional: bool = False, dataset_root: str | None = None, checkpoint_root: str | None = None
) -> bool:
    """
    Patch the open and fd calls.

    Return True when this call installed the patch, False when it was installed before.
    A repeat call still updates `unconditional` and the roots.
    """
    global _ORIG_OPEN, _ORIG_IO_OPEN, _ORIG_OS_OPEN, _INSTALLED, _UNCONDITIONAL
    global _DATASET_ROOT, _CHECKPOINT_ROOT
    global _ORIG_OS_FSYNC, _ORIG_OS_FDATASYNC, _ORIG_OS_PREAD, _ORIG_OS_PWRITE
    _UNCONDITIONAL = unconditional
    _DATASET_ROOT = os.path.abspath(dataset_root) if dataset_root else None
    _CHECKPOINT_ROOT = os.path.abspath(checkpoint_root) if checkpoint_root else None
    if _INSTALLED:
        return False
    # Read every original first, so a missing symbol patches nothing.
    _ORIG_OPEN = builtins.open
    _ORIG_IO_OPEN = io.open
    _ORIG_OS_OPEN = os.open
    _ORIG_OS_FSYNC = os.fsync
    fdatasync = getattr(os, "fdatasync", None)
    _ORIG_OS_FDATASYNC = fdatasync  # None where the symbol is missing, so an earlier value cannot come back
    _ORIG_OS_PREAD = os.pread
    _ORIG_OS_PWRITE = os.pwrite
    builtins.open = _patched_open  # type: ignore[assignment]
    io.open = _patched_open  # type: ignore[assignment]
    os.open = _patched_os_open  # type: ignore[assignment]
    os.fsync = _patched_os_fsync  # type: ignore[assignment]
    if fdatasync is not None:
        os.fdatasync = _patched_os_fdatasync  # type: ignore[assignment]
    os.pread = _patched_os_pread  # type: ignore[assignment]
    os.pwrite = _patched_os_pwrite  # type: ignore[assignment]
    _INSTALLED = True
    return True


def uninstall_posix_fallback() -> None:
    global _INSTALLED, _UNCONDITIONAL, _DATASET_ROOT, _CHECKPOINT_ROOT
    if not _INSTALLED:
        return
    builtins.open = _ORIG_OPEN  # type: ignore[assignment]
    io.open = _ORIG_IO_OPEN  # type: ignore[assignment]
    os.open = _ORIG_OS_OPEN  # type: ignore[assignment]
    os.fsync = _ORIG_OS_FSYNC  # type: ignore[assignment]
    if _ORIG_OS_FDATASYNC is not None:
        os.fdatasync = _ORIG_OS_FDATASYNC  # type: ignore[assignment]
    os.pread = _ORIG_OS_PREAD  # type: ignore[assignment]
    os.pwrite = _ORIG_OS_PWRITE  # type: ignore[assignment]
    _INSTALLED = False
    _UNCONDITIONAL = False
    _DATASET_ROOT = None
    _CHECKPOINT_ROOT = None
