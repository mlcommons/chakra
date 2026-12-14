# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Top-level entry point: enable_storage_capture() / disable_storage_capture().

Composes the hook layers: torch.save/load and torch.distributed.checkpoint
checkpointing, the POSIX FS fallback, and the DataLoader trackers (dataset
wrapper + worker tracking + per-batch sync). All are global once enabled.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Callable

from . import marks, posix_fallback
from ._emit import reset_global_metadata_flag
from ._state import get_backend_hint, get_rank, get_target, set_trace_identity
from .batch_sync import (
    install as install_batch_sync,
)
from .batch_sync import (
    uninstall as uninstall_batch_sync,
)
from .dataloader_tracker import (
    install_dataloader_tracker,
    uninstall_dataloader_tracker,
)
from .dcp_patch import (
    install_dcp_patch,
    uninstall_dcp_patch,
)
from .posix_fallback import (
    install_posix_fallback,
    uninstall_posix_fallback,
)
from .torch_save_patch import (
    install_torch_save_patch,
    uninstall_torch_save_patch,
)

# The root of the sysfs tree. A test points it at a temporary folder.
_SYS_ROOT = Path("/sys")
_ENABLED = False
# The uninstall functions of the hooks that this enable installed, in install order.
_UNINSTALLERS: list[Callable[[], object]] = []


def _scope_devs_for(path: str) -> list[int]:
    """
    Block devices backing `path`, in the kernel dev_t encoding the block tracepoints report ((major<<20)|minor).

    Includes the device `path` sits on plus, for a partition, its parent disk:
    block tracepoints report different devices at different stages (bio_queue/
    getrq/insert see the partition dev e.g. 259:2, while rq_issue/complete see
    the whole-disk dev e.g. 259:0), so seeding only one would filter a bio before
    it can complete. For a stacked device (LVM dm, md raid) the mounted dev is
    virtual (e.g. 253:x) and never appears on a block tracepoint -- the real I/O
    runs on the physical members -- so descend through /sys .../slaves to seed
    each member (and its parent disk) too. Empty list if the path can't be stat'd.
    """
    try:
        st_dev = os.stat(path).st_dev
    except OSError:
        return []
    devs: set[tuple[int, int]] = set()
    _collect_block_devs(os.major(st_dev), os.minor(st_dev), devs)
    return [(major << 20) | minor for major, minor in sorted(devs)]


def _collect_block_devs(major: int, minor: int, out: "set[tuple[int, int]]") -> None:
    """Add (major, minor), its parent disk, and dm/md slaves (recursively) to `out`."""
    if (major, minor) in out:
        return
    out.add((major, minor))
    base = _SYS_ROOT / "dev" / "block" / f"{major}:{minor}"
    try:
        parent = (base / ".." / "dev").resolve().read_text().strip()
        pmaj, pmin = (int(x) for x in parent.split(":"))
        out.add((pmaj, pmin))
    except (OSError, ValueError):
        pass  # whole disk or dm/md target: no parent-disk dev
    slaves = base / "slaves"
    if slaves.is_dir():
        for name in os.listdir(slaves):
            try:
                dev = (_SYS_ROOT / "class" / "block" / name / "dev").read_text().strip()
                smaj, smin = (int(x) for x in dev.split(":"))
            except (OSError, ValueError):
                continue
            _collect_block_devs(smaj, smin, out)


def enable_storage_capture(
    *,
    backend_hint: str | None = None,
    target: str | None = None,
    unconditional: bool = False,
    dataset_root: str | None = None,
    checkpoint_root: str | None = None,
) -> None:
    """
    Install all overlay hooks. Idempotent.

    `backend_hint` and `target` are written once into the trace as Chakra ET
    GlobalMetadata, not stamped onto every emitted node. The first storage
    region that fires inside an active profiler emits a
    `chakra_global_metadata|...` region carrying these fields; a converter can
    lift those fields into the ET's GlobalMetadata and drop the placeholder node.

    `unconditional`: when True, the posix hook emits on every
    open/read/write regardless of dataset_idx. Use for workloads that
    don't wrap their dataset with `wrap_dataset` (e.g. NeMo/Megatron-driven
    mlperf), where the interesting I/O happens during framework setup
    outside any per-sample region.

    `dataset_root`: absolute path of the dataset directory. When set, files
    opened under it have their inode sent to the mark listeners as an "inode" scope mark,
    and the backing block device is seeded once here. Defaults to the
    CHAKRA_CAPTURE_STORAGE_DATASET_ROOT environment variable when not passed.

    `checkpoint_root`: absolute path of the checkpoint directory, used for capture scope
    like `dataset_root`. Defaults to the CHAKRA_CAPTURE_STORAGE_CHECKPOINT_ROOT environment
    variable when not passed.

    Limits: PyTorch 2.4 or later. Older versions lack ``torch.distributed.checkpoint.save``, the
    ``execution_trace_observer`` argument of the profiler, or the time base in the trace.
    DataLoader workers must use the ``fork`` start method. A ``spawn`` or ``forkserver`` worker
    records no storage data and warns. A worker that forks while the profiler is active also
    records no storage data and warns. Training still runs. To avoid this, call ``iter(loader)``
    before the profiler starts, and use ``persistent_workers=True``. Create the workers before the
    trace observer is registered. A worker that forks after the observer is registered, but before the
    profiler records (for example in the wait step of a profiler schedule), is not detected and can
    damage the main trace file.
    """
    reset_global_metadata_flag()

    if dataset_root is None:
        dataset_root = os.environ.get("CHAKRA_CAPTURE_STORAGE_DATASET_ROOT") or None
    if checkpoint_root is None:
        checkpoint_root = os.environ.get("CHAKRA_CAPTURE_STORAGE_CHECKPOINT_ROOT") or None

    global _ENABLED
    identity_before = (get_backend_hint(), get_target())
    set_trace_identity(backend_hint, target)
    if _ENABLED:
        return
    try:
        _install_all(unconditional, dataset_root, checkpoint_root)
    except BaseException:
        # A step that fails leaves nothing patched and keeps the identity of before.
        _uninstall_all()
        set_trace_identity(*identity_before)
        raise
    _ENABLED = True


def _install_all(unconditional: bool, dataset_root: str | None, checkpoint_root: str | None) -> None:
    devs: list[int] = []
    for root in (dataset_root, checkpoint_root):
        if not root:
            continue
        # A checkpoint dir may not exist yet on the first run; create it so its
        # device can be resolved here rather than after the first save, by
        # which point the scope would have missed that save's block events.
        os.makedirs(root, exist_ok=True)
        devs.extend(_scope_devs_for(root))
    if install_torch_save_patch():
        _UNINSTALLERS.append(uninstall_torch_save_patch)
    if install_dcp_patch():
        _UNINSTALLERS.append(uninstall_dcp_patch)
    posix_config = {
        "unconditional": posix_fallback._UNCONDITIONAL,
        "dataset_root": posix_fallback._DATASET_ROOT,
        "checkpoint_root": posix_fallback._CHECKPOINT_ROOT,
    }
    if install_posix_fallback(unconditional=unconditional, dataset_root=dataset_root, checkpoint_root=checkpoint_root):
        _UNINSTALLERS.append(uninstall_posix_fallback)
    else:
        # The hook was installed before. The call changed its configuration. Give it back later.
        _UNINSTALLERS.append(functools.partial(install_posix_fallback, **posix_config))
    if install_dataloader_tracker():
        _UNINSTALLERS.append(uninstall_dataloader_tracker)
    if install_batch_sync():
        _UNINSTALLERS.append(uninstall_batch_sync)
    # The scope marks go last, so a step that fails sends no mark.
    # A listener that raises is the one exception: the marks before it were sent.
    rank = get_rank()
    if rank is None:
        rank = int(os.environ.get("RANK", "0"))
    marks.scope("rank", rank=rank)
    for dev in devs:
        marks.scope("dev", dev=dev)


def _uninstall_all() -> None:
    """
    Remove the hooks that this enable installed, last first.

    A hook that was installed before the enable stays. The owner of a hook is decided
    at install time only.
    """
    while _UNINSTALLERS:
        _UNINSTALLERS.pop()()


def disable_storage_capture() -> None:
    """Tear down all overlay hooks. Idempotent."""
    global _ENABLED
    if not _ENABLED:
        return
    _uninstall_all()
    set_trace_identity(None, None)
    _ENABLED = False


def current_backend_hint() -> str | None:
    return get_backend_hint()


def current_target() -> str | None:
    return get_target()
