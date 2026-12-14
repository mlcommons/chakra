# Storage capture design

## What

Storage capture records dataset reads, checkpoint writes, and related file I/O
during PyTorch training as named regions in the host execution trace. A
converter pass turns those regions into typed Chakra nodes (`STORAGE_NODE`,
`DATA_OP_NODE`) that carry `StorageInfo`.

The capture path has three stages:

1. **Enable** — install process-global hooks (`enable_storage_capture`).
2. **Merge** — combine main and worker host JSONs per rank (`merge_per_rank` /
   `merge_all`).
3. **Convert** — run `PyTorchConverter.convert(..., passes=[StoragePass()])`.

Block-level attribution (page / block / device from eBPF) is **out of this
repository**. Capture emits mark names and optional scope device lists so an
external tracer can correlate I/O. That tracer is not part of Chakra.

## Why

Simulators and analysis tools need storage events linked to the training
graph. Host traces from PyTorch alone do not name dataset `__getitem__`,
checkpoint saves, or POSIX reads in a form the converter can type. Storage
capture fills that gap without forking the converter: a generic **pass hook**
lets `StoragePass` (or another pass) extend conversion.

## Boundaries

| In scope | Out of scope |
|----------|--------------|
| Mark naming (`kind\|k=v\|...`) | eBPF / bpftrace sidecars |
| DataLoader, POSIX, `torch.save` / DCP hooks | NVMe-oF fabric setup |
| Atomic enable / disable with rollback | A CLI `chakra capture` command (future) |
| Per-rank / per-worker host JSON merge | Changing `storage.proto` (already on main) |
| `ConverterPass` + `StoragePass` | Baking StoragePass into the CLI converter |

## Non-goals

- Replacing Holistic Trace Analysis or Kineto.
- Guaranteeing physical I/O on every read (page cache may absorb reads unless
  the workload forces cold I/O).
- Installing `rank_tracker` inside `enable_storage_capture`. Callers that use
  DDP install it themselves (or set rank via env / explicit APIs).

## Data shapes

### Mark names

Regions use a pipe-separated encoding:

```text
kind|key=value|key=value|...
```

Known kinds include `storage_op`, `batch`, `checkpoint`, and
`chakra_global_metadata`. Values escape `%` and `|` so parsers stay
unambiguous.

### Host JSON

PyTorch `ExecutionTraceObserver` writes one host JSON per process. With
workers, each worker writes `host_rank<R>_w<W>.json`. Merge produces
`host_rank<R>_merged.json` (or the documented merge output name) for convert.

### Typed storage

`StoragePass` maps mark fields onto protobuf `StorageInfo` and related attrs.
The pass may also move global-metadata fields into trace `GlobalMetadata`
(for example `storage_schema`).

### Listener / scope contract

`marks.Listener` is a subscribe/enter/exit seam for an **external** listener
(out-of-repo block tracer). Enable may seed scope device ids from `/sys` when
`dataset_root` or `checkpoint_root` is set, so the tracer knows which block
devices belong to the workload. Chakra itself does not consume those marks.

## Enable / disable contract

- `enable_storage_capture(...)` installs hooks. A failure mid-install rolls
  back hooks this call installed.
- A second enable without disable is a no-op (idempotent arm).
- `disable_storage_capture()` uninstalls hooks this enable installed and
  restores prior wrappers when a hook was already present.
- Optional args: `backend_hint`, `target`, `unconditional`, `dataset_root`,
  `checkpoint_root` (see USER_GUIDE).

### How to enable (operator steps)

1. Install the package with the `capture` extra (`pip install "mlc-chakra[capture]"`
   or `uv sync` in this repo).
2. In the training process, before the profiler, call
   `chakra.src.capture.storage.enable.enable_storage_capture(...)`.
3. Prefer `wrap_dataset` on the training dataset. For frameworks that own the
   DataLoader, set `unconditional=True` and/or
   `CHAKRA_CAPTURE_STORAGE_WRAP_FETCHER_DATASET`.
4. With DataLoader workers, use fork, `make_worker_init_fn(output_dir)`, and
   pre-spawn (`iter(loader)` before `ExecutionTraceObserver`).
5. Profile with `execution_trace_observer` writing `host_rank<R>.json`.
6. `disable_storage_capture()`, then `trace_merge.merge_all(output_dir)`.
7. Convert the merged JSON with `passes=[StoragePass()]`.

Full commands and environment variables: USER_GUIDE § Storage capture.

## Converter pass hook

`PyTorchConverter.convert` accepts `passes: Sequence[ConverterPass]`.

1. For each node, call `node_attrs` on every pass (attrs append).
2. Call `apply` on each pass in order (in-place node map; returned metadata
   merges into global metadata, later pass wins on key clash).
3. Then run the usual dependency walk.

Empty `passes=()` preserves pre-pass convert behavior.

## Verification

- Unit tests under `tests/capture/storage/` and converter pass tests.
- Integration tests for workers / DDP.
- An end-to-end demo-style test: enable → synthetic on-disk dataset → short
  train loop + checkpoint → host ET → merge (if needed) → convert with
  `StoragePass` → assert typed storage / dataloader nodes.

## How this document relates to the code

This spec is the design target. Commits that add capture code should match
these contracts. If code and spec disagree, update the spec in the same
change or fix the code.
