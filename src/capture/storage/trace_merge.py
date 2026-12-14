# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Merge the per-process host JSONs of each rank into one host JSON.

The main and per-worker JSONs become a single host JSON per rank, so
chakra_converter produces one connected ET per rank.

The pre-spawn architecture (`make_worker_init_fn` + `_patched_worker_loop`)
produces one host JSON per process:

    <out>/host_rank<R>.json            main process trace
    <out>/host_rank<R>_l<L>_i<I>_w<W>.json   per-worker trace, one per worker

Each is independently consumable by ``chakra_converter PyTorch``. But for
consumers that want a single ET per rank (replay tools, simulators), this
module provides ``merge_per_rank`` which produces:

    <out>/host_rank<R>_merged.json     merged: main + all workers

Merge semantics: each worker keeps its real process→thread structure. The
worker's primary thread-root stays a canonical thread root, so chakra_converter
gives it its own parallel data_deps spine (one ``convert_ctrl_dep_to_data_dep``
traversal per thread root) -- exactly like a genuine multi-process DataLoader
trace. Only the structural wrappers are renamed/reparented:

    worker process-root → ``[chakra_capture|worker_proc|wid=<W>]``, reparented
        under the main trace's PROCESS root. It must be a sibling of the main
        thread root, not a child of it: under the main thread root the worker
        gets swallowed into main's single spine, which serializes all worker
        nodes after all main nodes and so contradicts the consumer→producer
        batch-sync edges, producing a cyclic graph.
    secondary worker thread → ``[chakra_capture|worker_handoff|wid=<W>|tid=<K>]``,
        reparented under its worker's primary thread root so its subtree folds
        into that worker's spine.

All worker node ids are rebased so they don't collide with main's. The main and
worker spines stay parallel; the cross-thread ``inter_thread_dep`` edges added
by ``_pair_batch_sync_edges`` are what keep the per-rank ET a single weakly-
connected component.

After merge, ``chakra_converter PyTorch --input host_rank<R>_merged.json``
produces one acyclic, connected chakra.et per rank.
"""

from __future__ import annotations

import base64
import json
import re
import warnings
from pathlib import Path
from typing import Any

from ._patterns import name_worker_id, parse
from .checkpoint_total import fold_checkpoint_totals
from .fs_op_result import fold_fs_op_results


def _infer_chakra_attr_type(value: Any) -> str:
    """
    Map a Python value to the chakra-canonical attr ``type`` string.

    The host JSON uses chakra's list-of-records attr shape — every record
    is ``{"name": str, "type": str, "value": Any}`` and ``type`` is one of
    ``"bool" | "uint64" | "int64" | "double" | "string"`` (mirroring the
    types the ETObserver uses).

    The mapping:
      - ``bool``  → ``"bool"``  (checked before ``int`` because ``bool``
        is a subclass of ``int`` in Python and would otherwise be misread
        as a uint64)
      - ``int``   → ``"uint64"`` if value >= 0 else ``"int64"``
      - ``float`` → ``"double"``
      - ``str``   → ``"string"``
      - anything else → ``"string"`` (caller is responsible for the
        value being JSON-serializable; we stringify defensively at the
        call site if needed)
    """
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "uint64" if value >= 0 else "int64"
    if isinstance(value, float):
        return "double"
    if isinstance(value, str):
        return "string"
    return "string"


# Patterns for the host-JSON shapes the overlay produces.
_MAIN_RE = re.compile(r"^host_rank(\d+)\.json$")
_WORKER_RE = re.compile(r"^host_rank(\d+)_l(\d+)_i(\d+)_w(\d+)\.json$")

# The key of an ``iter`` marker is (loader, iterator).
# The key of a ``consume`` or ``produce`` marker is (loader, iterator, seq).
_Key2 = tuple[int, int]
_Key3 = tuple[int, int, int]

# Node names ExecutionTraceObserver writes for the synthetic process /
# thread roots at the top of every host JSON.
_PROC_ROOT_NAME = "[pytorch|profiler|execution_trace|process]"
_THREAD_ROOT_NAME = "[pytorch|profiler|execution_trace|thread]"

# The worker_id every node of the main process carries; a DataLoader worker's
# nodes carry its worker index.
MAIN_PROCESS_WORKER_ID = -1


def _stamp_worker_id(node: dict, worker_id: int) -> None:
    """
    Record the process that ran ``node`` as a ``worker_id`` attr.

    A marker whose name already carries ``worker_id`` (produce, getitem) is left
    alone: a converter can turn every name field into an attr, so
    stamping it too would give the node two. Its name must agree with the process
    the node came from.
    """
    named = name_worker_id(node)
    if named is not None:
        if worker_id == MAIN_PROCESS_WORKER_ID and named == 0:
            raise ValueError(
                f"node {node['id']} {node['name']!r} marks the main process as worker_id=0: "
                f"the capture predates main-process worker_id={MAIN_PROCESS_WORKER_ID} "
                "and is not supported. Re-capture it."
            )
        if named != worker_id:
            raise ValueError(
                f"node {node['id']} {node['name']!r} names worker_id={named} "
                f"but was recorded by the process with worker_id={worker_id}"
            )
        return
    node["attrs"].append({"name": "worker_id", "type": _infer_chakra_attr_type(worker_id), "value": worker_id})


def merge_per_rank(output_dir: str, rank: int) -> str:  # noqa: C901 (one pass over main and workers)
    """
    Merge per-worker host JSONs into the main host JSON for ``rank``.

    The result goes to ``host_rank<rank>_merged.json`` in the same dir.

    Each worker keeps its own thread root so chakra_converter gives it an
    independent data_deps spine -- ``convert_ctrl_dep_to_data_dep`` runs once
    per thread root.
    The cross-thread ``inter_thread_dep`` edges added by
    ``_pair_batch_sync_edges`` keep main and all workers a single connected
    component without forcing them into one serial spine.

    Hiding the worker thread roots collapsed everything
    into one spine, which serializes all worker nodes after all main nodes and
    so contradicts the consumer->producer batch-sync edges, producing a cyclic graph.

    Node remapping per worker:

      worker process root → ``[chakra_capture|worker_proc|wid=<W>]``,
          reparented under main's *process* root. It must be a sibling of
          main's thread root, not a child of it -- a worker hung under main's
          thread root gets swallowed into main's single traversal.
      first worker thread → kept as the ``[...|thread]`` root name so chakra's
          ``is_root_node`` matches it and it gets its own parallel spine.
      any secondary thread → ``[chakra_capture|worker_handoff|wid=<W>|tid=<K>]``,
          renamed (so it is not a separate root) and reparented under this
          worker's primary thread root, so its subtree (e.g. the tensor-handoff
          ops) folds into that worker's spine instead of going dangling.

    Kineto records every OS thread that fires a ``RecordFunction`` with its
    own thread root in the worker's host JSON. The first is the worker's main
    thread; subsequent ones are typically the DataLoader's tensor-handoff
    thread. All worker node ids are rebased by an offset so they don't collide
    with main's. Returns the merged file path.

    A worker file is ``host_rank<R>_l<L>_i<I>_w<W>.json``: loader ``L``, the iterator ``I`` of the
    ``iter()`` call that forked the worker, and worker id ``W``. Its kineto file is
    ``device_rank<R>_l<L>_i<I>_w<W>.json``.

    Raises ``FileNotFoundError`` if the main host JSON for ``rank`` is
    missing, and ``ValueError`` if it is not valid JSON, or if a worker file has the old name
    ``host_rank<R>_w<W>.json`` (a capture from an older version: capture again). A worker host JSON that is
    not valid JSON (a worker that died leaves one) is skipped with a warning.
    """
    d = Path(output_dir)
    main_path = d / f"host_rank{rank}.json"
    if not main_path.exists():
        raise FileNotFoundError(f"main trace missing: {main_path}")

    try:
        main = json.loads(main_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"main trace {main_path} is not valid JSON: {exc}") from exc
    main_nodes: list[dict] = main["nodes"]
    for n in main_nodes:
        _stamp_worker_id(n, MAIN_PROCESS_WORKER_ID)
    # Main's kineto base is the merged-trace clock; None means untimed.
    # Worker nodes keep timing from their own files.
    kineto_base_time_ns = _enrich_with_kineto_timing(main_nodes, d / f"device_rank{rank}.json")
    main["kineto_base_time_ns"] = kineto_base_time_ns

    try:
        main_proc_root_id = next(n["id"] for n in main_nodes if n["name"] == _PROC_ROOT_NAME)
    except StopIteration:
        raise ValueError(f"{main_path} has no process root ({_PROC_ROOT_NAME!r})") from None

    # A worker file without the loader and iterator numbers comes from an older capture version.
    for old_path in sorted(d.glob(f"host_rank{rank}_w[0-9]*.json")):
        raise ValueError(
            f"{old_path.name} has the name of a worker file from an older capture version. "
            "Its loader is not known: capture again."
        )

    next_id = max((n["id"] for n in main_nodes), default=0) + 1
    # The worker ids of each loader that have a merged file. A loader with no recipe uses their count.
    worker_ids_seen: dict[int, set[int]] = {}

    for worker_path in sorted(d.glob(f"host_rank{rank}_l*_i*_w*.json")):
        m = _WORKER_RE.match(worker_path.name)
        if m is None:
            continue
        loader, iterator, wid = (int(m.group(i)) for i in (2, 3, 4))

        try:
            worker = json.loads(worker_path.read_text())
        except json.JSONDecodeError as exc:
            warnings.warn(
                f"{worker_path} is not valid JSON ({exc}): the worker trace is skipped. "
                "A worker that died leaves such a file.",
                stacklevel=2,
            )
            continue
        worker_nodes: list[dict] = worker["nodes"]
        if not worker_nodes:
            continue
        # Backfill timing on the worker's nodes from its kineto chrome
        # trace BEFORE id rebasing, so the rf_id keys still match.
        _enrich_with_kineto_timing(
            worker_nodes, d / f"device_rank{rank}_l{loader}_i{iterator}_w{wid}.json", kineto_base_time_ns
        )

        worker_proc_root_id = next(
            (n["id"] for n in worker_nodes if n["name"] == _PROC_ROOT_NAME),
            None,
        )
        # ALL thread roots in the worker JSON, in encounter order. The first
        # is the worker's main thread; any subsequent ones are kineto-tracked
        # secondary threads (typically the DataLoader's tensor-handoff thread).
        worker_thread_root_ids: list[int] = [n["id"] for n in worker_nodes if n["name"] == _THREAD_ROOT_NAME]
        if not worker_thread_root_ids or worker_proc_root_id is None:
            # Pathological: worker file missing one of the synthetic
            # roots. Skip it rather than crash the whole merge.
            continue
        primary_worker_thread_root_id = worker_thread_root_ids[0]
        handoff_worker_thread_root_ids = {tid: idx for idx, tid in enumerate(worker_thread_root_ids[1:])}

        offset = next_id - min(n["id"] for n in worker_nodes)

        for n in worker_nodes:
            new_node = dict(n)
            new_node["id"] = n["id"] + offset
            _stamp_worker_id(new_node, wid)

            if n["id"] == worker_proc_root_id:
                # Reparent under main's PROCESS root (a sibling of main's thread root).
                new_node["name"] = f"[chakra_capture|worker_proc|wid={wid}]"
                new_node["ctrl_deps"] = main_proc_root_id
            elif n["id"] == primary_worker_thread_root_id:
                # Keep the thread-root name so chakra's is_root_node matches it
                # and convert_ctrl_dep_to_data_dep gives this worker its own
                # parallel data_deps spine.
                # Parent remains the worker_proc root, but ID is rebased.
                cd = n.get("ctrl_deps")
                if cd is not None and cd >= 0:
                    new_node["ctrl_deps"] = cd + offset
            elif n["id"] in handoff_worker_thread_root_ids:
                # Secondary kineto thread inside the worker (e.g. tensor-
                # handoff). Rename so chakra's is_root_node does not match it
                # (no separate spine), and reparent under this worker's primary
                # thread root so its subtree folds into that worker's spine
                # rather than going dangling -- which would drop the handoff ops
                # and break the single connected component.
                tid = handoff_worker_thread_root_ids[n["id"]]
                new_node["name"] = f"[chakra_capture|worker_handoff|wid={wid}|tid={tid}]"
                new_node["ctrl_deps"] = primary_worker_thread_root_id + offset
            else:
                cd = n.get("ctrl_deps")
                if cd is not None and cd >= 0:
                    new_node["ctrl_deps"] = cd + offset

            main_nodes.append(new_node)

        next_id = max(n["id"] for n in main_nodes) + 1
        worker_ids_seen.setdefault(loader, set()).add(wid)

    fold_checkpoint_totals(main_nodes)
    fold_fs_op_results(main_nodes)

    # Pair consume↔produce on (loader, iterator, seq); set inter_thread_dep.
    # Prefetch window comes from each loader's recipe (else prefetch_factor 2 /
    # distinct worker ids among that loader's merged files).
    _pair_batch_sync_edges(
        main_nodes,
        _recipes_from_nodes(main_nodes),
        {loader: len(wids) for loader, wids in worker_ids_seen.items()},
    )

    # chakra_converter keeps a node's ctrl_deps only if its parent comes earlier
    # in the node list. ExecutionTraceObserver writes a node when its op ends, so
    # a parent follows its children, but it assigns ids when an op starts, so a
    # parent's id is lower. Writing in id order keeps every nesting edge; a step that
    # appends nodes later gives them higher ids than their parents, so the order holds.
    main_nodes.sort(key=lambda n: n["id"])

    merged_path = d / f"host_rank{rank}_merged.json"
    merged_path.write_text(json.dumps(main))
    return str(merged_path)


def _mark_number(node: dict, fields: dict[str, str], key: str) -> int:
    """Return the number in the field ``key`` of a batch mark. Raise ``ValueError`` when an older capture has none."""
    if key not in fields:
        raise ValueError(
            f"batch mark {node['name']!r} has no {key} field: the capture is older than the loader and "
            "iterator fields. Make the capture again."
        )
    return int(fields[key])


def _recipes_from_nodes(nodes: list[dict]) -> dict[int, dict]:
    """
    Decode the DataLoader recipe of each loader from its marker, by loader number.

    The marker is ``batch|dl_kind=recipe|loader=<L>|recipe_b64=...``. The dataloader_tracker
    emits it on the first ``__next__`` of each loader.

    A recipe carries ``num_workers`` and ``prefetch_factor`` -- what the
    prefetch-window pairing needs. A loader with no recipe marker is not in the result.
    """
    recipes: dict[int, dict] = {}
    for n in nodes:
        name = n.get("name", "")
        if not name.startswith("batch|"):
            continue
        parsed = parse(name)
        if parsed is None or parsed[1].get("dl_kind") != "recipe":
            continue
        fields = parsed[1]
        if "recipe_b64" in fields:
            recipes.setdefault(
                _mark_number(n, fields, "loader"), json.loads(base64.b64decode(fields["recipe_b64"]).decode())
            )
    return recipes


def _kineto_base_time_ns(chrome: dict, chrome_path: Path) -> int:
    """Return the Unix-epoch instant, in ns, that a kineto trace's ``ts`` values count from."""
    base_time_ns = chrome.get("baseTimeNanoseconds")
    if base_time_ns is None:
        raise ValueError(f"{chrome_path} has no baseTimeNanoseconds, so its ts values have no known origin")
    return base_time_ns


def _read_device_trace(chrome_path: Path) -> dict:
    """Read a kineto chrome trace. Raise ``ValueError`` with the file name when it is not valid JSON."""
    try:
        return json.loads(chrome_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"device trace {chrome_path} is not valid JSON: {exc}") from exc


def _enrich_with_kineto_timing(
    host_nodes: list[dict], chrome_path: Path, base_time_ns: int | None = None
) -> int | None:
    """
    Backfill ``exclusive_dur`` and ``ts`` on each host JSON node from the matching kineto chrome-trace event.

    PyTorch's ``ExecutionTraceObserver`` (schema 1.1.1-chakra.0.0.4)
    writes only structural info per node — no timestamps, no durations.
    Kineto's chrome trace, on the other hand, records ``ts``/``dur`` for
    every X-phase event. The two profilers share a stable correlation
    key: each host node has an ``rf_id`` attribute, and each kineto
    event has ``args["Record function id"]`` equal to that rf_id.

    Merge them: for every host node whose rf_id appears in the chrome
    trace, set ``exclusive_dur`` (microseconds, what chakra_converter
    reads to fill ``duration_micros``) and ``ts`` (event start
    timestamp, microseconds) on the JSON node.

    ``exclusive_dur`` holds kineto's ``dur``, which is INCLUSIVE time: the
    op plus every op nested inside it, so a parent's span covers its
    children's. The name is the converter's, the only field it reads for a
    duration. trace_link puts self time there instead (its
    ``calculate_exclusive_dur``), so these traces and upstream Chakra traces
    mean different things by ``duration_micros``.

    Kineto writes ``ts`` relative to the file's ``baseTimeNanoseconds`` (Unix
    epoch, wall clock), and each process writes its own file. ``ts`` is
    re-expressed against ``base_time_ns`` when given, so the nodes of every
    process merged into one trace share one base. Returns the file's own base,
    or None when the file is missing.

    No-op when ``chrome_path`` doesn't exist (e.g., the workload didn't
    register a kineto profile alongside the ETObserver). No-op for
    threads kineto doesn't see (e.g., the worker's tensor-handoff
    thread, where the events never reach kineto's per-thread TLS).
    """
    if not chrome_path.exists():
        return None
    chrome = _read_device_trace(chrome_path)
    file_base_time_ns = _kineto_base_time_ns(chrome, chrome_path)
    shift_us = 0 if base_time_ns is None else (file_base_time_ns - base_time_ns) / 1000
    rf_to_timing: dict[int, tuple[float, float]] = {}
    for e in chrome.get("traceEvents", []):
        if e.get("ph") != "X":
            continue
        rf = e.get("args", {}).get("Record function id")
        if rf is None:
            continue
        rf_to_timing[int(rf)] = (e.get("ts", 0.0), e.get("dur", 0.0))
    for n in host_nodes:
        rf = None
        for a in n.get("attrs", []):
            if a.get("name") == "rf_id":
                rf = a.get("value")
                break
        if rf is None:
            continue
        timing = rf_to_timing.get(int(rf))
        if timing is None:
            continue
        ts, dur = timing
        n["ts"] = ts + shift_us
        n["exclusive_dur"] = dur
    return file_base_time_ns


def _batch_marks_by_key(
    nodes: list[dict],
) -> tuple[dict[_Key2, dict], dict[_Key3, dict], dict[_Key3, dict]]:
    """
    Return the ``iter`` markers by (loader, iterator).

    Return the ``consume`` and ``produce`` markers by (loader, iterator, seq).

    A ``consume`` with no ``seq`` is left out. Two markers of one kind should never have the same
    key. When they do, the key gets no edge and one warning names it.
    """
    found: dict[str, dict] = {"iter": {}, "consume": {}, "produce": {}}
    duplicates: set[tuple[str, tuple[int, ...]]] = set()
    for n in nodes:
        if not n["name"].startswith("batch|"):
            continue
        parsed = parse(n["name"])
        if parsed is None:
            continue
        fields = parsed[1]
        dl_kind = fields.get("dl_kind")
        if dl_kind not in found:
            continue
        key = (_mark_number(n, fields, "loader"), _mark_number(n, fields, "iterator"))
        if dl_kind != "iter":
            if dl_kind == "consume" and "seq" not in fields:
                continue
            key = (*key, _mark_number(n, fields, "seq"))
        if key in found[dl_kind]:
            duplicates.add((dl_kind, key))
        else:
            found[dl_kind][key] = n
    for dl_kind, key in sorted(duplicates):
        warnings.warn(
            f"two {dl_kind} markers have the key {key}: the key gets no edge",
            stacklevel=2,
        )
        del found[dl_kind][key]
    return found["iter"], found["consume"], found["produce"]


def _children_by_parent(nodes: list[dict]) -> dict[int, list[int]]:
    """Return the ids of the children of each node, through ``ctrl_deps``."""
    children: dict[int, list[int]] = {}
    for n in nodes:
        p = n.get("ctrl_deps")
        if p is not None and p >= 0 and p != n["id"]:
            children.setdefault(p, []).append(n["id"])
    return children


def _last_descendant_id(children: dict[int, list[int]], start_id: int) -> int:
    """
    Return the highest-id transitive descendant of ``start_id``.

    Walks the ctrl_deps tree. Return ``start_id`` itself if it has no children.
    """
    max_id = start_id
    stack = list(children.get(start_id, []))
    while stack:
        x = stack.pop()
        if x > max_id:
            max_id = x
        kids = children.get(x)
        if kids:
            stack.extend(kids)
    return max_id


def _pair_batch_sync_edges(
    nodes: list[dict],
    recipes: dict[int, dict],
    default_num_workers: dict[int, int],
) -> int:
    """
    Connect DataLoader batch production and consumption across threads.

    Each batch has a ``batch_produce`` marker on the worker side and a
    ``consume`` marker on the main side. Both carry the same key: the loader
    number ``loader`` (the order in which the process first called ``iter()`` on its
    loaders, from 0), the iterator number ``iterator`` (the count of ``iter()`` calls
    on that loader, from 0) and ``seq`` (the task index of the batch in that iterator).
    See batch_sync and dataloader_tracker. The two sides do not need the same number of marks:

    - A ``produce`` with no ``consume`` is a fetch that main never used. The
      epoch ended early, a fetch raised, or an ``IterableDataset`` ended.
    - A ``consume`` with no ``produce`` is a batch whose worker left no trace
      (for example a worker that died).
    - A ``consume`` with no ``seq`` comes from a loader that is not in order
      (``in_order=False``). It has no key, so it gets no edge, and no prefetch
      edge uses it. A ``produce`` of that loader keeps its prefetch edge.

    We create two cross-thread dependencies for each batch:

    1. **Data-return**: The main process cannot consume a batch until the
       worker has finished producing it.

       We make ``consume`` depend on the last descendant of its
       ``batch_produce``, rather than on the produce marker itself.
       After ``convert_ctrl_dep_to_data_dep``, the produce marker represents
       the start of a subtree containing open, read, close, and transform
       operations. Depending on the marker alone would not ensure those
       operations have completed.

       We use the last node of ``batch_produce``'s subtree in the converter's
       walk order as the end of batch production. ``convert_ctrl_dep_to_data_dep``
       chains a thread's nodes depth-first with children in ascending id order,
       so every other node in the subtree is upstream of that node. In an
       ExecutionTraceObserver trace it is the highest-id descendant, because ids
       are assigned in start order. Nodes added later under that last node
       would not be covered.

           last_descendant(produce[L, I, K]) --> consume[L, I, K]

       A ``consume`` with no ``produce`` gets no data-return edge.

    2. **Prefetch**: A worker cannot start producing a batch until the
       DataLoader has scheduled it.

       Each DataLoader iterator starts with a fresh prefetch window of
       ``prefetch_window`` batches. Once those initial batches are scheduled,
       each batch consumed by the main process allows one additional batch
       to be scheduled.

       We model these scheduling constraints as dependencies on ``produce``,
       for every ``produce``, also one that has no ``consume``:

       - The first ``prefetch_window`` batches of each iterator depend on
         that iterator's ``iter`` marker.
       - Every subsequent batch depends on the ``consume`` marker for the
         batch ``prefetch_window`` positions earlier in the same iterator.
         When that ``consume`` does not exist, the batch depends on the
         ``iter`` marker of its iterator.
       - When the iterator has no ``iter`` marker either, the batch has no
         prefetch edge.

       The ``iter`` marker is emitted on the first ``__next__`` call, not
       when the iterator is created. We use it as a proxy for iterator
       creation because the latter is not directly observed. Consequently,
       this dependency is approximate: prefetching may actually begin
       before the ``iter`` marker.

    The prefetch window of a loader is ``prefetch_factor * num_workers`` (PyTorch's
    default prefetch_factor is 2). Both come from the recipe of that loader
    (``recipes`` by loader number). A loader with no recipe uses prefetch_factor 2 and
    ``default_num_workers[loader]`` (0 when absent). A loader without workers (``num_workers`` 0) has no
    hand-off, so this function sets no edge for it.

    Two markers of one kind with the same key get no edge, and one warning names the key.
    A mark with no ``loader`` or ``iterator`` field comes from an older capture and
    raises ``ValueError``.

    For example, with 2 workers, prefetch_factor=2, and two epochs of
    6 batches each, the window is 4:

        Epoch 0 (iterator 0):
            produce 0-3   <-- iter 0
            produce 4-5   <-- consume 0-1

        Epoch 1 (iterator 1):
            produce 0-3   <-- iter 1
            produce 4-5   <-- consume 0-1 of iterator 1

    Notice that prefetching restarts with each iterator, even when workers
    persist across epochs. The first batches of epoch 1 do not depend on
    consumption from epoch 0.

    **Edge representation**

    The resulting dependencies are stored in ``inter_thread_dep``:

    - ``consume`` depends on the terminal operation of its produce subtree.
    - ``produce`` depends on its iterator's ``iter`` marker or the consume
      that freed a prefetch slot.

    Each node receives at most one such dependency because
    chakra_converter reads only one ``inter_thread_dep`` per node.

    Returns the number of edges set.
    """
    iter_by_key, consume_by_key, produce_by_key = _batch_marks_by_key(nodes)
    if not produce_by_key:
        return 0

    def window_of(loader: int) -> int:
        recipe = recipes.get(loader) or {}
        return (recipe.get("prefetch_factor") or 2) * recipe.get("num_workers", default_num_workers.get(loader, 0))

    children = _children_by_parent(nodes)

    added = 0
    # Data-return: consume cannot complete until the last op of the
    # batch_produce subtree (open + read + close + transforms) has finished.
    for key, consume_node in consume_by_key.items():
        produce_node = produce_by_key.get(key)
        if produce_node is not None and window_of(key[0]) > 0:
            consume_node["inter_thread_dep"] = _last_descendant_id(children, produce_node["id"])
            added += 1

    # Prefetch edges: the iterator's first window waits for the iterator to open,
    # each later batch for the consume that freed its slot (same iterator).
    for (loader, iterator, seq), produce_node in produce_by_key.items():
        prefetch_window = window_of(loader)
        if prefetch_window == 0:
            continue
        dependency = iter_by_key.get((loader, iterator))
        if seq >= prefetch_window:
            dependency = consume_by_key.get((loader, iterator, seq - prefetch_window), dependency)
        if dependency is not None:
            produce_node["inter_thread_dep"] = dependency["id"]
            added += 1
    return added


def merge_all(output_dir: str) -> list[str]:
    """
    Run ``merge_per_rank`` for every rank that has a main host JSON in ``output_dir``.

    Returns the list of merged file paths.
    """
    d = Path(output_dir)
    ranks = sorted(
        {int(m.group(1)) for f in d.glob("host_rank*.json") for m in [_MAIN_RE.match(f.name)] if m is not None}
    )
    return [merge_per_rank(output_dir, r) for r in ranks]
