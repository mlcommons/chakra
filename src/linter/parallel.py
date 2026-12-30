"""
Read one trace with several processes, each decoding a byte range of nodes.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import mmap
import multiprocessing
import os
from collections import deque
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chakra.schema.protobuf.et_def_pb2 import Node

from .catalog import build_families
from .index_builder import DECODE_ERRORS, IndexBuilder, TraceIndex
from .rule_config import Rule
from .rule_family import RuleFamily

# Smaller traces decode faster in one process than they start workers
MIN_PARALLEL_BYTES = 32 << 20

# Workers started at most, whatever the core count
MAX_JOBS = 8

# Byte ranges cut per worker; spare ranges balance uneven nodes
RANGES_PER_JOB = 2

# A protobuf length prefix of a node never needs more bytes than this
MAX_PREFIX_BYTES = 5

GZIP_MAGIC = b"\x1f\x8b"

# Nodes a worker decodes between writes of its progress count
PROGRESS_EVERY = 2_000

# Seconds the parent waits on a shard before it reports progress again
POLL_SECONDS = 0.1

# Per-shard node counts that workers write and the parent reads; set at
# worker start so that fork and spawn both see the same shared memory
_counts: Any = None


def _init_worker(counts: Any) -> None:
    """Give the worker the shared array that holds each shard's count."""
    global _counts
    _counts = counts


@dataclass(frozen=True)
class Shard:
    """Whole nodes of the trace file: the bytes [start, end) and their count."""

    start: int
    end: int
    nodes: int


@dataclass
class ShardResult:
    """What one worker found in its shard."""

    index: TraceIndex
    families: list[RuleFamily]


def default_jobs() -> int:
    """Pick the worker count from the cores that this process may use."""
    # sched_getaffinity is missing on macOS and Windows
    affinity = getattr(os, "sched_getaffinity", None)
    cores = len(affinity(0)) if affinity else os.cpu_count() or 1
    return max(1, min(cores, MAX_JOBS))


def read_prefix(data: mmap.mmap, pos: int) -> tuple[int, int]:
    """Decode the varint at `pos`; return (value, position after it)."""
    value = shift = 0
    for _ in range(MAX_PREFIX_BYTES):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
    raise ValueError("length prefix too long")


def split_trace(path: Path, ranges: int) -> list[Shard] | None:
    """
    Cut the node stream into about `ranges` byte ranges that hold whole nodes.

    Walks the length prefixes only, decoding no node. Returns None when the
    trace needs the one-pass reader: gzip, an empty header, a cut message.
    """
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data[:2] == GZIP_MAGIC:
                return None
            total = len(data)
            size, pos = read_prefix(data, 0)
            if size == 0 or pos + size > total:
                return None
            pos += size  # the header message is not a node
            targets = [pos + (total - pos) * i // ranges for i in range(1, ranges)]
            cuts, counts, count, nxt = [pos], [], 0, 0
            stop = total
            while pos < total:
                node_start = pos
                size, pos = read_prefix(data, pos)
                if size == 0:
                    if pos < total:
                        return None  # bytes after a zero prefix: the one-pass reader reports it
                    stop = node_start  # the reader stops at a zero prefix
                    break
                if pos + size > total:
                    return None
                pos += size
                count += 1
                if nxt < len(targets) and pos >= targets[nxt]:
                    cuts.append(pos)
                    counts.append(count)
                    count = 0
                    while nxt < len(targets) and pos >= targets[nxt]:
                        nxt += 1
            cuts.append(stop)
            counts.append(count)
    except (OSError, ValueError, IndexError):
        return None
    return [Shard(a, b, n) for a, b, n in zip(cuts[:-1], cuts[1:], counts, strict=True) if n]


def decode_nodes(chunk: "bytes | memoryview") -> Generator[Node]:
    """Yield the nodes of a byte range that holds whole length-prefixed nodes."""
    view = memoryview(chunk)
    pos, end = 0, len(view)
    while pos < end:
        size = shift = 0
        while True:
            byte = view[pos]
            pos += 1
            size |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
        if pos + size > end:
            raise EOFError("trace ends inside a node message")
        node = Node()
        node.ParseFromString(view[pos : pos + size])
        pos += size
        yield node


def scan_shard(
    path: Path,
    shard: Shard,
    rules: Mapping[str, Rule],
    slot: int = 0,
) -> ShardResult:
    """Run the single-pass builder over one shard with fresh families."""
    families = build_families(rules)
    builder = IndexBuilder(path, None, families)
    # Map the range instead of reading it, so that a worker holds one node
    # at a time and the OS pages the rest in and out
    with (
        open(path, "rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data,
        memoryview(data) as whole,
        whole[shard.start : shard.end] as chunk,
    ):
        nodes = decode_nodes(chunk)
        failure = None
        try:
            for done, node in enumerate(nodes, 1):
                builder.add(node)
                if _counts is not None and done % PROGRESS_EVERY == 0:
                    _counts[slot] = done
        except DECODE_ERRORS as exc:
            # Keep the text only; a live traceback would pin the mapped buffer
            failure = f"{type(exc).__name__}: {exc}"
        finally:
            nodes.close()
    # Raised outside the mapping, so the cause is not masked by a BufferError
    if failure:
        raise ValueError(f"shard at byte {shard.start} cannot be decoded: {failure}")
    if _counts is not None:
        _counts[slot] = shard.nodes
    return ShardResult(builder.index, families)


def scan_shards(
    path: Path,
    shards: Sequence[Shard],
    jobs: int,
    rules: Mapping[str, Rule],
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[ShardResult]:
    """
    Yield the result of each shard in file order while workers read ahead.

    `on_progress` receives the nodes decoded so far across all workers each
    time that count grows, also while the parent waits on a slow shard.
    """
    methods = multiprocessing.get_all_start_methods()
    # A forked child of a threaded parent is unsafe; fork only as a last resort
    method = next(m for m in ("forkserver", "spawn", "fork") if m in methods)
    context = multiprocessing.get_context(method)
    # One slot per shard, so no two workers write the same cell
    counts = context.RawArray("q", len(shards))
    reported = -1

    def report() -> None:
        nonlocal reported
        done = sum(counts)
        if on_progress and done != reported:
            reported = done
            on_progress(done)

    with ProcessPoolExecutor(
        max_workers=jobs, mp_context=context, initializer=_init_worker, initargs=(counts,)
    ) as pool:
        # Submit a bounded window ahead of the consumer, so that finished
        # shards do not pile up in the parent. The window covers every shard
        # of a trace split by `split_trace`; it binds only for a longer list.
        window = min(len(shards), jobs * RANGES_PER_JOB)
        futures = deque(pool.submit(scan_shard, path, s, rules, i) for i, s in enumerate(shards[:window]))
        submitted = window
        report()
        while futures:
            future = futures.popleft()
            if submitted < len(shards):
                futures.append(pool.submit(scan_shard, path, shards[submitted], rules, submitted))
                submitted += 1
            while True:
                try:
                    result = future.result(timeout=POLL_SECONDS)
                    break
                except TimeoutError:
                    report()
            report()
            yield result
