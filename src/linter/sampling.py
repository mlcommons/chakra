"""
Sample-ID accumulators that merge themselves across spans of a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Hashable, Iterable
from typing import TypeVar

Key = TypeVar("Key", bound=Hashable)

# Node IDs kept per defect so engineers can inspect the trace
SAMPLE_LIMIT = 3


class Samples(list[int]):
    """The first two node IDs of a defect, then the latest as the last."""

    def keep(self, node_id: int) -> None:
        """Keep the ID if room remains, else replace the last sample."""
        if len(self) < SAMPLE_LIMIT:
            self.append(node_id)
        else:
            self[-1] = node_id

    def merge(self, later: Iterable[int]) -> None:
        """
        Fold in the samples of a later span of nodes.

        Replaying them through `keep` leaves the first two IDs and the last
        one of the combined span, as one pass over both would.
        """
        for node_id in later:
            self.keep(node_id)


class SampleMap(dict[Key, Samples]):
    """Samples per key, such as a rule ID or a node type."""

    def add(self, key: Key, node_id: int) -> None:
        """Keep a sample of a node under the key."""
        self.setdefault(key, Samples()).keep(node_id)

    def merge(self, later: "SampleMap[Key]") -> None:
        """Fold in the per-key samples of a later span of nodes."""
        for key, ids in later.items():
            self.setdefault(key, Samples()).merge(ids)


def tally(hits: Iterable[tuple[int, int]]) -> tuple[int, Samples]:
    """Sum per-node hit counts; keep the first few node IDs with a hit."""
    total, ids = 0, Samples()
    for node_id, count in hits:
        total += count
        if count:
            ids.keep(node_id)
    return total, ids
