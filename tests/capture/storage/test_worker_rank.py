# Copyright (c) 2026 Keysight Technologies, Inc.

"""make_worker_init_fn must capture the DDP rank in the MAIN process.

A forked DataLoader worker loses the rank_tracker thread-local, so
``get_rank()`` returns None inside the worker and every worker's host JSON
gets mislabeled ``host_rank0_l*_i*_w*.json`` on non-zero ranks — which makes the
per-rank merge on the secondary host silently drop the workers' getitem/FS
nodes. The rank is therefore captured at make_worker_init_fn() creation
(main process, where it's valid) and baked into the picklable/inherited
callable.
"""

import chakra.src.capture.storage.dataloader_tracker as dlt


def test_captures_rank_from_get_rank(monkeypatch):
    monkeypatch.setattr(dlt, "get_rank", lambda: 1)
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 1


def test_falls_back_to_rank_env(monkeypatch):
    monkeypatch.setattr(dlt, "get_rank", lambda: None)
    monkeypatch.setenv("RANK", "3")
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 3


def test_defaults_to_zero(monkeypatch):
    monkeypatch.setattr(dlt, "get_rank", lambda: None)
    monkeypatch.delenv("RANK", raising=False)
    fn = dlt.make_worker_init_fn("/tmp/x")
    assert fn._rank == 0


def test_none_output_dir_returns_none():
    assert dlt.make_worker_init_fn(None) is None
