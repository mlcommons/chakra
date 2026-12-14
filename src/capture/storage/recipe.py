# Copyright (c) 2026 Keysight Technologies, Inc.

"""
DataLoader recipe: a description of a DataLoader from which a replay tool can build an equivalent one.

The recipe is emitted one time per DataLoader as a ``batch|dl_kind=recipe|recipe_b64=...``
region. The value is base64 of compact JSON. The keys are:

- ``batch_size``, ``num_workers``, ``prefetch_factor`` (None when ``num_workers`` is 0),
  ``dataset_type`` and ``pin_memory``.
- ``world_size``, ``sampler_type``, ``sampler_shuffle``, ``sampler_seed`` and
  ``sampler_drop_last``. These are present only for a DistributedSampler.
  ``world_size`` is the sampler ``num_replicas``, so no process group is needed.
- ``dataset_kwargs``. It is present only when ``replay_kwargs`` of the (unwrapped) dataset is not None.
  ``replay_kwargs`` must be a dict that JSON can encode. If it is not, the first ``next()`` on the
  loader raises ``TypeError``.

A loader that has a DistributedSampler and a dataset with ``replay_kwargs`` gets all 11 keys.
A wrapped dataset is unwrapped first, so ``dataset_type`` names the user dataset.
"""

from __future__ import annotations

import base64
import json
from typing import Any

from torch.utils.data import DataLoader, DistributedSampler

from .dataset_wrapper import _WrappedDataset


def build_recipe(loader: DataLoader) -> dict[str, Any]:
    """
    Build the recipe dict for ``loader``.

    The sampler keys come from a DistributedSampler and ``dataset_kwargs`` comes from
    ``replay_kwargs``. When one of them is missing, its keys are missing from the recipe.
    """
    inner = loader.dataset._inner if isinstance(loader.dataset, _WrappedDataset) else loader.dataset
    recipe: dict[str, Any] = {
        "batch_size": loader.batch_size,
        "num_workers": loader.num_workers,
        "prefetch_factor": loader.prefetch_factor if loader.num_workers > 0 else None,
        "dataset_type": type(inner).__name__,
        "pin_memory": loader.pin_memory,
    }
    if isinstance(loader.sampler, DistributedSampler):
        recipe["world_size"] = loader.sampler.num_replicas
        recipe["sampler_type"] = "DistributedSampler"
        recipe["sampler_shuffle"] = loader.sampler.shuffle
        recipe["sampler_seed"] = loader.sampler.seed
        recipe["sampler_drop_last"] = loader.sampler.drop_last
    dataset_kwargs = getattr(inner, "replay_kwargs", None)
    if dataset_kwargs is not None:
        recipe["dataset_kwargs"] = dataset_kwargs
    return recipe


def recipe_json(loader: DataLoader) -> str:
    """Return the compact JSON for ``build_recipe(loader)``."""
    return json.dumps(build_recipe(loader), separators=(",", ":"))


def recipe_b64(loader: DataLoader) -> str:
    """
    Return the base64 of the compact recipe JSON.

    The recipe rides a ``record_function`` name. PyTorch writes the name without escaping
    into the host ExecutionTrace JSON and the kineto chrome trace. Compact JSON contains
    '"', which corrupts both files. Base64 (alphabet A-Za-z0-9+/=) has no '"' and no '|',
    so it survives the region encoding and the trace writers.
    """
    return base64.b64encode(recipe_json(loader).encode()).decode("ascii")
