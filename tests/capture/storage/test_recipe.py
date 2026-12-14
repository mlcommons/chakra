# Copyright (c) 2026 Keysight Technologies, Inc.

"""Recipe builder: the 11-key rebuild contract + compact-JSON encoding-safety.

The expected recipe is a fixture literal (NOT derived by calling build_recipe), so
a drift in the builder surfaces as a mismatch rather than a tautology.
"""

import base64
import json

from chakra.src.capture.storage.dataset_wrapper import wrap_dataset
from chakra.src.capture.storage.recipe import build_recipe, recipe_b64, recipe_json
from torch.utils.data import DataLoader, Dataset, DistributedSampler


class _FakeDataset(Dataset):
    # '=' in a kwarg value on purpose: it must survive the encode round-trip.
    _ROOT = "/data/imagenet=v2"

    def __len__(self):
        return 64

    def __getitem__(self, idx):
        return idx

    @property
    def replay_kwargs(self):
        return {"root": self._ROOT, "max_samples": 0}


# num_replicas/rank passed explicitly -> DistributedSampler needs no process group.
def _make_loader(num_workers=0):
    dataset = wrap_dataset(_FakeDataset())
    sampler = DistributedSampler(dataset, num_replicas=4, rank=0, shuffle=True, drop_last=True, seed=7)
    kwargs = dict(batch_size=8, sampler=sampler, num_workers=num_workers, pin_memory=True)
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
    return DataLoader(dataset, **kwargs)


_EXPECTED = {
    "batch_size": 8,
    "num_workers": 0,
    "prefetch_factor": None,  # null iff num_workers == 0
    "dataset_type": "_FakeDataset",
    "pin_memory": True,
    "world_size": 4,  # from sampler.num_replicas
    "sampler_type": "DistributedSampler",
    "sampler_shuffle": True,
    "sampler_seed": 7,
    "sampler_drop_last": True,
    "dataset_kwargs": {"root": _FakeDataset._ROOT, "max_samples": 0},
}


def test_build_recipe_matches_11_key_contract():
    recipe = build_recipe(_make_loader(num_workers=0))
    assert recipe == _EXPECTED
    assert set(recipe) == set(_EXPECTED)  # exactly 11 keys, none extra/missing


def test_prefetch_factor_set_when_workers():
    recipe = build_recipe(_make_loader(num_workers=2))
    assert recipe["num_workers"] == 2
    assert recipe["prefetch_factor"] == 4


def test_recipe_json_compact_pipe_free_and_roundtrips():
    raw = recipe_json(_make_loader(num_workers=0))
    assert "|" not in raw  # _patterns.encode forbids '|' in a value
    assert " " not in raw  # compact separators, no whitespace
    assert json.loads(raw) == _EXPECTED


def test_recipe_b64_quote_and_pipe_free_and_decodes():
    # The recipe rides a record_function name serialized unescaped into trace JSON,
    # so it must contain neither '"' (would corrupt the JSON) nor '|' (the encoder
    # separator). base64 guarantees both; it must decode back to the same recipe.
    raw = recipe_b64(_make_loader(num_workers=0))
    assert '"' not in raw and "|" not in raw
    assert json.loads(base64.b64decode(raw).decode()) == _EXPECTED
