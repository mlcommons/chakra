"""
Shipped rule catalog: every family and its rules, in report order.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections.abc import Mapping
from functools import cache

from .attribute_rules import AttributeRules
from .comm_rules import CommRules
from .dag_rules import DagRules
from .kineto_rules import KinetoRules
from .metadata_rules import MetadataRules
from .replay_rules import ReplayRules
from .rule_config import Rule
from .rule_family import RuleFamily, check_families
from .rule_family import build_families as build
from .storage_rules import StorageRules
from .timing_rules import TimingRules

# Report order: integrity first; the gate family leads
FAMILIES: tuple[type[RuleFamily], ...] = (
    MetadataRules,
    DagRules,
    KinetoRules,
    TimingRules,
    CommRules,
    StorageRules,
    ReplayRules,
    AttributeRules,
)

check_families(FAMILIES)


@cache
def shipped_rules() -> dict[str, Rule]:
    """Return the rules declared by the families, in report order."""
    rules: dict[str, Rule] = {}
    for family in FAMILIES:
        rules.update(sorted(family.rules.items()))
    return rules


def build_families(rules: Mapping[str, Rule]) -> list[RuleFamily]:
    """Instantiate every shipped family in report order, with its rule settings."""
    return build(FAMILIES, rules)
