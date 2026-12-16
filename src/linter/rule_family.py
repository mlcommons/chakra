"""
Base class and registry for rule families fed by one pass over a trace.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol, Self, runtime_checkable

from chakra.schema.protobuf.et_def_pb2 import Node

from .rule_config import COMMON_PLACEHOLDERS, Rule, RuleConfigError, check_rule, disabled_rules
from .sampling import SampleMap

if TYPE_CHECKING:
    from .index_builder import TraceIndex

# Check method: reads the shared index, returns the defects it found
Check = Callable[..., "list[Hit]"]


@dataclass(frozen=True)
class Hit:
    """One defect found by a check; grading gives it a severity."""

    rule: str
    ids: list[int] = field(default_factory=list)  # sample node IDs
    values: Mapping[str, object] = field(default_factory=dict)  # placeholders
    node_type: int | None = None  # node type the finding concerns, if any


@dataclass(frozen=True)
class GradedHit:
    """A hit with the severity its rule has in this run."""

    rule: str
    severity: str
    ids: list[int]
    values: Mapping[str, object]
    node_type: int | None

    @classmethod
    def of(cls, hit: Hit, severity: str) -> "GradedHit":
        """Grade a hit at `severity`."""
        return cls(hit.rule, severity, hit.ids, hit.values, hit.node_type)


def declare(
    rule_id: str,
    *,
    name: str,
    severity: str,
    message: str,
    description: str,
    enabled: bool = True,
    required: bool = False,
    exempt: Iterable[str] = (),
    noun: tuple[str, str] = ("node", "nodes"),
) -> Rule:
    """Build the rule that a `@rule` or a `defect` declares; reject bad arguments."""
    if isinstance(exempt, str):
        raise TypeError(f"{rule_id}: exempt is a sequence of patterns, not the string {exempt!r}")
    if not (isinstance(noun, tuple) and len(noun) == 2 and all(isinstance(n, str) for n in noun)):
        raise TypeError(f"{rule_id}: noun is a (singular, plural) pair of strings")
    return Rule(
        id=rule_id,
        name=name,
        description=description,
        enabled=enabled,
        severity=severity,
        message=message,
        exempt=list(exempt),
        exemptable=bool(exempt),
        required=required,
        noun=noun,
    )


def rule(rule_id: str, **declaration: Any) -> Callable[[Check], Check]:
    """
    Mark a family method as the check of one rule and declare the rule.

    The arguments are those of `declare`: the rule's shipped defaults, which a
    user overrides with `--set` or the config file. Which use cases read the
    rule is set in `use_cases/*.toml`.
    """
    spec = declare(rule_id, **declaration)

    def mark(method: Check) -> Check:
        method.rule_id = rule_id  # type: ignore[attr-defined]
        method.rule_spec = spec  # type: ignore[attr-defined]
        return method

    return mark


@dataclass(frozen=True)
class Defect:
    """A rule that flags every node of one type for which `when` is true."""

    spec: Rule
    node_type: int
    when: Callable[[Node], bool]
    flagged: Node  # a node the rule must flag; a catalog test checks it
    clean: Node  # a node the rule must not flag


def defect(
    rule_id: str,
    *,
    node_type: int,
    when: Callable[[Node], bool],
    flagged: Node,
    clean: Node,
    **declaration: Any,
) -> Defect:
    """
    Declare a rule that needs no code beyond the test of one node.

    Assign the result to a name in the body of a `RuleFamily`; the base class
    counts the nodes, keeps the sample IDs, merges shards and builds the hits.
    `flagged` and `clean` are the example nodes of the catalog test.
    """
    for label, example in (("flagged", flagged), ("clean", clean)):
        if example.type != node_type:
            raise TypeError(f"{rule_id}: the {label} example must have node type {node_type}")
    return Defect(declare(rule_id, **declaration), node_type, when, flagged, clean)


@runtime_checkable
class Mergeable(Protocol):
    """A value that folds the value of a later span into itself."""

    def merge(self, later: Any) -> None:
        """Fold in the value of the next span of nodes."""


class Peak:
    """A maximum that folds by taking the larger value of the two spans."""

    def __init__(self, value: float = 0) -> None:
        """Start at `value`, the floor of the maximum."""
        self.value = value

    def see(self, value: float) -> None:
        """Raise the maximum to `value` when it is larger."""
        self.value = max(self.value, value)

    def merge(self, later: "Peak") -> None:
        """Keep the larger maximum of the two spans."""
        self.value = max(self.value, later.value)


class First:
    """A fact about the first counted node; the earliest span that saw one owns it."""

    def __init__(self) -> None:
        """Start unset, as no node has been seen."""
        self.value: bool | None = None

    def see(self, value: bool) -> None:
        """Record the fact of a node; only the first call counts."""
        if self.value is None:
            self.value = value

    def __eq__(self, other: object) -> bool:
        """Compare by the recorded fact."""
        return isinstance(other, First) and self.value == other.value

    __hash__ = None  # type: ignore[assignment]

    def merge(self, later: "First") -> None:
        """Keep the earlier span's fact; take the later one only if unset."""
        if self.value is None:
            self.value = later.value


def merge_value(mine: object, theirs: object) -> object:
    """
    Fold the value of a later span into the value of an earlier one.

    An object with its own `merge` folds itself; numbers add, flags combine
    with or, and containers extend. A `Counter` adds per key; a plain `dict`
    must not repeat a key across spans, since a later value would hide an
    earlier one. Any other type is a defect of the family.
    """
    if isinstance(mine, Mergeable):
        mine.merge(theirs)
    elif isinstance(mine, bool):
        return mine or theirs
    elif isinstance(mine, int | float):
        return mine + theirs  # type: ignore[operator]
    elif isinstance(mine, Counter):
        mine.update(theirs)  # type: ignore[arg-type]
    elif isinstance(mine, dict):
        repeated = mine.keys() & theirs.keys()  # type: ignore[attr-defined]
        if repeated:
            raise TypeError(f"dict keys repeat across spans ({sorted(map(str, repeated))[:3]}); use a Counter or Peak")
        mine.update(theirs)  # type: ignore[arg-type]
    elif isinstance(mine, set):
        mine |= theirs  # type: ignore[arg-type,operator]
    elif isinstance(mine, list):
        mine += theirs  # type: ignore[arg-type,operator]
    else:
        raise TypeError(f"cannot merge a {type(mine).__name__}")
    return mine


class RuleFamily:
    """
    Rules that share accumulators during the single pass over a trace.

    Methods marked with `@rule` are the checks, and the decorator carries the
    rule's name, text and severity; `finish` dispatches enabled rules by ID. The
    builder calls `add` once per node, then `finish` once. A family keeps its
    own counters and never retains `node`.

    The attributes set in `__init__` are the accumulators: `merge` folds each
    one by its type (see `merge_value`; `Samples` and `SampleMap` fold
    themselves), so a family never writes a merge. A name that starts with an
    underscore holds configuration or a cache; it is neither merged nor sent
    to a worker.
    """

    # Rule ID letters of the family, such as TIM; every rule ID starts with it
    prefix: str = ""

    # Rule ID to check method name, in report order; built per subclass
    checks: dict[str, str] = {}

    # Rule ID to the rule declared by its `@rule`; built per subclass
    rules: dict[str, Rule] = {}

    # Rule ID to the `defect` declared in the class body; built per subclass
    defects: dict[str, Defect] = {}

    # A gate family grades first; its fatal findings stop the scan
    gate: bool = False

    # Value field each attribute must use, by name; the builder flags others
    attr_kinds: Mapping[str, str] = {}

    # Attributes whose values the index stores for this family; each needs a kind
    stored_attrs: frozenset[str] = frozenset()

    # Message placeholders this family supplies, with their meaning, beyond the common ones
    placeholders: Mapping[str, str] = {}

    # Node types `add` needs; None means every node. Others skip the call.
    node_types: frozenset[int] | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Collect `@rule` methods and validate their IDs."""
        super().__init_subclass__(**kwargs)
        cls.checks, cls.rules, cls.defects = {}, {}, {}
        if not re.fullmatch(r"[A-Z]{2,3}", cls.prefix):
            raise TypeError(f"{cls.__name__} needs a prefix of two or three capital letters")
        unkinded = sorted(cls.stored_attrs - cls.attr_kinds.keys())
        if unkinded:
            raise TypeError(f"{cls.__name__} stores {unkinded} without declaring a kind")
        shadowed = sorted(cls.placeholders.keys() & COMMON_PLACEHOLDERS.keys())
        if shadowed or not all(text.endswith(".") for text in cls.placeholders.values()):
            raise TypeError(f"{cls.__name__} needs new placeholders, each with a description ending in a period")
        allowed = frozenset(COMMON_PLACEHOLDERS) | cls.placeholders.keys()
        for name, member in vars(cls).items():
            declared = member.spec if isinstance(member, Defect) else getattr(member, "rule_spec", None)
            if declared is not None:
                cls.register(name, declared, member if isinstance(member, Defect) else None, allowed)
        if not cls.checks:
            raise TypeError(f"{cls.__name__} declares no rules")

    @classmethod
    def register(cls, name: str, declared: Rule, found: Defect | None, allowed: frozenset[str]) -> None:
        """Validate one declared rule and record it under its class member `name`."""
        if declared.id in cls.checks:
            raise TypeError(f"{cls.__name__} repeats rule ID {declared.id}")
        spec = replace(declared, placeholders=allowed)
        try:
            check_rule(spec)
        except RuleConfigError as exc:
            raise TypeError(f"{cls.__name__}: {exc}") from exc
        if spec.id[:-3] != cls.prefix:
            raise TypeError(f"{cls.__name__}: rule {spec.id} lacks prefix {cls.prefix}")
        if found is not None:
            if cls.node_types is not None and found.node_type not in cls.node_types:
                raise TypeError(
                    f"{cls.__name__}: rule {spec.id} reads node type {found.node_type}; add it to node_types"
                )
            cls.defects[spec.id] = found
        cls.checks[spec.id] = name
        cls.rules[spec.id] = spec

    def __init__(self, disabled: Iterable[str] = ()) -> None:
        """Bind the family's rules; `disabled` IDs are skipped."""
        self.enabled = frozenset(self.checks) - frozenset(disabled)
        self.defect_counts: Counter = Counter()  # (rule ID, node type) to nodes
        self.defect_ids = SampleMap()  # (rule ID, node type) to sample node IDs

    def __getstate__(self) -> dict[str, object]:
        """Drop configuration and caches; they do not cross processes."""
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def merge(self, later: Self) -> None:
        """Fold in the accumulators of a family that scanned the next span of nodes."""
        for name, theirs in vars(later).items():
            if name.startswith("_") or name == "enabled":
                continue
            try:
                setattr(self, name, merge_value(getattr(self, name), theirs))
            except TypeError as exc:
                raise TypeError(f"{type(self).__name__}.{name}: {exc}") from exc

    @classmethod
    def reads_nodes(cls) -> bool:
        """Tell whether the family overrides `add`; no-op families skip it."""
        return cls.add is not RuleFamily.add or bool(cls.defects)

    @classmethod
    def create(cls, disabled: Iterable[str], rules: Mapping[str, Rule]) -> Self:
        """Build the family for a scan; override to read its rule settings."""
        return cls(disabled)

    def observe(self, node: Node, index: "TraceIndex") -> None:
        """Flag the node for each `defect` rule, then pass it to `add`."""
        for rule_id, found in self.defects.items():
            if found.node_type == node.type and rule_id in self.enabled and found.when(node):
                self.flag(rule_id, node)
        self.add(node, index)

    def add(self, node: Node, index: "TraceIndex") -> None:
        """Update accumulators from one node; `index` holds its facts."""

    def flag(self, rule_id: str, node: Node) -> None:
        """Count one defective node and keep a sample of its ID."""
        if rule_id not in self.checks:
            raise KeyError(f"{type(self).__name__} flags {rule_id}, which has no rule")
        self.defect_counts[(rule_id, node.type)] += 1
        self.defect_ids.add((rule_id, node.type), node.id)

    def hits(self, rule_id: str) -> list[Hit]:
        """List one hit per node type that the rule flagged."""
        node_types = sorted({t for r, t in self.defect_counts if r == rule_id}, key=self.order_of)
        return [
            Hit(rule_id, self.defect_ids[(rule_id, t)], {"count": self.defect_counts[(rule_id, t)]}, t)
            for t in node_types
        ]

    def order_of(self, node_type: int) -> tuple[int, int]:
        """Sort key of a node type in the hits of one rule; override to rank types."""
        return (0, node_type)

    def resolve(self, index: "TraceIndex") -> None:
        """Derive facts that need the whole index; runs once, before `finish`."""

    def facts(self, index: "TraceIndex") -> Mapping[str, object]:
        """Return trace-wide message placeholders this family supplies."""
        return {}

    def finish(self, index: "TraceIndex") -> list[Hit]:
        """Run each enabled rule's check over the shared index."""
        hits: list[Hit] = []
        for rule_id, name in self.checks.items():
            if rule_id not in self.enabled:
                continue
            found = self.hits(rule_id) if rule_id in self.defects else getattr(self, name)(index)
            stray = sorted({hit.rule for hit in found if hit.rule != rule_id})
            if stray:
                raise TypeError(f"{type(self).__name__}.{name} is rule {rule_id} but returned hits of {stray}")
            hits += found
        return hits


def check_families(families: Sequence[type[RuleFamily]]) -> None:
    """Reject families that reuse a prefix, rule ID, rule name or placeholder."""
    seen: dict[str, set[str]] = {"prefix": set(), "rule ID": set(), "rule name": set(), "placeholder": set()}
    for family in families:
        names_of_rules = [r.name for r in family.rules.values()]
        twice = sorted({n for n in names_of_rules if names_of_rules.count(n) > 1})
        if twice:
            raise TypeError(f"{family.__name__} repeats rule name {', '.join(twice)}")
        claimed = {
            "prefix": {family.prefix},
            "rule ID": set(family.checks),
            "rule name": set(names_of_rules),
            "placeholder": set(family.placeholders),
        }
        for kind, names in claimed.items():
            reused = sorted(seen[kind] & names)
            if reused:
                raise TypeError(f"{family.__name__} reuses {kind} {', '.join(reused)}")
            seen[kind] |= names


def build_families(families: Sequence[type[RuleFamily]], rules: Mapping[str, Rule]) -> list[RuleFamily]:
    """Instantiate the families in the order given, with their rule settings."""
    disabled = disabled_rules(rules)
    built = [family.create(disabled, rules) for family in families]
    for family in built:
        if family.enabled & disabled:
            raise TypeError(f"{type(family).__name__} ignores disabled rules; call super().__init__(disabled)")
    return built
