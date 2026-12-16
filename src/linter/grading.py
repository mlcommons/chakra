"""
Grading of a trace per use case; policy comes from the config file.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from chakra.schema.protobuf.et_def_pb2 import NodeType

from .linter_config import UseCase, shipped_use_cases
from .messages import Message, sample_text
from .origin import TraceOrigin
from .rule_config import (
    FATAL,  # noqa: F401  (names are re-exported)
    NOT_SUITABLE,
    PASSED,
    READY,
    REVIEW,
    Rule,
    lowers_impact,
)
from .rule_family import GradedHit, Hit, RuleFamily

if TYPE_CHECKING:
    from .index_builder import TraceIndex

# Impact value to rank; the worst impact across findings wins
SEVERITY = {READY: 0, REVIEW: 1, NOT_SUITABLE: 2}

# --- Findings and issues -------------------------------------------------


@dataclass
class Finding:
    """One graded hit with its worded message; the policy sorts it later."""

    rule: str
    severity: str
    message: str
    ids: list[int] = field(default_factory=list)  # sample node IDs
    node_type: int | None = None  # node type the finding concerns, if any
    count: int | None = None  # items the finding covers, if it counts any

    @property
    def label(self) -> Message:
        """Return the message, led by the node type the finding concerns."""
        if self.node_type is None:
            return self.message if isinstance(self.message, Message) else Message(self.message)
        text = f"{self.type_name(self.node_type)}: {self.message}"
        return Message(text, self.count, getattr(self.message, "noun", ("node", "nodes")))

    def text(self) -> str:
        """Return the labeled message with its node count and sample node IDs."""
        return sample_text(self.label, self.ids)

    @staticmethod
    def type_name(node_type: int) -> str:
        """Name a node type, tolerating values missing from the schema."""
        try:
            return NodeType.Name(node_type)
        except ValueError:
            return f"UNKNOWN({node_type})"

    @classmethod
    def of(cls, hit: GradedHit, message: Message) -> "Finding":
        """Turn a graded hit and its rendered message into a finding."""
        return cls(hit.rule, hit.severity, message, hit.ids, hit.node_type, message.total)


# --- Trace result --------------------------------------------------------


@dataclass
class TraceResult:
    """Outcome of linting one trace."""

    problems: list[Message] = field(default_factory=list)
    values: dict[str, object] = field(default_factory=dict)  # trace-wide placeholders
    total: int = 0
    elapsed: float = 0.0
    type_counts: Counter = field(default_factory=Counter)
    gaps: list[Finding] = field(default_factory=list)
    notes: list[Finding] = field(default_factory=list)  # informational only
    origin: TraceOrigin = TraceOrigin.SYNTHETIC  # how the trace was produced
    fatal_rule: str = ""  # rule that stopped the scan, if any
    findings: list[Finding] = field(default_factory=list)  # shown hits
    use_cases: dict[str, UseCase] = field(default_factory=shipped_use_cases)

    def impact_of(self, use_case: str, gap: Finding) -> str:
        """Return the impact a gap sets for a use case, per the config file."""
        return self.use_cases[use_case].impact(gap.rule, gap.severity)

    def status(self, use_case: str) -> tuple[str, list[str]]:
        """Return a use case's impact and the reasons for it."""
        hits = []
        # A fatal finding stops the scan and rules out every use case
        if self.problems:
            hits.append((NOT_SUITABLE, self.problems[0]))
        hits += [(i, g.text()) for g in self.gaps if (i := self.impact_of(use_case, g)) != READY]
        if not hits:
            return READY, []
        worst = max((impact for impact, _ in hits), key=SEVERITY.__getitem__)
        return worst, [reason for impact, reason in hits if impact == worst]

    def causes(self, use_case: str) -> list[str]:
        """Return the distinct rule IDs that set a use case's impact."""
        impact = self.status(use_case)[0]
        if impact == READY:
            return []
        rules = []
        # A fatal finding sets NOT SUITABLE, so it causes only that impact
        if impact == NOT_SUITABLE and self.problems:
            rules.append(self.fatal_rule)
        rules += [g.rule for g in self.gaps if self.impact_of(use_case, g) == impact]
        return list(dict.fromkeys(rules))


# --- Grading -------------------------------------------------------------


@dataclass
class Graded:
    """What the hits of one trace become: shown findings, notes and gaps."""

    findings: list[Finding] = field(default_factory=list)
    notes: list[Finding] = field(default_factory=list)
    gaps: list[Finding] = field(default_factory=list)


def assign_severity(hits: Sequence[Hit], rules: Mapping[str, Rule]) -> list[GradedHit]:
    """Give each hit the severity of its rule in the effective settings."""
    return [GradedHit.of(hit, rules[hit.rule].severity) for hit in hits]


def run_checks(families: Sequence[RuleFamily], index: "TraceIndex", rules: Mapping[str, Rule]) -> list[GradedHit]:
    """
    Run every family's checks and give each hit its severity.

    Gate families run first; a fatal hit from one stops the scan, so only
    the gate hits return and the other families never run.
    """
    gate = assign_severity([h for f in families if f.gate for h in f.finish(index)], rules)
    if any(h.severity == FATAL for h in gate):
        return gate
    return gate + assign_severity([h for f in families if not f.gate for h in f.finish(index)], rules)


def grade(
    hits: Sequence[GradedHit],
    rules: Mapping[str, Rule],
    use_cases: Mapping[str, UseCase],
    say: Callable[[GradedHit], Message],
) -> Graded:
    """
    Sort graded hits into findings, notes and gaps; `say` words each hit.

    A use case may grade a rule above its global severity, so its hits
    stay gaps even when the global severity is info or pass.
    """
    regraded = {rule_id for use_case in use_cases.values() for rule_id in use_case.severity}
    # Catalog order: the order of `rules`; a rule outside it goes last
    position = {rule_id: i for i, rule_id in enumerate(rules)}
    graded = Graded()
    for hit in sorted(hits, key=lambda h: position.get(h.rule, len(position))):
        finding = Finding.of(hit, say(hit))
        # A re-graded rule shows even at pass, as it may fail the gate
        if hit.severity != PASSED or hit.rule in regraded:
            graded.findings.append(finding)
        if not lowers_impact(hit.severity):
            # Info and pass lower no use case impact; they only inform
            graded.notes.append(finding)
        if rules[hit.rule].is_gap() or hit.rule in regraded:
            graded.gaps.append(finding)
    return graded


def gate_exit_code(results: Sequence[TraceResult], use_case: str) -> int:
    """Return 1 when any trace is NOT SUITABLE for the use case, else 0."""
    return int(any(r.status(use_case)[0] == NOT_SUITABLE for r in results))
