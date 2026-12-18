"""
Linter configuration file: use cases and rule settings, applied to findings.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

from .rule_config import (
    ERROR,
    FATAL,
    NOT_SUITABLE,
    READY,
    REVIEW,
    SEVERITIES,
    Rule,
    RuleConfigError,
    lowers_impact,
)

# Folder of the shipped use cases, one TOML file each; --use-case names one
USE_CASES_DIR = Path(__file__).with_name("use_cases")

# Use case ID: SUI and three digits, such as SUI001
USE_CASE_ID = re.compile(r"SUI[0-9]{3}")

# Table of rule settings for runs of the use case; read by load_rule_settings
RULES_KEY = "rules"

# Keys a use case file may hold
USE_CASE_KEYS = frozenset({"id", "name", "description", "suitable", "review", "severity", RULES_KEY})

# Severities a use case may assign; fatal is reserved for the scan itself
USE_CASE_SEVERITIES = tuple(s for s in SEVERITIES if s != FATAL)


@dataclass(frozen=True)
class UseCase:
    """One use case of a trace: its text and the rules it reads."""

    key: str  # file name without .toml, such as replay
    id: str
    name: str
    description: str
    suitable: frozenset[str] = frozenset()  # error: NOT SUITABLE; warning: REVIEW
    review: frozenset[str] = frozenset()  # error or warning: REVIEW
    severity: Mapping[str, str] = field(default_factory=dict)  # rule ID: severity here

    def impact(self, rule_id: str, severity: str) -> str:
        """Return the impact a finding of `rule_id` at `severity` sets."""
        severity = self.severity.get(rule_id, severity)
        # Info and pass are not gaps, so they never lower a verdict
        if not lowers_impact(severity):
            return READY
        if rule_id in self.suitable:
            return NOT_SUITABLE if severity in (ERROR, FATAL) else REVIEW
        if rule_id in self.review:
            return REVIEW
        return READY


def without_regrades(use_case: UseCase, rule_ids: Iterable[str]) -> UseCase:
    """Return the use case without its severity re-grades of the given rules."""
    dropped = set(rule_ids)
    kept = {rule_id: level for rule_id, level in use_case.severity.items() if rule_id not in dropped}
    return replace(use_case, severity=kept)


def read_rule_list(where: str, table: object, rules: Mapping[str, Rule]) -> list[str]:
    """Return the rule IDs of one section; reject a bad shape, ID or repeat."""
    if not isinstance(table, dict) or set(table) - {"rules"}:
        raise RuleConfigError(f"{where}: expected a table with one key, rules")
    listed = table.get("rules", [])
    if not isinstance(listed, list) or not all(isinstance(r, str) for r in listed):
        raise RuleConfigError(f"{where}.rules: expected a list of rule IDs")
    unknown = [r for r in listed if r not in rules]
    if unknown:
        raise RuleConfigError(f"{where}.rules: unknown rule ID {unknown[0]}")
    repeated = [r for r in dict.fromkeys(listed) if listed.count(r) > 1]
    if repeated:
        raise RuleConfigError(f"{where}.rules: rule {repeated[0]} is listed twice")
    return listed


def read_severities(where: str, table: object, rules: Mapping[str, Rule]) -> dict[str, str]:
    """Return the rule ID to severity map of one use case; reject a bad entry."""
    if not isinstance(table, dict):
        raise RuleConfigError(f"{where}: expected a table of rule ID = severity")
    for rule_id, severity in table.items():
        if rule_id not in rules:
            raise RuleConfigError(f"{where}: unknown rule ID {rule_id}")
        if rules[rule_id].required:
            raise RuleConfigError(f"{where}: rule {rule_id} is required and cannot be re-graded")
        if severity not in USE_CASE_SEVERITIES:
            raise RuleConfigError(f"{where}.{rule_id}: {severity!r} not in {', '.join(USE_CASE_SEVERITIES)}")
    return dict(table)


def read_use_case(key: str, table: object, rules: Mapping[str, Rule]) -> UseCase:
    """Build one use case from its table; reject a malformed entry."""
    if not isinstance(table, dict):
        raise RuleConfigError(f"use case {key}: expected a table")
    extra = sorted(set(table) - USE_CASE_KEYS)
    if extra:
        raise RuleConfigError(f"use case {key}: unknown key {extra[0]}")
    for text in ("id", "name", "description"):
        if not isinstance(table.get(text), str) or not table[text].strip():
            raise RuleConfigError(f"use case {key}: {text} must be a non-empty string")
    if not USE_CASE_ID.fullmatch(table["id"]):
        raise RuleConfigError(f"use case {key}: bad ID {table['id']!r}; expected SUI and three digits")
    suitable = read_rule_list(f"use case {key}.suitable", table.get("suitable", {}), rules)
    review = read_rule_list(f"use case {key}.review", table.get("review", {}), rules)
    both = sorted(set(suitable) & set(review))
    if both:
        raise RuleConfigError(f"use case {key}: rule {both[0]} is in both suitable and review")
    severity = read_severities(f"use case {key}.severity", table.get("severity", {}), rules)
    unread = [r for r in severity if r not in suitable and r not in review]
    if unread:
        raise RuleConfigError(f"use case {key}.severity: rule {unread[0]} is in neither suitable nor review")
    return UseCase(
        key,
        table["id"],
        table["name"],
        table["description"].strip(),
        frozenset(suitable),
        frozenset(review),
        severity,
    )


def read_config(path: Path) -> dict[str, object]:
    """Read the TOML file into a table; reject an unreadable or malformed file."""
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except OSError as exc:
        raise RuleConfigError(f"cannot read config file {path}: {exc}") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise RuleConfigError(f"config file {path} is malformed: {exc}") from exc


def load_use_case(path: Path, rules: Mapping[str, Rule]) -> UseCase:
    """Read one use case file; its key is the file name without .toml."""
    return read_use_case(path.stem, read_config(path), rules)


def load_use_cases(paths: Sequence[Path], rules: Mapping[str, Rule]) -> dict[str, UseCase]:
    """Read the use case files in the order given; reject a repeated ID or name."""
    use_cases = {path.stem: load_use_case(path, rules) for path in paths}
    if not use_cases:
        raise RuleConfigError("no use case file given")
    for field_name in ("id", "name"):
        values = [getattr(c, field_name) for c in use_cases.values()]
        repeated = [v for v in dict.fromkeys(values) if values.count(v) > 1]
        if repeated:
            raise RuleConfigError(f"use cases: {field_name} {repeated[0]!r} is used twice")
    return use_cases


def resolve_use_case(reference: str) -> Path:
    """Return the file of a shipped use case name, or the file the path names."""
    # The name must match a shipped stem exactly, as a case-insensitive disk
    # would open replay.toml for Replay; a path never names a shipped file
    shipped = {p.stem: p for p in USE_CASES_DIR.glob("*.toml")}
    if reference in shipped:
        return shipped[reference]
    if Path(reference).is_file():
        return Path(reference)
    names = ", ".join(sorted(shipped))
    raise RuleConfigError(f"unknown use case {reference!r}; shipped: {names}; or give the path of a .toml file")


def setting_text(value: object) -> str:
    """Spell a TOML value as the text that a --set setting holds."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return ",".join(map(str, value))
    return str(value)


def load_rule_settings(path: Path) -> list[str]:
    """
    Read the [rules.<selector>] tables as `SELECTOR.field=value` settings.

    The text form lets `apply_overrides` validate them like --set entries.
    """
    table = read_config(path).get(RULES_KEY, {})
    if not isinstance(table, dict) or not all(isinstance(t, dict) for t in table.values()):
        raise RuleConfigError(f"{RULES_KEY}: expected one table per rule, such as [{RULES_KEY}.TIM004]")
    return [
        f"{selector}.{key}={setting_text(value)}" for selector, fields in table.items() for key, value in fields.items()
    ]


@cache
def shipped_use_cases() -> dict[str, UseCase]:
    """Return the use cases of the shipped file, built once."""
    from .catalog import shipped_rules

    paths = sorted(USE_CASES_DIR.glob("*.toml"))
    by_id = {path: str(read_config(path).get("id", "")) for path in paths}
    return load_use_cases(sorted(paths, key=by_id.__getitem__), shipped_rules())
