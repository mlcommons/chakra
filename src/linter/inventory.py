"""
Listings for --list-rules and --list-use-cases.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from .catalog import FAMILIES, shipped_rules
from .linter_config import UseCase
from .reports.common import FINDING_STYLE, paint, plural
from .rule_config import Rule, changed_fields


def rule_inventory(rules: dict[str, Rule]) -> str:
    """List each rule under its family with its effective settings."""
    shipped = shipped_rules()
    width = max(len(rule_id) for rule_id in rules)
    name_width = max(len(rule.name) for rule in rules.values())
    severity_width = max(len(rule.severity) for rule in rules.values())
    # Families in report order; rules no family declares fall under "Other"
    groups = [(f.__name__.removesuffix("Rules"), f.__doc__ or "", set(f.rules)) for f in FAMILIES]
    claimed = set().union(*(ids for _, _, ids in groups))
    groups.append(("Other", "", set(rules) - claimed))
    blocks = []
    for title, doc, ids in groups:
        members = [rule_id for rule_id in rules if rule_id in ids]
        if not members:
            continue
        head = f"{title}: {doc.strip()}" if doc.strip() else title
        lines = [f"{head} ({plural(len(members), 'rule')})"]
        for rule_id in members:
            rule = rules[rule_id]
            state = "enabled" if rule.enabled else "disabled"
            line = f"  {rule_id:<{width}}  {rule.name:<{name_width}}  {rule.severity:<{severity_width}}  {state}"
            changed = changed_fields(rule, shipped[rule_id]) if rule_id in shipped else []
            lines.append(f"{line}  (set: {', '.join(changed)})" if changed else line)
        blocks.append("\n".join(lines))
    off = sum(not rule.enabled for rule in rules.values())
    blocks.append(f"{plural(len(rules), 'rule')}, {off} disabled")
    return "\n\n".join(blocks)


def use_case_inventory(use_cases: dict[str, UseCase], color: bool = False) -> str:
    """List each use case: summary, rules it reads, severity overrides."""
    blocks = []
    for case in use_cases.values():
        first = case.description.strip().splitlines()[0]
        # Drop the "Suitability (key) for Name:" lead-in when present
        summary = first.split(": ", 1)[-1]
        summary = summary[:1].upper() + summary[1:]
        head = f"{paint(case.id, '2', color)}  {paint(case.name, '1;4', color)}"
        lines = [head, f"  {summary}"]
        for label, rules, style in (("Suitable", case.suitable, "31"), ("Review", case.review, "33")):
            ids = " ".join(sorted(rules)) or "none"
            lines.append(f"  {paint(f'{label} ({len(rules)}):', style, color)} {ids}")
        overrides = " ".join(
            paint(f"{k}={v}", FINDING_STYLE.get(v, "2"), color) for k, v in sorted(case.severity.items())
        )
        lines.append(f"  {paint('Severity overrides:', '36', color)} {overrides or 'none'}")
        blocks.append("\n".join(lines))
    blocks.append(paint(plural(len(use_cases), "use case"), "2", color))
    return "\n\n".join(blocks)
