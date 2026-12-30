"""
Rule message rendering: templates, placeholders and trace-wide values.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import re
import string
from collections.abc import Mapping

from .rule_config import LOG, Rule, RuleConfigError

# Message template per rule ID
Messages = dict[str, str]


def rule_messages(rules: Mapping[str, Rule]) -> Messages:
    """Return the template per rule."""
    return {rule_id: rule.message for rule_id, rule in rules.items()}


class Message(str):
    """Rule text that remembers how many items it covers."""

    total: int | None
    noun: tuple[str, str]

    def __new__(
        cls,
        text: str,
        total: int | None = None,
        noun: tuple[str, str] = ("node", "nodes"),
    ) -> "Message":
        message = super().__new__(cls, text)
        message.total, message.noun = total, noun
        return message


def sample_text(message: str, ids: list[int] | None) -> str:
    """Append the count and sample node IDs, as (17 nodes; samples 9, 41, 65)."""
    count = getattr(message, "total", None)
    ids = ids or []
    parts = []
    # Skip a count that the message already states
    if count and not re.search(rf"(?<![\d,])(?<!\d\.){count:,}(?![\d,]|\.\d)", message):
        parts.append(f"{count:,} {getattr(message, 'noun', ('node', 'nodes'))[count != 1]}")
    if ids:
        parts.append(f"sample{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))}")
    return f"{message} ({'; '.join(parts)})" if parts else str(message)


# Control characters of a trace value could drive the terminal
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
PATH_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f]")

# Stand-in for a placeholder that a finding cannot fill
NOT_AVAILABLE = "n/a"


def encodable(text: str) -> str:
    """Escape the characters UTF-8 cannot encode, such as the surrogates of a file name with a stray byte."""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def path_text(path: object) -> str:
    """Format a file path for one console line; every control character, newlines too, becomes ?."""
    return encodable(PATH_CONTROL_CHARS.sub("?", str(path)))


def placeholder_text(value: object) -> str:
    """Format one placeholder value; integers get thousands separators."""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return CONTROL_CHARS.sub("?", str(value))


def render(
    messages: Messages,
    rule_id: str,
    *,
    facts: Mapping[str, object],
    noun: tuple[str, str] = ("node", "nodes"),
    **values: object,
) -> Message:
    """
    Fill a rule's message template; keep the count and its `noun` for the CLI suffix.

    A field takes the finding's own value, else the trace-wide `facts` that
    the families supply, else `n/a`. A template field that neither fills is
    logged, because the check should have given it.
    """
    used = {name for _, name, _, _ in string.Formatter().parse(messages[rule_id]) if name}
    merged = {name: NOT_AVAILABLE for name in used} | {**facts, **values}
    unfilled = sorted(used - facts.keys() - values.keys())
    if unfilled:
        LOG.warning("rule %s message has no value for %s", rule_id, ", ".join(unfilled))
    text = {key: placeholder_text(value) for key, value in merged.items()}
    count = values.get("count")
    try:
        body = messages[rule_id].format(**text)
    except KeyError as exc:
        raise RuleConfigError(f"rule {rule_id} message uses unknown placeholder {{{exc.args[0]}}}") from exc
    return Message(
        body,
        count if isinstance(count, int) and not isinstance(count, bool) else None,
        noun,
    )
