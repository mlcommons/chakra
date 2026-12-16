"""
Parsing and counting of the I/O fields (values, shapes, types) of a node.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import ast
import json
from functools import lru_cache


@lru_cache(maxsize=65536)
def literal_list(text: str) -> list | None:
    """Parse a Python literal list; None when it is not one."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, list) else None


# Deepest bracket nesting of a field; the parser's own limit varies by Python
MAX_IO_DEPTH = 100


def nesting_depth(text: str) -> int:
    """Return the deepest bracket nesting of the text; quoted text is skipped."""
    depth = deepest = 0
    quote = ""
    escaped = False
    for char in text:
        if quote:
            # A backslash escapes the next character, so an escaped quote stays inside
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
        elif char in "'\"":
            quote = char
        elif char in "[{(":
            depth += 1
            deepest = max(deepest, depth)
        elif char in "]})":
            depth -= 1
    return deepest


def parse_io(text: str) -> list | None:
    """Parse one I/O field; an empty string is an empty list, else None."""
    if not text:
        return []
    # The same field must grade alike on every Python version
    if nesting_depth(text) > MAX_IO_DEPTH:
        return None
    # Fields are Python literals; the C JSON parser is 3x faster when it fits
    try:
        value = json.loads(text.replace("'", '"'))
    except (ValueError, RecursionError):
        # Slow path: embedded quotes break the JSON swap; cache repeats only
        return literal_list(text)
    return value if isinstance(value, list) else None


def no_io(text: str) -> bool:
    """Tell whether an I/O field records nothing: empty, or the text of an empty list."""
    return text.strip() in ("", "[]")


def io_length(text: str) -> int | None:
    """Count the items of one I/O field; None when it is not a list."""
    items = parse_io(text)
    return None if items is None else len(items)


# Fields repeat across nodes (about 60% of values in sample traces); cache counts
cached_io_length = lru_cache(maxsize=65536)(io_length)


def io_counts(info) -> int | None:
    """Return the I/O item count; None when a field fails or counts differ."""
    counts = cached_io_length(info.values), cached_io_length(info.shapes), cached_io_length(info.types)
    if None in counts:
        return None
    return counts[0] if counts[0] == counts[1] == counts[2] else None
