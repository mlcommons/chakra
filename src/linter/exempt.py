"""
Name matching for annotations that need no schema.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

import fnmatch
import re
from collections.abc import Callable, Sequence


def exempt_matcher(patterns: Sequence[str]) -> Callable[[str], bool]:
    """Return a test for names that match any shell-style pattern."""
    if not patterns:
        return lambda name: False
    regex = re.compile("|".join(fnmatch.translate(p) for p in patterns))
    return lambda name: regex.match(name) is not None
