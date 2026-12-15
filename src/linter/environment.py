"""
Versions of the installed packages, for messages and reports.

Copyright (C) Keysight Technologies, Inc - All Rights Reserved.
"""

from functools import cache
from importlib.metadata import PackageNotFoundError, version


def package_version(name: str) -> str:
    """Return an installed package version, or 'not installed'."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


@cache
def chakra_version() -> str:
    """Return the Chakra version; PyPI says mlc-chakra, source says chakra."""
    found = (package_version(name) for name in ("mlc-chakra", "chakra"))
    return next((v for v in found if v != "not installed"), "not installed")
