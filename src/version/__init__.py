"""The version of the installed mlc-chakra package: `from chakra.version import __version__`."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mlc-chakra")
except PackageNotFoundError:
    __version__ = "0+unknown"
