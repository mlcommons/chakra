"""Depth limits and quoting in the I/O text parser."""

from chakra.src.linter import io_fields
from chakra.src.linter.io_fields import parse_io


def test_deeply_nested_io_text_is_malformed_on_every_python() -> None:
    assert parse_io("[" * 5000 + "]" * 5000) is None
    assert parse_io("[[1, 2], [3]]") == [[1, 2], [3]]


def test_quoted_brackets_do_not_count_as_nesting() -> None:
    assert parse_io('["' + "(" * 101 + '"]') == ["(" * 101]
    assert parse_io("['" + "\\'" + "(" * 101 + "']") is not None


def test_deep_io_text_never_reaches_the_parsers(monkeypatch) -> None:
    """Python 3.11 parses depth 101 alike, so only this guard catches a revert in CI."""

    def parsed(*_args):
        raise AssertionError("deep text reached a parser")

    monkeypatch.setattr(io_fields.json, "loads", parsed)
    monkeypatch.setattr(io_fields, "literal_list", parsed)
    assert parse_io("[" * 101 + "]" * 101) is None
