"""Fixtures shared by the linter tests."""

import logging

import pytest


class Collect(logging.Handler):
    """Keep the text of each record the linter logs."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.texts: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.texts.append(record.getMessage())


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "allow_unfilled: the test renders a message with a missing value")


@pytest.fixture(autouse=True)
def every_placeholder_is_filled(request: pytest.FixtureRequest):
    """Fail a test when a rendered message has a field that no check supplied."""
    log = logging.getLogger("chakra_linter")
    handler = Collect()
    log.addHandler(handler)
    yield
    log.removeHandler(handler)
    if request.node.get_closest_marker("allow_unfilled"):
        return
    unfilled = [t for t in handler.texts if "message has no value" in t]
    assert not unfilled, unfilled
