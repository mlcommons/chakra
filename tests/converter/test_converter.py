import logging
import sys
from pathlib import Path

import pytest
from chakra.src.converter import converter


def test_main_without_subcommand_exits_with_code_2(monkeypatch: pytest.MonkeyPatch) -> None:
    # Like the other tools, running with no arguments is a usage error,
    # not a successful run that only prints help
    monkeypatch.setattr(sys, "argv", ["chakra_converter"])
    with pytest.raises(SystemExit) as excinfo:
        converter.main()
    assert excinfo.value.code == 2


def test_setup_logging_adds_one_stream_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    handlers = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: handlers.extend(kwargs["handlers"]))
    try:
        converter.setup_logging(str(tmp_path / "debug.log"))
        stream_handlers = [
            handler
            for handler in handlers
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler)
        ]
        assert len(stream_handlers) == 1
        assert stream_handlers[0].level == logging.INFO
    finally:
        for handler in handlers:
            handler.close()
