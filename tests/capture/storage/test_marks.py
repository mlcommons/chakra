# Copyright (c) 2026 Keysight Technologies, Inc.

"""Tests for chakra.src.capture.storage.marks."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from chakra.src.capture.storage import marks


@pytest.fixture(autouse=True)
def _restore_listeners():
    saved = marks._listeners
    yield
    marks._listeners = saved


class Recorder(marks.Listener):
    def __init__(self, log=None, tag="r"):
        self.log = [] if log is None else log
        self.tag = tag

    def on_enter(self, kind, ident, fields):
        self.log.append((self.tag, "enter", kind, ident, fields))

    def on_exit(self, kind, ident, fields):
        self.log.append((self.tag, "exit", kind, ident, fields))

    def on_scope(self, kind, fields):
        self.log.append((self.tag, "scope", kind, fields))


def _send_all():
    marks.enter("op", 1, a=1)
    marks.exit("op", 1, a=1)
    marks.scope("rank", rank=3)


def test_marks_without_listener_do_nothing():
    marks._listeners = ()
    _send_all()


def test_listener_receives_marks_in_call_order():
    rec = Recorder()
    marks._listeners = ()
    marks.subscribe(rec)
    _send_all()
    assert rec.log == [
        ("r", "enter", "op", 1, {"a": 1}),
        ("r", "exit", "op", 1, {"a": 1}),
        ("r", "scope", "rank", {"rank": 3}),
    ]


def test_two_listeners_unsubscribe_and_duplicates():
    marks._listeners = ()
    log: list = []
    a, b = Recorder(log, "a"), Recorder(log, "b")
    marks.subscribe(a)
    marks.subscribe(b)
    marks.subscribe(a)  # duplicate: no second delivery
    marks.enter("op", 7)
    assert [e[0] for e in log] == ["a", "b"]
    log.clear()
    marks.unsubscribe(a)
    marks.enter("op", 8)
    assert [e[0] for e in log] == ["b"]
    marks.unsubscribe(a)  # not subscribed: no error
    marks.unsubscribe(object())


def test_listener_exception_reaches_the_caller():
    class Boom(marks.Listener):
        def on_enter(self, kind, ident, fields):
            raise RuntimeError("boom")

    marks._listeners = ()
    marks.subscribe(Boom())
    before = marks._listeners
    with pytest.raises(RuntimeError, match="boom"):
        marks.enter("op", 1)
    assert marks._listeners is before


_PACKAGE_DIR = Path(__file__).resolve().parents[3] / "src" / "capture" / "storage"
_PUBLIC_MODULES = sorted(p.stem for p in _PACKAGE_DIR.glob("*.py"))


def _imported_roots(tree):
    """Yield (root module name or None, level, node) for every import in the tree, also inside functions."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], 0, node
        elif isinstance(node, ast.ImportFrom):
            yield (node.module or "").split(".")[0] or None, node.level, node


def _dynamic_import_roots(tree):
    """Yield the top-level name of each string passed to ``import_module(...)`` or ``__import__(...)``."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        first = node.args[0]
        if name in ("import_module", "__import__") and isinstance(first, ast.Constant) and isinstance(first.value, str):
            yield first.value.split(".")[0]


def test_public_modules_are_found():
    assert len(_PUBLIC_MODULES) == 17


@pytest.mark.parametrize("name", _PUBLIC_MODULES)
def test_public_modules_import_only_stdlib_torch_and_their_own_package(name):
    tree = ast.parse((_PACKAGE_DIR / f"{name}.py").read_text())
    for root, level, node in _imported_roots(tree):
        if level:
            # Its own package, through a relative import of the same level only.
            assert level == 1, ast.dump(node)
        else:
            # Only the storage pass also imports the generated protobuf schema of this repository.
            schema = (
                name == "storage_pass"
                and isinstance(node, ast.ImportFrom)
                and (node.module or "").startswith("chakra.schema.protobuf.")
            )
            assert root in sys.stdlib_module_names or root == "torch" or schema, ast.dump(node)
    for root in _dynamic_import_roots(tree):
        assert root in sys.stdlib_module_names or root == "torch", root


def test_dynamic_import_check_finds_a_foreign_module():
    tree = ast.parse("import importlib\nimportlib.import_module('numpy.linalg')\n__import__('os')\n")
    assert list(_dynamic_import_roots(tree)) == ["numpy", "os"]


def test_base_listener_methods_do_nothing():
    marks._listeners = ()
    marks.subscribe(marks.Listener())
    _send_all()
