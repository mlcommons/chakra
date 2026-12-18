"""The new-rule scaffold output and its all-or-nothing writes."""

import ast
from pathlib import Path

import pytest
from chakra.src.linter import (
    new_rule,
    rule_config,
)
from chakra.src.linter.rule_config import SEVERITIES

SOURCE = """
from .rule_family import Hit, RuleFamily, rule


class Mine(RuleFamily):
    prefix = "MIN"
"""


@pytest.mark.parametrize("severity", [s for s in SEVERITIES if s != "fatal"])
def test_the_scaffold_imports_only_constants_that_exist(severity) -> None:
    source = new_rule.scaffold(SOURCE, "Mine", "MIN002", "min-x", "COMP_NODE", severity)
    tree = ast.parse(source)
    names = [
        a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "rule_config" for a in n.names
    ]
    assert names
    assert all(hasattr(rule_config, name) for name in names)


def test_a_failed_scaffold_leaves_every_file_unchanged(tmp_path, monkeypatch) -> None:
    before = {p: p.read_bytes() for p in new_rule.USE_CASES_DIR.glob("*.toml")}

    def broken(*_args):
        raise ValueError("no [review] table")

    monkeypatch.setattr(new_rule, "list_for_review", broken)
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-test-only-name", "COMP_NODE"])
    assert before == {p: p.read_bytes() for p in new_rule.USE_CASES_DIR.glob("*.toml")}


def test_a_read_only_use_case_file_leaves_every_file_unchanged(monkeypatch) -> None:
    files = [Path(new_rule.__file__).with_name("dag_rules.py"), *new_rule.USE_CASES_DIR.glob("*.toml")]
    before = {p: p.read_bytes() for p in files}
    last = files[-1]
    real = Path.write_text

    def deny(self, *args, **kwargs):
        if self == last:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", deny)
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-test-only-name", "COMP_NODE"])
    monkeypatch.undo()
    assert before == {p: p.read_bytes() for p in files}
