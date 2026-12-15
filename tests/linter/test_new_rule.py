"""The scaffold writes a rule that compiles and stays red until it is filled in."""

import ast
import textwrap

import pytest
from chakra.src.linter import new_rule
from chakra.src.linter.catalog import FAMILIES

SOURCE = textwrap.dedent(
    '''
    from chakra.schema.protobuf.et_def_pb2 import STORAGE_NODE

    from .rule_family import Hit, RuleFamily, rule


    class Mine(RuleFamily):
        """One family."""

        prefix = "MIN"


    LATER = 1
    '''
)


def scaffolded(source: str = SOURCE) -> str:
    return new_rule.scaffold(source, "Mine", "MIN002", "min-unnamed", "COMP_NODE", "warning")


def test_the_stub_lands_inside_the_class_and_the_module_still_parses() -> None:
    tree = ast.parse(scaffolded())
    family = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    assigned = [t.id for n in family.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    assert assigned == ["prefix", "MIN002"]
    module_level = [t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)]
    assert module_level == ["LATER"]


def test_the_stub_imports_what_it_uses_once() -> None:
    out = scaffolded()
    assert "import Hit, RuleFamily, defect, rule" in out
    assert "from .rule_config import WARNING" in out
    assert "import COMP_NODE, Node" in out or "import STORAGE_NODE" in out
    assert scaffolded(out.replace("MIN002", "MIN003")).count("import") == out.count("import")


def test_the_stub_carries_todo_markers() -> None:
    assert scaffolded().count("TODO") == 4


def test_the_next_id_follows_the_highest_one() -> None:
    family = next(f for f in FAMILIES if f.prefix == "STO")
    assert new_rule.next_rule_id(family) == f"STO{len(family.rules) + 1:03d}"


def test_an_unknown_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="not found"):
        new_rule.scaffold(SOURCE, "Other", "MIN002", "min-x", "COMP_NODE", "warning")


TOML = textwrap.dedent(
    """
    [review]
    rules = [
        "DAG001", # error: x
        "STO001", # error: y
        "MET001", # warning: z
    ]
    """
)


def test_the_rule_joins_the_review_list_beside_its_prefix() -> None:
    lines = new_rule.list_for_review(TOML, "DAG002", "dag-x", "warning").split("\n")
    new = '    "DAG002", # warning: dag-x'
    assert lines.count(new) == 1
    assert lines[lines.index('    "DAG001", # error: x') + 1] == new


def test_a_rule_with_a_new_prefix_joins_the_end_of_the_review_list() -> None:
    lines = new_rule.list_for_review(TOML, "COM001", "com-x", "warning").split("\n")
    assert lines[lines.index('    "MET001", # warning: z') + 1] == '    "COM001", # warning: com-x'
