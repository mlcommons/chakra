"""The scaffold writes a rule that compiles and stays red until it is filled in."""

import ast
import inspect
import textwrap
from pathlib import Path

import pytest
from chakra.src.linter import new_rule
from chakra.src.linter.catalog import FAMILIES
from chakra.src.linter.dag_rules import DagRules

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


@pytest.fixture
def checkout(tmp_path, monkeypatch) -> Path:
    """Point the scaffold at a copy of one family module and one use case file."""
    family = tmp_path / "dag_rules.py"
    family.write_text(Path(inspect.getfile(DagRules)).read_text(encoding="utf-8"), encoding="utf-8")
    cases = tmp_path / "use_cases"
    cases.mkdir()
    (cases / "replay.toml").write_text(TOML, encoding="utf-8")
    monkeypatch.setattr(new_rule.inspect, "getfile", lambda _family: str(family))
    monkeypatch.setattr(new_rule, "USE_CASES_DIR", cases)
    return tmp_path


def test_a_run_adds_the_stub_and_lists_it_for_review(checkout, capsys) -> None:
    assert new_rule.main(["DAG", "dag-new-check", "COMP_NODE"]) == 0
    new_id = f"DAG{len(DagRules.rules) + 1:03d}"
    assert f"{new_id} = defect(" in (checkout / "dag_rules.py").read_text(encoding="utf-8")
    assert f'"{new_id}", # warning: dag-new-check' in (checkout / "use_cases" / "replay.toml").read_text(
        encoding="utf-8"
    )
    assert new_id in capsys.readouterr().out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["ZZZ", "zzz-x", "COMP_NODE"], "no family has the prefix"),
        (["DAG", "Not_Kebab", "COMP_NODE"], "not a new kebab-case rule name"),
        (["DAG", next(iter(DagRules.rules.values())).name, "COMP_NODE"], "not a new kebab-case rule name"),
        (["DAG", "dag-new-check", "NOT_A_NODE"], "is not a node type"),
        (["COM", "comm-storage-check", "STORAGE_NODE"], "add STORAGE_NODE to its node_types"),
    ],
)
def test_bad_arguments_are_rejected_and_nothing_is_written(checkout, capsys, args, message) -> None:
    before = {p: p.read_text(encoding="utf-8") for p in checkout.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as stop:
        new_rule.main(args)
    assert stop.value.code == 2
    assert message in capsys.readouterr().err
    assert before == {p: p.read_text(encoding="utf-8") for p in checkout.rglob("*") if p.is_file()}


def test_an_installed_package_is_refused(checkout, monkeypatch, capsys) -> None:
    monkeypatch.setattr(new_rule, "__file__", str(checkout / "a" / "b" / "new_rule.py"))
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-new-check", "COMP_NODE"])
    assert "source checkout" in capsys.readouterr().err


def test_a_failed_write_restores_every_file(checkout, monkeypatch, capsys) -> None:
    before = {p: p.read_text(encoding="utf-8") for p in checkout.rglob("*") if p.is_file()}
    real = Path.write_text
    seen: list[Path] = []

    def fail_on_second(self, *args, **kwargs):
        seen.append(self)
        if len(seen) == 2 and self.suffix == ".toml":
            raise OSError(5, "disk full", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_second)
    with pytest.raises(SystemExit):
        new_rule.main(["DAG", "dag-new-check", "COMP_NODE"])
    monkeypatch.undo()
    assert "no file was changed" in capsys.readouterr().err
    assert before == {p: p.read_text(encoding="utf-8") for p in checkout.rglob("*") if p.is_file()}
