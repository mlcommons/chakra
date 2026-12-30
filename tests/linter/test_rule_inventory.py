"""The shipped rule catalog matches the code and the CLI."""

import ast
from pathlib import Path

import pytest
from chakra.src.linter import catalog, cli, grading, linter, messages, reports, rule_config

ROOT = Path(__file__).resolve().parents[2] / "src" / "linter"


@pytest.fixture(scope="module")
def shipped_rules() -> dict[str, linter.Rule]:
    return catalog.shipped_rules()


def test_rule_catalog_matches_code(shipped_rules) -> None:
    """Every rule ID that code names literally is in the catalog."""
    tree = ast.parse(Path(linter.__file__).read_text())
    named = {
        arg.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "render"
        for arg in node.args[1:2]
        if isinstance(arg, ast.Constant)
    }
    assert named <= set(shipped_rules)


def test_list_rules_shows_state(shipped_rules, capsys) -> None:
    argv = ["--list-rules", "--set", "DAG005.enabled=false"]
    assert cli.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    rows = [ln for ln in lines if ln.startswith("  ")]
    assert len(rows) == len(shipped_rules)
    states = {ln.split()[0]: ln.split()[3] for ln in rows}
    assert states["DAG005"] == "disabled"
    assert states["MET009"] == "enabled"
    assert lines[-1] == f"{len(shipped_rules)} rules, 1 disabled"


def test_list_rules_groups_rules_by_family(capsys) -> None:
    assert cli.main(["--list-rules"]) == 0
    blocks = capsys.readouterr().out.split("\n\n")
    heads = [b.splitlines()[0] for b in blocks[:-1]]
    assert heads[0].startswith("Metadata:") and heads[1].startswith("Dag:")
    assert len(heads) == len(catalog.FAMILIES)
    dag = next(b for b in blocks if b.startswith("Dag:")).splitlines()
    assert dag[0].endswith(f"({len(catalog.FAMILIES[1].rules)} rules)") and dag[1].split()[0] == "DAG001"


def test_list_rules_shows_effective_settings_and_marks_overrides(capsys) -> None:
    argv = ["--list-rules", "--set", "STO007.severity=info", "--set", "DAG005.enabled=false"]
    assert cli.main(argv) == 0
    lines = {ln.split()[0]: ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("  ")}
    assert lines["STO007"].split()[2] == "info" and lines["STO007"].endswith("(set: severity)")
    assert lines["DAG005"].split()[3] == "disabled" and lines["DAG005"].endswith("(set: enabled)")
    assert "(set:" not in lines["STO006"]


def test_list_use_cases_shows_each_case(capsys) -> None:
    assert cli.main(["--list-use-cases"]) == 0
    out = capsys.readouterr().out
    assert "SUI001  Replay" in out
    assert "Suitable (" in out and "Review (" in out
    assert out.rstrip().endswith("3 use cases")


def test_paths_required_without_list_rules() -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


def test_report_links_every_rule_to_a_description(shipped_rules) -> None:
    """Rule IDs in both report formats link to a heading in the Rules list."""
    trace = ROOT / "missing.et"
    result = grading.TraceResult()
    result.problems = ["cannot decode"]
    result.fatal_rule = "MET009"
    for as_html in (False, True):
        text = reports.markdown.render_report([(trace, result)], shipped_rules, as_html=as_html)
        assert "#### MET009" in text
        assert "#### SUI001" in text
        assert "(#met009)" in text or 'href="#met009"' in text
    # The toc extension lowercases heading ids, so the link target must be lowercase
    page = reports.REPORT_FORMATS["html"]([(trace, result)], shipped_rules)
    assert 'id="met009"' in page
    assert 'href="#met009"' in page


def test_set_accepts_name_and_prefix(shipped_rules) -> None:
    by_name = rule_config.disabled_rules(rule_config.apply_overrides(shipped_rules, ["dag-cycle.enabled=false"]))
    assert by_name == {"DAG005"}
    by_prefix = rule_config.disabled_rules(rule_config.apply_overrides(shipped_rules, ["DAG.enabled=false"]))
    assert by_prefix == set(catalog.FAMILIES[1].rules)


def test_rule_ids_and_names_are_unique(shipped_rules) -> None:
    names = [rule.name for rule in shipped_rules.values()]
    assert len(names) == len(set(names))


@pytest.mark.allow_unfilled
def test_any_schema_placeholder_renders_in_any_message() -> None:
    """Placeholders a check omits take trace-wide values, else `n/a`."""
    names = sorted(rule_config.COMMON_PLACEHOLDERS | {n: "" for f in catalog.FAMILIES for n in f.placeholders})
    template = " ".join(f"{{{name}}}" for name in names)
    text = messages.render({"DAG001": template}, "DAG001", facts={}, count=2)
    assert "n/a" in text and "{" not in text


def test_unknown_placeholder_is_a_config_error() -> None:
    with pytest.raises(rule_config.RuleConfigError, match=r"rule DAG001.*\{bogus\}"):
        rule_config.check_template("DAG001", "bad {bogus}", frozenset(rule_config.COMMON_PLACEHOLDERS))


def test_every_rule_has_an_owner(shipped_rules) -> None:
    """Each rule of the catalog belongs to one family."""
    owned = {rule for family in catalog.FAMILIES for rule in family.checks}
    assert owned == set(shipped_rules)


def test_every_rules_module_registers_a_family() -> None:
    """A *_rules.py module that registers nothing never runs in a scan."""
    modules = {f.__module__.rpartition(".")[2] for f in catalog.FAMILIES}
    files = {p.stem for p in Path(linter.__file__).parent.glob("*_rules.py")}
    assert files == modules


def test_integrity_leads_the_report() -> None:
    """Report order is the catalog order: metadata and integrity first."""
    assert catalog.FAMILIES[0].__name__ == "MetadataRules"


def test_gate_family_is_metadata_and_runs_first() -> None:
    """Only the integrity family gates the scan, and it leads the report."""
    gates = [f for f in catalog.FAMILIES if f.gate]
    assert [f.__name__ for f in gates] == ["MetadataRules"]
    assert gates[0] is catalog.FAMILIES[0]


def test_driver_has_no_family_type_lookup() -> None:
    """The scan loops over families uniformly, with no isinstance lookup."""
    assert "isinstance" not in (ROOT / "linter.py").read_text()


def test_policy_code_hardcodes_no_rule_id() -> None:
    """Rule policy lives in the `@rule` decorators, not in driver modules."""
    import re

    literal = re.compile(r"""["'](?:MET|DAG|KIN|COM|STO|OPS|ATT)\d{3}["']""")
    drivers = [ROOT / name for name in ("linter.py", "cli.py", "rule_config.py", "messages.py")]
    for path in [*drivers, *(ROOT / "reports").glob("*.py")]:
        assert not literal.search(path.read_text()), path.name


def test_noun_is_declared_by_the_rule(shipped_rules) -> None:
    """A rule that counts something other than nodes names it in `@rule`."""
    rules = shipped_rules
    assert rules["DAG002"].noun == ("dependency", "dependencies")
    assert rules["COM009"].noun == ("collective", "collectives")
    others = {r.noun for r in rules.values() if r.id not in ("DAG002", "COM009")}
    assert others == {("node", "nodes")}
