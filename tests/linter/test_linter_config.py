"""The config file: use cases, per-use-case severity and the grading they drive."""

import subprocess
import sys
from pathlib import Path

import pytest
from chakra.src.linter import cli, linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import (
    USE_CASES_DIR,
    UseCase,
    load_use_case,
    load_use_cases,
    resolve_use_case,
    shipped_use_cases,
)
from chakra.src.linter.rule_config import RuleConfigError
from families import node, write_trace

HEAD = 'id = "SUI001"\nname = "Replay"\ndescription = "Replay text."\n'


def write(tmp_path: Path, text: str, name: str = "a") -> Path:
    """Write a use case file named `name`.toml and return its path."""
    path = tmp_path / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def load(tmp_path: Path, text: str, name: str = "a") -> dict[str, UseCase]:
    """Load one use case file as a dict keyed by its name."""
    return load_use_cases([write(tmp_path, text, name)], shipped_rules())


def test_shipped_file_lists_only_known_rules_once_per_use_case() -> None:
    for use_case in shipped_use_cases().values():
        assert not use_case.suitable & use_case.review, use_case.key
        assert (use_case.suitable | use_case.review) <= set(shipped_rules()), use_case.key


def test_impact_follows_section_and_severity() -> None:
    use_case = UseCase("c", "SUI009", "C", "text", frozenset({"DAG001"}), frozenset({"MET001"}))
    assert use_case.impact("DAG001", "error") == "NOT SUITABLE"
    assert use_case.impact("DAG001", "warning") == "REVIEW"
    assert use_case.impact("MET001", "error") == "REVIEW"
    assert use_case.impact("MET001", "warning") == "REVIEW"
    assert use_case.impact("COM001", "error") == "READY"  # unlisted rule is ignored


def test_severity_replaces_the_rule_severity_for_one_use_case() -> None:
    use_case = UseCase("c", "SUI009", "C", "t", frozenset({"TIM004"}), severity={"TIM004": "error"})
    assert use_case.impact("TIM004", "warning") == "NOT SUITABLE"
    softer = UseCase("c", "SUI009", "C", "t", frozenset({"DAG001"}), severity={"DAG001": "info"})
    assert softer.impact("DAG001", "error") == "READY"
    assert UseCase("c", "SUI009", "C", "t", frozenset({"DAG001"})).impact("DAG001", "info") == "READY"


def test_the_rules_table_is_settings_not_a_use_case_key(tmp_path) -> None:
    text = f"{HEAD}[rules.TIM004]\nseverity = 'error'\n"
    assert list(load(tmp_path, text)) == ["a"]


def test_a_use_case_severity_loads(tmp_path) -> None:
    text = f"{HEAD}[review]\nrules = ['TIM004']\n[severity]\nTIM004 = 'error'\n"
    assert load(tmp_path, text)["a"].severity == {"TIM004": "error"}


def test_a_use_case_severity_on_an_unlisted_rule_is_rejected(tmp_path) -> None:
    with pytest.raises(RuleConfigError, match="neither suitable nor review"):
        load(tmp_path, f"{HEAD}[severity]\nTIM004 = 'error'\n")


def test_a_use_case_severity_escalates_a_warning_end_to_end(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    base = f"{HEAD.replace('Replay', 'Analysis')}[review]\nrules = ['MET001']\n[severity]\nMET001 = 'warning'\n"
    plain = linter.lint_trace(path, use_cases=load(tmp_path, base, "analysis"))
    assert plain.status("analysis")[0] == "REVIEW"
    strict = base.replace("[review]", "[suitable]").replace("'warning'", "'error'")
    result = linter.lint_trace(path, use_cases=load(tmp_path, strict, "analysis"))
    assert result.status("analysis")[0] == "NOT SUITABLE"
    assert result.causes("analysis") == ["MET001"]


def test_a_use_case_severity_keeps_an_info_rule_in_play(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    text = f"{HEAD}[suitable]\nrules = ['MET013']\n[severity]\nMET013 = 'error'\n"
    result = linter.lint_trace(path, use_cases=load(tmp_path, text))
    assert result.status("a")[0] == "NOT SUITABLE"


def test_files_load_in_the_order_given(tmp_path) -> None:
    other = HEAD.replace("SUI001", "SUI002").replace("Replay", "Other")
    paths = [write(tmp_path, f"{HEAD}[suitable]\nrules = ['DAG001']\n", "b"), write(tmp_path, other, "a")]
    use_cases = load_use_cases(paths, shipped_rules())
    assert list(use_cases) == ["b", "a"]
    assert use_cases["b"].suitable == {"DAG001"} and use_cases["a"].review == frozenset()


@pytest.mark.parametrize(
    ("body", "text"),
    [
        ("", "id must be"),
        ("[r\n", "malformed"),
        (f"{HEAD}toaster = 1\n", "unknown key toaster"),
        (HEAD.replace("SUI001", "X1"), "bad ID"),
        ('id = "SUI001"\nname = "R"\n', "description must be"),
        (f"{HEAD}[suitable]\nrules = ['NOPE01']\n", "unknown rule ID NOPE01"),
        (f"{HEAD}[suitable]\nrules = ['DAG001', 'DAG001']\n", "listed twice"),
        (f"{HEAD}[suitable]\nrules = ['DAG001']\n[review]\nrules = ['DAG001']\n", "in both suitable and review"),
        (f"{HEAD}[suitable]\nrules = 'DAG001'\n", "list of rule IDs"),
        (f"{HEAD}[suitable]\nimpact = 1\n", "one key"),
        (f"{HEAD}[severity]\nNOPE01 = 'error'\n", "unknown rule ID NOPE01"),
        (f"{HEAD}[severity]\nDAG001 = 'loud'\n", "not in"),
        (f"{HEAD}[severity]\nDAG001 = 'fatal'\n", "not in"),
        (f"{HEAD}[severity]\nMET009 = 'info'\n", "required and cannot be re-graded"),
    ],
)
def test_a_bad_file_is_rejected(tmp_path, body, text) -> None:
    with pytest.raises(RuleConfigError, match=text):
        load(tmp_path, body)


def test_a_repeated_id_or_name_is_rejected(tmp_path) -> None:
    paths = [write(tmp_path, HEAD, "a"), write(tmp_path, HEAD.replace("Replay", "S"), "b")]
    with pytest.raises(RuleConfigError, match="id 'SUI001' is used twice"):
        load_use_cases(paths, shipped_rules())
    paths = [write(tmp_path, HEAD, "a"), write(tmp_path, HEAD.replace("SUI001", "SUI002"), "b")]
    with pytest.raises(RuleConfigError, match="name 'Replay' is used twice"):
        load_use_cases(paths, shipped_rules())


def test_a_missing_file_is_rejected(tmp_path) -> None:
    with pytest.raises(RuleConfigError, match="cannot read config file"):
        load_use_case(tmp_path / "absent.toml", shipped_rules())


def test_each_shipped_use_case_is_one_file_named_by_its_key() -> None:
    files = {p.stem for p in USE_CASES_DIR.glob("*.toml")}
    assert files == set(shipped_use_cases()) == {"replay", "simulator", "analysis"}
    assert [c.id for c in shipped_use_cases().values()] == ["SUI001", "SUI002", "SUI003"]


def test_a_use_case_resolves_by_shipped_name_or_by_path(tmp_path) -> None:
    assert resolve_use_case("replay") == USE_CASES_DIR / "replay.toml"
    custom = write(tmp_path, HEAD, "mine")
    assert resolve_use_case(str(custom)) == custom
    with pytest.raises(RuleConfigError, match="unknown use case 'nope'; shipped: analysis, replay, simulator"):
        resolve_use_case("nope")


def test_a_custom_file_changes_the_verdict(tmp_path) -> None:
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    assert linter.lint_trace(path).status("replay")[0] != "READY"
    result = linter.lint_trace(path, use_cases=load(tmp_path, HEAD, "replay"))
    assert list(result.use_cases) == ["replay"]
    assert result.status("replay") == ("READY", [])


def test_the_cli_gates_on_the_use_case_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    quiet = write(tmp_path, HEAD.replace("SUI001", "SUI900").replace("Replay", "Probe"), "quiet")
    assert cli.main([str(trace), "--use-case", str(quiet), "--cli-color", "never"]) == 0
    assert "SUI001" in capsys.readouterr().out


def test_the_cli_rejects_a_bad_use_case_file(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1)])
    assert cli.main([str(trace), "--use-case", str(write(tmp_path, "[r\n"))]) == 2
    assert "malformed" in capsys.readouterr().err


def test_a_rule_no_use_case_reads_can_only_stop_the_scan_or_inform() -> None:
    read = set()
    for use_case in shipped_use_cases().values():
        read |= use_case.suitable | use_case.review | set(use_case.severity)
    unread = {r.id: r.severity for rule_id, r in shipped_rules().items() if rule_id not in read}
    assert {s for s in unread.values()} <= {"fatal", "info", "pass"}, unread


def test_the_module_entry_point_lints_and_sets_the_exit_code(tmp_path) -> None:
    """`python -m chakra.src.linter.cli` runs main and exits 1 when not suitable."""
    trace = write_trace(tmp_path / "empty.et", [])
    argv = [sys.executable, "-m", "chakra.src.linter.cli", str(trace), "--use-case", "replay"]
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert "trace" in done.stdout
    assert done.returncode == 1
