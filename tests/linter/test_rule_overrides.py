"""`--set` and the config file change rule fields for one run."""

import pytest
from chakra.src.linter import cli, grading, linter
from chakra.src.linter.catalog import shipped_rules
from chakra.src.linter.linter_config import load_rule_settings
from chakra.src.linter.rule_config import RuleConfigError, apply_overrides
from families import node, write_trace

HEAD = 'id = "SUI900"\nname = "Probe"\ndescription = "Probe text."\n'


def test_each_field_can_be_set() -> None:
    rules = apply_overrides(
        shipped_rules(),
        [
            "STO007.severity=info",
            "STO007.enabled=false",
            "STO007.message=zero bytes",
            "OPS001.exempt=a*, b*",
        ],
    )
    rule = rules["STO007"]
    assert (rule.severity, rule.enabled, rule.message) == ("info", False, "zero bytes")
    assert rules["OPS001"].exempt == ["a*", "b*"]


def test_shipped_rules_stay_unchanged() -> None:
    apply_overrides(shipped_rules(), ["STO007.severity=info"])
    assert shipped_rules()["STO007"].severity != "info"


def test_selector_accepts_id_name_and_prefix() -> None:
    by_name = apply_overrides(shipped_rules(), ["dag-cycle.severity=info"])
    assert by_name["DAG005"].severity == "info" and by_name["DAG001"].severity != "info"
    by_prefix = apply_overrides(shipped_rules(), ["DAG.severity=info"])
    assert {r.severity for r in by_prefix.values() if r.id.startswith("DAG")} == {"info"}


@pytest.mark.parametrize(
    ("setting", "text"),
    [
        ("STO007", "expected SELECTOR.field=value"),
        ("STO007.severity", "expected SELECTOR.field=value"),
        ("STO999.severity=info", "unknown rule ID"),
        ("STO007.color=red", "unknown field"),
        ("STO007.severity=loud", "not in"),
        ("STO007.enabled=maybe", "true or false"),
        ("STO007.message=bad {bogus}", "bogus"),
        ("STO007.use case_impact.replay=READY", "unknown field"),
        ("STO007.exempt=a", "no exempt list"),
        ("MET009.enabled=false", "required"),
        ("MET010.severity=info", "required"),
    ],
)
def test_unsupported_settings_are_config_errors(setting, text) -> None:
    with pytest.raises(RuleConfigError, match=text) as caught:
        apply_overrides(shipped_rules(), [setting])
    assert repr(setting) in str(caught.value)


def test_config_file_rule_tables_become_settings(tmp_path) -> None:
    path = tmp_path / "linter.toml"
    path.write_text(
        '[rules.STO007]\nseverity = "info"\n[rules.DAG005]\nenabled = false\n[rules.OPS001]\nexempt = ["a*", "b*"]\n'
    )
    assert load_rule_settings(path) == ["STO007.severity=info", "DAG005.enabled=false", "OPS001.exempt=a*,b*"]


def test_config_file_without_rule_tables_has_no_settings(tmp_path) -> None:
    path = tmp_path / "linter.toml"
    path.write_text("")
    assert load_rule_settings(path) == []


@pytest.mark.parametrize("body", ["rules = 1\n", "[rules]\nSTO007 = 'info'\n"])
def test_a_malformed_rules_table_is_a_config_error(tmp_path, body) -> None:
    path = tmp_path / "linter.toml"
    path.write_text(body)
    with pytest.raises(RuleConfigError, match="one table per rule"):
        load_rule_settings(path)


def test_missing_config_file_is_a_config_error(tmp_path) -> None:
    with pytest.raises(RuleConfigError, match="cannot read config file"):
        load_rule_settings(tmp_path / "none.toml")


def test_config_file_settings_apply_and_command_line_wins(tmp_path, capsys) -> None:
    path = tmp_path / "linter.toml"
    path.write_text(HEAD + '[rules.STO007]\nseverity = "info"\n[rules.DAG005]\nenabled = false\n')
    assert cli.main(["--list-rules", "--use-case", str(path)]) == 0
    lines = {ln.split()[0]: ln.split() for ln in capsys.readouterr().out.splitlines() if ln.startswith("  ")}
    assert lines["STO007"][2] == "info" and lines["DAG005"][3] == "disabled"
    argv = ["--list-rules", "--use-case", str(path), "--set", "STO007.severity=error"]
    assert cli.main(argv) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("  STO007"))
    assert line.split()[2] == "error"


def test_a_required_rule_in_the_config_file_stops_the_run(tmp_path, capsys) -> None:
    path = tmp_path / "linter.toml"
    path.write_text(HEAD + "[rules.MET009]\nenabled = false\n")
    assert cli.main(["--list-rules", "--use-case", str(path)]) == 2
    assert "required" in capsys.readouterr().err


def test_unsupported_setting_stops_the_run_before_any_scan(capsys) -> None:
    argv = ["--list-rules", "--set", "STO007.severity=loud", "--set", "DAG005.enabled=false"]
    assert cli.main(argv) == 2
    captured = capsys.readouterr()
    assert "STO007.severity=loud" in captured.err and captured.out == ""


def test_a_misspelled_tightening_setting_fails_closed(tmp_path, capsys) -> None:
    path = tmp_path / "strict.toml"
    path.write_text(HEAD + '[rules.DAG006]\nseverity = "eror"\n')
    assert cli.main([str(tmp_path), "--use-case", str(path)]) == 2
    assert "DAG006.severity=eror" in capsys.readouterr().err


def test_log_level_controls_what_is_shown(capsys) -> None:
    quiet = ["--list-rules", "--set", "STO007.severity=info", "--log-level", "error"]
    assert cli.main(quiet) == 0
    assert capsys.readouterr().err == ""
    verbose = ["--list-rules", "--set", "STO007.severity=info", "--log-level", "INFO"]
    assert cli.main(verbose) == 0
    assert "INFO: applied setting 'STO007.severity=info'" in capsys.readouterr().err


def test_unknown_log_level_is_a_usage_error(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--list-rules", "--log-level", "chatty"])
    assert exc.value.code == 2


def test_severity_override_reaches_the_grade(tmp_path) -> None:
    """A scan grades with the effective severity, not the shipped one."""
    path = write_trace(tmp_path / "t.et", [node(i) for i in (1, 2, 3)])
    shipped = linter.lint_trace(path)
    use_cases = shipped.use_cases
    rule = next(
        g.rule
        for g in shipped.gaps
        if g.severity == "error" and use_cases["replay"].impact(g.rule, "error") == "NOT SUITABLE"
    )
    softened = linter.lint_trace(path, rules=apply_overrides(shipped_rules(), [f"{rule}.severity=warning"]))
    gap = next(g for g in softened.gaps if g.rule == rule)
    assert (gap.severity, softened.impact_of("replay", gap)) == ("warning", "REVIEW")
    muted = linter.lint_trace(path, rules=apply_overrides(shipped_rules(), [f"{rule}.severity=info"]))
    assert rule not in {g.rule for g in muted.gaps}
    assert rule in {n.rule for n in muted.notes}
    assert shipped.status("replay")[0] != grading.READY
