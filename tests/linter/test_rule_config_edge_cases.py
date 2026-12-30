"""Rule override and default severity edge cases."""

import pytest
from chakra.src.linter import rule_config
from chakra.src.linter.catalog import shipped_rules


def test_kineto_no_stream_is_a_warning_by_default() -> None:
    assert shipped_rules()["KIN001"].severity == "warning"


def test_set_cannot_make_a_rule_fatal() -> None:
    with pytest.raises(rule_config.RuleConfigError):
        rule_config.apply_overrides(shipped_rules(), ["OPS001.severity=fatal"])


def test_an_emptied_exempt_list_can_be_set_again() -> None:
    rules = rule_config.apply_overrides(shipped_rules(), ["OPS001.exempt=", "OPS001.exempt=X*"])
    assert rules["OPS001"].exempt == ["X*"]
