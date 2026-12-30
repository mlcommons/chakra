"""Use case lookup by name and by path."""

from pathlib import Path

import pytest
from chakra.src.linter import cli, linter_config
from chakra.src.linter.linter_config import resolve_use_case
from chakra.src.linter.rule_config import RuleConfigError
from families import node, write_trace

ARGS = ["--cli-color", "never"]


@pytest.mark.parametrize("reference", ["Replay", "REPLAY", "./replay"])
def test_a_shipped_use_case_is_found_by_its_exact_name_only(reference, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuleConfigError):
        resolve_use_case(reference)


def test_a_relative_path_beats_the_shipped_folder(tmp_path, monkeypatch) -> None:
    (tmp_path / "cases").mkdir()
    (tmp_path / "cases" / "mine.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert resolve_use_case("./cases/mine.toml").name == "mine.toml"
    assert resolve_use_case("replay") == linter_config.USE_CASES_DIR / "replay.toml"


def test_a_case_insensitive_disk_does_not_open_a_shipped_file_for_another_spelling(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    shipped_dir = linter_config.USE_CASES_DIR
    original = Path.is_file

    def macos_is_file(self: Path) -> bool:
        """Answer as APFS does: file names match in any case."""
        if self.parent == shipped_dir:
            return any(p.name.lower() == self.name.lower() for p in shipped_dir.iterdir())
        return original(self)

    monkeypatch.setattr(Path, "is_file", macos_is_file)
    with pytest.raises(RuleConfigError):
        resolve_use_case("Replay")


@pytest.mark.parametrize("reference", ["Replay", "REPLAY"])
def test_a_respelled_shipped_name_exits_2(reference, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(path), "--use-case", reference, *ARGS]) == 2
    assert "unknown use case" in capsys.readouterr().err


def test_a_dot_slash_path_reaches_the_users_file_not_the_shipped_one(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    shipped = linter_config.USE_CASES_DIR / "replay.toml"
    (tmp_path / "replay").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
    path = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(path), "--use-case", "./replay", *ARGS]) == 2
    assert "already used by a shipped use case" in capsys.readouterr().err


def test_a_use_case_file_cannot_replace_a_shipped_key_as_the_readme_says(tmp_path, capsys) -> None:
    copy = tmp_path / "replay.toml"
    copy.write_text((linter_config.USE_CASES_DIR / "replay.toml").read_text(encoding="utf-8"), encoding="utf-8")
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    assert cli.main([str(trace), "--use-case", str(copy), *ARGS]) == 2
    readme = (Path(linter_config.__file__).parent / "README.md").read_text(encoding="utf-8")
    assert "must differ from every shipped one" in readme
    assert "replaces a shipped one" not in readme
