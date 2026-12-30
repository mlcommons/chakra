"""Trace discovery: links, unreadable files, bad paths."""

import os
from pathlib import Path

import pytest
from chakra.src.linter import cli
from families import node, write_trace

ARGS = ["--cli-color", "never"]


def cut_trace(path: Path) -> Path:
    """Write a trace and cut its last bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_trace(path, [node(1, rf_id=1), node(2, rf_id=2)])
    path.write_bytes(path.read_bytes()[:-3])
    return path


@pytest.mark.parametrize("recursive", [False, True])
def test_a_trace_below_a_symlinked_folder_is_graded(tmp_path, recursive) -> None:
    (tmp_path / "in").mkdir()
    write_trace(tmp_path / "in" / "good.et", [node(1, rf_id=1)])
    cut_trace(tmp_path / "other" / "cut.et")
    (tmp_path / "in" / "link").symlink_to(tmp_path / "other", target_is_directory=True)
    argv = [str(tmp_path / "in"), "--use-case", "replay", "--cli-color", "never"]
    code = cli.main([*argv, "--recursive"] if recursive else argv)
    assert code == (1 if recursive else 2)


def test_a_symlink_loop_ends(tmp_path) -> None:
    write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    (tmp_path / "loop").symlink_to(tmp_path, target_is_directory=True)
    assert cli.collect_traces([tmp_path], recursive=True) == [tmp_path / "t.et"]


def test_a_folder_linked_twice_is_reported_under_the_first_name_in_order(tmp_path) -> None:
    (tmp_path / "real").mkdir()
    write_trace(tmp_path / "real" / "t.et", [node(1, rf_id=1)])
    (tmp_path / "blink").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "alink").symlink_to(tmp_path / "real", target_is_directory=True)
    assert cli.collect_traces([tmp_path], recursive=True) == [tmp_path / "alink" / "t.et"]


def test_a_dangling_link_in_a_scanned_folder_exits_2(tmp_path, capsys) -> None:
    write_trace(tmp_path / "good.et", [node(1, rf_id=1)])
    (tmp_path / "gone.et").symlink_to(tmp_path / "missing")
    assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2
    assert "gone.et" in capsys.readouterr().err


def test_a_fifo_named_et_exits_2_instead_of_hanging(tmp_path) -> None:
    os.mkfifo(tmp_path / "hang.et")
    assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_trace_exits_2(tmp_path) -> None:
    path = write_trace(tmp_path / "locked.et", [node(1, rf_id=1)])
    path.chmod(0)
    try:
        assert cli.main([str(tmp_path), "--use-case", "replay", *ARGS]) == 2
    finally:
        path.chmod(0o600)


def test_an_unreadable_trace_reports_its_open_failure_once(tmp_path, capsys) -> None:
    trace = write_trace(tmp_path / "t.et", [node(1, rf_id=1)])
    trace.chmod(0)
    if os.access(trace, os.R_OK):
        pytest.skip("the user can read a file with mode 0")
    cli.main([str(trace), "--use-case", "replay", "--cli-color", "never"])
    assert "Failed to open" not in capsys.readouterr().out


def test_an_empty_path_is_a_usage_error(tmp_path, monkeypatch, capsys) -> None:
    write_trace(tmp_path / "good.et", [node(1, rf_id=1)])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["", "--use-case", "simulator", *ARGS])
    assert exit_info.value.code == 2
    assert "empty path" in capsys.readouterr().err
