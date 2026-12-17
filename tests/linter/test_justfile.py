"""The justfile recipes keep the caller's folder."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

JUSTFILE = Path(__file__).resolve().parents[2] / "justfile"


@pytest.mark.skipif(shutil.which("just") is None, reason="just is not installed")
def test_the_linter_recipe_runs_in_the_callers_folder() -> None:
    dump = subprocess.run(
        ["just", "--justfile", str(JUSTFILE), "--dump", "--dump-format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "no-cd" in json.loads(dump.stdout)["recipes"]["linter"]["attributes"]
