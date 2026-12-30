"""The linter grades real converter output, not only traces built by the tests."""

import tarfile
from pathlib import Path

import pytest
from chakra.src.linter import cli

REFERENCES = Path(__file__).parents[1] / "data" / "reference_outputs.tar.gz"
LINKED = "reference_outputs/simple_onerank/linked.0.et"


@pytest.fixture(scope="module")
def linked_trace(tmp_path_factory) -> Path:
    """Extract the converter's output for a linked host and device trace."""
    out = tmp_path_factory.mktemp("reference")
    with tarfile.open(REFERENCES) as archive:
        member = archive.getmember(LINKED)
        member.name = "linked.et"
        archive.extract(member, out, filter="data")
    return out / "linked.et"


@pytest.mark.parametrize("use_case", ["replay", "simulator", "analysis"])
def test_a_linked_converter_trace_is_ready_for_every_use_case(linked_trace, use_case) -> None:
    assert cli.main([str(linked_trace), "--use-case", use_case, "--cli-color", "never"]) == 0
