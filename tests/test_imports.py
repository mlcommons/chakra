"""Import checks for Goal 3 (#240): any import order works, and a bare `import et_def_pb2` does not."""

import importlib.util
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ORDERS = ("sorted", "reversed", "shuffled-1", "shuffled-2")


def _chakra_modules() -> list[str]:
    """Return the dotted name of every module that the wheel ships (src/<package>/*.py and schema/protobuf/*.py)."""
    # Ask git. A folder walk also finds ignored files that an old build left behind, such as *_pb2_grpc.py.
    listed = subprocess.run(
        ["git", "ls-files", "src/*.py", "schema/protobuf/*.py"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    modules = []
    for name in sorted(listed):
        for folder, package in (("src", "chakra.src"), ("schema/protobuf", "chakra.schema.protobuf")):
            if name.startswith(f"{folder}/") and not name.endswith("__init__.py"):
                modules.append(".".join([package, *Path(name).relative_to(folder).with_suffix("").parts]))
    # chakra.src.capture needs torch, the optional ``capture`` extra. Leave it out when torch is missing.
    if importlib.util.find_spec("torch") is None:
        modules = [m for m in modules if not m.startswith("chakra.src.capture.")]
    return modules


def _in_order(order: str) -> list[str]:
    modules = _chakra_modules()
    if order == "reversed":
        return modules[::-1]
    if order.startswith("shuffled-"):
        random.Random(int(order.split("-")[1])).shuffle(modules)
    return modules


def _run_in_fresh_interpreter(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    # -I ignores the working folder and the PYTHON* variables. Only the installed package can answer the import.
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=cwd)


def test_the_module_list_finds_the_known_modules() -> None:
    # Without this check, a wrong folder gives an empty list, and the order tests below pass without importing anything.
    modules = _chakra_modules()
    assert "chakra.src.trace_link.trace_linker" in modules
    assert "chakra.src.third_party.utils.protolib" in modules
    assert "chakra.schema.protobuf.et_def_pb2" in modules


@pytest.mark.parametrize("order", ORDERS)
def test_every_module_imports_in_a_fresh_interpreter(order: str, tmp_path: Path) -> None:
    code = "import importlib\n" + "".join(f"importlib.import_module({name!r})\n" for name in _in_order(order))
    result = _run_in_fresh_interpreter(code, tmp_path)
    assert result.returncode == 0, f"order {order}:\n{result.stderr}"


@pytest.mark.parametrize("bare", ["et_def_pb2", "storage_pb2"])
@pytest.mark.parametrize(
    "first", ["import chakra", "import chakra.schema.protobuf", "import chakra.schema.protobuf.et_def_pb2"]
)
def test_a_bare_import_of_a_generated_module_fails(first: str, bare: str, tmp_path: Path) -> None:
    result = _run_in_fresh_interpreter(f"{first}\nimport {bare}\n", tmp_path)
    assert result.returncode != 0
    # The message names the bare module. A failure of the first import would name `chakra` instead.
    assert f"No module named '{bare}'" in result.stderr
