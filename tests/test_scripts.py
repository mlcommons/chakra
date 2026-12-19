"""Behaviour tests for the shell scripts in scripts/.

Each script runs with fake programs (docker, act, uv, gh, uname, pgrep) first on PATH. A fake program writes its
arguments to a log, so a test can check what the script did, in what order, without Docker or network.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _clean_env() -> dict[str, str]:
    """Return the environment without the git settings of the caller. A git hook sets GIT_INDEX_FILE, for example."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update({"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"})
    return env


def _run(
    script: str,
    args: list[str],
    tmp_path: Path,
    stubs: dict[str, str] | None = None,
    env: dict[str, str] | None = None,
    cwd: Path = ROOT,
    only_tools: tuple[str, ...] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run a script with fake programs first on PATH. Return the result and the log of the fake-program calls.

    With only_tools, PATH holds nothing but the fake programs and these real programs.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    for tool in only_tools or ():
        (bin_dir / tool).symlink_to(shutil.which(tool) or tool)
    log = tmp_path / "calls.log"
    log.touch()
    for name, body in (stubs or {}).items():
        stub = bin_dir / name
        stub.write_text(f'#!/usr/bin/env bash\necho "{name} $*" >> "$STUB_LOG"\n{body}\n')
        stub.chmod(0o755)
    path = str(bin_dir) if only_tools is not None else f"{bin_dir}{os.pathsep}{os.environ['PATH']}"
    run_env = {**_clean_env(), "PATH": path, "STUB_LOG": str(log)}
    run_env.pop("DOCKER_HOST", None)
    run_env.update(env or {})
    result = subprocess.run(
        [str(SCRIPTS / script), *args], capture_output=True, text=True, env=run_env, cwd=cwd, check=False
    )
    return result, log.read_text().splitlines()


def test_every_script_is_an_executable_bash_script() -> None:
    scripts = sorted(SCRIPTS.glob("*.sh"))
    assert scripts
    for script in scripts:
        text = script.read_text()
        assert text.startswith("#!/usr/bin/env bash\n"), f"{script.name}: no bash shebang"
        assert "set -euo pipefail" in text, f"{script.name}: no strict mode"
        assert os.access(script, os.X_OK), f"{script.name}: not executable"


UV_STUB = """case "$*" in
    *"${STUB_FAIL_ON:-NEVER_MATCHES}"*) exit 1 ;;
    *protobuf_floor.py*) echo 6.31.1 ;;
esac"""


def test_proto_smoke_imports_with_the_newest_and_then_the_lowest_protobuf(tmp_path: Path) -> None:
    result, calls = _run("proto_smoke.sh", [], tmp_path, {"uv": UV_STUB})
    assert result.returncode == 0, result.stderr
    assert len(calls) == 3
    assert calls[0].startswith("uv run python -c import chakra.schema.protobuf.et_def_pb2")
    assert calls[1] == "uv run python scripts/protobuf_floor.py"
    assert calls[2].startswith("uv run --with protobuf==6.31.1 python -c import chakra.schema.protobuf.et_def_pb2")


def test_proto_smoke_fails_when_the_import_with_the_lowest_protobuf_fails(tmp_path: Path) -> None:
    result, _ = _run("proto_smoke.sh", [], tmp_path, {"uv": UV_STUB}, {"STUB_FAIL_ON": "--with"})
    assert result.returncode != 0


def test_proto_smoke_stops_at_the_first_failing_import(tmp_path: Path) -> None:
    result, calls = _run("proto_smoke.sh", [], tmp_path, {"uv": UV_STUB}, {"STUB_FAIL_ON": "import chakra"})
    assert result.returncode != 0
    assert len(calls) == 1


def _protobuf_floor() -> Callable[[list[str]], str]:
    spec = importlib.util.spec_from_file_location("protobuf_floor", SCRIPTS / "protobuf_floor.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.protobuf_floor


def test_protobuf_floor_reads_the_lower_bound_in_any_order() -> None:
    floor = _protobuf_floor()
    assert floor(["graphviz", "protobuf<8,>=6.31.1"]) == "6.31.1"
    assert floor(["protobuf>=6.31.1,<8", "pydot"]) == "6.31.1"


@pytest.mark.parametrize(
    "requirements",
    [["protobuf<8,>=6.31"], ["protobuf<8"], ["protobuf>=6.31.1.post1"], ["protobuf-stubs>=1.0.0"], []],
)
def test_protobuf_floor_rejects_a_missing_or_short_lower_bound(requirements: list[str]) -> None:
    with pytest.raises(ValueError, match="protobuf"):
        _protobuf_floor()(requirements)


def _git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=_clean_env())

    git("init", "-q")
    (repo / ".gitignore").write_text("ignored.py\n")
    for name in ("tracked.py", "gone.py", "with space.py", "-x.py", "other.txt"):
        (repo / name).write_text("x\n")
    git("add", "-A")  # the index is enough: `git ls-files --cached` reads it
    (repo / "gone.py").unlink()
    (repo / "new.py").write_text("x\n")
    (repo / "ignored.py").write_text("x\n")
    (repo / "somedir").mkdir()
    (repo / "link.py").symlink_to("somedir")  # a link to a directory is not a file to check
    return repo


def test_run_on_git_files_passes_tracked_and_new_files_only(tmp_path: Path) -> None:
    # New file: yes (CI checks it too). Ignored file: no. Deleted file: no. A link to a directory: no.
    # A name with a space stays one argument. The ./ in front keeps the name -x.py from looking like an option.
    repo = _git_repo(tmp_path)
    result, _ = _run("run_on_git_files.sh", ["*.py", "--", "printf", "%s\\n"], tmp_path, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert set(result.stdout.splitlines()) == {"./tracked.py", "./new.py", "./with space.py", "./-x.py"}


def test_git_helpers_ignore_the_git_settings_of_the_caller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A git hook sets GIT_INDEX_FILE, and a global config can force commit signing. Neither may reach these tests.
    outer_index = tmp_path / "outer-index"
    config = tmp_path / "gitconfig"
    config.write_text("[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = false\n")
    monkeypatch.setenv("GIT_INDEX_FILE", str(outer_index))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    repo = _git_repo(tmp_path)
    result, _ = _run("run_on_git_files.sh", ["*.py", "--", "true"], tmp_path, cwd=repo)
    assert result.returncode == 0, result.stderr
    assert not outer_index.exists()


def test_run_on_git_files_stops_when_no_file_matches(tmp_path: Path) -> None:
    result, _ = _run("run_on_git_files.sh", ["*.rs", "--", "true"], tmp_path, cwd=_git_repo(tmp_path))
    assert result.returncode != 0
    assert "no files" in result.stderr


def test_run_on_git_files_returns_the_exit_code_of_the_command(tmp_path: Path) -> None:
    result, _ = _run("run_on_git_files.sh", ["*.py", "--", "false"], tmp_path, cwd=_git_repo(tmp_path))
    assert result.returncode != 0


@pytest.mark.parametrize("args", [[], ["*.py"], ["--", "true"], ["*.py", "--"]])
def test_run_on_git_files_needs_patterns_and_a_command(tmp_path: Path, args: list[str]) -> None:
    result, _ = _run("run_on_git_files.sh", args, tmp_path, cwd=tmp_path)
    assert result.returncode == 2
    assert "usage" in result.stderr


# Slow: builds the package. It needs uv and a network. Run it with CHAKRA_TEST_SLOW=1 (`just test-slow`).
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CHAKRA_TEST_SLOW") != "1" or shutil.which("uv") is None,
    reason="set CHAKRA_TEST_SLOW=1 and install uv to run",
)
def test_wheel_check_catches_a_file_that_is_missing_from_the_wheel(tmp_path: Path) -> None:
    # `uv sync` installs the project in editable mode, and an editable install finds a file that the wheel does not
    # hold. Here the .proto files are left out of the package data and of MANIFEST.in, which also adds files to the
    # wheel (include-package-data). Only a check of the built wheel sees it.
    copy = _copy_checkout(tmp_path / "copy")
    pyproject = copy / "pyproject.toml"
    package_data = '"chakra.schema.protobuf" = ["et_def.proto", "storage.proto", "et_def_pb2.pyi", "storage_pb2.pyi"]'
    assert package_data in pyproject.read_text()
    without_protos = '"chakra.schema.protobuf" = ["et_def_pb2.pyi", "storage_pb2.pyi"]'
    pyproject.write_text(pyproject.read_text().replace(package_data, without_protos))
    manifest = copy / "MANIFEST.in"
    manifest.write_text(manifest.read_text() + "global-exclude *.proto\n")
    result = subprocess.run(
        [str(copy / "scripts" / "wheel_check.sh")], capture_output=True, text=True, check=False, env=_clean_env()
    )
    assert result.returncode != 0
    assert "et_def.proto" in result.stdout + result.stderr
    # The wheel is built from a clean copy, as in CI. A stale build/ folder cannot leak in, and the repo stays clean.
    assert not (copy / "build").exists()


# Slow: builds the package. It needs uv and a network. Run it with CHAKRA_TEST_SLOW=1 (`just test-slow`).
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CHAKRA_TEST_SLOW") != "1" or shutil.which("uv") is None,
    reason="set CHAKRA_TEST_SLOW=1 and install uv to run",
)
def test_wheel_check_catches_a_wheel_without_the_linter_use_case_files(tmp_path: Path) -> None:
    # The use case files are package data. Without them the wheel lists no use case, and an editable install hides it.
    copy = _copy_checkout(tmp_path / "copy")
    pyproject = copy / "pyproject.toml"
    package_data = '"chakra.src.linter" = ["use_cases/*.toml"]'
    assert package_data in pyproject.read_text()
    pyproject.write_text(pyproject.read_text().replace(package_data, '"chakra.src.linter" = []'))
    manifest = copy / "MANIFEST.in"
    manifest.write_text(manifest.read_text() + "global-exclude *.toml\n")
    result = subprocess.run(
        [str(copy / "scripts" / "wheel_check.sh")], capture_output=True, text=True, check=False, env=_clean_env()
    )
    assert result.returncode != 0
    assert "use case" in result.stdout + result.stderr


# Slow: builds the package. It needs uv and a network. Run it with CHAKRA_TEST_SLOW=1 (`just test-slow`).
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CHAKRA_TEST_SLOW") != "1" or shutil.which("uv") is None,
    reason="set CHAKRA_TEST_SLOW=1 and install uv to run",
)
def test_wheel_check_catches_a_version_that_does_not_come_from_the_tag(tmp_path: Path) -> None:
    # The first build compares the wheel with what setuptools-scm says, so a misread tag passes there. Here git
    # describe looks only for release-* tags. Only the build at the tag v1.2.3 sees the wrong version.
    copy = _copy_checkout(tmp_path / "copy")
    pyproject = copy / "pyproject.toml"
    assert "[tool.setuptools_scm]\n" in pyproject.read_text()
    describe = "[tool.setuptools_scm.scm.git]\ndescribe_command = \"git describe --tags --long --match 'release-*'\"\n"
    pyproject.write_text(pyproject.read_text() + "\n" + describe)  # at the end: keys that the table gets later stay put
    result = subprocess.run(
        [str(copy / "scripts" / "wheel_check.sh")], capture_output=True, text=True, check=False, env=_clean_env()
    )
    assert result.returncode != 0
    assert "mlc_chakra-1.2.3-py3-none-any.whl" in result.stderr


def _copy_checkout(copy: Path) -> Path:
    """Copy the files that git tracks or could add into a new git repository. Never write into the repository."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        env=_clean_env(),
    ).stdout
    for name in filter(None, listed.decode().split("\0")):
        if (ROOT / name).is_file():
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, copy / name)
    subprocess.run(["git", "init", "-q"], cwd=copy, check=True, env=_clean_env())
    subprocess.run(["git", "add", "-A"], cwd=copy, check=True, env=_clean_env())
    return copy


# Slow: builds the package. It needs uv and a network.
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("CHAKRA_TEST_SLOW") != "1" or shutil.which("uv") is None,
    reason="set CHAKRA_TEST_SLOW=1 and install uv to run",
)
def test_the_sdist_and_the_wheels_hold_no_file_that_git_ignores_or_does_not_track(tmp_path: Path) -> None:
    # MANIFEST.in only takes files out of the list that git gives. A graft or include reads the disk instead, and a
    # local trace or .DS_Store under src/ would ship. Check the sdist, the wheel from it, and a wheel from the tree.
    copy = _copy_checkout(tmp_path / "copy")
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@localhost",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "c",
        ],
        cwd=copy,
        check=True,
        env=_clean_env(),
    )
    _git(copy, "-c", "tag.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@localhost", "tag", "-a", "v1.2.3",
         "-m", "v1.2.3")  # fmt: skip
    strays = ["src/converter/leftover.et", "schema/protobuf/graph.dot", "src/trace_link/.DS_Store"]
    for stray in strays:
        (copy / stray).write_text("x\n")
    assert _git(copy, "status", "--porcelain", "--ignored", *strays).count("\n") == len(strays) - 1
    env = {k: v for k, v in _clean_env().items() if not k.startswith("SETUPTOOLS_SCM_PRETEND_VERSION")}
    for args, out in ((["--out-dir", "dist"], "dist"), (["--wheel", "--out-dir", "tree"], "tree")):
        subprocess.run(["uv", "build", "--quiet", *args, str(copy)], cwd=tmp_path, check=True, env=env)
        for built in (tmp_path / out).glob("mlc_chakra-1.2.3*"):
            if built.suffix == ".whl":
                names = zipfile.ZipFile(built).namelist()
            else:
                with tarfile.open(built) as sdist:
                    names = sdist.getnames()
            leaked = [name for name in names if name.endswith(("leftover.et", "graph.dot", ".DS_Store"))]
            assert not leaked, f"{built.name} holds {leaked}"
    assert len(list((tmp_path / "dist").glob("mlc_chakra-1.2.3*"))) == 2
    assert len(list((tmp_path / "tree").glob("mlc_chakra-1.2.3-*.whl"))) == 1


# Slow: it needs a network.
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("CHAKRA_TEST_SLOW") != "1", reason="set CHAKRA_TEST_SLOW=1 to run")
def test_gen_proto_check_catches_a_proto_change_without_the_generated_files(tmp_path: Path) -> None:
    copy = tmp_path / "copy"  # never write into the repository
    (copy / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPTS / "gen_proto.sh", copy / "scripts" / "gen_proto.sh")
    protos = copy / "schema" / "protobuf"
    shutil.copytree(ROOT / "schema" / "protobuf", protos, ignore=shutil.ignore_patterns("__pycache__"))
    script = str(copy / "scripts" / "gen_proto.sh")
    env = {**_clean_env(), "PYTHON": os.environ.get("PYTHON", "python3")}

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([script, *args], capture_output=True, text=True, check=False, env=env)

    result = run("--check")
    assert result.returncode == 0, result.stdout + result.stderr

    proto = protos / "storage.proto"
    proto.write_text(proto.read_text() + "\nmessage DriftProbe {\n  uint64 id = 1;\n}\n")
    generated = (protos / "storage_pb2.py").read_bytes()
    result = run("--check")
    assert result.returncode != 0
    assert "out of date" in result.stderr
    assert (protos / "storage_pb2.py").read_bytes() == generated  # --check writes nothing

    assert run().returncode == 0
    assert b"DriftProbe" in (protos / "storage_pb2.py").read_bytes()
    assert b"NO CHECKED-IN PROTOBUF GENCODE" not in (protos / "storage_pb2.py").read_bytes()
    assert run("--check").returncode == 0


def test_wheel_check_stops_with_a_clear_message_outside_a_git_checkout(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    shutil.copy2(SCRIPTS / "wheel_check.sh", tmp_path / "scripts" / "wheel_check.sh")
    result = subprocess.run(
        [str(tmp_path / "scripts" / "wheel_check.sh")], capture_output=True, text=True, check=False, env=_clean_env()
    )
    assert result.returncode != 0
    assert "git checkout" in result.stderr


DOCKER_STUB = """case "$*" in
    "context inspect"*) [ -z "${STUB_CONTEXT_FAILS:-}" ] || exit 1; echo unix:///stub.sock ;;
    "ps -aq"*) [ -z "${STUB_STALE:-}" ] || printf '%s\\n' $STUB_STALE ;;
esac
true"""


ACT_STUBS = {
    "pgrep": 'exit "${STUB_PGREP:-1}"',
    "uname": 'echo "${STUB_ARCH:-arm64}"',
    "docker": DOCKER_STUB,
    "act": 'echo "DOCKER_HOST=$DOCKER_HOST" >> "$STUB_LOG"',
}


ACT_COMMAND = "act pull_request -W .github/workflows/{} --container-architecture linux/{} --container-daemon-socket -"


def _no_cleanup_and_no_act(calls: list[str]) -> bool:
    return not any(c.startswith(("act ", "docker rm", "docker volume")) for c in calls)


def test_act_runs_act_with_the_expected_arguments(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS)
    assert result.returncode == 0, result.stderr
    assert ACT_COMMAND.format("python_lint.yml", "arm64") in calls
    assert "pgrep -x act" in calls  # not `pgrep act`: that also matches the script act.sh


def test_act_takes_the_workflow_file_from_the_argument(tmp_path: Path) -> None:
    result, calls = _run("act.sh", ["python_tests.yml"], tmp_path, ACT_STUBS)
    assert result.returncode == 0, result.stderr
    assert ACT_COMMAND.format("python_tests.yml", "arm64") in calls


@pytest.mark.parametrize(("machine", "arch"), [("x86_64", "amd64"), ("arm64", "arm64"), ("aarch64", "arm64")])
def test_act_maps_the_cpu_type_to_the_container_architecture(tmp_path: Path, machine: str, arch: str) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_ARCH": machine})
    assert result.returncode == 0, result.stderr
    assert ACT_COMMAND.format("python_lint.yml", arch) in calls


def test_act_stops_on_an_unknown_cpu_type_before_it_removes_anything(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_ARCH": "riscv64"})
    assert result.returncode != 0
    assert "unsupported CPU type" in result.stderr
    assert _no_cleanup_and_no_act(calls)


def test_act_stops_on_an_unknown_workflow_file_before_it_removes_anything(tmp_path: Path) -> None:
    result, calls = _run("act.sh", ["no_such_workflow.yml"], tmp_path, ACT_STUBS)
    assert result.returncode != 0
    assert "no_such_workflow.yml" in result.stderr
    assert _no_cleanup_and_no_act(calls)


def test_act_refuses_to_start_while_another_act_run_is_active(tmp_path: Path) -> None:
    # The cleanup would remove the containers of the run that is active.
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_PGREP": "0"})
    assert result.returncode != 0
    assert "another act run is active" in result.stderr
    assert _no_cleanup_and_no_act(calls)


def test_act_stops_when_pgrep_is_missing(tmp_path: Path) -> None:
    # Without pgrep the check for another act run cannot work, and a missing command must not count as "none running".
    stubs = {name: body for name, body in ACT_STUBS.items() if name != "pgrep"}
    result, calls = _run("act.sh", [], tmp_path, stubs, only_tools=("bash", "dirname"))
    assert result.returncode != 0
    assert "pgrep" in result.stderr
    assert _no_cleanup_and_no_act(calls)


def test_act_removes_stale_containers_then_the_volume_then_runs_act(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_STALE": "abc123 def456"})
    assert result.returncode == 0, result.stderr
    steps = [c for c in calls if c.startswith(("docker rm", "docker volume", "act "))]
    assert steps == [
        "docker rm -f abc123",
        "docker rm -f def456",
        "docker volume rm -f act-toolcache",
        ACT_COMMAND.format("python_lint.yml", "arm64"),
    ]


def test_act_removes_only_the_volume_when_no_container_is_stale(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS)
    assert result.returncode == 0, result.stderr
    assert not any(c.startswith("docker rm") for c in calls)
    assert "docker volume rm -f act-toolcache" in calls


def test_act_says_what_it_removes(tmp_path: Path) -> None:
    result, _ = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_STALE": "abc123 def456"})
    assert "act-toolcache" in result.stderr
    assert "abc123 def456" in result.stderr  # on one line


def test_act_asks_the_docker_context_for_the_socket(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS)
    assert result.returncode == 0, result.stderr
    assert "DOCKER_HOST=unix:///stub.sock" in calls


def test_act_keeps_a_docker_host_that_is_already_set(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"DOCKER_HOST": "unix:///mine.sock"})
    assert result.returncode == 0, result.stderr
    assert "DOCKER_HOST=unix:///mine.sock" in calls
    assert not any(c.startswith("docker context") for c in calls)


def test_act_stops_when_the_docker_context_cannot_be_read(tmp_path: Path) -> None:
    result, calls = _run("act.sh", [], tmp_path, ACT_STUBS, {"STUB_CONTEXT_FAILS": "1"})
    assert result.returncode != 0
    assert _no_cleanup_and_no_act(calls)


GH_STUB = """commit=${2#*/commits/}
cat "$LABELS/${commit%/pulls}" 2>/dev/null || true"""


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=_clean_env()
    )
    return result.stdout.strip()


def _tag_repo(tmp_path: Path, *tags: str) -> Path:
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True, env=_clean_env())
    subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, capture_output=True, env=_clean_env())
    _git(work, "config", "user.name", "dev")
    _git(work, "config", "user.email", "dev@example.com")
    for tag in ("start", *tags):
        _git(work, "commit", "-q", "--allow-empty", "-m", tag)
        if tag != "start":
            _git(work, "tag", "-a", tag, "-m", tag)
    _git(work, "push", "-q", "--follow-tags", "origin", "HEAD:main")
    (tmp_path / "labels").mkdir()
    return work


def _merge(work: Path, name: str, *labels: str, path: str | None = None) -> str:
    # A pull request branch from main, merged with a merge commit and pushed. Return the merge commit.
    # With path, the pull request changes that file. Without it, the pull request changes nothing.
    _git(work, "checkout", "-q", "-b", name, "main")
    if path:
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text(f"{name}\n")
        _git(work, "add", path)
    _git(work, "commit", "-q", "--allow-empty", "-m", f"work in {name}")
    _git(work, "checkout", "-q", "main")
    _git(work, "merge", "-q", "--no-ff", "-m", f"Merge pull request {name}", name)
    _git(work, "push", "-q", "origin", "HEAD:main")
    sha = _git(work, "rev-parse", "HEAD")
    (work.parent / "labels" / sha).write_text(" ".join(labels))
    return sha


def _tag_version(tmp_path: Path, sha: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    env = {"REPO": "mlcommons/chakra", "SHA": sha, "LABELS": str(tmp_path / "labels")}
    return _run("tag_version.sh", [], tmp_path, {"gh": GH_STUB}, env, cwd=tmp_path / "work")


def _origin_tags(tmp_path: Path, sha: str) -> list[str]:
    return _git(tmp_path / "origin.git", "tag", "--points-at", sha).split()


def test_tag_version_tags_an_unlabelled_merge_with_the_next_patch(tmp_path: Path) -> None:
    # v1.0.10 is newer than v1.0.9: the tags compare as version numbers, not as text.
    work = _tag_repo(tmp_path, "v1.0.9", "v1.0.10")
    sha = _merge(work, "fix")
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert _origin_tags(tmp_path, sha) == ["v1.0.11"]
    assert _git(tmp_path / "origin.git", "cat-file", "-t", "v1.0.11") == "tag"  # annotated


@pytest.mark.parametrize(
    ("labels", "tag"),
    [
        (["minor"], "v1.5.0"),
        (["documentation", "major"], "v2.0.0"),
        (["minor", "major"], "v2.0.0"),
        (["minor-fix", "majority"], "v1.4.3"),  # only the whole words count
    ],
)
def test_tag_version_raises_the_part_the_label_names(tmp_path: Path, labels: list[str], tag: str) -> None:
    work = _tag_repo(tmp_path, "v1.4.2")
    sha = _merge(work, "change", *labels)
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert _origin_tags(tmp_path, sha) == [tag]


def test_tag_version_asks_only_for_the_pull_request_merged_as_each_commit(tmp_path: Path) -> None:
    # The API also lists open pull requests whose branch contains the commit. Their labels must not count.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix")
    result, calls = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    query = f'select(.merged_at != null and .merge_commit_sha == "{sha}")'
    assert calls == [
        f'gh api repos/mlcommons/chakra/commits/{sha}/pulls --jq [.[] | {query} | .labels[].name] | join(" ")'
    ]


def test_tag_version_leaves_a_commit_that_has_a_version_tag(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix")
    _git(work, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
    result, calls = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert "already has a version tag" in result.stdout
    assert calls == []


def test_tag_version_with_push_false_tags_only_the_local_clone(tmp_path: Path) -> None:
    # The release workflow pushes the tag itself, once the files built from it passed the checks.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix")
    env = {"REPO": "mlcommons/chakra", "SHA": sha, "LABELS": str(tmp_path / "labels"), "PUSH": "false"}
    result, _ = _run("tag_version.sh", [], tmp_path, {"gh": GH_STUB}, env, cwd=work)
    assert result.returncode == 0, result.stderr
    assert _git(work, "tag", "--points-at", sha) == "v1.0.1"
    assert _origin_tags(tmp_path, sha) == []


def test_tag_version_never_tags_below_the_1_0_0_on_pypi(tmp_path: Path) -> None:
    # mlcommons/chakra has an old v0.0.4. Without a release tag by hand the next tag would be v0.0.5.
    work = _tag_repo(tmp_path, "v0.0.4")
    sha = _merge(work, "fix")
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 1
    assert "has to tag the first release by hand" in result.stdout
    assert _origin_tags(tmp_path, sha) == []


def test_tag_version_counts_every_merge_since_the_newest_tag(tmp_path: Path) -> None:
    # GitHub keeps only the newest waiting run, so one run can see two merges. The label of the first one still counts.
    work = _tag_repo(tmp_path, "v1.4.2")
    _merge(work, "feature", "minor")
    sha = _merge(work, "fix")
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert _origin_tags(tmp_path, sha) == ["v1.5.0"]


def test_tag_version_starts_from_the_tag_its_previous_run_made(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.9")
    first = _merge(work, "a")
    _tag_version(tmp_path, first)
    second = _merge(work, "b")
    result, _ = _tag_version(tmp_path, second)
    assert result.returncode == 0, result.stderr
    assert _origin_tags(tmp_path, first) == ["v1.0.10"]
    assert _origin_tags(tmp_path, second) == ["v1.0.11"]


def test_tag_version_ignores_other_tags_and_tags_outside_main(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.0", "latest", "v9.9", "v10-rc1", "v01.2.3", "v4.0.0-beta")
    _git(work, "checkout", "-q", "-b", "side")
    _git(work, "commit", "-q", "--allow-empty", "-m", "side")
    _git(work, "tag", "-a", "v7.0.0", "-m", "v7.0.0")
    _git(work, "push", "-q", "origin", "v7.0.0")
    _git(work, "checkout", "-q", "main")
    sha = _merge(work, "fix")
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert _origin_tags(tmp_path, sha) == ["v1.0.1"]


def test_tag_version_stops_when_no_version_tag_exists(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path)
    sha = _merge(work, "fix")
    result, _ = _tag_version(tmp_path, sha)
    assert result.returncode == 1
    assert "has to create the first one" in result.stdout
    assert _git(tmp_path / "origin.git", "tag") == ""


@pytest.mark.parametrize("script", ["tag_version.sh", "create_release.sh", "release_gate.sh"])
@pytest.mark.parametrize("env", [{"REPO": "mlcommons/chakra"}, {"SHA": "abc"}])
def test_release_scripts_need_the_repository_and_the_commit(tmp_path: Path, script: str, env: dict[str, str]) -> None:
    result, _ = _run(script, [], tmp_path, {"gh": GH_STUB}, {"REPO": "", "SHA": "", **env}, cwd=tmp_path)
    assert result.returncode == 2
    assert "usage" in result.stderr


# install_timing.sh: a fake git, and a fake Python whose venv holds fake pip, python and tools. They write to the log.
TIMING_GIT_STUB = """case "$*" in *"${STUB_FAIL_ON:-NEVER_MATCHES}"*) exit 1 ;; esac
[ "$1" = -C ] && { cd "$2" || exit 1; shift 2; }
case "$1" in
    init) mkdir -p "$3" ;;
    archive) tar -cf - -T /dev/null ;;
    clone) mkdir -p "$(basename "$2" .git)/et_replay" ;;
    --version) echo "git version 2.0" ;;
esac"""

TIMING_TOOL = """#!/usr/bin/env bash
name="$(basename "$0")"
echo "${name} $*" >> "${STUB_LOG}"
[ "${name}" = pip ] && echo "pip cutoff ${PIP_UPLOADED_PRIOR_TO:-unset}" >> "${STUB_LOG}"
case "${name} $*" in *"${STUB_FAIL_ON:-NEVER_MATCHES}"*) exit 1 ;; esac
case "${name} $*" in
    "pip install -v"*) echo "Downloading foo-1.0-py3-none-any.whl (1 kB)" ;;
    "pip freeze"*) echo "foo==1.0" ;;
esac
"""

TIMING_PYTHON = """#!/usr/bin/env bash
echo "python $*" >> "${STUB_LOG}"
case "python $*" in *"${STUB_FAIL_ON:-NEVER_MATCHES}"*) exit 1 ;; esac
case "$1" in
    -m)
        mkdir -p "$3/bin"
        echo "export PATH=\\"$(cd "$3" && pwd)/bin:\\$PATH\\"" > "$3/bin/activate"
        for tool in pip python chakra_converter chakra_trace_link; do cp "${TIMING_TOOL}" "$3/bin/${tool}"; done
        ;;
    -c) echo 3.11.18 ;;
esac
"""


def _timing_env(tmp_path: Path) -> dict[str, str]:
    tool = tmp_path / "tool.sh"
    tool.write_text(TIMING_TOOL)
    tool.chmod(0o755)
    python = tmp_path / "python"
    python.write_text(TIMING_PYTHON)
    python.chmod(0o755)
    pypi = tmp_path / "pypi"
    pypi.mkdir()
    release = [{"filename": "foo-1.0-py3-none-any.whl", "upload_time_iso_8601": "2026-01-01T00:00:00Z"}]
    (pypi / "foo.json").write_text(json.dumps({"releases": {"1.0": release}}))
    return {
        "TIMING_TOOL": str(tool),
        "PYTHON": str(python),
        "PYPI_JSON_URL": f"file://{pypi}/{{}}.json",
    }


def _metrics(folder: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in (folder / "metrics.txt").read_text().splitlines())


def _timing(tmp_path: Path, args: list[str], **env: str) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    return _run("install_timing.sh", args, tmp_path, {"git": TIMING_GIT_STUB}, {**_timing_env(tmp_path), **env})


def test_install_timing_follows_the_old_user_guide_for_before_frozen(tmp_path: Path) -> None:
    result, calls = _timing(tmp_path, ["run", "before-frozen", str(tmp_path / "out")])
    assert result.returncode == 0, result.stderr
    steps = [
        "git -C",  # fetch of 2ee864f (untimed)
        "python -m venv chakra_env",
        "pip install pip==26.3",
        "pip install -v .",
        "git clone https://github.com/facebookresearch/param.git",
        "git checkout 7b19f586dd8b267333114992833a0d7e0d601630",
        "pip install -v .",
        "git clone https://github.com/facebookresearch/HolisticTraceAnalysis.git",
        "git checkout d731cc2e2249976c97129d409a83bd53d93051f6",
        "git submodule update --init",
        "pip install -v -r requirements.txt",
        "pip install -v -e .",
    ]
    found = iter(calls)
    for step in steps:
        assert any(c.startswith(step) for c in found), f"missing or out of order: {step}"
    assert any("fetch -q --depth 1 https://github.com/mlcommons/chakra.git 2ee864f3b6ada989" in c for c in calls)
    assert {c for c in calls if c.startswith("pip cutoff")} == {"pip cutoff 2026-11-05T20:28:23Z"}
    metrics = _metrics(tmp_path / "out")
    assert {k for k in metrics if k.endswith("_s")} == {"venv_s", "chakra_s", "param_s", "hta_s"}
    assert all(v == "0" for k, v in metrics.items() if k.endswith("_rc"))
    assert metrics["downloads"] == "3"  # one in each step after step 1
    assert metrics["chakra_downloads"] == "1"
    assert metrics["distinct_files"] == "1"
    assert (tmp_path / "out" / "freeze.txt").read_text() == "foo==1.0\n"


def test_install_timing_installs_main_with_pip_install_dot_for_after_today(tmp_path: Path) -> None:
    result, calls = _timing(tmp_path, ["run", "after-today", str(tmp_path / "out")])
    assert result.returncode == 0, result.stderr
    assert any("https://github.com/mlcommons/chakra.git 3e673f068a1475133d9be942e458f44fee842ccd" in c for c in calls)
    assert not any(c.startswith("git clone") for c in calls)
    assert {c for c in calls if c.startswith("pip cutoff")} == {"pip cutoff 2026-12-08T06:07:50Z"}
    metrics = _metrics(tmp_path / "out")
    assert {k for k in metrics if k.endswith("_s")} == {"venv_s", "chakra_s"}
    assert "steps=venv chakra" in (tmp_path / "out" / "env.txt").read_text()


def test_install_timing_records_every_later_step_as_failed_when_the_venv_fails(tmp_path: Path) -> None:
    result, calls = _timing(tmp_path, ["run", "before-now", str(tmp_path / "out")], STUB_FAIL_ON="-m venv")
    assert result.returncode == 1
    assert not any(c.startswith("pip ") for c in calls)
    metrics = _metrics(tmp_path / "out")
    assert metrics["venv_rc"] != "0"
    for step in ("pip_upgrade", "chakra", "param", "hta", "smoke_import", "smoke_converter", "smoke_trace_link"):
        assert metrics[f"{step}_rc"] == "1", step
    assert "chakra_s" not in metrics
    assert "step 1 failed" in (tmp_path / "out" / "step2_chakra.log").read_text()


def test_install_timing_rotates_the_variants_and_goes_on_after_a_failure(tmp_path: Path) -> None:
    out = tmp_path / "out"
    result, _ = _timing(tmp_path, ["rounds", "3", str(out)], STUB_FAIL_ON="param.git")
    assert result.returncode == 1
    assert (out / "order.txt").read_text().splitlines() == [
        "round1=before-frozen before-now after-today",
        "round2=before-now after-today before-frozen",
        "round3=after-today before-frozen before-now",
    ]
    for round_ in (1, 2, 3):
        assert _metrics(out / f"round{round_}" / "after-today")["chakra_rc"] == "0"
        assert _metrics(out / f"round{round_}" / "before-now")["param_rc"] != "0"
    assert "python_version=3.11.18" in (out / "runner.txt").read_text()


def test_install_timing_writes_to_a_relative_outdir(tmp_path: Path) -> None:
    env = _timing_env(tmp_path)
    result, _ = _run(
        "install_timing.sh", ["run", "before-frozen", "out"], tmp_path, {"git": TIMING_GIT_STUB}, env, cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr
    assert {k for k in _metrics(tmp_path / "out") if k.endswith("_s")} == {"venv_s", "chakra_s", "param_s", "hta_s"}


# `gh release view` fails, as for a missing release, unless STUB_RELEASE_EXISTS is set.
RELEASE_GH_STUB = """if [ "$1 $2" = "release view" ] && [ -z "${STUB_RELEASE_EXISTS:-}" ]; then exit 1; fi"""


def _create_release(
    tmp_path: Path, sha: str, env: dict[str, str] | None = None
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    run_env = {"REPO": "mlcommons/chakra", "SHA": sha, **(env or {})}
    return _run("create_release.sh", [], tmp_path, {"gh": RELEASE_GH_STUB}, run_env, cwd=tmp_path / "work")


def test_create_release_generates_notes_since_the_previous_version_tag(tmp_path: Path) -> None:
    # The tags in between are not versions, and v1.0.9 is older than v1.0.10: the notes start at v1.0.10.
    work = _tag_repo(tmp_path, "v1.0.9", "v1.0.10", "latest", "v1.1-rc1")
    sha = _merge(work, "fix")
    _git(work, "tag", "-a", "v1.0.11", "-m", "v1.0.11", sha)
    result, calls = _create_release(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert calls == [
        "gh release view v1.0.11 --repo mlcommons/chakra",
        "gh release create v1.0.11 --repo mlcommons/chakra --verify-tag --title v1.0.11 --generate-notes"
        " --notes-start-tag v1.0.10",
    ]


def test_create_release_leaves_a_tag_that_has_a_release(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix")
    _git(work, "tag", "-a", "v1.0.1", "-m", "v1.0.1", sha)
    result, calls = _create_release(tmp_path, sha, {"STUB_RELEASE_EXISTS": "1"})
    assert result.returncode == 0, result.stderr
    assert "already has a release" in result.stdout
    assert calls == ["gh release view v1.0.1 --repo mlcommons/chakra"]


def test_create_release_without_a_previous_version_tag_has_no_start_tag(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path)
    sha = _merge(work, "first")
    _git(work, "tag", "-a", "v1.0.0", "-m", "v1.0.0", sha)
    result, calls = _create_release(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert calls[-1] == "gh release create v1.0.0 --repo mlcommons/chakra --verify-tag --title v1.0.0 --generate-notes"


def test_create_release_stops_when_the_commit_has_no_version_tag(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix")
    _git(work, "tag", "-a", "nightly", "-m", "nightly", sha)
    result, calls = _create_release(tmp_path, sha)
    assert result.returncode == 1
    assert "nothing to release" in result.stdout
    assert calls == []


# The fake gh answers as `gh api ... --jq` would: the required checks one per line, then the check runs as name, status
# and conclusion separated by tabs. test_release_gate_jq_filters_read_the_api_answers checks the filters themselves.
# `gh release view` finds a release only when STUB_RELEASE_EXISTS is set.
GATE_GH_STUB = """case "$*" in
"release view "*) [ -n "${STUB_RELEASE_EXISTS:-}" ] ;;
*/rules/branches/main*) printf '%s\\n' "${STUB_REQUIRED-}" ;;
*/check-runs*) printf '%s\\n' "${STUB_RUNS-}" ;;
esac"""
REQUIRED = "python-lint\npython-tests"
PASSED = "python-lint\tcompleted\tsuccess\npython-tests\tcompleted\tsuccess\nAnalyze\tcompleted\tfailure"


def _release_gate(
    tmp_path: Path, sha: str, required: str = REQUIRED, runs: str = PASSED, release_exists: bool = False
) -> tuple[subprocess.CompletedProcess[str], list[str], str]:
    """Run release_gate.sh. Return the result, the gh calls and what it wrote to $GITHUB_OUTPUT."""
    output = tmp_path / "github_output"
    output.write_text("")
    env = {"REPO": "mlcommons/chakra", "SHA": sha, "GITHUB_OUTPUT": str(output)}
    env |= {"STUB_REQUIRED": required, "STUB_RUNS": runs, "STUB_RELEASE_EXISTS": "1" if release_exists else ""}
    result, calls = _run("release_gate.sh", [], tmp_path, {"gh": GATE_GH_STUB}, env, cwd=tmp_path / "work")
    return result, calls, output.read_text()


def test_release_gate_releases_a_packaged_change_once_the_required_checks_passed(tmp_path: Path) -> None:
    # Analyze (CodeQL) failed, but it is not a required check.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix", path="src/converter/x.py")
    result, calls, output = _release_gate(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert output == "release=true\n"
    assert "Packaged files changed since v1.0.0" in result.stdout
    rules = '.[] | select(.type == "required_status_checks" and .ruleset_source == "mlcommons/chakra")'
    assert calls == [
        f"gh api repos/mlcommons/chakra/rules/branches/main --jq {rules}"
        " | .parameters.required_status_checks[].context",
        f"gh api --paginate repos/mlcommons/chakra/commits/{sha}/check-runs?per_page=100"
        ' --jq .check_runs[] | [.name, .status, (.conclusion // "")] | @tsv',
    ]


@pytest.mark.parametrize("path", ["doc/x.md", ".github/workflows/x.yml", "tests/test_x.py", "scripts/x.sh"])
def test_release_gate_skips_a_merge_that_changes_no_packaged_file(tmp_path: Path, path: str) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "docs", path=path)
    result, calls, output = _release_gate(tmp_path, sha)
    assert result.returncode == 0, result.stderr
    assert output == "release=false\n"
    assert "No packaged file changed since v1.0.0" in result.stdout
    assert calls == []


def test_release_gate_counts_a_packaged_change_in_an_earlier_merge(tmp_path: Path) -> None:
    # The run of the first merge gave way to the run of the second one. The second one still releases the change.
    work = _tag_repo(tmp_path, "v1.0.0")
    _merge(work, "fix", path="schema/protobuf/x.proto")
    sha = _merge(work, "docs", path="doc/x.md")
    _, _, output = _release_gate(tmp_path, sha)
    assert output == "release=true\n"


def test_release_gate_releases_a_commit_whose_version_tag_has_no_github_release(tmp_path: Path) -> None:
    # The first release, tagged by hand, or a rerun after the tag was pushed: no packaged change is needed.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "docs", path="doc/x.md")
    _git(work, "tag", "-a", "v1.1.0", "-m", "v1.1.0", sha)
    result, calls, output = _release_gate(tmp_path, sha)
    assert output == "release=true\n"
    assert "has the tag v1.1.0 and no GitHub release yet" in result.stdout
    assert calls[0] == "gh release view v1.1.0 --repo mlcommons/chakra"


def test_release_gate_skips_a_commit_whose_version_tag_has_a_github_release(tmp_path: Path) -> None:
    # Each merge starts the workflow once per check workflow. After the first run released it, the others stop here.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix", path="src/x.py")
    _git(work, "tag", "-a", "v1.0.1", "-m", "v1.0.1", sha)
    result, calls, output = _release_gate(tmp_path, sha, release_exists=True)
    assert output == "release=false\n"
    assert "v1.0.1 has a GitHub release" in result.stdout
    assert calls == ["gh release view v1.0.1 --repo mlcommons/chakra"]


def test_release_gate_finishes_an_older_version_after_a_newer_one(tmp_path: Path) -> None:
    # v1.0.1 was pushed, then its run failed and v1.0.2 was released. A rerun still publishes v1.0.1.
    work = _tag_repo(tmp_path, "v1.0.0")
    older = _merge(work, "a", path="src/a.py")
    _git(work, "tag", "-a", "v1.0.1", "-m", "v1.0.1", older)
    newer = _merge(work, "b", path="src/b.py")
    _git(work, "tag", "-a", "v1.0.2", "-m", "v1.0.2", newer)
    _, _, output = _release_gate(tmp_path, older)
    assert output == "release=true\n"


def test_release_gate_skips_a_commit_that_a_newer_version_contains(tmp_path: Path) -> None:
    # The checks of an older commit can end after a newer commit was released.
    work = _tag_repo(tmp_path, "v1.0.0")
    older = _merge(work, "a", path="src/a.py")
    newer = _merge(work, "b", path="src/b.py")
    _git(work, "tag", "-a", "v1.0.1", "-m", "v1.0.1", newer)
    result, calls, output = _release_gate(tmp_path, older)
    assert output == "release=false\n"
    assert "v1.0.1 is newer" in result.stdout
    assert calls == []


@pytest.mark.parametrize("tags", [(), ("v0.0.4",)])
def test_release_gate_waits_for_the_first_release_tag(tmp_path: Path, tags: tuple[str, ...]) -> None:
    # PyPI has 1.0.0, and mlcommons/chakra has an old v0.0.4. Neither that tag nor the next patch is ever released.
    work = _tag_repo(tmp_path, *tags)
    sha = _merge(work, "fix", path="src/x.py")
    for sha_to_check in (sha, *(_git(work, "rev-list", "-n", "1", tag) for tag in tags)):
        result, calls, output = _release_gate(tmp_path, sha_to_check)
        assert output == "release=false\n"
        assert "tags the first release by hand" in result.stdout
        assert calls == []


@pytest.mark.parametrize(
    ("runs", "release", "reason"),
    [
        (PASSED.replace("success", "skipped", 1), "true", "every required check passed"),
        (PASSED.replace("success", "neutral", 1), "true", "every required check passed"),
        ("python-lint\tcompleted\tsuccess", "false", "'python-tests' has not run"),
        ("python-lint\tcompleted\tsuccess\npython-tests\tin_progress\t", "false", "'python-tests' is still running"),
        (
            "python-lint\tcompleted\tfailure\npython-tests\tcompleted\tsuccess",
            "false",
            "'python-lint' ended with failure",
        ),
        ("python-lint\tcompleted\tcancelled\npython-tests\tcompleted\tsuccess", "false", "ended with cancelled"),
        ("python-lint-extra\tcompleted\tsuccess\npython-tests\tcompleted\tsuccess", "false", "'python-lint' has not"),
    ],
)
def test_release_gate_needs_every_required_check_to_pass(tmp_path: Path, runs: str, release: str, reason: str) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix", path="src/x.py")
    result, _, output = _release_gate(tmp_path, sha, runs=runs)
    assert result.returncode == 0, result.stderr
    assert output == f"release={release}\n"
    assert reason in result.stdout


def test_release_gate_stops_when_the_ruleset_requires_no_checks(tmp_path: Path) -> None:
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix", path="src/x.py")
    result, _, output = _release_gate(tmp_path, sha, required="")
    assert result.returncode == 1
    assert "requires no checks" in result.stdout
    assert output == ""


@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
def test_release_gate_jq_filters_read_the_api_answers(tmp_path: Path) -> None:
    # The answers have the shape of the GitHub API. The CLA check of the organization ruleset is left out.
    work = _tag_repo(tmp_path, "v1.0.0")
    sha = _merge(work, "fix", path="src/x.py")
    _, calls, _ = _release_gate(tmp_path, sha)
    rules_filter, runs_filter = (call.split(" --jq ", 1)[1] for call in calls)
    rules = [
        {"type": "required_status_checks", "ruleset_source": "mlcommons",
         "parameters": {"required_status_checks": [{"context": "MLC CLA Check"}]}},
        {"type": "deletion", "ruleset_source": "mlcommons/chakra"},
        {"type": "required_status_checks", "ruleset_source": "mlcommons/chakra",
         "parameters": {"required_status_checks": [{"context": "python-lint"}, {"context": "clean-install (3.11)"}]}},
    ]  # fmt: skip
    runs = {
        "total_count": 2,
        "check_runs": [
            {"name": "clean-install (3.11)", "status": "completed", "conclusion": "success"},
            {"name": "python-lint", "status": "in_progress", "conclusion": None},
        ],
    }

    def jq(query: str, answer: object) -> str:
        return subprocess.run(
            ["jq", "-r", query], input=json.dumps(answer), capture_output=True, text=True, check=True
        ).stdout

    assert jq(rules_filter, rules) == "python-lint\nclean-install (3.11)\n"
    assert jq(runs_filter, runs) == "clean-install (3.11)\tcompleted\tsuccess\npython-lint\tin_progress\t\n"


def _dist(tmp_path: Path, version: str, extra: tuple[str, ...] = ()) -> Path:
    """Write a dist folder with an sdist that holds the package files and extra, and an empty wheel."""
    dist = tmp_path / "dist"
    dist.mkdir()
    with tarfile.open(dist / f"mlc_chakra-{version}.tar.gz", "w:gz") as sdist:
        for name in ("PKG-INFO", "pyproject.toml", "src/version/__init__.py", "mlc_chakra.egg-info/PKG-INFO", *extra):
            info = tarfile.TarInfo(f"mlc_chakra-{version}/{name}")
            sdist.addfile(info, io.BytesIO(b""))
    (dist / f"mlc_chakra-{version}-py3-none-any.whl").write_bytes(b"")
    return dist


def test_check_dist_needs_the_folder_and_the_version(tmp_path: Path) -> None:
    result, _ = _run("check_dist.sh", [str(tmp_path)], tmp_path)
    assert result.returncode == 2
    assert "usage" in result.stderr


@pytest.mark.parametrize("version", ["1.2.4", "1.2.3.dev1"])
def test_check_dist_needs_the_sdist_and_the_wheel_of_the_version(tmp_path: Path, version: str) -> None:
    dist = _dist(tmp_path, version)
    result, calls = _run("check_dist.sh", [str(dist), "1.2.3"], tmp_path, {"uv": ""})
    assert result.returncode == 1
    assert "expected only mlc_chakra-1.2.3.tar.gz and mlc_chakra-1.2.3-py3-none-any.whl" in result.stderr
    assert calls == []


def test_check_dist_refuses_another_file_next_to_them(tmp_path: Path) -> None:
    dist = _dist(tmp_path, "1.2.3")
    (dist / "mlc_chakra-1.2.2-py3-none-any.whl").write_bytes(b"")
    result, _ = _run("check_dist.sh", [str(dist), "1.2.3"], tmp_path, {"uv": ""})
    assert result.returncode == 1
    assert "mlc_chakra-1.2.2-py3-none-any.whl" in result.stderr


@pytest.mark.parametrize("extra", [".github/workflows/release.yml", "tests/test_scripts.py", "justfile", "uv.lock"])
def test_check_dist_refuses_an_sdist_with_files_that_do_not_build_the_package(tmp_path: Path, extra: str) -> None:
    dist = _dist(tmp_path, "1.2.3", (extra,))
    result, calls = _run("check_dist.sh", [str(dist), "1.2.3"], tmp_path, {"uv": ""})
    assert result.returncode == 1
    assert f"mlc_chakra-1.2.3/{extra}" in result.stderr
    assert "src/version/__init__.py" not in result.stderr
    assert calls == []


def test_check_dist_reads_a_local_version_as_text_not_as_a_pattern(tmp_path: Path) -> None:
    # In a pattern, "+" repeats the character before it, so every file would look unexpected.
    dist = _dist(tmp_path, "1.2.4.dev3+gabc", ("justfile",))
    result, _ = _run("check_dist.sh", [str(dist), "1.2.4.dev3+gabc"], tmp_path, {"uv": ""})
    assert result.returncode == 1
    assert "mlc_chakra-1.2.4.dev3+gabc/justfile" in result.stderr
    assert "src/version/__init__.py" not in result.stderr


def test_check_dist_allows_the_root_directory_entry_in_the_sdist(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    with tarfile.open(dist / "mlc_chakra-1.2.3.tar.gz", "w:gz") as sdist:
        root_dir = tarfile.TarInfo("mlc_chakra-1.2.3/")
        root_dir.type = tarfile.DIRTYPE
        sdist.addfile(root_dir)
        for name in ("PKG-INFO", "pyproject.toml", "src/version/__init__.py", "mlc_chakra.egg-info/PKG-INFO"):
            sdist.addfile(tarfile.TarInfo(f"mlc_chakra-1.2.3/{name}"), io.BytesIO(b""))
    (dist / "mlc_chakra-1.2.3-py3-none-any.whl").write_bytes(b"")
    uv_stub = """case "$1" in
    venv)
        mkdir -p "$3/bin"
        printf '#!/usr/bin/env bash\\necho "1.2.3 1.2.3"\\n' > "$3/bin/python"
        chmod +x "$3/bin/python"
        ;;
esac"""
    result, _ = _run("check_dist.sh", [str(dist), "1.2.3"], tmp_path, {"uv": uv_stub})
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert "reports 1.2.3" in result.stdout


def test_check_dist_fails_loudly_when_grep_errors(tmp_path: Path) -> None:
    dist = _dist(tmp_path, "1.2.3")
    stubs = {"grep": "echo 'grep: simulated error' >&2; exit 2", "uv": ""}
    result, calls = _run("check_dist.sh", [str(dist), "1.2.3"], tmp_path, stubs)
    assert result.returncode == 2
    assert "grep: simulated error" in result.stderr
    assert not any(c.startswith("uv ") for c in calls)
