"""Checks that the developer tooling files are correct and stay in step with each other."""

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


# These tests read files that other branches also change: requirements-dev.txt and the workflows.
# `just test` sets CHAKRA_TOOLING_TESTS=1, so they run locally and in CI (python_tests.yml calls `just test`).
# A plain `python -m pytest` skips them.
COUPLED = pytest.mark.skipif(
    os.environ.get("CHAKRA_TOOLING_TESTS") != "1",
    reason="set CHAKRA_TOOLING_TESTS=1 (just test does) to check files that other branches change",
)


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())


def _recipes() -> dict[str, list[str]]:
    """Return the justfile recipes as {name: [dependencies]}."""
    recipes = {}
    for line in (ROOT / "justfile").read_text().splitlines():
        match = re.match(r"[A-Za-z][\w-]*", line)
        if match and ":" in line and ":=" not in line and not line.startswith("set "):
            recipes[match.group(0)] = line.rsplit(":", 1)[1].split()
    return recipes


def _recipe_body(name: str) -> str:
    """Return the command lines of one justfile recipe."""
    body: list[str] = []
    inside = False
    for line in (ROOT / "justfile").read_text().splitlines():
        if inside and (line.startswith("    ") or not line.strip()):
            body.append(line.strip())
        elif inside:
            break
        elif re.match(rf"{re.escape(name)}(\s[^:\n]*)?:", line):
            inside = True
    return "\n".join(body).strip()


def _workflow_texts() -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted((ROOT / ".github" / "workflows").glob("*.yml"))}


def _requirements_dev() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements-dev.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            pins[name.lower()] = version
    return pins


def test_the_build_does_not_compile_the_proto_files() -> None:
    requires = " ".join(_pyproject()["build-system"]["requires"])
    assert "grpc" not in requires
    for name in ("setup.py", "setup.cfg"):
        path = ROOT / name
        assert not path.exists() or "build_grpc" not in path.read_text(), f"{name} configures build_grpc"


def test_the_generated_protobuf_modules_are_in_git_and_the_grpc_modules_are_not() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "schema/protobuf"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    for name in ("et_def_pb2.py", "et_def_pb2.pyi", "storage_pb2.py", "storage_pb2.pyi"):
        assert f"schema/protobuf/{name}" in listed, f"git ignores or misses schema/protobuf/{name}"
    assert not [path for path in listed if path.endswith("_pb2_grpc.py")]


def test_requires_python_has_no_upper_bound() -> None:
    assert "<" not in _pyproject()["project"]["requires-python"]


def test_proto_files_import_each_other_by_package_path() -> None:
    # A flat import ("storage.proto") makes protoc emit `import storage_pb2`, which only resolves with the
    # package folder on sys.path. See issue #230.
    for proto in sorted((ROOT / "schema" / "protobuf").glob("*.proto")):
        for target in re.findall(r'^import\s+"([^"]+)";', proto.read_text(), re.MULTILINE):
            assert target.startswith("chakra/schema/protobuf/"), f'{proto.name}: import "{target}"'


def test_generated_modules_use_package_imports() -> None:
    # The modules are committed (scripts/gen_proto.sh). They must be generated from the package-path imports.
    text = (ROOT / "schema" / "protobuf" / "et_def_pb2.py").read_text()
    assert "from chakra.schema.protobuf import storage_pb2" in text
    assert not re.search(r"^import storage_pb2", text, re.MULTILINE)


def test_importing_the_schema_does_not_change_sys_path(tmp_path: Path) -> None:
    # The package used to put its own folder on sys.path, where other *_pb2 modules could shadow Chakra ones.
    code = (
        "import sys; before = list(sys.path); "
        "import chakra.schema.protobuf.et_def_pb2 as m; "
        "assert sys.path == before, set(sys.path) ^ set(before); "
        "assert 'storage_pb2' not in sys.modules; "
        "assert m.Node.DESCRIPTOR.fields_by_name['storage'].message_type.full_name == 'ChakraProtoMsg.StorageInfo'"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=tmp_path)


def test_git_archives_carry_the_version() -> None:
    # A GitHub zip download has no .git. git fills in .git_archival.txt instead, and setuptools-scm reads the version
    # from its describe-name. Without export-subst the file keeps its placeholders and the build gets version 0.0.
    assert ".git_archival.txt export-subst" in (ROOT / ".gitattributes").read_text().splitlines()
    archival = (ROOT / ".git_archival.txt").read_text()
    assert "node: $Format:%H$" in archival
    assert "describe-name: $Format:%(describe:tags=true,match=v[0-9]*)$" in archival


# Slow: builds the package. It needs uv and network. Run it with CHAKRA_TEST_SLOW=1.
@pytest.mark.skipif(
    os.environ.get("CHAKRA_TEST_SLOW") != "1" or shutil.which("uv") is None,
    reason="set CHAKRA_TEST_SLOW=1 and install uv to run",
)
def test_editable_install_builds_and_imports(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    python = venv / "bin" / "python"
    subprocess.run(["uv", "venv", "-q", "--python", "3.11", str(venv)], check=True)
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(python), "-e", str(ROOT)], check=True)
    # chakra must stay a namespace package: an __init__.py in it would hide chakra.src.* from an editable install.
    check = "import chakra.schema.protobuf.et_def_pb2, chakra.src.converter.converter, chakra.version"
    subprocess.run([str(python), "-c", check], check=True)


@COUPLED
def test_dev_group_pins_equal_requirements_dev() -> None:
    # Until requirements-dev.txt is retired, the two lists must name the same tools at the same versions.
    group = _pyproject()["dependency-groups"]["dev"]
    pins = {}
    for item in group:
        name, _, version = item.partition("==")
        pins[name.lower()] = version
    assert pins == _requirements_dev()


# It installs as USER_GUIDE.md says, with python3 and no uv (#236).
SETUP_PYTHON_WORKFLOWS = {"install_timing.yml"}


@COUPLED
def test_uv_python_matches_ci_and_requires_python() -> None:
    # `just` runs uv with this Python, in CI too. A workflow must not pick another one, except the clean-install matrix.
    match = re.search(r'^export UV_PYTHON := "([0-9.]+)"', (ROOT / "justfile").read_text(), re.MULTILINE)
    assert match is not None
    version = match.group(1)
    for name, text in _workflow_texts().items():
        if name not in SETUP_PYTHON_WORKFLOWS:
            assert "actions/setup-python" not in text, f"{name}: uv provides Python, not setup-python"
        assert "UV_PYTHON" not in text, f"{name} overrides the Python of the justfile"
    matrix = re.search(r"python-version:\s*\[([^\]]*)\]", _workflow_texts()["clean_install_tests.yml"])
    assert matrix is not None
    assert f"'{version}'" in matrix.group(1)
    floor = re.search(r">=\s*([0-9.]+)", _pyproject()["project"]["requires-python"])
    assert floor is not None
    assert tuple(map(int, floor.group(1).split("."))) <= tuple(map(int, version.split(".")))


def test_python_version_file_is_not_shipped_yet() -> None:
    # pyenv, mise and asdf read a .python-version file. It would reach people who do not use uv, and could stop
    # their `python` command. `just` pins Python with UV_PYTHON instead. Add the file when the pip setup is retired,
    # and delete this test then.
    assert not (ROOT / ".python-version").exists()


def test_uv_installs_the_dev_group_by_default() -> None:
    assert "dev" in _pyproject()["tool"]["uv"]["default-groups"]


def test_pytest_runs_the_tests_folder_and_rejects_unknown_markers() -> None:
    # A typo in a marker name must fail at once. Without this option, pytest only warns, and the test runs unmarked.
    options = _pyproject()["tool"]["pytest"]["ini_options"]
    assert options["testpaths"] == ["tests"]
    assert "--strict-markers" in options["addopts"]


def test_pytest_puts_the_repository_folder_on_the_import_path() -> None:
    # Some tests import `src.…`. `python -m pytest` finds them, because it adds the current folder to the path.
    # Bare `pytest` does not, and then it cannot collect those tests.
    assert _pyproject()["tool"]["pytest"]["ini_options"]["pythonpath"] == ["."]


def test_gitignore_covers_the_uv_environment_but_not_the_lock() -> None:
    # uv.lock is committed. It records every package of the environment, so that two people get the same one.
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()}
    assert ".venv/" in lines
    assert "uv.lock" not in lines


REQUIRED_RECIPES = {
    "setup",
    "fmt",
    "lint",
    "types",
    "test",
    "gate",
    "lint-scripts",
    "lock-check",
    "wheel-check",
    "ci-github-lint",
    "coverage",
    "test-integration",
    "gate-summary",
}


def test_justfile_has_the_required_recipes() -> None:
    assert set(_recipes()) >= REQUIRED_RECIPES


def test_gate_runs_every_check() -> None:
    assert {"lock-check", "lint", "lint-scripts", "types", "test"} <= set(_recipes()["gate"])


def _blame_ignored_commits() -> list[str]:
    lines = (ROOT / ".git-blame-ignore-revs").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def test_blame_ignore_file_lists_full_commit_hashes() -> None:
    # GitHub reads this file by its name. A short hash does not work in it. Keep one line for each mass-format commit.
    commits = _blame_ignored_commits()
    assert commits
    for commit in commits:
        assert re.fullmatch(r"[0-9a-f]{40}", commit), commit


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_blame_ignored_commits_are_ancestors_of_head() -> None:
    # A rebase or a squash merge changes a hash. The old commit can stay in the local object store, but HEAD no longer
    # reaches it, and the line then points at nothing. So check the history of HEAD, not only that the object exists.
    shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=ROOT, capture_output=True, text=True)
    if shallow.returncode != 0 or shallow.stdout.strip() != "false":
        pytest.skip("needs a git checkout with the full history")
    for commit in _blame_ignored_commits():
        found = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT, capture_output=True)
        assert found.returncode == 0, f"{commit} is not in the history of HEAD"


def test_gate_checks_the_lock_before_any_recipe_that_runs_uv() -> None:
    # `uv run` and `uv sync` rewrite a stale uv.lock without a warning. So the check must come first.
    assert _recipes()["gate"][0] == "lock-check"
    assert "uv lock --check" in _recipe_body("lock-check")


def test_every_recipe_has_a_comment() -> None:
    lines = (ROOT / "justfile").read_text().splitlines()
    for index, line in enumerate(lines):
        if (
            re.match(r"[A-Za-z][\w-]*", line)
            and ":" in line
            and ":=" not in line
            and not line.startswith(("set ", "default"))
        ):
            assert index > 0
            above = index - 1
            while lines[above].startswith("["):  # an attribute such as [positional-arguments]
                above -= 1
            assert lines[above].startswith("#"), f"recipe has no comment: {line}"


def test_test_recipe_uses_python_dash_m_pytest() -> None:
    # CI runs `python -m pytest tests`. The recipe runs the same command.
    assert "python -m pytest" in _recipe_body("test")


def test_lint_recipe_checks_formatting() -> None:
    # CI checks the format (`ruff format --check`). The justfile must check it too.
    assert "ruff format --check" in _recipe_body("lint")


# The workflows that run our own commands. They call `just`, so CI runs what the contributor runs.
JUST_WORKFLOWS = {
    "python_lint.yml": ("python-lint", {"lint", "types"}),
    "python_tests.yml": (
        "python-tests",
        {"setup", "proto-check", "test", "coverage", "test-integration", "proto-smoke"},
    ),
    "clean_install_tests.yml": ("clean-install", {"clean-install"}),
    "dev_gate.yml": ("dev-gate", {"setup", "gate"}),  # not a required check (#263)
}
REQUIRED_CHECK_WORKFLOWS = set(JUST_WORKFLOWS) - {"dev_gate.yml"}  # their jobs are required checks in the ruleset
# cla.yml is left as it is: mlcommons/cla-bot@master is owned by MLCommons and changes on purpose.
UNPINNED_WORKFLOWS = {"cla.yml"}


@COUPLED
def test_ci_calls_the_just_recipes_and_keeps_the_job_names() -> None:
    recipes = set(_recipes())
    texts = _workflow_texts()
    for name, (job, expected) in JUST_WORKFLOWS.items():
        text = texts[name]
        assert re.search(rf"^  {re.escape(job)}:", text, re.MULTILINE), f"{name}: job {job} is renamed or missing"
        runs = re.findall(r"^\s*run:\s*(.*)$", text, re.MULTILINE)
        called = set()
        for command in runs:
            if command.startswith("uv tool install rust-just=="):
                continue
            match = re.fullmatch(r"just ([a-z][\w-]*)( .*)?", command)
            assert match, f"{name} runs a command that is not a just recipe: {command}"
            called.add(match.group(1))
        assert called <= recipes, f"{name} calls recipes that do not exist: {called - recipes}"
        assert called == expected, f"{name} calls {called}, expected {expected}"


@COUPLED
def test_ci_installs_the_same_just_version_everywhere() -> None:
    versions = {
        v for text in _workflow_texts().values() for v in re.findall(r"uv tool install rust-just==([0-9.]+)", text)
    }
    assert len(versions) == 1, versions


@COUPLED
def test_actions_are_pinned_by_commit() -> None:
    # A tag can move. A commit cannot. The comment keeps the version readable, and Dependabot updates both.
    for name, text in _workflow_texts().items():
        if name in UNPINNED_WORKFLOWS:
            continue
        for line in re.findall(r"uses:\s*(\S.*)$", text, re.MULTILINE):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}\s+# v\d+(\.\d+)*", line), f"{name}: {line}"


@COUPLED
def test_workflows_limit_permissions_and_cancel_old_runs() -> None:
    for name, text in _workflow_texts().items():
        if name in UNPINNED_WORKFLOWS:
            continue
        assert re.search(r"^\s*permissions:", text, re.MULTILINE), f"{name} has no permissions block"
        assert re.search(r"^concurrency:", text, re.MULTILINE), f"{name} has no concurrency block"


@COUPLED
def test_required_check_workflows_also_run_on_a_push_to_main() -> None:
    # A run on main is the evidence that main passes (#241). A second merge must not cancel the run of the first one.
    for name in sorted(REQUIRED_CHECK_WORKFLOWS):
        text = _workflow_texts()[name]
        on_block = re.search(r"^on:\n((?:[ \t]+.*\n|\n)*)", text, re.MULTILINE)
        assert on_block, f"{name}: on: is not a block of events"
        events = on_block.group(1)
        # Nothing else under push: a paths filter would skip the run for most merges.
        push = r"^  push:\n    branches: \[main\]\n(?!    )"
        assert re.search(push, events, re.MULTILINE), (
            f"{name}: no push to main in the form `branches: [main]` with no other filter"
        )
        assert re.search(r"^  pull_request:", events, re.MULTILINE), f"{name}: no pull_request"
        cancel = r"^  cancel-in-progress: \$\{\{ github\.event_name == 'pull_request' \}\}"
        assert re.search(cancel, text, re.MULTILINE), f"{name}: a push to main can cancel an older run on main"


def _job(workflow: str, job: str) -> str:
    """Return the lines of one job of a workflow."""
    match = re.search(rf"^  {job}:\n((?:    .*\n|\n)*)", _workflow_texts()[workflow], re.MULTILINE)
    assert match, f"{workflow} has no job {job}"
    return match.group(1)


@COUPLED
def test_release_starts_when_a_workflow_of_the_required_checks_ends() -> None:
    # The gate waits for every required check. A workflow missing here could be the last to end and start nothing.
    texts = _workflow_texts()
    names = set()
    for name in REQUIRED_CHECK_WORKFLOWS:
        title = re.search(r"^name: (.+)$", texts[name], re.MULTILINE)
        assert title, f"{name} has no name"
        names.add(title.group(1))
    trigger = r"^  workflow_run:\n    workflows: \[(.*)\]\n    types: \[completed\]$"
    started_by = re.search(trigger, texts["release.yml"], re.MULTILINE)
    assert started_by, "release.yml does not start on workflow_run"
    assert set(started_by.group(1).split(", ")) == names
    guard = _job("release.yml", "build")
    for condition in (
        "github.repository == 'mlcommons/chakra' && github.ref == 'refs/heads/main'",
        "github.event.workflow_run.event == 'push'",
        "github.event.workflow_run.head_branch == 'main'",
        "github.event.workflow_run.head_repository.full_name == github.repository",
    ):
        assert condition in guard, f"the build job does not check {condition}"


@COUPLED
def test_release_pushes_the_tag_only_after_the_files_built_from_it_passed_the_checks() -> None:
    build = _job("release.yml", "build")
    assert 'PUSH: "false"' in build
    steps = ["scripts/tag_version.sh", "uv build", "scripts/check_dist.sh", "upload-artifact", "git push"]
    positions = [build.index(step) for step in steps]
    assert positions == sorted(positions), "the tag is pushed before the files built from it are checked"
    assert "persist-credentials: false" in build


@COUPLED
def test_release_publishes_with_trusted_publishing_only() -> None:
    # PyPI trusts release.yml in the environment pypi. Only the publish job can ask for a token, and no token is stored.
    text = _workflow_texts()["release.yml"]
    assert re.search(r"^permissions: \{\}$", text, re.MULTILINE)
    publish = _job("release.yml", "publish")
    assert re.search(r"^      id-token: write", publish, re.MULTILINE)
    assert text.count("id-token:") == 1
    assert re.search(r"^      name: pypi$", publish, re.MULTILINE)
    assert "secrets." not in text and "password" not in text


@COUPLED
def test_every_top_level_path_is_either_packaged_or_left_out_of_the_sdist() -> None:
    # MANIFEST.in takes paths out of what git tracks, and the rest is the package. A merge that changes only paths
    # outside it publishes nothing, so a new top-level path must be added to one of the two lists.
    manifest = (ROOT / "MANIFEST.in").read_text()
    pruned = set(re.findall(r"^prune (\S+)$", manifest, re.MULTILINE))
    excluded = [pattern for line in re.findall(r"^exclude (.+)$", manifest, re.MULTILINE) for pattern in line.split()]
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    paths = [path for path in listed.split("\0") if path]
    folders = {path.split("/")[0] for path in paths if "/" in path}
    files = {path for path in paths if "/" not in path}
    # `exclude` matches top-level files only. A folder leaves the sdist only through `prune`.
    kept = (folders - pruned) | {path for path in files if not any(fnmatch.fnmatchcase(path, p) for p in excluded)}
    packaged = re.search(r"^packaged=\((.*)\)$", (ROOT / "scripts" / "release_gate.sh").read_text(), re.MULTILINE)
    assert packaged
    assert set(packaged.group(1).split()) == kept | {"MANIFEST.in"}


@COUPLED
def test_uv_workflows_refuse_a_stale_lock() -> None:
    for name in JUST_WORKFLOWS:
        assert re.search(r'^\s*UV_LOCKED:\s*"1"', _workflow_texts()[name], re.MULTILINE), name


def test_dependabot_updates_the_actions_and_the_lock() -> None:
    text = (ROOT / ".github" / "dependabot.yml").read_text()
    for ecosystem in ("github-actions", "uv"):
        assert f'package-ecosystem: "{ecosystem}"' in text


def test_types_recipe_matches_ci_and_skips_the_venv() -> None:
    # CI runs pyright where only the dev tools exist. With the project installed, pyright also reports issues that CI
    # never sees. A full-environment check belongs to the later hardening work, not to this gate.
    # Pyright must also not scan the project's .venv (thousands of files, over a minute): give it the tracked files.
    body = _recipe_body("types")
    assert "--only-group dev" in body
    assert "scripts/run_on_git_files.sh '*.py' --" in body


def test_actrc_maps_ubuntu_latest_and_stays_portable() -> None:
    text = (ROOT / ".actrc").read_text()
    assert "-P ubuntu-latest=catthehacker/ubuntu:act-24.04" in text
    # The CPU type and the Docker socket differ between engineers. scripts/act.sh finds them at run time.
    assert "--container-architecture" not in text
    assert "DOCKER_HOST" not in text


def test_act_recipe_default_workflow_exists() -> None:
    match = re.search(r'^act workflow="([^"]+)":', (ROOT / "justfile").read_text(), re.MULTILINE)
    assert match is not None
    assert (ROOT / ".github" / "workflows" / match.group(1)).is_file()


def test_gitignore_covers_act_secrets() -> None:
    # `act --secret-file .secrets` reads secrets from this file. It must never be committed.
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()}
    assert {".secrets", ".env", ".vars"} <= lines


def test_file_list_recipes_use_the_git_files_script() -> None:
    # The script includes new files that git does not track yet, and stops on an empty list (tests/test_scripts.py).
    assert "scripts/run_on_git_files.sh" in _recipe_body("types")


def test_test_recipe_passes_arguments_with_spaces_through() -> None:
    justfile = (ROOT / "justfile").read_text()
    assert "[positional-arguments]" in justfile
    assert '"$@"' in _recipe_body("test")


def test_gate_includes_the_editable_install_and_protobuf_checks() -> None:
    # The gate checks both ways to install the package: editable (what `uv sync` does) and the built wheel (what
    # `pip install .` and the CI clean-install job use).
    assert {"test-slow", "proto-check", "proto-smoke", "wheel-check"} <= set(_recipes()["gate"])
    assert "test_editable_install_builds_and_imports" in _recipe_body("test-slow")
    assert "test_wheel_check_catches_a_file_that_is_missing_from_the_wheel" in _recipe_body("test-slow")
    assert "test_wheel_check_catches_a_version_that_does_not_come_from_the_tag" in _recipe_body("test-slow")
    assert "test_wheel_check_catches_a_wheel_without_the_capture_extra" in _recipe_body("test-slow")
    assert "test_gen_proto_check_catches_a_proto_change_without_the_generated_files" in _recipe_body("test-slow")
    assert "test_the_sdist_and_the_wheels_hold_no_file_that_git_ignores_or_does_not_track" in _recipe_body("test-slow")
    assert _recipe_body("proto-smoke") == "scripts/proto_smoke.sh"
    # A bare `uv python find` ignores UV_PYTHON. It also finds only an installed Python, and a CI runner has none.
    install = 'uv python install "$UV_PYTHON"\n'
    assert _recipe_body("gen-proto") == install + 'PYTHON="$(uv python find "$UV_PYTHON")" scripts/gen_proto.sh'
    assert (
        _recipe_body("proto-check") == install + 'PYTHON="$(uv python find "$UV_PYTHON")" scripts/gen_proto.sh --check'
    )
    assert _recipe_body("wheel-check") == "scripts/wheel_check.sh"


def test_lint_scripts_recipe_runs_shellcheck_on_every_script() -> None:
    assert "shellcheck-py==0.11.0.1 shellcheck scripts/*.sh" in _recipe_body("lint-scripts")


def test_act_recipe_calls_the_script() -> None:
    assert _recipe_body("act") == "scripts/act.sh {{quote(workflow)}}"  # quoted: no shell injection


def test_justfile_comments_point_only_to_files_that_exist() -> None:
    # A comment must not point to a file that is not in the repository (a doc that is not written yet, local notes).
    comments = "\n".join(line for line in (ROOT / "justfile").read_text().splitlines() if line.lstrip().startswith("#"))
    for path in re.findall(r"\b(?:docs?|tasks|scripts)/[\w./-]+", comments):
        assert (ROOT / path).exists(), f"justfile comment points to a missing file: {path}"


def _section(text: str, heading: str) -> str:
    """Return the text under a markdown heading, up to the next heading of the same or a higher level."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == heading), None)
    assert start is not None, f"no section {heading!r}"
    body: list[str] = []
    in_code = False
    for line in lines[start + 1 :]:
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and re.match(rf"#{{1,{level}}} ", line):
            break
        body.append(line)
    return "\n".join(body) + "\n"


def _prose_sentences(text: str) -> list[str]:
    """Return the sentences of a markdown text, without code blocks, tables, diagrams, links and inline code."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`[^`]*`", "code", text)
    lines = [
        line.strip(" -*") for line in text.splitlines() if line.strip() and not line.lstrip().startswith(("|", "#"))
    ]
    return [s.strip() for s in re.split(r"(?<=[.!?:])\s+", " ".join(lines)) if s.strip()]


def test_readme_has_a_short_development_section() -> None:
    # The README stays short. It gives the quick start and points to the guide.
    readme = (ROOT / "README.md").read_text()
    section = _section(readme, "## Development")
    assert len(section.strip().splitlines()) <= 15
    assert "just setup" in section
    assert "just gate" in section
    assert "(doc/DEVELOPMENT.md)" in section
    assert "pip setup still works" in section  # nobody has to move to uv


def test_relative_links_in_the_docs_resolve() -> None:
    for name in ("README.md", "USER_GUIDE.md", "CONTRIBUTING.md", "doc/DEVELOPMENT.md"):
        text = (ROOT / name).read_text()
        for target in re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text):
            if not target.startswith(("http://", "https://", "mailto:")):
                assert (ROOT / Path(name).parent / target).exists(), f"{name} links to a missing file: {target}"


def test_docs_name_only_recipes_that_exist() -> None:
    recipes = set(_recipes())
    for name in ("README.md", "USER_GUIDE.md", "doc/DEVELOPMENT.md"):
        text = (ROOT / name).read_text()
        for recipe in re.findall(r"(?:^|`|\$ )just ([a-z][\w-]*)", text, re.MULTILINE):
            assert recipe in recipes, f"{name} names a recipe that does not exist: just {recipe}"


def test_new_docs_use_short_sentences() -> None:
    # A simple check for Simplified Technical English: at most 25 words in a sentence.
    readme = (ROOT / "README.md").read_text()
    user_guide = (ROOT / "USER_GUIDE.md").read_text()
    texts = {
        "doc/DEVELOPMENT.md": (ROOT / "doc/DEVELOPMENT.md").read_text(),
        "README.md Development": _section(readme, "## Development"),
        "USER_GUIDE.md uv": _section(user_guide, "### Alternative: install with uv"),
    }
    for name, text in texts.items():
        for sentence in _prose_sentences(text):
            assert len(sentence.split()) <= 25, f"{name}: sentence has {len(sentence.split())} words: {sentence}"


@COUPLED
def test_contributing_points_to_the_developer_guide() -> None:
    assert "(doc/DEVELOPMENT.md)" in (ROOT / "CONTRIBUTING.md").read_text()


def test_developer_guide_says_what_to_use_on_windows() -> None:
    # The recipes and scripts need bash. The guide must say so and name the way to run them on Windows.
    section = _section((ROOT / "doc/DEVELOPMENT.md").read_text(), "## Windows")
    assert "WSL2" in section
    assert "bash" in section
    assert "tested these steps on macOS and in a WSL instance of Debian 13 (trixie)" in section  # what a tester ran
    assert "Ubuntu" not in section  # nobody tested Ubuntu


def test_user_guide_shows_the_uv_install() -> None:
    user_guide = _section((ROOT / "USER_GUIDE.md").read_text(), "### Alternative: install with uv")
    for command in ("uv venv", "uv pip install mlc-chakra"):
        assert command in user_guide


def test_test_recipe_enables_the_tooling_tests() -> None:
    assert "CHAKRA_TOOLING_TESTS=1" in _recipe_body("test")


def test_developer_guide_lists_every_recipe() -> None:
    guide = (ROOT / "doc" / "DEVELOPMENT.md").read_text()
    for recipe in set(_recipes()) - {"default"}:
        assert f"`just {recipe}`" in guide, f"doc/DEVELOPMENT.md does not list: just {recipe}"


def test_developer_guide_describes_the_shell_scripts() -> None:
    section = _section((ROOT / "doc" / "DEVELOPMENT.md").read_text(), "## Shell scripts")
    for text in ("scripts/", "just lint-scripts", "tests/test_scripts.py"):
        assert text in section


def test_section_ignores_comment_lines_in_code_blocks() -> None:
    text = "## A\n\n```bash\n# a comment\ncommand\n```\n\nafter the block\n\n## B\n\nother\n"
    section = _section(text, "## A")
    assert "after the block" in section
    assert "other" not in section


def test_classic_setup_uses_python_3_11_and_the_lint_commands() -> None:
    # The setup uses Python 3.11 and runs the lint commands that the Python Lint workflow runs.
    section = _section((ROOT / "doc" / "DEVELOPMENT.md").read_text(), "## The classic setup")
    assert "python3.11 -m venv" in section
    for command in ("ruff check .", "pyright", "vulture src/ tests/"):
        assert command in section


def test_docs_do_not_promise_the_end_of_the_pip_setup() -> None:
    # The owner decides when the pip setup ends, and says so in the repository. A guide must not announce it.
    for name in ("README.md", "doc/DEVELOPMENT.md"):
        assert "retire" not in (ROOT / name).read_text().lower(), f"{name} announces the end of the pip setup"


def test_developer_guide_explains_the_lock_file() -> None:
    guide = (ROOT / "doc" / "DEVELOPMENT.md").read_text()
    section = _section(guide, "## The lock file")
    for text in ("uv.lock", "uv lock", "just lock-check"):
        assert text in section
    tasks = _section(guide, "## Common tasks")
    assert tasks.count("uv lock") >= 3  # new dependency, new tool, and a conflict in uv.lock
    assert "by hand" in tasks
    assert "uv.lock" in _section(guide, "## The classic setup")  # pip does not read it


def test_developer_guide_explains_the_blame_ignore_file() -> None:
    section = _section((ROOT / "doc" / "DEVELOPMENT.md").read_text(), "## Git blame")
    for text in (".git-blame-ignore-revs", "git config blame.ignoreRevsFile"):
        assert text in section


def test_developer_guide_uses_one_word_for_one_meaning() -> None:
    # "workflow" is a file in .github/workflows/. The daily steps are not a workflow.
    guide = (ROOT / "doc" / "DEVELOPMENT.md").read_text()
    assert "## Daily steps" in guide
    assert "Daily workflow" not in guide
    assert "daily workflow" not in (ROOT / "README.md").read_text()


def test_gate_runs_the_coverage_and_integration_checks() -> None:
    assert {"coverage", "test-integration"} <= set(_recipes()["gate"])


def test_gate_summary_is_the_last_step_of_the_gate() -> None:
    assert _recipes()["gate"][-1] == "gate-summary"


def test_gate_summary_lists_the_steps_that_the_gate_runs() -> None:
    # The summary must not drift from the real list of steps.
    match = re.search(r'echo "ran: ([^"]+)"', _recipe_body("gate-summary"))
    assert match is not None, "gate-summary has no 'ran:' line"
    assert match.group(1).split() == _recipes()["gate"][:-1]


def test_coverage_limit_does_not_go_down() -> None:
    # The limit is 95. Raise this number together with the limit. It must not go down.
    assert _pyproject()["tool"]["coverage"]["report"]["fail_under"] == 95
    assert "--cov-fail-under" not in _recipe_body("coverage")


def test_pytest_registers_the_integration_marker() -> None:
    markers = _pyproject()["tool"]["pytest"]["ini_options"]["markers"]
    assert any(marker.startswith("integration:") for marker in markers)
    assert "-m integration" in _recipe_body("test-integration")


def test_gate_summary_names_the_end_to_end_check_until_the_capture_command_exists() -> None:
    scripts = _pyproject()["project"]["scripts"]
    capture_scripts = [name for name, target in scripts.items() if "capture" in name or ".capture" in target]
    summary = _recipe_body("gate-summary")
    if capture_scripts:
        pytest.fail(
            f"pyproject.toml has the capture command {capture_scripts}: "
            "add the test-e2e recipe and remove the not-available line from gate-summary"
        )
    assert "not available: test-e2e" in summary
