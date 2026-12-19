# Developer tasks for chakra. Run `just` to list them.

# The Python that uv and CI use. It comes from .python-version.
# The export makes every recipe use it, also when your shell sets another UV_PYTHON.
python := trim(read(".python-version"))
export UV_PYTHON := python

default:
    @just --list

# Install the environment: Python 3.11 and the dev tools (uv sync)
setup:
    uv sync

# Format the code and fix the lint errors that ruff can fix
fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Lint: format check, ruff and vulture (the CI "Python Lint" job)
lint:
    uv run ruff format --check --diff .
    uv run ruff check .
    uv run vulture src/ tests/

# Add a defect rule stub to a linter family, for example `just new-rule DAG dag-unnamed-node COMP_NODE`
[positional-arguments]
new-rule *args:
    uv run python -m chakra.src.linter.new_rule "$@"

# Grade traces from a source checkout, for example `just linter traces/ --use-case replay`
# no-cd keeps relative trace paths relative to the caller's folder
[no-cd]
[positional-arguments]
linter *args:
    uv run chakra_linter "$@"

# Unit tests of the trace linter only. Add pytest options after the name, for example `just test-linter -k gate`
[positional-arguments]
test-linter *args:
    uv run python -m pytest -vv tests/linter "$@"

# The linter tests on the newest Python, where a deep-nesting guard matters. CI runs it.
test-linter-newest:
    UV_PYTHON=3.14 uv run python -m pytest -vv tests/linter

# Lint the shell scripts in scripts/ with shellcheck
lint-scripts:
    uvx --from shellcheck-py==0.11.0.1 shellcheck scripts/*.sh

# Only the dev tools are installed, as in CI. Every Python file that git does not ignore is checked, new files too.
# Pyright must not scan .venv. With the project installed, pyright reports more issues than CI does.
# Type check with pyright, as CI does
types:
    scripts/run_on_git_files.sh '*.py' -- uv run --isolated --only-group dev pyright

# Unit tests, with `python -m pytest` as CI does. Add pytest options after the name, for example `just test -k trace_link`
[positional-arguments]
test *args:
    uv run python -m pytest -vv tests "$@"

# Fast runtime tests with branch coverage, skipping slow tooling and script tests. Add pytest options after the name
[positional-arguments]
test-fast *args:
    uv run python -m pytest -q tests/converter tests/host_trace tests/jsonizer tests/trace_link tests/visualizer tests/test_pipeline_outputs.py --cov --cov-report=term-missing "$@"

# Full test suite with branch coverage. Add pytest options after the name, for example `just cov --cov-fail-under=55`
[positional-arguments]
cov *args:
    uv run python -m pytest -vv tests --cov --cov-report=term-missing "$@"

# The slow tests build the package and run gen_proto. They need a network.
test-slow:
    CHAKRA_TEST_SLOW=1 uv run python -m pytest tests/test_tooling.py tests/test_scripts.py -k "test_editable_install_builds_and_imports or test_wheel_check_catches_a_file_that_is_missing_from_the_wheel or test_wheel_check_catches_a_wheel_without_the_linter_use_case_files or test_wheel_check_catches_a_version_that_does_not_come_from_the_tag or test_gen_proto_check_catches_a_proto_change_without_the_generated_files or test_the_sdist_and_the_wheels_hold_no_file_that_git_ignores_or_does_not_track"

# It imports the generated modules with the newest protobuf, then with the lowest one that pyproject.toml allows.
# The CI "Protobuf Gencode/Runtime Smoke Test"
proto-smoke:
    scripts/proto_smoke.sh

# `uv python find` finds only an installed Python. A fresh CI runner has none, so install it first.
# Generate the protobuf modules from the .proto files (run it after a .proto change, then commit)
gen-proto:
    uv python install {{quote(python)}}
    PYTHON="$(uv python find {{quote(python)}})" scripts/gen_proto.sh

# The CI "Protobuf Gencode Drift Check": the committed protobuf modules match the .proto files
proto-check:
    uv python install {{quote(python)}}
    PYTHON="$(uv python find {{quote(python)}})" scripts/gen_proto.sh --check

# CI runs it once for each Python version in its matrix.
# The CI "Clean Install Tests": build, install into a fresh venv and run the tools. Add a version, for example `just clean-install 3.13`
clean-install version=python:
    uv python install {{quote(version)}}
    PYTHON="$(uv python find {{quote(version)}})" scripts/check_clean_install.sh

# The other checks use the editable install that `uv sync` makes. It can hide a file that the wheel does not hold.
# Build the wheel from a clean copy, install it (not editable) into a new environment, and test it there
wheel-check:
    scripts/wheel_check.sh

# `uv run` and `uv sync` rewrite a stale uv.lock without a warning. This check fails instead. The gate runs it first.
# Check that uv.lock matches pyproject.toml
lock-check:
    uv lock --check

# The full check. Run it before you open a pull request.
gate: lock-check lint lint-scripts types test test-slow proto-check proto-smoke wheel-check

# It needs Docker, so it is not part of `gate`.
# Lint the GitHub workflow files with actionlint (needs Docker)
ci-github-lint:
    docker run --rm -v "$PWD":/repo -w /repo rhysd/actionlint:1.7.7 -color

# Needs Docker and act (`brew install act`). It removes the shared act cache volume and the act containers that use it.
# It does not replace the real check on GitHub. Run one workflow in Docker with act, for example `just act python_tests.yml`
act workflow="python_lint.yml":
    scripts/act.sh {{quote(workflow)}}
