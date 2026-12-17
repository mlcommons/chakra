# Development Guide

This guide is for people who change the Chakra code. It shows how to set up your computer, check a change, and run the CI workflows there.
If you only want to use Chakra, read the [User Guide](../USER_GUIDE.md).

## Terms

| Term | Meaning |
|---|---|
| gate | The full set of local checks. `just gate` runs it. It has the Python checks of CI, and more. |
| recipe | One task in the `justfile`, for example `just lint`. |
| virtual environment | The Python 3.11 install in `.venv/` that `uv` makes. |
| lock file | `uv.lock`. It records the exact version of every package. |
| workflow | One file in `.github/workflows/`. GitHub Actions runs it. |
| act | A tool that runs a workflow in Docker on your computer. |

## What you need

| Tool | Needed for | Install on macOS |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python, the virtual environment, the dependencies | `brew install uv` |
| [just](https://just.systems/) | The recipes | `brew install just` |
| [Docker](https://docs.docker.com/get-started/get-docker/) | `just act` and `just ci-github-lint` | Docker Desktop or OrbStack |
| [act](https://nektosact.com/) | `just act` only | `brew install act` |

On Linux, see the install page of each tool.

## Windows

The recipes and the scripts in `scripts/` need bash. On Windows, use WSL2. Then follow the steps for Linux in this guide.

Native Windows is not supported. We tested these steps on macOS and in a WSL instance of Debian 13 (trixie). If a step fails on Windows, tell us which step and the first error.

## Set up

Run these commands in the repository folder.

```bash
just setup
just gate
```

`just setup` installs Python 3.11 and the development tools. `just gate` must pass before you start to change code.

## The classic setup

The `pip` setup still works. Use Python 3.11, the version that CI uses.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements-dev.txt
python -m pytest tests
ruff format --check --diff . && ruff check . && pyright && vulture src/ tests/
```

The install is editable: a change to the code takes effect at once. Run it in a clone of the repository, not in a zip download. Many tests and checks run `git`. `pip` does not read `uv.lock`.

After you change a `.proto` file, run `scripts/gen_proto.sh` and commit the result. It needs only Python and a network. `scripts/gen_proto.sh --check` compares without writing. The script uses `python3`. To use another Python, set `PYTHON`, for example `PYTHON=python3.11 scripts/gen_proto.sh`.

## Daily steps

```mermaid
flowchart LR
  E[Edit code] --> F[just fmt]
  F --> G[just gate]
  G -->|pass| P[Open a pull request]
  G -->|fail| E
```

## Recipes

Run `just` to see the list.

CI calls these recipes. Each workflow installs `uv` and `just`, then runs `just <recipe>`. So CI and your computer run the same commands. Lint, tests and the clean install run on every pull request. They also run on each push to `main`. That run shows if `main` passes.

| Recipe | What it does | CI workflow that runs it |
|---|---|---|
| `just setup` | Installs the virtual environment. | - |
| `just fmt` | Formats the code. Fixes the lint errors that ruff can fix. | - |
| `just lint` | Checks the format, runs ruff, and runs vulture. | `python_lint.yml` |
| `just new-rule` | Adds a defect rule stub to a linter family and lists it under review in every use case. Add the family prefix, the rule name and the node type. | - |
| `just linter` | Runs `chakra_linter` from the checkout. Add the linter arguments, for example `just linter traces/ --use-case replay`. | - |
| `just test-linter` | Runs only the tests of the trace linter in `tests/linter`. Add pytest options after the name. | - |
| `just test-linter-newest` | Runs the trace linter tests on Python 3.14. CI runs it as `python-tests-newest`. | `python_tests.yml` |
| `just lint-scripts` | Lints the shell scripts in `scripts/` with shellcheck. | - |
| `just types` | Type checks with pyright. | `python_lint.yml` |
| `just test` | Runs the unit tests. Add pytest options after the name, for example `just test -k trace_link`. | `python_tests.yml` |
| `just test-slow` | Runs the slow tests. They need a network. They build the package as an editable install, as a wheel that has a file left out, and as a wheel whose version does not come from the git tag. They also check that `just proto-check` catches a changed `.proto` file. | - |
| `just gen-proto` | Generates the protobuf modules in `schema/protobuf/` from the `.proto` files. It needs a network. | - |
| `just proto-check` | Generates the protobuf modules in a temporary folder and compares them with the committed ones. It writes nothing. | `python_tests.yml` |
| `just proto-smoke` | Imports the generated protobuf modules with the newest and the oldest allowed protobuf. | `python_tests.yml` |
| `just wheel-check` | Builds the wheel from a clean copy and installs it (not editable) in a new temporary virtual environment. Checks the wheel files, imports the protobuf modules with two protobuf versions, and starts the commands. It also checks that `chakra_linter --list-use-cases` lists the three use case files that the wheel holds. Then it builds a wheel at a test tag `v1.2.3` in a temporary git repository. It checks that the wheel name is `mlc_chakra-1.2.3-py3-none-any.whl` and that the metadata says `Version: 1.2.3`. It also checks that `import chakra` works from that wheel in a new virtual environment. The other checks use the editable install. | - |
| `just clean-install` | Builds the package, installs it in a new virtual environment, and runs the tools on sample traces, including `chakra_linter` for the replay, simulator and analysis use cases. It runs the import check and the trace tools twice: with the newest protobuf, and with the lowest protobuf that `pyproject.toml` allows. Add a Python version, for example `just clean-install 3.13`. It is not part of the gate. | `clean_install_tests.yml`, once for each Python version |
| `just lock-check` | Checks that `uv.lock` matches `pyproject.toml`. It fails when they differ. `uv run` and `uv sync` would change an old `uv.lock` without a warning. | - |
| `just gate` | Runs all the checks above. | `dev_gate.yml`, which is not a required check |
| `just act` | Runs one workflow in Docker. Add a file name from `.github/workflows/`. The default is `python_lint.yml`. | - |
| `just ci-github-lint` | Lints the workflow files with actionlint in Docker. It is not part of the gate. | - |

## Common tasks

| Task | How |
|---|---|
| Change a `.proto` file | Run `just gen-proto`, then commit the changed `*_pb2.py` and `*_pb2.pyi` files. Without `just`, run `scripts/gen_proto.sh`. CI fails when you forget. |
| Add a runtime dependency | Add it to `dependencies` in `pyproject.toml`. Run `uv lock`, and commit `uv.lock`. |
| Add or change a development tool | Change `[dependency-groups]` in `pyproject.toml` and `requirements-dev.txt`. Run `uv lock`, and commit `uv.lock`. `just test` fails when the two files differ. |
| Review a Dependabot pull request for a development tool | Dependabot changes `pyproject.toml`, `requirements-dev.txt` and `uv.lock` together. Check that the pull request includes `requirements-dev.txt`. If it does not, set the same version there and push it to that branch. `just test` fails when the two files differ. |
| Fix a conflict in `uv.lock` | Do not merge it by hand. Take the file from `main`, for example with `git checkout origin/main -- uv.lock`. Then run `uv lock`. |
| Add a linter rule | Run `just new-rule <family prefix> <rule name> <node type>`, for example `just new-rule DAG dag-unnamed-node COMP_NODE`. Fill in the stub. See `src/linter/README.md`. |
| Read a host trace in Python | Use `HostTrace.from_file` in `src/host_trace/trace.py`. `chakra_trace_link` and `chakra_converter` both use it. |
| Support a new PyTorch trace format | Add an entry to `FORMAT_CHANGES` in `src/host_trace/versions.py`: the version, the PyTorch release and the keys that each node gains. A new schema number without a format change needs no change. |

## The lock file

`uv.lock` is in the repository. It records the exact version of every package, for Python 3.11 and later on all systems. `just setup` and `uv run` use it, so everyone gets the same packages.

When you change `dependencies` or `[dependency-groups]`, run `uv lock` and commit the new `uv.lock`. `just lock-check` shows if you forgot.

## Git blame

A commit that only formats code hides the real author of each line in `git blame`. The file `.git-blame-ignore-revs` lists such commits. GitHub reads it by itself. Tell your local git once:

```bash
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

After a commit that formats many files, add its full hash to the file.

## Run the CI workflows on your computer

Use `just act <file>`, for example `just act python_tests.yml`. The file is a name in `.github/workflows/`. It runs the workflow in a Docker container. After the first run, which downloads a large image, a run takes about 15 to 40 seconds.

Use it when you change a workflow file. For a code change, `just gate` is faster.

Each run starts with an empty tool cache. `scripts/act.sh` first removes the shared `act` cache volume and the `act` containers that use it. It does not touch other Docker containers. It refuses to start while another `act` run is active on your computer. It needs `pgrep` for that check.

`act` uses a copy of your working folder, with your uncommitted changes. It is not exactly GitHub. On Apple silicon, `act` runs arm64 containers, and GitHub runs x86_64. A green `act` run does not replace the check on your pull request.

| Workflow | Result with `just act` |
|---|---|
| `python_lint.yml` | Works. |
| `python_tests.yml` | Works. |
| `clean_install_tests.yml` | Works. It runs all five Python versions at the same time, which takes about two minutes. |
| `dev_gate.yml` | Works. It takes about one minute. |
| `codeql.yml`, `cla.yml` | Not run. They need GitHub services. |
| Any other workflow | Not tested. |

Tested with OrbStack on an Apple silicon Mac (November 2026), and with Docker Engine in WSL2 on Windows (December 2026). Docker Desktop is not tested. If `just act` fails there with a "mkdir ... operation not supported" error, open an issue.

## Shell scripts

Shell scripts live in `scripts/`. `just lint-scripts` checks them with shellcheck. The tests in `tests/test_scripts.py` run each script with fake `docker`, `act`, `uv`, and `gh` programs. They need neither Docker nor a network, except the slow tests.

## Python version

`just` runs `uv` with Python 3.11, the version that CI uses. `uv` installs it for you. If you run `uv` yourself, add `--python 3.11`.

We do not ship a `.python-version` file. Your pyenv or mise setup stays as it is.

## Version bounds

This table says why each bound is what it is, and what to change with it.

| Bound | Why | Change it together with |
|---|---|---|
| `requires-python = ">=3.11"` in `pyproject.toml` | `traceinsight` (the package that replaced the pinned HTA), protobuf 7.x and `grpcio-tools` 1.83 and later need Python 3.10 or later. The floor is 3.11, not 3.10, for two reasons. CPython 3.10 stopped getting security fixes in October 2026, and 3.11 gets them until October 2027. pandas 3 also needs 3.11. | `UV_PYTHON` in the `justfile`, `target-version` of ruff, the Python versions in `clean_install_tests.yml`, the Python 3.11 in `tests/test_tooling.py`, the Python 3.11 text and the list of tested Python versions in `README.md` and `USER_GUIDE.md`, and `uv.lock` (run `uv lock`). |
| `protobuf>=6.31.1` in `pyproject.toml` | The committed `*_pb2.py` files are gencode 6.31.1. Protobuf does not allow new generated code with an older runtime ([#258](https://github.com/mlcommons/chakra/pull/258)). | Raise it whenever you raise `GRPCIO_TOOLS` in `scripts/gen_proto.sh`. Run `just gen-proto`, then raise this bound to the new gencode version. You can raise the bound alone. `just proto-smoke` fails when the generated code is newer than the bound. |
| `protobuf<8` in `pyproject.toml` | [#258](https://github.com/mlcommons/chakra/pull/258) took the bound from the protobuf documentation: generated code from version 3.20.0 on stays supported until at least 8.x.y. | Raise it, then check that every job of `clean_install_tests.yml` passes. |
| `grpcio-tools==1.80.0` in `scripts/gen_proto.sh` | It is not a dependency of the package. Its `protoc` makes the committed generated code. A fixed version stops that code from changing by itself ([#258](https://github.com/mlcommons/chakra/pull/258)). | The `protobuf` lower bound, as in the row above. |

## Secrets

`act` can read the files `.secrets`, `.env`, and `.vars`. Git ignores them. Never commit them.
