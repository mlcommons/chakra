#!/usr/bin/env bash
# Check the package the way a user and CI get it: build a wheel, install it (not editable) into a new environment,
# and test it there. `uv sync` installs the project in editable mode, and an editable install can hide a file that
# the wheel does not hold.
# Usage: scripts/wheel_check.sh
set -euo pipefail

cd "$(dirname "$0")/.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python="$work/venv/bin/python"

# Build from a clean copy of the files that `git ls-files` lists with the given options, as CI builds from a clean
# checkout. A stale build/ folder (setuptools reuses it) cannot leak into the wheel, and the repository stays clean.
copy_checkout() {
    local dest=$1
    shift
    while IFS= read -r -d '' file; do
        if [ -f "$file" ]; then
            mkdir -p "$dest/$(dirname "$file")"
            cp -p "$file" "$dest/$file"
        fi
    done < <(git ls-files -z "$@")
}
source="$work/source"
copy_checkout "$source" --cached --others --exclude-standard  # new files too
if [ ! -f "$source/pyproject.toml" ]; then
    echo "wheel_check: could not copy the files. Run it in a git checkout." >&2
    exit 1
fi
# The copy has no .git, so setuptools-scm cannot find the version there. Work it out here, in the checkout, with the
# setuptools-scm that pyproject.toml pins, and hand it to the build.
pin=$(sed -n 's/.*"setuptools-scm==\([^"]*\)".*/\1/p' pyproject.toml)
version=$(uv run --quiet --no-project --with "setuptools-scm==$pin" python -I -m setuptools_scm)
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLC_CHAKRA="$version" uv build --quiet --wheel --out-dir "$work/dist" "$source"
wheel=$(echo "$work"/dist/*.whl)
uv venv --quiet "$work/venv"
uv pip install --quiet --python "$python" "$wheel"

# Every python call below uses -I (isolated): without it Python also looks for packages and metadata in the current
# directory, and a stale *.egg-info in the repository root would win over the wheel that is being checked.

# 1. The wheel holds chakra.version, the protobuf modules, their stubs and the .proto files, and no gRPC modules.
listing=$("$python" -I -m zipfile -l "$wheel")
for file in chakra/version/__init__.py chakra/schema/protobuf/et_def_pb2.py chakra/schema/protobuf/storage_pb2.py \
    chakra/schema/protobuf/et_def_pb2.pyi chakra/schema/protobuf/storage_pb2.pyi \
    chakra/schema/protobuf/et_def.proto chakra/schema/protobuf/storage.proto; do
    if ! grep -qF "$file" <<<"$listing"; then
        echo "wheel_check: $file is missing from the wheel" >&2
        exit 1
    fi
done
# Every module under src/capture is in the wheel. The wheel holds it as chakra/src/capture/...
while IFS= read -r file; do
    if ! grep -qF "chakra/$file" <<<"$listing"; then
        echo "wheel_check: chakra/$file is missing from the wheel" >&2
        exit 1
    fi
done < <(git ls-files --cached --others --exclude-standard 'src/capture/*.py')
if grep -q "_pb2_grpc.py" <<<"$listing"; then
    echo "wheel_check: the wheel holds a *_pb2_grpc.py module" >&2
    exit 1
fi

# 1b. The wheel METADATA and chakra.version.__version__ have the version setuptools-scm works out for this checkout.
metadata_version=$("$python" -I -c "from importlib.metadata import version; print(version('mlc-chakra'))")
module_version=$("$python" -I -c "from chakra.version import __version__; print(__version__)")
if [ "$metadata_version" != "$version" ] || [ "$module_version" != "$version" ]; then
    echo "wheel_check: expected $version, METADATA says $metadata_version, __version__ is $module_version" >&2
    exit 1
fi

# 2. Import the generated modules with the newest protobuf, then with the lowest one that pyproject.toml allows.
check='import chakra.schema.protobuf.et_def_pb2, chakra.schema.protobuf.storage_pb2'
"$python" -I -c "$check"
floor=$("$python" -I scripts/protobuf_floor.py)
uv pip install --quiet --python "$python" "protobuf==$floor"
"$python" -I -c "$check"

# 3. The capture marks import without torch (torch is the optional "capture" extra, and it is not installed here).
# The wheel declares that extra, and its metadata passes twine.
"$python" -I -c "import importlib.util; assert importlib.util.find_spec('torch') is None, 'torch is installed'"
"$python" -I -c "import chakra.src.capture.storage.marks"
"$python" -I -c "import sys; from importlib.metadata import metadata; sys.exit(0 if 'capture' in (metadata('mlc-chakra').get_all('Provides-Extra') or []) else 1)" || {
    echo "wheel_check: the wheel does not declare the extra capture" >&2
    exit 1
}
twine_output=$(uv run --frozen --isolated --only-group dev twine check --strict "$wheel" 2>&1) || {
    echo "$twine_output" >&2
    echo "wheel_check: twine check fails on the wheel" >&2
    exit 1
}

# 4. The commands start. With no arguments, argparse exits with 2.
for command in chakra_trace_link chakra_converter chakra_jsonizer chakra_timeline_visualizer chakra_visualizer; do
    "$work/venv/bin/$command" >/dev/null 2>&1 || [ $? -eq 2 ] || {
        echo "wheel_check: $command does not start" >&2
        exit 1
    }
done
echo "wheel_check: the wheel $version is complete and works with protobuf $floor and the newest protobuf"

# 4. A wheel built at a tag. The build above gets its version from a variable, so it skips the real path: git tag,
# then setuptools-scm, then the wheel name and METADATA. Build again in a new git repository with one annotated tag.
# v1.2.3 is a throwaway number. It never leaves $work. The build above wrote into $source, so copy the files again.
tagged="$work/tagged"
copy_checkout "$tagged" --cached  # what git tracks, as a release build sees it: the sdist takes its files from git
# The settings of the caller must not reach this build: a git hook sets GIT_INDEX_FILE, a global git config can sign
# commits, and a pretend version hides the tag.
isolated=(env -u GIT_DIR -u GIT_WORK_TREE -u GIT_INDEX_FILE -u SETUPTOOLS_SCM_PRETEND_VERSION
    -u SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLC_CHAKRA GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1)
tagged_git() {
    "${isolated[@]}" git -C "$tagged" -c commit.gpgsign=false -c tag.gpgsign=false -c user.name=wheel_check \
        -c user.email=wheel_check@localhost "$@"
}
tagged_git init -q
tagged_git add -A
tagged_git commit -q -m "wheel_check: the commit to tag"
tagged_git tag -a v1.2.3 -m v1.2.3
# Build as the release workflow does: the sdist from git, then the wheel from the sdist. Check them as it does.
echo "wheel_check: build the sdist and the wheel at the tag v1.2.3, with no pretend version"
"${isolated[@]}" uv build --quiet --out-dir "$work/tagged-dist" "$tagged" || {
    echo "wheel_check: the build at tag v1.2.3 failed. setuptools-scm must read the version from the tag v1.2.3" >&2
    exit 1
}
"${isolated[@]}" scripts/check_dist.sh "$work/tagged-dist" 1.2.3
