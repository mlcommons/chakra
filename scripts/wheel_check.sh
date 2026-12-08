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

# Build from a clean copy of the files that git tracks or could add, as CI builds from a clean checkout. A stale
# build/ folder (setuptools reuses it) cannot leak into the wheel, and the repository stays clean.
copy_checkout() {
    while IFS= read -r -d '' file; do
        if [ -f "$file" ]; then
            mkdir -p "$1/$(dirname "$file")"
            cp -p "$file" "$1/$file"
        fi
    done < <(git ls-files -z --cached --others --exclude-standard)
}
source="$work/source"
copy_checkout "$source"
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
    if ! grep -q "$file" <<<"$listing"; then
        echo "wheel_check: $file is missing from the wheel" >&2
        exit 1
    fi
done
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
floor=$("$python" -I -c "import re; from importlib.metadata import requires; print(next(re.search(r'>=([0-9.]+)', r).group(1) for r in requires('mlc-chakra') if r.startswith('protobuf')))")
uv pip install --quiet --python "$python" "protobuf==$floor"
"$python" -I -c "$check"

# 3. The commands start. With no arguments, argparse exits with 2.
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
copy_checkout "$tagged"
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
echo "wheel_check: build a wheel at the tag v1.2.3, with no pretend version"
"${isolated[@]}" uv build --quiet --wheel --out-dir "$work/tagged-dist" "$tagged" || {
    echo "wheel_check: the build at tag v1.2.3 failed. setuptools-scm must read the version from the tag v1.2.3" >&2
    exit 1
}
tagged_wheel=$(echo "$work"/tagged-dist/*.whl)
echo "wheel_check: built $(basename "$tagged_wheel")"
# Read the headers only. The README is the body of the METADATA file and may hold a line that starts with "Version: ".
metadata=$("$python" -I -c 'import email, sys, zipfile
wheel = zipfile.ZipFile(sys.argv[1])
headers = email.message_from_bytes(wheel.read(next(n for n in wheel.namelist() if n.endswith(".dist-info/METADATA"))))
print("Name: " + headers["Name"] + "\nVersion: " + headers["Version"])' "$tagged_wheel")
echo "$metadata"
if [ "$(basename "$tagged_wheel")" != "mlc_chakra-1.2.3-py3-none-any.whl" ] ||
    [ "$metadata" != $'Name: mlc-chakra\nVersion: 1.2.3' ]; then
    echo "wheel_check: the wheel at tag v1.2.3 must be mlc_chakra-1.2.3-py3-none-any.whl with Version: 1.2.3" >&2
    exit 1
fi
uv venv --quiet "$work/tagged-venv"
uv pip install --quiet --python "$work/tagged-venv/bin/python" "$tagged_wheel"
tagged_version=$(cd "$work" && "$work/tagged-venv/bin/python" -I -c \
    "import chakra; from chakra.version import __version__; print(__version__)")
if [ "$tagged_version" != "1.2.3" ]; then
    echo "wheel_check: the wheel at tag v1.2.3 installs, but chakra.version.__version__ is $tagged_version" >&2
    exit 1
fi
echo "wheel_check: the wheel at tag v1.2.3 imports in a new environment, and __version__ is 1.2.3"
