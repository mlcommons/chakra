#!/usr/bin/env bash
# Check the files that a release publishes: the sdist and the wheel of one version and nothing else, an sdist that holds
# only what builds the package, and a wheel that installs in a new environment and reports that version.
# Usage: scripts/check_dist.sh <dist-folder> <version>
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "usage: $0 <dist-folder> <version>" >&2
    exit 2
fi
dist=$1
version=$2
sdist="mlc_chakra-$version.tar.gz"
wheel="mlc_chakra-$version-py3-none-any.whl"

# Hidden files never ship: uv build writes a .gitignore here, and upload-artifact and the PyPI upload skip it.
found=$(find "$dist" -mindepth 1 -maxdepth 1 -not -name '.*' -exec basename {} \; | sort)
if [ "$found" != "$(printf '%s\n' "$wheel" "$sdist" | sort)" ]; then
    echo "check_dist: expected only $sdist and $wheel in $dist, found: $(echo "$found" | tr '\n' ' ')" >&2
    exit 1
fi

# The sdist keeps what MANIFEST.in lets through, plus the metadata that setuptools writes.
listing=$(tar -tzf "$dist/$sdist")
echo "check_dist: $sdist holds:"
echo "$listing"
# A version holds dots, and a local version a +. Match them as text.
prefix=${version//./\\.}
prefix="mlc_chakra-${prefix//+/\\+}"
allowed="^$prefix/(PKG-INFO|setup\.cfg|README\.md|LICENSE\.md|pyproject\.toml|setup\.py|(src|schema|mlc_chakra\.egg-info)/.*)?$"
rc=0
unexpected=$(grep -vE "$allowed" <<<"$listing") || rc=$?
if [ "$rc" -gt 1 ]; then
    echo "check_dist: failed to check $sdist listing (grep exited $rc)" >&2
    exit "$rc"
fi
if [ "$rc" -eq 0 ]; then
    echo "check_dist: $sdist holds files that do not build the package (see MANIFEST.in):" >&2
    echo "$unexpected" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
uv venv --quiet "$work/venv"
uv pip install --quiet --python "$work/venv/bin/python" "$dist/$wheel"
# -I and a folder outside the checkout: Python must find the installed package, not the source.
installed=$(cd "$work" && "$work/venv/bin/python" -I -c 'from importlib.metadata import version
from chakra.version import __version__
import chakra.schema.protobuf.et_def_pb2
print(version("mlc-chakra"), __version__)')
if [ "$installed" != "$version $version" ]; then
    echo "check_dist: $wheel installs, but METADATA and chakra.version.__version__ say $installed, not $version" >&2
    exit 1
fi
echo "check_dist: $wheel installs in a new environment and reports $version"
