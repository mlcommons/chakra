#!/usr/bin/env bash
# Create the GitHub release for the version tag on a commit of main. GitHub writes the notes from the titles of the
# pull requests merged since the previous version tag, grouped by label as .github/release.yml says.
# Usage: REPO=owner/name SHA=<commit> scripts/create_release.sh
# Run it in a full clone (all history and tags) after scripts/tag_version.sh. It calls `gh release` (GH_TOKEN).
set -euo pipefail

if [ -z "${REPO:-}" ] || [ -z "${SHA:-}" ]; then
    echo "usage: REPO=owner/name SHA=<commit> $0" >&2
    exit 2
fi

pattern='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'

tag=$(git tag --points-at "$SHA" --list 'v*' --sort=-v:refname | grep -E "$pattern" | head -n 1 || true)
if [ -z "$tag" ]; then
    echo "::error::$SHA has no vX.Y.Z tag, so there is nothing to release."
    exit 1
fi

# A rerun of the workflow finds the release that the first run made.
if gh release view "$tag" --repo "$REPO" >/dev/null 2>&1; then
    echo "$tag already has a release"
    exit 0
fi

# Without a start tag GitHub starts from the latest release, which can be far older than the previous version tag.
previous=$(git tag --merged "$SHA^" --list 'v*' --sort=-v:refname 2>/dev/null | grep -E "$pattern" | head -n 1 || true)
args=(--repo "$REPO" --verify-tag --title "$tag" --generate-notes)
if [ -n "$previous" ]; then
    args+=(--notes-start-tag "$previous")
fi

echo "Releasing $tag (changes since ${previous:-the first commit})"
gh release create "$tag" "${args[@]}"
