#!/usr/bin/env bash
# Tag a commit of main with the next version vX.Y.Z. setuptools-scm reads the version from these tags.
# A pull request labelled "major" or "minor" raises that part of the version; any other change raises the patch number.
# Every pull request merged since the newest tag counts, so a label is not lost when merges share one workflow run.
# Usage: REPO=owner/name SHA=<commit> [PUSH=false] scripts/tag_version.sh
# Run it in a full clone (all history and tags). It reads the labels with `gh api` (GH_TOKEN) and pushes the tag to
# origin. With PUSH=false it only creates the tag, so the release workflow can check what it builds before pushing.
set -euo pipefail

if [ -z "${REPO:-}" ] || [ -z "${SHA:-}" ]; then
    echo "usage: REPO=owner/name SHA=<commit> $0" >&2
    exit 2
fi

pattern='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'

if git tag --points-at "$SHA" | grep -qE "$pattern"; then
    echo "$SHA already has a version tag"
    exit 0
fi

newest=$(git tag --merged "$SHA" --list 'v*' --sort=-v:refname | grep -E "$pattern" | head -n 1 || true)
if [ -z "$newest" ]; then
    echo "::error::No vX.Y.Z tag is reachable from $SHA. A maintainer has to create the first one."
    exit 1
fi
IFS=. read -r major minor patch <<<"${newest#v}"
# PyPI already has 1.0.0, so a version below it must never be tagged.
if [ "$major" -lt 1 ]; then
    echo "::error::The newest tag is $newest, below the 1.0.0 already on PyPI. A maintainer has to tag the first release by hand."
    exit 1
fi

bump="patch"
for commit in $(git rev-list --first-parent "$newest..$SHA"); do
    # Only the pull request that was merged as this commit: the API also lists open ones whose branch contains it.
    labels=$(gh api "repos/$REPO/commits/$commit/pulls" \
        --jq "[.[] | select(.merged_at != null and .merge_commit_sha == \"$commit\") | .labels[].name] | join(\" \")")
    case " $labels " in
    *" major "*) bump="major" ;;
    *" minor "*) [ "$bump" = major ] || bump="minor" ;;
    esac
done

case "$bump" in
major) new="$((major + 1)).0.0" ;;
minor) new="$major.$((minor + 1)).0" ;;
patch) new="$major.$minor.$((patch + 1))" ;;
esac
echo "$newest -> v$new ($bump)"

git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    tag -a "v$new" -m "Version $new" "$SHA"
if [ "${PUSH:-true}" != false ]; then
    git push origin "refs/tags/v$new"
fi
