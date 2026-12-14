#!/usr/bin/env bash
# Decide whether the release workflow releases a commit of main, and say why. It writes release=true or release=false
# to $GITHUB_OUTPUT, or to stdout outside GitHub Actions. Every required check of the repository's ruleset must have
# passed on the commit, and then:
# - a commit with a version tag is released unless that tag has a GitHub release, which the workflow creates last. This
#   finishes a run that failed after the tag was pushed, and covers the first release, tagged by hand;
# - a commit without one is released when no newer version tag contains it and a packaged file changed since the newest
#   version tag.
# Usage: REPO=owner/name SHA=<commit> scripts/release_gate.sh
# Run it in a full clone (all history and tags). It calls `gh api` and `gh release` (GH_TOKEN).
set -euo pipefail

if [ -z "${REPO:-}" ] || [ -z "${SHA:-}" ]; then
    echo "usage: REPO=owner/name SHA=<commit> $0" >&2
    exit 2
fi

pattern='^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$'
# What the sdist holds (what git tracks, less what MANIFEST.in takes out), and MANIFEST.in itself. A merge that changes
# none of these publishes nothing.
packaged=(src schema README.md LICENSE.md pyproject.toml setup.py MANIFEST.in)

decide() {
    echo "release=$1" >>"${GITHUB_OUTPUT:-/dev/stdout}"
    echo "$2"
    exit 0
}

sha=$(git rev-parse --verify "$SHA^{commit}")
own=$(git tag --points-at "$sha" --list 'v*' --sort=-v:refname | grep -E "$pattern" | head -n 1 || true)
if [ -n "$own" ]; then
    newest=$own
else
    for tag in $(git tag --contains "$sha" --list 'v*' | grep -E "$pattern" || true); do
        decide false "$tag is newer and contains $sha, so $sha is released already"
    done
    newest=$(git tag --merged "$sha" --list 'v*' --sort=-v:refname | grep -E "$pattern" | head -n 1 || true)
fi
# PyPI has 1.0.0 already, so a 0.x tag is never released.
if [ -z "$newest" ] || [ "${newest%%.*}" = v0 ]; then
    decide false "The newest version tag is ${newest:-missing}. A maintainer tags the first release by hand."
fi
if [ -n "$own" ]; then
    if gh release view "$own" --repo "$REPO" >/dev/null 2>&1; then
        decide false "$own has a GitHub release, so $sha is released already"
    fi
    reason="$sha has the tag $own and no GitHub release yet"
elif git diff --quiet "$newest" "$sha" -- "${packaged[@]}"; then
    decide false "No packaged file changed since $newest"
else
    reason="Packaged files changed since $newest"
fi

# Only the repository's own required checks: the organization's CLA check runs on pull requests, never on main.
# They are read as check runs, which GitHub Actions jobs report. A check reported as a commit status would never pass.
required=$(gh api "repos/$REPO/rules/branches/main" --jq ".[] | select(.type == \"required_status_checks\" \
and .ruleset_source == \"$REPO\") | .parameters.required_status_checks[].context")
if [ -z "$required" ]; then
    echo "::error::The ruleset of $REPO requires no checks on main, so nothing shows that $sha works."
    exit 1
fi
runs=$(gh api --paginate "repos/$REPO/commits/$sha/check-runs?per_page=100" \
    --jq '.check_runs[] | [.name, .status, (.conclusion // "")] | @tsv')
while IFS= read -r check; do
    run=$(awk -F '\t' -v name="$check" '$1 == name { print $2 " " $3; exit }' <<<"$runs")
    case "$run" in
    "completed success" | "completed neutral" | "completed skipped") ;;
    "") decide false "The required check '$check' has not run on $sha yet" ;;
    completed*) decide false "The required check '$check' ended with ${run#completed } on $sha" ;;
    *) decide false "The required check '$check' is still running on $sha" ;;
    esac
done <<<"$required"

decide true "$reason, and every required check passed on $sha"
