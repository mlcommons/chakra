#!/usr/bin/env bash
# Decide whether the release workflow releases a commit of main, and say why. It writes release=true or release=false
# to $GITHUB_OUTPUT, or to stdout outside GitHub Actions. A commit is released when no newer version tag contains it,
# either it has a version tag already (a rerun, or the first release tagged by hand) or a packaged file changed since
# the newest version tag, and every required check of the repository's ruleset passed on it.
# Usage: REPO=owner/name SHA=<commit> scripts/release_gate.sh
# Run it in a full clone (all history and tags). It reads the ruleset and the check runs with `gh api` (GH_TOKEN).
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
for tag in $(git tag --contains "$sha" --list 'v*' | grep -E "$pattern" || true); do
    if [ "$(git rev-parse "$tag^{commit}")" != "$sha" ]; then
        decide false "$tag is newer and contains $sha, so $sha is released already"
    fi
done

newest=$(git tag --merged "$sha" --list 'v*' --sort=-v:refname | grep -E "$pattern" | head -n 1 || true)
# PyPI has 1.0.0 already, so a 0.x tag is never released.
if [ -z "$newest" ] || [ "${newest%%.*}" = v0 ]; then
    decide false "The newest version tag is ${newest:-missing}. A maintainer tags the first release by hand."
fi
if [ "$(git rev-parse "$newest^{commit}")" = "$sha" ]; then
    reason="$sha has the tag $newest: release it"
else
    if git diff --quiet "$newest" "$sha" -- "${packaged[@]}"; then
        decide false "No packaged file changed since $newest"
    fi
    reason="Packaged files changed since $newest"
fi

# Only the repository's own required checks: the organization's CLA check runs on pull requests, never on main.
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
