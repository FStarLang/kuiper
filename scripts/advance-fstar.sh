#!/bin/bash
#
# Pin F* (fstar-commit) to the newest commit that F* published a nightly
# binary package of: that is what the build downloads
# (scripts/get-fstar-nightly.sh), so it is as far as the pin can advance.

set -euo pipefail
cd "$(dirname "$0")/.."

NIGHTLY_REPO=${FSTAR_NIGHTLY_REPO:-https://github.com/FStarLang/FStar-nightly}

tag=$(git ls-remote --tags "$NIGHTLY_REPO" 'nightly-*' \
	| awk '{ sub("refs/tags/", "", $2); print $2 }' \
	| grep -E '^nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}$' | sort | tail -n1)
target=$(git ls-remote "$NIGHTLY_REPO" "refs/tags/$tag" | cut -f1)
[ -n "$target" ] || { echo "advance-fstar.sh: no nightly tag found" >&2; exit 1; }

echo "F*: $(tr -d '[:space:]' < fstar-commit) -> $target ($tag)"
echo "$target" > fstar-commit
