#!/usr/bin/env bash
# Install into PREFIX (default: inst) the F* nightly binary package built from
# exactly COMMIT, by default the commit the FStar submodule is pinned to.
#
# F* publishes a nightly of its master branch to FStarLang/FStar-nightly,
# tagged nightly-YYYY-MM-DD.  This finds the tag whose commit is COMMIT, so it
# fails for a commit that had no nightly: pin the submodule to one (see
# try-rebase.sh), or build F* from source with `make FSTAR_FROM_SOURCE=1`.
#
# Usage: scripts/get-fstar-nightly.sh [COMMIT [PREFIX]]

set -euo pipefail

NIGHTLY_REPO=${FSTAR_NIGHTLY_REPO:-https://github.com/FStarLang/FStar-nightly}

die() { echo "get-fstar-nightly: $*" >&2; exit 1; }

# The commit in the index, so that a staged submodule bump is honoured without
# the submodule being checked out.
COMMIT=${1:-$(git rev-parse :FStar)}
PREFIX=${2:-inst}

TAG=$(git ls-remote --tags "$NIGHTLY_REPO" 'nightly-*' \
        | awk -v c="$COMMIT" '$1 == c { sub("refs/tags/", "", $2); print $2 }' \
        | grep -E '^nightly-[0-9]{4}-[0-9]{2}-[0-9]{2}$' | sort | tail -n1 || true)
[ -n "$TAG" ] || die "no F* nightly for commit $COMMIT.
Pin the FStar submodule to a nightly's commit, or build F* from source with
  make FSTAR_FROM_SOURCE=1"

ASSET="fstar-$(uname -s)-$(uname -m).tar.gz"
URL="$NIGHTLY_REPO/releases/download/$TAG/$ASSET"
echo "Installing F* $TAG ($COMMIT) into $PREFIX"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -fsSL --retry 3 -o "$TMP/fstar.tar.gz" "$URL" || die "could not download $URL"
tar xzf "$TMP/fstar.tar.gz" -C "$TMP"
[ -x "$TMP/fstar/bin/fstar.exe" ] || die "$ASSET has no fstar/bin/fstar.exe"

# Replace a previous F* install, but keep what else is in PREFIX (the pinned
# clang-format).
mkdir -p "$PREFIX"
rm -rf "$PREFIX/lib/fstar" "$PREFIX/bin/fstar.exe"
cp -a "$TMP/fstar/." "$PREFIX/"
# The archive's mtimes predate whatever was built with the previous F*.
touch "$PREFIX/bin/fstar.exe"

"$PREFIX/bin/fstar.exe" --version | grep -q "^commit=$COMMIT" \
  || die "the installed fstar.exe does not report commit $COMMIT"
