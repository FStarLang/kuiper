#!/usr/bin/env bash

# Assemble a self-contained Kuiper binary package.
#
# The package is a ready-to-use Kuiper tree bundling:
#   - the F* toolchain (inst/), prebuilt
#   - Z3, bundled where F* expects it (inst/lib/fstar/z3-<version>/bin/z3)
#   - a pinned clang-format executable (inst/bin/clang-format)
#   - the verified Kuiper library (obj/*.checked) and its extraction plugin
#   - all sources, headers, scripts and makefiles needed to write, verify,
#     extract, and compile new kernels.
#
# It is modeled on F*'s .scripts/{bin-install,mk-package}.sh.
#
# Prerequisites (run `make prepare && make verify extract-all` first):
#   - inst/bin/fstar.exe exists
#   - obj/*.checked exist (verified library)
#   - extraction/out/KuiperCustard.so (or .cmxs, for an OCaml fstar.exe) exists
#     (plugin)
#
# Usage:
#   scripts/mk-package.sh [OUTPUT_BASENAME]
#
# The output archive is <OUTPUT_BASENAME>.tar.gz. If OUTPUT_BASENAME is not
# given, it defaults to kuiper$KUIPER_TAG, where KUIPER_TAG defaults to
# -$(uname -s)-$(uname -m), e.g. kuiper-Linux-x86_64.tar.gz.
#
# Environment:
#   KUIPER_TAG            Suffix for the default basename (default -<kernel>-<arch>)
#   KUIPER_PACKAGE_Z3     If "false", do not bundle Z3.
#   Z3_VERSION            Z3 version to bundle (default from .z3-version)
#   CLANG_FORMAT_VERSION  clang-format version to bundle (default 19.1.7)

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

KERNEL="$(uname -s)"
ARCH="$(uname -m)"
Z3_VERSION="${Z3_VERSION:-$(cat .z3-version)}"
CLANG_FORMAT_VERSION="${CLANG_FORMAT_VERSION:-19.1.7}"

# Default tag and basename
KUIPER_TAG="${KUIPER_TAG:--$KERNEL-$ARCH}"
BASENAME="${1:-kuiper$KUIPER_TAG}"

CURL="curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors"

msg() { printf '>>> %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

# --- Sanity checks --------------------------------------------------------

[ -x inst/bin/fstar.exe ] || die "inst/bin/fstar.exe not found. Run 'make prepare' first."
[ -x inst/bin/clang-format ] || die "inst/bin/clang-format not found. Run 'make prepare' first."
formatter_version="$(inst/bin/clang-format --version)"
[ "$formatter_version" = "clang-format version $CLANG_FORMAT_VERSION" ] || \
  die "expected clang-format $CLANG_FORMAT_VERSION, found: $formatter_version"
PLUGIN=
for f in extraction/out/KuiperCustard.so extraction/out/KuiperCustard.cmxs; do
  [ -f "$f" ] && { PLUGIN=$f; break; }
done
[ -n "$PLUGIN" ]          || die "extraction plugin ($PLUGIN) not found. Run 'make prepare' first."
if ! ls obj/*.checked >/dev/null 2>&1; then
  die "no obj/*.checked files found. Run 'make verify' first."
fi

# --- Staging directory ----------------------------------------------------

STAGE="$(mktemp -d --tmpdir kuiper-pkg.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/kuiper"
mkdir -p "$PKG"

msg "Staging Kuiper package in $PKG"

# --- Toolchain (F* + clang-format) ---------------------------------------

msg "Copying toolchain (inst/)"
cp -a inst "$PKG/inst"

# --- Z3 -------------------------------------------------------------------

bundle_z3() {
  local ver="$1" dest="$PKG/inst/lib/fstar"
  # F*'s nightly package already ships it (and other versions, which Kuiper
  # does not use).
  if [ -x "$dest/z3-$ver/bin/z3" ]; then
    msg "Bundling Z3 $ver from the F* package"
    find "$dest" -mindepth 1 -maxdepth 1 -name 'z3-*' ! -name "z3-$ver" -exec rm -rf {} +
    install -m0755 "$dest/z3-$ver/bin/z3" "$PKG/inst/bin/z3-$ver"
    return
  fi
  local url base
  case "$KERNEL-$ARCH-$ver" in
    Linux-x86_64-4.13.3)   url="https://github.com/Z3Prover/z3/releases/download/z3-4.13.3/z3-4.13.3-x64-glibc-2.35.zip" ;;
    Linux-aarch64-4.13.3|Linux-arm64-4.13.3)
                           url="https://github.com/Z3Prover/z3/releases/download/z3-4.13.3/z3-4.13.3-arm64-glibc-2.34.zip" ;;
    Darwin-x86_64-4.13.3)  url="https://github.com/Z3Prover/z3/releases/download/z3-4.13.3/z3-4.13.3-x64-osx-13.7.zip" ;;
    Darwin-arm64-4.13.3|Darwin-aarch64-4.13.3)
                           url="https://github.com/Z3Prover/z3/releases/download/z3-4.13.3/z3-4.13.3-arm64-osx-13.7.zip" ;;
    # The wheel's standalone executable also supports Ubuntu 22.04.
    Linux-x86_64-5.3.0)   url="https://github.com/Z3Prover/z3/releases/download/z3-5.3.0/z3_solver-5.3.0.0-py3-none-manylinux_2_27_x86_64.whl" ;;
    Linux-aarch64-5.3.0|Linux-arm64-5.3.0)
                           url="https://github.com/Z3Prover/z3/releases/download/z3-5.3.0/z3-5.3.0-arm64-glibc-2.38.zip" ;;
    Darwin-x86_64-5.3.0)  url="https://github.com/Z3Prover/z3/releases/download/z3-5.3.0/z3-5.3.0-x64-osx-13.3.zip" ;;
    Darwin-arm64-5.3.0|Darwin-aarch64-5.3.0)
                           url="https://github.com/Z3Prover/z3/releases/download/z3-5.3.0/z3-5.3.0-arm64-osx-13.3.zip" ;;
    *) die "no known Z3 $ver download for $KERNEL-$ARCH. Set KUIPER_PACKAGE_Z3=false to skip." ;;
  esac

  msg "Bundling Z3 $ver from $url"
  local tmp; tmp="$(mktemp -d)"
  base="$(basename "$url")"
  $CURL "$url" -o "$tmp/$base"
  mkdir -p "$dest/z3-$ver"
  case "$base" in
    *.whl)
      mkdir -p "$dest/z3-$ver/bin"
      unzip -p "$tmp/$base" "z3_solver-$ver.0.data/data/bin/z3" > "$dest/z3-$ver/bin/z3"
      chmod +x "$dest/z3-$ver/bin/z3"
      $CURL "https://raw.githubusercontent.com/Z3Prover/z3/z3-$ver/LICENSE.txt" -o "$dest/z3-$ver/LICENSE.txt"
      ;;
    *)
      ( cd "$tmp" && unzip -q "$base" )
      cp -a "$tmp/${base%.zip}"/* "$dest/z3-$ver/"
      ;;
  esac
  # Also expose it next to the binaries for PATH-based discovery.
  install -m0755 "$dest/z3-$ver/bin/z3" "$PKG/inst/bin/z3-$ver"
  rm -rf "$tmp"
}

if [ "${KUIPER_PACKAGE_Z3:-}" != "false" ]; then
  bundle_z3 "$Z3_VERSION"
else
  msg "Skipping Z3 bundling (KUIPER_PACKAGE_Z3=false)"
fi

# --- Kuiper library and sources ------------------------------------------

msg "Copying Kuiper sources and verified library"
cp -a src         "$PKG/src"
cp -a include     "$PKG/include"
cp -a scripts     "$PKG/scripts"
cp -a test        "$PKG/test"
cp -a tuning      "$PKG/tuning" 2>/dev/null || true

# Only the checked files from obj/ (the verified library). Users regenerate
# .cu/.h themselves; shipping the checked files avoids re-verification.
mkdir -p "$PKG/obj"
cp -a obj/*.checked "$PKG/obj/"

# Extraction plugin: ship sources + only the built plugin.
mkdir -p "$PKG/extraction/out"
cp -a extraction/*.fst extraction/*.fsti extraction/*.json "$PKG/extraction/" 2>/dev/null || true
cp -a extraction/Makefile "$PKG/extraction/" 2>/dev/null || true
cp -a "$PLUGIN" "$PKG/extraction/out/"

# Build system and helpers.
cp -a Makefile verify.mk nvcc.mk custard.mk .common.mk .configure.mk .clang-format configure \
      fstar.sh "$PKG/"
# Keep an explicitly selected solver version consistent with verification.
printf '%s\n' "$Z3_VERSION" > "$PKG/.z3-version"
# Referenced by README.md for macOS packages; harmless on Linux ones.
cp -a setup-mac.sh "$PKG/" 2>/dev/null || true
cp -a Cfg.fst.config.json "$PKG/" 2>/dev/null || true
cp -a FOOTGUNS.txt "$PKG/" 2>/dev/null || true
# NOTE: .depend is intentionally NOT shipped: it records absolute paths from
# the build machine, so it is useless (and actively harmful) elsewhere. make
# regenerates it on first use via the rule in verify.mk.
# (.configure.output is likewise not shipped: it is host-specific and is
# regenerated by ./configure on first use.)

# --- Package-mode marker --------------------------------------------------
#
# The `.packaged` marker tells verify.mk that the toolchain/plugin ship
# prebuilt (see the ifeq ($(PACKAGED),) guards there). The touch files below
# are (re)created as the very last staging step so that make treats the
# toolchain and plugin as already up to date.

touch "$PKG/.packaged"

# Note, we used to strip binaries but that interferes with ocaml plugin
# dynlinking in MacOS. I'm just removing the strip, maybe could be restored
# at some point if we figure out how to keep the plugin working.

# --- Metadata -------------------------------------------------------------

commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
fstar_commit="$(git rev-parse HEAD:FStar 2>/dev/null || echo unknown)"
cat > "$PKG/BUILD_INFO" <<EOF
Kuiper binary package [https://github.com/FStarLang/kuiper]
Built:          $(date -u '+%Y-%m-%d %H:%M:%S UTC')
Platform:       $KERNEL-$ARCH
Kuiper commit:  $commit
F* commit:      $fstar_commit
Z3 version:     $Z3_VERSION
clang-format:   $CLANG_FORMAT_VERSION
EOF

cp -a scripts/README-package.md "$PKG/README.md" 2>/dev/null || \
  cp -a README.md "$PKG/README.md"

# --- Freshen toolchain markers (must be the newest files) -----------------
#
# Created last, in dependency order, so that `make` in the extracted package
# never tries to rebuild the toolchain or the plugin. (.depend is not shipped
# and is regenerated by the first `make`.)
touch "$PKG"/.fstar.src.touch "$PKG"/.fstar.touch
touch "$PKG"/.plugin.touch

# --- Tar it up ------------------------------------------------------------

OUT="$ROOT/$BASENAME.tar.gz"
rm -f "$OUT"
msg "Creating $OUT"
# -h resolves symlinks so the package is self-contained.
# COPYFILE_DISABLE keeps macOS's bsdtar from adding ._* AppleDouble entries.
COPYFILE_DISABLE=1 tar czhf "$OUT" -C "$STAGE" kuiper

msg "Done."
ls -l "$OUT"
