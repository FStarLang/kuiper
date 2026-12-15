# Kuiper: GPU Kernel Verification in Pulse

[![CI](https://github.com/FStarLang/kuiper/actions/workflows/ci.yml/badge.svg)](https://github.com/FStarLang/kuiper/actions/workflows/ci.yml)

Kuiper is a language for safe and verified efficient CPU/GPU programming.  It
builds over F* and Pulse to provide a language based on dependent types and
separation logic to model the intricacies of GPU programming.  All Kuiper
programs are by construction safe, data-race free, and optionally verified to be
functionally correct.

Several GPU features are supported by Kuiper, including: shared memory,
barriers, atomics, vectorized memory operations, and tensor cores. Kuiper also
safely models CPU-GPU interaction via a notion of located resources, as well as
asynchronous kernels launches.

There are also libraries to make programming with matrices more convenient, by,
e.g., abstracting layouts and matrix tiling. This allows most algorithms to be
written in "layout-polymorphic" style, where they can later be instantiated to
any layout of choice.

Kuiper currently only generates CUDA code.

**NOTE**: Some modules are still work in progress and therefore
contain admitted proofs.

## Publications

- **Kuiper: Correct and Efficient GPU Programming with Dependent Types and Separation Logic**
*Guido Martínez, Bastian Köpcke, Jonáš Fiala, Gabriel Ebner, Tahina Ramananandro, Michel Steuwer, Tyler Sorensen, Nikhil Swamy*.
PLDI 2026. https://doi.org/10.1145/3808280

- **The Next Frontier for AI-Generated Kernels: Correctness**
*Guido Martínez, Tyler Sorensen*.
PAgE 2026. https://doi.org/10.1145/3819802.3820580. See related repository: https://github.com/mtzguido/kuiperbench

## Using Verified Kernels

You can find the current set of verified kernels in the `dist/` directory, which
contains only the resulting CUDA code. This snapshot is updated routinely from
the verified kernels in `src/`, but may at times be slightly stale.

There are test drivers for some of these files in `test/`. You also need to
include the relevant Kuiper header files in `include/`.

## Installing a binary package

If you want to *write and build your own kernels* without compiling the whole
toolchain from source, install a prebuilt Kuiper package. Each package is a
self-contained tree bundling F\*, Karamel, Z3, a pinned `clang-format`, and the
verified Kuiper library — everything needed to verify, extract, and compile new
kernels. Nightly packages are published as prereleases (tagged `nightly-*`) on
this repository's
[Releases page](https://github.com/FStarLang/kuiper/releases).

The `install-kuiper.sh` script autodetects your OS and architecture:

```bash
# Latest nightly into ~/.local/kuiper, linking binaries into ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/FStarLang/kuiper/main/scripts/install-kuiper.sh \
  | bash -s -- --nightly

# Or, from a checkout:
./scripts/install-kuiper.sh --nightly            # latest nightly
./scripts/install-kuiper.sh --nightly --list     # list available nightlies
./scripts/install-kuiper.sh --dest ~/kuiper      # custom location
./scripts/install-kuiper.sh --help               # all options
```

Then work inside the installed tree (no OPAM/OCaml needed — only `nvcc` if you
want to compile; the pinned CUDA formatter is bundled):

```bash
cd ~/.local/kuiper
make -j$(nproc)                                  # verify + extract everything
./fstar.sh src/examples/Kuiper.Example.Add.fst   # verify a single file
clang-format --version                           # bundled, pinned formatter
```

See the package's own `README.md` for how to add and build a new kernel.

Packages are produced by `make -j$(nproc) package` (see `scripts/mk-package.sh`)
and built nightly by `.github/workflows/nightly-build.yml`.

To build and publish an extra package, open **Actions → Build Kuiper package →
Run workflow**, set `ref` to the branch, tag, or commit to build, and enter a
unique release `tag`. Or use the GitHub CLI:

```bash
gh workflow run package.yml -f ref=main -f tag=nightly-2026-09-09-extra
```

This publishes all three platform packages as a prerelease under that exact tag,
pointing to the commit built. Use a fresh tag for each publication; existing
releases are not replaced. Leave `tag` empty to only upload workflow artifacts.
The daily nightly schedule continues as before.

### Seeding a source checkout from a package

If you have a source checkout and want to iterate on it *without* building the
F\*/Karamel toolchain and re-verifying the whole library from scratch, seed it
from a nightly package:

```bash
./scripts/seed-from-nightly.sh -j$(nproc)   # seed from the latest nightly, then verify
./scripts/seed-from-nightly.sh --tarball kuiper-Linux-x86_64.tar.gz
./scripts/seed-from-nightly.sh --no-build   # seed only, don't run make
./scripts/seed-from-nightly.sh --help       # all options
```

By default, the script runs `make verify` in parallel after seeding. Use
`--target all` for a full build, or `--no-build` followed by `make
-skj$(nproc)` to choose the build flags yourself. Seed before starting a build:
the script replaces `inst/` and the extraction plugin.

This copies the prebuilt toolchain (`inst/`), the extraction plugin, and the
verified library (`obj/*.checked`) out of the package, marks the tree as
`.packaged`, and adjusts timestamps so a subsequent `make` re-verifies **only
the files whose sources differ from the package** (and whatever transitively
depends on them). Files matching the package are reused as-is, so a clean
checkout verifies almost instantly.

> The script leaves a `.packaged` marker behind; `make` will then treat the
> bundled toolchain and extraction plugin as prebuilt. Remove it
> (`rm .packaged`) to go back to full from-source builds, including when
> changing F\*, Karamel, or `extraction/`.

## Getting Started (from source)

### devcontainer (codespace)

The easiest way to get started is via the devcontainer. Open the repository in a
GitHub Codespace or in VS Code with the Dev Containers extension. The container
includes OCaml, OPAM, and Z3 pre-installed.

Once the container starts, submodules are fetched automatically. You then need to
build F\* and Karamel:

```bash
eval $(opam env)
make prepare       # builds F*/Karamel and installs clang-format (~10 min with -j)
```

The [F\* VS Code extension](https://github.com/FStarLang/fstar-vscode-assistant/)
is included. Use `Ctrl+.` to verify the file at the cursor position.

### Requirements
- OCaml 5.4.0, OPAM, and some packages. (Other OCaml versions may work, but this is the one we test, YMMV.)
- Z3 version 5.3.0 (pinned in `.z3-version`)
- `curl` and Python 3 (to install the pinned `clang-format`)
- NVCC (if you wish to _compile_ the kernels)
- An Nvidia GPU (if you wish to _run_ the kernels)

### Manual Setup

First, clone the Kuiper repository with submodules:
```bash
git clone https://github.com/FStarLang/kuiper
cd kuiper
git submodule update --init --recursive
```

You can use a script provided by F* to set up Z3 in your system:
```
sudo ./FStar/.scripts/get_fstar_z3.sh /usr/local/bin
```
otherwise, you can grab Z3 5.3.0 from [its
releases](https://github.com/Z3Prover/z3/releases/tag/z3-5.3.0) and make it
available in your PATH (as `z3` or `z3-5.3.0`).

If you do not have OCaml 5.4.0 installed, you can run the following commands
to set it up.
```
sudo apt-get install opam
opam init --compiler=5.4.0
```
Then make sure the necessary packages are installed:
```
opam install batteries zarith stdint yojson dune menhir menhirLib pprint sedlex ppxlib process ppx_deriving ppx_deriving_yojson memtrace visitors uucp wasm fix mtime
```

### Building

For a fresh checkout, consider [seeding from a nightly package](#seeding-a-source-checkout-from-a-package)
to reuse verified build artifacts. The steps below build the toolchain from source.

Kuiper includes F\* and Karamel as submodules. First, build them:

```bash
eval $(opam env)
make prepare -j$(nproc)
```

Then build Kuiper itself:

```bash
make -j$(nproc)    # verify all files, extract to CUDA, compile tests
```

This will verify every file in `src/`, build the extraction plugin, extract all
examples into CUDA files, and (if `nvcc` is available) build the test drivers.
All build artifacts go into `obj/`. On a modern machine (e.g., AMD 7950X with
`-j32`), verification takes roughly 10 minutes wall-clock.

There is a simple `./configure` script that detects if nvcc is installed, and
whether it supports tensor cores.  If nvcc is not installed, `make` will stop
after code generation. If tensor cores are not enabled, tensor core examples
will be skipped. You can edit `.configure.output` manually if need be.

Other useful targets:

| Target | Description |
|---|---|
| `make verify` | Verify only (no extraction or compilation) |
| `make minimal` | Verify + extract without TensorCore modules |
| `make test` | Run tests and compare against expected output |
| `make accept` | Accept current test output as new expected |
| `make dist` | Update the `dist/` snapshot from freshly extracted code |
| `make package` | Build a self-contained binary package (`kuiper-<os>-<arch>.tar.gz`) |
| `make lint` | Run C and F\* linters |
| `make list-admits` | Find any `admit`/`assume`/`magic` in source |
| `make wc` | Line counts for F\* source and generated CUDA |

To verify a single file:
```bash
./fstar.sh src/path/to/Module.fst
```

### Register-level BF16 tensor-core MMA

`Kuiper.TensorCore.MMA` exposes the specific
`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` operation on `sm_80` or newer.
It accepts strided row-major 16x16 BF16 A and column-major 16x8 BF16 B views,
with a row-major 16x8 FP32 accumulator. Layout offsets and leading dimensions
are preserved during extraction. This is a 32-thread operation, not WMMA's
opaque fragment layout or WGMMA's 128-thread operation.

All operations require the `gpu` capability. As with the existing tensor-core
interfaces, callers must arrange full-warp convergent participation with the
same operation sequence, matrix views and fill values, and publish input writes.
Those obligations are not proved by the capability. The interface adds no hidden
barrier or scalar fallback.

The hardware result is opaque and distinct from the other tensor-core
operations. Its real approximation is trusted; it does not equate unspecified
hardware accumulation/rounding behavior with a scalar FMA loop.

The extracted example covers multiplication and repeated accumulation through
nonzero-offset subtiles. Its regression compares with independent direct PTX
and an exact small-integer oracle, including two warps in a multidimensional
block, special values and untouched output padding:
`make -j$(nproc) NVCC_ARCH=sm_80 obj/Test_Kuiper_Example_TensorCore_MMA.test`.

`Kuiper.TensorCore.MMA.FP8` adds the FP8 forms
`mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32` on `sm_89` or newer
(`mma_sync_e4m3`, `mma_sync_e5m2`; A and B use the same format). A is a strided
row-major 16x32 view and B a strided column-major 32x8 view. They share the
FP32 accumulator fragment, so `fill`, `load_accum` and `store` above apply. Each
has its own opaque result (`emma_e4m3`, `emma_e5m2`) with the same real
approximation assumption. Its regression covers both formats against direct
PTX and an exact small-integer oracle, including subnormals, signed zeros,
infinities, NaNs, strided subtiles and untouched padding:
`make -j$(nproc) obj/Test_Kuiper_Example_TensorCore_MMA_FP8.test`.

### FP8 types

`Kuiper.Float8E4M3`, `Kuiper.Float8E5M2` and `Kuiper.Float8E8M0` model the
OCP FP8 formats and extract to CUDA's `__nv_fp8_e4m3`, `__nv_fp8_e5m2` and
`__nv_fp8_e8m0` (`include/kuiper/fp8.h`). E4M3 and E5M2 have the usual scalar
operations; each operation computes in FP32 and rounds to nearest-even once.
E4M3 has no infinity: out-of-range results saturate to ±448 (its `inf` constant
is a label for that value). E5M2 arithmetic overflows to infinity; casts into
E5M2 saturate to ±57344, matching `__NV_SATFINITE`. E8M0 is a scale type with
only bit conversions and casts to and from FP32.
`Kuiper.Float8.Casts` converts between the FP8 types and the other float types.
The regression checks every value and every pair of operands against a
bit-exact host reference, on host and device:
`make -j$(nproc) obj/Test_Kuiper_Example_Float8.test`.

### Project Structure

Kuiper source lives under `src/`. The core library (`src/lib/kuiper/`) provides
the DSL primitives: arrays, barriers, atomics, shared memory, tensor cores, and
separation-logic combinators. Supporting libraries handle matrix data structures
and layouts (`data/`), pure functional specifications (`spec/`), array views
(`views/`), and ghost utilities (`ghost/`).

Some kernels are written in highly-polymorphic style and later instantiated.
Modules in `src/lib/kernel/` are polymorphic over an element type `et` and perhaps
layouts, tile sizes, etc.  Modules in `src/klas/` are instantiations that
bind `et` to concrete types; these are what actually get extracted to CUDA.

Some kernels have a large number of instantiations, so we generate them via a
`.fst.sh` script. Any file with this extension gets run and piped into the
proper `.fst`.

Also:
- `extraction/`: contains the F* extraction plugin (Custard rules for Kuiper's primitives)
- `include/`: C/CUDA headers, needed to compile Kuiper code
- `test/`: CUDA test drivers with expected-output files
- `dist/`: a CUDA snapshot of the verified kernels
- `bench/`: benchmarking infrastructure
