# Kuiper — Agent Instructions

Kuiper is a DSL for programming and verifying safe GPU kernels, built on F\* and Pulse. Code is written in Pulse (a separation-logic language embedded in F\*), verified for properties like data race freedom and functional correctness, then extracted directly to CUDA by F*'s Custard backend.

For detailed guidance on writing, reviewing, and debugging Kuiper kernel code, see [`.github/agents/kuiper-kernel-expert.agent.md`](.github/agents/kuiper-kernel-expert.agent.md).

> This file is the single source of truth for coding-agent instructions in this
> repo. `CLAUDE.md`, `GEMINI.md` and `.github/copilot-instructions.md` are
> symlinks to it — edit `AGENTS.md` only.

## Build & Verify

The project uses Make. Before a clean build, consider seeding the checkout from
a nightly package to reuse the prebuilt toolchain, extraction plugin, and
verified `obj/*.checked` files:

```bash
./scripts/seed-from-nightly.sh --no-build
make -skj16
```

Changed Kuiper source files and their dependents are re-verified. Without
`--no-build`, the script runs `make verify` in parallel; use `-j N` to choose
its parallelism. See [the README](README.md#seeding-a-source-checkout-from-a-package)
for package-selection options.

Seeding replaces `inst/` and the extraction plugin and creates `.packaged`,
which disables rebuilding those components. Use it before starting a build and
only when the bundled toolchain/plugin are suitable. For changes to F\* or
`extraction/`, build those components from source; remove `.packaged` first if
the checkout was seeded.

Without seeding, F\* is still not built: `make prepare` (or any build) installs
F\*'s nightly binary package for the commit pinned in `fstar-commit` into
`inst/` (`scripts/get-fstar-nightly.sh`), with its Z3. That needs neither F\*'s
source nor OCaml, only clang (or GCC 15+) to compile
Kuiper's extraction plugin to C; set `FSTAR_CC` to pick the compiler.

To change F\*, or for a pin with no nightly, build it from source by passing
`FSTAR_FROM_SOURCE=1` to *every* make invocation. That uses the F\* source tree
in `FStar/` (git-ignored), cloning it at the pinned commit if it is missing; an
existing `FStar/` is used as it is. It needs OCaml on the `PATH`; if `ocamlfind`/`dune` are
missing, set up the opam environment first (non-interactive shells do not
inherit it):

```bash
eval $(opam env)
make -skj32 FSTAR_FROM_SOURCE=1
```

To use an existing F\* installation instead, set `FSTAR_EXE` to its `fstar.exe`
(in the environment or on the make command line; `./fstar.sh` honours it too).
Kuiper's makefiles then neither download nor build F\*, and leave `inst/`
alone. Switching F\* rebuilds the extraction plugin.

**Always build in parallel.** Every make target here is parallel-safe, and
verification is the bulk of the wall-clock time, so a serial run wastes most
of the machine. Pass `-j` to *every* invocation, including `dist`, `test` and
`extract-all` -- not just the default target:

```bash
make -skj32          # or -j$(nproc)
make -skj32 dist
```

```bash
# First-time setup: get F*, build the extraction plugin, install pinned clang-format
make prepare

# Full build: verify all modules, extract to CUDA, compile with nvcc (if available)
make

# Verify only (no extraction/compilation)
make verify

# Verify + extract without TensorCore modules
make minimal
```

### Verifying a single file

```bash
./fstar.sh path/to/Module.fst
```

This invokes F\* with all necessary include paths and flags. Verification can take 5–10 minutes for complex files. Use `ADMIT=1` to skip SMT queries during development:

```bash
make ADMIT=1
```

### Extracting and compiling

```bash
make extract-all    # F* → .cu/.h via the Custard backend
make dist           # copy generated .cu/.h to dist/
```

When adding or changing examples, kernels, or extraction code, regenerate the
tracked CUDA snapshot with `make -skj32 dist` (add `ADMIT=1` when building with
SMT admission). Review and include the resulting `dist/` changes in the PR,
including new `.cu`/`.h` files. CI currently only warns when `dist/` is stale.

### Tests

Tests compile extracted CUDA code and compare output against expected files in `test/`:

```bash
make test                    # run all tests (requires GPU)
make obj/Test_Kuiper_GEMM_Naive__F32.test   # run a single test
make accept                  # accept current output as new expected
```

### Linting

```bash
make lint           # both C and F* linting
make lint-fstar     # remove unused opens, trailing whitespace, check attrs
make lint-c         # clang-format test/*.cu and test/*.c.inc files
```

## Architecture

### Pipeline

1. **Verify**: F\*/Pulse source in `src/` is type-checked and verified (`obj/*.checked`)
2. **Extract**: Verified modules are extracted straight to CUDA (`obj/pre/*.cu`, `*.h`) by F*'s Custard backend, driven by an extraction plugin from `extraction/`
3. **Format**: The generated code is canonicalized into `obj/` by the pinned `clang-format`
4. **Build**: `nvcc` compiles the generated CUDA code (`nvcc.mk`)

### Source layout

- **`src/lib/kuiper/`** — Core library: arrays, refs, barriers, atomics, kernels, separation logic combinators (`ForEvery`, `Bijection`, `Injection`), math utilities
- **`src/lib/data/`** — Matrix and array data structures, tiling, vectorized access
- **`src/lib/spec/`** — Pure specifications (e.g., `Kuiper.Spec.GEMM` for matmul)
- **`src/lib/kernel/`** — Polymorphic (type-generic) kernel implementations
- **`src/lib/inst/`** — Monomorphic instantiations of polymorphic kernels (these get extracted to CUDA)
- **`src/lib/views/`** — Array views for zero-copy sub-arrays
- **`src/lib/ghost/`** — Ghost (erased) utilities
- **`src/examples/`** — Example kernels (simple to complex)
- **`extraction/`** — F\* plugin (a native `.so`) supplying Kuiper's Custard extraction rules (`KuiperCustard.fst`)
- **`include/`** — C/CUDA headers (`kuiper.h`, atomics, vector ops, tensor cores) included in all generated code
- **`test/`** — CUDA test drivers and `.output.expected` files
- **`bench/`** — Benchmarking infrastructure

### F\* pin

F\* (compiler, standard library, Pulse, and the Custard extraction backend) is
not a submodule: `fstar-commit` pins an upstream `master` commit, the newest one
with a nightly binary package (OlympusMons advances it automatically;
`scripts/advance-fstar.sh` does so by hand). Now that Custard has merged,
Kuiper needs no F\* patches of its own.

## Key Conventions

- All Pulse files start with `#lang-pulse`
- The main `Kuiper` module re-exports core types and combinators — most files just `open Kuiper`
- Concrete functions must be `inline_for_extraction noextract`; only top-level kernels are non-inlined (with `__global__`)
- Ghost functions (e.g. returning `GTot`) are excluded from extraction by their effect; do not add redundant `noextract` qualifiers.
- Typeclass instances used concretely (e.g., `clayout`) must also be `inline_for_extraction noextract`
- Avoid `erased (natlt z)` — instead write `n:(erased nat){n < z}` or use `enatlt` (erased is invariant w.r.t. types, causing brittle typechecking)
- A spec-only `nat`/index *function argument* (used only to compute a ghost layout/spec, not needed at runtime) MUST be `erased` or extraction fails; supply the runtime value via a `{| concrete_sz x |}` typeclass instance instead of a concrete `nat` parameter (e.g. `Kuiper.Array2.Strided.Slice.slice_of_3`'s `page`)
- Module naming: `Kuiper.Foo.Bar` maps to file `Kuiper.Foo.Bar.fst` (dots in filenames, not directories)
- `.fst` = implementation, `.fsti` = interface; some `.fst` files are auto-generated from `.fst.sh` scripts
- F\* flags include `--ext kuiper` (Kuiper-specific compiler extension) and the Z3 version pinned in `.z3-version` (currently 5.3.0)
