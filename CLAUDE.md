# CLAUDE.md

Guidance for AI coding assistants (and a short orientation for human contributors) working in this
repository. Read [README.md](README.md) first; [docs/API.md](docs/API.md) is the API reference and
[docs/RESEARCH-NOTES.md](docs/RESEARCH-NOTES.md) records why the features and models are what they are.

## What this is

`sharp` is a C++17 library with a C ABI that rates focus sharpness around an autofocus box in camera
JPEGs and Canon CR3 files. It also has a CPU subject finder (a GrabCut-style segmentation seeded from
the AF box) and a crop-only JPEG luma decoder. A ctypes binding lives in `python/sharplib.py`. The
main consumer is the Magpie project (a separate repository), which loads the library through its
`field/cppbox.py` wrapper.

## Layout

| Path | Contents |
|---|---|
| `include/sharp.h` | The public C API and its structs. |
| `src/sharp.cpp` | API entry points, runtime ISA dispatch (cpuid/xgetbv), JPEG/CR3 front ends, models. |
| `src/kernels_impl.inl` | The measurement kernels, written once as a template. |
| `src/kernels_<isa>*.cpp` | One unit per ISA (`scalar`, `avx2`, `avx512`) and variant (`_dbg` debug, `_mask` subject mask, `_mask_dbg`). Each includes `kernels_impl.inl` with different compile options. |
| `src/vecops_impl.inl`, `src/vecops_<isa>.cpp`, `src/vecops.h` | Image-map kernels of the defocus map (separable convolution, range-ratio selection, sliding arg-max), one unit per ISA (`scalar`, `avx2`, `avx512`, `neon`), picked through `vecops()`. |
| `src/jpeg_luma.cpp` | Crop-only baseline JPEG luma decoder. |
| `src/subject.cpp`, `src/maxflow.h` | Subject finder and its max-flow solver. |
| `src/occluder.cpp`, `src/grain.cpp`, `src/tex_prior.h` | Occluder detection, grain cap, texture prior. |
| `cli/` | `sharp_cli`: batch measurement from a manifest CSV. |
| `tests/` | CTest programs (see below). |
| `tools/` | Python research and fitting scripts; `tools/_paths.py` resolves all data locations. |

## Build and test

```sh
cmake -S . -B build            # Release by default
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Without libjpeg-turbo, configure with `-DSHARP_WITH_TURBOJPEG=OFF` (the JPEG tests are then skipped).
`-DSHARP_SUBJ_TUNE=ON` compiles the subject-finder tuning hooks (`SHARP_SUBJ*` environment variables);
use a separate build directory such as `build_tune/` for it. The full option list is in the README.

With libjpeg-turbo on x86-64 Linux, `ctest` runs 27 tests (`ctest -N` lists them; the README has a table),
among them `isa_test` (every ISA path against the scalar kernels) and `isa_symbols` (the linked library: no
AVX copy of an inline or template function on a baseline path, no FMA instruction). `debug_test_real` is
added only when `SHARP_TEST_MANIFEST` points at a manifest of real frames.

Formatting is enforced by a pre-commit hook (`python tools/install_hooks.py` once per clone; tools pinned in
`requirements-dev.txt`): `clang-format` for C and C++, `ruff format` for Python. See CONTRIBUTING.md, "Style".

Run every test after any change to `src/`, and force each ISA path when a kernel changes:
`SHARP_ISA=scalar`, `SHARP_ISA=avx2` and `SHARP_ISA=avx512` (a path the CPU lacks falls back).
`isa_test` compares every image-map kernel of every path on this CPU with the old scalar code, bit for
bit; `isa_test bench [W H [REPS]]` times them. On AArch64 the NEON path is `SHARP_ISA=neon`.

## Invariants

- **No numeric change without evidence.** Features, thresholds and model coefficients were fitted on
  rated test sets (see the research notes). Do not change numeric behaviour as a side effect of a
  refactor or a speed-up. A deliberate change needs an out-of-fold evaluation on the test sets and an
  entry in `docs/RESEARCH-NOTES.md`.
- **Determinism.** The same input and ISA path must give the same output on every run and for every
  thread count.
- **Cross-ISA agreement.** Element-wise results are bit-identical across the scalar, AVX2 and AVX-512
  paths. Reductions and selections may differ in order and must agree within the tolerances that
  `tests/sharp_test.cpp` checks. Keep `-ffp-contract=off` (GCC/Clang) and `/fp:precise` (MSVC) for
  the library.
- **Debug and mask units must not change the normal path.** The `_dbg` and `_mask` units are
  separate instantiations of the same template; the plain kernels must compile to the same code
  whether or not the debug or mask features exist.
- **C ABI stability.** `include/sharp.h` is the contract with `python/sharplib.py` and with Magpie's
  `field/cppbox.py`. Append fields to the end of structs only. When a struct layout changes, bump
  `SHARP_ABI_VERSION` (or `SHARP_DEBUG_VERSION` for the debug structs) and the `sharp_struct_size` table and update both bindings in the
  same change.
- **Cross-platform.** The library must build on Linux (GCC or Clang) and Windows (MSVC or clang-cl).
  Use only standard C++17 and the intrinsics headers; guard compiler-specific code.
- **No new dependencies.** The library depends on nothing but the C++ standard library and, optionally,
  libjpeg-turbo. The Python tools use numpy, pandas, Pillow and OpenCV; do not add scipy or
  scikit-learn.
- **Licensing.** The project is GPL-3.0-or-later. New source files start with
  `SPDX-License-Identifier: GPL-3.0-or-later` (below a shebang if there is one). Credit any upstream
  code or method in [CREDITS.md](CREDITS.md).

## Performance

Speed matters: a shoot of several thousand frames should take seconds to minutes. Optimise for AMD
Zen 5 first and Zen 4 second; AVX2 and scalar paths must stay correct but need not be tuned first.

- `tools/bench.sh MANIFEST.csv OUT_DIR` times every ISA path with `sharp_cli`, single-threaded and then
  on all cores.
- `tools/hiso/bench_crops.py` times the kernels on pre-decoded crops, excluding JPEG decode. Run it
  pinned to one core so results are comparable, for example
  `taskset -c 2 python3 tools/hiso/bench_crops.py --isa avx512,avx2,scalar -k 7`.

Report the per-frame time for each path before and after a change.

## Research tools and data

The test sets (CR3 raws, rated manifests, cached crops) are local to the author and are not in this
repository. The tools find them through environment variables, resolved in `tools/_paths.py`:

| Variable | Meaning |
|---|---|
| `MAGPIE_REPO` | The Magpie checkout (default: the sibling directory `../magpie`). |
| `MAGPIE_RAWS` | Root of the CR3 raws. Read only. |
| `MAGPIE_DATA` | Bulk work data (`sharplib_work/`, `testsel/`, `subject_cpu/`, ...). |
| `MAGPIE_BATCHES` | Root of newer CR3 batches. Read only. |
| `MAGPIE_SCRATCH` | Scratch directory (default: the system temporary directory). |

A tool stops with a message naming the variable when one it needs is unset. Never hard-code absolute
paths in tracked files; in documentation use the placeholders `<repo>/`, `<sharplib>/`,
`$MAGPIE_RAWS/`, `$MAGPIE_DATA/`, `$MAGPIE_BATCHES/` and `<scratch>/`. Never write into the raw directories.

## Style

- C++17, 4-space indentation, no exceptions across the C ABI (API functions return `SHARP_*` status
  codes).
- Comments and commit messages in plain, precise English. Commit subjects in the imperative mood.
