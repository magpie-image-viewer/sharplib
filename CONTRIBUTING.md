# Contributing

Thank you for your interest in sharp. Bug reports, portability fixes, speed-ups and documentation
improvements are welcome. This page explains how to build, test and submit a change. The design rules
that every change must respect are listed in [CLAUDE.md](CLAUDE.md) under "Invariants"; they apply to
human contributors too.

## Building and testing

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

See the README for requirements, Windows instructions and build options. All tests must pass before a
change is merged.

### Every ISA path

The library picks the best available path at run time. When you change a kernel, run the tests on each
path explicitly:

```sh
SHARP_ISA=scalar ctest --test-dir build --output-on-failure
SHARP_ISA=avx2   ctest --test-dir build --output-on-failure
SHARP_ISA=avx512 ctest --test-dir build --output-on-failure
```

A path the CPU does not support falls back to the best available one, so an AVX-512 change must be
tested on an AVX-512 machine.

### Sanitizers

There is no dedicated CMake option; pass the flags directly (GCC or Clang):

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure
```

## What a change must keep

- **Numeric behaviour.** Refactors and speed-ups must not change results. If a change is meant to alter
  features or models, include the evaluation that justifies it (out-of-fold, on rated data) and update
  `docs/RESEARCH-NOTES.md`.
- **Determinism and cross-ISA agreement.** Same input and path, same output. The SIMD paths must agree
  with the scalar path within the tolerances in `tests/sharp_test.cpp`.
- **The C ABI.** Append struct fields only; bump `SHARP_ABI_VERSION` or `SHARP_DEBUG_VERSION` when a layout
  changes and update `python/sharplib.py` in the same change. Note in the pull request that Magpie's
  `field/cppbox.py` needs the same update.
- **Portability.** Linux (GCC, Clang) and Windows (MSVC, clang-cl). No platform-specific code without a
  guard and a fallback.
- **Dependencies.** No new library dependencies. The Python tools may use numpy, pandas, Pillow and
  OpenCV, but not scipy or scikit-learn.

For speed changes, give the per-frame time for each ISA path before and after, measured with
`tools/bench.sh` or `tools/hiso/bench_crops.py` pinned to one core.

## Style

- C++17, 4-space indentation. Layout is set by the tools below, not by taste: a pre-commit hook checks the files
  you stage and blocks the commit when one is not formatted.

  | Files | Formatter | Settings |
  |---|---|---|
  | C and C++ (`*.cpp`, `*.h`, `*.inl`) | `clang-format`: 4 spaces, function braces on their own line, 120 columns | `.clang-format` |
  | Python (`python/`, `tools/`) | [ruff](https://docs.astral.sh/ruff/) `format`: 120 columns, quotes as written | `pyproject.toml` |

  `.editorconfig` makes editors agree with them. `src/third_party/` is never reformatted (it has its own
  `.clang-format` with `DisableFormat: true`). Set up once per clone:

  ```sh
  python -m pip install -r requirements-dev.txt      # ruff and clang-format, pinned versions
  python tools/install_hooks.py                      # sets core.hooksPath to tools/hooks
  ```

  The hook finds each tool in `PATH`, then in the virtual environments of the checkout; a tool it cannot find only
  prints a warning with the install command. When it blocks, it prints the fix command (`clang-format -i <files>`
  or `ruff format <files>`); run it, `git add` the files again and commit. A change that only reformats goes in its
  own commit.
- New source files start with an SPDX line: `/* SPDX-License-Identifier: GPL-3.0-or-later */` in C/C++,
  `# SPDX-License-Identifier: GPL-3.0-or-later` in Python and shell (below the shebang).
- If you adapt code or a published method from elsewhere, say so in a comment and add it to
  [CREDITS.md](CREDITS.md) with its license. Only code under a GPL-3.0-compatible license can be
  accepted.
- Comments and documentation in plain English.

## Commits and pull requests

- One logical change per commit. Write the subject line in the imperative mood ("Fix crop bounds at
  the right edge"), and explain in the body what changed and why.
- Describe in the pull request how you tested the change, including which ISA paths.
- Do not commit build directories, local data or absolute paths from your machine.

## License

sharp is licensed under the GNU General Public License, version 3 or later. There is no contributor
license agreement: by submitting a contribution you agree that it is licensed under
GPL-3.0-or-later, the same terms as the rest of the project.
