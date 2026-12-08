# sharp: CPU-only sharpness and focus features for photo culling

`sharp` is a small C++17 shared library with a plain C ABI that measures how sharp a region of a
photograph is. You give it an image (or a JPEG, or a Canon `.CR3` raw file) and a box, usually the
camera's AF point. It returns a set of sharpness features, a probability that the region is in focus,
and a band (`sharp`, `likely`, `soft`, ...). It also contains a CPU subject finder that turns an AF box
into a subject mask, and mask-aware versions of the measurements.

The library was written for the Canon EOS R5 Mark II culling tools in the Magpie repository, where it replaces a Python + numpy implementation that took about
183 ms per frame. It works on any subject (people, animals, sport, products); nothing in it is specific
to one kind of photograph.

## Features

- Sharpness features for a box: coherent-edge steepness over tiles, band-pass and high-pass energy
  against the sensor noise, outline blur, and noise-robust versions of these for high-ISO frames.
  A texture measure covers boxes that have no usable edges.
- A built-in logistic decision model with `p_sharp` and a band. The model is replaceable at run time.
- Reads the embedded full-size JPEG straight out of a `.CR3` (ISO-BMFF walk, no raw decode) and decodes
  only the luma of the rows it needs with its own crop decoder. libjpeg-turbo is the fallback for streams
  that the crop decoder does not handle. The pixels are identical to libjpeg-turbo's.
- A batch call with an internal thread pool for many CR3 files.
- Subject mode: a GrabCut-style colour segmentation seeded from the AF box (or from a detector mask),
  and sharpness features measured inside a subject mask, with occluder rejection.
- A debug API that returns every intermediate map and value the measurement used.
- RAW luminance features: two noise-free fine-detail features (`lum_r2post`, `lum_z2_log10`) of a Bayer
  window from any RAW decoder, from the cross-spectrum of the green and red/blue planes (pocketfft).
- RAW denoiser (display aid): a cross-channel Wiener filter from a Bayer window to a noise-reduced
  grey image at full resolution (`sharp_raw_denoise_grey`).
- One binary with three code paths chosen at load time: AVX-512, AVX2 + FMA, and portable scalar
  (on AArch64: NEON and scalar).
- A ctypes Python binding with no required dependencies, a command-line tool for manifests, and tests.
- No GPU, no scipy, no pybind11.

Speed: the measurement takes about 5.4 ms per frame on one Zen 5 core with AVX-512 (about 6.3 ms with
AVX2, about 17.9 ms scalar), plus the JPEG decode. End to end from CR3 files, 16 threads reach about
300 frames per second. See "Speed" in [docs/RESEARCH-NOTES.md](docs/RESEARCH-NOTES.md#speed) for the
measurement conditions.

## Platforms and CPU support

| | |
|---|---|
| Operating systems | Linux and Windows. The code is portable C++17; macOS is not tested. |
| Compilers | GCC and Clang on Linux; MSVC (Visual Studio 2019 16.10 or later, or 2022) and clang-cl on Windows |
| CPUs | Any x86-64 CPU. The best path is picked at load time. AArch64 builds a NEON path for the defocus map kernels and the scalar path for the rest; other targets build the scalar path only. |

The three code paths are:

- **AVX-512** (F, BW, VL, DQ), 16 lanes. This is the main target: AMD Zen 5 first, then Zen 4 and
  Intel CPUs with AVX-512.
- **AVX2 + FMA**, 8 lanes: Zen 3, Intel Skylake and later.
- **Scalar**, 1 lane: the x86-64 baseline (SSE2), or any non-x86 CPU.
- **NEON**, 4 lanes, AArch64 only (part of its baseline): the defocus map kernels (`src/vecops_impl.inl`);
  the measurement kernels run the scalar code there. Compiled with Clang for AArch64 but not yet run on
  an ARM CPU.

All three paths are the same kernel source (`src/kernels_impl.inl`) compiled three times through a
small vector abstraction (`src/simd.h`), with fused multiply-add disabled everywhere. Element-wise
results are bit-identical across paths; reductions and selections agree within a small tolerance. On
the 837-frame evaluation set the default model gives the same band on every frame on all three paths.

The library has been built and tested on Linux (GCC 15 and Clang) on a Zen 5 CPU, with all three paths
forced through `SHARP_ISA`. The MSVC and clang-cl build is written but has not yet been run on Windows;
reports and fixes are welcome.

## Building

Requirements:

- CMake 3.16 or later;
- a C++17 compiler;
- libjpeg-turbo 3 (the `turbojpeg` library with the `tj3*` API) for the JPEG and CR3 entry points.

Without turbojpeg the library still builds, but only `sharp_measure` and the
mask and subject calls work; every JPEG and CR3 entry point returns `IC_E_DECODE`.

### Linux

Install libjpeg-turbo with its headers (for example `libturbojpeg0-dev` on Debian and Ubuntu,
`turbojpeg-devel` on Fedora, `libjpeg-turbo` on Arch), then:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

Add `-DCMAKE_CXX_COMPILER=clang++` to the first command to build with Clang. The build type defaults to
Release when none is given.

### Windows

Install libjpeg-turbo 3 (the official installer puts the 64-bit build in `C:\libjpeg-turbo64`). Point
CMake at it with the `TURBOJPEG_ROOT` environment variable, then build from a Developer Command Prompt:

```
set TURBOJPEG_ROOT=C:\libjpeg-turbo64
cmake -S . -B build
cmake --build build --config Release
set PATH=C:\libjpeg-turbo64\bin;%PATH%
ctest --test-dir build -C Release
```

Add `-T ClangCL` to the configure command to build with clang-cl. `turbojpeg.dll` must be on `PATH` when
the tests, `sharp_cli` or any program using `sharp.dll` run.

`TURBOJPEG_ROOT` is read from the environment and searched for `include/turbojpeg.h` and
`lib/turbojpeg.lib` (or `lib64`). If libjpeg-turbo is elsewhere, pass the two paths directly instead:
`-DTURBOJPEG_INCLUDE_DIR=<dir with turbojpeg.h> -DTURBOJPEG_LIBRARY=<path to turbojpeg.lib>`.
The same works on Linux for a libjpeg-turbo outside the system paths.

### Build options

| CMake variable | Default | Effect |
|---|---|---|
| `SHARP_WITH_TURBOJPEG` | `ON` | Link turbojpeg for the JPEG and CR3 entry points. If turbojpeg is not found, the build continues without it and prints a warning. |
| `SHARP_BUILD_CLI` | `ON` | Build `sharp_cli`. |
| `SHARP_BUILD_TESTS` | `ON` | Build the tests and register them with CTest. |
| `SHARP_WASM_SIMD` | `ON` | Emscripten builds only: the measurement kernels with WebAssembly SIMD128 (`src/kernels_wasm128*.cpp`, needs `-msimd128`) in place of the scalar ones. Element-wise results equal the scalar path; reductions differ in order, as the AVX paths do. `OFF` keeps the scalar kernels (bit-identical to native `SHARP_ISA=scalar`). |
| `SHARP_SUBJ_TUNE` | `OFF` | Compile the subject finder's tuning hooks (`SHARP_SUBJ*` environment overrides, `sharp_subject_rgb_feat`). For research only. |
| `SHARP_AVX512_OPTS` | `-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mpopcnt;-mfma;-mbmi;-mbmi2` | Compile options of the AVX-512 unit (GCC and Clang). MSVC uses `/arch:AVX512`. |
| `SHARP_TEST_MANIFEST` | empty | A manifest CSV of real CR3 frames. When set (and turbojpeg is found), the extra test `debug_test_real` checks the debug API on those frames. |

Outputs: the library is `build/libsharp.so` on Linux and `build\Release\sharp.dll` on Windows, next to
`sharp_cli` and the test programs. There is no install target; copy the library where your program
can find it, or point the Python binding at it (below).

Compiler flags: GCC and Clang use `-O3 -ffp-contract=off -fno-math-errno`; MSVC uses
`/O2 /fp:precise`. The AVX2 unit adds `-mavx2 -mfma -mbmi -mbmi2 -mpopcnt` (`/arch:AVX2`). The scalar
unit uses the x86-64 baseline, so the library loads on any x86-64 CPU and picks the fastest path it can
run.

No compiler may fuse a product and a sum into an FMA instruction, on any path: every product is
rounded, as in numpy. `-ffp-contract=off` is repeated after the ISA units' own options, so adding a
flag to `SHARP_AVX512_OPTS` cannot turn contraction back on; the ISA units also carry
`#pragma fp_contract(off)` for MSVC (Visual Studio 2022 does not contract under `/fp:precise`, older
versions could with `/arch:AVX2`), and clang-cl gets `/clang:-ffp-contract=off`. The `isa_symbols`
test fails if the built library contains an FMA instruction.

### Tests

`ctest --test-dir build` (add `-C Release` with a multi-config generator) runs:

| Test | What it checks |
|---|---|
| `sharp_test` | cross-ISA tolerance, noise robustness, box placement, blur series, models, API edge cases |
| `debug_test` | the debug API: same results as the normal call on every available path |
| `subject_mode_test` | subject finder and mask-aware measurement |
| `rawfeat_test` | RAW features against a direct full-resolution DFT on synthetic mosaics (all CFA phases, odd sizes, negative stride), ISA and thread agreement, optical-black variance, noise table, argument errors |
| `rawedge_test` | RAW Edge Width: synthetic edges of known blur on all CFA phases, a pure-noise null, saturation exclusion, small windows, parity with golden values dumped from the numpy reference, ISA agreement, argument errors |
| `greendetail_test` | Green Detail: the reading falls with blur, the pure-noise null, the clipping rule, all CFA phases, strided and odd windows, a missing noise model is a state, thread agreement, parity with golden values dumped from the numpy reference, argument errors |
| `matchpart_test` | Part Match (Burst Registration matcher): a texture cut found at its offset, the edge flag, noise, strides, argument errors, parity with golden values from the numpy reference |
| `submeasure_test` | Subject Measure kernels: the mask cell grid against a naive count, tile steepness on a synthetic stripe image (sharper reads steeper, an empty selection gives none), the capacity contract, bit-equal values when the image is cut at another even offset, outline points (repeatable, the blur near the one made, too few points give none), thread determinism, argument errors |
| `bandladder_test` | Band Ladder: the white-noise gains of the octaves and the signal level on pure noise, the fine octaves fall with blur, all CFA phases, strided and larger windows, the too-small state, thread agreement, parity with golden values dumped from the numpy reference, argument errors |
| `heatbox_test` | Heat Box maps: struct ids, the edge tile list gives the scored es_q75 bit for bit, the noise blocks give the scored noise_sigma bit for bit, the RAW Detail tile sums add up to the scored band sums (all CFA phases, odd sides), capacity and argument errors |
| `heatedge_test` | RAW Edge Width heat: the scalars equal the scored reading bit for bit, core px lie in their blocks, block band px and energies are consistent, truncation and count-only calls, strided windows, all CFA phases, argument errors |
| `heatgreen_test` | Green Detail heat: the scalars equal the scored reading bit for bit, gd_z from the summed counted tiles equals the scored one (1e-12), counted flags, clipping, grid geometry, truncation, strided windows, a missing model, argument errors |
| `denoise_test` | RAW denoiser: perfect reconstruction without a filter on all CFA phases, noise calibration on pure model noise, error against a clean scene, thread and ISA agreement, documented defaults, row strides, argument errors |
| `motion_test` | Block Vectors: a known background shift and a held subject are recovered, flipped and wide row strides agree, odd sizes, argument errors, time per 2048 x 1366 pair |
| `klt_test` | Point Trails and Motion Blobs: a large pan gives the pan as background step and no blob, a patch held still by the pan and a patch moving over a still background each come out as one blob with one id, argument errors, time per 2048 x 1366 frame |
| `pdiff_test` | Pan Diff Blobs: a pan of a synthetic burst is recovered, a held patch is one blob id, the target track follows it, holds, is lost and re-acquires under a new id, two seeds and the automatic seed give two tracks, the min3 residual (on and off), the neighbour gate, the size cap and the edge exit, the residual map and chroma feature, argument errors, time per 2048 x 1366 frame |
| `jpeg_decode_test`, `jpeg_decode_test_turbo` | `sharp_jpeg_decode` against turbojpeg used directly (grey and RGB, scales 1 to 8, regions, strides, bad arguments); the second forces turbojpeg for the grey crops (needs turbojpeg) |
| `jpeg_test_chains1` to `jpeg_test_chains4` | the crop decoder against turbojpeg, with 1 to 4 interleaved Huffman skip chains (needs turbojpeg) |
| `isa_test` | the image-map kernels on every ISA path against the scalar code, bit for bit |
| `isa_symbols` | the linked library (GCC and Clang on x86-64, needs Python 3, `nm` and `objdump`): every function that units of several ISA levels define (inline functions, `std::` template instantiations) holds only instructions of the lowest of those levels, so a baseline caller never runs the AVX copy the linker might have kept; and no function holds an FMA instruction |
| `debug_test_real` | only with `SHARP_TEST_MANIFEST`: the debug API on real CR3 frames |

With turbojpeg and no manifest, that is 28 tests on x86-64 with GCC or Clang (`ctest -N` lists them). [CONTRIBUTING.md](CONTRIBUTING.md) shows how to run
them under AddressSanitizer and UndefinedBehaviorSanitizer.

## Using the library

### C API

The whole interface is in [`include/sharp.h`](include/sharp.h). All functions are thread-safe; each
thread uses its own scratch memory, so the library can be called from a thread pool without locks.
The main calls are:

```c
#include "sharp.h"

ic_box box = {x0, y0, x1, y1};          /* the region to measure, half-open, in image pixels */
sharp_features f;
ic_status rc = sharp_measure_cr3("IMG_0001.CR3", &box, iso, &f);   /* or _jpeg, sharp_measure */
if (rc == IC_OK)
    printf("p_sharp %.3f level %s\n", f.p_sharp, sharp_level_name(f.level));
```

- `sharp_measure` measures a grey `ic_image` (8-bit or float) in memory; `sharp_measure_jpeg` an in-memory JPEG;
  `sharp_measure_cr3` a Canon CR3 file; `sharp_measure_cr3_batch` many CR3 files on a thread pool.
- `sharp_model_default`, `sharp_model_set`, `sharp_classify` control the decision model.
- `sharp_subject_rgb`, `sharp_subject_rgb_seeded`, `sharp_subject_rgb_hybrid` find the subject;
  `sharp_measure_mask` and `sharp_mask_ex` measure inside a mask.
- `sharp_measure_debug` and `sharp_mask_debug` return every intermediate value.
- `sharp_abi_version()` returns `SHARP_ABI_VERSION` (currently 4). Check it at load time, and compare
  `sharp_struct_size(id)` with `sizeof` of the structs you use: they grow between versions.

Every call returns an `ic_status`: `IC_OK` (0) or a negative `IC_E_*` value (imgcore). Images are `ic_image`, boxes
the half-open `ic_box`. The full reference,
including every feature field, the debug structure and the CR3 bodies checked, is in
[docs/API.md](docs/API.md).

### Python

`python/sharplib.py` is a ctypes binding that needs only the standard library (numpy arrays are
accepted where it makes sense, and the debug functions return numpy arrays).

```python
import sys; sys.path.insert(0, '<sharplib>/python')
import sharplib
f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)       # Features; f.p_sharp, f.as_dict()
res = sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)
sharplib.set_isa('avx2'); sharplib.get_isa(); sharplib.available_isas()
```

The binding looks for the library in this order:

1. the path in the `SHARP_LIB` environment variable;
2. the directory of `sharplib.py`;
3. `../build` and `../build/Release` relative to `sharplib.py` (the default CMake build directory);
4. the system library search (`ctypes.util.find_library('sharp')`).

It looks for `sharp.dll` or `libsharp.dll` on Windows and `libsharp.so` or `libsharp.dylib` elsewhere,
and refuses a library whose version is not 3. On Windows, `turbojpeg.dll` must also be on `PATH`.

From the command line, `python -m sharplib FILE.CR3 x0 y0 x1 y1 [iso]` prints one measurement.

### Command-line tool

```
sharp_cli [--isa scalar|avx2|avx512] [--threads N|0] [--repeat K] [--box-col COL] [--out feat.csv] manifest.csv
sharp_cli --one FILE.CR3 x0 y0 x1 y1 [iso]
```

The manifest is a CSV with the columns `path`, `af_box` (or the column named by `--box-col`, written as
`x0,y0,x1,y1` or `x0 y0 x1 y1`) and `iso`. The output CSV holds every feature per frame. With one thread
the tool also prints the time per stage. `tools/bench.sh MANIFEST.csv OUT_DIR [BOX_COL] [REPEAT]` runs
it on every ISA path.

### Environment variables

The library reads these on first use:

| Variable | Values | Effect |
|---|---|---|
| `SHARP_ISA` | `scalar`, `avx2`, `avx512`, `neon` (or `0` to `3`) | Force a code path. A path the CPU cannot run is ignored. `sharp_set_isa()` does the same at run time. |
| `SHARP_SIMD` | as `SHARP_ISA` | Read only when `SHARP_ISA` is unset. |
| `SHARP_JPEG` | `turbo` | Decode with turbojpeg instead of the crop decoder. |
| `SHARP_JPEG_SERIAL` | `1` | Use the plain serial Huffman skip in the crop decoder. |
| `SHARP_JPEG_CHAINS` | `1` to `4` (default `3`) | Number of interleaved Huffman skip chains. |
| `SHARP_TILES` | `legacy` or `0` | Use the 4 diagonal tile grids of earlier versions instead of 16, with the default model coefficients fitted for them. |
| `SHARP_TEX` | `0` | Disable the texture fallback for boxes without edge tiles. |
| `SHARP_GRAIN_DUMP` | a file path | Append the per-block grain measurements of every call to the file; `tools/grain/dumpload.py` reads it (research). |
| `SHARP_MASK_ZONE`, `SHARP_MASK_COVER` | `1` to `4`; `0` to `1` | Mask-mode tile zone and coverage thresholds (research). |
| `SHARP_OCC_*` | numbers | Occluder-rejection tuning overrides: `SEED`, `LOW`, `RHO`, `FRAC`, `XSEED`, `FLOOD`, `GAP`, `DANG` (research). |

The JPEG switches all give the same pixels; they exist for comparisons and debugging. The research
variables change the results and are not needed in normal use. `SHARP_SUBJ`, `SHARP_SUBJ_DUMP` and
`SHARP_SUBJ_V` exist only in a `SHARP_SUBJ_TUNE` build. The tests read `SHARP_TEST_MANIFEST` and
`SHARP_TEST_EVERY` (default 120: test every 120th manifest frame).

## How Magpie uses the library

Magpie loads the library through ctypes:

- `field/cppbox.py` mirrors `sharp_features` and the debug structure of library version 3, and refuses
  any other version;
- `field/cppmodel.py` mirrors the library's default model and its texture fallback, and tags every
  result it caches with the library model, so results from an older library are recomputed;
- `field/subject_cpu.py` binds the subject-mode calls (`sharp_subject_rgb_seeded`,
  `sharp_measure_mask`, `sharp_mask_debug`). Without them, the viewer's Camera subject
  source is off and everything else works.

Magpie finds the library through its `MAGPIE_SHARPLIB` environment variable (a library file or a folder), or
else in `build/` or `build/Release/` of a sharplib checkout next to the Magpie checkout. On the 837-frame evaluation manifest, the Python path in Magpie and the library
agree on the AF box, the band and `p_sharp` (within 2 float32 ulp) on every measurable frame.

For a caller that needs Magpie's older "fa4" box features, the mapping is: `fa_tile75 = f.es_q75`,
`fa_tiles = f.tiles`, `fa_hf = 1.5 * f.hf_snr + 0.75`, `fa_sn = f.noise_sigma`, `fa_ob = f.ob_med`,
`fa_obn = round(f.ob_n / 0.45)`.

## Repository layout

```
include/sharp.h            public C API
src/sharp.cpp              dispatch (cpuid/xgetbv), models and bands, CR3 / JPEG front ends, thread pool
src/jpeg_luma.cpp          luma-only crop decoder for baseline JPEGs (turbojpeg is the fallback)
src/simd.h                 vector type: AVX-512 (16 lanes), AVX2 (8 lanes), NEON (4 lanes), scalar (1 lane)
src/vecops_impl.inl        defocus map kernels (convolution, range ratio, sliding arg-max), once per path
src/vecops_<isa>.cpp       one translation unit per path for them (scalar, avx2, avx512, neon)
src/kernels_impl.inl       the measurement kernels, compiled once per path
src/kernels_<isa>*.cpp     one translation unit per path, plus _dbg, _mask and _mask_dbg variants
src/internal.h             parameters (including the noise level function), Gaussian kernels, workspace, timers
src/grain.cpp              grain estimate: the flat-block grain energies (no cap, no camera table)
src/subject.cpp            subject finder (GrabCut-style colour segmentation from the AF box)
src/occluder.cpp           occluder rejection for mask-mode measurement
src/maxflow.h              Boykov-Kolmogorov max-flow used by the subject finder
src/rawfeat.cpp            RAW luminance features: entry points, noise model, optical-black variance
src/rawfeat_impl.inl       RAW features: per-plane transforms and band sums, compiled once per path
src/denoise.cpp            RAW denoiser: entry points, argument checks, per-ISA dispatch
src/submeasure.cpp         Subject Measure kernels: tile steepness, outline blur points, mask cells (bit-equal to numpy)
src/denoise_impl.inl       RAW denoiser: tile statistics and the Wiener filter, compiled once per path
src/motion.cpp             Block Vectors: multi-hypothesis block matching of two burst frames (sharp_motion_mh)
src/klt.cpp                Point Trails and Motion Blobs: multi-frame KLT tracker, RANSAC background, blob grouping (sharp_klt_*)
src/pdiff.cpp              Pan Diff Blobs: pan-compensated differencing of a burst, residual, blobs (sharp_pdiff_*)
src/pdiff_assoc.*          Pan Diff Blobs: blob ids and target tracks (the gate lives here)
src/motion_pc.h            the phase-correlation helpers motion.cpp shares with klt.cpp and pdiff.cpp
src/third_party/pocketfft  pocketfft (header-only C++ FFT, BSD-3-Clause), used by the RAW features, the denoiser and Block Vectors
cli/sharp_cli.cpp          sharp_cli: manifest CSV to feature CSV, benchmarking, single-file mode
tests/                     sharp_test, debug_test, subject_mode_test, jpeg_test, isa_test
python/sharplib.py         ctypes binding
tools/                     research and evaluation scripts (below)
docs/API.md                full API, binding and CLI reference
docs/RESEARCH-NOTES.md     method, evaluation, speed, experiments
```

## Research tools

`tools/` holds the Python scripts used to develop, fit and evaluate the library: the manifest builder
(`make_manifest.py`), the out-of-fold evaluation core (`evaluate.py`), the synthetic noise ladder
(`ladder/`), the high-ISO work (`hiso/`), the tile-coverage and grain-cap studies (`cover/`, `grain/`),
the texture measure (`tex/`, including the generator of the retired `tex_prior.h`), the subject finder test set
(`subject/`), `pdiff_parity.py` (the Pan Diff Blobs export against the numpy reference) and `bench.sh`. They are not needed to build or use the library.

They need Python 3 with numpy, pandas and Pillow; a few scripts in `tools/hiso` and `tools/tex` also
need opencv-python. Several scripts import modules from a Magpie checkout. The tools find their data
through environment variables (`tools/_paths.py`):

| Variable | Meaning |
|---|---|
| `MAGPIE_REPO` | the Magpie checkout (default: `../magpie` next to this checkout) |
| `MAGPIE_RAWS` | root of the CR3 raws (read only) |
| `MAGPIE_DATA` | bulk work data: `sharplib_work/`, `testsel_work/`, `subject_cpu/`, ... |
| `MAGPIE_BATCHES` | root of newer CR3 batches (read only) |
| `MAGPIE_SCRATCH` | scratch directory (default: the system temporary directory) |

A script that needs an unset variable stops with a message naming it. The test sets themselves (raw
files and ratings) are not part of this repository, so the figures in the research notes cannot be
reproduced without your own data. "Reproducing the figures" in
[docs/RESEARCH-NOTES.md](docs/RESEARCH-NOTES.md#reproducing-the-figures) lists the commands.

## Known limits

- The decision model was fitted on 249 rated frames in 53 bursts from one camera. Every accuracy
  difference under about 0.1 is inside the confidence interval.
- ISO 12800 and above is the weak range: the library fails most frames there.
- The JPEG decode is the largest single cost end to end. Canon writes the embedded JPEG without restart
  markers, so the entropy-coded rows above the box must be parsed. Use `sharp_measure_cr3_batch` to
  spread files over the cores.
- The noise level function template is that of the Canon R5 Mark II with noise reduction off. Other cameras
  may need their own. The grain estimate and the texture measure's grain use the frame's own flat blocks and carry
  no camera table and no cap (earlier builds capped them with an R5 Mark II table by ISO; the ISO argument no
  longer touches the grain).
- Boxes under 32 px a side are refused; boxes over 1200 px a side are capped to a centred 1200 px square.
- Input is grey only; colour JPEGs are decoded to the luma plane.
- The Windows build has not been run yet (see "Platforms and CPU support").

## Documentation

- [docs/API.md](docs/API.md): the C API, the debug API, every feature field, the Python binding and
  the CLI in detail.
- [docs/RESEARCH-NOTES.md](docs/RESEARCH-NOTES.md): how the features work, the model fits, accuracy and
  speed figures, and the experiments that were not merged.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to build, test and submit changes.
- [CLAUDE.md](CLAUDE.md): guidance for AI coding agents working in this repository.
- [CREDITS.md](CREDITS.md): upstream work this library builds on, and third-party licenses.

## License

sharp is free software, licensed under the GNU General Public License, version 3 or (at your option)
any later version (GPL-3.0-or-later). See [LICENSE](LICENSE) for the full text.

Copyright (C) 2026 Yaraslau Furman

Parts of `src/maxflow.h` and `src/jpeg_luma.cpp` are derived from third-party code; see
[CREDITS.md](CREDITS.md) for their authors and license terms.
