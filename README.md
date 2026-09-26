# sharp: CPU-only sharpness / focus features for bird-photo culling

A small C++17 shared library with a plain C ABI that measures how sharp a region of a
photograph is. It was written for the Canon EOS R5 Mark II culling tools in the `r52`
repository, where the same measurements are currently made in Python + numpy
(`field/focus_abs.py`, the "fa4" box features) at about 183 ms per frame. The library
computes them, plus a set of noise-robust features for high-ISO frames, in a few milliseconds
per frame on one core (plus the JPEG decode), and needs no GPU, no scipy and no pybind11.

- one binary, three code paths chosen at load time: AVX-512 (F/BW/VL/DQ), AVX2 + FMA-capable
  CPUs (Zen 3, Skylake and later), and a portable scalar path (any x86-64, or non-x86);
- the three paths are the same kernel source compiled three times through a small vector
  abstraction, with fused multiply-add disabled everywhere; element-wise results are
  bit-identical across paths, and reductions and selections agree within a small tolerance
  (on the 837-frame evaluation set the default model's bands are identical on every frame);
- reads the embedded full-size JPEG straight out of a `.CR3` (ISO-BMFF walk, no raw decode)
  and decodes only the luma of the box with its own crop decoder (`src/jpeg_luma.cpp`: Huffman
  skip of the rows above the box, libjpeg's ISLOW IDCT for the blocks inside it, pixels
  identical to libjpeg-turbo); libjpeg-turbo 3 is the fallback for streams it does not handle;
- C ABI + a ctypes wrapper (`python/sharplib.py`), a CLI for manifests, a self-test binary;
- builds with GCC, Clang, MSVC and clang-cl through CMake.

Version 2 (this version) adds noise-robust features (`noise_ref`, `es_n50/75`, `es_c50/75`,
`hf_n`, `hp_n`) and makes a model on them the default (`SHARP_MODEL_CONTRAST`, no ISO term). The
version-1 features and model are still computed and available (`sharp_model_legacy`).

## Layout

```
include/sharp.h          public C API
src/sharp.cpp            dispatch (cpuid/xgetbv), models + bands, CR3 / JPEG front ends, thread pool
src/jpeg_luma.cpp        luma-only crop decoder for baseline JPEGs (turbojpeg is the fallback)
src/simd.h               VF vector type: AVX-512 (16 lanes), AVX2 (8 lanes), scalar (1 lane)
src/kernels_impl.inl     the measurement kernels, compiled once per path
src/kernels_{scalar,avx2,avx512}.cpp   one translation unit per path with its own ISA flags
src/internal.h           parameters (incl. the noise level function), Gaussian kernels, workspace, stage timers
cli/sharp_cli.cpp        sharp_cli: manifest CSV -> feature CSV, benchmarking, single-file mode
tests/sharp_test.cpp     cross-ISA tolerance, noise robustness, box placement, blur series, models, API edge cases
tests/jpeg_test.cpp      crop decoder against turbojpeg (subsamplings, restart markers, 1-4 skip chains)
python/sharplib.py       ctypes binding (no numpy required; numpy arrays accepted)
tools/bench.sh           per-ISA end-to-end benchmark over a manifest
tools/make_manifest.py   builds the evaluation manifest from the r52 caches (needs the r52 repo)
tools/evaluate.py        out-of-fold evaluation core (logistic ridge, LOBO, grouped k-fold, cluster bootstrap)
tools/fa4_swap.py        r52's fa4b classifier with the library's version-1 box features swapped in
tools/ladder/            realistic-noise ISO ladder: noise model, ladder synthesis, feature and model invariance
tools/hiso/              high-ISO evaluation: eval_b.py (OOF per spec), fit_model.py (coefficients),
                         iso_table.py (per-ISO table), fa4_swap_n.py (fa4-swap with v2 features),
                         auc_diff.py (paired OOF AUC bootstrap), bench_crops.py (timing on pre-decoded crops)
```

## Build

Requirements: CMake 3.16+, a C++17 compiler, libjpeg-turbo 3 (turbojpeg, `tj3*` API) for the
JPEG / CR3 front ends. Without turbojpeg (`-DSHARP_WITH_TURBOJPEG=OFF`) only
`sharp_measure_u8` / `sharp_measure_f32` work and the JPEG entry points return `SHARP_E_JPEG`.

Linux (GCC or Clang):

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release          # add -DCMAKE_CXX_COMPILER=clang++ for Clang
cmake --build build -j
ctest --test-dir build                                  # or ./build/sharp_test
```

Windows (MSVC, Visual Studio 2019 16.10+ or 2022; or clang-cl through the same generator):

```
cmake -S . -B build -DTURBOJPEG_ROOT=C:\libjpeg-turbo64   # where turbojpeg.h and turbojpeg.lib live
cmake --build build --config Release                      # add -T ClangCL to the configure step for clang-cl
ctest --test-dir build -C Release
```

The library lands in `build/libsharp.so` (Linux) or `build\Release\sharp.dll` (Windows), next to
`sharp_cli` and `sharp_test`. Per-path flags: the AVX2 unit is compiled with
`-mavx2 -mfma -mbmi -mbmi2 -mpopcnt` (`/arch:AVX2`), the AVX-512 unit with
`-mavx512f -mavx512bw -mavx512vl -mavx512dq` (`/arch:AVX512`, overridable with the
`SHARP_AVX512_OPTS` cache variable), the scalar unit at the x86-64 baseline (SSE2) so it runs on
any CPU. `-ffp-contract=off` / `/fp:precise` keep the compiler from fusing multiply-adds.

On a non-x86 target only the scalar unit is built; the API is unchanged.

## Dispatch

At load time the library checks CPUID (and XGETBV for OS support of the ZMM/YMM state) and picks
the best available path. Override:

- environment variable `SHARP_ISA=scalar|avx2|avx512` (or `0|1|2`), read on first use; a value
  the CPU cannot run is ignored;
- `sharp_set_isa(SHARP_ISA_*)` at run time (`-1` returns to automatic); returns `< 0` when the
  path is not available;
- `sharp_get_isa()`, `sharp_isa_available(isa)`, `sharp_isa_name(isa)` to inspect.

JPEG decoder switches (for comparisons and debugging): `SHARP_JPEG=turbo` forces the turbojpeg
decode, `SHARP_JPEG_SERIAL=1` uses the plain serial Huffman skip, `SHARP_JPEG_CHAINS=1..4` sets
the number of interleaved skip chains (default 3). All give the same pixels.

## API

Everything is in `include/sharp.h`; all functions are thread-safe and each thread uses its own
scratch memory (thread-local), so the library can be called from a thread pool without locks.

```c
int   sharp_version(void);                          /* SHARP_VERSION (2) */
int   sharp_get_isa(void);  int sharp_set_isa(int isa);   int sharp_isa_available(int isa);
const char *sharp_isa_name(int isa);

/* measure the box (x0, y0, x1, y1) of a grey image; box may exceed the image, it is clipped */
int sharp_measure_u8(const uint8_t *img, int w, int h, ptrdiff_t stride, const int box[4], float iso, sharp_features *out);
int sharp_measure_f32(const float *img, int w, int h, ptrdiff_t stride, const int box[4], float iso, sharp_features *out);
/* same, from an in-memory JPEG (only the MCU rows covering the box are decoded) */
int sharp_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out);
int sharp_jpeg_size(const void *jpeg, size_t size, int *w, int *h);
/* same, from a Canon CR3 file: the embedded full-size JPEG is located and read, nothing else */
int sharp_measure_cr3(const char *path, const int box[4], float iso, sharp_features *out);
int sharp_cr3_jpeg(const char *path, uint64_t *offset, uint64_t *size, void **buf);   /* buf: sharp_free() */
void sharp_free(void *p);
/* many CR3 files with an internal thread pool (threads = 0: all cores); rc[i] per file */
int sharp_measure_cr3_batch(int n, const char *const *paths, const int *boxes, const float *isos,
                            int threads, sharp_features *out, int *rc);

/* decision model */
void sharp_model_default(sharp_model *m);   /* contrast model (below) */
void sharp_model_legacy(sharp_model *m);    /* version-1 model: fa4 box logistic in library features */
void sharp_model_get(sharp_model *m);  void sharp_model_set(const sharp_model *m);
void sharp_classify(sharp_features *f, float iso);  const char *sharp_band_name(int band);
void sharp_profile_ms(double ms[16], int reset);    /* per-stage timings of the calling thread */
```

Return codes: `0` ok, `SHARP_E_ARG -1`, `SHARP_E_NOMEM -2`, `SHARP_E_SMALL -3` (box under 32 px a
side after clipping), `SHARP_E_JPEG -4`, `SHARP_E_IO -5`, `SHARP_E_FORMAT -6` (not a CR3 with an
embedded JPEG: unknown or damaged layout), `SHARP_E_HEVC -7` (an HDR PQ CR3).

CR3 bodies: the front end reads the first track's sample (the full-size JPEG) of CR3s from every
Canon body that writes one. It was checked on 66 JPEG-bearing CR3s from 28 bodies (EOS R-series,
M-series, DSLRs from the 250D to the 1D X Mark III and four PowerShots; RAW and C-RAW, full frame and
crop; the list is in the r52 repository's docs/CR3-COMPATIBILITY.md): the JPEG bytes
equal `field/cr3.read_cr3` and `sharp_measure_cr3` equals `sharp_measure_jpeg` on those bytes and the
turbojpeg path (`SHARP_JPEG=turbo`) bit for bit. In HDR PQ mode (seen on EOS R5 Mark II and R8
samples) the first track, the preview and the thumbnail are HEVC and there is no JPEG: the CRAW
sample entry is checked before any read and the functions return `SHARP_E_HEVC`. A box walk that
runs past 64 MB before `mdat`, or a sample over 256 MB, returns `SHARP_E_FORMAT` instead of
allocating.

The region analysed is the box plus a 32 px margin, clipped to the image; boxes larger than
1200 px a side are capped to a centred 1200 px square (same rule as `focus_abs`).

### What the library sees (debug API)

```c
int  sharp_debug_version(void);             /* SHARP_DEBUG_VERSION (1); absent in older libraries */
int  sharp_measure_debug_u8(const uint8_t *img, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                            sharp_features *out, sharp_debug *dbg);
int  sharp_measure_debug_f32(const float *img, int w, int h, ptrdiff_t stride, const int box[4], float iso,
                             sharp_features *out, sharp_debug *dbg);
void sharp_debug_free(sharp_debug *dbg);    /* releases every buffer in *dbg and zeroes it */
```

The debug calls run the same measurement as `sharp_measure_u8` / `_f32`: the same region and the same
arithmetic on the same ISA path. `*out` is bit-identical to the normal call except for `ms`. This holds
on the AVX-512, AVX2 and scalar paths. The kernels are compiled twice from one template
(`measure_crop_t<DBG>`), so the normal path has no debug branches. The debug instantiation only copies
values out, into separate buffers. On an error return `*dbg` holds no buffers. The API is additive:
`SHARP_VERSION` and the `sharp_features` layout are unchanged, and callers detect the API with
`sharp_debug_version()`.

`sharp_debug` (all buffers owned by the library, freed by `sharp_debug_free`):

| field | content |
|---|---|
| `x0, y0, w, h`, `box`, `crop` | the analysed region in image pixels (box + 32 px margin, clipped, origin rounded down to even), the measured box in crop pixels, and the `w * h` grey levels as analysed |
| `noise_ref`, `noise_sigma`, `grain_energy[5]` | the noise estimates and the per-operator grain energies (Y - G1, G0.5 - G1, gradients of Y, G2, G0.5) |
| `blocks_x, blocks_y`, `block_sigma`, `block_range`, `block_grey`, `block_used`, `block_range_thr` | the 16 px noise blocks: high-pass sigma, mean local range, mean grey, and whether the block is in the flattest quarter that fed the estimate |
| `grain_w, grain_h`, `grain_sigma` | half-resolution map of the expected high-pass grain sigma at each grey level (`noise_ref * sqrt(nlf)`) |
| `tile, cell, n_off, offsets`, `es_c50_off`, `es_n50_off`, `tiles_c_off`, `tiles_n_off` | the steepness grid (160 px tiles from 40 px cells at `n_off` offsets) and the per-offset medians and qualifying tile counts; `es_c50` / `es_n50` are the means of the per-offset medians |
| `n_tiles`, `tiles` | every tile at every offset: rectangle, gated candidate counts, `es_c` / `es_n` value (NaN when the tile did not qualify) |
| `edge_c`, `edge_n` | `w * h` maps: 0 not a candidate, 1 gated candidate, 1 + k selected into the top 10 % of its tile at k offsets |
| `n_points`, `points`, `ob_amin`, `ob_rstep` | outline-blur points (position, blur sigma, weight, fine/coarse ratio, amplitude, pass flag) and the gates |
| `model`, `iso`, `z`, `t_b0 .. t_iso`, `ob_imputed`, `es, es2, hf, hp` | the model used, the logit and its terms (`z` is their float sum in `sharp_classify`'s order; `p = 1 / (1 + exp(-z))`) |
| `features` | a copy of `*out` |

Cost: the debug call adds about 4 ms per box on the largest boxes (the 40 largest boxes of the
high-ISO crop set, pinned to one Zen 5 core, measured through `python/sharplib.py`: median 20.4 ms
against 16.2 ms for AVX-512, 21.5 against 17.0 ms for AVX2, 55.3 against 52.1 ms for scalar). The time goes
into the copies of the crop, the noise, grain and edge maps, and the per-tile index tracking. The machine was
not idle during this measurement, so treat these numbers as approximate.

The normal calls do not pay for the debug API. The recording code sits in `#if SHARP_KERNEL_DEBUG` blocks of
`src/kernels_impl.inl`, and it is compiled only into separate units (`src/kernels_<isa>_dbg.cpp`, which
define `SHARP_KERNEL_DEBUG` and include `kernels_<isa>.cpp`). The normal kernels compile from the same source
as before, and their machine code is identical to a build without the debug API.

### Features (`sharp_features`)

Version-1 features (fa4 ports; they are not noise-corrected and drift with ISO):

| field | meaning | fa4 analogue |
|---|---|---|
| `noise_sigma` | sensor-noise sigma in grey levels: std of the Y - G(1) residual over the flattest quarter of 16 px blocks, divided by 0.62 | `fa_sn` |
| `es_q50`, `es_q75`, `es_max` | coherent-edge steepness quantiles over 160 px tiles: median of \|grad\| / local range at the top-10 % gradients whose direction agrees with the structure tensor (coherence >= 0.7), local range >= 40 | `fa_tile75` = `es_q75` |
| `tiles`, `tiles_total`, `edge_px` | tiles that qualified, tiles in the crop, candidate pixels | `fa_tiles` |
| `hf_snr` | ln(energy of the band-pass G(0.5) - G(1) over the box / white-noise energy at `noise_sigma`) | `fa_hf` (FFT band 0.16 - 0.30 cpx) |
| `hp_snr`, `band_energy`, `hp_energy` | the same for the high-pass Y - G(1), and the raw energies | - |
| `ob_med`, `ob_q25`, `ob_q75` | outline blur: blur sigma (px) of the major step edges from the sigma 2 / sigma 4 gradient ratio, weighted quantiles | `fa_ob` = `ob_med` |
| `ob_n`, `ob_cand` | edge points that passed the gates / non-maximum-suppression candidates | `fa_obn` (about 2.2 x `ob_n`) |
| `p_sharp`, `band` | decision of the current model | `fa_p_box`, `fa_band_box` |
| `ms` | wall time of the measurement (decode excluded) | |

Version-2 noise-robust features (see "Method"):

| field | meaning |
|---|---|
| `noise_ref` | high-pass (Y - G1) grain sigma at the mid-tones, NLF-normalised, grey levels (after the grain cap) |
| `es_n50`, `es_n75`, `tiles_n` | coarse-gated noise-corrected steepness: median / 75th percentile over tiles, tiles that qualified |
| `es_c50`, `es_c75`, `tiles_c` | fine-gated noise-corrected steepness, same statistics |
| `hf_n`, `hp_n` | ln(band-pass / high-pass energy over the box minus the grain's energy in that band), floored at 0.05 grey levels^2 |

NaN means "not available": the noise estimates and SNRs when the crop has no flat blocks
(noise-free synthetic images), steepness features when no tile qualifies, `ob_*` when fewer
than 50 outline candidates or 20 gated points exist.

### Python

```python
import sys; sys.path.insert(0, '/path/to/r52-sharplib/python')
import sharplib                                   # finds libsharp via SHARP_LIB, ../build, ../build/Release
f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)     # Features, f.as_dict()
f = sharplib.measure_jpeg(jpeg_bytes, box, iso)
f = sharplib.measure_u8(gray_uint8_array, box, iso)       # numpy array (any row stride) or bytes + width/height
res = sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)   # [(rc, Features), ...]
sharplib.set_isa('avx2'); sharplib.get_isa(); sharplib.available_isas()
m = sharplib.get_model(); sharplib.set_model(sharplib.legacy_model())
f, d = sharplib.measure_debug_u8(gray_uint8_array, box, iso)   # debug API: d['crop'], d['edge_c'], d['tiles'], ...
sharplib.debug_version()                          # 0 when the library has no debug API
```

`python -m sharplib FILE.CR3 x0 y0 x1 y1 [iso]` prints one measurement. The wrapper requires
library version 2 and has no dependency beyond the standard library, except the debug functions,
which return numpy arrays (the library buffers are copied and freed before they return).

### CLI

```
sharp_cli [--isa scalar|avx2|avx512] [--threads N|0] [--repeat K] [--box-col COL] [--out feat.csv] manifest.csv
sharp_cli --one FILE.CR3 x0 y0 x1 y1 [iso]
```

The manifest needs columns `path`, `af_box` (or `--box-col`, as `x0,y0,x1,y1` or
`x0 y0 x1 y1`) and `iso`. With one thread it also prints the per-stage ms/frame.

## Method (version 2)

The problem at high ISO: every fine-scale sharpness statistic rises with grain. fa4's steepness
and hf statistics both drift between ISO 3200 and 25600 on the same scene, so the legacy model
passes more noisy frames (on the ladder below its pass rate goes from 0.41 to 0.63).

**Noise level function.** The R5 II's embedded JPEG has grain whose variance depends on the grey
level. A fixed template `nlf2[grey]` (relative grain variance per grey level, measured once from
flat patches of real frames with `tools/ladder/noise_model.py`) gives the shape. Per frame, the
grain energy of each operator the features use (the Y - G1 high-pass, the G1 and G2 gradients,
the G0.5 gradient) is measured in the flattest quarter of the 16 px blocks, each block normalised
by `nlf2` at its mean grey, median over the blocks. The grain energy expected at a pixel is that
operator's value times `nlf2` at the pixel's local grey. The correction is therefore measured per
frame (no ISO lookup, so in-camera NR settings do not break it) and applied per pixel (dark and
bright regions get their own grain level).

**Grain cap (`src/grain.cpp`).** The flattest-quarter measurement assumes the crop has flat blocks.
A box full of sharp fine texture (woven fabric, printed paper, plaster) has none, so the measurement
reads the texture and the features subtract real detail. On the second real ISO ladder (in-focus F
and lightly defocused O series of four scenes, NR off) `noise_ref` at ISO 50 - 200 in a 384 px box
was 2.2 - 3.5 (basket F) and 4.2 - 4.7 (printed cutout F) against 0.4 - 0.6 for real grain, and the
sharp cutout scored p 0.39 - 0.54. Each measured operator energy is therefore capped at
`grain_cap` = 4 times the camera's own grain at the frame's ISO with High ISO NR off (twice the grain
sigma). The prior is a compiled table per ISO (50 - 51200, log-log interpolated) and operator,
NLF-normalised, measured as the median over the flat series of both real ISO ladders
(`tools/grain/build_prior.py`, same camera settings as every rated frame: Fine Detail, Sharpness 4,
NR off). In-camera NR only lowers the grain, so an NR-on frame keeps its own, lower measurement: the
cap is an upper bound, not an ISO lookup. The G2-gradient energy (used only by the outline blur's
noise bias) is not capped: its flat-block value is residual scene structure more than grain, even on
flat scenes, so there is no clean prior for it, and capping it cost 0.004 AUC on the rated set. The
ISO passed to `sharp_measure_*` now also enters the measurement; `iso <= 0` disables the cap.
`noise_ref` reports the capped high-pass value. The cap changes 28 of the 837 manifest frames
(8 bursts, ISO 400 - 4000, textured boxes) and costs no measurable time: three alternating AVX-512
runs of `tools/hiso/bench_crops.py` on one core (`taskset -c 2`, k = 5) gave main 5.53 / 5.21 / 5.48 and
this branch 5.19 / 5.25 / 5.42 ms/frame (AVX2 6.32 vs 6.30, scalar 18.49 vs 16.58 in one pair).

Effect (`tools/grain/grain_eval.py`, default coefficients unless stated; real2 = second real ladder,
ISO <= 1600 unless stated; base = main 8b8345c):

| check | base | grain cap |
|---|---|---|
| real2 box384, sharp (F) p mean / min: cutout | 0.45 / 0.39 | 0.72 / 0.62 |
| real2 box384, F p mean / min: basket | 0.26 / 0.18 | 0.29 / 0.21 |
| real2 box384, F p mean / min: cat (flat areas in the box) | 0.74 / 0.51 | 0.74 / 0.51 |
| real2 box384, defocused (O) p max, all ISO: basket / cat / cutout | 0.01 / 0.09 / 0.07 | 0.01 / 0.09 / 0.07 |
| real2 box384, F vs O AUC per scene, ISO <= 1600 / 3200 - 12800 / >= 25600 | 1.00 / 1.00 / 1.00 (cutout 0.75 at >= 25600) | same |
| real2 box384, F p at 25600 / 51200: cat, basket, cutout | 0.61 / 0.23, 0.20 / 0.19, 0.21 / 0.06 | same |
| real2 box192 (one 160 px tile), F p mean: basket / cutout | 0.37 / 0.13 | 0.27 / 0.12 |
| real2 box192, cutout F vs O AUC, ISO <= 1600 | 1.00 | 0.39 |
| real1 box384, series A p at <= 1600 / >= 3200; A vs B/C/D AUC | 0.745 / 0.567; 1.000 | same |
| synthetic ladder, shipped-band pass agreement 3200 / 6400 / 12800 / 25600 | 0.975 / 0.969 / 0.962 / 0.899 | 0.969 / 0.956 / 0.950 / 0.899 |
| full set, AUC of the shipped p (paired, burst bootstrap) | 0.827 | 0.829 [-0.005, +0.013] |
| full set, pass accuracy of the shipped band | 0.763 | 0.775 [+0.000, +0.030] |
| full set, refitted LOBO OOF AUC / accuracy | 0.795 / 0.743 | 0.797 [-0.008, +0.017] / 0.755 [-0.004, +0.032] |
| 48-frame slice, refitted OOF AUC | 0.627 | 0.638 (noise level +-0.07) |

Reading it: the cap fixes the grain estimate (`noise_ref` on the textured F frames at ISO 50 - 200
drops from 2.2 - 4.7 to the cap, 0.86 - 1.14, against 0.4 - 0.6 real grain) and lifts the printed cutout past 0.5; defocused frames do not
rise. The basket stays low because its contrast is small even with no grain subtraction at all
(p 0.44 with the grain set to zero), so the grain was not its limit. The 192 px box has a single
tile, where es_c50 - es_n50 jumps by +-0.02 between adjacent ISO rungs of the same scene; its changes
(both directions per frame) are within that noise, and the cutout's F and O frames all fail there
anyway (p <= 0.44).
The ladder loses 2 frames per rung at 3200 - 12800: two rated-sharp frames (R52_7291, R52_7310,
textured boxes at ISO 400 - 500) newly pass on the clean rung and fall back at the noisier rungs,
where the synthetic grain makes the measurement fall under the cap again. The 25600 rung's synthetic
grain (median `noise_ref` 5.95) is 1.45 times the camera's real grain at 25600 (4.10 on both real
ladders; the rung is extrapolated from the 12800 spectrum), so a cap under 2 x sigma breaks that rung
(k = 1.0 / 1.1 / 1.2 sigma: 0.78 / 0.79 / 0.87). Refit on the full set with the cap: `b0 -0.90882`,
`b_es 100.68669`, `b_es2 -103.24812`, `b_ob -0.83117`, `ob_missing -0.98336` (LOBO 0.755
[0.705, 0.808], AUC 0.796); not applied, the default coefficients are unchanged.

**es_n (coarse-gated steepness).** Per 160 px tile, candidate pixels are those whose coarse-scale
(sigma about 4) structure-tensor coherence is >= 0.7 and whose pre-smoothed local range (on
G(0.75)) is >= 40 grey levels. The top 10 % by G1 gradient magnitude are kept. The tile value is
`sqrt(mean((|grad G0.5|^2 - grain energy of that gradient) / range^2))`, with `grad G0.5` the
central difference of the G(0.5) image. Grain hardly moves the coarse gate or the pre-smoothed
range, and its energy is subtracted from the squared gradient before averaging, so the tile value
has no noise bias. It measures the steepness of the outlines (edges coherent at a coarse scale).

**es_c (fine-gated steepness).** The same range, ranking and value, but the gate is the coherence
of the fine pixel-gradient structure tensor with 0.8 x the expected grain energy removed from its
trace (the factor was chosen label-free on the ladder). It admits edges that are coherent at the
fine scale, i.e. feather detail, which only exists when the focus is right.

**Grid averaging.** `es_n50` / `es_c50` (and the 75th percentiles) are the tile medians averaged
over four placements of the 160 px tile grid, shifted by 0, 40, 80 and 120 px on both axes. With
a single grid the per-frame contrast es_c50 - es_n50 depended on where the tiles fell on the
subject (correlation 0.85 between one grid and the average), and out-of-fold accuracy ranged from
0.667 to 0.771 across grid shifts. Candidates are collected once per 40 px cell and the tiles of
every offset are assembled from cells, so the averaging costs about 1 ms per frame, not 4x.

**hf_n / hp_n.** Band-pass and high-pass energies over the box minus the grain's expected energy
in that band. They are computed but not used by the default model (they cost ladder invariance
and did not add accuracy out of fold).

**Default model (`SHARP_MODEL_CONTRAST`).**
`p = sigmoid(b0 + b_es * es_c50 + b_es2 * es_n50 + b_ob * ob_q25)` (with `ob_missing` in place
of the ob term when `ob_q25` is NaN), `b0 -1.06678`, `b_es 103.02996`, `b_es2 -105.25757`,
`b_ob -0.77780`, `ob_missing -0.92021`, no ISO term. The fit weighs es_c50 and es_n50 almost
exactly oppositely, so it reads their difference: how much steeper the fine coherent detail is
than the outlines. A soft frame has blurred detail and outlines alike; a sharp frame has fine
detail beyond its outlines. Bands: p >= 0.8 `sharp`, >= 0.5 `likely`, >= 0.2 `unsure`, else
`soft`; `noedge` when no tile qualified for es_c; `wrongpart` when a sharp/likely region has
`ob_n >= 22` outline points with `ob_med >= 3.0` px. Pass = `sharp` or `likely`.
The coefficients are a ridge logistic fit (ridge 1e-2 on standardised features) to the user's
ratings: `tools/hiso/fit_model.py --cols es_c50,es_n50,ob_q25`.

**Caveat on the specification.** The contrast specification (and the choice of the G0.5
gradient for the value) was chosen after trying about 14 specifications on the same 249 rated
frames. The figures below are out of fold for a fixed specification, but the choice of the
specification was not, so the gain over the legacy model is suggestive, not proven. The grid
averaging was added afterwards for a label-free reason (the feature should not depend on the tile
grid); it lowered the headline LOBO from 0.771 (the luckiest single grid) to 0.743, which is the
more honest figure for new data.

**Tried and rejected** (same labels, out of fold, and the ladder):

- lower-noise variants of the contrast: log ratio instead of difference, per-tile paired
  difference, shared selection for both gates, fine-only candidate set, mean instead of median
  over tiles, tile sizes 96 / 128 / 224 px, top 20 / 30 / 50 % instead of 10 %, soft coherence
  gates. None reduced the contrast's ladder spread by more than about 10 %; top 20 % was more
  accurate but its logit noisier, so it was not adopted;
- other tile geometries with a single grid (agent C): tiles of 80 / 120 / 240 px, overlapping
  tiles at stride 80 or 60 px: LOBO 0.695 - 0.751, each a single grid and so subject to the same
  grid luck; not adopted;
- `hf_n` as an extra term (+0.012 [-0.019, +0.043] LOBO, costs ladder invariance), `noise_ref`
  or an ISO term (worse out of fold);
- an edge-profile blur width (erf fit across coherent edges, sRGB-linearised): univariate AUC
  0.780 but redundant with es_c50 (Spearman -0.82); as an added term AUC +0.002
  [-0.022, +0.024];
- motion anisotropy (second harmonic of the directional blur): it separates motion blur only
  through the overall blur, and there are only 5 motion bursts.
- grain estimates for boxes without flat blocks, other than the cap (branch hiso-grain): a low
  quantile (2 / 5 / 10 %) of all block energies helps the basket (ISO 50 sigma 3.5 to 1.0) but not
  uniform texture (cutout 4.2 to 2.4, plaster wall 2.9 to 2.5, real grain 0.4); flat blocks from a
  wider region (768 / 1200 px around the box) help only where the texture ends inside it (cutout
  0.2 at 1200 px, wall still 2.5) and a full measurement of the 1200 px crop takes 3x the time; a spectral-shape test
  (gradient / high-pass energy ratio of the flat blocks, 2.4 - 2.5 for grain) separates the woven
  basket (4.3 - 10.6) but not print (cutout F 3.3 - 3.6, its defocused frames 2.7 - 3.4) or
  plaster (2.6 - 2.9); caps tighter than 2 x sigma break the synthetic 25600 rung (above); capping
  the G2-gradient energy too lifts the basket (box384 0.35) but costs 0.004 AUC of the shipped p and
  0.025 ladder agreement at 12800 against main.

## Accuracy

Ground truth is the user's own ratings only (249 rated single-box `testsel` frames in 53
bursts, 91 rated `sharp`; the blind-rater columns in r52 are Claude agents and were not used).
Pass/fail: band `sharp` or `likely` against the rating `sharp`. Out-of-fold (OOF) figures are
leave-one-burst-out (LOBO) with the specification refitted in each fold (pass = p >= 0.5);
10-fold x 20 grouped by burst gives 0.740 for the default (LOBO 0.743). CIs are cluster
bootstraps over bursts.

### Per-ISO table (full 837-frame manifest)

`tools/hiso/iso_table.py --box feat.csv` (836 of the 837 frames measured; one returns an error).
Cells are accuracy / AUC / balanced accuracy unless stated.

| row | ISO < 1600 | 1600 - 6400 | 6400 - 12800 | >= 12800 | all |
|---|---|---|---|---|---|
| all frames: n / pass share (no labels) | 159 / 0.396 | 384 / 0.305 | 224 / 0.268 | 69 / 0.101 | 836 / 0.295 |
| rated: n / share sharp | 35 / 0.257 | 115 / 0.330 | 82 / 0.451 | 17 / 0.412 | 249 / 0.365 |
| all-fail classifier accuracy | 0.743 | 0.670 | 0.549 | 0.588 | 0.635 |
| default model, OOF | 0.829 / 0.898 / 0.739 | 0.748 / 0.778 / 0.698 | 0.720 / 0.805 / 0.708 | 0.647 / 0.643 / 0.593 | 0.743 [0.694, 0.794] / 0.794 / 0.702 |
| legacy spec (es_q75, hf_snr, hp_snr, ob_q25, ISO), OOF | 0.829 / 0.795 / 0.703 | 0.687 / 0.723 / 0.620 | 0.659 / 0.774 / 0.646 | 0.588 / 0.671 / 0.586 | 0.691 [0.606, 0.774] / 0.749 / 0.644 |
| shipped default, in sample | 0.857 / 0.907 / 0.759 | 0.757 / 0.827 / 0.685 | 0.756 / 0.827 / 0.747 | 0.647 / 0.643 / 0.593 | 0.763 / 0.825 / 0.715 |

ISO >= 6400 out of fold: default 0.707 [0.620, 0.771], legacy spec 0.646. Paired OOF AUC
differences for the same specification: G0.5-gradient value against the earlier pixel-gradient
value +0.012 [+0.002, +0.025] (single grid); grid-averaged against single grid -0.006
[-0.064, +0.051]. Single grids shifted by 0 / 40 / 80 / 120 px scored LOBO 0.771 / 0.743 / 0.719 /
0.667 (AUC 0.801 / 0.767 / 0.786 / 0.701).

Reading the table:

- Read accuracy against the base rate. The all-fail classifier scores 0.743 below ISO 1600, so
  0.83 there is a modest gain; AUC and balanced accuracy are the fairer measures.
- ISO >= 12800 is weak: 17 labels in 8 bursts, AUC 0.64, balanced accuracy 0.59. The library
  passes only 10 % of the 69 frames in that bin (0.27 - 0.40 below). The 7 rated-sharp frames
  there have a contrast (es_c50 - es_n50) of 0.018 median, against 0.024 - 0.027 for sharp frames
  at lower ISO. The synthetic ladder shows no such drift, so the likely cause is in-camera noise
  reduction removing fine detail (which the ladder does not model) or the scenes; the labels
  cannot separate the two. Adding `noise_ref` or an ISO term to the model makes it worse out of
  fold (LOBO 0.763 / 0.759, >= 12800 accuracy 0.47 / 0.53), so neither is used.
- Per-ISO medians of any feature are dominated by the scenes in each bin, not by ISO.
- The most noise-invariant model (es_n50 + ob_q25 alone, ladder pass agreement >= 0.975 on every
  rung) scores LOBO 0.594 [0.482, 0.686], AUC 0.670. The contrast carries the accuracy and also
  most of the noise; with these features that trade-off is fundamental (see the ladder).

### Noise ladder (label-free)

`tools/ladder/`: the 159 clean low-ISO frames (ISO < 1600) are re-rendered at ISO 3200, 6400,
12800 and 25600 by adding synthetic grain with the camera's own measured noise power spectrum
and sigma(brightness) at that ISO (minus the frame's own noise), then re-encoding with the
camera's luma quantisation table. The rungs differ only by the grain, so any change of feature or
band is noise sensitivity. `ladder_eval.py` reports the library's shipped band;
`ladder_models.py` refits a specification on the rated frames (pass = p >= 0.5).

| rung | 3200 | 6400 | 12800 | 25600 |
|---|---|---|---|---|
| default, shipped band: 4-band agreement with clean | 0.937 | 0.912 | 0.868 | 0.736 |
| default, shipped band: pass agreement | 0.975 | 0.969 | 0.962 | 0.899 |
| default: flips pass-to-fail / fail-to-pass | 4 / 0 | 4 / 1 | 4 / 2 | 7 / 9 |
| default: pass rate (clean 0.396) | 0.371 | 0.377 | 0.384 | 0.409 |
| default: p_sharp change, median / half-IQR | +0.000 / 0.012 | +0.003 / 0.022 | +0.000 / 0.032 | +0.014 / 0.059 |
| default, single grid (before averaging): pass / 4-band agreement | 0.981 / 0.925 | 0.969 / 0.874 | 0.931 / 0.780 | 0.937 / 0.767 |
| legacy spec: pass agreement | 0.937 | 0.893 | 0.849 | 0.742 |
| legacy spec: flips pass-to-fail / fail-to-pass | 0 / 10 | 5 / 12 | 4 / 20 | 3 / 38 |
| legacy spec: pass rate (clean 0.409) | 0.472 | 0.453 | 0.509 | 0.629 |
| es_n50 + ob_q25 only: pass agreement | 0.994 | 1.000 | 0.981 | 0.975 |

Feature change against clean (median / half-IQR, rungs 3200 / 6400 / 12800 / 25600):
`es_n50` median -0.001 to 0.000, half-IQR 0.001 / 0.002 / 0.006 / 0.011; `es_c50` median
0.000 to +0.004, half-IQR 0.001 / 0.004 / 0.006 / 0.011; legacy `es_q75` median +0.001 / +0.009 /
+0.017 / +0.027; `noise_sigma` +0.28 to +5.6 grey levels; `hf_snr` -0.22 to -1.21. The default
model's errors on the ladder are nearly symmetric (its pass rate stays at 0.37 - 0.41); the legacy
model's are one-sided (it passes more noisy frames). Grid averaging made the default steadier up
to ISO 12800 (refit-model logit spread 0.101 / 0.227 / 0.307 against 0.124 / 0.288 / 0.418 with
one grid) and about the same at 25600 (0.517 against 0.533); the 25600 rung is extrapolated from
the 12800 noise spectrum, and its 16 flips of 159 are within the rung's noise.

Pass agreement (the frame kept pass or fail) and 4-band agreement (it kept its exact band) are
different measures. On the same build the previous default scored 0.937 / 0.925 / 0.925 pass
agreement and 0.836 / 0.761 / 0.774 band agreement at 6400 / 12800 / 25600, which is why earlier
reports quoted 0.92 - 0.95 and 0.76 - 0.84 for the same model.

### fa4b with library features swapped in (`tools/hiso/fa4_swap_n.py`)

This is what the r52 viewer would compute after integration: r52's own `focus_abs.classify`
(fa4b, with the detector's subject features unchanged) fed with library features. fa4b was
fitted on these labels, so every row is in sample for fa4b.

| configuration | all rated (249) | ISO >= 6400 (99) |
|---|---|---|
| fa4b with its own features | 0.819 | 0.798 |
| legacy library features (`es_q75`, `tiles`, `1.5 * hf_snr + 0.75`, `ob_med`, `ob_n`) | 0.827 [0.772, 0.872] | 0.808 |
| `es_c75` mapped as `fa_tile75` (affine fit on the ISO < 1600 frames) | 0.787 | 0.747 |
| fa4b box probability replaced by the library's `p_sharp` | 0.787 [0.724, 0.836] | 0.707 |

All rows are inside each other's confidence intervals. The legacy library features reproduce
fa4b. The new box model does not improve fa4b, whose accuracy comes mostly from the detector
stage (the `wrongpart` and `slight` ratings need the subject box). The library's default model
works on the box alone, without the detector.

### Equivalence of the version-1 features with fa4 (all 837 frames)

| fa4 feature | library feature | Pearson | Spearman |
|---|---|---|---|
| `fa_tile75` | `es_q75` | 0.998 | 0.998 |
| `fa_ob` | `ob_med` | 0.994 | 0.988 |
| `fa_sn` | `noise_sigma` | 0.869 | 0.930 |
| `fa_hf` | `hf_snr` | 0.444 (0.68 without one outlier) | 0.779 |
| `fa_obn` | `ob_n` | - | 0.996 (`ob_n >= 22` reproduces `fa_obn >= 50` on 100 % of frames) |

`hf_snr` is a difference of Gaussians over the box, not fa4's FFT band over Hann tiles; it ranks
frames the same way, and `fa_hf ~ 1.5 * hf_snr + 0.75` gives the closest band agreement.

## Speed

Measurement only (JPEG decode excluded), on 453 pre-decoded box crops of the evaluation set
(mean box 0.44 Mpx), `tools/hiso/bench_crops.py -k 3` under `flock` pinned to one core
(`taskset -c 2`), per-frame minimum of the passes, Zen 5 laptop on AC power. Measured by agent B2
at the final kernels (554d5b1 + 507336e, same code as this branch) interleaved with the 7d4f0c6
base in one session, load average 4.4-4.7 (the SMT sibling of the pinned core was partly busy):

| path | measure ms/frame (mean) | median | p90 | 7d4f0c6 mean, same session |
|---|---|---|---|---|
| AVX-512 | 5.58 | 1.67 | 16.05 | 7.04 |
| AVX2 | 6.25 | 1.81 | 17.85 | 8.24 |
| scalar | 19.38 | 7.50 | 55.18 | 19.76 |

A quieter single run (load 1.5) gave AVX-512 5.45 and AVX2 6.10 ms/frame.

Per-stage split (ms/frame, same session):

| stage | AVX-512 | AVX2 | scalar |
|---|---|---|---|
| binning + local range | 0.17 | 0.18 | 0.50 |
| pre-smoothed range | 0.28 | 0.30 | 1.00 |
| full-res blurs (G1, G0.5, G2), one streaming pass | 0.94 | 1.06 | 5.64 |
| noise blocks (NLF) | 0.57 | 0.66 | 1.61 |
| gradients + fine tensor | 0.55 | 0.60 | 2.11 |
| coarse scale | 0.55 | 0.59 | 2.63 |
| steepness (es, es_n, es_c; cells, 4 grid offsets) | 1.48 | 1.83 | 3.73 |
| band energies | 0.35 | 0.36 | 0.58 |
| outline blur | 0.74 | 0.75 | 1.77 |

The time scales with the box area (large boxes pull the mean up, hence median << mean). Version 1
measured 5.01 ms/frame (AVX-512) on the same crops; the noise-robust features and the grid
averaging cost about 2 ms, which the kernel work of 69551e0 / 554d5b1 won back for the most part.
AVX2 is within about 12 % of AVX-512 (the kernels are mostly memory-bound). The scalar path keeps
the separable local range (507336e), which is faster without vectors; its figure moved little.
`-march=znver4/znver5` and FMA contraction gave no measurable gain, so the generic AVX-512 flags
stay.

End to end (locate and read the JPEG from the CR3, decode the box's luma, measure; `sharp_cli`,
AVX-512, the 453 frames), measured by B2 at 554d5b1:

| | 7d4f0c6 | 554d5b1 (final kernels) |
|---|---|---|
| 1 thread (`taskset -c 2`), best wall ms/frame, two runs, load 3.3-9.6 | 18.05 / 20.99 | 17.61 / 18.63 |
| of which measure (thread time) | 7.54 / 8.46 | 6.02 / 6.30 |
| 16 threads (`--threads 0`), best wall ms/frame, two runs | 4.37 / 4.38 | 3.37 / 3.39 |
| 16 threads, frames/s | 229 | 296 |

A standalone run at load 1.5 gave 16.44 ms/frame on one core (measure 5.66) and 3.35 ms/frame
(about 300 frames/s) with 16 threads. On one core the JPEG crop decode is now the largest cost,
10-12 ms per frame in these loaded runs; B2 measured 6.2 ms against 15.5 ms for turbojpeg's
cropped decode on a quieter machine (d0ef181). With turbojpeg the end-to-end figures were about
32 and 5.0 ms/frame (23d5c6e). For comparison, r52's Python `focus_abs.measure` box pass takes
about 183 ms per frame for the measurement alone.

## Tests

`./build/sharp_test` (or `ctest`) runs:

- cross-ISA: a synthetic scene at three noise levels measured on every available path; tile
  counts within 1 (ties at the top-10 % threshold), noise estimates, SNRs and the steepness
  features (including `es_c50` / `es_c75`) within tolerance of the scalar path;
- noise robustness: the scene with added grain of several sigmas; `es_n50` and `es_c50` must move
  by less than 5 %, the contrast `es_c50 - es_n50` by less than 0.006, `hf_n` by less than
  `hf_snr`, and `p_sharp` by less than 0.10;
- box placement: the box moved by 20 and 40 px (half and one grid step) over the same scene;
  `es_c50` must change by less than 3 % relative, `es_n50` by less than 5 %, `tiles_c` by at most 1
  (60 and 100 px shifts are printed only, since they also change the content inside the box);
- models: the default kind is `SHARP_MODEL_CONTRAST` with `b_es > 0` and `b_es2 < 0`, the p
  formula matches `sharp_classify`, the default p does not depend on ISO, and the legacy formula
  holds;
- blur series: Gaussian blur sigma 0.6 - 4 with and without noise; `es_q75` must fall, `ob_med`
  must rise, `hf_snr` must fall when noise is present;
- API edge cases: box too small, box partly outside, box larger than the cap, row stride,
  invalid ISA, flat image (0 tiles, `noedge`).

`./build/debug_test` (ctest `debug_test`) checks the debug API on every available ISA path:

- the debug call's features equal the normal call's bit for bit (all fields except `ms`), for u8
  and f32 input, on synthetic scenes (clean, noisy and grainy, portrait, a box at the image edge, a
  small box, a box over the 1200 px cap, a flat image);
- the buffers explain the features: the per-offset medians are the medians of the listed tiles and
  `es_c50` / `es_n50` their means; the tile counts match; the selected pixels in `edge_c` / `edge_n`
  add up to the top-10 % counts of the qualifying tiles; `noise_sigma` is the median sigma of the
  used blocks / 0.62; `ob_cand`, `ob_n`, `ob_q25` and `ob_med` follow from the points; the terms add
  up to `z` and `p = 1 / (1 + exp(-z))`; the crop is the input region;
- error returns leave no buffers, and repeated calls release everything.

With `-DSHARP_TEST_MANIFEST=frames.csv` (columns `path`, `af_box`, `iso`; needs turbojpeg) ctest also runs
`debug_test_real`, which measures every 120th frame of the manifest the same way (`SHARP_TEST_EVERY` changes
the step). On the 837-frame manifest with every 8th frame (105 frames, 3 ISA paths, u8 and f32) all checks pass,
and the ctest suite passes under AddressSanitizer and UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`,
leak check on).

On the 837 real frames at c51ed3e and again at 507336e (AVX-512, AVX2 and scalar), `es_*`,
`es_n*`, `es_c*`, the tile counts and the bands are identical on every frame.

## Reproducing the figures

With `W` the work directory holding `frames.csv` (the manifest from `tools/make_manifest.py`) and
the ladder:

```
./build/sharp_cli --isa avx512 --threads 8 --out feat.csv $W/frames.csv
python tools/hiso/iso_table.py --box feat.csv                                      # per-ISO table
python tools/hiso/eval_b.py --box feat.csv --spec 'default:es_c50,es_n50,ob_q25'   # OOF, kf20, per bin
python tools/hiso/fit_model.py --box feat.csv --cols es_c50,es_n50,ob_q25          # model_default() coefficients
SHARP_LIB=build/libsharp.so python tools/ladder/ladder_eval.py --ladder $W/hiso/A/ladder/ladder.csv --out ladder_feat.csv
python tools/ladder/ladder_models.py --feat feat.csv --ladder-feat ladder_feat.csv --spec 'default:es_c50,es_n50,ob_q25'
SHARP_LIB=build/libsharp.so python tools/hiso/fa4_swap_n.py                       # needs the r52 repo
flock $W/hiso/bench.lock taskset -c 2 python tools/hiso/bench_crops.py -k 3        # timings
```

The ladder itself is built with `tools/ladder/noise_model.py` and then
`tools/ladder/make_ladder.py` (see their docstrings). The Python tools need numpy, pandas and
Pillow only (no scipy, no sklearn).

## Known limits

- ISO >= 12800 is the weak bin (see "Accuracy"): the library fails most frames there.
- The labels are 249 frames in 53 bursts; every accuracy difference under about 0.1 is inside
  the confidence interval, and the default specification was chosen on the same labels.
- The JPEG decode is still the largest single cost end to end. Canon writes the embedded JPEG
  without restart markers, so the entropy-coded rows above the box must be parsed (the crop
  decoder only skips them faster, it cannot jump over them). Batch across frames
  (`sharp_measure_cr3_batch`) to use the cores.
- The noise level function template is the R5 II's; other cameras need their own `nlf2` (the
  per-frame scale is measured, only the shape is fixed).
- Boxes under 32 px a side are refused; boxes over 1200 px are capped to a centred square.
- Only grey input; colour JPEGs are decoded to the luma plane.
- Built and tested on Linux (GCC 15, Clang) on a Zen 5 with all three paths forced through
  `SHARP_ISA`. The MSVC / clang-cl build is written for it but has not been run on Windows.

## Integration into r52 (proposed, not applied)

`field/frame.py` reads the CR3's embedded JPEG, decodes a cropped grey region, calls
`focus_abs.measure(y, box, iso)` for the box features and `focus_abs.classify(...)` with the
detector's subject features (fa4b). There are two ways to use the library:

1. As a drop-in for fa4's box measurement, keeping fa4b's decision (the swap check above): map
   `fa_tile75 = f.es_q75`, `fa_tiles = f.tiles`, `fa_hf = 1.5 * f.hf_snr + 0.75`,
   `fa_sn = f.noise_sigma`, `fa_ob = f.ob_med`, `fa_obn = round(f.ob_n / 0.45)`.
2. As a box-only decision without the detector: use `f.band` / `f.p_sharp` from the default model.

Load `python/sharplib.py` (or point `SHARP_LIB` at the binary), and use
`sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)` for whole-shoot passes. Bump the box
cache version so cached values are recomputed. `core/` (the AF research toolchain) is untouched.
