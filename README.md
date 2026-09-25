# sharp: CPU-only sharpness / focus features for bird-photo culling

A small C++17 shared library with a plain C ABI that measures how sharp a region of a
photograph is. It was written for the Canon EOS R5 Mark II culling tools in the `r52`
repository, where the same measurements are currently made in Python + numpy
(`field/focus_abs.py`, the "fa4" box features) at about 183 ms per frame. The library
computes equivalent features in about 4 ms per frame on one core, plus the JPEG decode,
and needs no GPU, no scipy and no pybind11.

- one binary, three code paths chosen at load time: AVX-512 (F/BW/VL/DQ), AVX2 + FMA-capable
  CPUs (Zen 3, Skylake and later), and a portable scalar path (any x86-64, or non-x86);
- the three paths are the same kernel source compiled three times through a small vector
  abstraction, with fused multiply-add disabled everywhere, so element-wise results are
  bit-identical across paths and reductions agree to better than 1e-5;
- reads the embedded full-size JPEG straight out of a `.CR3` (ISO-BMFF walk, no raw decode)
  and decodes only the strip of MCU rows that covers the box, with libjpeg-turbo 3;
- C ABI + a ctypes wrapper (`python/sharplib.py`), a CLI for manifests, a self-test binary;
- builds with GCC, Clang, MSVC and clang-cl through CMake.

## Layout

```
include/sharp.h          public C API
src/sharp.cpp            dispatch (cpuid/xgetbv), model + bands, CR3 / JPEG front ends, thread pool
src/simd.h               VF vector type: AVX-512 (16 lanes), AVX2 (8 lanes), scalar (1 lane)
src/kernels_impl.inl     the measurement kernels, compiled once per path
src/kernels_{scalar,avx2,avx512}.cpp   one translation unit per path with its own ISA flags
src/internal.h           parameters, Gaussian kernels, workspace, stage timers
cli/sharp_cli.cpp        sharp_cli: manifest CSV -> feature CSV, benchmarking, single-file mode
tests/sharp_test.cpp     SIMD-vs-scalar equivalence, synthetic blur series, API edge cases
python/sharplib.py       ctypes binding (no numpy required; numpy arrays accepted)
tools/bench.sh           per-ISA benchmark over a manifest
tools/make_manifest.py   builds the evaluation manifest from the r52 caches (needs the r52 repo)
tools/evaluate.py        accuracy against the user's ratings (numpy + pandas only)
tools/fa4_swap.py        runs r52's fa4b classifier with the library's box features swapped in
```

## Build

Requirements: CMake 3.16+, a C++17 compiler, libjpeg-turbo 3 (turbojpeg, `tj3*` API) for the
JPEG / CR3 front ends. Without turbojpeg (`-DSHARP_WITH_TURBOJPEG=OFF`) only
`sharp_measure_u8` works and the JPEG entry points return `SHARP_E_JPEG`.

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
`-mavx512f -mavx512bw -mavx512vl -mavx512dq` (`/arch:AVX512`), the scalar unit at the x86-64
baseline (SSE2) so it runs on any CPU. `-ffp-contract=off` / `/fp:precise` keep the compiler from
fusing multiply-adds, which is what makes the paths agree.

On a non-x86 target only the scalar unit is built; the API is unchanged.

## Dispatch

At load time the library checks CPUID (and XGETBV for OS support of the ZMM/YMM state) and picks
the best available path. Override:

- environment variable `SHARP_ISA=scalar|avx2|avx512` (or `0|1|2`), read on first use; a value
  the CPU cannot run is ignored;
- `sharp_set_isa(SHARP_ISA_*)` at run time (`-1` returns to automatic); returns `< 0` when the
  path is not available;
- `sharp_get_isa()`, `sharp_isa_available(isa)`, `sharp_isa_name(isa)` to inspect.

`tests/sharp_test.cpp` runs every available path on the same images and checks that the
integer counts, the noise sigma, the steepness quantiles and the outline-blur statistics are
bit-identical, and that the log-energy ratios and `p_sharp` agree within 1e-5 relative.
On this machine (Zen 5) all three paths are available, so all three are tested.

## API

Everything is in `include/sharp.h`; all functions are thread-safe and each thread uses its own
scratch memory (thread-local), so the library can be called from a thread pool without locks.

```c
int   sharp_version(void);                          /* SHARP_VERSION (1) */
int   sharp_get_isa(void);  int sharp_set_isa(int isa);   int sharp_isa_available(int isa);
const char *sharp_isa_name(int isa);

/* measure the box (x0, y0, x1, y1) of an 8-bit grey image; box may exceed the image, it is clipped */
int sharp_measure_u8(const uint8_t *img, int w, int h, ptrdiff_t stride, const int box[4], float iso, sharp_features *out);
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

/* decision model: sharp_model_default / sharp_model_get / sharp_model_set, sharp_classify(f, iso) */
const char *sharp_band_name(int band);
void sharp_profile_ms(double ms[16], int reset);    /* per-stage timings of the calling thread */
```

Return codes: `0` ok, `SHARP_E_ARG -1`, `SHARP_E_NOMEM -2`, `SHARP_E_SMALL -3` (box under 32 px a
side after clipping), `SHARP_E_JPEG -4`, `SHARP_E_IO -5`, `SHARP_E_FORMAT -6` (not a CR3 with an
embedded JPEG).

The region analysed is the box plus a 32 px margin, clipped to the image; boxes larger than
1200 px a side are capped to a centred 1200 px square (same rule as `focus_abs`).

### Features (`sharp_features`)

| field | meaning | fa4 analogue |
|---|---|---|
| `noise_sigma` | sensor-noise sigma in grey levels: std of the Y - G(1) residual over the flattest quarter of 16 px blocks, divided by 0.62 | `fa_sn` |
| `es_q50`, `es_q75`, `es_max` | coherent-edge steepness quantiles over 160 px tiles: median of |grad| / local range at the top-10 % gradients whose direction agrees with the structure tensor (coherence >= 0.7), local range >= 40 | `fa_tile75` = `es_q75` |
| `tiles`, `tiles_total`, `edge_px` | tiles that qualified, tiles in the crop, candidate pixels | `fa_tiles` |
| `hf_snr` | ln(energy of the band-pass G(0.5) - G(1) over the box / white-noise energy at `noise_sigma`) | `fa_hf` (FFT band 0.16 - 0.30 cpx) |
| `hp_snr`, `band_energy`, `hp_energy` | the same for the high-pass Y - G(1), and the raw energies | - |
| `ob_med`, `ob_q25`, `ob_q75` | outline blur: blur sigma (px) of the major step edges from the sigma 2 / sigma 4 gradient ratio, weighted quantiles | `fa_ob` = `ob_med` |
| `ob_n`, `ob_cand` | edge points that passed the gates / non-maximum-suppression candidates | `fa_obn` (about 2.2 x `ob_n`, see below) |
| `p_sharp`, `band` | decision of the current model | `fa_p_box`, `fa_band_box` |
| `ms` | wall time of the measurement (decode excluded) | |

NaN means "not available": `noise_sigma` and the SNRs when the crop has no flat blocks
(noise-free synthetic images), `es_*` when no tile qualifies, `ob_*` when fewer than 50 outline
candidates or 20 gated points exist.

Implementation notes: the fine scales (Y, G0.5, G1, G2, gradient magnitudes) run at full
resolution; the local range, the steepness structure tensor, the coarse sigma-4 scale and its
tensor, and the outline NMS run on a 2x2 binned grid with the sigmas halved. This halves the
memory traffic of the expensive stages and is where most of the speed comes from; the feature
correlations below show the effect on the values.

### Decision model (`sharp_model`)

`p = sigmoid(b0 + b_es * es_q75 + b_hf * hf_snr + b_hp * hp_snr + b_ob * ob_q25 + b_iso * log2(iso / 1600))`,
bands `sharp` (p >= 0.8), `likely` (>= 0.5), `unsure` (>= 0.2), `soft`; `noedge` when no tile
qualifies, `wrongpart` when a sharp/likely region has `ob_n >= ob_min_n` outline points with
`ob_med >= ob_soft` (the outline is blurred while some texture is sharp: focus is on the wrong
part). The default model is the r52 fa4 box logistic expressed in the library's features
(coefficients below); `sharp_model_set` installs another one, `sharp_classify` re-applies the
current model to a `sharp_features`.

### Python

```python
import sys; sys.path.insert(0, '/path/to/r52-sharplib/python')
import sharplib                                   # finds libsharp via SHARP_LIB, ../build, ../build/Release
f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)     # Features, f.as_dict()
f = sharplib.measure_jpeg(jpeg_bytes, box, iso)
f = sharplib.measure_u8(gray_uint8_array, box, iso)       # numpy array (any row stride) or bytes + width/height
res = sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)   # [(rc, Features), ...]
sharplib.set_isa('avx2'); sharplib.get_isa(); sharplib.available_isas()
m = sharplib.get_model(); m.b_hf = ...; sharplib.set_model(m)
```

`python -m sharplib FILE.CR3 x0 y0 x1 y1 [iso]` prints one measurement. The wrapper has no
dependency beyond the standard library and works in a Python 3.14 venv.

### CLI

```
sharp_cli [--isa scalar|avx2|avx512] [--threads N|0] [--repeat K] [--box-col COL] [--out feat.csv] manifest.csv
sharp_cli --one FILE.CR3 x0 y0 x1 y1 [iso]
```

The manifest needs columns `path`, `af_box` (or `--box-col`, as `x0,y0,x1,y1` or
`x0 y0 x1 y1`) and `iso`. With one thread it also prints the per-stage ms/frame.

## Speed

837 frames of the r52 `testsel` set (R5 II 45 Mpx CR3s, the AF box as region, mean crop
0.44 Mpx after the margin), measured with `tools/bench.sh ... af_box 3` (best of 3 passes) on
a Zen 5 laptop (16 threads) on AC power. "measure" is the feature computation alone;
"wall" adds locating and reading the JPEG from the CR3 (about 3 MB) and the cropped
Huffman decode, and is per frame end to end.

| path | threads | measure ms/frame | wall ms/frame |
|---|---|---|---|
| scalar | 1 | 12.5 | 38.7 |
| AVX2 | 1 | 4.9 | 31.1 |
| AVX-512 | 1 | 4.5 | 29.6 |
| AVX2 | 16 | - | 3.6 |
| AVX-512 | 16 | - | 3.6 |

Per-stage split of the single-thread AVX-512 measurement (ms/frame): binning / local range / G1 / noise 0.96, gradients + coherence 0.60, tiles 0.55, band energies + G2 0.85, coarse scale 0.46, outline blur 0.67 (4.2 ms total in that run; run-to-run spread 4.1 - 4.5 ms)

For comparison, the Python `focus_abs.measure` box pass in r52 takes about 183 ms per frame
(same features, same frames), so the measurement itself is about 40 x faster and a whole-frame
pass including the decode about 6 x faster on one core and 50 x faster on all cores. The wall
time is dominated by the JPEG decode: Canon writes the embedded JPEG without restart markers,
so the Huffman decode of the rows above the box cannot be skipped or parallelised within a
frame. Batching across frames (`sharp_measure_cr3_batch`) is the way to use the cores.

AVX2 and AVX-512 are within noise of each other: the kernels are memory-bound on this CPU, and
the 2x2 binned grid already halved the traffic. On Skylake / Zen 3 the AVX2 path applies.

## Accuracy

Ground truth is the user's own ratings only (`ratings_user.csv` / `ratings_mapped.csv` in the
r52 caches: 249 rated single-box `testsel` frames in 53 bursts, 91 rated `sharp`; the blind
rater columns in r52 are Claude agents and were not used). "Accuracy" is the pass/fail rule
used by the viewer: the band `sharp` or `likely` counts as pass and is compared with the
rating being `sharp`. Confidence intervals are cluster bootstraps over bursts (2000 draws);
out-of-fold figures come from leave-one-burst-out (LOBO) and from 10-fold cross-validation
grouped by burst, repeated 20 times. `tools/evaluate.py` produces everything below.

### Equivalence with the fa4 box features (all 837 frames)

| fa4 feature | library feature | n | Pearson | Spearman |
|---|---|---|---|---|
| `fa_tile75` | `es_q75` | 787 | 0.998 | 0.998 |
| `fa_ob` | `ob_med` | 772 | 0.994 | 0.988 |
| `fa_sn` | `noise_sigma` | 814 | 0.869 | 0.930 |
| `fa_hf` | `hf_snr` | 814 | 0.444 (0.68 without one outlier at `fa_sn` = 0) | 0.779 |
| `fa_obn` | `ob_n` | 772 | - | 0.996 (`ob_n` is 0.45 x `fa_obn`; `ob_n >= 22` reproduces `fa_obn >= 50` on 100 % of the frames) |

The steepness and outline-blur features are the fa4 values to three digits. The noise sigma
uses the same construction as fa4 (median block std of the sigma-1 high-pass residual over the
flattest quarter of 16 px blocks, / 0.62); the median ratio library / fa4 is 1.00 - 1.04 at every
ISO from 320 to 12800, and the remaining scatter (Spearman 0.93) comes from the Gaussian kernel
truncation and the crop extent, which differ slightly. `hf_snr` is the one feature that is not a direct port: fa4 measures the 0.16 - 0.30 cpx
band with an FFT over 128 px Hann tiles, the library with a G(0.5) - G(1) difference of
Gaussians over the whole box; the two agree on rank (Spearman 0.78) but not on scale, so the
fa4 coefficient cannot be applied to it unchanged. On these frames the affine map
`fa_hf ~ 1.5 * hf_snr + 0.75` gives the closest band agreement with fa4 (grid search over
scale 1.5 - 3 and shift 0 - 1 on all 837 frames, by number of band changes, labels not used).

### fa4 with the library's box features swapped in (`tools/fa4_swap.py`)

This is what the r52 viewer would compute after integration: r52's own `focus_abs.classify`
(fa4b, with the detector's subject features unchanged) fed with `es_q75`, `tiles`,
`1.5 * hf_snr + 0.75`, `ob_med` and `ob_n`.

| | all rated (n = 249) | ISO >= 6400 (n = 99) | band changes / 837 | pass changes / 837 |
|---|---|---|---|---|
| fa4 with its own features | 0.819 [0.754, 0.868] | 0.798 [0.677, 0.889] | - | - |
| fa4 with library features, hf uncalibrated | 0.799 | 0.778 | 240 | 85 |
| fa4 with library features, hf = 1.5 * hf_snr + 0.75 | 0.827 | 0.808 | 108 | 33 |

The differences are well inside the confidence interval of the baseline (the 249 rated frames
cannot resolve a 1 % change), so the library reproduces the fa4 decision within the noise of
the labels: 33 of 837 frames change between pass and fail, almost all of them at the
`likely` / `unsure` border or in the `wrongpart` gate.

### The library's own model (box features only, no detector)

The library's default model is that same fa4 logistic expressed in library features
(`b0 -5.72095`, `b_es 19.9578`, `b_hf 0.9717`, `b_iso 0.2835`, `ob_soft 3.0`, `ob_min_n 22`).
On the rated frames its band agrees with r52's stored box-only band (`fa_band_box`, the fa2
model) on 80.5 % of all 837 frames and scores:

| model | all rated | ISO >= 6400 |
|---|---|---|
| r52 box-only band (fa2) | 0.687 [0.580, 0.778] | 0.616 [0.448, 0.771] |
| library default model | 0.715 | 0.677 |
| r52 fa4b (box + detector) | 0.819 [0.754, 0.868] | 0.798 [0.677, 0.889] |

Refitting logistic models on the library's features (ridge, out of fold) does not beat that:

| model (features) | LOBO acc [95 % CI] | 10-fold x 20 | AUC | ISO >= 6400 [CI] | difference vs fa4 [CI] |
|---|---|---|---|---|---|
| AF box: es75 + hf + iso | 0.683 [0.598, 0.767] | 0.682 | 0.753 | 0.667 [0.550, 0.791] | -0.137 [-0.233, -0.029] |
| AF box: es75 + hf + hp + ob25 + iso | 0.683 [0.601, 0.768] | 0.687 | 0.743 | 0.636 [0.521, 0.750] | -0.137 [-0.232, -0.040] |
| subject box: es75 + hf + iso | 0.711 [0.626, 0.797] | 0.706 | 0.760 | 0.727 [0.629, 0.837] | -0.108 [-0.188, -0.033] |
| subject box: es75 + hf + hp + ob25 + iso | 0.723 [0.635, 0.796] | 0.716 | 0.771 | 0.758 [0.645, 0.842] | -0.096 [-0.172, -0.024] |
| subject + AF box, 6 features + iso | 0.739 [0.663, 0.810] | 0.732 | 0.787 | 0.768 [0.631, 0.873] | -0.080 [-0.155, -0.014] |
| fallback: subject box, else AF box | 0.719 [0.657, 0.779] | 0.712 | 0.768 | 0.707 [0.627, 0.807] | -0.100 [-0.173, -0.026] |

LOBO accuracy of the AF-box model by ISO: below 1600 0.800 (n 35, fa4 0.829), 1600 - 6400
0.687 (n 115, fa4 0.835), 6400 - 12800 0.646 (n 82, fa4 0.793), 12800 0.588 (n 17, fa4
0.824). Per-ISO fa4 figures are on the same frames; the ISO 12800 bin is 17 frames and its CI
spans 0.35 - 0.8.

Reading: sharpness of the AF box alone, however measured, gets about 0.69, and that is what
`fa_band_box` also gets. The gap to fa4 (0.82) is the detector: the `wrongpart` ratings (61 of
249) and the `slight` ratings need the subject box and the fa4b subject features. Measuring
the detector's subject box with the library instead of the AF box recovers about a third of
that gap (0.72 - 0.74) without any detector-derived feature, and most of it at ISO >= 6400
(0.76 - 0.77 vs fa4 0.80). So the library is a drop-in for the box measurement, not a
replacement for the detector stage. No model in the table was fitted on more than 237 rated
frames; the fitted raw-scale coefficients printed by `tools/evaluate.py` are not used as the
default because of that (and because hf and hp are collinear and take opposite signs in the
fit).

## Tests

`./build/sharp_test` (or `ctest`) runs:

- ISA equivalence: a synthetic scene (edges, texture, gradients) at three noise levels
  measured on every available path; integer counts, noise sigma, es quantiles and outline
  stats must be bit-identical to the scalar path, hf / hp / p within 1e-5 relative;
- blur series: the scene at Gaussian blur sigma 0.6 - 4 with and without noise; `es_q75` must
  fall monotonically (or become NaN when nothing qualifies), `ob_med` must rise, `hf_snr` must
  fall when noise is present; the noise estimate must be within 25 % of 1.41 x the true white
  noise (the 0.62 divisor is calibrated for camera JPEG grain, which is not white);
- API edge cases: box too small, box partly outside, box larger than the cap, row stride,
  invalid ISA, flat image (0 tiles, `noedge`).

## Known limits

- The JPEG decode is most of the wall time (about 25 of 30 ms single-threaded). Decoding a
  smaller embedded preview would be faster but changes the features; not done.
- `hf_snr` is not the fa4 FFT statistic; it ranks frames the same way but needs the affine
  map above (already folded into the default model) when used with fa4's coefficients.
- `noise_sigma` on white noise reads 1.41 x the true sigma; the 0.62 divisor matches camera
  grain, as in fa4.
- Boxes under 32 px a side are refused; boxes over 1200 px are capped to a centred square.
- Only 8-bit grey input; colour JPEGs are decoded to grey by turbojpeg (the luma plane).
- The library was built and tested on Linux (GCC 15, Clang) on a Zen 5 with all three paths
  forced through `SHARP_ISA`. The MSVC / clang-cl build is written for it (per-file `/arch`,
  `/fp:precise`, `__declspec` exports, `_WIN32` file I/O) but has not been run on Windows in
  this session.
- Evaluation labels are 249 frames in 53 bursts; every accuracy difference under about 0.1 is
  inside the confidence interval.

## Integration into r52 (proposed, not applied)

`field/frame.py` currently reads the CR3's embedded JPEG, decodes a cropped grey region with
`field/tjdec.py`, and calls `focus_abs.measure(y, box, iso)` for the box features, then
`focus_abs.classify(...)` with the detector's subject features (fa4b). To use the library:

1. Build `libsharp.so` / `sharp.dll` and put `python/sharplib.py` next to `field/` (or point
   `SHARP_LIB` at the binary). Loading is lazy and pure ctypes, like `field/tjdec.py`.
2. In the frame pipeline replace the box-measurement call with
   `f = sharplib.measure_jpeg(jpeg_bytes, box, iso)` on the JPEG bytes already read (or
   `sharplib.measure_u8(y, box, iso)` on the decoded grey crop, passing the crop's own
   coordinates), and map the fields: `fa_tile75 = f.es_q75`, `fa_tiles = f.tiles`,
   `fa_hf = 1.5 * f.hf_snr + 0.75`, `fa_sn = f.noise_sigma`, `fa_ob = f.ob_med`,
   `fa_obn = round(f.ob_n / 0.45)` (or change `OB_MIN_N` to 22 where the library's count is
   used). Keep `focus_abs.classify` and the detector features as they are: the swap check above
   is exactly this configuration.
3. For whole-shoot passes use `sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)`; it
   reads and decodes inside the library's own thread pool (about 4 ms per frame on 16 threads).
4. Bump the box cache version (`f7:` keys) so cached fa4 values are recomputed, since the
   `fa_hf` and `fa_sn` values differ slightly.
5. `core/` (the AF research toolchain) is untouched and does not depend on this.
