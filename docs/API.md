# sharp C API, Python binding and CLI reference

This page describes the public interface of the library in detail. The authoritative declarations are in
[`include/sharp.h`](../include/sharp.h); the Python binding is [`python/sharplib.py`](../python/sharplib.py).
For the method behind the features and the evaluation figures, see [RESEARCH-NOTES.md](RESEARCH-NOTES.md).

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
int   sharp_version(void);                          /* SHARP_VERSION (3) */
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

/* Subject mode (see "Subject mode" in docs/RESEARCH-NOTES.md) */
int sharp_measure_mask_u8(const uint8_t *gray, int w, int h, ptrdiff_t stride, const uint8_t *mask, float iso,
                          sharp_subject_features *out);
int sharp_measure_mask_debug_u8(const uint8_t *gray, int w, int h, ptrdiff_t stride, const uint8_t *mask, float iso,
                                sharp_subject_features *out, sharp_debug *dbg);
int sharp_measure_mask_ex_u8(const uint8_t *gray, int w, int h, ptrdiff_t stride, const uint8_t *mask,
                             const uint8_t *exclude, float iso, int flags, sharp_subject_features *out,
                             sharp_subject_features_ex *ex, sharp_mask_tile *tiles, int tiles_cap, sharp_debug *dbg);
int sharp_subject_rgb(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4], sharp_subject *out, uint8_t *mask);
int sharp_subject_rgb_seeded(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4], const uint8_t *seed,
                             sharp_subject *out, uint8_t *mask);
int sharp_subject_rgb_hybrid(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const int box[4], const uint8_t *seed,
                             const uint8_t *cam, sharp_subject *out, uint8_t *mask, int *how);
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

## What the library sees (debug API)

```c
int  sharp_debug_version(void);             /* SHARP_DEBUG_VERSION (3); absent in older libraries */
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
values out, into separate buffers. On an error return `*dbg` holds no buffers. Callers detect the API
with `sharp_debug_version()` and must check that it equals the `SHARP_DEBUG_VERSION` they were built
with, since `sharp_debug` embeds `sharp_features` and grows between versions. Version 2 of `sharp_debug`
(library version 3) adds `grain_measured[5]`
and `grain_limit[5]` after `grain_energy[5]`, and `tex_energy[3]`, `tex_grain[3]` and `tex_fallback`
after `ob_rstep`; its embedded `features` is the larger version-3 `sharp_features`. Every value the
debug struct reports is the one the measurement used (the capped grain, the grain the texture
measure subtracted). Version 3 (independent x / y tile-grid offsets, hiso-cover) keeps every field of
version 2 in its place and appends the grid fields (`n_grid`, `grid_*`) at the end; `tiles[].offset` is
now the grid index, and the per-offset arrays (`offsets`, `es_c50_off`, ...) describe the diagonal grids
(x offset = y offset).

`sharp_debug` (all buffers owned by the library, freed by `sharp_debug_free`):

| field | content |
|---|---|
| `x0, y0, w, h`, `box`, `crop` | the analysed region in image pixels (box + 32 px margin, clipped, origin rounded down to even), the measured box in crop pixels, and the `w * h` grey levels as analysed |
| `noise_ref`, `noise_sigma`, `grain_energy[5]` | the noise estimates and the per-operator grain energies used (Y - G1, G0.5 - G1, gradients of Y, G2, G0.5; after the grain cap) |
| `grain_measured[5]`, `grain_limit[5]` | per operator: the flat-block median before the cap and the cap (`grain_cap` x the ISO prior; NaN when that operator is not capped or `iso <= 0`); `grain_energy = min(measured, limit)` |
| `blocks_x, blocks_y`, `block_sigma`, `block_range`, `block_grey`, `block_used`, `block_range_thr` | the 16 px noise blocks: high-pass sigma, mean local range, mean grey, and whether the block is in the flattest quarter that fed the estimate |
| `grain_w, grain_h`, `grain_sigma` | half-resolution map of the expected high-pass grain sigma at each grey level (`noise_ref * sqrt(nlf)`) |
| `tile, cell, n_off, offsets`, `es_c50_off`, `es_n50_off`, `tiles_c_off`, `tiles_n_off` | the steepness grid (160 px tiles from 40 px cells, `n_off` = 4 offsets per axis) and the medians and qualifying tile counts of the diagonal grids (x offset = y offset = `offsets[k]`) |
| `n_grid`, `grid_x`, `grid_y`, `grid_es_c50`, `grid_es_n50`, `grid_tiles_c`, `grid_tiles_n` | every grid averaged (16: each pair of x and y offsets, the 4 diagonal grids first; 4 with `SHARP_TILES=legacy`): its offsets, per-grid medians and qualifying tile counts; `es_c50` / `es_n50` are the means of the per-grid medians over the grids that had a qualifying tile |
| `n_tiles`, `tiles` | every tile of every grid: grid index (`offset`), rectangle, gated candidate counts, `es_c` / `es_n` value (NaN when the tile did not qualify) |
| `edge_c`, `edge_n` | `w * h` maps: 0 not a candidate, 1 gated candidate, 1 + k selected into the top 10 % of its tile in k of the `n_grid` grids |
| `n_points`, `points`, `ob_amin`, `ob_rstep` | outline-blur points (position, blur sigma, weight, fine/coarse ratio, amplitude, pass flag) and the gates |
| `tex_energy[3]`, `tex_grain[3]`, `tex_fallback` | texture measure: box energies E2, E3, E0 of b2, b3, b0 and the grain G2, G3, G0 subtracted from them (before the self-check factor `tx_s`); NaN when not measured. `tex_fallback` is 1 when `p_sharp` came from `p_tex` (no edge tile, `tx_ok`) |
| `model`, `iso`, `z`, `t_b0 .. t_iso`, `ob_imputed`, `es, es2, hf, hp` | the model used, the logit and its terms (`z` is their float sum in `sharp_classify`'s order; `p = 1 / (1 + exp(-z))`); all NaN when `tex_fallback` is 1 |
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

## RAW luminance features

Two noise-free fine-detail features of a RAW Bayer window, independent of the RAW decoder: the caller
passes a `uint16` mosaic (the AF box plus a margin), its CFA phase, the black level per plane, the
read-noise variance per plane and the ISO. They reproduce r52's `field/rawfeat.py` (the numpy reference,
float32) to about 1e-6; the library computes in double precision.

```c
int    sharp_rawfeat_version(void);                 /* SHARP_RAWFEAT_VERSION (1); absent in older libraries */
int    sharp_raw_noise_table(int cap, double *iso, double *a);          /* built-in a(ISO); returns its length */
double sharp_raw_noise_a(double iso, const sharp_raw_noise *table);     /* NULL table: the built-in one */
int    sharp_raw_ob_variance(const uint16_t *ob, int w, int h, ptrdiff_t stride, int cfa, double var[4]);
int    sharp_raw_lum_features(const uint16_t *win, int w, int h, ptrdiff_t stride, int cfa,
                              const double black[4], const double ob_var[4], double iso,
                              const sharp_raw_noise *table, int threads, sharp_rawfeat *out);
```

- Planes are always in the order R, G1, G2, B, where G1 is the green on the red row. `cfa` gives the
  position of the red photosite in the top-left 2 x 2 of the mosaic: `SHARP_CFA_RGGB` 0, `GRBG` 1,
  `GBRG` 2, `BGGR` 3 (that is `(red_row << 1) | red_col`). Strides are in elements and may be negative.
- Method: each plane is black-subtracted and mean-removed, zero-filled on the full-resolution grid,
  multiplied by a separable Hann window (numpy `hanning`) and Fourier transformed. The band signal is the
  real part of the cross-spectrum (G1 + G2) x conj(R + B), summed over the radial bands
  REF 0.05 <= f < 0.10 and B2 0.15 <= f < 0.25 cycles per sensor pixel. Because the photon and read noise of
  different planes is independent, the cross-spectrum carries the scene signal without a noise term.
  The noise model of plane P is white with power `(a(ISO) max(mean_P, 0) + ob_var_P) w2 / 4` per cell;
  `z = S / sqrt(noise variance of the band sum)`.
- Outputs: `lum_r2post`, the posterior log10(S_B2 / S_REF) shrunk toward -1.5 (prior variance 0.25) by
  its noise variance; `lum_z2_log10 = log10(max(z_B2, 0.3))`; and the diagnostics `z_b2`, `z_ref`, `s_b2`,
  `s_ref`, `r2`, the band cell counts, plane means, noise powers, `a`, `w2` and timings.
- Implementation: the four planes are transformed at half resolution with pocketfft (real-to-complex,
  any size) and mapped to full-resolution frequencies with the half-pixel phase shift of each plane; every
  frequency inside the bands lies in the half-resolution fundamental band, so nothing aliases. `threads`
  1 uses the calling thread, 0 up to 4 threads (one per plane; only for planes of 32768 px or more), n up
  to min(n, 4). The result does not depend on the thread count or the ISA path.
- Odd last rows and columns are ignored. A window under 8 x 8 px returns `SHARP_E_SMALL` with every
  feature NaN; invalid arguments (NULL pointers, a non-finite black, ob_var or ISO, ISO <= 0, a bad table)
  return `SHARP_E_ARG`. Each thread keeps up to 16 MB of scratch between calls.
- `sharp_raw_ob_variance` takes an optical-black strip: per plane, the column means are removed and the
  population variance of the rest is returned (r52 uses sensor columns 8 to 247 of the window rows plus
  16 rows above and below).
- `sharp_raw_noise_a` interpolates the table linearly in ISO and clamps outside it. The built-in table
  (ISO 400 to 12800, EOS R5 Mark II) is the one the r52 merged model was fitted with.

## Features (`sharp_features`)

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

Version-2 noise-robust features (see "Method" in [RESEARCH-NOTES.md](RESEARCH-NOTES.md#method-versions-2-and-3)):

| field | meaning |
|---|---|
| `noise_ref` | high-pass (Y - G1) grain sigma at the mid-tones, NLF-normalised, grey levels (after the grain cap) |
| `es_n50`, `es_n75`, `tiles_n` | coarse-gated noise-corrected steepness: median / 75th percentile over tiles, tiles that qualified |
| `es_c50`, `es_c75`, `tiles_c` | fine-gated noise-corrected steepness, same statistics |
| `hf_n`, `hp_n` | ln(band-pass / high-pass energy over the box minus the grain's energy in that band), floored at 0.05 grey levels^2 |

Texture measure (hiso-tex; see "Texture measure" in [RESEARCH-NOTES.md](RESEARCH-NOTES.md#texture-measure-hiso-tex)):

| field | meaning |
|---|---|
| `tx` | texture above grain in b2 = G1 - G2 of Y over that in b3 = G1 - G2 of the 2x2-binned image; high on sharp texture, near 0 on defocused texture; NaN when `tx_ok` is 0 |
| `tx_ok` | 1 when the coarse band b3 holds texture above the grain (the validity flag) |
| `tx_s` | grain self-check factor (1 - 2), from the finest band Y - G0.5 |
| `p_tex` | sigmoid(4 ln(tx / 0.22)); used as `p_sharp` when no edge tile qualified (band `noedge`) and `tx_ok` |

NaN means "not available": the noise estimates and SNRs when the crop has no flat blocks
(noise-free synthetic images), steepness features when no tile qualifies, `ob_*` when fewer
than 50 outline candidates or 20 gated points exist.

## Python

```python
import sys; sys.path.insert(0, '<r52-sharplib>/python')
import sharplib                                   # finds libsharp via SHARP_LIB, ../build, ../build/Release
f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)     # Features, f.as_dict()
f = sharplib.measure_jpeg(jpeg_bytes, box, iso)
f = sharplib.measure_u8(gray_uint8_array, box, iso)       # numpy array (any row stride) or bytes + width/height
res = sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)   # [(rc, Features), ...]
sharplib.set_isa('avx2'); sharplib.get_isa(); sharplib.available_isas()
m = sharplib.get_model(); sharplib.set_model(sharplib.legacy_model())
f, d = sharplib.measure_debug_u8(gray_uint8_array, box, iso)   # debug API: d['crop'], d['edge_c'], d['tiles'], ...
sharplib.debug_version()                          # 0 when the library has no debug API
sf = sharplib.measure_mask_u8(gray_uint8_array, mask, iso)       # SubjectFeatures (mask: same shape, > 0 = subject)
sf, d = sharplib.measure_mask_debug_u8(gray_uint8_array, mask, iso)
sf, fx, tiles = sharplib.measure_mask_ex_u8(gray_uint8_array, mask, iso, exclude=None, flags=sharplib.MASK_REJECT)
s, m = sharplib.subject_rgb(rgb_uint8_hxwx3, box)                 # subject finder -> (Subject, 0/255 mask)
s, m = sharplib.subject_rgb(rgb_uint8_hxwx3, seed_box, seed=mask) # seeded finder
s, m, how = sharplib.subject_rgb_hybrid(rgb_uint8_hxwx3, seed_box, mask, cam)  # hybrid source
rc, r = sharplib.raw_lum_features(bayer_uint16, 'RGGB', black4, ob_var4, iso, threads=1)  # RawFeat, r.as_dict()
ob_var4 = sharplib.raw_ob_variance(ob_strip_uint16, 'RGGB')      # R, G1, G2, B
sharplib.raw_noise_a(iso); sharplib.raw_noise_table()           # a(ISO) of the noise model
```

`python -m sharplib FILE.CR3 x0 y0 x1 y1 [iso]` prints one measurement. The wrapper requires
library version 3 and has no dependency beyond the standard library, except the debug functions,
which return numpy arrays (the library buffers are copied and freed before they return).

## CLI

```
sharp_cli [--isa scalar|avx2|avx512] [--threads N|0] [--repeat K] [--box-col COL] [--out feat.csv] manifest.csv
sharp_cli --one FILE.CR3 x0 y0 x1 y1 [iso]
```

The manifest needs columns `path`, `af_box` (or `--box-col`, as `x0,y0,x1,y1` or
`x0 y0 x1 y1`) and `iso`. With one thread it also prints the per-stage ms/frame.
