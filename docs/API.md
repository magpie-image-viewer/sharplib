# sharp C API, Python binding and CLI reference

This page describes the public interface of the library in detail. The authoritative declarations are in
[`include/sharp.h`](../include/sharp.h); the Python binding is [`python/sharplib.py`](../python/sharplib.py).
For the method behind the features and the evaluation figures, see [RESEARCH-NOTES.md](RESEARCH-NOTES.md).

## Dispatch

At load time the library checks CPUID (and XGETBV for OS support of the ZMM/YMM state) and picks
the best available path. Override:

- environment variable `SHARP_ISA=scalar|avx2|avx512|neon` (or `0|1|2|3`), read on first use; a
  value the CPU cannot run is ignored. `SHARP_SIMD` takes the same values and is read only when
  `SHARP_ISA` is unset. `neon` exists on AArch64 builds only, `avx2` and `avx512` on x86-64 only;
- `sharp_set_isa(SHARP_ISA_*, &active)` at run time (`-1` returns to automatic); returns `IC_E_ARG` when
  the path is not available, otherwise the path now in use in `*active`;
- `sharp_get_isa(&isa)`, `sharp_isa_available(isa, &ok)`, `sharp_isa_name(isa)` to inspect.

JPEG decoder switches (for comparisons and debugging): `SHARP_JPEG=turbo` forces the turbojpeg
decode, `SHARP_JPEG_SERIAL=1` uses the plain serial Huffman skip, `SHARP_JPEG_CHAINS=1..4` sets
the number of interleaved skip chains (default 3). All give the same pixels.

## API

Everything is in `include/sharp.h` (it includes one header per domain from `include/sharp/`); all functions are thread-safe and each thread uses its own
scratch memory (thread-local), so the library can be called from a thread pool without locks.

```c
int32_t sharp_abi_version(void);                    /* SHARP_ABI_VERSION (4) */
int32_t sharp_struct_size(int32_t id);              /* sizeof of a public struct (enum sharp_struct); 0 = unknown id */
const char *sharp_last_error(void);                 /* text of the last failure on this thread */
ic_status sharp_get_isa(int32_t *out);  ic_status sharp_set_isa(int32_t isa, int32_t *active);
ic_status sharp_isa_available(int32_t isa, int32_t *out);  const char *sharp_isa_name(int32_t isa);

/* measure the half-open box [x0, x1) x [y0, y1) of a grey image (IC_U8 or IC_F32); the box may exceed the
 * image, it is clipped */
ic_status sharp_measure(const ic_image *img, const ic_box *box, float iso, sharp_features *out);
/* same with the steepness tile of tile_px (multiple of 4, 32..960) instead of 160; the tile floors scale with the area */
ic_status sharp_measure_tile(const ic_image *img, const ic_box *box, float iso, int32_t tile_px, sharp_features *out);
/* sharp_measure plus es_q75 at n_tiles (0..8) tile sizes in one pass: es_q75[i] equals sharp_measure_tile(tiles[i]).es_q75 */
ic_status sharp_measure_tiles(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles, int32_t n_tiles, sharp_features *out, float *es_q75);
/* same, with a per-sample range floor on the extra tile sizes: range_floor (IC_F32 grey on the half grid of img, values finite
 * and >= 0) raises the local-range floor of each binned sample to max(40, its value); NULL = sharp_measure_tiles. The
 * caller derives it from the frame's own noise (Magpie's Noise Range Floor). An addition within ABI 4: probe it */
ic_status sharp_measure_tiles_nf(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles, int32_t n_tiles, sharp_features *out, float *es_q75, const ic_image *range_floor);
/* same, from an in-memory JPEG (only the MCU rows covering the box are decoded) */
ic_status sharp_measure_jpeg(const void *jpeg, size_t size, const ic_box *box, float iso, sharp_features *out);
ic_status sharp_jpeg_size(const void *jpeg, size_t size, int32_t *width, int32_t *height);
/* grey (Y) plane of the half-open region as an IC_U8 image of exactly the region's size, pixels identical to
 * turbojpeg's TJPF_GRAY; only the entropy data above the crop is parsed, which beats turbojpeg on small crops */
ic_status sharp_jpeg_luma(const void *jpeg, size_t size, const ic_box *region, const ic_image *out);
/* decode a JPEG whole (region NULL) or cropped to a full-resolution region, at 1/scale_denom (1, 2, 4, 8), into the
 * caller's IC_GREY (luma) or IC_RGB8 image of exactly the scaled region's size [x0 / s, ceil(x1 / s)); pixels identical
 * to libjpeg-turbo's cropped, scaled decode (TJPF_GRAY / TJPF_RGB); no allocation crosses the ABI.
 * An addition within ABI 4: probe it with dlsym / hasattr */
ic_status sharp_jpeg_decode(const void *jpeg, size_t size, const ic_box *region, int32_t scale_denom, const ic_image *out);
/* same, from a Canon CR3 file: the embedded full-size JPEG is located and read, nothing else */
ic_status sharp_measure_cr3(const char *path, const ic_box *box, float iso, sharp_features *out);
ic_status sharp_cr3_jpeg(const char *path, sharp_blob **out);   /* blob: data, size, offset; sharp_free_blob() */
void      sharp_free_blob(sharp_blob *blob);
/* many CR3 files with an internal thread pool (threads <= 0: all cores); rc[i] per file, *n_ok = successes */
ic_status sharp_measure_cr3_batch(int32_t n, const char *const *paths, const ic_box *boxes, const float *isos,
                                  int32_t threads, sharp_features *out, ic_status *rc, int32_t *n_ok);

/* decision model */
ic_status sharp_model_default(sharp_model *m);   /* contrast model (below) */
ic_status sharp_model_legacy(sharp_model *m);    /* version-1 model: fa4 box logistic in library features */
ic_status sharp_model_get(sharp_model *m);  ic_status sharp_model_set(const sharp_model *m);
ic_status sharp_classify(sharp_features *f, float iso);  const char *sharp_level_name(int32_t level);
ic_status sharp_profile_ms(double *out16, int32_t reset);   /* per-stage timings of the calling thread */

/* Subject mode (see "Subject mode" in docs/RESEARCH-NOTES.md); gray is IC_U8 / IC_GREY, rgb is IC_U8 / IC_RGB8 */
ic_status sharp_measure_mask(const ic_image *gray, const uint8_t *mask, float iso, sharp_subject_features *out);
ic_status sharp_mask_debug(const ic_image *gray, const uint8_t *mask, float iso, sharp_subject_features *out,
                           sharp_debug *dbg);
ic_status sharp_mask_ex(const ic_image *gray, const uint8_t *mask, const uint8_t *exclude, float iso, int32_t flags,
                        sharp_subject_features *out, sharp_subject_features_ex *ex, sharp_mask_tile *tiles,
                        int32_t tiles_cap, sharp_debug *dbg);
ic_status sharp_subject_rgb(const ic_image *rgb, const ic_box *box, sharp_subject *out, uint8_t *mask);
ic_status sharp_subject_rgb_seeded(const ic_image *rgb, const ic_box *box, const uint8_t *seed, sharp_subject *out,
                                   uint8_t *mask);
ic_status sharp_subject_rgb_hybrid(const ic_image *rgb, const ic_box *box, const uint8_t *seed, const uint8_t *cam,
                                   sharp_subject *out, uint8_t *mask, int32_t *how);
```

ABI 4 conventions. Every call returns an `ic_status` (`IC_OK` 0 or a negative `IC_E_*`), takes images as
`ic_image` (data, `width`, `height`, `stride` in elements, `pixel`, `layout`; from imgcore) and boxes as the
half-open `ic_box`, and returns counts through `int32_t *` out-parameters. The `_u8` and `_f32` pairs are
merged: the pixel type is in the image. The only calls that do not return a status are the frees
(`sharp_free_*`, `*_close`) and the name or text getters. `threads <= 0` always means all cores. There are
no per-module version functions: `sharp_abi_version()` is the one version, and `sharp_struct_size(id)` lets a
caller check that its struct layouts match the library. Pixel boxes stay half-open integers; the crawl, pdiff
and KLT calls and `sharp_defocus_cue.rect` keep float boxes.
`sharp_raw_gated_cross` (the result of `sharp_raw_mosaic_gated_cross`) has the id `SHARP_STRUCT_RAW_GATED_CROSS`, appended
after `SHARP_STRUCT_RAW_EDGE_WIDTH`; a library built before it returns 0 for that id. ABI stays 4.

Return codes: `IC_OK` 0, `IC_E_ARG -1`, `IC_E_NOMEM -2`, `IC_E_SMALL -3` (box under 32 px a side after
clipping), `IC_E_IO -4`, `IC_E_FORMAT -5` (not a CR3 with an embedded JPEG: unknown or damaged layout),
`IC_E_DECODE -6` (a JPEG that does not decode, or an HDR PQ CR3), `IC_E_INTERNAL -7`.

CR3 bodies: the front end reads the first track's sample (the full-size JPEG) of CR3s from every
Canon body that writes one. It was checked on 66 JPEG-bearing CR3s from 28 bodies (EOS R-series,
M-series, DSLRs from the 250D to the 1D X Mark III and four PowerShots; RAW and C-RAW, full frame and
crop; the list is in the Magpie repository's docs/CR3-COMPATIBILITY.md): the JPEG bytes
equal `field/cr3.read_cr3` and `sharp_measure_cr3` equals `sharp_measure_jpeg` on those bytes and the
turbojpeg path (`SHARP_JPEG=turbo`) bit for bit. In HDR PQ mode (seen on EOS R5 Mark II and R8
samples) the first track, the preview and the thumbnail are HEVC and there is no JPEG: the CRAW
sample entry is checked before any read and the functions return `IC_E_DECODE`. A box walk that
runs past 64 MB before `mdat`, or a sample over 256 MB, returns `IC_E_FORMAT` instead of
allocating.

The region analysed is the box plus a 32 px margin, clipped to the image; boxes larger than
1200 px a side are capped to a centred 1200 px square (same rule as `focus_abs`).

## What the library sees (debug API)

```c
ic_status sharp_measure_debug(const ic_image *img, const ic_box *box, float iso, sharp_features *out,
                              sharp_debug *dbg);          /* img: IC_U8 or IC_F32 grey */
void      sharp_free_debug(sharp_debug *dbg);             /* releases every buffer in *dbg and zeroes it */
```

The debug calls run the same measurement as `sharp_measure`: the same region and the same
arithmetic on the same ISA path. `*out` is bit-identical to the normal call except for `ms`. This holds
on the AVX-512, AVX2 and scalar paths. The kernels are compiled twice from one template
(`measure_crop_t<DBG>`), so the normal path has no debug branches. The debug instantiation only copies
values out, into separate buffers. On an error return `*dbg` holds no buffers. Callers check
`sharp_struct_size(SHARP_STRUCT_DEBUG)` against `sizeof(sharp_debug)` (and `SHARP_DEBUG_VERSION` for the
field set), since `sharp_debug` embeds `sharp_features` and grows between versions. Version 2 of `sharp_debug`
(library version 3) adds `grain_measured[5]`
and `grain_limit[5]` after `grain_energy[5]`, and `tex_energy[3]`, `tex_grain[3]` and `tex_fallback`
after `ob_rstep`; its embedded `features` is the larger version-3 `sharp_features`. Every value the
debug struct reports is the one the measurement used (the capped grain, the grain the texture
measure subtracted). Version 3 (independent x / y tile-grid offsets, hiso-cover) keeps every field of
version 2 in its place and appends the grid fields (`n_grid`, `grid_*`) at the end; `tiles[].offset` is
now the grid index, and the per-offset arrays (`offsets`, `es_c50_off`, ...) describe the diagonal grids
(x offset = y offset).

`sharp_debug` (all buffers owned by the library, freed by `sharp_free_debug`):

| field | content |
|---|---|
| `x0, y0, w, h`, `box`, `crop` | the analysed region in image pixels (box + 32 px margin, clipped, origin rounded down to even), the measured box in crop pixels, and the `w * h` grey levels as analysed |
| `noise_ref`, `noise_sigma`, `grain_energy[5]` | the noise estimates and the per-operator grain energies used (Y - G1, G0.5 - G1, gradients of Y, G2, G0.5; the flat-block medians, no cap) |
| `grain_measured[5]`, `grain_limit[5]` | per operator: the flat-block median (equal to `grain_energy`) and the cap, always NaN (the library applies no grain cap; the field stays for the layout of the struct) |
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
read-noise variance per plane and the ISO. They reproduce Magpie's `field/rawfeat.py` (the numpy reference,
float32) to about 1e-6; the library computes in double precision.

```c
ic_status sharp_raw_noise_a(double iso, const sharp_raw_noise *table, double *out);  /* table required */
ic_status sharp_raw_ob_variance(const ic_image *ob, int32_t cfa, double var[4]);       /* ob: IC_U16 grey */
ic_status sharp_raw_lum_features(const ic_image *win, int32_t cfa, const double black[4], const double ob_var[4],
                                 double iso, const sharp_raw_noise *table, int32_t threads, sharp_rawfeat *out);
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
- Odd last rows and columns are ignored. A window under 8 x 8 px returns `IC_E_SMALL` with every
  feature NaN; invalid arguments (NULL pointers, a non-finite black, ob_var or ISO, ISO <= 0, a bad table)
  return `IC_E_ARG`. Each thread keeps up to 16 MB of scratch between calls.
- `sharp_raw_ob_variance` takes an optical-black strip: per plane, the column means are removed and the
  population variance of the rest is returned (Magpie uses sensor columns 8 to 247 of the window rows plus
  16 rows above and below).
- `sharp_raw_noise_a` interpolates the caller's table linearly in ISO and clamps outside it. The library has
  no built-in table (it was an EOS R5 Mark II table); a NULL table is `IC_E_ARG`. The caller supplies a, for
  example from `sharp_raw_noise_frame` (below), as a one-entry table.
- `sharp_raw_noise_frame` measures a for one frame: the noise slope of `var = a m + b` per green plane, from the
  quincunx residual of G1 and G2 in 32 x 32 plane-pixel tiles of a band of the mosaic (lower quartile of the tile
  variance per mean bin, weighted slope through the origin after the Dark Strip variance b is taken off). Inputs:
  the band (`IC_U16`, at least 66 x 66 plane px, else `IC_E_SMALL`), its CFA phase, black (R, G1, G2, B), white,
  the read-noise variances and an optional plane-px rectangle `{x0, y0, x1, y1}` whose tiles are left out (the AF
  window). Returns `sharp_noise_frame`: `a`, `a_se`, `n_tiles`, `n_bins`, `resid`, `contam`, `b_g`, `m_lo`, `m_hi`,
  `total_ms` and a status (`SHARP_NF_OK`, `SHARP_NF_FEW_TILES`, `SHARP_NF_FEW_BINS`; `a` is NaN unless OK). One
  thread; no table of cameras.
- `sharp_raw_noise_frame2` is the same call with the slope refined (same arguments and struct, `version` 2): after
  the first fit each bin of the tile mean is re-read twice from the lower quartile of the mean-free ratio
  `v / (a m + b)` of its tiles, scaled back at the bin's median mean, and the line is refitted. The first estimator
  pairs the lower quartile of the tile variances with the median tile mean and reads `a` low when the tile means of
  a frame span a wide range. `sharp_raw_noise_frame` is unchanged, for callers that stored its values.
- `sharp_raw_empty_target2` is `sharp_raw_empty_target` (the shared green-pair structure of a target window in three
  bands) plus two level moments, `m4` and `s4`: the w^4-weighted mean of the local level (an 8 x 8 plane-px box mean
  of (G1 + G2) / 2 above black) and of its square. With them the noise-only SD of a band sum is
  `kappa sqrt(a^2 s4 + 2 a b m4 + b^2) sqrt(nb) / N` for a noise line `var = a l + b` that follows the level; the
  common fields equal those of the first export.

## RAW Edge Width

The blur of the edges inside a RAW Bayer window, read from its two green planes (`include/sharp/rawedge.h`).
G1 and G2 see the same scene half a pixel apart with independent noise, so the cross products of their gradients
at three scales hold only signal; the ratio of their energies gives the Gaussian-equivalent blur sigma of the edge.
It is Magpie's `field/rawedge.py` (the numpy reference) in C++.

```c
ic_status sharp_raw_mosaic_edge_width(const ic_image *win, int32_t cfa, const double black[4], const double ob_var[4],
                                      double a, double white, sharp_raw_edge_width *out);
```

- Inputs: a `uint16` mosaic (`IC_U16`), its CFA phase (as above), black level and read variance per plane
  (R, G1, G2, B), the shot slope `a` (finite, > 0) and the white level. Every camera quantity comes from the caller.
- Method: see the comment in `rawedge.h` (mask by noise-normalised gradient z, energy per 16 x 16 block at scales
  0.6, 1.5 and 3.0 half px, table solve, block jackknife, empirical-Bayes shrink). Output `state` is `SHARP_EDGE_NONE`,
  `TEXTURE`, `EDGE` or `LOWSNR`; `x_e`, `s_hat`, `se` and `p` are NaN unless the state is texture or edge.
- Each plane is cut to (height / 2 - 1) x (width / 2 - 1) samples; a plane under 32 samples a side returns
  `IC_E_SMALL`. Invalid arguments return `IC_E_ARG`. `sharp_struct_size(SHARP_STRUCT_RAW_EDGE_WIDTH)` is the
  struct size; the export is new in ABI 4 and probed with `hasattr`.
- Implementation: element-wise kernels (separable filters, products, classification) per ISA (scalar, AVX2,
  AVX-512), no FMA, taps added in the numpy order; the sums use numpy's pairwise order, so results agree with
  the numpy reference to about 1e-13 relative (double precision throughout). The result does not depend on the ISA
  path. The call keeps no state; scratch is per thread and trimmed above 16 MB.

## Green Detail

The noise-debiased in-band fine-detail power of the two green planes of a RAW Bayer window, in units of its own noise
power (`include/sharp/greendetail.h`). It is a blur reading: blur lowers the in-band power of the scene while the noise
power is known. It is Magpie's `field/regdetail.py` `green_detail` (the numpy reference) in C++.

```c
ic_status sharp_raw_mosaic_green_detail(const ic_image *win, int32_t cfa, const double black[4], double a, double b,
                                        double white, int32_t margin, sharp_raw_green_detail *out);
```

- Inputs: a `uint16` mosaic (`IC_U16`), its CFA phase (as above), the black level per plane (R, G1, G2, B; G1 and G2
  are subtracted per plane), the noise line `var = a m + b` (DN^2; `a` the shot slope, `b` the green read variance;
  the caller's, no table), the white level (<= 0: no clipping rule) and `margin`, the plane px cut off every side after
  filtering (the filters' reach: 16 for a window decoded 32 sensor px around a crop). Every camera quantity comes from
  the caller.
- Method: see the comment in `greendetail.h` (half-px Lanczos shift of G2 onto G1, S = G1 + G2, high-pass by a
  sigma 1 Gaussian, noise variance of the high-pass from the model, 9 x 9 clipping rule, 16 x 16 tiles, at least
  4 clean tiles). Output `state` is `SHARP_GD_OK`, `SHARP_GD_NO_MODEL` (a or b not finite, a < 0, or
  1000 a + b <= 0: not an error, no reading) or `SHARP_GD_FEW_TILES`; `gd_z`, `e_s` and `var_hp` are NaN unless OK.
  `tiles`, `tiles_total` and `ok_share` say how much of the interior counted.
- Each plane is cut to (height / 2 - 1) x (width / 2 - 1) samples; a plane under 32 samples a side returns
  `IC_E_SMALL`. Invalid arguments (including `2 margin` not under the plane size) return `IC_E_ARG`.
  `sharp_struct_size(SHARP_STRUCT_RAW_GREEN_DETAIL)` (id 41) is the struct size; the export is new in ABI 4 and
  probed with `hasattr`; `SHARP_GREENDETAIL_VERSION` (1) is in the struct.
- Implementation: one plain double-precision unit (`src/greendetail.cpp`), no ISA variants, no FMA, the taps added in
  the numpy order; the result agrees with the numpy reference to about 1e-14 relative and does not depend on the CPU.
  The call keeps no state and is thread safe.
## Part Match

The template-in-search matcher of Burst Registration (`include/sharp/matchpart.h`): Magpie's `field/pairs.py`
`match_part` in C++. Both planes are green planes in DN (black subtracted) as `double`.

```c
ic_status sharp_match_part(const double *T, int32_t th, int32_t tw, ptrdiff_t t_stride, const double *B,
                           int32_t bh, int32_t bw, ptrdiff_t b_stride, const double nT[2], const double nB[2],
                           double sigma, sharp_match_part_result *out);
```

- Method: both planes lose their mean and are low-passed (periodic Gaussian of `sigma` plane px, by FFT); the
  zero-mean normalised correlation of the template with every position of the search plane that holds it picks the
  first maximum; the noise the low-pass leaves (noise line `nT`, `nB` = (a, b), variance = a m + b) gives the ceiling
  `ceil`, and `score` = `ncc` / `ceil`. The match is whole plane px (no sub-pixel step). `edge` is 1 when the best
  match is on the border of the search.
- Output `sharp_match_part_result`: `iy`, `ix` (top-left of the match in `B`), `edge`, `ncc`, `ceil`, `score`,
  `total_ms`. Templates and search planes under 2 x 2, a search smaller than the template, a stride under the width
  and a non-finite or non-positive `sigma` return `IC_E_ARG`.
- `sharp_struct_size(SHARP_STRUCT_MATCH_PART)` is the struct size; the export is new in ABI 4 and probed with
  `hasattr`. Double precision throughout, one code path for every ISA; agrees with the numpy reference to about 1e-14.

## Subject Measure kernels

The hot loops of Magpie's AF-box-mode subject stage (`include/sharp/submeasure.h`, `SHARP_SUBMEASURE_VERSION` 1):
`focus_abs.tile_values`, `focus_abs.outline_points` and the cell grid of `subject_cpu.pack_mask` in C++, so that the
calls run without Python's global interpreter lock and a burst's frames are measured on several threads at once.

```c
ic_status sharp_sm_tile_values(const float *y, int32_t h, int32_t w, ptrdiff_t stride, const int32_t box[4],
                               const uint8_t *sel, ptrdiff_t sel_stride, const double *k, int32_t r, int32_t tile,
                               int32_t floor_, int32_t min_edge_px, double coh, int32_t k_range, int32_t margin,
                               int32_t cap, int32_t *tx, int32_t *ty, double *val, int32_t *n);
ic_status sharp_sm_outline_points(..., sharp_sm_points **out, int64_t *n);  /* then take or free */
ic_status sharp_sm_points_take(sharp_sm_points *p, int64_t *ey, int64_t *ex, double *nx, double *ny, double *sb,
                               double *w, uint8_t *keep);
void      sharp_sm_points_free(sharp_sm_points *p);
ic_status sharp_sm_mask_cells(const uint8_t *mask, int32_t h, int32_t w, int32_t gw, int32_t gh, uint8_t *out);
```

- Each function is the numpy reference operation for operation (float32 gradients and range, double Gaussians and
  outline arithmetic, the same summation order, `nearbyint` for `np.round`, linear float32 quantiles) and returns the
  same numbers bit for bit; Magpie's equality harness compares them on synthetic and real frames. No FMA.
- The Gaussian taps and the constants are arguments: Python makes the taps with `np.exp`, which the C library cannot
  match, so the caller passes them. The window cut (32 px margin, even origin) is done inside.
- `tile_values` writes up to `cap` tiles; a smaller `cap` returns `IC_E_ARG` with `n` set to the tiles needed.
  `outline_points` returns the points as an opaque handle (`*n` = 0 and `*out` = NULL when the reference returns
  None); `sharp_sm_points_take` copies them into caller arrays and frees the handle. A box outside the image, a
  non-positive size or radius and NULL pointers return `IC_E_ARG`.
- Exports are new and probed with `hasattr`; a caller falls back to its numpy code when they are absent.

## Band Ladder

The zone features of Magpie's Band Ladder reading (`include/sharp/bandladder.h`): the five octave energies of the two
green planes of a RAW Bayer window and the zone signal level. It is `field/bandladder.py` `window_features` /
`zone_features` (the numpy reference) in C++; the calibration (`G_CAL`, `RELSD_CAL`) and the reading (`octave_x`,
`burst_scores`) stay with the caller.

```c
ic_status sharp_raw_mosaic_band_ladder(const ic_image *win, int32_t cfa, const double black[4],
                                       sharp_raw_band_ladder *out);
```

- Inputs: a `uint16` mosaic (`IC_U16`) of at least 544 x 544 sensor px (the top-left 544 x 544 are read: 272 x 272
  samples per green plane, the zone being the middle 144 x 144 with 64 plane px of margin), its CFA phase (as above) and
  the black level per plane (R, G1, G2, B; G1 and G2 are subtracted per plane). Every camera quantity comes from the
  caller.
- Method: see the comment in `bandladder.h` (G2 moved onto G1 by a half-px Fourier shift, row and column means
  removed, six Gaussian levels of sigma 0.5 to 16 plane px by FFT, five difference octaves, mean squares over the zone,
  the clipped 5 x 5 local mean and the mean of the signal). Output `sharp_raw_band_ladder`: `state`
  (`SHARP_BL_OK`, or `SHARP_BL_TOO_SMALL` for a window under 544 px a side: not an error, no reading), `E[5]`
  (DN^2), `mloc` and `m` (DN); the values are NaN unless OK.
- Invalid arguments (null pointer, `cfa` outside 0..3, a non-finite black) return `IC_E_ARG`.
  `sharp_struct_size(SHARP_STRUCT_RAW_BAND_LADDER)` (id 43) is the struct size; the export is new in ABI 4 and probed
  with `hasattr`; `SHARP_BANDLADDER_VERSION` (1) is in the struct.
- Implementation: one double-precision unit (`src/bandladder.cpp`) on the vendored pocketfft, no ISA variants, no FMA;
  the result agrees with the numpy reference to about 1e-13 relative and does not depend on the CPU. The call keeps no
  state and is thread safe.

## Heat Box maps

The tiles behind three scalar box readings, for a heat map drawn over the box (`include/sharp/heatbox.h`, struct ids
44, 45, 46, `SHARP_HEATBOX_VERSION` 1). Each export runs the scored arithmetic on the same input and returns what the
reading is made of in caller-owned buffers (capacity in elements, no allocation across the ABI). A buffer that is too
small returns `IC_E_ARG`; the count field of the struct (`n_tiles`, `n_blocks`) is still set, so a call with capacity 0
is a count query. Rectangles are half-open, in pixels of the input image. The new exports are probed with `hasattr`.

```c
ic_status sharp_heatbox_edge_map(const ic_image *img, const ic_box *box, float iso, sharp_heatbox_edges *out,
                                 sharp_heatbox_edge_tile *tiles, int32_t capacity);
ic_status sharp_heatbox_detail_map(const ic_image *win, int32_t cfa, const double black[4], const double ob_var[4],
                                   double iso, const sharp_raw_noise *noise, int32_t tile_px,
                                   sharp_heatbox_detail *out, sharp_heatbox_detail_tile *tiles, int32_t capacity);
ic_status sharp_heatbox_noise_map(const ic_image *img, const ic_box *box, float iso, sharp_heatbox_noise *out,
                                  sharp_heatbox_noise_block *blocks, int32_t capacity);
```

- AF Box Edges (`edge_map`): the input is that of `sharp_measure` (a grey `IC_U8` or `IC_F32` image, a box, the ISO).
  The tiles are every tile of the 16 grids (independent x and y offsets of 0, 1/4, 1/2, 3/4 tile) that feed `es_q50` / `es_q75` / `es_max` (160 px tiles of 4 x 4
  cells, from the box origin), with the candidate count, the top-10 % count and the tile value (NaN when the tile did not
  qualify). The three quantiles are recomputed from the tile list with the scored quantile; they equal `sharp_measure`'s
  bit for bit (the export runs the debug instantiation of the kernel, whose arithmetic is the scored one; the scored
  scalars of the same call come in the struct). `es_n*` and `es_c*` average 16 shifted grids and are not these tiles.
- RAW Detail (`detail_map`): `lum_features` is additive over the window. With `a(x)` and `c(x)` the zero-filled, windowed,
  plane-mean-removed (G1 + G2) and (R + B) images, the band sum `S = sum over the band cells of Re[A conj C]` equals
  `N sum_x a(x) c_band(x)` (Parseval; `c_band` is `c` filtered by the band mask). The export returns the pixel sum of
  `N (a c_band + c a_band) / 2` over each `tile_px` tile for the REF and B2 bands; the tile sums add up to `S_REF` and
  `S_B2`, and `lum_r2post` / `lum_z2_log10` of any set of tiles follow by the scored formulas. The struct carries the
  totals, the cell counts, the plane noise power and the window energy needed to form `z` of a subset. The transforms
  are double precision (the scored path is float32), so the sums agree with `sharp_raw_lum_features` to float32
  rounding (relative 1e-7 in the tests), not bit for bit. The noise share of a tile (`w2_share`, its part of the
  window energy) is only a heuristic for a tile-local `z`; the estimator itself is exact in the sums.
- RAW Noise (`noise_map`): the 16 px blocks of the noise reading (high-pass sigma, mean local range, mean grey, the used
  flag of the flattest quarter of the unclipped blocks, the clipped flag), the range threshold and `noise_sigma` (the
  median of the used sigma over 0.62; the stored `rb_sn`), recomputed and as scored (equal bit for bit).
- Implementation: `src/heatbox.cpp` (one unit, vendored pocketfft in its own namespace). The scored kernels are
  unchanged apart from recording in the debug instantiation, so every scored scalar stays bit-identical.
## RAW Edge Width heat and Green Detail heat

Two exports that keep what the scored scalars are made of, for per-row heatmaps (`include/sharp/heatedge.h`,
`include/sharp/heatgreen.h`). Both run the scored code itself with a trace switched on (`src/heat_internal.h`;
`sharp_raw_mosaic_edge_width` and `sharp_raw_mosaic_green_detail` call the same function with the trace off), so the
scalars they report equal the scored ones bit for bit; the scored paths are unchanged.

```c
ic_status sharp_raw_mosaic_heat_edge(const ic_image *win, int32_t cfa, const double black[4], const double ob_var[4],
                                     double a, double white, sharp_heat_edge_point *points, int32_t points_cap,
                                     sharp_heat_edge_block *blocks, int32_t blocks_cap, sharp_heat_edge *out);
ic_status sharp_raw_mosaic_heat_green(const ic_image *win, int32_t cfa, const double black[4], double a, double b,
                                      double white, int32_t margin, sharp_heat_green_tile *tiles, int32_t tiles_cap,
                                      sharp_heat_green *out);
```

- Buffers belong to the caller: a pointer and a capacity in elements, never allocated across the ABI. A null pointer
  with capacity 0 only counts (read `core`, `blocks`, `tiles_total` from `out`, then allocate and call again). When
  the capacity is short the first elements are stored and `points_written`, `blocks_written` or `tiles_written` say how
  many. A null pointer with a capacity above 0, or a negative capacity, is `IC_E_ARG`; other arguments as the scored
  reading.
- Edge Width heat: `sharp_heat_edge_point` is a core edge px (the confirmed core at the chosen threshold) as the sensor
  position (`x`, `y`) of its G1 sample in the window and the index `block` of the block that holds it;
  `sharp_heat_edge_block` is a 16 x 16 plane-px block (32 x 32 sensor px) that holds band px: its origin `x0`, `y0`,
  `band_px`, the three band energies `energy[3]` (cross-gradient products at 0.6, 1.5 and 3.0 half px), and the blur of
  that block alone, `log2_s` in sensor px and the profile exponent `p`, `status` 1 (`NaN` values) when the block's
  energies alone are out of order. The energies of the whole reading are the sums of the blocks' energies; the scalar
  `x_e` is recomputed from them by solving the sums, the leave-one-block-out jackknife over the blocks and the
  empirical-Bayes shrink. Each dot belongs to one block: the value of a block is the width of the block's mixed edges
  (the band px weighted by their gradient energy), not a width per px, so a dot takes the value of its block. Points
  and blocks exist once a band does; for state none from too few core px or no threshold passing both counts are 0.
- Green Detail heat: `sharp_heat_green_tile` per 16 x 16 plane-px tile of the interior grid (row by row, `ny` x `nx`):
  `e` (sum of hp(S)^2 minus the noise power over the clean px), `var` (sum of the noise power), `n` clean px,
  `gd = e / var` (signed, in the tile's own noise power; `NaN` for a tile with no clean px) and `counted` (1 when more
  than half the tile is clean: the scored reading uses it). `gd_z` of the whole reading is the sum of `e` over the
  counted tiles divided by the sum of `var`. One call reads one window; call it for the frame and for its burst
  reference with windows of the same size and the same margin and the two grids have the same shape, tile for tile
  (the page draws frame minus reference per tile; each window keeps its own noise line). The tile (r, c) has its
  top-left G1 sample at the window position (2 (margin + 16 c) + `origin_x`, 2 (margin + 16 r) + `origin_y`) and spans
  32 sensor px.
- `sharp_struct_size(SHARP_STRUCT_HEAT_EDGE)` (id 47) and `SHARP_STRUCT_HEAT_GREEN` (id 48); the exports are new and
  probed with `hasattr`; `SHARP_HEATEDGE_VERSION` and `SHARP_HEATGREEN_VERSION` (1) are in the structs.
- Parity: the scalars are bit-identical to the scored reading (tests `heatedge_test`, `heatgreen_test`); `gd_z` from
  the summed tiles agrees with the scored one to 1e-12 relative or better (tested; the sums differ only in the order of
  the final division). The cost of a heat call is that of the scored call plus the copy of the buffers.

## RAW denoiser (display aid)

A cross-channel Wiener denoiser that turns a RAW Bayer window into a noise-reduced grey (luminance) image
at full sensor resolution. Magpie uses it only to show a denoised view next to the RAW grey crop; it feeds no
score. 

```c
ic_status sharp_dn_params_default(sharp_dn_params *p);
ic_status sharp_raw_denoise_grey(const ic_image *win, int32_t cfa, const double black[4], const double gain[4],
                                 const double ob_var[4], double iso, const sharp_raw_noise *noise,
                                 const sharp_dn_params *par, int32_t threads, const ic_image *out,
                                 sharp_dn_info *info);   /* win: IC_U16; out: IC_F32 / IC_GREY of the window's size */
```

- Inputs are as for `sharp_raw_lum_features` (planes R, G1, G2, B; `cfa` = `(red_row << 1) | red_col` of
  the window's top-left 2 x 2; strides in elements), plus `gain`, one factor per plane (finite, > 0),
  usually the white balance divided by its green value. The window must be at least 64 x 64 px after
  rounding down to even sizes, else `IC_E_SMALL`.
- Method: the window is black-subtracted (clipped at 0) and multiplied by `gain`, which gives the grey
  mosaic. The mosaic is cut into 64 x 64 tiles at a hop of 32 px with a square-root periodic Hann window
  (perfect reconstruction). Per tile, the signal power comes from the real part of the cross-spectrum of
  the green and the red/blue photosites (`SHARP_DN_EST_GRB`, the default): the photosite noise of
  different planes is independent, so the cross-spectrum carries the scene without a noise term. The
  spectra are pooled in 16 rings x `sectors` angular sectors inside the green Nyquist diamond. The noise
  power comes from the noise model `gain^2 (a(ISO) mean + ob_var)` per plane, scaled by a factor kappa
  measured on the frame's own tiles (`calib`). The gain `W = S / (S + N)` per bin is smoothed over
  neighbouring tiles, multiplied by a cosine taper that reaches 0 at the diamond edge (this removes the
  Bayer chroma carriers, so no demosaic is needed), applied and overlap-added. `include/sharp.h` has the
  full description.
- Output: linear float (gained DN above black), `width` x `height`, row stride `out_stride`. Only pixels
  at least 32 px from the window edge are fully reconstructed, so a caller decodes a margin of 32 px
  around the area it shows. Flat areas keep the mean of the four plane means (`dc` 0), so their colour is
  dropped.
- Defaults (`sharp_dn_params_default`; `par` NULL means the same): `est` GRB, `gain` MODEL, `mono` 0,
  `smooth` 1, `calib` 1, `dc` 0, `sectors` 8, `k_sig` 0, `nscale` 1, `taper` 0.06, `wmin` 0. The other
  estimators and gain forms (`SHARP_DN_EST_*`, `SHARP_DN_GAIN_*`) are for experiments.
- `threads`: 1 uses the calling thread only, 0 one thread per hardware thread (up to 64), n > 1 up to n.
  The output is bit-identical at every thread count; the ISA paths agree to float rounding.
- `info` (optional) returns the tile grid, the threads used, kappa, per-ring medians of P / N, C / N,
  C12 / N and W, `a(ISO)` and timings (`stats_ms`, `filter_ms`, `total_ms`).
- Cost: about 48 ns per pixel on one Zen 5 core with AVX-512 (about 9 ms for a window of 194 kpx),
  about three times less with all threads.
- Known artefacts: in flat, low-signal areas (dark backgrounds, smooth sky at high ISO) the output shows
  directional "worm" streaks, and strong outlines can carry faint low-frequency halos at tile scale. Use
  the output for display, not for measurements.
- Invalid arguments (NULL pointers, a bad `cfa`, a non-finite or non-positive gain, parameters out of
  range such as `sectors` 0) return `IC_E_ARG`.

## Pan Diff Blobs (`sharp_pdiff_*`, prototype)

Pan-compensated frame differencing for a burst, a port of Magpie's numpy spike "idea F" (mode 2, each frame
against the one before it). 
Deterministic (`-ffp-contract=off`) and bit-identical for every thread count; handles are independent, one handle
is not thread safe. The per-frame stages run in bands of rows on a small worker pool (see `sharp_pdiff_threads`). All lengths are in input pixels; feed it the grey frames at the scale you want to work at (Magpie
uses the 1/4-scale decode, 2048 x 1366).

Call order: `sharp_pdiff_params_default`, `sharp_pdiff_open(w, h, &params, &d)`, optionally
`sharp_pdiff_threads(d, n)` (before the first push: `n` <= 0 auto, the smaller of 8 and the hardware threads, which
is also what a handle that never calls it gets; 1 = the calling thread only; at most 64; `IC_E_ARG` outside that
or after a push; a negative count means auto), `sharp_pdiff_push` for every
frame (`ic_image`: IC_U8 grey; optional `cb` / `cr` chroma planes of any size for the blob
appearance feature), optionally `sharp_pdiff_seed(d, frame, box)` once per target (up to
`SHARP_PDIFF_MAX_SEEDS`) or `sharp_pdiff_seed_auto(d, box_out)` (the largest blob of frame 0 that persists over
frames 1 and 2, needs 3 frames), `sharp_pdiff_finish(d, &info)`, then `sharp_pdiff_get(d, frames, blobs,
target)` into arrays sized `info.frames`, `info.blobs` and `info.targets * info.frames`, and optionally
`sharp_pdiff_map` (u8 residual map, `keep_maps >= 1`, stride in bytes) and `sharp_pdiff_residual` (float
residual, `keep_maps = 2`, stride in floats), then `sharp_pdiff_close`.

Stages:

- Pan: phase correlation of the input reduced by `pan_reduce` (Hann window, parabolic sub-pixel peak). With
  `hyps` > 1 the strongest `hyps` peaks are hypotheses and the one whose pan-warped previous frame matches best
  on a sample grid is taken. The default is 1, the strongest peak (on the three Magpie test bursts more
  hypotheses changed no metric).
- Residual: `|blur(cur) - warp(blur(prev))| / (5 x 5 max of the larger gradient + eps)`, about the apparent shift
  in px. Frame 0 gets a residual against frame 1 warped back by the pan of frame 1. Border strips the warp
  invented are zeroed. With `min3` = 1 (the default) the residual of frame i is the
  per-pixel minimum of the residual against the warped frame i-1 and against frame i+1 warped by the pan of frame
  i+1 backwards, which removes the ghost a moving object leaves in the previous frame; where only one warp is
  geometrically valid (a border strip) or at the ends of the burst the valid one is used. The cost is one frame of
  latency: frame i is finished when frame i+1 is pushed (the last one in `sharp_pdiff_finish`). `min3` = 0 gives
  the v1 residual.
- Level and blobs: level = max(`r_floor`, median + `k_sig` x 1.4826 x MAD); `cell` px cells with more than
  `cell_frac` of their pixels over the level, cells with fewer than 3 set cells in their 3 x 3 dropped, one
  cell of dilation, 8-connected components of at least `min_cells` cells. A blob has a box, an area in cells,
  a mean residual (pixels capped at 10), a residual-weighted centroid and an optional mean Cb / Cr.
- Ids of all blobs: a gated constant-velocity association (pan-compensated) gives each blob a stable `id`,
  `age` and velocity; an id may skip `blob_gap` frames.
- Target tracks (`pdiffx::TargetSet`, `src/pdiff_assoc.cpp`, kept apart from the pixel stages): the predicted
  centre is the box centre plus the pan plus the velocity. Blobs whose centre is inside the box inflated by
  `gate` (grown by `gate_grow` per held frame) are candidates; with several tracks a blob goes to the track whose
  prediction is nearest. `pick` = 1 takes the best candidate (area x mean residual, discounted by distance) plus
  candidates within `neigh` box diagonals of it; `pick` = 0 merges all. A group whose mean residual is under
  `str_frac` x the track's running mean residual (EMA `str_ema`) is refused. A refusal is a held frame (box =
  prediction); more than `lost_n` in a row is lost (box 0); a later group of fitting area (`reacq_lo`..`reacq_hi`
  x the box area) re-acquires under a new `id` (state `SHARP_PDIFF_REACQ`). Tracks run forward and backward from
  the seed frame. Edge exit (`exit_x` > 0): after a frame's update, a box that lies beyond a frame edge inset by `exit_tol` x
  the frame width, while the step moves toward that edge, and whose visible share of that inset frame is under
  `exit_x`, ends the track (state lost); a held box with under `exit_x` of its area inside the frame, moving outward,
  does the same. While the track is lost after such an exit, a re-acquired group must have its centre within
  `exit_reacq` x the box diagonal of the edge it left by. `exit_x` = 0 and `exit_reacq` = 0 turn them off.

Output records: `sharp_pdiff_frame` (pan, peak z-score, hypotheses and their residuals, level, median, MAD,
blob count), `sharp_pdiff_blob`, `sharp_pdiff_target` (track, frame, state, id, box, blobs merged).
Parameters added in version 2 (appended to the end of `sharp_pdiff_params`, defaults are the new behaviour; the
old behaviour is `min3` 0, `nmin` 0, `size_cap` 0, `exit_x` 0, `exit_reacq` 0): `min3`, `nmin` (0.25), `size_cap` (3),
`exit_x` (0.65), `exit_tol` (0.0183 of the frame width, about 150 px of an 8192 px frame), `exit_reacq` (1).
Check `sharp_struct_size(SHARP_STRUCT_PDIFF_PARAMS)` before passing the struct.
`sharp_pdiff_info` carries the per-stage times of the whole burst in ms (`ms_pan`, `ms_resid`, `ms_blobs`,
`ms_assoc`). Invalid arguments, a push after `finish`, or a seed after `finish` return `IC_E_ARG`; a frame
under 64 px on a side returns `IC_E_SMALL`.

`tools/pdiff_parity.py` compares the export with the numpy reference through ctypes (see the script header).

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
| `noise_ref` | high-pass (Y - G1) grain sigma at the mid-tones, NLF-normalised, grey levels (no grain cap) |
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
import sys; sys.path.insert(0, '<sharplib>/python')
import sharplib                                   # finds libsharp via SHARP_LIB, ../build, ../build/Release
f = sharplib.measure_cr3(path, (x0, y0, x1, y1), iso)     # Features, f.as_dict()
f = sharplib.measure_jpeg(jpeg_bytes, box, iso)
f = sharplib.measure_u8(gray_uint8_array, box, iso)       # numpy array (any row stride) or bytes + width/height
res = sharplib.measure_cr3_batch(paths, boxes, isos, threads=0)   # [(rc, Features), ...]
sharplib.set_isa('avx2'); sharplib.get_isa(); sharplib.available_isas()
m = sharplib.get_model(); sharplib.set_model(sharplib.legacy_model())
f, d = sharplib.measure_debug_u8(gray_uint8_array, box, iso)   # debug API: d['crop'], d['edge_c'], d['tiles'], ...
sf = sharplib.measure_mask_u8(gray_uint8_array, mask, iso)       # SubjectFeatures (mask: same shape, > 0 = subject)
sf, d = sharplib.measure_mask_debug_u8(gray_uint8_array, mask, iso)
sf, fx, tiles = sharplib.measure_mask_ex_u8(gray_uint8_array, mask, iso, exclude=None, flags=sharplib.MASK_REJECT)
s, m = sharplib.subject_rgb(rgb_uint8_hxwx3, box)                 # subject finder -> (Subject, 0/255 mask)
s, m = sharplib.subject_rgb(rgb_uint8_hxwx3, seed_box, seed=mask) # seeded finder
s, m, how = sharplib.subject_rgb_hybrid(rgb_uint8_hxwx3, seed_box, mask, cam)  # hybrid source
rc, r = sharplib.raw_lum_features(bayer_uint16, 'RGGB', black4, ob_var4, iso, threads=1)  # RawFeat, r.as_dict()
ob_var4 = sharplib.raw_ob_variance(ob_strip_uint16, 'RGGB')      # R, G1, G2, B
sharplib.raw_noise_a(iso, (iso_arr, a_arr))                     # a(ISO) of a caller's table
nf = sharplib.raw_noise_frame(band_uint16, cfa, black4, white, ob_var4, exclude=None)  # NoiseFrame: a, a_se, ...
grey, info = sharplib.raw_denoise_grey(bayer_uint16, 'RGGB', black4, gain4, ob_var4, iso, threads=1)  # float32, DnInfo
```

`python -m sharplib FILE.CR3 x0 y0 x1 y1 [iso]` prints one measurement. The wrapper requires
ABI version 4 (`sharp_abi_version()`) and has no dependency beyond the standard library, except the debug functions,
which return numpy arrays (the library buffers are copied and freed before they return).

## CLI

```
sharp_cli [--isa scalar|avx2|avx512] [--threads N|0] [--repeat K] [--box-col COL] [--out feat.csv] manifest.csv
sharp_cli --one FILE.CR3 x0 y0 x1 y1 [iso]
```

The manifest needs columns `path`, `af_box` (or `--box-col`, as `x0,y0,x1,y1` or
`x0 y0 x1 y1`) and `iso`. With one thread it also prints the per-stage ms/frame.
