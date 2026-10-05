/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: CPU-only image sharpness / focus features for culling photos by focus (Canon R5 II tools).
 *
 * Plain C ABI. One shared library holds a portable scalar path and, on x86-64, an AVX2 path and an
 * AVX-512 path, or on AArch64 a NEON path; the fastest one the CPU supports is picked at load time
 * (override with the environment variable SHARP_ISA=scalar|avx2|avx512|neon, or SHARP_SIMD with the
 * same values when SHARP_ISA is unset, or sharp_set_isa()).
 *
 * All functions are thread-safe; each call uses its own thread-local scratch memory.
 * Return codes: 0 = ok, SHARP_E_* < 0 otherwise.
 */
#ifndef SHARP_H
#define SHARP_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(SHARP_BUILD)
#define SHARP_API __declspec(dllexport)
#else
#define SHARP_API __declspec(dllimport)
#endif
#else
#define SHARP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* 3: sharp_features gained tx, tx_ok, tx_s, p_tex (appended). A caller that allocates sharp_features
 * itself must check sharp_version() == SHARP_VERSION before measuring. */
#define SHARP_VERSION 3

#define SHARP_ISA_SCALAR 0
#define SHARP_ISA_AVX2 1
#define SHARP_ISA_AVX512 2
#define SHARP_ISA_NEON 3   /* AArch64; the measurement kernels run the scalar code there, the image maps NEON */

#define SHARP_OK 0
#define SHARP_E_ARG -1
#define SHARP_E_NOMEM -2
#define SHARP_E_SMALL -3   /* the box is too small to measure (< 32 px a side) */
#define SHARP_E_JPEG -4   /* JPEG decode failed (or the library was built without turbojpeg) */
#define SHARP_E_IO -5   /* file could not be read */
#define SHARP_E_FORMAT -6   /* not a CR3 with an embedded JPEG (unknown or damaged layout) */
#define SHARP_E_HEVC -7   /* an HDR PQ CR3: the embedded images are HEVC, there is no full-size JPEG */
#define SHARP_E_INTERNAL                                                                                               \
    -8   /* unexpected internal error (a C++ exception inside the library, for example
                               * a thread or mutex failure); no C++ exception ever leaves the library */

/* Argument policy of every entry point (a violation returns SHARP_E_ARG; void functions do nothing):
 * - pointer arguments are required unless documented as optional ("may be NULL", "optional");
 * - image width and height are > 0;
 * - the row stride of an image is given in elements (bytes for 8-bit images, floats for float images) and its
 *   magnitude is at least one row (width, or 3 * width for interleaved RGB) and at most PTRDIFF_MAX / height;
 *   a negative stride means bottom-up rows, with the image pointer at the top row (a flipped numpy view).
 *   The subject finders (sharp_subject_rgb*) accept only a positive stride;
 * - mask, exclude, seed and cam buffers are width x height bytes with row stride = width.
 * No C++ exception leaves the library: an allocation failure returns SHARP_E_NOMEM and any other internal
 * failure SHARP_E_INTERNAL (void functions then leave their output unchanged, or partly written for
 * sharp_classify). The outputs of a call that failed are unspecified unless documented otherwise. */

/* Band of the final decision (sharp_features.band). */
#define SHARP_BAND_NODATA 0
#define SHARP_BAND_SOFT 1
#define SHARP_BAND_UNSURE 2
#define SHARP_BAND_LIKELY 3
#define SHARP_BAND_SHARP 4
#define SHARP_BAND_NOEDGE 5
#define SHARP_BAND_WRONGPART 6

/* All measurements of one region. NaN = not available. */
typedef struct sharp_features {
    int version;        /* SHARP_VERSION */
    int crop_w, crop_h; /* analysed crop (box + margin, clipped to the image) */
    int box[4];         /* measured box inside the image (x0, y0, x1, y1), after clipping / capping */
    /* noise */
    float noise_sigma;    /* sensor-noise sigma in grey levels (high-pass residual of the flattest 16 px blocks) */
    /* coherent-edge steepness per 160 px tile: |grad| / local range at the top-10 % gradients whose
     * direction agrees with the neighbourhood (structure-tensor coherence >= 0.7), local range >= 40 */
    float es_q50, es_q75, es_max;  /* quantiles over the qualifying tiles; es_q75 is the fa4 "tile75" analogue */
    int tiles, tiles_total, edge_px;
    /* fine detail over grain, natural log of (band energy / white-noise energy at noise_sigma) */
    float hf_snr;         /* band-pass G(0.5) - G(1), roughly 0.15 - 0.35 cycles/px (matches fa4's FFT band) */
    float hp_snr;         /* high-pass Y - G(1) */
    float band_energy, hp_energy;
    /* outline blur: blur sigma (px) of the major step edges from the fine/coarse (sigma 2 / 4) gradient ratio */
    float ob_med, ob_q25, ob_q75;  /* weighted quantiles of the per-point blur sigma */
    int ob_n, ob_cand;           /* points that passed the gates / NMS candidate points */
    /* decision (sharp_model) */
    float p_sharp;        /* probability that the region is sharp */
    int band;           /* SHARP_BAND_* */
    float ms;             /* wall time of the measurement, milliseconds (0 when not measured) */
    /* --- noise-robust features (version 2); the default model uses these ---------------------
     * The grain's energy in each operator is measured in the flattest quarter of the 16 px blocks,
     * normalised by the embedded JPEG's noise level function (relative noise variance by grey
     * level), and subtracted at each pixel's / the box's grey level. See README, "Noise-robust
     * features". */
    float noise_ref;      /* high-pass (Y - G1) noise sigma at the mid-tones, grey levels (NLF-normalised) */
    float es_n50, es_n75; /* noise-robust coherent-edge steepness per 160 px tile: gate on the coarse
                             (sigma ~4) structure-tensor coherence >= 0.7 and the pre-smoothed local range
                             >= 40, top 10 % by the G1 gradient, value sqrt(mean((|grad G0.5|^2 - its grain
                             energy) / range^2)) with grad G0.5 the central difference of the G(0.5) image */
    int tiles_n;        /* tiles that qualified for es_n (the most at any grid offset) */
    float hf_n, hp_n;     /* natural log of the band-pass (G0.5 - G1) / high-pass (Y - G1) energy over the box
                             minus the grain's energy in that band, floored at 0.05 grey levels^2 */
    float es_c50, es_c75; /* noise-corrected coherent-edge steepness per 160 px tile: gate on the coherence of
                             the pixel-gradient structure tensor with 0.8 of the expected grain energy removed
                             from its trace (>= 0.7) and the pre-smoothed local range (>= 40); selection and
                             value as es_n (A's es_c, hiso-a).
                             es_n and es_c are the tile quantiles averaged over four grid offsets (0, 40, 80,
                             120 px on both axes), so they do not depend on where the tile grid falls */
    int tiles_c;        /* tiles that qualified for es_c (the most at any grid offset) */
    /* --- texture measure (hiso-tex): sharpness of fine texture without strong edges -------------
     * Energy over the box of two band-passes, b2 = G1 - G2 of Y (~0.07-0.15 cycles/px) and b3 =
     * G1 - G2 of the 2x2-binned image (half that frequency), each minus 1.1 x its expected grain.
     * The grain per band is the smaller of the frame's own estimate (flattest blocks, x 1.25) and a
     * prior by ISO and grey level (src/tex_prior.h, measured on NR-off defocused frames), scaled up by
     * tx_s when the finest band (Y - G0.5) holds more energy than the grain predicts. Defocus removes
     * the finer band first, so tx = texture(b2) / texture(b3) is high on sharp texture and near 0
     * on defocused texture. Without an ISO (iso <= 0) only the frame's estimate is used. See README,
     * "Texture measure". */
    float tx;             /* max(T2, 0) / T3; NaN when tx_ok is 0 */
    int tx_ok;          /* 1 when the coarse band holds texture: T3 > 0 and T3 >= 0.25 x its grain */
    float tx_s;           /* grain self-check factor, 1..2 */
    float p_tex;          /* sigmoid(4 ln(tx / 0.22)); 0 when tx = 0; NaN when tx_ok is 0. When no edge
                             tile qualified (band 'noedge') and tx_ok, p_sharp = p_tex and the band follows
                             from it (set SHARP_TEX=0 to disable this fallback) */
} sharp_features;

/* Logistic decision model, p = sigmoid(b0 + b_es * ES + b_es2 * ES2 + b_hf * HF + b_hp * HP
 * + b_ob * ob_q25 + b_iso * log2(iso / 1600)), where (ES, ES2, HF, HP) are
 *   kind SHARP_MODEL_CONTRAST (the default):   (es_c50, es_n50, hf_n, hp_n);
 *   kind SHARP_MODEL_NOISE_ROBUST:             (es_n50, -,      hf_n, hp_n);
 *   kind SHARP_MODEL_LEGACY (version 1):       (es_q75, -,      hf_snr, hp_snr).
 * Terms with a zero coefficient are skipped. Missing terms (NaN feature) fall back to the submodel
 * without that feature only for ob (b_ob applies when ob_q25 is finite, else the bias shift
 * ob_missing is added). Bands: p >= t_sharp sharp, >= t_likely likely, >= t_unsure unsure, else
 * soft; 'noedge' when no tile qualified (tiles_c, tiles_n resp. tiles); 'wrongpart' when a
 * sharp/likely region has ob_n >= ob_min_n and ob_med >= ob_soft. */
#define SHARP_MODEL_LEGACY 0
#define SHARP_MODEL_NOISE_ROBUST 1
#define SHARP_MODEL_CONTRAST 2
typedef struct sharp_model {
    float b0, b_es, b_hf, b_hp, b_ob, b_iso, ob_missing;
    float t_sharp, t_likely, t_unsure;
    float ob_soft;
    int ob_min_n;
    int kind;             /* SHARP_MODEL_* (version 2) */
    float b_es2;          /* coefficient of the second steepness (es_n50 in kind SHARP_MODEL_CONTRAST) */
} sharp_model;

SHARP_API int sharp_version(void);
/* Debug: cumulative per-stage measurement time of the calling thread (16 doubles, ms); reset clears.
 * Stages of the measurement, in execution order: 6 binning and local range, 7 pre-smoothed binned
 * image and its range, 8 full-res blurs (G1, G0.5, G2), 0 noise blocks, 1 gradients and fine
 * structure tensor, 4 coarse scale, 2 steepness tiles (es and es_n), 3 hf band energies, 5 outline
 * blur. Outside the measurement: 9 JPEG crop decode, 10 reading the embedded JPEG from the CR3.
 * (Version 1 had stages 0-5 only; its stage 0 covered 6, 7, 8 and 0.) */
SHARP_API void sharp_profile_ms(double *out16, int reset);
SHARP_API const char *sharp_isa_name(int isa);
SHARP_API int sharp_isa_available(int isa);     /* 1 when the CPU can run that path */
SHARP_API int sharp_get_isa(void);              /* the path in use (SHARP_E_INTERNAL on a mutex failure) */
SHARP_API int sharp_set_isa(int isa); /* -1 = auto; returns the path now in use, SHARP_E_ARG if unsupported */

/* Default model (noise-robust features, coefficients fitted on the user's ratings), the version-1
 * model (legacy features with an ISO term), and the current one. */
SHARP_API void sharp_model_default(sharp_model *m);
SHARP_API void sharp_model_legacy(sharp_model *m);
SHARP_API void sharp_model_get(sharp_model *m);
SHARP_API void sharp_model_set(const sharp_model *m);
/* Apply the model to already measured features (fills p_sharp and band). iso <= 0: no ISO term. */
SHARP_API void sharp_classify(sharp_features *f, float iso);
SHARP_API const char *sharp_band_name(int band);

/* Measure a box of an 8-bit grey image (row stride in bytes). The box is (x0, y0, x1, y1) in
 * image pixels, clipped to the image and capped to its central 1200 px per side; the crop
 * analysed is the box plus a 32 px margin. iso: the frame's ISO for the decision (<= 0 = none). */
SHARP_API int sharp_measure_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                               sharp_features *out);
/* same, from a float grey image (grey levels 0-255 scale); stride in floats. Every value in the
 * analysed crop (box + 32 px margin, clipped) must be finite; NaN or +-inf there gives SHARP_E_ARG. */
SHARP_API int sharp_measure_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                                sharp_features *out);

/* The same on a JPEG in memory: only the needed crop is decoded (libjpeg-turbo 3, grey plane).
 * Returns SHARP_E_JPEG if the library was built without turbojpeg. */
SHARP_API int sharp_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out);
SHARP_API int sharp_jpeg_size(const void *jpeg, size_t size, int *width, int *height);
/* Decode the grey (luma) plane of [x0, x1) x [y0, y1) of a JPEG in memory into out (uint8, row stride
 * `stride` bytes >= x1 - x0). The pixels are exactly those of libjpeg-turbo's TJPF_GRAY decode (integer
 * "islow" IDCT). Baseline streams go through the library's luma crop decoder, which parses the rows above
 * the crop without decoding them; other streams through turbojpeg (SHARP_E_JPEG when the library was built
 * without it). SHARP_E_ARG for a region outside the image. Thread-safe (per-thread decoder state). */
SHARP_API int sharp_jpeg_luma_u8(const void *jpeg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out,
                                 ptrdiff_t stride);

/* The same on a Canon CR3 file: the full-size embedded JPEG is located from the ISO-BMFF
 * header (only the needed bytes are read). The box is in that JPEG's pixels. */
SHARP_API int sharp_measure_cr3(const char *path, const int box[4], float iso, sharp_features *out);
/* Locate the embedded JPEG: returns its byte offset and size (and dimensions when asked).
 * buf (optional): receives a malloc'd copy of the JPEG bytes (free with sharp_free). */
SHARP_API int sharp_cr3_jpeg(const char *path, uint64_t *offset, uint64_t *size, void **buf);
SHARP_API void sharp_free(void *p);

/* Multi-frame helper for shoots: measures n CR3 files with `threads` worker threads (0 = all
 * cores). boxes: n * 4 ints, isos: n floats (may be NULL), out: n feature structs; rc: n return
 * codes (may be NULL). Returns the number of frames that succeeded. */
SHARP_API int sharp_measure_cr3_batch(int n, const char *const *paths, const int *boxes, const float *isos, int threads,
                                      sharp_features *out, int *rc);

/* ---------------------------------------------------------------- "what the library sees" (debug API)
 *
 * sharp_measure_debug_u8 / _f32 run exactly the measurement of sharp_measure_u8 / _f32 (same region, same
 * arithmetic on the same ISA path: *out is bit-identical except for `ms`) and additionally return what the
 * measurement looked at, in buffers owned by the library. Release them with sharp_debug_free. The call
 * overwrites *dbg without freeing what it held; on an error return *dbg holds no buffers (all zero).
 *
 * Coordinates: "crop pixels" are pixels of the analysed region (x0, y0, w, h); crop pixel (i, j) is image
 * pixel (x0 + i, y0 + j). Continuous positions (the outline points) use pixel-edge coordinates, in which
 * pixel i covers [i, i + 1).
 *
 * The debug API is additive: a caller detects it with sharp_debug_version() (absent in libraries built
 * before it) and must check it equals SHARP_DEBUG_VERSION, since sharp_debug embeds sharp_features.
 * Version 2 (SHARP_VERSION 3): sharp_features with the texture fields; grain_measured, grain_limit,
 * tex_energy, tex_grain, tex_fallback added; z / terms NaN when p_sharp comes from the texture fallback.
 * Version 3 (independent x / y grid offsets): the fields of version 2 keep their places and meaning for the
 * diagonal grids; the grid fields (n_grid, grid_*) are appended at the end of sharp_debug, so the struct is
 * larger. sharp_debug_tile.offset is the grid index. */
#define SHARP_DEBUG_VERSION 3
#define SHARP_DEBUG_MAX_GRIDS 16

/* one steepness tile at one grid offset (es_c / es_n tile values; NaN when the tile did not qualify:
 * fewer than 400 gated candidates, or fewer than 40 in the top 10 %) */
typedef struct sharp_debug_tile {
    int offset; /* index of the grid (0 .. n_grid - 1): grid_x[offset], grid_y[offset]; grids 0 .. n_off - 1
                                are the diagonal grids of offsets[] */
    int x0, y0, x1, y1; /* tile rectangle in crop pixels (clipped to the box) */
    int cand_c, cand_n; /* gated candidate pixels of es_c / es_n in the tile */
    float es_c, es_n; /* tile values (the per-offset medians are taken over these) */
} sharp_debug_tile;

/* one outline-blur candidate: an NMS point of the coarse gradient inside the box */
typedef struct sharp_debug_point {
    float x, y; /* centre of the half-resolution sample, crop pixel-edge coordinates */
    float sigma; /* estimated blur sigma (px) */
    float weight; /* coarse gradient magnitude: the point's weight in the ob quantiles */
    float ratio; /* fine / coarse gradient ratio (step edges <= 2.1) */
    float amp; /* estimated step amplitude (grey levels) */
    int pass; /* 1 when the point passed the gates (amp >= ob_amin, ratio <= ob_rstep): it is one of ob_n */
} sharp_debug_point;

typedef struct sharp_debug {
    int version; /* SHARP_DEBUG_VERSION */
    int isa; /* SHARP_ISA_* path that ran */
    /* analysed region (box + 32 px margin, clipped, origin rounded down to even) in input image pixels */
    int x0, y0, w, h;
    int box[4]; /* measured box (x0, y0, x1, y1) in crop pixels (sharp_features.box is in image pixels) */
    float *crop; /* w * h grey levels as analysed (row stride w) */
    /* noise */
    float noise_ref, noise_sigma; /* = the features */
    float grain_energy[5]; /* grain energy per operator at relative noise variance 1: high pass Y - G1, band pass
                                G0.5 - G1, gradient of Y, gradient of G2, gradient of G0.5 (NaN = not measured) */
    float grain_measured[5]; /* the same energies as measured (median over the flattest blocks), before the grain cap */
    float grain_limit[5]; /* the grain cap per operator: grain_cap x the R5 II's NR-off grain at iso (src/grain.cpp);
                                NaN = no cap (unknown iso, cap off, the G2 gradient). grain_energy = min(measured, limit) */
    int block; /* noise block size (16 px); block (i, j) covers crop pixels [16 i, 16 i + 16) x [16 j, ...) */
    int blocks_x, blocks_y;
    float *block_sigma; /* blocks_x * blocks_y: high-pass (Y - G1) residual sigma of each block */
    float *block_range; /* mean local range of each block (grey levels) */
    float *block_grey; /* mean grey of each block */
    uint8_t
        *block_used; /* 1: the block is in the flattest quarter (range <= block_range_thr) and fed the noise estimate */
    float block_range_thr;
    int grain_w, grain_h; /* w / 2, h / 2 */
    float *grain_sigma; /* grain_w * grain_h (each sample covers 2 x 2 crop pixels): expected high-pass grain sigma
                                at that grey level, noise_ref * sqrt(nlf(grey)); NaN when noise_ref is not measured */
    /* coherent-edge steepness (es_c50 / es_n50) */
    int tile, cell; /* tile size (160 px) and the cell size the tiles are built from (40 px) */
    int n_off; /* grid offsets per axis (4) */
    int offsets[8]; /* the offsets in px (0, 40, 80, 120) relative to the box corner, tiles start at -offset */
    float es_c50_off[8], es_n50_off[8]; /* median tile value of diagonal grid k (x and y offset offsets[k]; NaN when
                                             no tile qualified); = grid_es_c50[k], grid_es_n50[k] */
    int tiles_c_off[8], tiles_n_off[8]; /* qualifying tiles of diagonal grid k */
    int n_tiles;
    sharp_debug_tile *tiles; /* every tile of every offset */
    uint8_t *edge_c, *edge_n; /* w * h: 0 not a candidate, 1 gated candidate, 1 + k selected (top 10 % of its tile)
                                   in k of the n_grid grids (the tiles of one grid do not overlap, so k <= n_grid);
                                   es_c: fine noise-corrected coherence gate, es_n: coarse */
    /* outline blur (ob_q25 / ob_med are weighted quantiles of sigma over the passing points) */
    int n_points;
    sharp_debug_point *points;
    float ob_amin, ob_rstep; /* amplitude floor used (max(50, 8 noise_sigma)) and ratio ceiling */
    /* texture measure (features tx, tx_ok, tx_s, p_tex) */
    float tex_energy[3]; /* box mean energy of b2 = G1 - G2, b3 = G1 - G2 of the half-res image, b0 = Y - G0.5 */
    float tex_grain[3]; /* grain energy expected in each band over the box, before the tx_s scaling (the smaller of
                                the frame's estimate x 1.25 and the ISO prior, per grey level); NaN when the box was not
                                measured, infinite when there is neither a frame estimate nor an ISO */
    int tex_fallback; /* 1: p_sharp is p_tex (no edge tile qualified, the box holds texture) */
    /* decision: z = t_b0 + t_es + t_es2 + t_hf + t_hp + t_ob + t_iso (float, in sharp_classify's order), p = 1/(1+e^-z) */
    sharp_model model; /* the model that rated the region */
    float iso;
    float z; /* logit (NaN when the band is nodata or noedge, and when p_sharp = p_tex: the
                                texture fallback of a box without edge tiles) */
    float t_b0, t_es, t_es2, t_hf, t_hp, t_ob, t_iso; /* terms (0 when the model does not use them) */
    int ob_imputed; /* 1: t_ob is the model's ob_missing (ob_q25 not measured) */
    float es, es2, hf, hp; /* the feature values the terms use (depend on model.kind) */
    sharp_features features; /* = *out */
    /* version 3: the grids of es_c50 / es_n50, every pair (x offset, y offset) of offsets[], the diagonal grids first
       (grid k < n_off has x = y = offsets[k]); es_c50 / es_n50 are the means of grid_es_c50 / grid_es_n50 over the
       grids that had a qualifying tile. With SHARP_TILES=legacy only the n_off diagonal grids exist. */
    int n_grid;
    int grid_x[SHARP_DEBUG_MAX_GRIDS],
        grid_y[SHARP_DEBUG_MAX_GRIDS]; /* offsets of grid g in px; tiles start at -offset */
    float grid_es_c50[SHARP_DEBUG_MAX_GRIDS],
        grid_es_n50[SHARP_DEBUG_MAX_GRIDS]; /* median tile value (NaN: none qualified) */
    int grid_tiles_c[SHARP_DEBUG_MAX_GRIDS], grid_tiles_n[SHARP_DEBUG_MAX_GRIDS]; /* qualifying tiles */
} sharp_debug;

SHARP_API int sharp_debug_version(void);
SHARP_API int sharp_measure_debug_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4],
                                     float iso, sharp_features *out, sharp_debug *dbg);
/* the _f32 variant rejects non-finite values in the analysed crop with SHARP_E_ARG (dbg stays zeroed) */
SHARP_API int sharp_measure_debug_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4],
                                      float iso, sharp_features *out, sharp_debug *dbg);
SHARP_API void sharp_debug_free(sharp_debug *dbg);

/* Subject finder (CPU, experimental): the extent of the subject the AF box sits on, from colour.
 * rgb: interleaved 8-bit RGB (3 bytes per pixel, rows `stride` bytes apart), for example the region
 * around the AF box that a subject detector would search; box: the AF box in that image's pixels
 * (x0, y0, x1, y1, exclusive end). mask: width x height bytes (row stride = width) that receive
 * 255 on subject pixels and 0 elsewhere; it may be NULL. Returns SHARP_OK and fills out (out->conf 0
 * when no subject could be separated from the background), or a negative SHARP_E_* code (SHARP_E_ARG
 * also for images of more than 2^28 pixels). */
typedef struct sharp_subject {
    int box[4]; /* bounding box of the mask (x0, y0, x1, y1), all 0 when none */
    float conf; /* 0..1: how clearly the subject separates from its surroundings; 0 = none */
    int area; /* subject pixels */
    float ms; /* time taken */
} sharp_subject;

SHARP_API int sharp_subject_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                sharp_subject *out, uint8_t *mask);

/* Seeded subject finder: as sharp_subject_rgb, with an optional prior mask.
 * seed: width x height bytes (row stride = width), > 0 = likely subject (for example a detector's mask),
 * or NULL, which gives exactly sharp_subject_rgb (bit for bit). With a seed the foreground colour model
 * comes from the eroded seed core instead of the box core, the region outside the dilated seed forms the
 * background model (the dilation shrinks, down to none, for a seed that leaves too little outside it), and the
 * seed replaces the box for the seed choice, the salient-blob fallback and the stuff rule; `box` still gives
 * the scale (pass the seed's bounding box). The returned mask is then the
 * seed AND the finder's mask, plus finder pixels inside the seed's bounding box and near the seed that
 * connect to that intersection (thin parts a detector trimmed). Finder rejection inside the seed removes
 * occluders (a branch across a bird). out->conf 0 = the finder separated nothing; the caller decides
 * whether to fall back to the seed. */
SHARP_API int sharp_subject_rgb_seeded(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                       const uint8_t *seed, sharp_subject *out, uint8_t *mask);

/* Hybrid subject finder: sharp_subject_rgb_seeded with the AF-box finder's mask as a second opinion.
 * cam: width x height bytes (row stride = width), > 0 on the mask sharp_subject_rgb returned for the AF box
 * on the same image (conf > 0), or NULL or empty, which gives exactly sharp_subject_rgb_seeded (bit for bit).
 * When the camera finder found the seed's subject (on the finder's low-res grid at least half of the camera
 * mask lies in the seed and it covers at least 30 % of the seed core's weight), the parts of (seed AND finder
 * mask) outside the camera mask that are thin (largest inner distance at most 0.15 x that of seed AND finder
 * mask) are removed from the returned mask: a blade or leaf strip across the subject that the camera finder
 * separated. Thicker parts outside the camera mask stay (a subject part of another colour the camera finder
 * missed), and the colour models are the seeded call's. *how (may be NULL) = 1 when the camera mask was
 * used, 0 when the result is the seeded call's (camera mask absent, mostly outside the seed, or covering
 * little of it). */
SHARP_API int sharp_subject_rgb_hybrid(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                       const uint8_t *seed, const uint8_t *cam, sharp_subject *out, uint8_t *mask,
                                       int *how);

/* Mask-aware sharpness features (Subject mode): the sharpness of the subject wherever the AF box sits.
 * gray: 8-bit luma, rows `stride` bytes apart; mask: width x height bytes (row stride = width), > 0 on
 * the subject (a detector's or the subject finder's mask). The same kernels as sharp_measure_u8 run on
 * the mask's band (the mask dilated by 8 px, so the outline counts): pixels outside the band feed no edge
 * and no outline point, and a 160 px tile of any of the 16 grids is measured only when at least half of
 * it lies in the band. The measured region is the band's bounding box plus the usual margin, clipped to
 * the image (no size cap: the whole subject is measured).
 *   *_all:   es_c50 / es_n50 over all measured tiles (mean over the grids of the per-grid median, as
 *            sharp_features) and ob_q25 over all outline points of the band.
 *   *_best:  the sharpest zone: per grid the block of 2 x 2 adjacent tiles (at least half of them
 *            qualifying) with the highest median es_c; es_c50_best / es_n50_best average the best blocks'
 *            medians over the grids; zone is the best block over all grids, in image pixels (x0, y0, x1,
 *            y1; all -1 when no block qualified); ob_q25_best is the outline blur of the points inside
 *            zone (NaN with fewer than 20 accepted or 50 candidate points there).
 *   tiles_q: the most tiles with an es_c value at any grid; tiles_total: the most tiles that met the
 *            coverage at any grid.
 * Features that could not be measured are NaN. Returns SHARP_OK, SHARP_E_SMALL when the band's bounding
 * box is under 32 px a side (an empty mask included), or another SHARP_E_* code.
 * Environment (tuning runs only): SHARP_MASK_ZONE (block side in tiles, 1-4), SHARP_MASK_COVER (0-1). */
typedef struct sharp_subject_features {
    float es_c50_best, es_n50_best, ob_q25_best; /* the sharpest zone of the subject */
    float es_c50_all, es_n50_all, ob_q25_all; /* all qualifying subject tiles */
    int tiles_q, tiles_total, zone[4]; /* zone: the sharpest zone, image px */
    float ms; /* time spent, ms */
} sharp_subject_features;

SHARP_API int sharp_measure_mask_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride, const uint8_t *mask,
                                    float iso, sharp_subject_features *out);

/* sharp_measure_mask_u8 with the debug kernel: the same features (bit for bit), and *dbg filled as by
 * sharp_measure_debug_u8 for the mask call's region: box = the band's bounding box (crop pixels), tiles =
 * only the tiles that met the coverage, points = the outline candidates of the band, features = the
 * kernel's box features on the band. Free with sharp_debug_free. */
SHARP_API int sharp_measure_mask_debug_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                          const uint8_t *mask, float iso, sharp_subject_features *out,
                                          sharp_debug *dbg);

/* Mask-aware features with occluder rejection (Subject mode, all tiles).
 * A foreground object in focus that crosses the subject (a leaf, twig, grass blade or fence wire in
 * front of a soft bird) puts sharp edges into the subject's band and lifts its tiles. With flags &
 * SHARP_MASK_REJECT, sharp coherent structure in a ring just outside the mask (the mask minus the
 * pixels marked in exclude) seeds; sharp coherent band samples near a seed are flagged as occluder
 * edges, and the flags then grow along their own edge line into the subject (same orientation within
 * 20 degrees, low-contrast gaps of up to 16 half-res samples bridged, at most 300 samples), so an
 * occluder crossing the whole subject is followed to its middle. A tile whose strongest candidates
 * (the top 10 % by gradient) are at least one quarter flagged is rejected, and outline points on or
 * next to a flagged sample are dropped. out then holds the features of the kept
 * tiles and points (*_all, and *_best / zone from kept tiles only; tiles_q counts kept tiles). When
 * every measured tile is rejected, the es_* features are NaN (the caller's "no edge"), unless flags &
 * SHARP_MASK_KEEP_ALL, which then keeps all tiles (outline points stay filtered).
 *   exclude: width x height bytes like mask, > 0 on mask pixels known not to be the subject (for
 *            example where another subject source disagrees near its outline), or NULL. Excluded
 *            pixels still count as mask for the band and the tiles, but act as outside for the ring
 *            the seeds come from, so an occluder in them is seeded.
 *   ex:      the counts and the features before rejection (always filled).
 *   tiles:   optional array of tiles_cap entries receiving every tile that met the coverage (image
 *            pixels; es_c NaN where the tile did not qualify; occ_frac NaN without rejection or
 *            without candidates); ex->n_tiles gives how many exist (entries beyond tiles_cap are not
 *            written).
 *   dbg:     optional, filled as by sharp_measure_mask_debug_u8; free with sharp_debug_free.
 * flags 0 and exclude NULL give exactly sharp_measure_mask_u8's features (bit for bit). */
#define SHARP_MASK_REJECT 1
#define SHARP_MASK_KEEP_ALL 2

typedef struct sharp_subject_features_ex {
    float es_c50_all_raw, es_n50_all_raw, ob_q25_all_raw; /* all tiles and points, before rejection */
    int tiles_q_raw; /* tiles_q before rejection */
    int tiles_measured; /* qualifying tiles (with es_c), summed over the grids */
    int tiles_rejected; /* of those, rejected as occluded (summed over the grids) */
    int n_tiles; /* tiles that met the coverage, summed over the grids (entries of tiles) */
    float reject_ms; /* time spent on the rejection maps, ms */
    int reserved[8];
} sharp_subject_features_ex;

typedef struct sharp_mask_tile {
    int grid; /* 0..15: the tile grid (x / y offset pair) */
    int box[4]; /* image px, x0, y0, x1, y1 */
    float es_c, es_n, cover; /* the tile's steepness (NaN: not qualifying) and band coverage */
    float occ_frac; /* share of flagged samples among its strongest candidates */
    int rejected; /* 1: rejected as occluded */
} sharp_mask_tile;

SHARP_API int sharp_measure_mask_ex_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                       const uint8_t *mask, const uint8_t *exclude, float iso, int flags,
                                       sharp_subject_features *out, sharp_subject_features_ex *ex,
                                       sharp_mask_tile *tiles, int tiles_cap, sharp_debug *dbg);

/* ------------------------------------------------------------------ RAW luminance features
 * Noise-free fine-detail features of a RAW Bayer window (the AF box plus a margin), independent of the
 * RAW decoder. The four CFA planes (R, G1 = the green on the red row, G2, B) are black-subtracted,
 * mean-removed and zero-filled on the full-resolution grid, multiplied by a separable Hann window
 * (numpy hanning) and Fourier transformed. The signal power per band is the real part of the
 * cross-spectrum (G1 + G2) x conj(R + B): photon and read noise of different planes are independent, so
 * it carries the scene signal without a noise term. Bands in cycles per sensor pixel, radial:
 * REF 0.05 <= f < 0.10, B2 0.15 <= f < 0.25. The noise of each plane is white with variance
 * a(ISO) * max(mean, 0) + ob_var, a(ISO) from a built-in table (interpolated linearly in ISO, clamped
 * outside it) or the caller's.
 *   lum_r2post   = posterior log10(S_B2 / S_REF), shrunk toward -1.5 (prior variance 0.25) by its noise
 *                  variance (1 / max(z_B2, 0.3)^2 + 1 / max(z_REF, 0.3)^2) / ln(10)^2; r2 = NaN counts as -3
 *   lum_z2_log10 = log10(max(z_B2, 0.3)), z = S / sqrt(noise variance of the band sum)
 * These reproduce the definitions of Magpie's field/rawfeat.py (numpy reference) to float tolerance.
 * The transforms are pocketfft's (src/third_party/pocketfft), on the half-resolution planes. */
#define SHARP_RAWFEAT_VERSION 1

/* cfa: position of the red photosite in the top-left 2 x 2 of a mosaic, (red_row << 1) | red_col:
 * 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR. Blue must sit diagonally to red. */
#define SHARP_CFA_RGGB 0
#define SHARP_CFA_GRBG 1
#define SHARP_CFA_GBRG 2
#define SHARP_CFA_BGGR 3

/* Noise table a(ISO): n >= 1 entries, iso strictly increasing, all finite. */
typedef struct sharp_raw_noise {
    int n;
    const double *iso;
    const double *a; /* noise variance per DN of signal above black, DN^2 / DN */
} sharp_raw_noise;

typedef struct sharp_rawfeat {
    int version; /* SHARP_RAWFEAT_VERSION */
    int width, height; /* analysed window: the input size rounded down to even */
    double lum_r2post;
    double lum_z2_log10;
    double z_b2, z_ref; /* band signal over the noise model's standard deviation */
    double s_b2, s_ref; /* cross-spectrum band sums */
    double r2; /* log10(max(s_b2, 1e-3 |s_ref|) / s_ref), NaN when s_ref <= 0 */
    double n_b2, n_ref; /* frequency cells of the full spectrum inside each band */
    double mean[4]; /* plane means above black, R, G1, G2, B (DN) */
    double noise[4]; /* model noise power per cell of each zero-filled plane, (a max(mean, 0) + ob_var) w2 / 4 */
    double a; /* a(ISO) used */
    double w2; /* sum of the squared window */
    double fft_ms; /* wall time of the plane transforms */
    double total_ms; /* wall time of the call */
    double reserved[8];
} sharp_rawfeat;

SHARP_API int sharp_rawfeat_version(void);
/* The built-in noise table: writes min(cap, n) entries to iso and a (either may be NULL when cap is 0)
 * and returns n. */
SHARP_API int sharp_raw_noise_table(int cap, double *iso, double *a);
/* a(ISO) of table (NULL: the built-in one); NaN for a NaN iso or an invalid table. */
SHARP_API double sharp_raw_noise_a(double iso, const sharp_raw_noise *table);
/* Read-noise variance of the R, G1, G2, B planes of an optical-black strip (uint16 mosaic, width x height,
 * row stride in elements, cfa of its top-left pixel): per plane, the column means are removed and the
 * population variance of the rest is taken. width and height >= 2. */
SHARP_API int sharp_raw_ob_variance(const uint16_t *ob, int width, int height, ptrdiff_t stride, int cfa,
                                    double var[4]);
/* lum_r2post, lum_z2_log10 and diagnostics of one RAW window.
 *   win, width, height, stride: uint16 Bayer mosaic (row stride in elements); an odd last row or column
 *            is ignored.
 *   cfa:     CFA phase of win's top-left pixel (SHARP_CFA_*).
 *   black:   black level per plane, R, G1, G2, B (DN).
 *   ob_var:  read-noise variance per plane, R, G1, G2, B (DN^2), e.g. from sharp_raw_ob_variance.
 *   iso:     ISO speed (finite, > 0).
 *   noise:   noise table, or NULL for the built-in one.
 *   threads: 1 = the calling thread only; 0 = up to 4 threads (one per plane transform, only for windows
 *            large enough to gain); n > 1 = up to min(n, 4).
 * A window under 8 x 8 px (after rounding to even) returns SHARP_E_SMALL with out->width, height and
 * version set and every feature NaN. Each calling thread keeps up to 16 MB of scratch between calls
 * (larger windows free theirs on return). */
SHARP_API int sharp_raw_lum_features(const uint16_t *win, int width, int height, ptrdiff_t stride, int cfa,
                                     const double black[4], const double ob_var[4], double iso,
                                     const sharp_raw_noise *noise, int threads, sharp_rawfeat *out);

/* ------------------------------------------------------------------ RAW denoiser (display aid; see docs/API.md)
 * Cross-channel Wiener denoiser: a RAW Bayer window to a noise-reduced grey (luminance) mosaic at full
 * sensor resolution. The window is black-subtracted (clipped at 0) and multiplied by a gain per plane
 * (white balance), giving the grey mosaic g. g is cut into 64 x 64 tiles at a hop of 32 px with a
 * sqrt periodic Hann analysis and synthesis window (perfect reconstruction). Per tile, with G = G1 + G2
 * and RB = R + B the zero-filled green and red/blue parts of the windowed, plane-mean-removed tile:
 *   P   = |FFT(g)|^2                      signal plus noise
 *   C   = 4 Re(FFT(G) conj(FFT(RB)))      signal S(f) - S(f - (1/2, 1/2)) of a neutral scene, no noise term
 *   C12 = 16 Re(FFT(G1) conj(FFT(G2)))    signal, alias-biased away from the centre, colour-proof
 * pooled over 16 rings (width 1/32 cycles per px) x `sectors` angular sectors inside the green diamond
 * |fx| + |fy| < 1/2. The noise is white; its expected periodogram N per tile comes from the noise model
 * (gain^2 (a(ISO) mean + ob_var) per plane, as sharp_raw_lum_features), optionally scaled by kappa, the
 * median over tiles of (P - C) / N in rings 3-10 (a per-frame calibration of the model). The pooled
 * statistics may be averaged over neighbouring tiles. The gain W = S / (S + N) per bin (other forms below)
 * is interpolated linearly between ring centres, multiplied by a cosine taper that reaches 0 at the diamond
 * edge (this removes the Bayer chroma carriers, so no demosaic is needed), applied to FFT(g) and
 * overlap-added. The tile mean is restored as the mean of the four plane means (dc 0), which drops the
 * colour of flat areas, or per plane (dc 1, the perfect-reconstruction test).
 * The output is linear (gained DN above black), float, the size of the window; only pixels at least 32 px
 * from the window edge are fully reconstructed (pixels past the last whole tile are 0). */
#define SHARP_DENOISE_VERSION 1

#define SHARP_DN_EST_GRB 0 /* S = C */
#define SHARP_DN_EST_G1G2 1 /* S = C12 */
#define SHARP_DN_EST_MAX 2 /* S = max(C, C12) */
#define SHARP_DN_EST_PSUB 3 /* S = P - N (no cross-spectrum) */
#define SHARP_DN_GAIN_MODEL 0 /* W = S / (S + N) */
#define SHARP_DN_GAIN_EMP 1 /* W = S / max(P, S) */
#define SHARP_DN_GAIN_MIX 2 /* W = S / max(P, S + N) */
#define SHARP_DN_GAIN_ONE 3 /* W = 1: the diamond taper only */
#define SHARP_DN_GAIN_ID 4 /* no filter at all (the perfect-reconstruction test; keeps the chroma carriers) */

typedef struct sharp_dn_params {
    int est; /* SHARP_DN_EST_* */
    int gain; /* SHARP_DN_GAIN_* */
    int mono; /* 1: S made non-increasing over the rings of each sector */
    int smooth; /* radius in tiles of the box average of the pooled statistics, 0..4 */
    int calib; /* 1: N scaled by the measured kappa */
    int dc; /* 0: tile mean = mean of the plane means; 1: plane means kept */
    int sectors; /* angular sectors over 180 degrees, 1..16 */
    int reserved_i[5];
    double k_sig; /* S reduced by k_sig standard errors of a noise-only bin before clipping at 0 */
    double nscale; /* extra factor on N */
    double taper; /* width of the diamond taper in cycles per px, (0, 0.5] */
    double wmin; /* lower bound of W inside the diamond (0: none) */
    double reserved_d[4];
} sharp_dn_params;

typedef struct sharp_dn_info {
    int version; /* SHARP_DENOISE_VERSION */
    int width, height; /* the window (rounded down to even) */
    int tiles_x, tiles_y;
    int threads; /* threads used */
    double kappa; /* median over tiles of (P - C) / N_model, rings 3-10 */
    double kappa_used; /* the factor applied to N_model (kappa or 1, times nscale) */
    double ring_p[16]; /* per ring, median over tiles and sectors of P / N_model (before smoothing) */
    double ring_c[16]; /* C / N_model */
    double ring_c12[16]; /* C12 / N_model */
    double ring_w[16]; /* W (final) */
    double a; /* a(ISO) used */
    double stats_ms, filter_ms, total_ms;
    double reserved[8];
} sharp_dn_info;

SHARP_API int sharp_denoise_version(void);
/* The defaults: est GRB, gain MODEL, mono 0, smooth 1, calib 1, dc 0, sectors 8, k_sig 0, nscale 1,
 * taper 0.06, wmin 0. */
SHARP_API void sharp_dn_params_default(sharp_dn_params *p);
/* Denoise one RAW window.
 *   win, width, height, stride, cfa, black, ob_var, iso, noise: as sharp_raw_lum_features; the window must
 *            be at least 64 x 64 px (after rounding to even), else SHARP_E_SMALL.
 *   gain:    gain per plane, R, G1, G2, B (finite, > 0), e.g. the white balance over its green.
 *   par:     parameters, or NULL for the defaults.
 *   threads: 1 = the calling thread only; 0 = one per hardware thread (up to 64); n > 1 = up to n.
 *   out, out_stride: float output, width x height (row stride in elements), written in full.
 *   info:    diagnostics, or NULL. */
SHARP_API int sharp_raw_denoise_grey(const uint16_t *win, int width, int height, ptrdiff_t stride, int cfa,
                                     const double black[4], const double gain[4], const double ob_var[4], double iso,
                                     const sharp_raw_noise *noise, const sharp_dn_params *par, int threads, float *out,
                                     ptrdiff_t out_stride, sharp_dn_info *info);


/* Burst subject tracking (prototype): weighted normalised cross-correlation of a grey template over a grey
 * search image, coarse (2x downsampled) to fine, at each template scale in scales[nscales].
 *   img, w, h, stride:   the search image (uint8 grey, e.g. a 1/8-scale frame decode);
 *   tmpl, tw, th, tstride: the template (uint8 grey, at the search image's scale);
 *   weight, wstride:     per-template-pixel weights 0..255 (the subject mask), or NULL for all 1;
 *   cx, cy, rx, ry:      the template centre is searched within cx +- rx, cy +- ry (search image px).
 *   out8: best centre x, y, its scale, its NCC score, the best score of a peak at least half a template
 *         side away (-2 when none), the number of refined candidates, 0, 0.
 * SHARP_E_SMALL when no template position fits. */
SHARP_API int sharp_track_match(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th,
                                ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx, float cy,
                                float rx, float ry, const float *scales, int nscales, float *out8);

/* sharp_track_peaks: the same search, returning up to k separated peaks (k x 4 floats: centre x, y, scale,
 * NCC score; best first). Returns their count (>= 1) or a negative SHARP_E_* code (SHARP_E_SMALL when no
 * template position fits). */
SHARP_API int sharp_track_peaks(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th,
                                ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx, float cy,
                                float rx, float ry, const float *scales, int nscales, int k, float *peaks);

/* Block Vectors (prototype): multi-hypothesis block matching between two grey frames of a panning burst
 * (src/motion.cpp). Does not touch SHARP_VERSION; the motion functions have their own version. Absent in
 * older libraries: a caller probes the symbol (sharp_motion_mh) before using it.
 *   Both frames are reduced 2x. Hypotheses: the `hyps` strongest separated peaks of the global phase
 *   correlation, plus the zero shift (a subject held still by the pan). Per block (`block` px at stride `step`
 *   on the reduced frame) the best zero-mean normalised cross-correlation (ncc) over each hypothesis shift +-
 *   `jitter` px. The dominant hypothesis wins most blocks (ncc >= ncc_min): the background. A block is
 *   foreground when another hypothesis beats the dominant one by `margin` with ncc >= ncc_min. */
#define SHARP_MOTION_VERSION 1
#define SHARP_MH_MAX_HYP 8
typedef struct sharp_mh_params {
    int block; /* block side on the reduced frame, px (4..256; default 24 = 48 input px) */
    int step; /* block stride, px (1..block; default 12) */
    int hyps; /* phase-correlation peaks used (1..SHARP_MH_MAX_HYP - 1; default 3) */
    int jitter; /* each hypothesis is also tried at +-jitter px in x and y (0..16; default 1) */
    float ncc_min; /* a block needs this ncc to count (default 0.5) */
    float margin; /* foreground: ncc beats the dominant hypothesis by this much (default 0.15) */
} sharp_mh_params;

typedef struct sharp_mh_info {
    int nx, ny; /* block grid (row-major, ny rows of nx) */
    float grid_x0, grid_y0; /* input px: centre of block (0, 0) */
    float grid_step; /* input px between block centres */
    int block; /* block side in input px */
    int nh; /* hypotheses (peaks, plus the zero shift when not among them) */
    int dom; /* index of the dominant hypothesis (the background) */
    int hyp_dx[SHARP_MH_MAX_HYP], hyp_dy[SHARP_MH_MAX_HYP]; /* hypothesis shifts, input px (frame A -> B) */
    int votes[SHARP_MH_MAX_HYP]; /* blocks each hypothesis won with ncc >= ncc_min */
    int fg, ok; /* foreground blocks, testable blocks */
    float ms; /* time taken */
} sharp_mh_info;

SHARP_API int sharp_motion_version(void);
SHARP_API void sharp_mh_params_default(sharp_mh_params *p);

/* sharp_motion_mh: a, b: the two frames (uint8 grey, width x height, row stride `stride` bytes, may be
 * negative like the other image calls); params: NULL = defaults. Per block, row-major nx x ny (read nx, ny
 * from info first: call with vx = vy = NULL to get the grid in info and nothing else; otherwise the buffers
 * need nx * ny entries):
 *   vx, vy: shift A -> B of the hypothesis assigned to the block, input px (the winner for a foreground
 *           block, the dominant one for the rest; a block that cannot be tested gets the dominant shift);
 *   ncc:    its ncc, or -1 when the block cannot be tested (flat, or leaving the frame); optional;
 *   hyp:    its hypothesis index into info->hyp_dx/dy, or -1 when untestable; optional. A block is
 *           foreground when hyp >= 0 and hyp != info->dom.
 * Returns SHARP_OK, SHARP_E_SMALL (a frame smaller than two blocks) or another SHARP_E_* code. */
SHARP_API int sharp_motion_mh(const uint8_t *a, const uint8_t *b, int width, int height, ptrdiff_t stride,
                              const sharp_mh_params *params, float *vx, float *vy, float *ncc, int8_t *hyp,
                              sharp_mh_info *info);

/* Point Trails and Motion Blobs (prototype): a multi-frame pyramidal Lucas-Kanade (KLT) point tracker with a
 * background fit per frame step and a grouping of the points that move against the background (src/klt_core.cpp).
 * Does not touch SHARP_VERSION; absent in older libraries: a caller probes the symbol (sharp_klt_open).
 *   The caller opens a tracker for frames of one size and pushes the grey frames of a burst in order. The
 *   tracker reduces each frame by `reduce`, tracks Shi-Tomasi corners (one per `cell` bucket, so the points
 *   cover the frame) from frame to frame with forward-backward checking, and seeds each step with the global
 *   shift hypotheses: the strongest phase-correlation peaks of the pair plus the zero shift (a subject held
 *   still by the pan). Empty buckets are re-seeded on every frame. Per step a RANSAC affine fit of the
 *   tracked points is the background; the rest of the points keep their residual motion against it.
 *   sharp_klt_finish groups the points whose residual motion is consistent over several frames (position and
 *   residual velocity) into blobs with ids that are stable across frames. All lengths below and in the
 *   results are input px (the pushed frame's px) unless a field says otherwise; velocities are px per frame
 *   step. Not thread safe per handle; handles are independent. */
#define SHARP_KLT_VERSION 1
#define SHARP_KLT_MAX_SEEDS 4
typedef struct sharp_klt sharp_klt;

typedef struct sharp_klt_params {
    int reduce; /* working scale: the input is reduced by this factor (1, 2 or 4; default 2) */
    int cell; /* bucket side, input px (>= 8; default 32) */
    int win; /* Lucas-Kanade window side on the working frame, odd (7..31; default 15) */
    int levels; /* pyramid levels (1..6; default 4) */
    float min_eig; /* Shi-Tomasi: smallest accepted minimum eigenvalue of the mean structure tensor (default 3) */
    float fb_max; /* forward-backward error limit, working px (default 2.5) */
    float res_max; /* residual limit (RMS of the mean-free window difference, grey levels; default 40) */
    int seeds; /* phase-correlation peaks used as seeds (0..3; default 3), the zero shift is always added */
    int try_all; /* 1: every seed is tried for every point and the lowest residual wins; 0: seeds are tried in order
                    (strongest peak, zero shift, other peaks) until one passes (default 0) */
    int ransac; /* RANSAC iterations of the background fit (default 150) */
    float tau0; /* background inlier distance, working px, before the speed term (default 1.2) */
    float tau_rel; /* the inlier distance grows by this share of the median displacement (default 0.03) */
    int edge; /* points closer than this to a frame edge are not grouped, input px (default 40) */
    int hwin; /* residual velocity of a point at frame f is its mean over the steps f - hwin .. f + hwin - 1 (default 2) */
    int min_steps; /* steps that mean needs (default 1) */
    float vmin; /* least mean residual speed of a moving point, input px per step (default 2) */
    float outfrac; /* share of the steps in which the point must be outside the background inlier distance (0.6) */
    float link; /* two moving points are neighbours within this distance, in cells (default 2.2) */
    float link_dv; /* ... and when their velocities differ by less than max(2 px, link_dv x the larger speed) (0.35) */
    int min_pts; /* points a blob needs (default 3) */
    float max_area; /* a blob whose box covers more than this share of the frame is dropped (default 0.45) */
    int gap; /* an id survives this many frames without a blob (default 1) */
} sharp_klt_params;

typedef struct sharp_klt_info {
    int frames; /* frames pushed */
    int tracks; /* point tracks (each new point of a re-seeded bucket is a new track) */
    int blobs; /* blob records (one per blob per frame) */
    float ms_track; /* total time of the pushes (pyramids, seeds, tracking, background fits, re-seeding) */
    float ms_blobs; /* time of sharp_klt_finish */
} sharp_klt_info;

/* one background fit: the step from frame s to frame s + 1 (frames - 1 of them) */
typedef struct sharp_klt_step {
    float a[6]; /* affine, input px: x' = a0 x + a1 y + a2, y' = a3 x + a4 y + a5 (identity when !ok) */
    float bgx, bgy; /* the background displacement at the frame centre */
    int ok; /* 1 when the fit had enough points */
    int npts, ninl; /* tracked points of the step, background inliers */
    int nseed; /* seeds used */
    float seed_x[SHARP_KLT_MAX_SEEDS], seed_y[SHARP_KLT_MAX_SEEDS]; /* the seed shifts, input px */
    float ms; /* time of the step including the frame's pyramid */
} sharp_klt_step;

/* one blob in one frame */
typedef struct sharp_klt_blob {
    int frame; /* frame index (0-based) */
    int id; /* stable id (1, 2, ...) across frames */
    float x0, y0, x1, y1; /* box, input px */
    int npts; /* moving points inside */
    float vx, vy; /* mean residual velocity against the background, input px per step */
    float ax, ay; /* mean velocity in the image: the residual plus the background displacement at the blob */
    int age; /* frames this id has been seen up to and including this one */
    int life; /* frames this id is seen in all */
    int held; /* 1 when the blob stays near its image position while the background moves (|a| < 0.35 |v|) */
} sharp_klt_blob;

SHARP_API int sharp_klt_version(void);
SHARP_API void sharp_klt_params_default(sharp_klt_params *p);

/* sharp_klt_open: a tracker for width x height grey frames; params NULL = defaults. Returns SHARP_OK and a
 * handle in *out (free it with sharp_klt_close), SHARP_E_ARG, SHARP_E_SMALL (a frame under 8 cells wide or
 * high on the working scale) or SHARP_E_NOMEM. */
SHARP_API int sharp_klt_open(int width, int height, const sharp_klt_params *params, sharp_klt **out);

/* sharp_klt_push: the next frame (uint8 grey, row stride `stride` bytes, may be negative). Returns SHARP_OK,
 * SHARP_E_ARG (also after sharp_klt_finish) or SHARP_E_NOMEM. The first frame only seeds points. */
SHARP_API int sharp_klt_push(sharp_klt *k, const uint8_t *frame, ptrdiff_t stride);

/* sharp_klt_finish: group the points into blobs and fill *info. Needs at least 2 frames (SHARP_E_ARG
 * otherwise). No frame can be pushed afterwards. */
SHARP_API int sharp_klt_finish(sharp_klt *k, sharp_klt_info *info);

/* sharp_klt_get: copy the results out (after sharp_klt_finish; every pointer may be NULL to skip it).
 * x, y, res: tracks x frames floats, row-major by track (NaN where the track does not exist: before it
 *            started or after it was lost); x, y in input px (pixel centres), res the Lucas-Kanade residual
 *            (grey levels) of the step that reached the frame (0 on the first frame of a track);
 * blob:      tracks x frames ints: -1 no point, 0 background (or no moving evidence), -2 moving point that
 *            belongs to no blob, k > 0 the id of the blob the point is in;
 * steps:     frames - 1 records; blobs: info.blobs records, ordered by frame, then by id. */
SHARP_API int sharp_klt_get(const sharp_klt *k, float *x, float *y, float *res, int32_t *blob, sharp_klt_step *steps,
                            sharp_klt_blob *blobs);
SHARP_API void sharp_klt_close(sharp_klt *k);

/* Pan Diff Blobs (prototype): pan-compensated differencing of a burst (src/pdiff_core.cpp, src/pdiff_assoc.cpp), a
 * port of the numpy spike "idea F" of Magpie (mode 2: each frame against the one before it). Does not touch
 * SHARP_VERSION; absent in older libraries: a caller probes the symbol (sharp_pdiff_open).
 *   Per frame step the camera pan is found by phase correlation of the reduced frames (Hann window, sub-pixel
 *   peaks). The strongest `hyps` peaks are hypotheses and the one whose warped previous frame matches the
 *   frame best (lowest gradient-normalised residual on a sample grid) is the pan. The residual is the
 *   absolute difference of the blurred frame and the blurred, pan-warped previous frame, divided by the local
 *   gradient (5 x 5 max) plus `eps`: about the apparent shift in px, so a slightly misregistered edge scores low
 *   and a displaced one high. A level of median + k_sig robust sigma (at least r_floor) cuts it into a mask;
 *   `cell` px cells with enough set pixels, a neighbour-count cleanup, a one-cell dilation and connected
 *   components give the blobs of the frame. Blobs keep ids from frame to frame by a gated constant-velocity
 *   association (pan-compensated; an id may skip `blob_gap` frames). Seed boxes (up to SHARP_PDIFF_MAX_SEEDS,
 *   each on any frame) give target tracks, forward and backward in time. A track predicts its box from the pan
 *   and its velocity; the blobs whose centre lies inside the predicted box inflated by `gate` are its candidates
 *   (with several tracks a blob goes only to the track whose prediction is nearest). With `pick` = 1 the best
 *   candidate (area x mean residual, discounted by its distance from the prediction) and the candidates within
 *   `neigh` box diagonals of it (and with a mass of at least `nmin` x its) are the measurement; with `pick` = 0 all
 *   candidates are merged. Version 2: the box size is capped at `size_cap` x the seed size; a box that leaves the
 *   frame ends the track (`exit_x`); and the residual can be the minimum over both neighbour frames (`min3`). A measurement
 *   whose mean residual is under `str_frac` x the track's running mean residual is refused (the target is
 *   gone and the background shows). No measurement = the box is held (shifted by the pan); more than `lost_n`
 *   held frames in a row = lost; a later measurement of a fitting area re-acquires the target under a new id.
 *   Order of calls: open, push every frame, optionally seed, finish, get / map / residual, close. All lengths
 *   are input px, the pan is the shift of the background from the previous frame to this one. Scalar
 *   single-thread C++17, deterministic. Not thread safe per handle; handles are independent. */
#define SHARP_PDIFF_VERSION 2
#define SHARP_PDIFF_MAX_HYP 4
#define SHARP_PDIFF_MAX_SEEDS 16
#define SHARP_PDIFF_FEAT 2 /* values of the per-blob appearance feature: mean Cb, mean Cr (0..255) */
typedef struct sharp_pdiff sharp_pdiff;

typedef struct sharp_pdiff_params {
    /* pan */
    int pan_reduce; /* phase correlation runs on the input reduced by this factor (1, 2 or 4; default 2) */
    int hyps; /* pan hypotheses (peaks) tried (1..SHARP_PDIFF_MAX_HYP; default 1 = the strongest peak only) */
    float pan_min_z; /* least peak z-score of the pan to trust the residual; below it the frame has no blobs (0) */
    /* residual and level */
    float eps; /* gradient floor of the normalisation, grey levels (default 8) */
    float k_sig; /* level = median + k_sig x 1.4826 x MAD of the residual (default 8) */
    float r_floor; /* least level, residual units (default 0.6) */
    /* blobs */
    int cell; /* pooling cell side, input px (2..32; default 4) */
    float cell_frac; /* share of set pixels that sets a cell (default 0.3) */
    int min_cells; /* least blob area, cells (default 6) */
    /* association of all blobs */
    float blob_gate; /* a blob joins an id when its centre is within size x (0.5 + blob_gate) of the prediction (0.5) */
    int blob_gap; /* an id survives this many frames without a blob (default 2) */
    float feat_gate; /* appearance hook: > 0 refuses a match whose mean Cb/Cr differ by more than this (0 = off) */
    /* target track */
    float
        gate; /* blobs whose centre is within size x (0.5 + gate) x (1 + gate_grow x held frames) of the prediction are
                   candidates (1) */
    float gate_grow; /* (default 0.5) */
    int pick; /* 1: the best candidate plus its neighbours is the measurement; 0: all candidates merged (default 1) */
    float neigh; /* pick = 1: candidates whose box gap to the best one is under this x the box diagonal join it (0.3) */
    float str_frac; /* a measurement with a mean residual under this x the running average is refused; 0 = off (0.5) */
    float str_ema; /* weight of a new measurement in the running mean residual (0.3) */
    int lost_n; /* held frames in a row before the target is lost (default 2) */
    float size_smooth; /* weight of the old box size in the new one (default 0.5) */
    float size_lo, size_hi; /* the measured size is clamped to these shares of the old size (0.8, 1.25) */
    float merge_max; /* pick = 0: merged blobs wider or taller than this x the box: only the one nearest (2) */
    float area_lo, area_hi; /* the merged area / box area accepted while following (0.05, 9) */
    float reacq_lo, reacq_hi; /* ... and when re-acquiring after a loss (0.3, 2.5) */
    float vel_smooth; /* weight of the old velocity in the new one (default 0.5) */
    /* outputs kept */
    int keep_maps; /* 0: none; 1: a downsampled u8 residual map per frame; 2: also the float residual (4 B / px) */
    int map_div; /* the u8 map is the residual averaged over map_div x map_div px (1..16; default 4) */
    /* added in version 2 (a caller built for version 1 does not know them: probe sharp_pdiff_version) */
    int min3; /* 1: the residual of a frame is the smaller of its residuals against the pan-warped frames before and
                 after it (a ghost of the target on the earlier frame is not a difference on the later one); the
                 frame at either end of the burst, and any pixel one warp had to invent, use the other one only.
                 The blobs of a frame are then made when the next frame is pushed (one frame of delay; the last
                 frame at sharp_pdiff_finish). 0: the previous frame only (version 1; default 1) */
    float nmin; /* pick = 1: a neighbour joins the best candidate only when its mass (area x mean residual) is at
                   least this x the best one's; stops a flood of small clutter blobs growing the box; 0 = off (0.25) */
    float size_cap; /* the measured box is at most this x the seed size per axis, unless the best candidate alone is
                       larger; 0 = off (3) */
    float exit_x; /* edge exit: a held box, or a new box, that sticks out of the frame in the direction the target
                     moves and has less than this share inside the frame ends the track at once (the target left the
                     frame); 0 = off (0.65) */
    float exit_tol; /* ... for a new box the frame is inset by this x the frame width on every side (0.0183: 150 px on
                       an 8192 px frame) */
    float exit_reacq; /* after an exit a re-acquiring group must lie within this x the box diagonal of the edge the
                         target left by; 0 = off (1) */
} sharp_pdiff_params;

typedef struct sharp_pdiff_info {
    int frames; /* frames pushed */
    int blobs; /* blob records (one per blob per frame) */
    int targets; /* target tracks (seeds given) */
    int map_w, map_h; /* size of the u8 map (0 when keep_maps = 0) */
    float ms_pan; /* total time: reduction, phase correlation, hypothesis choice */
    float ms_resid; /* blur, warp, residual, border */
    float ms_blobs; /* level, cells, components, blob features */
    float ms_assoc; /* sharp_pdiff_finish: blob ids and the target track */
} sharp_pdiff_info;

/* one frame step. Frame 0 has no step (pan 0), but gets a residual, level and blobs: the frame against frame 1
 * warped back by the pan of frame 1 */
typedef struct sharp_pdiff_frame {
    float pan_x, pan_y; /* the chosen pan, input px */
    float pan_z; /* its peak z-score */
    int nhyp, hyp; /* hypotheses tried, index of the chosen one */
    float hyp_x[SHARP_PDIFF_MAX_HYP], hyp_y[SHARP_PDIFF_MAX_HYP]; /* the hypothesis pans, input px, peak order */
    float hyp_res[SHARP_PDIFF_MAX_HYP]; /* their sample-grid residual (lower = better) */
    float level; /* the residual level used */
    float med, mad; /* median and MAD of the residual */
    int nblobs; /* blobs of the frame */
} sharp_pdiff_frame;

/* one blob in one frame */
typedef struct sharp_pdiff_blob {
    int frame; /* frame index (0-based) */
    int id; /* stable id (1, 2, ...) across frames */
    float x0, y0, x1, y1; /* box, input px */
    int area; /* cells */
    float mean_res; /* mean residual (each pixel capped at 10) over the pixels of its cells above the level */
    float cx, cy; /* residual-weighted centroid of those pixels, input px */
    float vx, vy; /* velocity of the id in the image (px per frame step, pan included); 0 on its first frame */
    int age; /* frames this id has been seen up to and including this one */
    int has_feat; /* 1 when feat is set (chroma planes were pushed) */
    float feat[SHARP_PDIFF_FEAT]; /* mean Cb, Cr over the pixels of its cells */
} sharp_pdiff_blob;

#define SHARP_PDIFF_OK 0 /* target states */
#define SHARP_PDIFF_HELD 1 /* no blob matched: the box is the prediction */
#define SHARP_PDIFF_LOST 2 /* held too long: the box is all 0 */
#define SHARP_PDIFF_REACQ 3 /* a blob of a fitting area found the target again, under a new id */
/* the target in one frame */
typedef struct sharp_pdiff_target {
    int track; /* seed index (0-based, in the order the seeds were given) */
    int frame;
    int state; /* SHARP_PDIFF_OK ... (the seed frame is OK) */
    int id; /* target id: 1, +1 at every re-acquisition (counted in the direction of tracking) */
    float x0, y0, x1, y1; /* box, input px (all 0 when lost) */
    int nmerge; /* blobs in the measurement (0 when held or lost) */
} sharp_pdiff_target;

SHARP_API int sharp_pdiff_version(void);
SHARP_API void sharp_pdiff_params_default(sharp_pdiff_params *p);

/* sharp_pdiff_open: a tracker for width x height grey frames; params NULL = defaults. Returns SHARP_OK and a
 * handle in *out (free it with sharp_pdiff_close), SHARP_E_ARG, SHARP_E_SMALL (a frame under 64 px on a side
 * or under 16 px on the pan scale) or SHARP_E_NOMEM. */
SHARP_API int sharp_pdiff_open(int width, int height, const sharp_pdiff_params *params, sharp_pdiff **out);

/* sharp_pdiff_threads: the number of worker threads of the per-frame stages (pan, residual, blobs); call it after
 * sharp_pdiff_open and before the first sharp_pdiff_push. 0 = auto (the smaller of 8 and the hardware threads, also
 * what a handle gets that never calls this); 1 = the calling thread only; up to 64. The results are identical for
 * every value. Returns SHARP_OK, or SHARP_E_ARG (a count outside 0..64, or a frame pushed already). Absent in
 * libraries older than this export: a caller probes the symbol. */
SHARP_API int sharp_pdiff_threads(sharp_pdiff *d, int threads);

/* sharp_pdiff_push: the next frame (uint8 grey, row stride `stride` bytes, may be negative). cb, cr: optional
 * chroma planes of the same frame (both or neither; uint8, cw x ch, row stride cstride, any size: they are
 * sampled over the frame area) for the blob appearance feature; NULL when not available. Returns SHARP_OK,
 * SHARP_E_ARG (also after sharp_pdiff_finish) or SHARP_E_NOMEM. */
SHARP_API int sharp_pdiff_push(sharp_pdiff *d, const uint8_t *grey, ptrdiff_t stride, const uint8_t *cb,
                               const uint8_t *cr, int cw, int ch, ptrdiff_t cstride);

/* sharp_pdiff_seed: ask for a target track from box (x0, y0, x1, y1, input px) on frame `frame`. Before
 * sharp_pdiff_finish; each call adds a track (up to SHARP_PDIFF_MAX_SEEDS, else SHARP_E_ARG); the frame may be
 * pushed already or not. sharp_pdiff_seed_auto: the "largest persistent blob" seed: after at least 3 frames are
 * pushed, the blob of frame 0 with the highest area x mean residual that has a blob again, pan-shifted, within
 * its own size (at least 1.5 % of the frame width) in frames 1 and 2, becomes a seed on frame 0 and its box is
 * written to box_out; SHARP_E_ARG when there is none or fewer than 3 frames. */
SHARP_API int sharp_pdiff_seed(sharp_pdiff *d, int frame, const float box[4]);
SHARP_API int sharp_pdiff_seed_auto(sharp_pdiff *d, float box_out[4]);

/* sharp_pdiff_finish: associate the blobs, run the target tracks (when seeded) and fill *info. Needs at least 2
 * frames (SHARP_E_ARG otherwise; a seed frame outside the pushed frames too). No frame can be pushed afterwards. */
SHARP_API int sharp_pdiff_finish(sharp_pdiff *d, sharp_pdiff_info *info);

/* sharp_pdiff_get: copy the results out (after sharp_pdiff_finish; every pointer may be NULL to skip it).
 * frames: info.frames records; blobs: info.blobs records, ordered by frame, then by id;
 * target: info.targets x info.frames records, track by track, each in frame order (untouched without seeds). */
SHARP_API int sharp_pdiff_get(const sharp_pdiff *d, sharp_pdiff_frame *frames, sharp_pdiff_blob *blobs,
                              sharp_pdiff_target *target);

/* sharp_pdiff_map: the u8 residual map of a frame (keep_maps >= 1): map_w x map_h bytes, 255 at 3 x the level,
 * row stride `stride` bytes. sharp_pdiff_residual: the float residual of a frame (keep_maps = 2): width x
 * height floats, row stride `stride` floats. Return SHARP_OK or SHARP_E_ARG. */
SHARP_API int sharp_pdiff_map(const sharp_pdiff *d, int frame, uint8_t *out, ptrdiff_t stride);
SHARP_API int sharp_pdiff_residual(const sharp_pdiff *d, int frame, float *out, ptrdiff_t stride);
SHARP_API void sharp_pdiff_close(sharp_pdiff *d);

/* Crawl Tracker step (prototype): crawl the subject at a candidate box with the seeded subject finder.
 *   rgb, width, height, stride: the frame (interleaved 8-bit RGB, top-down rows `stride` bytes apart), for
 *                        example a 1/4-scale decode;
 *   prior, pw, ph:       the previous frame's subject mask (pw x ph bytes, > 0 = subject) stretched over box,
 *                        or NULL for the ellipse inscribed in box;
 *   box:                 the candidate box in frame px (x0, y0, x1, y1, exclusive end), at least 2 px a side;
 *   grow:                the crawled region is box grown by grow x its long side on every side (0..8);
 *   dilate:              the prior is dilated by dilate x the box's long side to form the finder's seed (0..2),
 *                        so the subject can grow past the prior (the finder's mask never leaves its seed's
 *                        bounding box);
 *   max_side:            the region is box-averaged down to at most this long side (16..4096);
 *   mask, mw, mh:        receive the crawled mask resampled over out->box (mw x mh bytes, 255 / 0), or NULL.
 * The crawled mask is the largest connected part of the finder's mask that meets the prior. Returns SHARP_OK
 * (out->conf 0: nothing crawled) or a negative SHARP_E_* code. */
typedef struct sharp_crawl_res {
    float box[4]; /* bounding box of the crawled mask, frame px; all 0 when none */
    float conf; /* the finder's confidence, 0 = nothing separated */
    float area; /* crawled mask pixels, frame px */
    float seed_area; /* pixels of the prior placed over box (undilated), frame px */
    float iou; /* IoU of the crawled mask and the placed prior */
    float cover; /* share of the placed prior inside the crawled mask */
    float rgb[3]; /* mean colour on the crawled mask */
    float ring[3]; /* mean colour around it: its bounding box grown by a quarter side, outside the mask */
    float ms; /* time taken */
} sharp_crawl_res;

SHARP_API int sharp_crawl_at(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const uint8_t *prior, int pw,
                             int ph, const float box[4], float grow, float dilate, int max_side, sharp_crawl_res *out,
                             uint8_t *mask, int mw, int mh);

/* Defocus Map (prototype): a dense map of the blur sigma (Gaussian-equivalent PSF sigma, input pixels) of a
 * grey image, for example the region around an AF box. Blur is measured at edge points by the multi-scale
 * re-blur gradient ratio (sigma 1 / sigma 2 Gaussian-derivative gradients on a 2x area-mean pyramid,
 * inverted through a table computed for pixel-integrated erf steps), with the noise bias removed; the
 * sparse estimates are then filled by an edge-aware normalised convolution (recursive domain transform
 * guided by the grey levels). See src/defocus.cpp. The result has its own version
 * (sharp_defocus_version) and does not touch SHARP_VERSION. Version 2: rr_gsnr added to
 * sharp_defocus_params (its default keeps the version-1 maps), and the Defocus Cue (sharp_defocus_cue,
 * sharp_subject_dfx_rgb, sharp_crawl_at_dfx) replaces the prototype sharp_subject_dfx_rgb. */
#define SHARP_DEFOCUS_VERSION 2
typedef struct sharp_defocus_params {
    float noise_sigma; /* grey-level noise sigma of the input (8-bit units); <= 0: estimated per level */
    int step; /* output grid cell: step x step input pixels (1, 2, 4, 8 or 16) */
    int max_level; /* coarsest pyramid level measured (blur up to s_max x 2^max_level input px) */
    float snr_min; /* edge points: sigma-2 gradient amplitude at least this many noise sigmas */
    float fill_ss; /* fill: spatial sigma (grid cells) */
    float fill_sr; /* fill: range sigma (grey levels) */
    int fill_iters; /* fill: horizontal + vertical pass pairs (1..8) */
    float conf_k; /* conf = density / (density + conf_k) */
    float s_max; /* per level: blur accepted up to this (level px) */
    float s_min_coarse; /* levels >= 1: blur accepted from this (level px) */
    int min_neigh; /* an edge point needs this many 8-neighbour edge points (0: isolated points kept) */
    float noise_q; /* > 0: per level, the noise is also measured from the gradients themselves (their
                             25th percentile, as a Rayleigh quantile), scaled by noise_q; the larger of the two
                             estimates is used. JPEG noise after in-camera noise reduction is correlated and the
                             pixel-difference estimate misses it. 0: off */
    int method; /* 0: edge ratio (gradient ratio at edge points); 1: range ratio (dense, default) */
    int rr_win; /* range ratio: window side (level px, odd) */
    float rr_amin; /* range ratio: minimum local grey range */
    float rr_lo, rr_hi; /* range ratio: accepted blur band per level (level px) */
    float rr_gsnr; /* range ratio: texture confidence, the peak gradient must exceed its noise by this
                             factor (amplitude; default 3); weak shading on plain surfaces stays unmeasured */
} sharp_defocus_params;

typedef struct sharp_defocus_info {
    int gw, gh; /* output grid size (= pyramid level log2(step): floor(width / step) etc.) */
    int points; /* edge points used */
    int points_level[6]; /* per pyramid level */
    float noise_sigma; /* level-0 noise sigma used */
    float noise_level[6]; /* per level */
    float ms; /* time taken */
} sharp_defocus_info;

SHARP_API int sharp_defocus_version(void);
SHARP_API void sharp_defocus_params_default(sharp_defocus_params *p);
/* gray: 8-bit, rows `stride` bytes apart, at least 16 x 16 px after the grid scale; par may be NULL (defaults).
 * sigma, conf, sparse: gw x gh floats each (row stride gw), any may be NULL. sigma: filled blur (NaN where no
 * edge point reaches); conf: 0..1; sparse: the blur of the edge points in each cell (weighted geometric
 * mean, NaN where none). info may be NULL. Returns SHARP_OK or SHARP_E_ARG. */
SHARP_API int sharp_defocus_map_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                   const sharp_defocus_params *par, float *sigma, float *conf, float *sparse,
                                   sharp_defocus_info *info);

/* Defocus Cue (proposed): the subject finder with a Defocus Map as an extra cue. The subject and the
 * background often differ more in blur than in colour (a bird in front of a blurred background of the same
 * colours), so the finder adds a unary term on a log-sigma histogram of each side (fitted like its texture
 * term; unmeasured cells have their own bin) and lowers its pairwise weight across defocus steps.
 *   map, dw, dh: blur sigma per map cell, row-major dw x dh floats; NaN or <= 0: unmeasured. The unit is the
 *                one of lo and hi (Magpie passes full-resolution px);
 *   rect:        image px the map covers (x0, y0, x1, y1); all 0: the whole image. Finder cells outside it
 *                carry no defocus evidence;
 *   w:           weight of the unary term; a: its histogram prior; pw: pairwise weight x exp(-pw (d log
 *                sigma)^2) between measured cells; lo..hi: sigma range of the histogram bins;
 *   flat:        unmeasured cells whose Lab L standard deviation over the 5 x 5 finder cells around them is
 *                below this carry no evidence (flat sky; 0 = off);
 *   margin:      > 0: when the cue's conf is below 1 - margin the colour-only finder runs too, and its result
 *                replaces the cue's when its conf is higher by more than margin (a sky or a ground band in the
 *                subject's plane, where blur cannot separate). 0 = off.
 *   found:       0..1: when the cue's conf is below this the colour-only finder runs too, and when it finds no
 *                subject none is reported (the cue alone does not create a find in an empty box). 0 = off.
 * sharp_defocus_cue_default sets map NULL, rect 0 and the measured defaults (w 5, a 1, pw 0.3, lo 0.7, hi 25,
 * flat 0.5, margin 0.4, found 0.7). */
typedef struct sharp_defocus_cue {
    const float *map;
    int dw, dh;
    float rect[4];
    float w, a, pw, lo, hi, flat, margin, found;
} sharp_defocus_cue;

SHARP_API void sharp_defocus_cue_default(sharp_defocus_cue *c);
/* sharp_subject_rgb (seed NULL) or sharp_subject_rgb_seeded (seed given) with the cue; cue NULL or cue->map
 * NULL gives exactly those. *how (may be NULL) = 1 when the returned result is the cue's, 0 when it is the
 * colour-only finder's. */
SHARP_API int sharp_subject_dfx_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                    const uint8_t *seed, const sharp_defocus_cue *cue, sharp_subject *out,
                                    uint8_t *mask, int *how);
/* sharp_crawl_at with the cue: cue->rect is in frame px (the map may cover any part of the frame, for example
 * a finer decode of the region around the subject); the region's cells outside it carry no evidence.
 * cue NULL gives exactly sharp_crawl_at. */
SHARP_API int sharp_crawl_at_dfx(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const uint8_t *prior,
                                 int pw, int ph, const float box[4], float grow, float dilate, int max_side,
                                 const sharp_defocus_cue *cue, sharp_crawl_res *out, uint8_t *mask, int mw, int mh);

#ifdef __cplusplus
}
#endif
#endif
