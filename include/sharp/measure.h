/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Measure a grey image. Included by sharp.h; also usable alone. */
#ifndef SHARP_MEASURE_H
#define SHARP_MEASURE_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Measure a box of a grey image (IC_GREY; IC_U8, or IC_F32 in the grey levels 0-255 scale). The box (half-open, in
 * image pixels) is clipped to the image and capped to its central 1200 px per side; the crop analysed is the box
 * plus a 32 px margin. iso: the frame's ISO for the decision (<= 0 = none). Every value in the analysed crop of
 * a float image must be finite; NaN or +-inf there gives IC_E_ARG. IC_E_SMALL when the clipped box is smaller than
 * 32 px a side. out->box is the measured box. */
SHARP_API ic_status sharp_measure(const ic_image *img, const ic_box *box, float iso, sharp_features *out);

/* sharp_measure with the steepness tile of tile_px (a multiple of 4 in 32..960; the cell is tile_px / 4) instead of the
 * fixed 160 px. The candidate floor (400) and the top-10 % floor (40) of a tile scale with its area, by
 * (tile_px / 160)^2, rounded to the nearest integer. Every field of out is measured with that tile (the es_q* and
 * tiles fields are the ones Box Edges reads); tile_px 160 returns exactly what sharp_measure returns. The caller
 * combines passes: the two-pass Box Edges is the mean of log2 es_q75 at 120 and 240. Additive: sharp_abi_version stays. */
SHARP_API ic_status sharp_measure_tile(const ic_image *img, const ic_box *box, float iso, int32_t tile_px,
                                       sharp_features *out);

/* sharp_measure (the 160 px tile; out as sharp_measure returns it) and, in the same pass, es_q75 at each of the
 * n_tiles (0..8) tile sizes tiles[i] (as sharp_measure_tile: a multiple of 4 in 32..960, floors scaled by area):
 * es_q75[i] is the es_q75 sharp_measure_tile(tiles[i]) returns (NaN when no tile qualifies, or when the call
 * fails). The image conversion, blurs and gradients are computed once, and the extra tile sizes run only the legacy
 * es_q* steps, so it costs far less than the separate calls. Additive: sharp_abi_version stays. */
SHARP_API ic_status sharp_measure_tiles(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                        int32_t n_tiles, sharp_features *out, float *es_q75);

/* sharp_measure_tiles with a per-sample range floor on the extra tile sizes only: a pixel is an edge candidate of the
 * es_q75[i] passes when its local range (the 11 x 11 max - min on the 2 x 2 binned grid, grey levels) is at least
 * max(40, floor), floor the value of range_floor at the binned sample's top-left image pixel (x, y): range_floor is an
 * IC_F32 grey image on the half grid of img (pixel (x >> 1, y >> 1); at least (width + 1) / 2 x (height + 1) / 2), every
 * value finite and >= 0. The caller derives it from the frame's own noise (the range its noise alone reaches at that
 * pixel, or a large value where the pixel's contrast is not coherent across independent samples); it keeps correlated
 * noise that a tone gain has lifted past the fixed 40-level floor out of Box Edges. out (the 160 px measurement) is
 * the same as sharp_measure_tiles; range_floor NULL gives exactly sharp_measure_tiles. Additive: sharp_abi_version
 * stays. */
SHARP_API ic_status sharp_measure_tiles_nf(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                           int32_t n_tiles, sharp_features *out, float *es_q75,
                                           const ic_image *range_floor);

/* sharp_measure_tiles_nf with the Border Taper (proposed, experimental): taper_alpha in (0, 1] multiplies each candidate's
 * selection key |grad Y| of the extra tile sizes by the separable Tukey weight of its place in the box,
 * w = w(u_x) w(u_y), w(u) = taper_wmin + (1 - taper_wmin) tukey(u) with taper regions [0, alpha / 2] and [1 - alpha / 2, 1],
 * u = (px + 0.5) / box side, so the top-10 % edge pixels of a tile lean to the box centre (an outline caught at the box
 * border weighs less; the tile values themselves are unweighted). taper_alpha 0 is sharp_measure_tiles_nf bit for bit.
 * taper_wmin in (0, 1]. out is unchanged by the taper. Additive: sharp_abi_version stays. */
SHARP_API ic_status sharp_measure_tiles_tp(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                           int32_t n_tiles, sharp_features *out, float *es_q75,
                                           const ic_image *range_floor, float taper_alpha, float taper_wmin);

/* Percentiles of a u8 grey image box, as numpy.percentile(crop[y0:y1, x0:x1], q) returns them (linear interpolation,
 * float64, bit-identical): the box is clipped to the image, q[i] in percent (n_q 1..16), out[i] the value. An empty
 * clipped box gives NaN in every out[i] and IC_OK. Additive: sharp_abi_version stays. */
SHARP_API ic_status sharp_u8_percentiles(const ic_image *img, const ic_box *box, const double *q, int32_t n_q,
                                         double *out);

/* The Scoring Tone: u8 grey of a linear luma window y (f32 grey), a gain that puts the median of y at `mid`, then the
 * sRGB gamma, rounded. cap != 0 also caps the gain so that the top_q percentile lands at `top` at most (display only).
 * out: u8 grey of y's size; gain_out (may be NULL) gets the gain. The median is exact; the gamma comes from a table, so
 * a pixel on a rounding boundary may differ by one level from numpy's float32 power. IC_E_SMALL under 2 px, IC_E_FORMAT
 * when y holds a NaN (the caller falls back). Additive: sharp_abi_version stays. */
SHARP_API ic_status sharp_tone_m(const ic_image *y, double mid, int32_t cap, double top, double top_q, ic_image *out,
                                 double *gain_out);

/* The Blur Meter: the motion blur of a grey region (magpie's field/blurmeter.py rate_region). The region g (u8 or f32
 * grey, full resolution) is binned to a working scale of at most work_max px (1, 2 or 4), cut into tiles of a third of
 * its short side (tile_min..tile_max, a multiple of 8) on a grid centred on the region, and the tiles that lie to
 * min_frac in the region (the mask dilated by pad px, the whole region without a mask or with an empty one) and hold
 * enough strong edge pixels are measured, the max_tiles with most edge pixels at most. Per tile the increment variances at
 * the lags ks along four directions give four crossovers of the log-log slope slope_x, fitted by an ellipse; a tile
 * that does not fit, is flat or is a straight line is dropped. The frame's value is the top_q quantile of the
 * anisotropic excess la - lc over the kept tiles when there are min_tiles of them, times cal[scale index] and the
 * scale. mask: u8 grey of g's size, nonzero is the subject, may be NULL. Values are in working px unless named
 * full-res. Additive: sharp_abi_version stays. */
#define SHARP_BLUR_MAX_KS 24
#define SHARP_BLUR_MAX_TILES 16
#define SHARP_BLUR_MAX_CAPPED 256
enum { SHARP_BLUR_KEPT = 0, SHARP_BLUR_FLAT = 1, SHARP_BLUR_MISFIT = 2, SHARP_BLUR_LINE = 3 };

typedef struct sharp_blur_params {
    int32_t n_ks, ks[SHARP_BLUR_MAX_KS]; /* lags in steps */
    int32_t lag_full, tile_min, tile_max, work_max, pad, edge_min_floor, edge_min, min_tiles, max_tiles;
    double slope_x, gate_g, noise_k, d_min, fit_tol, top_q;
    double cal[3]; /* full-res px per px of excess at working scale 1, 2, 4 */
} sharp_blur_params;

typedef struct sharp_blur_tile {
    int32_t ty, tx; /* tile row and column on the grid */
    int32_t status; /* SHARP_BLUR_* */
    double la, lc, u, c[4]; /* kept tiles: smooth lengths along and across the blur direction (working px), direction
                               (deg), the four crossovers */
} sharp_blur_tile;

typedef struct sharp_blur_result {
    int32_t scale, tile; /* working scale; tile side in full-res px */
    int32_t tiles; /* kept tiles */
    int32_t grid, edge_poor; /* tiles on the grid; those with too few edge pixels */
    int32_t ox0, oy0; /* origin of the tile grid in working px */
    int32_t n_cand, n_capped; /* measured candidates in cand[]; further candidates dropped by max_tiles */
    int32_t median; /* index in cand[] of the tile that sets the frame value, -1 when none */
    double blur_px, blur_dir, blur_la, blur_lc; /* full-res; NaN when fewer than min_tiles tiles were kept */
    sharp_blur_tile cand[SHARP_BLUR_MAX_TILES];
    int32_t capped[SHARP_BLUR_MAX_CAPPED][2]; /* ty, tx of the dropped candidates */
} sharp_blur_result;

SHARP_API ic_status sharp_blur_region(const ic_image *g, const ic_image *mask, double min_frac,
                                      const sharp_blur_params *params, sharp_blur_result *out);

#ifdef __cplusplus
}
#endif
#endif
