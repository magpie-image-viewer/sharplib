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

#ifdef __cplusplus
}
#endif
#endif
