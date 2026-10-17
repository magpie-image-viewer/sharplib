/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Subject Measure kernels. Included by sharp.h; also usable alone. */
#ifndef SHARP_SUBMEASURE_H
#define SHARP_SUBMEASURE_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Subject Measure kernels
 * The per-frame hot loops of Magpie's AF-box-mode subject stage (field/focus_abs.py measure_subject) in C++, so that
 * the calls run without Python's global interpreter lock and several frames are measured at once. Each function is the
 * numpy reference of the same name, operation for operation, and returns the same numbers bit for bit:
 *   sharp_sm_tile_values     focus_abs.tile_values   per-tile coherent-edge steepness in a box (a bird mask optional)
 *   sharp_sm_outline_points  focus_abs.outline_points  the blur sigma of the major step edges of a box, per point
 *   sharp_sm_mask_cells      the cell grid of subject_cpu.pack_mask
 * Numbers that Python derives with numpy functions that the C library cannot match exactly (the Gaussian taps, which
 * come from np.exp, and the constants) are arguments. The calls keep no state and are thread safe. Everything is
 * double or single precision exactly as the reference, no FMA (the library is built with -ffp-contract=off). */
#define SHARP_SUBMEASURE_VERSION 1

/* tile_values. y: h x w float32 grey (row stride in elements); box (x0, y0, x1, y1) inside y (0 <= x0 < x1 <= w, the
 * same for y), else IC_E_ARG; sel: optional uint8 mask (h x w, row stride sel_stride, nonzero = counts) or NULL;
 * k, r: the Gaussian taps (2 r + 1) of sigma 1.5 as focus_abs._gkernel makes them; tile, floor_, min_edge_px, coh,
 * k_range, margin: TILE, FLOOR, MIN_EDGE_PX, COH, sharp.K_RANGE and WIN_MARGIN. Outputs, in the order of the reference
 * (rows, then columns): tile x0, tile y0 (y px), value; cap: room for each of them. n: tiles found. A cap too small
 * returns IC_E_ARG with n set to the tiles needed. */
SHARP_API ic_status sharp_sm_tile_values(const float *y, int32_t h, int32_t w, ptrdiff_t stride, const int32_t box[4],
                                         const uint8_t *sel, ptrdiff_t sel_stride, const double *k, int32_t r,
                                         int32_t tile, int32_t floor_, int32_t min_edge_px, double coh, int32_t k_range,
                                         int32_t margin, int32_t cap, int32_t *tx, int32_t *ty, double *val,
                                         int32_t *n);

typedef struct sharp_sm_points sharp_sm_points; /* opaque: the points of one outline_points call */

/* outline_points. y, box as above; sn: the noise sigma (not finite: no points); kf, rf, kc, rc, kj, rj: the taps
 * and radii of the Gaussians of sigma OB_SF, OB_SC and 3; sf, sc: OB_SF, OB_SC; amin, rstep, min_n: OB_AMIN,
 * OB_RSTEP, OB_MIN_N. On success *n is the point count and *out the points (hand it to sharp_sm_points_take, which
 * frees it); *n = 0 and *out = NULL when the reference returns None (sn not finite, or fewer than min_n candidate
 * points). Points are in y px. */
SHARP_API ic_status sharp_sm_outline_points(const float *y, int32_t h, int32_t w, ptrdiff_t stride,
                                            const int32_t box[4], double sn, const double *kf, int32_t rf,
                                            const double *kc, int32_t rc, const double *kj, int32_t rj, double sf,
                                            double sc, double amin, double rstep, int32_t min_n, int32_t margin,
                                            sharp_sm_points **out, int64_t *n);
/* Copies the n points into arrays of n entries (ey, ex: rows and columns; nx, ny: unit gradient; sb: blur sigma; w:
 * coarse gradient; keep: 1 when the point passes the amplitude floor and the step-edge cap) and frees the points. */
SHARP_API ic_status sharp_sm_points_take(sharp_sm_points *p, int64_t *ey, int64_t *ex, double *nx, double *ny,
                                         double *sb, double *w, uint8_t *keep);
/* Frees points that were not taken (NULL is allowed). */
SHARP_API void sharp_sm_points_free(sharp_sm_points *p);

/* The cell grid of pack_mask: mask h x w (uint8, dense), gw x gh cells; out (gh x gw uint8) is 1 where at least half
 * the pixels of the cell are set, the cells being those of subject_cpu._cells (pixel x lies in cell x * gw / w). */
SHARP_API ic_status sharp_sm_mask_cells(const uint8_t *mask, int32_t h, int32_t w, int32_t gw, int32_t gh,
                                        uint8_t *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_SUBMEASURE_H */
