/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Split-Green Steepness (prototype). Included by sharp.h; also usable alone. */
#ifndef SHARP_RAWSTEEP_H
#define SHARP_RAWSTEEP_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Split-Green Steepness (prototype)
 * Measures noise-unbiased edge steepness on RAW green planes G1 and G2 using cross-gradient products:
 *   G2 is Fourier-shifted to G1 positions: G2s(p) = s(x_p) + n2'(p).
 *   Gradients at fine scale sf (0.7 half-res px) and coarse scale sc (2.0 half-res px) on both planes.
 *   Cross products: Q_k = grad_k G1 . grad_k G2s, with E[Q_k] = |grad_k s|^2 (no noise energy bias).
 *   rho^2 = mean(Q_f) / mean(Q_c) over passing edge points.
 *   sigma_eq = 2 * sqrt((sc^2 - rho^2 sf^2) / (rho^2 - 1)) sensor px.
 */
#define SHARP_RAWSTEEP_VERSION 1

typedef struct sharp_rawsteep {
    int version;        /* SHARP_RAWSTEEP_VERSION */
    double rho;         /* sqrt(rho^2), NaN if rho^2 <= 0 */
    double rho2;        /* mean(Q_f) / mean(Q_c) */
    double sigma_eq;    /* sensor px; inf if rho2 <= 1, 0 if rho2 >= (sc/sf)^2 */
    double q_f;         /* mean cross-gradient energy at fine scale */
    double q_c;         /* mean cross-gradient energy at coarse scale */
    double q_naive_f;   /* naive |grad L_f|^2 mean */
    double q_naive_c;   /* naive |grad L_c|^2 mean */
    double sigma_naive; /* naive equivalent width in sensor px */
    int n_points;       /* edge points evaluated */
    double total_ms;    /* wall time in ms */
} sharp_rawsteep;

/* Low-level plane interface: G1 and G2 half-res planes */
SHARP_API ic_status sharp_raw_split_green_steepness(
    const uint16_t *g1, ptrdiff_t stride_g1, const uint16_t *g2, ptrdiff_t stride_g2, int h2, int w2, double dr,
    double dc, /* row, col displacement of G2 from G1 in half-res px (e.g. -0.5, +0.5) */
    double sf, double sc, /* fine scale (e.g. 0.7) and coarse scale (e.g. 2.0) in half-res px */
    const uint8_t *mask, ptrdiff_t stride_mask, /* optional binary mask: non-zero = evaluate; NULL = all */
    sharp_rawsteep *out);

/* Convenience wrapper for Bayer mosaic window (IC_U16, IC_CFA_RGGB) */
SHARP_API ic_status sharp_raw_mosaic_split_green_steepness(const ic_image *win, int32_t cfa, const double black[4],
                                                           double sf, double sc, const uint8_t *mask,
                                                           ptrdiff_t stride_mask, sharp_rawsteep *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_RAWSTEEP_H */
