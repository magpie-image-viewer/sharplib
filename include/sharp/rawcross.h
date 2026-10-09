/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: RAW Edge Gated Cross (Spike S2). Included by sharp.h; also usable alone. */
#ifndef SHARP_RAWCROSS_H
#define SHARP_RAWCROSS_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ RAW Edge Gated Cross (Spike S2)
 * Measures noise-unbiased spatial-gated cross-spectral energy ratio (masked v1) on a RAW Bayer window:
 *   Cross-spectrum between green (G1 + G2) and chroma (R + B) planes zero-filled on the full grid,
 *   multiplied by a 2D separable Hann window.
 *   Band filters: Exact v1 brickwall annuli (REF 0.05-0.10, B2 0.15-0.25 cyc/sensor px) inside quincunx diamond.
 *   Spatial cross products: P_band(y, x) = (H * W) * g_band(y, x) * rb_band(y, x) via 2 forward RFFTs and 4 inverse IRFFTs.
 *   Spatial integration over edge mask M intersected with analysis zone.
 *   Noise variance scaling: gamma(M) = sum_{x in M} w(x)^4 / sum_x w(x)^4.
 *   Gated detection SNRs: z_B2 = S_B2(M) / sqrt(gamma * vpb * n_B2), z_REF = S_REF(M) / sqrt(gamma * vpb * n_REF).
 *   Fallback rule: if |M \cap zone| < 16 px or the Hann-weighted coverage gamma (sum of w^4 over M \cap zone / sum of w^4 over the window) < 0.02, falls back to evaluating the entire zone.
 *   Posterior: v1 Bayesian posterior on r2 = log10(max(S_B2, 1e-3|S_REF|) / S_REF) shrunk by z_B2, z_REF.
 * Exact Parseval identity: when unmasked over the full window, S_band matches Fourier v1 identically.
 */
#define SHARP_RAWCROSS_VERSION 1

typedef struct sharp_raw_gated_cross {
    int version;        /* SHARP_RAWCROSS_VERSION */
    int width, height;  /* analysed window: the input size rounded down to even */
    double lum_r2post;  /* posterior log10(S_B2 / S_REF) shrunk toward prior (-1.5) by gated noise variance */
    double lum_z2_log10;/* log10(max(z_b2, 0.3)) */
    double z_b2, z_ref; /* gated detection SNRs: S_band(M) / sqrt(gamma * vpb * n_band) */
    double s_b2, s_ref; /* gated cross-spectrum spatial sums sum_{M} P_band(y, x) */
    double r2;          /* log10(max(s_b2, 1e-3 |s_ref|) / s_ref), NaN when s_ref <= 0 */
    double n_b2, n_ref; /* frequency cells of full spectrum inside each band */
    double gamma;       /* noise variance scaling: sum_{M} w^4 / sum_{window} w^4 */
    int mask_px;        /* pixels evaluated in mask */
    int fallback; /* 1 if fallback engaged (|M \cap zone| < 16 px or weighted coverage gamma < 0.02), 0 otherwise */
    double mean[4]; /* plane means above black, R, G1, G2, B (DN) */
    double noise[4]; /* model noise power per cell of each plane, (a max(mean, 0) + ob_var) w2 / 4 */
    double a; /* noise slope a used */
    double w2, w4; /* window sums sum w^2, sum w^4 */
    double fft_ms; /* wall time of transforms (ms) */
    double total_ms; /* wall time of the call (ms) */
    double reserved[8];
} sharp_raw_gated_cross;

/* RAW Edge Gated Cross (Spike S2) on a Bayer mosaic window (IC_U16, IC_CFA_RGGB) */
SHARP_API ic_status sharp_raw_mosaic_gated_cross(const ic_image *win, int32_t cfa, const double black[4],
                                                 const double ob_var[4], double iso, const sharp_raw_noise *noise,
                                                 const ic_box *zone, const uint8_t *mask, ptrdiff_t stride_mask,
                                                 sharp_raw_gated_cross *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_RAWCROSS_H */
