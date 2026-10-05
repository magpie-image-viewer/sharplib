/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: RAW denoiser. Included by sharp.h; also usable alone. */
#ifndef SHARP_DENOISE_H
#define SHARP_DENOISE_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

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

#ifdef __cplusplus
}
#endif
#endif
