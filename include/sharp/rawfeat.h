/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: RAW luminance features. Included by sharp.h; also usable alone. */
#ifndef SHARP_RAWFEAT_H
#define SHARP_RAWFEAT_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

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

/* The built-in noise table: writes min(cap, n) entries to iso and a (either may be NULL when cap is 0) and
 * sets *n_out to n, the number of entries of the table (cap 0 queries the size). IC_E_ARG for a negative cap. */
SHARP_API ic_status sharp_raw_noise_table(int32_t cap, double *iso, double *a, int32_t *n_out);
/* a(ISO) of table (NULL: the built-in one) into *out; NaN for a NaN iso. An invalid table is IC_E_ARG and *out
 * is NaN. */
SHARP_API ic_status sharp_raw_noise_a(double iso, const sharp_raw_noise *table, double *out);
/* Read-noise variance of the R, G1, G2, B planes of an optical-black strip (ob: IC_U16, IC_CFA_RGGB, a Bayer
 * mosaic with its row stride in elements; cfa: the phase of its top-left pixel): per plane, the column means
 * are removed and the population variance of the rest is taken. width and height >= 2, else IC_E_SMALL. */
SHARP_API ic_status sharp_raw_ob_variance(const ic_image *ob, int32_t cfa, double var[4]);
/* lum_r2post, lum_z2_log10 and diagnostics of one RAW window.
 *   win:     IC_U16, IC_CFA_RGGB Bayer mosaic (row stride in elements, negative accepted); an odd last row
 *            or column is ignored.
 *   cfa:     CFA phase of win's top-left pixel (SHARP_CFA_*).
 *   black:   black level per plane, R, G1, G2, B (DN).
 *   ob_var:  read-noise variance per plane, R, G1, G2, B (DN^2), e.g. from sharp_raw_ob_variance.
 *   iso:     ISO speed (finite, > 0).
 *   noise:   noise table, or NULL for the built-in one.
 *   threads: <= 0: all cores, at most 4 (one per plane transform, and only for windows large enough to gain);
 *            n >= 1: at most min(n, 4); 1 = the calling thread only.
 * A window under 8 x 8 px (after rounding to even) returns IC_E_SMALL with out->width, height and
 * version set and every feature NaN. Each calling thread keeps up to 16 MB of scratch between calls
 * (larger windows free theirs on return). */
SHARP_API ic_status sharp_raw_lum_features(const ic_image *win, int32_t cfa, const double black[4],
                                           const double ob_var[4], double iso, const sharp_raw_noise *noise,
                                           int32_t threads, sharp_rawfeat *out);

#ifdef __cplusplus
}
#endif
#endif
