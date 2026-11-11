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
 * a * max(mean, 0) + ob_var, with a the caller's: a noise table (sharp_raw_noise, interpolated linearly
 * in ISO, clamped outside it; a one-entry table is a constant) or, for a frame, the a that
 * sharp_raw_noise_frame measures. The library carries no body or ISO table of its own.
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

/* Noise table a(ISO) supplied by the caller: n >= 1 entries, iso strictly increasing, all finite. */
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

/* a(ISO) of table into *out; NaN for a NaN iso. A NULL or invalid table is IC_E_ARG and *out is NaN. */
SHARP_API ic_status sharp_raw_noise_a(double iso, const sharp_raw_noise *table, double *out);

/* ------------------------------------------------------------------ per-frame noise model (Frame Noise)
 * var = a * m + b per green plane, m the plane mean above black in DN. b is the caller's (the Dark Strip
 * variance, sharp_raw_ob_variance). a is estimated from the frame: the quincunx residual D = G1 - mean of the
 * four diagonal G2 neighbours has variance 1.25 sigma^2 for white noise; D is cut into 32 x 32 plane-pixel tiles;
 * a tile is dropped when it holds a clipped pixel (a pixel at or above white, or at a pile-up of the band's
 * maximum code above half of white), has a mean above 0.6 (white - black) or below 20 DN, or meets the exclusion
 * rectangle. The usable tiles go into 16 log-spaced bins of their mean (at least 8 tiles each); the lower quartile
 * of tile variance / 1.25 of a bin, divided by the lower quartile of the same statistic of simulated white noise
 * (a property of the estimator), follows a m + b_G; a is the weighted least-squares slope through the origin
 * after subtracting b_G = (b_G1 + b_G2) / 2 (weights n / q^2). The lower quartile keeps the estimate off textured
 * tiles. status SHARP_NF_OK, or why no a: too few tiles or bins. */
#define SHARP_NOISE_FRAME_VERSION 1
#define SHARP_NOISE_FRAME2_VERSION 2 /* the version field of a sharp_raw_noise_frame2 result (same struct) */
#define SHARP_NF_OK 0
#define SHARP_NF_FEW_TILES 1 /* fewer than 8 usable tiles */
#define SHARP_NF_FEW_BINS 2  /* fewer than 2 bins with 8 tiles */

typedef struct sharp_noise_frame {
    int version; /* SHARP_NOISE_FRAME_VERSION */
    int status;  /* SHARP_NF_* */
    int n_tiles; /* tiles that passed the clip and exclusion tests */
    int n_bins;  /* bins used in the fit */
    double a;    /* DN^2 per DN of signal above black; NaN unless status is SHARP_NF_OK */
    double a_se; /* standard error of a from the scatter of the bins around the fit */
    double resid; /* weighted rms residual of the fit, sqrt(s2) (DN^2) */
    double
        contam; /* median over bins of (q10 / q25) over its white-noise value: above 1 = texture reaches the quartile */
    double b_g; /* (b_G1 + b_G2) / 2 used (DN^2) */
    double m_lo, m_hi; /* smallest and largest bin median of the mean (DN) */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_noise_frame;
/* Read-noise variance of the R, G1, G2, B planes of an optical-black strip (ob: IC_U16, IC_CFA_RGGB, a Bayer
 * mosaic with its row stride in elements; cfa: the phase of its top-left pixel): per plane, the column means
 * are removed and the population variance of the rest is taken. width and height >= 2, else IC_E_SMALL. */
SHARP_API ic_status sharp_raw_ob_variance(const ic_image *ob, int32_t cfa, double var[4]);

/* Dark Strip of a frame (Magpie field/rawfeat.py _band: ob_measure, settle_rows, ob_measure again on the settled rows),
 * measured on mosaic rows the caller has read from sensor column 0. The constants are the caller's (sharp_ob_params,
 * names as in rawfeat.py). Method, per ob_measure: the mean of every column pair over the rows gives a profile; the
 * reference dark level is the median of the pairs from margin - ref0 to margin - ref1 and its noise the median
 * pair-to-pair step (x 1.048); the first two pairs past the reference by more than T = max(step_min, 6 s) mark the lit
 * edge; the strip is (inset0, edge - guard), at most margin - inset1, even; the black level is the per-plane mean of the
 * strip columns at the level next to the edge. settle_rows drops the leading block-row blocks whose mean lies more
 * than settle_k standard errors from the median of the later half; when it drops rows and band_min rows are left, the
 * measurement is repeated on them. Integer sums are exact and the scatter uses numpy's pairwise sum, so every output
 * equals the numpy reference. */
#define SHARP_OB_MEASURE_VERSION 1
#define SHARP_OB_KIND_OK 0
#define SHARP_OB_KIND_NARROW 1
#define SHARP_OB_KIND_UNMEASURABLE 2
#define SHARP_OB_WHY_NONE 0
#define SHARP_OB_WHY_MARGIN_NARROW 1 /* the margin is too narrow for a min_w strip */
#define SHARP_OB_WHY_NO_COVER 2 /* the rows read do not cover the margin + scan_past columns, or under 4 rows */
#define SHARP_OB_WHY_NOT_FLAT 3 /* no flat dark level near the margin's inner edge */
#define SHARP_OB_WHY_BLACK_NARROW 4 /* the dark area ends too early for a black level (edge set) */
#define SHARP_OB_WHY_STRIP_NARROW 5 /* black measured, but the strip is under min_w columns (cols unset) */
typedef struct sharp_ob_params {
    int32_t inset0,
        inset1; /* OB_INSET: the first inset0 columns are skipped; the strip ends inset1 before the margin */
    int32_t min_w; /* OB_MIN_W: columns the read-noise strip needs */
    int32_t guard; /* OB_GUARD: columns kept between the strip and the lit edge */
    int32_t scan_past; /* OB_SCAN_PAST: the edge search reaches margin + scan_past */
    int32_t ref0, ref1; /* OB_REF: reference columns margin - ref0 .. margin - ref1 */
    int32_t black_min_w; /* OB_BLACK_MIN_W: columns the black level needs */
    int32_t block; /* OB_BLOCK: rows per block of the settling profile */
    int32_t band_min; /* OB_BAND_MIN: fewest settled rows a measurement may rest on */
    double settle_k; /* OB_SETTLE_K: standard errors a settled block may lie off */
    double step_min; /* OB_STEP_MIN: smallest column-mean step that counts (DN) */
} sharp_ob_params;
typedef struct sharp_ob_measure {
    int32_t version; /* SHARP_OB_MEASURE_VERSION */
    int32_t kind; /* SHARP_OB_KIND_* */
    int32_t why; /* SHARP_OB_WHY_* */
    int32_t has_black; /* black and black_cols are set */
    int32_t has_cols; /* cols is set */
    int32_t cols[2]; /* read-noise strip columns [x0, x1) */
    int32_t black_cols[2]; /* black-level columns [x0, x1) */
    int32_t edge; /* first lit column found (the margin when none), -1 when not reached */
    int32_t skip; /* leading rows left out (a multiple of block) */
    double black[4]; /* R, G1, G2, B mean of the black-level columns (DN) */
    double reserved[4];
} sharp_ob_measure;
/*   m:    IC_U16, IC_CFA_RGGB Bayer mosaic of some rows from sensor column 0 (row stride in elements).
 *   cfa:  phase of m's top-left pixel (SHARP_CFA_*).
 *   left_margin: the decoder's first light-sensitive column (> 0). */
SHARP_API ic_status sharp_raw_ob_measure(const ic_image *m, int32_t cfa, int32_t left_margin, const sharp_ob_params *p,
                                         sharp_ob_measure *out);
/* lum_r2post, lum_z2_log10 and diagnostics of one RAW window.
 *   win:     IC_U16, IC_CFA_RGGB Bayer mosaic (row stride in elements, negative accepted); an odd last row
 *            or column is ignored.
 *   cfa:     CFA phase of win's top-left pixel (SHARP_CFA_*).
 *   black:   black level per plane, R, G1, G2, B (DN).
 *   ob_var:  read-noise variance per plane, R, G1, G2, B (DN^2), e.g. from sharp_raw_ob_variance.
 *   iso:     ISO speed (finite, > 0).
 *   noise:   noise table (required; a one-entry table is a constant a).
 *   threads: <= 0: all cores, at most 4 (one per plane transform, and only for windows large enough to gain);
 *            n >= 1: at most min(n, 4); 1 = the calling thread only.
 * A window under 8 x 8 px (after rounding to even) returns IC_E_SMALL with out->width, height and
 * version set and every feature NaN. Each calling thread keeps up to 16 MB of scratch between calls
 * (larger windows free theirs on return). */
SHARP_API ic_status sharp_raw_lum_features(const ic_image *win, int32_t cfa, const double black[4],
                                           const double ob_var[4], double iso, const sharp_raw_noise *noise,
                                           int32_t threads, sharp_rawfeat *out);
/* Frame Noise: a of one frame from a band of its mosaic.
 *   band:    IC_U16, IC_CFA_RGGB Bayer mosaic (row stride in elements); an odd last row or column is ignored.
 *            A band of 1024 sensor rows by the lit width is enough.
 *   cfa:     CFA phase of band's top-left pixel (SHARP_CFA_*).
 *   black:   black level per plane, R, G1, G2, B (DN); white: the white level (DN).
 *   ob_var:  read-noise variance per plane (DN^2), from sharp_raw_ob_variance; only G1 and G2 are used.
 *   exclude: NULL, or 4 ints {x0, y0, x1, y1} in plane pixels (half the sensor px, from the band's top-left): tiles
 *            that touch the rectangle are left out (the AF window plus a margin).
 * Needs a band of at least 66 x 66 plane px, else IC_E_SMALL (out->status SHARP_NF_FEW_TILES). */
SHARP_API ic_status sharp_raw_noise_frame(const ic_image *band, int32_t cfa, const double black[4], double white,
                                          const double ob_var[4], const int32_t *exclude, sharp_noise_frame *out);
/* sharp_raw_noise_frame with the slope refined: same arguments and struct (version SHARP_NOISE_FRAME2_VERSION). The first
 * estimator pairs each bin's lower quartile of the tile variances with its median tile mean; the variance rises with the
 * mean inside a bin, so a reads low (1 % for tile means over a 10x range, 4 % over 160x, synthetic). Here, after the first
 * fit, each bin is re-read twice from the lower quartile of the mean-free ratio v / (a m + b_G), scaled back at the bin's
 * median mean, and the line refitted; contam is the same ratio of quantiles of that mean-free ratio. */
SHARP_API ic_status sharp_raw_noise_frame2(const ic_image *band, int32_t cfa, const double black[4], double white,
                                           const double ob_var[4], const int32_t *exclude, sharp_noise_frame *out);

#define SHARP_EMPTY_TARGET_VERSION 1
/* The Empty Target reading of one target window (Magpie field/emptytarget.py measure): the variance of the structure the
 * two green planes share in the coarse, mid and fine bands (DN^2), the bins per band, the plane pixel count, the window
 * factor kappa and the mean level above black (DN). s[k] is NaN when band k has no bin. */
typedef struct sharp_empty_target {
    int32_t version; /* SHARP_EMPTY_TARGET_VERSION */
    int32_t nb[3]; /* FFT bins per band */
    double s[3]; /* band sums, coarse mid fine */
    double n_px; /* green-plane pixels (rows / 2 * cols / 2) */
    double kappa; /* sqrt(N sum w^4 / (sum w^2)^2) of the actual window */
    double m; /* mean level above black, DN */
} sharp_empty_target;
/* win: IC_U16, IC_CFA_RGGB mosaic, cfa: phase of its top-left pixel (SHARP_CFA_*), black: R, G1, G2, B (only G1 and G2
 * are read). mask: NULL, or an IC_U8 IC_GREY image on the green-plane grid (at least rows / 2 x cols / 2; nonzero = in the
 * target ROI) that weights the window (blurred by a 4 px box) and the plane fit. Returns IC_E_SMALL (out->version set,
 * the rest zero) when the window is under 32 green-plane px a side or the mask covers under 32 x 32 px: the rule abstains. */
SHARP_API ic_status sharp_raw_empty_target(const ic_image *win, int32_t cfa, const double black[4],
                                           const ic_image *mask, sharp_empty_target *out);

#define SHARP_EMPTY_TARGET2_VERSION 2
/* sharp_empty_target plus the two level moments the exact noise-only SD of a band sum needs. With noise var = a l + b that
 * follows the local level l, the band sum's SD is kappa sqrt(a^2 s4 + 2 a b m4 + b^2) sqrt(nb) / N; kappa (a m + b) sqrt(nb)
 * / N, the level taken at its mean, is too small on a window that holds dark and bright parts. l: the 8 x 8 green-plane box
 * mean of (G1 + G2) / 2 above black, not below 0; the weights are w^4 of the actual window. Same arguments, statuses and
 * common fields as sharp_raw_empty_target. */
typedef struct sharp_empty_target2 {
    int32_t version; /* SHARP_EMPTY_TARGET2_VERSION */
    int32_t nb[3]; /* FFT bins per band */
    double s[3]; /* band sums, coarse mid fine */
    double n_px; /* green-plane pixels (rows / 2 * cols / 2) */
    double kappa; /* sqrt(N sum w^4 / (sum w^2)^2) of the actual window */
    double m; /* mean level above black, DN */
    double m4; /* sum w^4 l / sum w^4, DN */
    double s4; /* sum w^4 l^2 / sum w^4, DN^2 */
} sharp_empty_target2;
SHARP_API ic_status sharp_raw_empty_target2(const ic_image *win, int32_t cfa, const double black[4],
                                            const ic_image *mask, sharp_empty_target2 *out);

#ifdef __cplusplus
}
#endif
#endif
