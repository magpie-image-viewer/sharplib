/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: RAW Edge Width. Included by sharp.h; also usable alone. */
#ifndef SHARP_RAWEDGE_H
#define SHARP_RAWEDGE_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ RAW Edge Width
 * The blur of the edges inside a RAW Bayer window, read from its two green planes. An edge's width is a property of
 * the scene and the optics, not of the noise: G1 and G2 see the same scene half a pixel apart with independent noise,
 * so the cross products of their gradients at three scales (0.6, 1.5 and 3.0 half-resolution px) hold only signal,
 * and the ratio of their energies gives the Gaussian-equivalent blur sigma s of the edge in sensor px.
 *   1 mask      per-plane gradient z (Gaussian derivative, scale 1.5) against the noise model var = a m + b (a the
 *               shot slope, b the read variance of the plane, m the other green plane's local mean); the lowest of
 *               the thresholds 3, 3.25, 3.5, 4, 4.5, 5 at which the opposed-direction count is at most 5 % of the
 *               aligned count; the core is where both planes pass it and the gradients agree within 30 degrees; the
 *               band is the core dilated by 5 half px. State none (fewer than 20 core px, or no threshold passes),
 *               texture (the core takes more than half of the zone) or edge. The zone is the window less 8 half px on
 *               every side, less the saturation exclusion (every pixel within 9 half px of a sample at or above
 *               (white - black) - 3 sqrt(a (white - black) + b) in any plane)
 *   2 energy    cross-gradient products at the three scales, summed over the band per 16 x 16 block
 *   3 solve     L1 = ln(E_f / E_m) goes through a table of noise-free steps to s; L2 = ln(E_m / E_c) gives the
 *               exponent p of the edge profile (0.5 to 2), which corrects L1; the energies must fall in the order
 *               E_f > E_m > E_c > 0, else the state is lowsnr
 *   4 jackknife leave one block out gives the standard error of log2 s (floor 0.03); x_e is minus the posterior mean
 *               of log2 s under the prior N(0.365, 0.609^2) (empirical Bayes), so a sharper edge scores higher
 * Same definitions as Magpie's field/rawedge.py (the numpy reference), which it agrees with to float tolerance.
 * The planes are the four CFA planes of the window, each cut to (height / 2 - 1) x (width / 2 - 1) samples.
 * Every camera quantity comes from the caller: black levels, white level, shot slope a (DN^2 per DN above black) and
 * the plane read variances. The call keeps no state; its scratch is trimmed after a large window. */
#define SHARP_RAWEDGE_VERSION 1

#define SHARP_EDGE_NONE 0   /* no confirmed edge (too few core px, or no threshold passes, or too few blocks) */
#define SHARP_EDGE_TEXTURE 1 /* the core takes more than half of the zone */
#define SHARP_EDGE_EDGE 2
#define SHARP_EDGE_LOWSNR 3 /* the energies are out of order: noise dominates the band */

typedef struct sharp_raw_edge_width {
    int version;       /* SHARP_RAWEDGE_VERSION */
    int state;         /* SHARP_EDGE_* */
    int core;          /* confirmed core px (at the chosen threshold; 0 when no threshold passes) */
    int zone_px;       /* px of the zone */
    int sat_px;        /* px left out by the saturation rule (window-wide, margin included) */
    int blocks;        /* 16 x 16 blocks that hold band px (0 when no band) */
    double share;      /* core share of the zone */
    double x_e;        /* minus the shrunk log2 s (the Fusion input); NaN unless state is texture or edge */
    double s_hat;      /* the unshrunk s in sensor px; NaN likewise */
    double se;         /* jackknife standard error of log2 s; NaN likewise */
    double p;          /* edge-profile exponent; NaN likewise */
    double t;          /* chosen z threshold; NaN when none passes */
    double total_ms;   /* wall time of the call */
    double reserved[4];
} sharp_raw_edge_width;

/* RAW Edge Width of a Bayer mosaic window (IC_U16; cfa as SHARP_CFA_*, the red photosite of the top-left 2 x 2).
 * black: black levels in plane order R, G1, G2, B; ob_var: read variances of the four planes in the same order;
 * a: shot slope, finite and > 0; white: white level. IC_E_SMALL when a plane is under 32 samples a side. */
SHARP_API ic_status sharp_raw_mosaic_edge_width(const ic_image *win, int32_t cfa, const double black[4],
                                                const double ob_var[4], double a, double white,
                                                sharp_raw_edge_width *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_RAWEDGE_H */
