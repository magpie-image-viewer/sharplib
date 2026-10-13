/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Green Detail. Included by sharp.h; also usable alone. */
#ifndef SHARP_GREENDETAIL_H
#define SHARP_GREENDETAIL_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Green Detail
 * The noise-debiased in-band fine-detail power of the two green planes of a RAW Bayer window, in units of its own
 * noise power (gd_z). It is a blur reading: blur lowers the in-band power of the scene while the noise power is known.
 *   1 planes    G1 and G2 of the window, each cut to (height / 2 - 1) x (width / 2 - 1) samples, black subtracted
 *               (the black of the plane); G2 sits half a plane px from G1
 *   2 shift     G2 is moved onto the G1 positions by a half-px Lanczos-windowed sinc (8 taps each side, reflect
 *               padding, one axis after the other); S = G1 + G2 shifted
 *   3 high-pass hp(S) = S minus its Gaussian blur (sigma 1 plane px, radius 3, reflect padding): the in-band detail
 *   4 noise     each sample has variance v = a m + b (DN^2; m the signal above black, the 5 x 5 box mean of S / 2 cut
 *               at 0; a the shot slope, b the green read variance), so hp(S) has noise variance
 *               var_hp = v (1 + gs) g_hp (gs the variance gain of the shift, g_hp that of the high-pass)
 *   5 clipping  px with no G1 or G2 sample above 0.9 (white - black) within a 9 x 9 neighbourhood; white - black is
 *               the white level minus the largest black. No rule when white <= 0
 *   6 tiles     after cutting `margin` plane px from every side (the filters' reach), the interior goes into
 *               16 x 16 tiles; a tile counts when more than half of it is free of clipping; at least 4 count
 *               gd_z = mean(hp(S)^2 - var_hp) / mean(var_hp) over the counted tiles' clean px
 * Same definitions as Magpie's field/regdetail.py green_detail (the numpy reference), which it agrees with to double
 * precision. Every camera quantity comes from the caller (black levels, white level and the noise line). The call
 * keeps no state. */
#define SHARP_GREENDETAIL_VERSION 1

#define SHARP_GD_OK 0       /* gd_z is valid */
#define SHARP_GD_NO_MODEL 1 /* a or b not finite, a < 0, or 1000 a + b <= 0: no debiasing, no reading */
#define SHARP_GD_FEW_TILES 2 /* fewer than 4 usable tiles (clipping, or an interior under 4 tiles) */

typedef struct sharp_raw_green_detail {
    int version;     /* SHARP_GREENDETAIL_VERSION */
    int state;       /* SHARP_GD_* */
    int tiles;       /* counted 16 x 16 tiles (0 when the model is missing) */
    int tiles_total; /* tiles of the interior */
    double gd_z;     /* the reading, dimensionless; NaN unless state is SHARP_GD_OK */
    double e_s;      /* mean of hp(S)^2 minus the noise power over the counted px, DN^2; NaN likewise */
    double var_hp;   /* mean noise power of hp(S) over the counted px, DN^2; NaN likewise */
    double ok_share; /* counted px / px of the interior; 0 when the model is missing */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_raw_green_detail;

/* Green Detail of a Bayer mosaic window (IC_U16; cfa as SHARP_CFA_*, the red photosite of the top-left 2 x 2, which
 * must be at an even sensor row and column of the sensor for the usual phase). black: black levels in plane order R,
 * G1, G2, B (finite); a, b: the noise line var = a m + b (non-finite a or b is not an error: state NO_MODEL); white:
 * white level (<= 0: no clipping rule); margin: plane px cut off every side after filtering (>= 0, and the interior
 * must hold at least one plane px). IC_E_SMALL when a plane is under 32 samples a side; IC_E_ARG for a bad argument. */
SHARP_API ic_status sharp_raw_mosaic_green_detail(const ic_image *win, int32_t cfa, const double black[4], double a,
                                                  double b, double white, int32_t margin, sharp_raw_green_detail *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_GREENDETAIL_H */
