/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Band Ladder zone features. Included by sharp.h; also usable alone. */
#ifndef SHARP_BANDLADDER_H
#define SHARP_BANDLADDER_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Band Ladder
 * The five spatial-frequency octave energies of the two green planes of a RAW Bayer window, with the signal level of
 * the zone: the raw features of a burst-relative blur reading for the extreme-noise regime. The window is 272 x 272
 * plane px (544 x 544 sensor px); the zone is its middle 144 x 144 plane px, 64 plane px of margin around it.
 *   1 planes    G1 and G2 of the top-left 544 x 544 sensor px of the window, 272 x 272 samples each, black subtracted
 *               (the black of the plane)
 *   2 sum       S = G1 + G2 moved onto the G1 positions by the Fourier shift exp(-2 pi i u . delta), delta = half the
 *               offset of G2 from G1 in plane px (real FFT of both planes, numpy fftfreq / rfftfreq frequencies)
 *   3 pattern   the row means and the column means of S are removed, the overall mean is kept (twice, as the numpy
 *               expression S - row mean - column mean + 2 mean)
 *   4 levels    six Gaussian levels of S, sigma 0.5, 1, 2, 4, 8, 16 plane px (taps to a radius of ceil(4 sigma),
 *               normalised, centred at index 0; circular convolution by FFT, exact in the zone because the margin
 *               exceeds every radius)
 *   5 octaves   band k = level k - level k + 1, k = 0 .. 4; E[k] = mean of band k squared over the zone (DN^2)
 *   6 signal    m = zone mean of S / 2; mloc = zone mean of max(5 x 5 valid box mean of S / 2, 0) (DN above black)
 * Same definitions as Magpie's field/bandladder.py zone_features (the numpy reference), which it agrees with to double
 * precision. The calibration (white-noise gains of the octaves) and the reading itself stay with the caller. Every
 * camera quantity comes from the caller (the black levels). The call keeps no state. */
#define SHARP_BANDLADDER_VERSION 1

#define SHARP_BL_OK 0        /* E, mloc and m are valid */
#define SHARP_BL_TOO_SMALL 1 /* the window is under 544 sensor px a side: no reading */

typedef struct sharp_raw_band_ladder {
    int version;     /* SHARP_BANDLADDER_VERSION */
    int state;       /* SHARP_BL_* */
    double E[5];     /* octave mean squares over the zone, DN^2; NaN unless state is SHARP_BL_OK */
    double mloc;     /* zone mean of the clipped 5 x 5 local signal, DN; NaN likewise */
    double m;        /* zone mean signal above black, DN; NaN likewise */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_raw_band_ladder;

/* Band Ladder zone features of a Bayer mosaic window (IC_U16; cfa as SHARP_CFA_*, the red photosite of the top-left
 * 2 x 2). black: black levels in plane order R, G1, G2, B (finite). A window under 544 sensor px a side is not an
 * error: state SHARP_BL_TOO_SMALL. IC_E_ARG for a bad argument. */
SHARP_API ic_status sharp_raw_mosaic_band_ladder(const ic_image *win, int32_t cfa, const double black[4],
                                                 sharp_raw_band_ladder *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_BANDLADDER_H */
