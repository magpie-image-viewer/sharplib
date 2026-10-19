/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Spectral Cutoff. Included by sharp.h; also usable alone. */
#ifndef SHARP_RAWCUTOFF_H
#define SHARP_RAWCUTOFF_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Spectral Cutoff
 * The highest spatial frequency at which the two green planes of a RAW Bayer window still share signal, read from
 * their cross spectrum (cut_i, cycles per sensor px, 0 .. 0.25). Blur takes the high frequencies out of the scene
 * while the noise of G1 and G2 is independent, so the cross spectrum's real part falls to zero where the scene ends.
 *   1 planes    G1 (the green on the red row) and G2, each (height / 2) x (width / 2) samples, black subtracted
 *               (the black of the plane)
 *   2 window    each plane loses its least-squares plane (the mean and a gradient) and is multiplied by a 2-D Tukey
 *               window of taper share 0.25. With a mask the window is also multiplied by the mask blurred by a 4 x 4
 *               box (edges clamped), and the plane is fitted with that weight (Empty Target, field/emptytarget.py)
 *   3 cross     X = F1 conj(F2) exp(+2 pi i f . d), d = (dy, dx) = (G2 minus G1 position) / 2 in plane px: G2 put
 *               on the G1 grid. Only the half plane fx > 0 is kept (the other half is the conjugate; counting both
 *               would double every bin) and the lines fy = 0 and fx = 0 are dropped (row and column pattern noise is
 *               shared by G1 and G2). f in cycles per SENSOR px = |f plane| / 2; bins above 0.25 are dropped
 *   4 bins      40 radial bins of width 0.25 / 40: S = sum Re X, V = sum (Im X)^2, n = bins. Under independent noise
 *               Re X and Im X have the same variance, so z = S / sqrt(V) is a signal-to-noise ratio that needs no
 *               noise model (the noise line a, b is not used; the arguments are kept for a later model)
 *   5 cutoff    the first run of bins from bin 2 (the first two lie inside the detrend and window footprint) with
 *               z >= 3; k is the first bin that fails. cut_i is the z = 3 crossing interpolated linearly between
 *               bin k - 1 and bin k; cut_run is the centre of bin k - 1. A run to the last bin gives 0.25. When bin
 *               2 already fails there is nothing to read: state NO_SIGNAL and cut_i is half the centre of bin 2
 * The window is the caller's: the call reads every plane px it is given (the integration spec,
 * notes/eagle/2026-10-20-cutoff-integration-review.md, has the caller crop a centred square of side
 * min(480, even floor of the short side) sensor px). The numpy reference is eagle's
 * notes/eagle/proto/2026-10-20-cutoff-spec-ref.py cut_i_reading. The call keeps no state. */
#define SHARP_RAWCUTOFF_VERSION 1
#define SHARP_CUT_BINS 40 /* radial bins over 0 .. 0.25 cycles per sensor px */

#define SHARP_CUT_OK 0        /* cut_i is a reading */
#define SHARP_CUT_NO_SIGNAL 1 /* bin 2 already below z = 3: cut_i is the floor value, not a reading */
#define SHARP_CUT_TOO_SMALL 2 /* a plane under 32 samples a side, or a mask covering under 32 x 32 plane px */

typedef struct sharp_raw_cutoff_result {
    int version;                /* SHARP_RAWCUTOFF_VERSION */
    int state;                  /* SHARP_CUT_* */
    int run_bins;               /* bins of the first run (k - 2); 0 for NO_SIGNAL and TOO_SMALL */
    int bins;                   /* SHARP_CUT_BINS */
    double cut_i;               /* cycles per sensor px, 0 .. 0.25; NaN when TOO_SMALL */
    double cut_run;             /* the bin-centre variant, likewise */
    double z_max;               /* the largest z over bins 2 .. 39; NaN when TOO_SMALL */
    double z_low;               /* mean z over bins 2 .. 5 (the low-frequency signal level); NaN when TOO_SMALL */
    double S[SHARP_CUT_BINS];   /* sum Re X per bin (unnormalised FFT scale); NaN when TOO_SMALL */
    double V
        [SHARP_CUT_BINS]; /* sum (Im X)^2 per bin; with S enough to redo the rule (z = S / sqrt(V)) at score time; NaN likewise */
    double z[SHARP_CUT_BINS]; /* z per bin, 0 for a bin with no samples; NaN when TOO_SMALL */
    int32_t n[SHARP_CUT_BINS]; /* half-plane FFT bins per radial bin */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_raw_cutoff_result;

/* Spectral Cutoff of a Bayer mosaic window (IC_U16; cfa as SHARP_CFA_*, the red photosite of the top-left 2 x 2).
 * black: black levels in plane order R, G1, G2, B (finite). a, b: the noise line var = a m + b (accepted so the call
 * has the shape of Empty Target; not used by this reading, NaN allowed). mask: optional bool image on the green-plane
 * grid ((height / 2) x (width / 2); non-zero = inside the target), row stride stride_mask in bytes of elements; NULL
 * for the whole window. A window or mask too small is not an error: state TOO_SMALL, status IC_OK. IC_E_ARG for a bad
 * argument. */
SHARP_API ic_status sharp_raw_cutoff(const ic_image *win, int32_t cfa, const double black[4], double a, double b,
                                     const uint8_t *mask, ptrdiff_t stride_mask, sharp_raw_cutoff_result *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_RAWCUTOFF_H */
