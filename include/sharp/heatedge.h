/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: RAW Edge Width heat (the pixels and blocks behind the scalar). Included by sharp.h; also usable
 * alone. */
#ifndef SHARP_HEATEDGE_H
#define SHARP_HEATEDGE_H

#include "core.h"
#include "rawedge.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ RAW Edge Width heat
 * What RAW Edge Width (rawedge.h) measured, kept instead of thrown away: the core edge pixels of the mask and the
 * 16 x 16 plane-px blocks (32 x 32 sensor px) whose band sums make the scalar. It runs the very computation of
 * sharp_raw_mosaic_edge_width (the same code with a trace switched on), so x_e, s_hat, se, p, t and the counts equal
 * the scored ones bit for bit.
 *   core points  every px of the confirmed core at the chosen threshold, as the sensor position (x, y) in the window of
 *                its G1 sample (x = 2 j + origin_x, y = 2 i + origin_y for the plane px (i, j)); `block` is the index
 *                of the block that holds it
 *   blocks       every 16 x 16 plane-px block that holds band px (the core dilated by 5 half px): its origin in
 *                sensor px of the window, its band px count, the three band energies of the cross-gradient products
 *                (the sums the scalar is made of: the energies of the whole reading are the sums of these) and the
 *                blur read from that block alone, log2 s in sensor px with the edge-profile exponent p. A block whose
 *                energies alone are out of order (E_f > E_m > E_c > 0 fails) has status SHARP_HEAT_EDGE_BLOCK_UNSOLVED
 * A block value is the width of the block's mixed edges (every edge px of the band in it, weighted by its gradient
 * energy), not a width per px: a dot is drawn at its px position and takes the value of its block.
 * The scalar is recomputed from the blocks by adding E over the blocks, solving the sums, a leave-one-block-out
 * jackknife over the blocks, then the empirical-Bayes shrink (rawedge.h), which the call reports in x_e.
 * Output buffers belong to the caller; the call never allocates across the ABI. A null buffer with capacity 0 only
 * counts. The counts of the result say how many there are; `*_written` how many fit and were stored (the first ones in
 * scan order). The call keeps no state. */
#define SHARP_HEATEDGE_VERSION 1

#define SHARP_HEAT_EDGE_BLOCK_SOLVED 0
#define SHARP_HEAT_EDGE_BLOCK_UNSOLVED 1 /* the block's energies alone are out of order: log2_s and p are NaN */

typedef struct sharp_heat_edge_point {
    int32_t x, y;  /* sensor position of the G1 sample in the window, px */
    int32_t block; /* index into the block array; -1 when no block holds it (not seen for a valid reading) */
} sharp_heat_edge_point;

typedef struct sharp_heat_edge_block {
    int32_t x0, y0;  /* sensor position of the block's top-left G1 sample in the window, px; the block spans 32 px */
    int32_t band_px; /* band px in the block (1 to 256) */
    int32_t status;  /* SHARP_HEAT_EDGE_BLOCK_* */
    double log2_s;   /* log2 of the block's blur sigma in sensor px; NaN unless solved */
    double p;        /* edge-profile exponent of the block; NaN unless solved */
    double energy[3]; /* band sums of the cross-gradient products at scales 0.6, 1.5, 3.0 half px */
} sharp_heat_edge_block;

typedef struct sharp_heat_edge {
    int version;        /* SHARP_HEATEDGE_VERSION */
    int state;          /* SHARP_EDGE_* as the scored reading */
    int core;           /* confirmed core px, as sharp_raw_edge_width */
    int zone_px;        /* px of the zone */
    int sat_px;         /* px left out by the saturation rule */
    int blocks;         /* blocks that hold band px: the length of the block array when stored in full */
    int points_written; /* core points stored */
    int blocks_written; /* blocks stored */
    int origin_x;       /* sensor column of the G1 sample of plane px (0, 0) in the window (0 or 1) */
    int origin_y;       /* sensor row of the same (0 or 1) */
    int block_px;       /* side of a block in sensor px (32) */
    int pad;
    double share;       /* core share of the zone */
    double x_e;         /* minus the shrunk log2 s; NaN unless state is texture or edge */
    double s_hat;       /* the unshrunk s in sensor px; NaN likewise */
    double se;          /* jackknife standard error of log2 s; NaN likewise */
    double p;           /* edge-profile exponent; NaN likewise */
    double t;           /* chosen z threshold; NaN when none passes */
    double total_ms;    /* wall time of the call */
    double reserved[4];
} sharp_heat_edge;

/* RAW Edge Width heat of a Bayer mosaic window; arguments as sharp_raw_mosaic_edge_width. points (capacity
 * points_cap, in elements) and blocks (blocks_cap) receive the core points and the blocks; a null pointer needs a
 * capacity of 0. Points and blocks exist once a band does: for state texture, edge or lowsnr, and for state none when
 * the blocks were too few; for state none from too few core px or no threshold both counts are 0. The core count
 * `core` is the total of points; when it exceeds points_cap only the first points_cap are stored. IC_E_SMALL when a
 * plane is under 32 samples a side; IC_E_ARG for a bad argument. */
SHARP_API ic_status sharp_raw_mosaic_heat_edge(const ic_image *win, int32_t cfa, const double black[4],
                                               const double ob_var[4], double a, double white,
                                               sharp_heat_edge_point *points, int32_t points_cap,
                                               sharp_heat_edge_block *blocks, int32_t blocks_cap, sharp_heat_edge *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_HEATEDGE_H */
