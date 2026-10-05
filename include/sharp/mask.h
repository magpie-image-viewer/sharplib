/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Mask-aware features. Included by sharp.h; also usable alone. */
#ifndef SHARP_MASK_H
#define SHARP_MASK_H

#include "core.h"
#include "model.h"
#include "debug.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Mask-aware sharpness features (Subject mode): the sharpness of the subject wherever the AF box sits.
 * gray: 8-bit luma, rows `stride` bytes apart; mask: width x height bytes (row stride = width), > 0 on
 * the subject (a detector's or the subject finder's mask). The same kernels as sharp_measure_u8 run on
 * the mask's band (the mask dilated by 8 px, so the outline counts): pixels outside the band feed no edge
 * and no outline point, and a 160 px tile of any of the 16 grids is measured only when at least half of
 * it lies in the band. The measured region is the band's bounding box plus the usual margin, clipped to
 * the image (no size cap: the whole subject is measured).
 *   *_all:   es_c50 / es_n50 over all measured tiles (mean over the grids of the per-grid median, as
 *            sharp_features) and ob_q25 over all outline points of the band.
 *   *_best:  the sharpest zone: per grid the block of 2 x 2 adjacent tiles (at least half of them
 *            qualifying) with the highest median es_c; es_c50_best / es_n50_best average the best blocks'
 *            medians over the grids; zone is the best block over all grids, in image pixels (x0, y0, x1,
 *            y1; all -1 when no block qualified); ob_q25_best is the outline blur of the points inside
 *            zone (NaN with fewer than 20 accepted or 50 candidate points there).
 *   tiles_q: the most tiles with an es_c value at any grid; tiles_total: the most tiles that met the
 *            coverage at any grid.
 * Features that could not be measured are NaN. Returns SHARP_OK, SHARP_E_SMALL when the band's bounding
 * box is under 32 px a side (an empty mask included), or another SHARP_E_* code.
 * Environment (tuning runs only): SHARP_MASK_ZONE (block side in tiles, 1-4), SHARP_MASK_COVER (0-1). */
typedef struct sharp_subject_features {
    float es_c50_best, es_n50_best, ob_q25_best; /* the sharpest zone of the subject */
    float es_c50_all, es_n50_all, ob_q25_all; /* all qualifying subject tiles */
    int tiles_q, tiles_total, zone[4]; /* zone: the sharpest zone, image px */
    float ms; /* time spent, ms */
} sharp_subject_features;

SHARP_API int sharp_measure_mask_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride, const uint8_t *mask,
                                    float iso, sharp_subject_features *out);

/* sharp_measure_mask_u8 with the debug kernel: the same features (bit for bit), and *dbg filled as by
 * sharp_measure_debug_u8 for the mask call's region: box = the band's bounding box (crop pixels), tiles =
 * only the tiles that met the coverage, points = the outline candidates of the band, features = the
 * kernel's box features on the band. Free with sharp_debug_free. */
SHARP_API int sharp_measure_mask_debug_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                          const uint8_t *mask, float iso, sharp_subject_features *out,
                                          sharp_debug *dbg);

/* Mask-aware features with occluder rejection (Subject mode, all tiles).
 * A foreground object in focus that crosses the subject (a leaf, twig, grass blade or fence wire in
 * front of a soft bird) puts sharp edges into the subject's band and lifts its tiles. With flags &
 * SHARP_MASK_REJECT, sharp coherent structure in a ring just outside the mask (the mask minus the
 * pixels marked in exclude) seeds; sharp coherent band samples near a seed are flagged as occluder
 * edges, and the flags then grow along their own edge line into the subject (same orientation within
 * 20 degrees, low-contrast gaps of up to 16 half-res samples bridged, at most 300 samples), so an
 * occluder crossing the whole subject is followed to its middle. A tile whose strongest candidates
 * (the top 10 % by gradient) are at least one quarter flagged is rejected, and outline points on or
 * next to a flagged sample are dropped. out then holds the features of the kept
 * tiles and points (*_all, and *_best / zone from kept tiles only; tiles_q counts kept tiles). When
 * every measured tile is rejected, the es_* features are NaN (the caller's "no edge"), unless flags &
 * SHARP_MASK_KEEP_ALL, which then keeps all tiles (outline points stay filtered).
 *   exclude: width x height bytes like mask, > 0 on mask pixels known not to be the subject (for
 *            example where another subject source disagrees near its outline), or NULL. Excluded
 *            pixels still count as mask for the band and the tiles, but act as outside for the ring
 *            the seeds come from, so an occluder in them is seeded.
 *   ex:      the counts and the features before rejection (always filled).
 *   tiles:   optional array of tiles_cap entries receiving every tile that met the coverage (image
 *            pixels; es_c NaN where the tile did not qualify; occ_frac NaN without rejection or
 *            without candidates); ex->n_tiles gives how many exist (entries beyond tiles_cap are not
 *            written).
 *   dbg:     optional, filled as by sharp_measure_mask_debug_u8; free with sharp_debug_free.
 * flags 0 and exclude NULL give exactly sharp_measure_mask_u8's features (bit for bit). */
#define SHARP_MASK_REJECT 1
#define SHARP_MASK_KEEP_ALL 2

typedef struct sharp_subject_features_ex {
    float es_c50_all_raw, es_n50_all_raw, ob_q25_all_raw; /* all tiles and points, before rejection */
    int tiles_q_raw; /* tiles_q before rejection */
    int tiles_measured; /* qualifying tiles (with es_c), summed over the grids */
    int tiles_rejected; /* of those, rejected as occluded (summed over the grids) */
    int n_tiles; /* tiles that met the coverage, summed over the grids (entries of tiles) */
    float reject_ms; /* time spent on the rejection maps, ms */
    int reserved[8];
} sharp_subject_features_ex;

typedef struct sharp_mask_tile {
    int grid; /* 0..15: the tile grid (x / y offset pair) */
    int box[4]; /* image px, x0, y0, x1, y1 */
    float es_c, es_n, cover; /* the tile's steepness (NaN: not qualifying) and band coverage */
    float occ_frac; /* share of flagged samples among its strongest candidates */
    int rejected; /* 1: rejected as occluded */
} sharp_mask_tile;

SHARP_API int sharp_measure_mask_ex_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                       const uint8_t *mask, const uint8_t *exclude, float iso, int flags,
                                       sharp_subject_features *out, sharp_subject_features_ex *ex,
                                       sharp_mask_tile *tiles, int tiles_cap, sharp_debug *dbg);

#ifdef __cplusplus
}
#endif
#endif
