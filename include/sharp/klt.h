/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Point Trails and Motion Blobs. Included by sharp.h; also usable alone. */
#ifndef SHARP_KLT_H
#define SHARP_KLT_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Point Trails and Motion Blobs (prototype): a multi-frame pyramidal Lucas-Kanade (KLT) point tracker with a
 * background fit per frame step and a grouping of the points that move against the background (src/klt_core.cpp).
 * Does not touch SHARP_VERSION; absent in older libraries: a caller probes the symbol (sharp_klt_open).
 *   The caller opens a tracker for frames of one size and pushes the grey frames of a burst in order. The
 *   tracker reduces each frame by `reduce`, tracks Shi-Tomasi corners (one per `cell` bucket, so the points
 *   cover the frame) from frame to frame with forward-backward checking, and seeds each step with the global
 *   shift hypotheses: the strongest phase-correlation peaks of the pair plus the zero shift (a subject held
 *   still by the pan). Empty buckets are re-seeded on every frame. Per step a RANSAC affine fit of the
 *   tracked points is the background; the rest of the points keep their residual motion against it.
 *   sharp_klt_finish groups the points whose residual motion is consistent over several frames (position and
 *   residual velocity) into blobs with ids that are stable across frames. All lengths below and in the
 *   results are input px (the pushed frame's px) unless a field says otherwise; velocities are px per frame
 *   step. Not thread safe per handle; handles are independent. */
#define SHARP_KLT_VERSION 1
#define SHARP_KLT_MAX_SEEDS 4
typedef struct sharp_klt sharp_klt;

typedef struct sharp_klt_params {
    int reduce; /* working scale: the input is reduced by this factor (1, 2 or 4; default 2) */
    int cell; /* bucket side, input px (>= 8; default 32) */
    int win; /* Lucas-Kanade window side on the working frame, odd (7..31; default 15) */
    int levels; /* pyramid levels (1..6; default 4) */
    float min_eig; /* Shi-Tomasi: smallest accepted minimum eigenvalue of the mean structure tensor (default 3) */
    float fb_max; /* forward-backward error limit, working px (default 2.5) */
    float res_max; /* residual limit (RMS of the mean-free window difference, grey levels; default 40) */
    int seeds; /* phase-correlation peaks used as seeds (0..3; default 3), the zero shift is always added */
    int try_all; /* 1: every seed is tried for every point and the lowest residual wins; 0: seeds are tried in order
                    (strongest peak, zero shift, other peaks) until one passes (default 0) */
    int ransac; /* RANSAC iterations of the background fit (default 150) */
    float tau0; /* background inlier distance, working px, before the speed term (default 1.2) */
    float tau_rel; /* the inlier distance grows by this share of the median displacement (default 0.03) */
    int edge; /* points closer than this to a frame edge are not grouped, input px (default 40) */
    int hwin; /* residual velocity of a point at frame f is its mean over the steps f - hwin .. f + hwin - 1 (default 2) */
    int min_steps; /* steps that mean needs (default 1) */
    float vmin; /* least mean residual speed of a moving point, input px per step (default 2) */
    float outfrac; /* share of the steps in which the point must be outside the background inlier distance (0.6) */
    float link; /* two moving points are neighbours within this distance, in cells (default 2.2) */
    float link_dv; /* ... and when their velocities differ by less than max(2 px, link_dv x the larger speed) (0.35) */
    int min_pts; /* points a blob needs (default 3) */
    float max_area; /* a blob whose box covers more than this share of the frame is dropped (default 0.45) */
    int gap; /* an id survives this many frames without a blob (default 1) */
} sharp_klt_params;

typedef struct sharp_klt_info {
    int frames; /* frames pushed */
    int tracks; /* point tracks (each new point of a re-seeded bucket is a new track) */
    int blobs; /* blob records (one per blob per frame) */
    float ms_track; /* total time of the pushes (pyramids, seeds, tracking, background fits, re-seeding) */
    float ms_blobs; /* time of sharp_klt_finish */
} sharp_klt_info;

/* one background fit: the step from frame s to frame s + 1 (frames - 1 of them) */
typedef struct sharp_klt_step {
    float a[6]; /* affine, input px: x' = a0 x + a1 y + a2, y' = a3 x + a4 y + a5 (identity when !ok) */
    float bgx, bgy; /* the background displacement at the frame centre */
    int ok; /* 1 when the fit had enough points */
    int npts, ninl; /* tracked points of the step, background inliers */
    int nseed; /* seeds used */
    float seed_x[SHARP_KLT_MAX_SEEDS], seed_y[SHARP_KLT_MAX_SEEDS]; /* the seed shifts, input px */
    float ms; /* time of the step including the frame's pyramid */
} sharp_klt_step;

/* one blob in one frame */
typedef struct sharp_klt_blob {
    int frame; /* frame index (0-based) */
    int id; /* stable id (1, 2, ...) across frames */
    float x0, y0, x1, y1; /* box, input px */
    int npts; /* moving points inside */
    float vx, vy; /* mean residual velocity against the background, input px per step */
    float ax, ay; /* mean velocity in the image: the residual plus the background displacement at the blob */
    int age; /* frames this id has been seen up to and including this one */
    int life; /* frames this id is seen in all */
    int held; /* 1 when the blob stays near its image position while the background moves (|a| < 0.35 |v|) */
} sharp_klt_blob;

SHARP_API int sharp_klt_version(void);
SHARP_API void sharp_klt_params_default(sharp_klt_params *p);

/* sharp_klt_open: a tracker for width x height grey frames; params NULL = defaults. Returns SHARP_OK and a
 * handle in *out (free it with sharp_klt_close), SHARP_E_ARG, SHARP_E_SMALL (a frame under 8 cells wide or
 * high on the working scale) or SHARP_E_NOMEM. */
SHARP_API int sharp_klt_open(int width, int height, const sharp_klt_params *params, sharp_klt **out);

/* sharp_klt_push: the next frame (uint8 grey, row stride `stride` bytes, may be negative). Returns SHARP_OK,
 * SHARP_E_ARG (also after sharp_klt_finish) or SHARP_E_NOMEM. The first frame only seeds points. */
SHARP_API int sharp_klt_push(sharp_klt *k, const uint8_t *frame, ptrdiff_t stride);

/* sharp_klt_finish: group the points into blobs and fill *info. Needs at least 2 frames (SHARP_E_ARG
 * otherwise). No frame can be pushed afterwards. */
SHARP_API int sharp_klt_finish(sharp_klt *k, sharp_klt_info *info);

/* sharp_klt_get: copy the results out (after sharp_klt_finish; every pointer may be NULL to skip it).
 * x, y, res: tracks x frames floats, row-major by track (NaN where the track does not exist: before it
 *            started or after it was lost); x, y in input px (pixel centres), res the Lucas-Kanade residual
 *            (grey levels) of the step that reached the frame (0 on the first frame of a track);
 * blob:      tracks x frames ints: -1 no point, 0 background (or no moving evidence), -2 moving point that
 *            belongs to no blob, k > 0 the id of the blob the point is in;
 * steps:     frames - 1 records; blobs: info.blobs records, ordered by frame, then by id. */
SHARP_API int sharp_klt_get(const sharp_klt *k, float *x, float *y, float *res, int32_t *blob, sharp_klt_step *steps,
                            sharp_klt_blob *blobs);
SHARP_API void sharp_klt_close(sharp_klt *k);

#ifdef __cplusplus
}
#endif
#endif
