/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Point Runner (one-click point tracking of a burst). Included by sharp.h; also usable alone. */
/* DEPRECATED (2026-10-06): Magpie removed its Point Tracker, the only user of these exports, because its accuracy
 * was too low. The code stays as a research record; it gets no new features and may be removed in a later ABI.
 * New code should not use sharp_ptrack_*. */
#ifndef SHARP_PTRACK_H
#define SHARP_PTRACK_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Point Runner (research prototype, src/ptrack_core.cpp): the C++ port of Magpie's numpy point trackers of the
 * breakthrough rounds, in one pass with no Python per frame.
 *   M2  "KLT local vectors": the point moves by the median displacement of the KLT tracks (sharp_klt_* with
 *       default parameters on the 1/4 grey frames) within klt_rad x the width of it; fewer than min_tracks
 *       tracks: by the pan.
 *   H3  "H2 patch" (H3_r4_b4_n3_s32): an NCC search of the patch x patch template cut at the point (1/2 grey) in
 *       the next frame within +-search 1/2 px of a prediction: pan plus a blend of the local KLT motion against
 *       the pan and the mean of the last hist_n moves against the pan (weight n / (n + hist_w) for n tracks).
 *       The seed patch is looked for within seed_near of the result and taken when its score is at least
 *       seed_min and within seed_gap of the template's score (no drift away from the seed's appearance).
 *   LF  "Leapfrog Steering" (LF_ch3_G10_l0.05_A3): from the last anchor, the candidates (points proposed by a seed
 *       matcher, given as data) of the next gap frames are scored by their score minus lam x the distance beyond a
 *       radius around the H3 path carried from the anchor (prior h3; ch3: the path clipped into the widened chain
 *       box where the chain has a detection; none: the score alone); the radius is rho0 + rho1 x the frames since
 *       the anchor + the H3 / M2 distance (% width). A candidate that is not the source's own point is first
 *       refined by a direct NCC search (ncc_t template of the seed frame, +-ncc_r 1/2 px). The best frames are
 *       tried in order (at most tries); the first whose H3 carries (forward from the anchor, backward from it)
 *       agree in the middle third of the gap within agree % width is the next anchor (else the best one). No
 *       candidate: a soft anchor on the H3 path at the window end. Between anchors the forward and backward H3
 *       carries are blended by distance; where they disagree by more than agree the source's point is taken
 *       (when the frame is not a coast frame). After the last anchor the forward H3 carry.
 * The carries are computed on demand and memoised per (start frame, point rounded to 0.01 px, direction).
 * Points are full px of the labels' frame (width full_w), x right, y down. The pan of each frame step is given (a
 * translation per step and optionally an affine) or taken from the KLT background fit (pan_src). Not thread safe
 * per handle; handles are independent. */
typedef struct sharp_ptrack sharp_ptrack;

#define SHARP_PTRACK_MODE_H3 0 /* the H3 carry from the seed */
#define SHARP_PTRACK_MODE_M2 1 /* the M2 carry from the seed */
#define SHARP_PTRACK_MODE_LF 2 /* Leapfrog Steering over the candidates */

#define SHARP_PTRACK_PRIOR_NONE 0
#define SHARP_PTRACK_PRIOR_H3 1
#define SHARP_PTRACK_PRIOR_CH3 2

#define SHARP_PTRACK_PAN_INPUT 0  /* pan (and aff) given to sharp_ptrack_open */
#define SHARP_PTRACK_PAN_KLT 1    /* the KLT background: bgx, bgy as the translation, the affine where ok */

typedef struct sharp_ptrack_params {
    int32_t mode;       /* SHARP_PTRACK_MODE_* (default LF) */
    int32_t patch;      /* H3 template side, 1/2 grey px (128); a multiple of 32, at most 160 */
    int32_t search;     /* H3 search radius, 1/2 grey px (32) */
    double klt_rad;     /* M2 radius, share of the width (0.04) */
    int32_t min_tracks; /* M2: tracks needed for a local vector (3) */
    double hist_w;      /* H3 prediction: weight of the local vector n / (n + hist_w) (4) */
    int32_t hist_n;     /* H3 prediction: moves in the history mean (3) */
    int32_t h3_affine;  /* H3 prediction: 1 the affine pan, 0 the translation (0) */
    int32_t seed_near;  /* H3 seed check radius, 1/2 grey px (8) */
    double seed_min;    /* ... least score (0.6) */
    double seed_gap;    /* ... at most this below the template's score (0.1) */
    int32_t prior;      /* LF: SHARP_PTRACK_PRIOR_* (CH3) */
    int32_t gap;        /* LF: G, frames looked ahead of the anchor (10) */
    double lam;         /* LF: steering weight (0.05) */
    double agree;        /* LF: A, carry agreement limit, % width (3) */
    double tau;         /* LF: least candidate score (0.5) */
    int32_t tries;      /* LF: frames the agreement check tries (3) */
    double rho0, rho1;   /* LF: radius % width at the anchor and per frame since (1.0, 0.25) */
    double chain_tol;    /* LF ch3: chain box widened by this share of its longer side on every side (0.25) */
    int32_t ncc_t;      /* candidate refine: template side, 1/2 grey px (64); a multiple of 32, at most 160 */
    int32_t ncc_r;      /* candidate refine: search radius, 1/2 grey px (32); 0 = no refine */
    int32_t pan_src;    /* SHARP_PTRACK_PAN_* (INPUT) */
    int32_t klt_min_inl; /* PAN_KLT: least background inliers of an affine step (10) */
    int32_t threads;    /* NCC maps: <= 0 all cores (up to 8), 1 the calling thread (1) */
} sharp_ptrack_params;

/* one candidate point of a frame */
typedef struct sharp_ptrack_cand {
    double x, y;   /* full px */
    double score;  /* the source's score (similarity) */
    int32_t top;   /* 1: the source's own point (used as it is), 0: refined by NCC before use */
    int32_t pad;   /* unused */
} sharp_ptrack_cand;

/* one run: a seed click and the per-frame inputs of the m frames k0 .. k0 + m - 1 (index j = frame - k0) */
typedef struct sharp_ptrack_input {
    int32_t k0;                     /* seed frame */
    int32_t m;                      /* frames of the run (2 .. n - k0) */
    double x0, y0;                  /* seed point, full px */
    const sharp_ptrack_cand *cand;  /* LF: the candidates of every frame, frame after frame (may be NULL in H3/M2) */
    const int32_t *cand_off;        /* LF: m + 1 offsets into cand: frame j has cand[cand_off[j] .. cand_off[j+1]) */
    const double *src_xy;           /* LF: m x 2, the source's point per frame (NaN: none); the fallback of a
                                       disagreeing gap frame */
    const uint8_t *src_coast;       /* LF: m, 1 = the source coasts at the frame (its candidates are skipped) */
    const double *chain_box;        /* LF ch3: m x 4 (x0, y0, x1, y1) full px, optional */
    const uint8_t *chain_det;       /* LF ch3: m, 1 = the chain has a detection at the frame, optional */
} sharp_ptrack_input;

/* time per stage, ms (steady clock), and counts. klt is filled by sharp_ptrack_open, the rest by sharp_ptrack_run
 * (nested work is counted once: carry and refine time spent inside steering or bridging is in carry or refine) */
typedef struct sharp_ptrack_times {
    double klt;     /* KLT over the burst (open) */
    double carry;   /* H3 and M2 carry steps (NCC maps included) */
    double refine;  /* candidate NCC refines */
    double steer;   /* LF scoring and the agreement checks, without their carries and refines */
    double bridge;  /* bridging, without its carries */
    double total;   /* the whole run call */
    int32_t h3_steps, m2_steps, refines, carries; /* H3 / M2 steps computed, refines, carries started */
    int32_t anchors; /* LF anchors including the seed */
    int32_t klt_tracks; /* KLT tracks of the burst */
} sharp_ptrack_times;

SHARP_API ic_status sharp_ptrack_params_default(sharp_ptrack_params *p);

/* sharp_ptrack_open: the runner of one burst of n >= 2 frames: g4 (IC_GREY, IC_U8, all one size, the KLT input)
 * and g2 (IC_GREY, IC_U8, all one size, the NCC input), both downscales of frames full_w px wide. The images are
 * read during every call and must outlive the handle. pan: n x 2 doubles, pan[k] = the shift of the background
 * from frame k - 1 to frame k (full px; pan[0] unused); aff: (n - 1) x 6 doubles, the background affine of the
 * step k -> k + 1 (full px, x' = a0 x + a1 y + a2, y' = a3 x + a4 y + a5), only read with h3_affine; both may be
 * NULL with pan_src KLT. Runs the KLT over the burst (times->klt; times may be NULL). Returns IC_OK and a handle
 * in *out (free it with sharp_ptrack_close), IC_E_ARG or IC_E_NOMEM. */
SHARP_API ic_status sharp_ptrack_open(const ic_image *const *g4, const ic_image *const *g2, int32_t n, double full_w,
                                      const double *pan, const double *aff, const sharp_ptrack_params *params,
                                      sharp_ptrack **out, sharp_ptrack_times *times);

/* sharp_ptrack_run: one run. out_xy: m x 2 doubles (frame j at out_xy[2 j]); out_flags: m bytes, optional
 * (bit 0: an anchor, bit 1: the carries disagree there, bit 2: a soft anchor); times may be NULL. The handle's
 * memo of carries is per run. Returns IC_OK, IC_E_ARG or IC_E_NOMEM. */
SHARP_API ic_status sharp_ptrack_run(sharp_ptrack *h, const sharp_ptrack_input *in, double *out_xy, uint8_t *out_flags,
                                     sharp_ptrack_times *times);
SHARP_API void sharp_ptrack_close(sharp_ptrack *h);

#ifdef __cplusplus
}
#endif
#endif
