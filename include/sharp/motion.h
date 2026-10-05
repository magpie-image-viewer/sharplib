/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Block Vectors. Included by sharp.h; also usable alone. */
#ifndef SHARP_MOTION_H
#define SHARP_MOTION_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Block Vectors (prototype): multi-hypothesis block matching between two grey frames of a panning burst
 * (src/motion.cpp). Does not touch SHARP_VERSION; the motion functions have their own version. Absent in
 * older libraries: a caller probes the symbol (sharp_motion_mh) before using it.
 *   Both frames are reduced 2x. Hypotheses: the `hyps` strongest separated peaks of the global phase
 *   correlation, plus the zero shift (a subject held still by the pan). Per block (`block` px at stride `step`
 *   on the reduced frame) the best zero-mean normalised cross-correlation (ncc) over each hypothesis shift +-
 *   `jitter` px. The dominant hypothesis wins most blocks (ncc >= ncc_min): the background. A block is
 *   foreground when another hypothesis beats the dominant one by `margin` with ncc >= ncc_min. */
#define SHARP_MOTION_VERSION 1
#define SHARP_MH_MAX_HYP 8
typedef struct sharp_mh_params {
    int block; /* block side on the reduced frame, px (4..256; default 24 = 48 input px) */
    int step; /* block stride, px (1..block; default 12) */
    int hyps; /* phase-correlation peaks used (1..SHARP_MH_MAX_HYP - 1; default 3) */
    int jitter; /* each hypothesis is also tried at +-jitter px in x and y (0..16; default 1) */
    float ncc_min; /* a block needs this ncc to count (default 0.5) */
    float margin; /* foreground: ncc beats the dominant hypothesis by this much (default 0.15) */
} sharp_mh_params;

typedef struct sharp_mh_info {
    int nx, ny; /* block grid (row-major, ny rows of nx) */
    float grid_x0, grid_y0; /* input px: centre of block (0, 0) */
    float grid_step; /* input px between block centres */
    int block; /* block side in input px */
    int nh; /* hypotheses (peaks, plus the zero shift when not among them) */
    int dom; /* index of the dominant hypothesis (the background) */
    int hyp_dx[SHARP_MH_MAX_HYP], hyp_dy[SHARP_MH_MAX_HYP]; /* hypothesis shifts, input px (frame A -> B) */
    int votes[SHARP_MH_MAX_HYP]; /* blocks each hypothesis won with ncc >= ncc_min */
    int fg, ok; /* foreground blocks, testable blocks */
    float ms; /* time taken */
} sharp_mh_info;

SHARP_API int sharp_motion_version(void);
SHARP_API void sharp_mh_params_default(sharp_mh_params *p);

/* sharp_motion_mh: a, b: the two frames (uint8 grey, width x height, row stride `stride` bytes, may be
 * negative like the other image calls); params: NULL = defaults. Per block, row-major nx x ny (read nx, ny
 * from info first: call with vx = vy = NULL to get the grid in info and nothing else; otherwise the buffers
 * need nx * ny entries):
 *   vx, vy: shift A -> B of the hypothesis assigned to the block, input px (the winner for a foreground
 *           block, the dominant one for the rest; a block that cannot be tested gets the dominant shift);
 *   ncc:    its ncc, or -1 when the block cannot be tested (flat, or leaving the frame); optional;
 *   hyp:    its hypothesis index into info->hyp_dx/dy, or -1 when untestable; optional. A block is
 *           foreground when hyp >= 0 and hyp != info->dom.
 * Returns SHARP_OK, SHARP_E_SMALL (a frame smaller than two blocks) or another SHARP_E_* code. */
SHARP_API int sharp_motion_mh(const uint8_t *a, const uint8_t *b, int width, int height, ptrdiff_t stride,
                              const sharp_mh_params *params, float *vx, float *vy, float *ncc, int8_t *hyp,
                              sharp_mh_info *info);

#ifdef __cplusplus
}
#endif
#endif
