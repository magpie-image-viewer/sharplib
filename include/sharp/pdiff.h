/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Pan Diff Blobs. Included by sharp.h; also usable alone. */
#ifndef SHARP_PDIFF_H
#define SHARP_PDIFF_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pan Diff Blobs (prototype): pan-compensated differencing of a burst (src/pdiff_core.cpp, src/pdiff_assoc.cpp), a
 * port of the numpy spike "idea F" of Magpie (mode 2: each frame against the one before it). Does not touch
 * SHARP_VERSION; absent in older libraries: a caller probes the symbol (sharp_pdiff_open).
 *   Per frame step the camera pan is found by phase correlation of the reduced frames (Hann window, sub-pixel
 *   peaks). The strongest `hyps` peaks are hypotheses and the one whose warped previous frame matches the
 *   frame best (lowest gradient-normalised residual on a sample grid) is the pan. The residual is the
 *   absolute difference of the blurred frame and the blurred, pan-warped previous frame, divided by the local
 *   gradient (5 x 5 max) plus `eps`: about the apparent shift in px, so a slightly misregistered edge scores low
 *   and a displaced one high. A level of median + k_sig robust sigma (at least r_floor) cuts it into a mask;
 *   `cell` px cells with enough set pixels, a neighbour-count cleanup, a one-cell dilation and connected
 *   components give the blobs of the frame. Blobs keep ids from frame to frame by a gated constant-velocity
 *   association (pan-compensated; an id may skip `blob_gap` frames). Seed boxes (up to SHARP_PDIFF_MAX_SEEDS,
 *   each on any frame) give target tracks, forward and backward in time. A track predicts its box from the pan
 *   and its velocity; the blobs whose centre lies inside the predicted box inflated by `gate` are its candidates
 *   (with several tracks a blob goes only to the track whose prediction is nearest). With `pick` = 1 the best
 *   candidate (area x mean residual, discounted by its distance from the prediction) and the candidates within
 *   `neigh` box diagonals of it (and with a mass of at least `nmin` x its) are the measurement; with `pick` = 0 all
 *   candidates are merged. Version 2: the box size is capped at `size_cap` x the seed size; a box that leaves the
 *   frame ends the track (`exit_x`); and the residual can be the minimum over both neighbour frames (`min3`). A measurement
 *   whose mean residual is under `str_frac` x the track's running mean residual is refused (the target is
 *   gone and the background shows). No measurement = the box is held (shifted by the pan); more than `lost_n`
 *   held frames in a row = lost; a later measurement of a fitting area re-acquires the target under a new id.
 *   Order of calls: open, push every frame, optionally seed, finish, get / map / residual, close. All lengths
 *   are input px, the pan is the shift of the background from the previous frame to this one. Scalar
 *   single-thread C++17, deterministic. Not thread safe per handle; handles are independent. */
#define SHARP_PDIFF_VERSION 2
#define SHARP_PDIFF_MAX_HYP 4
#define SHARP_PDIFF_MAX_SEEDS 16
#define SHARP_PDIFF_FEAT 2 /* values of the per-blob appearance feature: mean Cb, mean Cr (0..255) */
typedef struct sharp_pdiff sharp_pdiff;

typedef struct sharp_pdiff_params {
    /* pan */
    int pan_reduce; /* phase correlation runs on the input reduced by this factor (1, 2 or 4; default 2) */
    int hyps; /* pan hypotheses (peaks) tried (1..SHARP_PDIFF_MAX_HYP; default 1 = the strongest peak only) */
    float pan_min_z; /* least peak z-score of the pan to trust the residual; below it the frame has no blobs (0) */
    /* residual and level */
    float eps; /* gradient floor of the normalisation, grey levels (default 8) */
    float k_sig; /* level = median + k_sig x 1.4826 x MAD of the residual (default 8) */
    float r_floor; /* least level, residual units (default 0.6) */
    /* blobs */
    int cell; /* pooling cell side, input px (2..32; default 4) */
    float cell_frac; /* share of set pixels that sets a cell (default 0.3) */
    int min_cells; /* least blob area, cells (default 6) */
    /* association of all blobs */
    float blob_gate; /* a blob joins an id when its centre is within size x (0.5 + blob_gate) of the prediction (0.5) */
    int blob_gap; /* an id survives this many frames without a blob (default 2) */
    float feat_gate; /* appearance hook: > 0 refuses a match whose mean Cb/Cr differ by more than this (0 = off) */
    /* target track */
    float
        gate; /* blobs whose centre is within size x (0.5 + gate) x (1 + gate_grow x held frames) of the prediction are
                   candidates (1) */
    float gate_grow; /* (default 0.5) */
    int pick; /* 1: the best candidate plus its neighbours is the measurement; 0: all candidates merged (default 1) */
    float neigh; /* pick = 1: candidates whose box gap to the best one is under this x the box diagonal join it (0.3) */
    float str_frac; /* a measurement with a mean residual under this x the running average is refused; 0 = off (0.5) */
    float str_ema; /* weight of a new measurement in the running mean residual (0.3) */
    int lost_n; /* held frames in a row before the target is lost (default 2) */
    float size_smooth; /* weight of the old box size in the new one (default 0.5) */
    float size_lo, size_hi; /* the measured size is clamped to these shares of the old size (0.8, 1.25) */
    float merge_max; /* pick = 0: merged blobs wider or taller than this x the box: only the one nearest (2) */
    float area_lo, area_hi; /* the merged area / box area accepted while following (0.05, 9) */
    float reacq_lo, reacq_hi; /* ... and when re-acquiring after a loss (0.3, 2.5) */
    float vel_smooth; /* weight of the old velocity in the new one (default 0.5) */
    /* outputs kept */
    int keep_maps; /* 0: none; 1: a downsampled u8 residual map per frame; 2: also the float residual (4 B / px) */
    int map_div; /* the u8 map is the residual averaged over map_div x map_div px (1..16; default 4) */
    /* added in version 2 (a caller built for version 1 does not know them: probe sharp_pdiff_version) */
    int min3; /* 1: the residual of a frame is the smaller of its residuals against the pan-warped frames before and
                 after it (a ghost of the target on the earlier frame is not a difference on the later one); the
                 frame at either end of the burst, and any pixel one warp had to invent, use the other one only.
                 The blobs of a frame are then made when the next frame is pushed (one frame of delay; the last
                 frame at sharp_pdiff_finish). 0: the previous frame only (version 1; default 1) */
    float nmin; /* pick = 1: a neighbour joins the best candidate only when its mass (area x mean residual) is at
                   least this x the best one's; stops a flood of small clutter blobs growing the box; 0 = off (0.25) */
    float size_cap; /* the measured box is at most this x the seed size per axis, unless the best candidate alone is
                       larger; 0 = off (3) */
    float exit_x; /* edge exit: a held box, or a new box, that sticks out of the frame in the direction the target
                     moves and has less than this share inside the frame ends the track at once (the target left the
                     frame); 0 = off (0.65) */
    float exit_tol; /* ... for a new box the frame is inset by this x the frame width on every side (0.0183: 150 px on
                       an 8192 px frame) */
    float exit_reacq; /* after an exit a re-acquiring group must lie within this x the box diagonal of the edge the
                         target left by; 0 = off (1) */
} sharp_pdiff_params;

typedef struct sharp_pdiff_info {
    int frames; /* frames pushed */
    int blobs; /* blob records (one per blob per frame) */
    int targets; /* target tracks (seeds given) */
    int map_w, map_h; /* size of the u8 map (0 when keep_maps = 0) */
    float ms_pan; /* total time: reduction, phase correlation, hypothesis choice */
    float ms_resid; /* blur, warp, residual, border */
    float ms_blobs; /* level, cells, components, blob features */
    float ms_assoc; /* sharp_pdiff_finish: blob ids and the target track */
} sharp_pdiff_info;

/* one frame step. Frame 0 has no step (pan 0), but gets a residual, level and blobs: the frame against frame 1
 * warped back by the pan of frame 1 */
typedef struct sharp_pdiff_frame {
    float pan_x, pan_y; /* the chosen pan, input px */
    float pan_z; /* its peak z-score */
    int nhyp, hyp; /* hypotheses tried, index of the chosen one */
    float hyp_x[SHARP_PDIFF_MAX_HYP], hyp_y[SHARP_PDIFF_MAX_HYP]; /* the hypothesis pans, input px, peak order */
    float hyp_res[SHARP_PDIFF_MAX_HYP]; /* their sample-grid residual (lower = better) */
    float level; /* the residual level used */
    float med, mad; /* median and MAD of the residual */
    int nblobs; /* blobs of the frame */
} sharp_pdiff_frame;

/* one blob in one frame */
typedef struct sharp_pdiff_blob {
    int frame; /* frame index (0-based) */
    int id; /* stable id (1, 2, ...) across frames */
    float x0, y0, x1, y1; /* box, input px */
    int area; /* cells */
    float mean_res; /* mean residual (each pixel capped at 10) over the pixels of its cells above the level */
    float cx, cy; /* residual-weighted centroid of those pixels, input px */
    float vx, vy; /* velocity of the id in the image (px per frame step, pan included); 0 on its first frame */
    int age; /* frames this id has been seen up to and including this one */
    int has_feat; /* 1 when feat is set (chroma planes were pushed) */
    float feat[SHARP_PDIFF_FEAT]; /* mean Cb, Cr over the pixels of its cells */
} sharp_pdiff_blob;

#define SHARP_PDIFF_OK 0 /* target states */
#define SHARP_PDIFF_HELD 1 /* no blob matched: the box is the prediction */
#define SHARP_PDIFF_LOST 2 /* held too long: the box is all 0 */
#define SHARP_PDIFF_REACQ 3 /* a blob of a fitting area found the target again, under a new id */
/* the target in one frame */
typedef struct sharp_pdiff_target {
    int track; /* seed index (0-based, in the order the seeds were given) */
    int frame;
    int state; /* SHARP_PDIFF_OK ... (the seed frame is OK) */
    int id; /* target id: 1, +1 at every re-acquisition (counted in the direction of tracking) */
    float x0, y0, x1, y1; /* box, input px (all 0 when lost) */
    int nmerge; /* blobs in the measurement (0 when held or lost) */
} sharp_pdiff_target;

SHARP_API int sharp_pdiff_version(void);
SHARP_API void sharp_pdiff_params_default(sharp_pdiff_params *p);

/* sharp_pdiff_open: a tracker for width x height grey frames; params NULL = defaults. Returns SHARP_OK and a
 * handle in *out (free it with sharp_pdiff_close), SHARP_E_ARG, SHARP_E_SMALL (a frame under 64 px on a side
 * or under 16 px on the pan scale) or SHARP_E_NOMEM. */
SHARP_API int sharp_pdiff_open(int width, int height, const sharp_pdiff_params *params, sharp_pdiff **out);

/* sharp_pdiff_threads: the number of worker threads of the per-frame stages (pan, residual, blobs); call it after
 * sharp_pdiff_open and before the first sharp_pdiff_push. 0 = auto (the smaller of 8 and the hardware threads, also
 * what a handle gets that never calls this); 1 = the calling thread only; up to 64. The results are identical for
 * every value. Returns SHARP_OK, or SHARP_E_ARG (a count outside 0..64, or a frame pushed already). Absent in
 * libraries older than this export: a caller probes the symbol. */
SHARP_API int sharp_pdiff_threads(sharp_pdiff *d, int threads);

/* sharp_pdiff_push: the next frame (uint8 grey, row stride `stride` bytes, may be negative). cb, cr: optional
 * chroma planes of the same frame (both or neither; uint8, cw x ch, row stride cstride, any size: they are
 * sampled over the frame area) for the blob appearance feature; NULL when not available. Returns SHARP_OK,
 * SHARP_E_ARG (also after sharp_pdiff_finish) or SHARP_E_NOMEM. */
SHARP_API int sharp_pdiff_push(sharp_pdiff *d, const uint8_t *grey, ptrdiff_t stride, const uint8_t *cb,
                               const uint8_t *cr, int cw, int ch, ptrdiff_t cstride);

/* sharp_pdiff_seed: ask for a target track from box (x0, y0, x1, y1, input px) on frame `frame`. Before
 * sharp_pdiff_finish; each call adds a track (up to SHARP_PDIFF_MAX_SEEDS, else SHARP_E_ARG); the frame may be
 * pushed already or not. sharp_pdiff_seed_auto: the "largest persistent blob" seed: after at least 3 frames are
 * pushed, the blob of frame 0 with the highest area x mean residual that has a blob again, pan-shifted, within
 * its own size (at least 1.5 % of the frame width) in frames 1 and 2, becomes a seed on frame 0 and its box is
 * written to box_out; SHARP_E_ARG when there is none or fewer than 3 frames. */
SHARP_API int sharp_pdiff_seed(sharp_pdiff *d, int frame, const float box[4]);
SHARP_API int sharp_pdiff_seed_auto(sharp_pdiff *d, float box_out[4]);

/* sharp_pdiff_finish: associate the blobs, run the target tracks (when seeded) and fill *info. Needs at least 2
 * frames (SHARP_E_ARG otherwise; a seed frame outside the pushed frames too). No frame can be pushed afterwards. */
SHARP_API int sharp_pdiff_finish(sharp_pdiff *d, sharp_pdiff_info *info);

/* sharp_pdiff_get: copy the results out (after sharp_pdiff_finish; every pointer may be NULL to skip it).
 * frames: info.frames records; blobs: info.blobs records, ordered by frame, then by id;
 * target: info.targets x info.frames records, track by track, each in frame order (untouched without seeds). */
SHARP_API int sharp_pdiff_get(const sharp_pdiff *d, sharp_pdiff_frame *frames, sharp_pdiff_blob *blobs,
                              sharp_pdiff_target *target);

/* sharp_pdiff_map: the u8 residual map of a frame (keep_maps >= 1): map_w x map_h bytes, 255 at 3 x the level,
 * row stride `stride` bytes. sharp_pdiff_residual: the float residual of a frame (keep_maps = 2): width x
 * height floats, row stride `stride` floats. Return SHARP_OK or SHARP_E_ARG. */
SHARP_API int sharp_pdiff_map(const sharp_pdiff *d, int frame, uint8_t *out, ptrdiff_t stride);
SHARP_API int sharp_pdiff_residual(const sharp_pdiff *d, int frame, float *out, ptrdiff_t stride);
SHARP_API void sharp_pdiff_close(sharp_pdiff *d);

#ifdef __cplusplus
}
#endif
#endif
