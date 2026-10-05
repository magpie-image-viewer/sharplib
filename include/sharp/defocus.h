/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Defocus Map and Defocus Cue. Included by sharp.h; also usable alone. */
#ifndef SHARP_DEFOCUS_H
#define SHARP_DEFOCUS_H

#include "core.h"
#include "subject.h"
#include "crawl.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Defocus Map (prototype): a dense map of the blur sigma (Gaussian-equivalent PSF sigma, input pixels) of a
 * grey image, for example the region around an AF box. Blur is measured at edge points by the multi-scale
 * re-blur gradient ratio (sigma 1 / sigma 2 Gaussian-derivative gradients on a 2x area-mean pyramid,
 * inverted through a table computed for pixel-integrated erf steps), with the noise bias removed; the
 * sparse estimates are then filled by an edge-aware normalised convolution (recursive domain transform
 * guided by the grey levels). See src/defocus.cpp. The result has its own version
 * (sharp_defocus_version) and does not touch SHARP_VERSION. Version 2: rr_gsnr added to
 * sharp_defocus_params (its default keeps the version-1 maps), and the Defocus Cue (sharp_defocus_cue,
 * sharp_subject_dfx_rgb, sharp_crawl_at_dfx) replaces the prototype sharp_subject_dfx_rgb. */
#define SHARP_DEFOCUS_VERSION 2
typedef struct sharp_defocus_params {
    float noise_sigma; /* grey-level noise sigma of the input (8-bit units); <= 0: estimated per level */
    int step; /* output grid cell: step x step input pixels (1, 2, 4, 8 or 16) */
    int max_level; /* coarsest pyramid level measured (blur up to s_max x 2^max_level input px) */
    float snr_min; /* edge points: sigma-2 gradient amplitude at least this many noise sigmas */
    float fill_ss; /* fill: spatial sigma (grid cells) */
    float fill_sr; /* fill: range sigma (grey levels) */
    int fill_iters; /* fill: horizontal + vertical pass pairs (1..8) */
    float conf_k; /* conf = density / (density + conf_k) */
    float s_max; /* per level: blur accepted up to this (level px) */
    float s_min_coarse; /* levels >= 1: blur accepted from this (level px) */
    int min_neigh; /* an edge point needs this many 8-neighbour edge points (0: isolated points kept) */
    float noise_q; /* > 0: per level, the noise is also measured from the gradients themselves (their
                             25th percentile, as a Rayleigh quantile), scaled by noise_q; the larger of the two
                             estimates is used. JPEG noise after in-camera noise reduction is correlated and the
                             pixel-difference estimate misses it. 0: off */
    int method; /* 0: edge ratio (gradient ratio at edge points); 1: range ratio (dense, default) */
    int rr_win; /* range ratio: window side (level px, odd) */
    float rr_amin; /* range ratio: minimum local grey range */
    float rr_lo, rr_hi; /* range ratio: accepted blur band per level (level px) */
    float rr_gsnr; /* range ratio: texture confidence, the peak gradient must exceed its noise by this
                             factor (amplitude; default 3); weak shading on plain surfaces stays unmeasured */
} sharp_defocus_params;

typedef struct sharp_defocus_info {
    int gw, gh; /* output grid size (= pyramid level log2(step): floor(width / step) etc.) */
    int points; /* edge points used */
    int points_level[6]; /* per pyramid level */
    float noise_sigma; /* level-0 noise sigma used */
    float noise_level[6]; /* per level */
    float ms; /* time taken */
} sharp_defocus_info;

SHARP_API int sharp_defocus_version(void);
SHARP_API void sharp_defocus_params_default(sharp_defocus_params *p);
/* gray: 8-bit, rows `stride` bytes apart, at least 16 x 16 px after the grid scale; par may be NULL (defaults).
 * sigma, conf, sparse: gw x gh floats each (row stride gw), any may be NULL. sigma: filled blur (NaN where no
 * edge point reaches); conf: 0..1; sparse: the blur of the edge points in each cell (weighted geometric
 * mean, NaN where none). info may be NULL. Returns SHARP_OK or SHARP_E_ARG. */
SHARP_API int sharp_defocus_map_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                   const sharp_defocus_params *par, float *sigma, float *conf, float *sparse,
                                   sharp_defocus_info *info);

/* Defocus Cue (proposed): the subject finder with a Defocus Map as an extra cue. The subject and the
 * background often differ more in blur than in colour (a bird in front of a blurred background of the same
 * colours), so the finder adds a unary term on a log-sigma histogram of each side (fitted like its texture
 * term; unmeasured cells have their own bin) and lowers its pairwise weight across defocus steps.
 *   map, dw, dh: blur sigma per map cell, row-major dw x dh floats; NaN or <= 0: unmeasured. The unit is the
 *                one of lo and hi (Magpie passes full-resolution px);
 *   rect:        image px the map covers (x0, y0, x1, y1); all 0: the whole image. Finder cells outside it
 *                carry no defocus evidence;
 *   w:           weight of the unary term; a: its histogram prior; pw: pairwise weight x exp(-pw (d log
 *                sigma)^2) between measured cells; lo..hi: sigma range of the histogram bins;
 *   flat:        unmeasured cells whose Lab L standard deviation over the 5 x 5 finder cells around them is
 *                below this carry no evidence (flat sky; 0 = off);
 *   margin:      > 0: when the cue's conf is below 1 - margin the colour-only finder runs too, and its result
 *                replaces the cue's when its conf is higher by more than margin (a sky or a ground band in the
 *                subject's plane, where blur cannot separate). 0 = off.
 *   found:       0..1: when the cue's conf is below this the colour-only finder runs too, and when it finds no
 *                subject none is reported (the cue alone does not create a find in an empty box). 0 = off.
 * sharp_defocus_cue_default sets map NULL, rect 0 and the measured defaults (w 5, a 1, pw 0.3, lo 0.7, hi 25,
 * flat 0.5, margin 0.4, found 0.7). */
typedef struct sharp_defocus_cue {
    const float *map;
    int dw, dh;
    float rect[4];
    float w, a, pw, lo, hi, flat, margin, found;
} sharp_defocus_cue;

SHARP_API void sharp_defocus_cue_default(sharp_defocus_cue *c);
/* sharp_subject_rgb (seed NULL) or sharp_subject_rgb_seeded (seed given) with the cue; cue NULL or cue->map
 * NULL gives exactly those. *how (may be NULL) = 1 when the returned result is the cue's, 0 when it is the
 * colour-only finder's. */
SHARP_API int sharp_subject_dfx_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                    const uint8_t *seed, const sharp_defocus_cue *cue, sharp_subject *out,
                                    uint8_t *mask, int *how);
/* sharp_crawl_at with the cue: cue->rect is in frame px (the map may cover any part of the frame, for example
 * a finer decode of the region around the subject); the region's cells outside it carry no evidence.
 * cue NULL gives exactly sharp_crawl_at. */
SHARP_API int sharp_crawl_at_dfx(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const uint8_t *prior,
                                 int pw, int ph, const float box[4], float grow, float dilate, int max_side,
                                 const sharp_defocus_cue *cue, sharp_crawl_res *out, uint8_t *mask, int mw, int mh);

#ifdef __cplusplus
}
#endif
#endif
