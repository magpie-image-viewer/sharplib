/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Burst subject tracking. Included by sharp.h; also usable alone. */
#ifndef SHARP_TRACK_H
#define SHARP_TRACK_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Burst subject tracking (prototype): weighted normalised cross-correlation of a grey template over a grey
 * search image, coarse (2x downsampled) to fine, at each template scale in scales[nscales].
 *   img:      the search image (IC_GREY, IC_U8, e.g. a 1/8-scale frame decode; top-down rows);
 *   tmpl:     the template (IC_GREY, IC_U8, at the search image's scale; top-down rows);
 *   weight:   per-template-pixel weights 0..255 (the subject mask; IC_GREY, IC_U8, exactly the template's
 *             size), or NULL for all 1;
 *   cx, cy, rx, ry: the template centre is searched within cx +- rx, cy +- ry (search image px).
 *   out8: best centre x, y, its scale, its NCC score, the best score of a peak at least half a template
 *         side away (-2 when none), the number of refined candidates, 0, 0.
 * IC_E_SMALL when no template position fits. */
SHARP_API ic_status sharp_track_match(const ic_image *img, const ic_image *tmpl, const ic_image *weight, float cx,
                                      float cy, float rx, float ry, const float *scales, int32_t nscales, float *out8);

/* sharp_track_match's search, returning up to k separated peaks (k x 4 floats: centre x, y, scale, NCC
 * score; best first) and their count in *n_out (>= 1 on IC_OK). IC_E_SMALL when no template position
 * fits; *n_out is 0 on an error. */
SHARP_API ic_status sharp_track_peaks(const ic_image *img, const ic_image *tmpl, const ic_image *weight, float cx,
                                      float cy, float rx, float ry, const float *scales, int32_t nscales, int32_t k,
                                      float *peaks, int32_t *n_out);

/* sharp_track_peaks with a thread count: threads <= 0 (what sharp_track_peaks uses) is min(hardware threads, 8),
 * otherwise min(threads, 64). The peaks are the same for every thread count and every ISA path. */
SHARP_API ic_status sharp_track_peaks_mt(const ic_image *img, const ic_image *tmpl, const ic_image *weight, float cx,
                                         float cy, float rx, float ry, const float *scales, int32_t nscales, int32_t k,
                                         int32_t threads, float *peaks, int32_t *n_out);

#ifdef __cplusplus
}
#endif
#endif
