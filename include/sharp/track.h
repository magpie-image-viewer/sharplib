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
 *   img, w, h, stride:   the search image (uint8 grey, e.g. a 1/8-scale frame decode);
 *   tmpl, tw, th, tstride: the template (uint8 grey, at the search image's scale);
 *   weight, wstride:     per-template-pixel weights 0..255 (the subject mask), or NULL for all 1;
 *   cx, cy, rx, ry:      the template centre is searched within cx +- rx, cy +- ry (search image px).
 *   out8: best centre x, y, its scale, its NCC score, the best score of a peak at least half a template
 *         side away (-2 when none), the number of refined candidates, 0, 0.
 * SHARP_E_SMALL when no template position fits. */
SHARP_API int sharp_track_match(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th,
                                ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx, float cy,
                                float rx, float ry, const float *scales, int nscales, float *out8);

/* sharp_track_peaks: the same search, returning up to k separated peaks (k x 4 floats: centre x, y, scale,
 * NCC score; best first). Returns their count (>= 1) or a negative SHARP_E_* code (SHARP_E_SMALL when no
 * template position fits). */
SHARP_API int sharp_track_peaks(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th,
                                ptrdiff_t tstride, const uint8_t *weight, ptrdiff_t wstride, float cx, float cy,
                                float rx, float ry, const float *scales, int nscales, int k, float *peaks);

#ifdef __cplusplus
}
#endif
#endif
