/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Crawl Tracker. Included by sharp.h; also usable alone. */
#ifndef SHARP_CRAWL_H
#define SHARP_CRAWL_H

#include "core.h"
#include "subject.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Crawl Tracker step (prototype): crawl the subject at a candidate box with the seeded subject finder.
 *   rgb, width, height, stride: the frame (interleaved 8-bit RGB, top-down rows `stride` bytes apart), for
 *                        example a 1/4-scale decode;
 *   prior, pw, ph:       the previous frame's subject mask (pw x ph bytes, > 0 = subject) stretched over box,
 *                        or NULL for the ellipse inscribed in box;
 *   box:                 the candidate box in frame px (x0, y0, x1, y1, exclusive end), at least 2 px a side;
 *   grow:                the crawled region is box grown by grow x its long side on every side (0..8);
 *   dilate:              the prior is dilated by dilate x the box's long side to form the finder's seed (0..2),
 *                        so the subject can grow past the prior (the finder's mask never leaves its seed's
 *                        bounding box);
 *   max_side:            the region is box-averaged down to at most this long side (16..4096);
 *   mask, mw, mh:        receive the crawled mask resampled over out->box (mw x mh bytes, 255 / 0), or NULL.
 * The crawled mask is the largest connected part of the finder's mask that meets the prior. Returns SHARP_OK
 * (out->conf 0: nothing crawled) or a negative SHARP_E_* code. */
typedef struct sharp_crawl_res {
    float box[4]; /* bounding box of the crawled mask, frame px; all 0 when none */
    float conf; /* the finder's confidence, 0 = nothing separated */
    float area; /* crawled mask pixels, frame px */
    float seed_area; /* pixels of the prior placed over box (undilated), frame px */
    float iou; /* IoU of the crawled mask and the placed prior */
    float cover; /* share of the placed prior inside the crawled mask */
    float rgb[3]; /* mean colour on the crawled mask */
    float ring[3]; /* mean colour around it: its bounding box grown by a quarter side, outside the mask */
    float ms; /* time taken */
} sharp_crawl_res;

SHARP_API int sharp_crawl_at(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const uint8_t *prior, int pw,
                             int ph, const float box[4], float grow, float dilate, int max_side, sharp_crawl_res *out,
                             uint8_t *mask, int mw, int mh);

#ifdef __cplusplus
}
#endif
#endif
