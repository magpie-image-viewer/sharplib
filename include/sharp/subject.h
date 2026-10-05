/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Subject finder. Included by sharp.h; also usable alone. */
#ifndef SHARP_SUBJECT_H
#define SHARP_SUBJECT_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Subject finder (CPU, experimental): the extent of the subject the AF box sits on, from colour.
 * rgb: interleaved 8-bit RGB (3 bytes per pixel, rows `stride` bytes apart), for example the region
 * around the AF box that a subject detector would search; box: the AF box in that image's pixels
 * (x0, y0, x1, y1, exclusive end). mask: width x height bytes (row stride = width) that receive
 * 255 on subject pixels and 0 elsewhere; it may be NULL. Returns SHARP_OK and fills out (out->conf 0
 * when no subject could be separated from the background), or a negative SHARP_E_* code (SHARP_E_ARG
 * also for images of more than 2^28 pixels). */
typedef struct sharp_subject {
    int box[4]; /* bounding box of the mask (x0, y0, x1, y1), all 0 when none */
    float conf; /* 0..1: how clearly the subject separates from its surroundings; 0 = none */
    int area; /* subject pixels */
    float ms; /* time taken */
} sharp_subject;

SHARP_API int sharp_subject_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                sharp_subject *out, uint8_t *mask);

/* Seeded subject finder: as sharp_subject_rgb, with an optional prior mask.
 * seed: width x height bytes (row stride = width), > 0 = likely subject (for example a detector's mask),
 * or NULL, which gives exactly sharp_subject_rgb (bit for bit). With a seed the foreground colour model
 * comes from the eroded seed core instead of the box core, the region outside the dilated seed forms the
 * background model (the dilation shrinks, down to none, for a seed that leaves too little outside it), and the
 * seed replaces the box for the seed choice, the salient-blob fallback and the stuff rule; `box` still gives
 * the scale (pass the seed's bounding box). The returned mask is then the
 * seed AND the finder's mask, plus finder pixels inside the seed's bounding box and near the seed that
 * connect to that intersection (thin parts a detector trimmed). Finder rejection inside the seed removes
 * occluders (a branch across a bird). out->conf 0 = the finder separated nothing; the caller decides
 * whether to fall back to the seed. */
SHARP_API int sharp_subject_rgb_seeded(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                       const uint8_t *seed, sharp_subject *out, uint8_t *mask);

/* Hybrid subject finder: sharp_subject_rgb_seeded with the AF-box finder's mask as a second opinion.
 * cam: width x height bytes (row stride = width), > 0 on the mask sharp_subject_rgb returned for the AF box
 * on the same image (conf > 0), or NULL or empty, which gives exactly sharp_subject_rgb_seeded (bit for bit).
 * When the camera finder found the seed's subject (on the finder's low-res grid at least half of the camera
 * mask lies in the seed and it covers at least 30 % of the seed core's weight), the parts of (seed AND finder
 * mask) outside the camera mask that are thin (largest inner distance at most 0.15 x that of seed AND finder
 * mask) are removed from the returned mask: a blade or leaf strip across the subject that the camera finder
 * separated. Thicker parts outside the camera mask stay (a subject part of another colour the camera finder
 * missed), and the colour models are the seeded call's. *how (may be NULL) = 1 when the camera mask was
 * used, 0 when the result is the seeded call's (camera mask absent, mostly outside the seed, or covering
 * little of it). */
SHARP_API int sharp_subject_rgb_hybrid(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                                       const uint8_t *seed, const uint8_t *cam, sharp_subject *out, uint8_t *mask,
                                       int *how);

#ifdef __cplusplus
}
#endif
#endif
