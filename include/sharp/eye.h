/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Bird Eye & Rigid Head Tracker (FRST + Lucas-Kanade). */
#ifndef SHARP_EYE_H
#define SHARP_EYE_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sharp_eye_result {
    float x, y;             /* Subpixel eye center in crop coordinates */
    float radius;           /* Detected pupil/iris radius */
    float score;            /* Radial symmetry peak strength */
    float glint_x, glint_y; /* Specular highlight / catchlight position */
    int has_glint;          /* 1 if sharp catchlight found, 0 otherwise */
    float contrast;         /* Pupil min vs iris/surround max contrast */
} sharp_eye_result;

typedef struct sharp_head_step_result {
    float dx, dy;           /* Translation of head (pixels) */
    float dtheta;           /* In-plane rotation (radians) */
    float dscale;           /* Scale change */
    float eye_x, eye_y;     /* Updated eye position in new crop */
    float lk_residual;      /* Normalized LK alignment error */
    float eye_score;        /* Radial symmetry score at new eye */
    int is_occluded;        /* 1 if eye is occluded / turned away */
} sharp_head_step_result;

/* Detect bird eye within a grayscale image crop using Fast Radial Symmetry Transform (FRST).
 * crop: IC_GREY, IC_U8 image.
 * r_min, r_max: search radii in pixels (e.g. 6.0 to 24.0).
 * res: filled with detection results. */
SHARP_API ic_status sharp_eye_detect(const ic_image *crop, float r_min, float r_max, sharp_eye_result *res);

/* Track rigid head and refine eye landmark between reference head template and current frame crop.
 * ref_head: previous head patch (IC_GREY, IC_U8).
 * cur_crop: current frame search crop (IC_GREY, IC_U8).
 * ref_eye_x, ref_eye_y: prior eye position in ref_head coordinates.
 * res: filled with tracking results. */
SHARP_API ic_status sharp_head_step(const ic_image *ref_head, const ic_image *cur_crop, float ref_eye_x,
                                    float ref_eye_y, sharp_head_step_result *res);

#ifdef __cplusplus
}
#endif

#endif
