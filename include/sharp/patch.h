/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Generic Non-Neural Landmark/Patch Tracker with Texture Saliency & Drift Gating. */
#ifndef SHARP_PATCH_H
#define SHARP_PATCH_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sharp_patch_saliency_result {
    float min_eigenvalue;  /* Shi-Tomasi lambda_min of structure tensor */
    float trace;           /* Total gradient energy */
    float rms_contrast;    /* Root-mean-square intensity contrast */
    int is_trackable;      /* 1 if min_eigenvalue >= 15.0 and rms_contrast >= 10.0 */
} sharp_patch_saliency_result;

typedef struct sharp_patch_step_result {
    float dx, dy;          /* Translation in pixels */
    float ncc;             /* Normalized cross-correlation score [-1, 1] */
    float psr;             /* Peak-to-sidelobe ratio */
    float fb_error;        /* Forward-backward error in pixels */
    int is_valid;          /* 1 if fb_error <= 2.5 and ncc >= 0.40 */
} sharp_patch_step_result;

/* Evaluate texture saliency of a patch crop using structure tensor and RMS contrast.
 * patch: IC_GREY, IC_U8 image.
 * res: filled with saliency results. */
SHARP_API ic_status sharp_patch_saliency(const ic_image *patch, sharp_patch_saliency_result *res);

/* Track landmark patch from ref_patch to cur_crop with forward-backward drift gating.
 * ref_patch: reference patch or crop (IC_GREY, IC_U8).
 * cur_crop: current frame search crop (IC_GREY, IC_U8).
 * search_radius: maximum search radius in pixels.
 * res: filled with tracking results. */
SHARP_API ic_status sharp_patch_step(const ic_image *ref_patch, const ic_image *cur_crop, float search_radius,
                                     sharp_patch_step_result *res);

#ifdef __cplusplus
}
#endif

#endif
