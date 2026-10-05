/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Measure a grey image. Included by sharp.h; also usable alone. */
#ifndef SHARP_MEASURE_H
#define SHARP_MEASURE_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Measure a box of an 8-bit grey image (row stride in bytes). The box is (x0, y0, x1, y1) in
 * image pixels, clipped to the image and capped to its central 1200 px per side; the crop
 * analysed is the box plus a 32 px margin. iso: the frame's ISO for the decision (<= 0 = none). */
SHARP_API int sharp_measure_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                               sharp_features *out);
/* same, from a float grey image (grey levels 0-255 scale); stride in floats. Every value in the
 * analysed crop (box + 32 px margin, clipped) must be finite; NaN or +-inf there gives SHARP_E_ARG. */
SHARP_API int sharp_measure_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                                sharp_features *out);

#ifdef __cplusplus
}
#endif
#endif
