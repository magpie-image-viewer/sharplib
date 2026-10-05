/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Measure a grey image. Included by sharp.h; also usable alone. */
#ifndef SHARP_MEASURE_H
#define SHARP_MEASURE_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Measure a box of a grey image (IC_GREY; IC_U8, or IC_F32 in the grey levels 0-255 scale). The box (half-open, in
 * image pixels) is clipped to the image and capped to its central 1200 px per side; the crop analysed is the box
 * plus a 32 px margin. iso: the frame's ISO for the decision (<= 0 = none). Every value in the analysed crop of
 * a float image must be finite; NaN or +-inf there gives IC_E_ARG. IC_E_SMALL when the clipped box is smaller than
 * 32 px a side. out->box is the measured box. */
SHARP_API ic_status sharp_measure(const ic_image *img, const ic_box *box, float iso, sharp_features *out);

#ifdef __cplusplus
}
#endif
#endif
