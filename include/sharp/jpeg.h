/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Measure and decode a JPEG in memory. Included by sharp.h; also usable alone. */
#ifndef SHARP_JPEG_H
#define SHARP_JPEG_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The same on a JPEG in memory: only the needed crop is decoded (libjpeg-turbo 3, grey plane).
 * Returns SHARP_E_JPEG if the library was built without turbojpeg. */
SHARP_API int sharp_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out);
SHARP_API int sharp_jpeg_size(const void *jpeg, size_t size, int *width, int *height);
/* Decode the grey (luma) plane of [x0, x1) x [y0, y1) of a JPEG in memory into out (uint8, row stride
 * `stride` bytes >= x1 - x0). The pixels are exactly those of libjpeg-turbo's TJPF_GRAY decode (integer
 * "islow" IDCT). Baseline streams go through the library's luma crop decoder, which parses the rows above
 * the crop without decoding them; other streams through turbojpeg (SHARP_E_JPEG when the library was built
 * without it). SHARP_E_ARG for a region outside the image. Thread-safe (per-thread decoder state). */
SHARP_API int sharp_jpeg_luma_u8(const void *jpeg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out,
                                 ptrdiff_t stride);

#ifdef __cplusplus
}
#endif
#endif
