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
 * IC_E_DECODE for a stream that does not decode, or when the library was built without turbojpeg. */
SHARP_API ic_status sharp_measure_jpeg(const void *jpeg, size_t size, const ic_box *box, float iso,
                                       sharp_features *out);
/* The size of the JPEG's image. */
SHARP_API ic_status sharp_jpeg_size(const void *jpeg, size_t size, int32_t *width, int32_t *height);
/* Decode the grey (luma) plane of the half-open region [x0, x1) x [y0, y1) of a JPEG in memory into `out`, an
 * IC_U8 / IC_GREY image of exactly the region's size (its stride, in bytes, may be larger than a row but
 * not negative). The pixels are exactly those of libjpeg-turbo's TJPF_GRAY decode (integer "islow" IDCT).
 * Baseline streams go through the library's luma crop decoder, which parses the rows above the crop without
 * decoding them; other streams through turbojpeg (IC_E_DECODE when the library was built without it).
 * IC_E_ARG for a region outside the image. Thread-safe (per-thread decoder state). */
SHARP_API ic_status sharp_jpeg_luma(const void *jpeg, size_t size, const ic_box *region, const ic_image *out);

#ifdef __cplusplus
}
#endif
#endif
