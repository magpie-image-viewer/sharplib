/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Canon CR3 files. Included by sharp.h; also usable alone. */
#ifndef SHARP_CR3_H
#define SHARP_CR3_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The same on a Canon CR3 file: the full-size embedded JPEG is located from the ISO-BMFF
 * header (only the needed bytes are read). The box is in that JPEG's pixels. */
SHARP_API int sharp_measure_cr3(const char *path, const int box[4], float iso, sharp_features *out);
/* Locate the embedded JPEG: returns its byte offset and size (and dimensions when asked).
 * buf (optional): receives a malloc'd copy of the JPEG bytes (free with sharp_free). */
SHARP_API int sharp_cr3_jpeg(const char *path, uint64_t *offset, uint64_t *size, void **buf);
SHARP_API void sharp_free(void *p);

/* Multi-frame helper for shoots: measures n CR3 files with `threads` worker threads (0 = all
 * cores). boxes: n * 4 ints, isos: n floats (may be NULL), out: n feature structs; rc: n return
 * codes (may be NULL). Returns the number of frames that succeeded. */
SHARP_API int sharp_measure_cr3_batch(int n, const char *const *paths, const int *boxes, const float *isos, int threads,
                                      sharp_features *out, int *rc);

#ifdef __cplusplus
}
#endif
#endif
