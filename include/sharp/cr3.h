/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Canon CR3 files. Included by sharp.h; also usable alone. */
#ifndef SHARP_CR3_H
#define SHARP_CR3_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The embedded JPEG of a CR3 file, as sharp_cr3_jpeg returns it: `data` points at `size` bytes that follow the
 * header in the same allocation, `offset` is where the JPEG starts in the file. Free it with sharp_free_blob. */
typedef struct sharp_blob {
    const uint8_t *data;
    size_t size;
    int64_t offset;
} sharp_blob;

/* The same on a Canon CR3 file: the full-size embedded JPEG is located from the ISO-BMFF
 * header (only the needed bytes are read). The box is in that JPEG's pixels.
 * IC_E_IO for a file that cannot be read, IC_E_FORMAT for a file that is not a CR3 with an embedded JPEG, IC_E_DECODE
 * for an HDR PQ file (its embedded images are HEVC) or a stream that does not decode. */
SHARP_API ic_status sharp_measure_cr3(const char *path, const ic_box *box, float iso, sharp_features *out);
/* Read the embedded JPEG: *out receives a blob (NULL on failure; free it with sharp_free_blob). */
SHARP_API ic_status sharp_cr3_jpeg(const char *path, sharp_blob **out);
/* Frees a blob; NULL is fine. */
SHARP_API void sharp_free_blob(sharp_blob *blob);

/* Multi-frame helper for shoots: measures n CR3 files with `threads` worker threads (<= 0: all cores, up to the
 * cap of the shared pool). boxes: n boxes, isos: n floats (may be NULL), out: n feature structs; rc: n statuses, one
 * per file (may be NULL); *n_ok (may be NULL) receives the number of frames that succeeded. n == 0 does nothing. */
SHARP_API ic_status sharp_measure_cr3_batch(int32_t n, const char *const *paths, const ic_box *boxes, const float *isos,
                                            int32_t threads, sharp_features *out, ic_status *rc, int32_t *n_ok);

#ifdef __cplusplus
}
#endif
#endif
