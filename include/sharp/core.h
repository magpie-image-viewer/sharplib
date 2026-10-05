/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: shared macros, error codes, ISA and version. Included by every other public header. */
#ifndef SHARP_CORE_H
#define SHARP_CORE_H

#include "imgcore/imgcore.h"

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(SHARP_BUILD)
#define SHARP_API __declspec(dllexport)
#else
#define SHARP_API __declspec(dllimport)
#endif
#else
#define SHARP_API __attribute__((visibility("default")))
#endif

/* 3: sharp_features gained tx, tx_ok, tx_s, p_tex (appended). A caller that allocates sharp_features
 * itself must check sharp_version() == SHARP_VERSION before measuring. */
#define SHARP_VERSION 3

#define SHARP_ISA_SCALAR 0
#define SHARP_ISA_AVX2 1
#define SHARP_ISA_AVX512 2
#define SHARP_ISA_NEON 3   /* AArch64; the measurement kernels run the scalar code there, the image maps NEON */

/* Argument policy of every entry point. Every export returns an ic_status (IC_OK = 0, a negative IC_E_* code on
 * failure; see imgcore.h) and writes its results through out-parameters; a violation returns IC_E_ARG:
 * - pointer arguments are required unless documented as optional ("may be NULL", "optional");
 * - an image is an ic_image: IC_GREY for the grey measurements (IC_U8, or IC_F32 where documented), IC_RGB8 with
 *   IC_U8 for the subject finders, IC_CFA_RGGB with IC_U16 for the raw windows; width and height are > 0, the
 *   stride is in elements (bytes for 8-bit images, floats for float images) and its magnitude is at least one
 *   row (width, or 3 * width for interleaved RGB) and at most PTRDIFF_MAX / height; a negative stride means
 *   bottom-up rows, with the data pointer at the top row (a flipped numpy view). The subject finders accept only
 *   a positive stride;
 * - an ic_box is half-open (x0, y0) to (x1, y1), exclusive at the end;
 * - mask, exclude, seed and cam buffers are width x height bytes with row stride = width;
 * - threads: <= 0 means all cores (up to the cap of the shared pool), 1 the calling thread only, n up to n threads.
 * No C++ exception leaves the library: an allocation failure returns IC_E_NOMEM and any other internal failure
 * IC_E_INTERNAL. The outputs of a call that failed are unspecified unless documented otherwise. After a failure
 * sharp_last_error() describes it for the calling thread (valid until the thread's next sharp call). The library
 * is thread-safe except where an entry point says otherwise; a handle may be used by one thread at a time. */

#ifdef __cplusplus
extern "C" {
#endif

SHARP_API int sharp_version(void);
/* Message of the calling thread's last failed call ("" after a success). The pointer stays valid until the
 * thread's next call into sharp. */
SHARP_API const char *sharp_last_error(void);
/* Debug: cumulative per-stage measurement time of the calling thread (16 doubles, ms); reset clears.
 * Stages of the measurement, in execution order: 6 binning and local range, 7 pre-smoothed binned
 * image and its range, 8 full-res blurs (G1, G0.5, G2), 0 noise blocks, 1 gradients and fine
 * structure tensor, 4 coarse scale, 2 steepness tiles (es and es_n), 3 hf band energies, 5 outline
 * blur. Outside the measurement: 9 JPEG crop decode, 10 reading the embedded JPEG from the CR3.
 * (Version 1 had stages 0-5 only; its stage 0 covered 6, 7, 8 and 0.) */
SHARP_API ic_status sharp_profile_ms(double *out16, int32_t reset);
SHARP_API const char *sharp_isa_name(int32_t isa);                   /* "?" for an unknown path */
SHARP_API ic_status sharp_isa_available(int32_t isa, int32_t *out);  /* out = 1 when the CPU can run that path */
SHARP_API ic_status sharp_get_isa(int32_t *out);                     /* the path in use */
/* isa: -1 = auto, else a SHARP_ISA_*; IC_E_ARG if this CPU or build cannot run it. active (optional) receives the
 * path now in use. */
SHARP_API ic_status sharp_set_isa(int32_t isa, int32_t *active);

#ifdef __cplusplus
}
#endif
#endif
