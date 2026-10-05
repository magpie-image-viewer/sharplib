/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: shared macros, error codes, ISA and version. Included by every other public header. */
#ifndef SHARP_CORE_H
#define SHARP_CORE_H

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

#define SHARP_OK 0
#define SHARP_E_ARG -1
#define SHARP_E_NOMEM -2
#define SHARP_E_SMALL -3   /* the box is too small to measure (< 32 px a side) */
#define SHARP_E_JPEG -4   /* JPEG decode failed (or the library was built without turbojpeg) */
#define SHARP_E_IO -5   /* file could not be read */
#define SHARP_E_FORMAT -6   /* not a CR3 with an embedded JPEG (unknown or damaged layout) */
#define SHARP_E_HEVC -7   /* an HDR PQ CR3: the embedded images are HEVC, there is no full-size JPEG */
#define SHARP_E_INTERNAL                                                                                               \
    -8   /* unexpected internal error (a C++ exception inside the library, for example
                               * a thread or mutex failure); no C++ exception ever leaves the library */

/* Argument policy of every entry point (a violation returns SHARP_E_ARG; void functions do nothing):
 * - pointer arguments are required unless documented as optional ("may be NULL", "optional");
 * - image width and height are > 0;
 * - the row stride of an image is given in elements (bytes for 8-bit images, floats for float images) and its
 *   magnitude is at least one row (width, or 3 * width for interleaved RGB) and at most PTRDIFF_MAX / height;
 *   a negative stride means bottom-up rows, with the image pointer at the top row (a flipped numpy view).
 *   The subject finders (sharp_subject_rgb*) accept only a positive stride;
 * - mask, exclude, seed and cam buffers are width x height bytes with row stride = width.
 * No C++ exception leaves the library: an allocation failure returns SHARP_E_NOMEM and any other internal
 * failure SHARP_E_INTERNAL (void functions then leave their output unchanged, or partly written for
 * sharp_classify). The outputs of a call that failed are unspecified unless documented otherwise. */

#ifdef __cplusplus
extern "C" {
#endif

SHARP_API int sharp_version(void);
/* Debug: cumulative per-stage measurement time of the calling thread (16 doubles, ms); reset clears.
 * Stages of the measurement, in execution order: 6 binning and local range, 7 pre-smoothed binned
 * image and its range, 8 full-res blurs (G1, G0.5, G2), 0 noise blocks, 1 gradients and fine
 * structure tensor, 4 coarse scale, 2 steepness tiles (es and es_n), 3 hf band energies, 5 outline
 * blur. Outside the measurement: 9 JPEG crop decode, 10 reading the embedded JPEG from the CR3.
 * (Version 1 had stages 0-5 only; its stage 0 covered 6, 7, 8 and 0.) */
SHARP_API void sharp_profile_ms(double *out16, int reset);
SHARP_API const char *sharp_isa_name(int isa);
SHARP_API int sharp_isa_available(int isa);     /* 1 when the CPU can run that path */
SHARP_API int sharp_get_isa(void);              /* the path in use (SHARP_E_INTERNAL on a mutex failure) */
SHARP_API int sharp_set_isa(int isa); /* -1 = auto; returns the path now in use, SHARP_E_ARG if unsupported */

#ifdef __cplusplus
}
#endif
#endif
