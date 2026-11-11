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

/* The ABI version. 4: every export takes ic_image / ic_box and returns an ic_status. A caller checks
 * sharp_abi_version() == SHARP_ABI_VERSION at load time, and sharp_struct_size(id) == sizeof(struct) for the
 * structures it allocates itself, before measuring. */
#define SHARP_ABI_VERSION 4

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

SHARP_API int32_t sharp_abi_version(void);

/* Structures whose size sharp_struct_size reports. The ids never change; new structures are appended. */
enum sharp_struct {
    SHARP_STRUCT_FEATURES = 1, /* sharp_features */
    SHARP_STRUCT_DEBUG,        /* sharp_debug */
    SHARP_STRUCT_MASK_EX,      /* sharp_subject_features_ex */
    SHARP_STRUCT_DN_PARAMS,    /* sharp_dn_params */
    SHARP_STRUCT_MH_PARAMS,    /* sharp_mh_params */
    SHARP_STRUCT_KLT_PARAMS,   /* sharp_klt_params */
    SHARP_STRUCT_KLT_RESULT,   /* sharp_klt_blob, the per-frame result record of sharp_klt_get */
    SHARP_STRUCT_PDIFF_PARAMS, /* sharp_pdiff_params */
    SHARP_STRUCT_PDIFF_RESULT, /* sharp_pdiff_blob, the per-frame result record of sharp_pdiff_get */
    SHARP_STRUCT_DEFOCUS_PARAMS, /* sharp_defocus_params */
    SHARP_STRUCT_CRAWL,        /* sharp_crawl_res */
    SHARP_STRUCT_MODEL,        /* sharp_model */
    SHARP_STRUCT_DEBUG_TILE,   /* sharp_debug_tile */
    SHARP_STRUCT_DEBUG_POINT,  /* sharp_debug_point */
    SHARP_STRUCT_SUBJECT_FEATURES, /* sharp_subject_features */
    SHARP_STRUCT_MASK_TILE,    /* sharp_mask_tile */
    SHARP_STRUCT_SUBJECT,      /* sharp_subject */
    SHARP_STRUCT_BLOB,         /* sharp_blob */
    SHARP_STRUCT_RAW_NOISE,    /* sharp_raw_noise */
    SHARP_STRUCT_RAWFEAT,      /* sharp_rawfeat */
    SHARP_STRUCT_DN_INFO,      /* sharp_dn_info */
    SHARP_STRUCT_MH_INFO,      /* sharp_mh_info */
    SHARP_STRUCT_KLT_INFO,     /* sharp_klt_info */
    SHARP_STRUCT_KLT_STEP,     /* sharp_klt_step */
    SHARP_STRUCT_PDIFF_INFO,   /* sharp_pdiff_info */
    SHARP_STRUCT_PDIFF_FRAME,  /* sharp_pdiff_frame */
    SHARP_STRUCT_PDIFF_TARGET, /* sharp_pdiff_target */
    SHARP_STRUCT_DEFOCUS_INFO, /* sharp_defocus_info */
    SHARP_STRUCT_DEFOCUS_CUE,  /* sharp_defocus_cue */
    SHARP_STRUCT_PTRACK_PARAMS, /* sharp_ptrack_params */
    SHARP_STRUCT_PTRACK_CAND,  /* sharp_ptrack_cand */
    SHARP_STRUCT_PTRACK_INPUT, /* sharp_ptrack_input */
    SHARP_STRUCT_PTRACK_TIMES, /* sharp_ptrack_times */
    SHARP_STRUCT_NOISE_FRAME,  /* sharp_noise_frame */
    SHARP_STRUCT_EYE_RESULT,   /* sharp_eye_result */
    SHARP_STRUCT_HEAD_STEP_RESULT, /* sharp_head_step_result */
    SHARP_STRUCT_PATCH_SALIENCY_RESULT, /* sharp_patch_saliency_result */
    SHARP_STRUCT_PATCH_STEP_RESULT,     /* sharp_patch_step_result */
    SHARP_STRUCT_RAW_EDGE_WIDTH,        /* sharp_raw_edge_width */
    SHARP_STRUCT_RAW_GATED_CROSS,       /* sharp_raw_gated_cross */
    SHARP_STRUCT_RAW_GREEN_DETAIL,      /* sharp_raw_green_detail */
    SHARP_STRUCT_MATCH_PART,            /* sharp_match_part_result */
    SHARP_STRUCT_RAW_BAND_LADDER,       /* sharp_raw_band_ladder */
    SHARP_STRUCT_HEATBOX_EDGES,         /* sharp_heatbox_edges (44) */
    SHARP_STRUCT_HEATBOX_DETAIL,        /* sharp_heatbox_detail (45) */
    SHARP_STRUCT_HEATBOX_NOISE,         /* sharp_heatbox_noise (46) */
    SHARP_STRUCT_HEAT_EDGE = 47, /* sharp_heat_edge */
    SHARP_STRUCT_HEAT_GREEN, /* sharp_heat_green */
    SHARP_STRUCT_RAW_CUTOFF, /* sharp_raw_cutoff_result (49) */
    SHARP_STRUCT_FUSION_INPUT,   /* sharp_fusion_input (50) */
    SHARP_STRUCT_FUSION_RESULT,  /* sharp_fusion_result (51) */
    SHARP_STRUCT_FUSION_USER,    /* sharp_fusion_user (52) */
    SHARP_STRUCT_FUSION_BURST_CACHE, /* sharp_fusion_burst_cache (53) */
    SHARP_STRUCT_OB_PARAMS,          /* sharp_ob_params (54) */
    SHARP_STRUCT_OB_MEASURE,         /* sharp_ob_measure (55) */
    SHARP_STRUCT_EMPTY_TARGET2       /* sharp_empty_target2 (56) */
};
/* sizeof of one of the structures above as this library was built, in bytes; 0 for an unknown id. */
SHARP_API int32_t sharp_struct_size(int32_t id);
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
SHARP_API const char *sharp_isa_name(int32_t isa); /* "?" for an unknown path */
SHARP_API ic_status sharp_isa_available(int32_t isa, int32_t *out); /* out = 1 when the CPU can run that path */
SHARP_API ic_status sharp_get_isa(int32_t *out); /* the path in use */
/* isa: -1 = auto, else a SHARP_ISA_*; IC_E_ARG if this CPU or build cannot run it. active (optional) receives the
 * path now in use. */
SHARP_API ic_status sharp_set_isa(int32_t isa, int32_t *active);

#ifdef __cplusplus
}
#endif
#endif
