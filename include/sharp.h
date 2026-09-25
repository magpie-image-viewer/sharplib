/* sharp: CPU-only image sharpness / focus features for bird-photo culling (Canon R5 II tools).
 *
 * Plain C ABI. One shared library holds a portable scalar path, an AVX2 path and an AVX-512
 * path; the fastest one the CPU supports is picked at load time (override with the environment
 * variable SHARP_ISA=scalar|avx2|avx512 or sharp_set_isa()).
 *
 * All functions are thread-safe; each call uses its own thread-local scratch memory.
 * Return codes: 0 = ok, SHARP_E_* < 0 otherwise.
 */
#ifndef SHARP_H
#define SHARP_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(SHARP_BUILD)
#    define SHARP_API __declspec(dllexport)
#  else
#    define SHARP_API __declspec(dllimport)
#  endif
#else
#  define SHARP_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SHARP_VERSION 1

#define SHARP_ISA_SCALAR 0
#define SHARP_ISA_AVX2   1
#define SHARP_ISA_AVX512 2

#define SHARP_OK          0
#define SHARP_E_ARG      -1
#define SHARP_E_NOMEM    -2
#define SHARP_E_SMALL    -3   /* the box is too small to measure (< 32 px a side) */
#define SHARP_E_JPEG     -4   /* JPEG decode failed (or the library was built without turbojpeg) */
#define SHARP_E_IO       -5   /* file could not be read */
#define SHARP_E_FORMAT   -6   /* not a CR3 with an embedded JPEG */

/* Band of the final decision (sharp_features.band). */
#define SHARP_BAND_NODATA    0
#define SHARP_BAND_SOFT      1
#define SHARP_BAND_UNSURE    2
#define SHARP_BAND_LIKELY    3
#define SHARP_BAND_SHARP     4
#define SHARP_BAND_NOEDGE    5
#define SHARP_BAND_WRONGPART 6

/* All measurements of one region. NaN = not available. */
typedef struct sharp_features {
    int   version;        /* SHARP_VERSION */
    int   crop_w, crop_h; /* analysed crop (box + margin, clipped to the image) */
    int   box[4];         /* measured box inside the image (x0, y0, x1, y1), after clipping / capping */
    /* noise */
    float noise_sigma;    /* sensor-noise sigma in grey levels (high-pass residual of the flattest 16 px blocks) */
    /* coherent-edge steepness per 160 px tile: |grad| / local range at the top-10 % gradients whose
     * direction agrees with the neighbourhood (structure-tensor coherence >= 0.7), local range >= 40 */
    float es_q50, es_q75, es_max;  /* quantiles over the qualifying tiles; es_q75 is the fa4 "tile75" analogue */
    int   tiles, tiles_total, edge_px;
    /* fine detail over grain, natural log of (band energy / white-noise energy at noise_sigma) */
    float hf_snr;         /* band-pass G(0.5) - G(1), roughly 0.15 - 0.35 cycles/px (matches fa4's FFT band) */
    float hp_snr;         /* high-pass Y - G(1) */
    float band_energy, hp_energy;
    /* outline blur: blur sigma (px) of the major step edges from the fine/coarse (sigma 2 / 4) gradient ratio */
    float ob_med, ob_q25, ob_q75;  /* weighted quantiles of the per-point blur sigma */
    int   ob_n, ob_cand;           /* points that passed the gates / NMS candidate points */
    /* decision (sharp_model) */
    float p_sharp;        /* probability that the region is sharp */
    int   band;           /* SHARP_BAND_* */
    float ms;             /* wall time of the measurement, milliseconds (0 when not measured) */
} sharp_features;

/* Logistic decision model, p = sigmoid(b0 + b_es * es_q75 + b_hf * hf_snr + b_hp * hp_snr
 * + b_ob * ob_q25 + b_iso * log2(iso / 1600)); missing terms (NaN feature) fall back to the
 * submodel without that feature only for ob (b_ob applies when ob_q25 is finite, else the bias
 * shift ob_missing is added). Bands: p >= t_sharp sharp, >= t_likely likely, >= t_unsure unsure,
 * else soft; 'noedge' when no tile qualified; 'wrongpart' when a sharp/likely region has
 * ob_n >= ob_min_n and ob_med >= ob_soft. */
typedef struct sharp_model {
    float b0, b_es, b_hf, b_hp, b_ob, b_iso, ob_missing;
    float t_sharp, t_likely, t_unsure;
    float ob_soft; int ob_min_n;
} sharp_model;

SHARP_API int         sharp_version(void);
/* Debug: cumulative per-stage measurement time of the calling thread (16 doubles, ms); reset clears. */
SHARP_API void        sharp_profile_ms(double *out16, int reset);
SHARP_API const char *sharp_isa_name(int isa);
SHARP_API int         sharp_isa_available(int isa);     /* 1 when the CPU can run that path */
SHARP_API int         sharp_get_isa(void);              /* the path in use */
SHARP_API int         sharp_set_isa(int isa);           /* -1 = auto; returns the path now in use, SHARP_E_ARG if unsupported */

/* Default model (the coefficients fitted on the user's ratings) and the current one. */
SHARP_API void sharp_model_default(sharp_model *m);
SHARP_API void sharp_model_get(sharp_model *m);
SHARP_API void sharp_model_set(const sharp_model *m);
/* Apply the model to already measured features (fills p_sharp and band). iso <= 0: no ISO term. */
SHARP_API void sharp_classify(sharp_features *f, float iso);
SHARP_API const char *sharp_band_name(int band);

/* Measure a box of an 8-bit grey image (row stride in bytes). The box is (x0, y0, x1, y1) in
 * image pixels, clipped to the image and capped to its central 1200 px per side; the crop
 * analysed is the box plus a 32 px margin. iso: the frame's ISO for the decision (<= 0 = none). */
SHARP_API int sharp_measure_u8(const uint8_t *img, int width, int height, ptrdiff_t stride,
                               const int box[4], float iso, sharp_features *out);
/* same, from a float grey image (grey levels 0-255 scale); stride in floats */
SHARP_API int sharp_measure_f32(const float *img, int width, int height, ptrdiff_t stride,
                                const int box[4], float iso, sharp_features *out);

/* The same on a JPEG in memory: only the needed crop is decoded (libjpeg-turbo 3, grey plane).
 * Returns SHARP_E_JPEG if the library was built without turbojpeg. */
SHARP_API int sharp_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out);
SHARP_API int sharp_jpeg_size(const void *jpeg, size_t size, int *width, int *height);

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
SHARP_API int sharp_measure_cr3_batch(int n, const char *const *paths, const int *boxes, const float *isos,
                                      int threads, sharp_features *out, int *rc);

#ifdef __cplusplus
}
#endif
#endif
