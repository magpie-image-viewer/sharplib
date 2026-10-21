/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Fusion Score and weights math. Included by sharp.h; also usable alone. */
#ifndef SHARP_FUSION_H
#define SHARP_FUSION_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sharp_fusion_input {
    double sn_ref;      /* Reference-exposure Frame Noise (<= 0 or NaN triggers J5) */
    double fa_p;        /* Box p (NaN if missing) */
    double fa_tile75;   /* Coherent edge steepness (NaN if missing) */
    double x_E;         /* RAW Edge Width (NaN if missing) */
    double es_n50;      /* Coarse edge steepness for les = ln(es_n50) */
    double tdf;         /* Detail SNR fine band */
    double tdm;         /* Detail SNR mid band */
    double airy;        /* Diffraction disc in sensor px (0 if unknown) */
    int32_t box_src;    /* 0 = RAW Box, 1 = JPEG Box */
    int32_t reserved;   /* Padding / reserved */
} sharp_fusion_input;

typedef struct sharp_fusion_result {
    int32_t model;      /* 0 = Main, 1 = J5 */
    double score;       /* S, 0 to 100 (NaN for J5) */
    int32_t level;      /* 0=Sharp, 1=Likely, 2=Soft, 3=VerySoft */
    int32_t capped;     /* 0=None, 1=NoEdge, 2=OverNoise */
    double u_hat;       /* Estimated blur log2 px (NaN for J5) */
    double u_abs;       /* Burst-anchored blur log2 px (NaN for J5) */
    double u_lim;       /* System limit log2 px (NaN for J5) */
    double e;           /* Excess blur u_abs - u_lim (NaN for J5) */
    double p_blur3;     /* P(D < 3px) */
    double logit;       /* Logit of p_blur3 */
    double c_term;      /* Stage A burst-centred term C */
} sharp_fusion_result;

/* User overlay balances (optional) */
typedef struct sharp_fusion_user {
    double b[4];        /* 4 noise band balances in [-1, +1] */
    double w_inputs[6]; /* Optional log2 multipliers for inputs: fa_p, fa_tile75, x_E, les, tdf, tdm */
    double c_shift;     /* Intercept shift */
    double n_scale;     /* Noise scale */
    double h_scale;     /* High-noise tile75 scale */
} sharp_fusion_user;

/* Single frame scoring: C = 0, medians = frame's own values */
SHARP_API ic_status sharp_fusion_score_single(const sharp_fusion_input *input,
                                              const sharp_fusion_user *user,   /* NULL for shipped defaults */
                                              sharp_fusion_result *out);

/* Burst scoring: handles burst-centering and best-frame anchoring */
SHARP_API ic_status
sharp_fusion_score_burst(const sharp_fusion_input *inputs, int32_t count,
                         double max_reg,                  /* max registration displacement (px); NaN for unadjusted */
                         const sharp_fusion_user *user,   /* NULL for shipped defaults */
                         sharp_fusion_result *outs);

/* Diagnostic: returns linear weight of an input at a given Ln */
SHARP_API ic_status
sharp_fusion_weight_at(int32_t input_index,             /* 0: fa_p, 1: fa_tile75, 2: x_E, 3: les, 4: tdf, 5: tdm */
                       double ln, double max_reg, /* max registration displacement (px); NaN for unadjusted */
                       double *out_weight);

/* Burst cache for fast re-scoring when user overlay parameters (sliders) change */
typedef struct sharp_fusion_burst_cache {
    int32_t count;          /* Total frame count */
    int32_t main_count;     /* Number of main (non-J5) frames */
    double max_reg;         /* max registration displacement (px) */
    double med[12];         /* 12 feature medians across main frames */
    double w_base[12];      /* Stage A base weights */
    void *internal;         /* Internal precomputed frame arrays and J5 cache */
} sharp_fusion_burst_cache;

/* Create and initialize a burst cache from inputs. Free with sharp_fusion_burst_cache_free. */
SHARP_API ic_status sharp_fusion_burst_cache_create(const sharp_fusion_input *inputs, int32_t count, double max_reg,
                                                    sharp_fusion_burst_cache **out_cache);

/* Rapidly score burst using precomputed cache and user overlay parameters. */
SHARP_API ic_status sharp_fusion_score_burst_cached(const sharp_fusion_burst_cache *cache,
                                                    const sharp_fusion_user *user, sharp_fusion_result *outs);

/* Free resources allocated by sharp_fusion_burst_cache_create. */
SHARP_API void sharp_fusion_burst_cache_free(sharp_fusion_burst_cache *cache);

#ifdef __cplusplus
}
#endif
#endif
