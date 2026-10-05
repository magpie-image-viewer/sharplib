/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Features, decision model and levels. Included by sharp.h; also usable alone. */
#ifndef SHARP_MODEL_H
#define SHARP_MODEL_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Level of the final decision (sharp_features.level). */
#define SHARP_LEVEL_NODATA 0
#define SHARP_LEVEL_SOFT 1
#define SHARP_LEVEL_UNSURE 2
#define SHARP_LEVEL_LIKELY 3
#define SHARP_LEVEL_SHARP 4
#define SHARP_LEVEL_NOEDGE 5
#define SHARP_LEVEL_WRONGPART 6

/* All measurements of one region. NaN = not available. */
typedef struct sharp_features {
    int version;        /* SHARP_ABI_VERSION */
    int crop_w, crop_h; /* analysed crop (box + margin, clipped to the image) */
    ic_box box;         /* measured box inside the image (half-open), after clipping / capping */
    /* noise */
    float noise_sigma;    /* sensor-noise sigma in grey levels (high-pass residual of the flattest 16 px blocks) */
    /* coherent-edge steepness per 160 px tile: |grad| / local range at the top-10 % gradients whose
     * direction agrees with the neighbourhood (structure-tensor coherence >= 0.7), local range >= 40 */
    float es_q50, es_q75, es_max;  /* quantiles over the qualifying tiles; es_q75 is the fa4 "tile75" analogue */
    int tiles, tiles_total, edge_px;
    /* fine detail over grain, natural log of (band energy / white-noise energy at noise_sigma) */
    float hf_snr;         /* band-pass G(0.5) - G(1), roughly 0.15 - 0.35 cycles/px (matches fa4's FFT band) */
    float hp_snr;         /* high-pass Y - G(1) */
    float band_energy, hp_energy;
    /* outline blur: blur sigma (px) of the major step edges from the fine/coarse (sigma 2 / 4) gradient ratio */
    float ob_med, ob_q25, ob_q75;  /* weighted quantiles of the per-point blur sigma */
    int ob_n, ob_cand;           /* points that passed the gates / NMS candidate points */
    /* decision (sharp_model) */
    float p_sharp;        /* probability that the region is sharp */
    int level;          /* SHARP_LEVEL_* */
    float ms;             /* wall time of the measurement, milliseconds (0 when not measured) */
    /* --- noise-robust features (version 2); the default model uses these ---------------------
     * The grain's energy in each operator is measured in the flattest quarter of the 16 px blocks,
     * normalised by the embedded JPEG's noise level function (relative noise variance by grey
     * level), and subtracted at each pixel's / the box's grey level. See README, "Noise-robust
     * features". */
    float noise_ref;      /* high-pass (Y - G1) noise sigma at the mid-tones, grey levels (NLF-normalised) */
    float es_n50, es_n75; /* noise-robust coherent-edge steepness per 160 px tile: gate on the coarse
                             (sigma ~4) structure-tensor coherence >= 0.7 and the pre-smoothed local range
                             >= 40, top 10 % by the G1 gradient, value sqrt(mean((|grad G0.5|^2 - its grain
                             energy) / range^2)) with grad G0.5 the central difference of the G(0.5) image */
    int tiles_n;        /* tiles that qualified for es_n (the most at any grid offset) */
    float hf_n, hp_n;     /* natural log of the band-pass (G0.5 - G1) / high-pass (Y - G1) energy over the box
                             minus the grain's energy in that band, floored at 0.05 grey levels^2 */
    float es_c50, es_c75; /* noise-corrected coherent-edge steepness per 160 px tile: gate on the coherence of
                             the pixel-gradient structure tensor with 0.8 of the expected grain energy removed
                             from its trace (>= 0.7) and the pre-smoothed local range (>= 40); selection and
                             value as es_n (A's es_c, hiso-a).
                             es_n and es_c are the tile quantiles averaged over four grid offsets (0, 40, 80,
                             120 px on both axes), so they do not depend on where the tile grid falls */
    int tiles_c;        /* tiles that qualified for es_c (the most at any grid offset) */
    /* --- texture measure (hiso-tex): sharpness of fine texture without strong edges -------------
     * Energy over the box of two band-passes, b2 = G1 - G2 of Y (~0.07-0.15 cycles/px) and b3 =
     * G1 - G2 of the 2x2-binned image (half that frequency), each minus 1.1 x its expected grain.
     * The grain per band is the smaller of the frame's own estimate (flattest blocks, x 1.25) and a
     * prior by ISO and grey level (src/tex_prior.h, measured on NR-off defocused frames), scaled up by
     * tx_s when the finest band (Y - G0.5) holds more energy than the grain predicts. Defocus removes
     * the finer band first, so tx = texture(b2) / texture(b3) is high on sharp texture and near 0
     * on defocused texture. Without an ISO (iso <= 0) only the frame's estimate is used. See README,
     * "Texture measure". */
    float tx;             /* max(T2, 0) / T3; NaN when tx_ok is 0 */
    int tx_ok;          /* 1 when the coarse band holds texture: T3 > 0 and T3 >= 0.25 x its grain */
    float tx_s;           /* grain self-check factor, 1..2 */
    float p_tex;          /* sigmoid(4 ln(tx / 0.22)); 0 when tx = 0; NaN when tx_ok is 0. When no edge
                             tile qualified (level 'noedge') and tx_ok, p_sharp = p_tex and the level follows
                             from it (set SHARP_TEX=0 to disable this fallback) */
} sharp_features;

/* Logistic decision model, p = sigmoid(b0 + b_es * ES + b_es2 * ES2 + b_hf * HF + b_hp * HP
 * + b_ob * ob_q25 + b_iso * log2(iso / 1600)), where (ES, ES2, HF, HP) are
 *   kind SHARP_MODEL_CONTRAST (the default):   (es_c50, es_n50, hf_n, hp_n);
 *   kind SHARP_MODEL_NOISE_ROBUST:             (es_n50, -,      hf_n, hp_n);
 *   kind SHARP_MODEL_LEGACY (version 1):       (es_q75, -,      hf_snr, hp_snr).
 * Terms with a zero coefficient are skipped. Missing terms (NaN feature) fall back to the submodel
 * without that feature only for ob (b_ob applies when ob_q25 is finite, else the bias shift
 * ob_missing is added). Levels: p >= t_sharp sharp, >= t_likely likely, >= t_unsure unsure, else
 * soft; 'noedge' when no tile qualified (tiles_c, tiles_n resp. tiles); 'wrongpart' when a
 * sharp/likely region has ob_n >= ob_min_n and ob_med >= ob_soft. */
#define SHARP_MODEL_LEGACY 0
#define SHARP_MODEL_NOISE_ROBUST 1
#define SHARP_MODEL_CONTRAST 2
typedef struct sharp_model {
    float b0, b_es, b_hf, b_hp, b_ob, b_iso, ob_missing;
    float t_sharp, t_likely, t_unsure;
    float ob_soft;
    int ob_min_n;
    int kind;             /* SHARP_MODEL_* (version 2) */
    float b_es2;          /* coefficient of the second steepness (es_n50 in kind SHARP_MODEL_CONTRAST) */
} sharp_model;

/* Default model (noise-robust features, coefficients fitted on the user's ratings), the version-1
 * model (legacy features with an ISO term), and the current one. */
SHARP_API ic_status sharp_model_default(sharp_model *m);
SHARP_API ic_status sharp_model_legacy(sharp_model *m);
SHARP_API ic_status sharp_model_get(sharp_model *m);
SHARP_API ic_status sharp_model_set(const sharp_model *m);
/* Apply the model to already measured features (fills p_sharp and level). iso <= 0: no ISO term. */
SHARP_API ic_status sharp_classify(sharp_features *f, float iso);
/* "nodata", "soft", ... for a SHARP_LEVEL_* value; "?" otherwise */
SHARP_API const char *sharp_level_name(int32_t level);

#ifdef __cplusplus
}
#endif
#endif
