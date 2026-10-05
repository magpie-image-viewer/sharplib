/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The decision model (built-in default, legacy, and the one set through sharp_model_set). */
#define SHARP_BUILD 1
#include "sharp.h"
#include "internal.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace sharp {

/* ------------------------------------------------------------------ model */

const Params &params()
{
    static const Params p;
    return p;
}

sharp_model g_model;
bool g_model_init = false;
std::mutex g_model_mutex;

void model_legacy(sharp_model *m)
{
    /* The Magpie fa4 box logistic (field/focus_abs.py: B0 -6.2068, B_TILE 19.9578, B_HF 0.6478,
     * B_ISO 0.2835) expressed in this library's features.  es_q75 reproduces fa_tile75
     * (r 0.998).  hf_snr is a different band-pass statistic; on the 837 testsel frames the
     * affine map fa_hf ~ 1.5 * hf_snr + 0.75 gives the closest band agreement with fa4
     * (tools/fa4_swap.py), so b_hf = 0.6478 * 1.5 and b0 = -6.2068 + 0.6478 * 0.75.
     * ob_n counts half-resolution outline samples, about 0.45 x fa4's count, so fa4's
     * OB_MIN_N 50 becomes 22 (agreement 1.000 on the same frames).  See README, "Accuracy". */
    m->b0 = -5.72095f;
    m->b_es = 19.9578f;
    m->b_hf = 0.9717f;
    m->b_hp = 0.0f;
    m->b_ob = 0.0f;
    m->b_iso = 0.2835f;
    m->ob_missing = 0.0f;
    m->t_sharp = 0.80f;
    m->t_likely = 0.50f;
    m->t_unsure = 0.20f;
    m->ob_soft = 3.0f;
    m->ob_min_n = 22;
    m->kind = SHARP_MODEL_LEGACY;
    m->b_es2 = 0.0f;
}

void model_default(sharp_model *m)
{
    /* Contrast model, no ISO term: logistic regression (ridge 1e-2 on standardised features, as
     * tools/evaluate.py) of the user's pass/fail ratings on es_c50, es_n50 and ob_q25 over the 245
     * rated frames (of 249) of the 837-frame testsel manifest that have all three. The fit weighs
     * es_c50 and es_n50 almost exactly oppositely, i.e. it reads their difference: the steepness of
     * the edges that are coherent at the fine scale (feather detail) beyond that of the edges
     * coherent at the coarse scale (outlines). Both are noise-corrected, so no ISO term is needed.
     * Both are averaged over 16 tile grids (every pair of x and y offsets), so the fit does not depend
     * on one grid placement.
     * The specification was chosen after trying about 14 on the same 249 labels, so its gain over the
     * legacy model is not proven. Refitted on the features with the grain cap (hiso-grain merge; the
     * cap changes 14 of the rated frames): LOBO accuracy 0.755 [0.705, 0.808], 10-fold x 20 0.750, OOF
     * AUC 0.796 (before the cap: 0.743 / 0.740 / 0.794, coefficients b0 -1.06678, b_es 103.02996,
     * b_es2 -105.25757, b_ob -0.77780, ob_missing -0.92021). The texture fallback does not change the
     * edge features, so it does not enter the fit. Refitted on the 16 independent-offset grids
     * (hiso-cover): LOBO accuracy 0.775 [0.728, 0.824], 10-fold x 20 0.770, OOF AUC 0.810. With
     * SHARP_TILES=legacy (the 4 diagonal grids) the grain-cap coefficients above are used, so that
     * setting reproduces the previous release. README, "Accuracy"; refit with
     * tools/hiso/fit_model.py --cols es_c50,es_n50,ob_q25. */
    model_legacy(m);
    const char *tiles = getenv("SHARP_TILES");
    if (tiles && (!strcmp(tiles, "legacy") || !strcmp(tiles, "0"))) {
        m->b0 = -0.90882f;
        m->b_es = 100.68669f;
        m->b_es2 = -103.24812f;
        m->b_ob = -0.83117f;
        m->ob_missing = -0.98336f;
    } else {
        m->b0 = -0.76648f;
        m->b_es = 122.11794f;
        m->b_es2 = -127.61960f;
        m->b_ob = -0.81939f;
        m->ob_missing = -0.96942f;   /* b_ob x median ob_q25: the ob term imputed when ob is not measured */
    }
    m->b_hf = 0.0f;
    m->b_hp = 0.0f;
    m->b_iso = 0.0f;
    m->kind = SHARP_MODEL_CONTRAST;
}

/* a copy of the current model, taken under the lock: a reference would be read after the lock is
 * released, racing with sharp_model_set */
sharp_model model()
{
    std::lock_guard<std::mutex> lk(g_model_mutex);
    if (!g_model_init) {
        model_default(&g_model);
        g_model_init = true;
    }
    return g_model;
}
} // namespace sharp
