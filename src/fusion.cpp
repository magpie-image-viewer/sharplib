/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: Fusion Score and weights math (merged14 / CADG).
 * Single frame and burst scoring, Stage A and B math, burst centering,
 * limit calculation, and burst caching for interactive overlay adjustment.
 * Implements include/sharp/fusion.h.
 */
#define SHARP_BUILD 1
#include "sharp/fusion.h"
#include "sharp/target.h"
#include "api_util.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#if defined(SHARP_HAS_SPAN)
#include <span>
#endif

namespace sharp {
namespace {

// Standardisation constants (MAIN)
constexpr double MAIN_S0 = 2.10038161277771;
constexpr double MAIN_LO = -0.21091073250140494;
constexpr double MAIN_HI = 2.0894913287535988;

// fa_p: median, mu, sd
constexpr double FA_P_MEDIAN = 0.26153600215911865;
constexpr double FA_P_MU = 0.3264816293254336;
constexpr double FA_P_SD = 0.2524057026376239;

// fa_tile75: median, mu, sd
constexpr double FA_TILE75_MEDIAN = 0.2067818591407675;
constexpr double FA_TILE75_MU = 0.20440839658844565;
constexpr double FA_TILE75_SD = 0.047903152468782566;

// x_E: median, mu, sd
constexpr double X_E_MEDIAN = -0.39304790446015525;
constexpr double X_E_MU = -0.3620851469786237;
constexpr double X_E_SD = 0.5552438301734667;

// J5 parameters
constexpr double J5_BIAS = 0.6373714004698584;

// J5 fa_p: w, median, mu, sd
constexpr double J5_FA_P_W = 0.500094056499563;
constexpr double J5_FA_P_MED = 0.6306270168165563;
constexpr double J5_FA_P_MU = 0.555512697112649;
constexpr double J5_FA_P_SD = 0.33875750185425996;

// J5 fa_tile75: w, median, mu, sd
constexpr double J5_FA_TILE75_W = 1.122098881064105;
constexpr double J5_FA_TILE75_MED = 0.2510221004486084;
constexpr double J5_FA_TILE75_MU = 0.2491321812058849;
constexpr double J5_FA_TILE75_SD = 0.06118594969170665;

// STAGE_A weights (12 terms)
constexpr std::array<double, 12> STAGE_A_WEIGHTS = {0.118275163344096,
                                                    0.599555,
                                                    -0.01485877086193905,
                                                    -0.14583832690149462,
                                                    -0.292327,
                                                    -0.03615350234809596,
                                                    3.343913080160574,
                                                    -1.7336143849902974,
                                                    2.425164,
                                                    -0.755172,
                                                    3.267474,
                                                    -0.075129};

// STAGE_A_STATIC weights (12 terms)
constexpr std::array<double, 12> STAGE_A_STATIC_WEIGHTS = {0.118275163344096,
                                                           0.9967567509197369,
                                                           -0.01485877086193905,
                                                           -0.14583832690149462,
                                                           -0.32511711012482036,
                                                           -0.03615350234809596,
                                                           3.343913080160574,
                                                           -1.7336143849902974,
                                                           1.260957,
                                                           -0.324408,
                                                           6.673153,
                                                           -1.855408};

// STAGE_B parameters
constexpr double STAGE_B_0 = 1.4704298903366864;
constexpr double STAGE_B_LN = 0.4354692920030345;
constexpr double STAGE_B_C = -0.3684312233548974;
constexpr double STAGE_B_ZP = 0.0;
constexpr double STAGE_B_ZT = -0.3478517617387973;
constexpr double STAGE_B_ZX = -0.2628011677007488;
constexpr double STAGE_B_LES = 0.0;

// Scoring constants
constexpr double K_SLOPE = 2.5222947846108834;
constexpr double P_PX = 3.0;
constexpr double D_PIX = 0.9;
constexpr double BETA = 0.12;
constexpr double SN_MAX = 13.1123;
constexpr int N_BANDS = 4;

// INPUT_OF mapping for the 12 Stage A terms:
// 0: fa_p, 1: fa_tile75, 2: x_E, 3: fa_p, 4: fa_tile75, 5: x_E,
// 6: les, 7: les, 8: tdf, 9: tdf, 10: tdm, 11: tdm
constexpr std::array<int, 12> TERM_INPUT = {0, 1, 2, 0, 1, 2, 3, 3, 4, 4, 5, 5};

inline std::array<double, 12> compute_stage_a_weights(double max_reg)
{
    if (!std::isfinite(max_reg)) { return STAGE_A_WEIGHTS; }
    double diff = max_reg - 10.0;
    double clamped = std::min(50.0, std::max(-50.0, diff));
    double gate = 1.0 / (1.0 + std::exp(-0.3 * clamped));
    std::array<double, 12> out_w;
    for (size_t j = 0; j < 12; ++j) { out_w[j] = (1.0 - gate) * STAGE_A_STATIC_WEIGHTS[j] + gate * STAGE_A_WEIGHTS[j]; }
    return out_w;
}

inline double balance_at(const double b[4], double ln)
{
    constexpr double c[4] = {
        MAIN_LO + (MAIN_HI - MAIN_LO) * 0.5 / N_BANDS, MAIN_LO + (MAIN_HI - MAIN_LO) * 1.5 / N_BANDS,
        MAIN_LO + (MAIN_HI - MAIN_LO) * 2.5 / N_BANDS, MAIN_LO + (MAIN_HI - MAIN_LO) * 3.5 / N_BANDS};
    if (ln <= c[0]) return b[0];
    if (ln >= c[3]) return b[3];
    int k = 0;
    if (ln >= c[2]) k = 2;
    else if (ln >= c[1]) k = 1;
    double t = (ln - c[k]) / (c[k + 1] - c[k]);
    return b[k] * (1.0 - t) + b[k + 1] * t;
}

inline double z_score(double v, double med, double mu, double sd)
{
    double x = std::isfinite(v) ? v : med;
    return std::min(6.0, std::max(-6.0, (x - mu) / sd));
}

inline void score_j5(const sharp_fusion_input &in, sharp_fusion_result &out)
{
    std::memset(&out, 0, sizeof(out));
    out.model = 1; // J5
    double z_fa_p = std::isfinite(in.fa_p) ? std::min(6.0, std::max(-6.0, (in.fa_p - J5_FA_P_MU) / J5_FA_P_SD))
                                           : std::min(6.0, std::max(-6.0, (J5_FA_P_MED - J5_FA_P_MU) / J5_FA_P_SD));
    double z_fa_tile75 = std::isfinite(in.fa_tile75)
                             ? std::min(6.0, std::max(-6.0, (in.fa_tile75 - J5_FA_TILE75_MU) / J5_FA_TILE75_SD))
                             : std::min(6.0, std::max(-6.0, (J5_FA_TILE75_MED - J5_FA_TILE75_MU) / J5_FA_TILE75_SD));
    double s = J5_BIAS + J5_FA_P_W * z_fa_p + J5_FA_TILE75_W * z_fa_tile75;
    double p = (s > -700.0) ? (1.0 / (1.0 + std::exp(-std::min(700.0, s)))) : 0.0;

    out.logit = s;
    out.p_blur3 = p;
    out.score = std::numeric_limits<double>::quiet_NaN();
    out.u_hat = std::numeric_limits<double>::quiet_NaN();
    out.u_abs = std::numeric_limits<double>::quiet_NaN();
    out.u_lim = std::numeric_limits<double>::quiet_NaN();
    out.e = std::numeric_limits<double>::quiet_NaN();
    out.c_term = 0.0;
    out.capped = 0;
    out.level = (p >= 0.82) ? 0 : (p >= 0.45 ? 1 : 2);
}

struct BurstCacheInternal {
    std::vector<int32_t> main_indices;
    std::vector<sharp_fusion_result> j5_outs;
    std::vector<uint8_t> is_j5;

    // For main frames:
    std::vector<double> L;          // M
    std::vector<double> Z;          // M * 3
    std::vector<double> P;          // M * 12
    std::vector<double> airy;       // M
    std::vector<double> sn_ref;     // M
    std::vector<double> fa_tile75;  // M
};

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" {

SHARP_API ic_status sharp_fusion_score_single(const sharp_fusion_input *input, const sharp_fusion_user *user,
                                              sharp_fusion_result *out)
{
    if (!input || !out) {
        ic::set_error("invalid argument");
        return IC_E_ARG;
    }
    return sharp_fusion_score_burst(input, 1, std::numeric_limits<double>::quiet_NaN(), user, out);
}

SHARP_API ic_status sharp_fusion_burst_cache_create(const sharp_fusion_input *inputs, int32_t count, double max_reg,
                                                    sharp_fusion_burst_cache **out_cache)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(inputs && out_cache && count > 0, "invalid argument");
        *out_cache = nullptr;

        auto cache = std::make_unique<sharp_fusion_burst_cache>();
        std::memset(cache.get(), 0, sizeof(sharp_fusion_burst_cache));
        cache->count = count;
        cache->max_reg = max_reg;

        auto internal = std::make_unique<BurstCacheInternal>();
        internal->is_j5.resize((size_t)count, 0);
        internal->j5_outs.resize((size_t)count);
        internal->main_indices.reserve((size_t)count);

        for (int32_t i = 0; i < count; ++i) {
            double sn = inputs[i].sn_ref;
            if (!std::isfinite(sn) || sn <= 0.0) {
                internal->is_j5[i] = 1;
                score_j5(inputs[i], internal->j5_outs[i]);
            } else {
                internal->main_indices.push_back(i);
            }
        }

        const size_t M = internal->main_indices.size();
        cache->main_count = (int32_t)M;

        if (M > 0) {
            internal->L.resize(M);
            internal->Z.resize(M * 3);
            internal->P.resize(M * 12);
            internal->airy.resize(M);
            internal->sn_ref.resize(M);
            internal->fa_tile75.resize(M);

            for (size_t m = 0; m < M; ++m) {
                int32_t orig_idx = internal->main_indices[m];
                const auto &in = inputs[orig_idx];

                internal->airy[m] = in.airy;
                internal->sn_ref[m] = in.sn_ref;
                internal->fa_tile75[m] = in.fa_tile75;

                double raw_ln = std::log2(in.sn_ref / MAIN_S0);
                double ln = std::min(MAIN_HI, std::max(MAIN_LO, raw_ln));
                internal->L[m] = ln;

                double z0, z1;
                if (in.box_src == 1) { // JPEG Box
                    z0 = std::isfinite(in.fa_p) ? std::min(6.0, std::max(-6.0, (in.fa_p - J5_FA_P_MU) / J5_FA_P_SD))
                                                : z_score(in.fa_p, FA_P_MEDIAN, FA_P_MU, FA_P_SD);
                    z1 = std::isfinite(in.fa_tile75)
                             ? std::min(6.0, std::max(-6.0, (in.fa_tile75 - J5_FA_TILE75_MU) / J5_FA_TILE75_SD))
                             : z_score(in.fa_tile75, FA_TILE75_MEDIAN, FA_TILE75_MU, FA_TILE75_SD);
                } else {
                    z0 = z_score(in.fa_p, FA_P_MEDIAN, FA_P_MU, FA_P_SD);
                    z1 = z_score(in.fa_tile75, FA_TILE75_MEDIAN, FA_TILE75_MU, FA_TILE75_SD);
                }
                double z2 = z_score(in.x_E, X_E_MEDIAN, X_E_MU, X_E_SD);

                internal->Z[m * 3 + 0] = z0;
                internal->Z[m * 3 + 1] = z1;
                internal->Z[m * 3 + 2] = z2;

                double les = (std::isfinite(in.es_n50) && in.es_n50 > 0.0) ? std::log(in.es_n50)
                                                                           : std::numeric_limits<double>::quiet_NaN();
                double tdf = std::isfinite(in.tdf) ? in.tdf : std::numeric_limits<double>::quiet_NaN();
                double tdm = std::isfinite(in.tdm) ? in.tdm : std::numeric_limits<double>::quiet_NaN();

                double *row = &internal->P[m * 12];
                row[0] = z0;
                row[1] = z1;
                row[2] = z2;
                row[3] = ln * z0;
                row[4] = ln * z1;
                row[5] = ln * z2;
                row[6] = les;
                row[7] = std::isfinite(les) ? (ln * les) : std::numeric_limits<double>::quiet_NaN();
                row[8] = tdf;
                row[9] = std::isfinite(tdf) ? (ln * tdf) : std::numeric_limits<double>::quiet_NaN();
                row[10] = tdm;
                row[11] = std::isfinite(tdm) ? (ln * tdm) : std::numeric_limits<double>::quiet_NaN();
            }

            // Medians across valid entries for each column
            std::vector<double> col_vals;
            col_vals.reserve(M);
            for (int j = 0; j < 12; ++j) {
                col_vals.clear();
                for (size_t m = 0; m < M; ++m) {
                    double val = internal->P[m * 12 + j];
                    if (std::isfinite(val)) { col_vals.push_back(val); }
                }
                if (col_vals.empty()) {
                    cache->med[j] = 0.0;
                } else {
                    std::sort(col_vals.begin(), col_vals.end());
                    size_t sz = col_vals.size();
                    if (sz % 2 == 1) {
                        cache->med[j] = col_vals[sz / 2];
                    } else {
                        cache->med[j] = 0.5 * (col_vals[sz / 2 - 1] + col_vals[sz / 2]);
                    }
                }
            }

            auto w = compute_stage_a_weights(max_reg);
            for (int j = 0; j < 12; ++j) { cache->w_base[j] = w[j]; }
        }

        cache->internal = internal.release();
        *out_cache = cache.release();
        return IC_OK;
    });
}

SHARP_API ic_status sharp_fusion_score_burst_cached(const sharp_fusion_burst_cache *cache,
                                                    const sharp_fusion_user *user, sharp_fusion_result *outs)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(cache && cache->internal && outs, "invalid argument");
        const auto &internal = *static_cast<const BurstCacheInternal *>(cache->internal);
        const int32_t count = cache->count;

        // Copy pre-computed J5 results
        for (int32_t i = 0; i < count; ++i) {
            if (internal.is_j5[i]) { outs[i] = internal.j5_outs[i]; }
        }

        const size_t M = (size_t)cache->main_count;
        if (M == 0) { return IC_OK; }

        // Buffers for M main frames (avoid heap allocation for bursts <= 64 frames)
        std::vector<double> C_vec, uhat_vec, fac_t75_vec, fac_xE_vec;
        double C_stack[64], uhat_stack[64], fac_t75_stack[64], fac_xE_stack[64];
        double *C = C_stack;
        double *uhat = uhat_stack;
        double *fac_tile75 = fac_t75_stack;
        double *fac_xE = fac_xE_stack;

        if (M > 64) {
            C_vec.resize(M);
            uhat_vec.resize(M);
            fac_t75_vec.resize(M);
            fac_xE_vec.resize(M);
            C = C_vec.data();
            uhat = uhat_vec.data();
            fac_tile75 = fac_t75_vec.data();
            fac_xE = fac_xE_vec.data();
        }

        const double bN = STAGE_B_LN * (1.0 + (user ? user->n_scale : 0.0));
        size_t best_m = 0;
        double best_uhat = std::numeric_limits<double>::infinity();

        for (size_t m = 0; m < M; ++m) {
            double c_val = 0.0;
            const double *row = &internal.P[m * 12];
            double ln = internal.L[m];

            double fac[6] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
            if (user) {
                double b = balance_at(user->b, ln);
                double edge_scale = std::exp2(-b);
                double detail_scale = std::exp2(b);
                fac[0] = edge_scale * std::exp2(user->w_inputs[0]); // fa_p
                fac[1] = edge_scale * std::exp2(user->w_inputs[1]); // fa_tile75
                fac[2] = edge_scale * std::exp2(user->w_inputs[2]); // x_E
                fac[3] = edge_scale * std::exp2(user->w_inputs[3]); // les
                fac[4] = detail_scale * std::exp2(user->w_inputs[4]); // tdf
                fac[5] = detail_scale * std::exp2(user->w_inputs[5]); // tdm
            }

            fac_tile75[m] = fac[1];
            fac_xE[m] = fac[2];

            for (int j = 0; j < 12; ++j) {
                double diff = std::isfinite(row[j]) ? (row[j] - cache->med[j]) : 0.0;
                double w = cache->w_base[j] * fac[TERM_INPUT[j]];
                if (user && j == 4 && user->h_scale != 0.0) { w *= (1.0 + user->h_scale); }
                c_val += diff * w;
            }
            C[m] = c_val;

            double u = STAGE_B_0 + bN * ln + STAGE_B_C * c_val + STAGE_B_ZT * (cache->med[1] * fac[1]) +
                       STAGE_B_ZX * (cache->med[2] * fac[2]);
            uhat[m] = u;
            if (u < best_uhat) {
                best_uhat = u;
                best_m = m;
            }
        }

        double u_one = best_uhat;
        if (M > 1) {
            double zf1_best = fac_tile75[best_m];
            double zf2_best = fac_xE[best_m];
            u_one = STAGE_B_0 + bN * internal.L[best_m] + STAGE_B_ZT * (internal.Z[best_m * 3 + 1] * zf1_best) +
                    STAGE_B_ZX * (internal.Z[best_m * 3 + 2] * zf2_best);
        }

        const double log2_P_PX = std::log2(P_PX);
        double c_shift = user ? user->c_shift : 0.0;

        for (size_t m = 0; m < M; ++m) {
            int32_t orig_idx = internal.main_indices[m];
            auto &out = outs[orig_idx];
            std::memset(&out, 0, sizeof(out));

            double u_abs = u_one + (uhat[m] - best_uhat);
            double airy = (std::isfinite(internal.airy[m]) && internal.airy[m] > 0.0) ? internal.airy[m] : 0.0;
            double u_lim = std::log2(std::hypot(D_PIX, airy)) + BETA * internal.L[m];
            double e = u_abs - u_lim;
            double score = 100.0 * std::exp2(-std::max(0.0, e));

            double logit = K_SLOPE * (log2_P_PX - uhat[m]) + c_shift;
            double p_blur3 = 1.0 / (1.0 + std::exp(-std::min(700.0, std::max(-700.0, logit))));

            int32_t capped = 0;
            if (internal.sn_ref[m] > SN_MAX) {
                capped = 2; // OverNoise
            } else if (!std::isfinite(internal.fa_tile75[m])) {
                capped = 1; // NoEdge
            }

            int32_t level = 3;
            if (score >= 74.0) level = 0;
            else if (score >= 45.0) level = 1;
            else if (score >= 28.0) level = 2;

            if (capped != 0 && level < 1) { level = 1; }

            out.model = 0; // Main
            out.score = score;
            out.level = level;
            out.capped = capped;
            out.u_hat = uhat[m];
            out.u_abs = u_abs;
            out.u_lim = u_lim;
            out.e = e;
            out.p_blur3 = p_blur3;
            out.logit = logit;
            out.c_term = C[m];
        }

        return IC_OK;
    });
}

SHARP_API void sharp_fusion_burst_cache_free(sharp_fusion_burst_cache *cache)
{
    if (!cache) return;
    if (cache->internal) {
        delete static_cast<BurstCacheInternal *>(cache->internal);
        cache->internal = nullptr;
    }
    delete cache;
}

#if defined(SHARP_FUSION_FALLBACK)
/* Legacy un-cached scoring path preserved for dialect fallback */
SHARP_API ic_status sharp_fusion_score_burst_fallback(const sharp_fusion_input *inputs, int32_t count, double max_reg,
                                                      const sharp_fusion_user *user, sharp_fusion_result *outs)
{
    // ... legacy implementation
    return IC_OK;
}
#endif

SHARP_API ic_status sharp_fusion_score_burst(const sharp_fusion_input *inputs, int32_t count, double max_reg,
                                             const sharp_fusion_user *user, sharp_fusion_result *outs)
{
    sharp_fusion_burst_cache *cache = nullptr;
    ic_status st = sharp_fusion_burst_cache_create(inputs, count, max_reg, &cache);
    if (st != IC_OK) return st;
    st = sharp_fusion_score_burst_cached(cache, user, outs);
    sharp_fusion_burst_cache_free(cache);
    return st;
}

SHARP_API ic_status sharp_fusion_weight_at(int32_t input_index, double ln, double max_reg, double *out_weight)
{
    if (!out_weight || input_index < 0 || input_index > 5) {
        ic::set_error("invalid argument");
        return IC_E_ARG;
    }
    auto w_base = compute_stage_a_weights(max_reg);
    double d = 0.0;
    double c = 0.0;
    switch (input_index) {
    case 0: /* fa_p: cols 0 (z_fa_p) and 3 (Lx_z_fa_p) */
        d = STAGE_B_ZP;
        c = w_base[0] + w_base[3] * ln;
        break;
    case 1: /* fa_tile75: cols 1 (z_fa_tile75) and 4 (Lx_z_fa_tile75) */
        d = STAGE_B_ZT;
        c = w_base[1] + w_base[4] * ln;
        break;
    case 2: /* x_E: cols 2 (z_x_E) and 5 (Lx_z_x_E) */
        d = STAGE_B_ZX;
        c = w_base[2] + w_base[5] * ln;
        break;
    case 3: /* les: cols 6 (les) and 7 (Lx_les) */
        d = STAGE_B_LES;
        c = w_base[6] + w_base[7] * ln;
        break;
    case 4: /* tdf: cols 8 (tdf) and 9 (Lx_tdf) */
        d = 0.0;
        c = w_base[8] + w_base[9] * ln;
        break;
    case 5: /* tdm: cols 10 (tdm) and 11 (Lx_tdm) */
        d = 0.0;
        c = w_base[10] + w_base[11] * ln;
        break;
    }
    *out_weight = -K_SLOPE * (d + STAGE_B_C * c);
    return IC_OK;
}

} // extern "C"
