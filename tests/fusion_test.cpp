/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Fusion Score and weights math (sharp_fusion_score_single, sharp_fusion_score_burst, sharp_fusion_weight_at).
 * Validates against precomputed reference values from Magpie's field/merged.py.
 */
#include "sharp.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

static int fails = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fails++;                                                                                                   \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        }                                                                                                              \
    } while (0)

#define CHECK_NEAR(a, b, eps, name)                                                                                    \
    do {                                                                                                               \
        if (std::abs((a) - (b)) > (eps)) {                                                                             \
            fails++;                                                                                                   \
            printf("FAIL %s:%d: %s expected %.8f, got %.8f (diff %.2e)\n", __FILE__, __LINE__, name, (double)(b),      \
                   (double)(a), std::abs((double)(a) - (double)(b)));                                                  \
        }                                                                                                              \
    } while (0)

static void test_struct_sizes()
{
    int32_t sz_in = sharp_struct_size(SHARP_STRUCT_FUSION_INPUT);
    int32_t sz_res = sharp_struct_size(SHARP_STRUCT_FUSION_RESULT);
    int32_t sz_usr = sharp_struct_size(SHARP_STRUCT_FUSION_USER);
    int32_t sz_cache = sharp_struct_size(SHARP_STRUCT_FUSION_BURST_CACHE);

    CHECK(sz_in == (int32_t)sizeof(sharp_fusion_input), "fusion_input struct size mismatch: %d vs %zu", sz_in,
          sizeof(sharp_fusion_input));
    CHECK(sz_res == (int32_t)sizeof(sharp_fusion_result), "fusion_result struct size mismatch: %d vs %zu", sz_res,
          sizeof(sharp_fusion_result));
    CHECK(sz_usr == (int32_t)sizeof(sharp_fusion_user), "fusion_user struct size mismatch: %d vs %zu", sz_usr,
          sizeof(sharp_fusion_user));
    CHECK(sz_cache == (int32_t)sizeof(sharp_fusion_burst_cache), "fusion_burst_cache struct size mismatch: %d vs %zu",
          sz_cache, sizeof(sharp_fusion_burst_cache));
}

static void test_arg_checks()
{
    sharp_fusion_input in;
    std::memset(&in, 0, sizeof(in));
    sharp_fusion_result out;

    CHECK(sharp_fusion_score_single(nullptr, nullptr, &out) == IC_E_ARG, "null input should fail");
    CHECK(sharp_fusion_score_single(&in, nullptr, nullptr) == IC_E_ARG, "null out should fail");
    CHECK(sharp_fusion_score_burst(nullptr, 1, 0.0, nullptr, &out) == IC_E_ARG, "null inputs should fail");
    CHECK(sharp_fusion_score_burst(&in, 0, 0.0, nullptr, &out) == IC_E_ARG, "zero count should fail");
    CHECK(sharp_fusion_score_burst(&in, -1, 0.0, nullptr, &out) == IC_E_ARG, "negative count should fail");
    CHECK(sharp_fusion_score_burst(&in, 1, 0.0, nullptr, nullptr) == IC_E_ARG, "null outs should fail");

    double w = 0.0;
    CHECK(sharp_fusion_weight_at(-1, 0.5, 0.0, &w) == IC_E_ARG, "negative index should fail");
    CHECK(sharp_fusion_weight_at(6, 0.5, 0.0, &w) == IC_E_ARG, "out-of-bounds index should fail");
    CHECK(sharp_fusion_weight_at(0, 0.5, 0.0, nullptr) == IC_E_ARG, "null out_weight should fail");
}

static void test_j5_fallback()
{
    sharp_fusion_input in;
    std::memset(&in, 0, sizeof(in));
    in.sn_ref = 0.0; // Trigger J5
    in.fa_p = 0.555512697112649; // mu -> z = 0
    in.fa_tile75 = 0.2491321812058849; // mu -> z = 0

    sharp_fusion_result res;
    ic_status st = sharp_fusion_score_single(&in, nullptr, &res);
    CHECK(st == IC_OK, "sharp_fusion_score_single failed: %d", st);
    CHECK(res.model == 1, "expected model 1 (J5), got %d", res.model);
    CHECK(std::isnan(res.score), "expected score NaN for J5");
    CHECK(std::isnan(res.u_hat), "expected u_hat NaN for J5");
    CHECK_NEAR(res.logit, 0.63737140, 1e-6, "j5 logit");
    CHECK_NEAR(res.p_blur3, 0.65415902, 1e-6, "j5 p_blur3");
    CHECK(res.level == 1, "expected level 1 (likely), got %d", res.level);
}

static void test_single_frame()
{
    sharp_fusion_input in;
    std::memset(&in, 0, sizeof(in));
    in.sn_ref = 2.5;
    in.fa_p = 0.35;
    in.fa_tile75 = 0.22;
    in.x_E = -0.30;
    in.es_n50 = 0.15;
    in.tdf = 0.8;
    in.tdm = 1.2;
    in.airy = 1.5;
    in.box_src = 0; // RAW box

    sharp_fusion_result res;
    ic_status st = sharp_fusion_score_single(&in, nullptr, &res);
    CHECK(st == IC_OK, "sharp_fusion_score_single failed: %d", st);
    CHECK(res.model == 0, "expected model 0 (main), got %d", res.model);
    CHECK_NEAR(res.score, 65.96033657, 1e-5, "single frame score");
    CHECK_NEAR(res.u_hat, 1.43724836, 1e-5, "single frame u_hat");
    CHECK_NEAR(res.u_abs, 1.43724836, 1e-5, "single frame u_abs");
    CHECK_NEAR(res.u_lim, 0.83691902, 1e-5, "single frame u_lim");
    CHECK_NEAR(res.e, 0.60032933, 1e-5, "single frame e");
    CHECK_NEAR(res.p_blur3, 0.59208192, 1e-5, "single frame p_blur3");
    CHECK_NEAR(res.logit, 0.37257862, 1e-5, "single frame logit");
    CHECK_NEAR(res.c_term, 0.0, 1e-6, "single frame c_term");
    CHECK(res.level == 1, "expected level 1 (likely), got %d", res.level);
    CHECK(res.capped == 0, "expected capped 0, got %d", res.capped);
}

static void test_burst_scoring()
{
    sharp_fusion_input ins[3];
    std::memset(ins, 0, sizeof(ins));

    // Frame 0
    ins[0].sn_ref = 2.5;
    ins[0].fa_p = 0.35;
    ins[0].fa_tile75 = 0.22;
    ins[0].x_E = -0.30;
    ins[0].es_n50 = 0.15;
    ins[0].tdf = 0.8;
    ins[0].tdm = 1.2;
    ins[0].airy = 1.5;

    // Frame 1
    ins[1].sn_ref = 2.5;
    ins[1].fa_p = 0.20;
    ins[1].fa_tile75 = 0.18;
    ins[1].x_E = -0.45;
    ins[1].es_n50 = 0.10;
    ins[1].tdf = 0.5;
    ins[1].tdm = 0.9;
    ins[1].airy = 1.5;

    // Frame 2
    ins[2].sn_ref = 2.5;
    ins[2].fa_p = 0.40;
    ins[2].fa_tile75 = 0.25;
    ins[2].x_E = -0.20;
    ins[2].es_n50 = 0.20;
    ins[2].tdf = 1.0;
    ins[2].tdm = 1.5;
    ins[2].airy = 1.5;

    sharp_fusion_result outs[3];
    ic_status st = sharp_fusion_score_burst(ins, 3, std::numeric_limits<double>::quiet_NaN(), nullptr, outs);
    CHECK(st == IC_OK, "sharp_fusion_score_burst failed: %d", st);

    // Frame 0: score=40.81163261, uhat=1.43724836, u_abs=2.12986669, c=0.00000000, level='soft' (2)
    CHECK_NEAR(outs[0].score, 40.81163261, 1e-5, "burst frame 0 score");
    CHECK_NEAR(outs[0].u_hat, 1.43724836, 1e-5, "burst frame 0 u_hat");
    CHECK_NEAR(outs[0].u_abs, 2.12986669, 1e-5, "burst frame 0 u_abs");
    CHECK_NEAR(outs[0].c_term, 0.0, 1e-5, "burst frame 0 c_term");
    CHECK(outs[0].level == 2, "burst frame 0 expected level 2 (soft), got %d", outs[0].level);

    // Frame 1: score=17.54470338, uhat=2.65519322, u_abs=3.34781156, c=-3.30575910, level='verysoft' (3)
    CHECK_NEAR(outs[1].score, 17.54470338, 1e-5, "burst frame 1 score");
    CHECK_NEAR(outs[1].u_hat, 2.65519322, 1e-5, "burst frame 1 u_hat");
    CHECK_NEAR(outs[1].u_abs, 3.34781156, 1e-5, "burst frame 1 u_abs");
    CHECK_NEAR(outs[1].c_term, -3.30575910, 1e-5, "burst frame 1 c_term");
    CHECK(outs[1].level == 3, "burst frame 1 expected level 3 (verysoft), got %d", outs[1].level);

    // Frame 2: score=79.27007929, uhat=0.47945236, u_abs=1.17207070, c=2.59966022, level='sharp' (0)
    CHECK_NEAR(outs[2].score, 79.27007929, 1e-5, "burst frame 2 score");
    CHECK_NEAR(outs[2].u_hat, 0.47945236, 1e-5, "burst frame 2 u_hat");
    CHECK_NEAR(outs[2].u_abs, 1.17207070, 1e-5, "burst frame 2 u_abs");
    CHECK_NEAR(outs[2].c_term, 2.59966022, 1e-5, "burst frame 2 c_term");
    CHECK(outs[2].level == 0, "burst frame 2 expected level 0 (sharp), got %d", outs[2].level);
}

static void test_caps()
{
    // OverNoise cap
    sharp_fusion_input in;
    std::memset(&in, 0, sizeof(in));
    in.sn_ref = 15.0; // > SN_MAX 13.1123
    in.fa_p = 0.5;
    in.fa_tile75 = 0.3;
    in.x_E = -0.2;
    sharp_fusion_result res;
    sharp_fusion_score_single(&in, nullptr, &res);
    CHECK(res.capped == 2, "expected OverNoise cap (2), got %d", res.capped);
    CHECK(res.level >= 1, "capped level must be at least 1 (likely)");

    // NoEdge cap
    in.sn_ref = 2.0;
    in.fa_tile75 = std::numeric_limits<double>::quiet_NaN();
    sharp_fusion_score_single(&in, nullptr, &res);
    CHECK(res.capped == 1, "expected NoEdge cap (1), got %d", res.capped);
    CHECK(res.level >= 1, "capped level must be at least 1 (likely)");
}

static void test_weights()
{
    double w;
    // WEIGHT_AT ln=0.5:
    // fa_p=0.04214897, fa_tile75=1.29871785, x_E=0.63225529, les=2.30195506, tdf=1.90279817, tdm=3.00152955
    sharp_fusion_weight_at(0, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 0.04214897, 1e-5, "weight fa_p");

    sharp_fusion_weight_at(1, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 1.29871785, 1e-5, "weight fa_tile75");

    sharp_fusion_weight_at(2, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 0.63225529, 1e-5, "weight x_E");

    sharp_fusion_weight_at(3, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 2.30195506, 1e-5, "weight les");

    sharp_fusion_weight_at(4, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 1.90279817, 1e-5, "weight tdf");

    sharp_fusion_weight_at(5, 0.5, std::numeric_limits<double>::quiet_NaN(), &w);
    CHECK_NEAR(w, 3.00152955, 1e-5, "weight tdm");
}

static void test_burst_cache()
{
    sharp_fusion_input in[4];
    std::memset(in, 0, sizeof(in));

    // Frame 0: main sharp
    in[0].sn_ref = 3.0;
    in[0].fa_p = 0.40;
    in[0].fa_tile75 = 0.25;
    in[0].x_E = -0.20;
    in[0].es_n50 = 0.18;
    in[0].tdf = 1.0;
    in[0].tdm = 1.5;
    in[0].airy = 1.2;

    // Frame 1: main soft
    in[1].sn_ref = 3.2;
    in[1].fa_p = 0.15;
    in[1].fa_tile75 = 0.16;
    in[1].x_E = -0.55;
    in[1].es_n50 = 0.10;
    in[1].tdf = 0.5;
    in[1].tdm = 0.8;
    in[1].airy = 1.2;

    // Frame 2: J5 fallback
    in[2].sn_ref = 0.0;
    in[2].fa_p = 0.60;
    in[2].fa_tile75 = 0.24;

    // Frame 3: main medium
    in[3].sn_ref = 2.8;
    in[3].fa_p = 0.28;
    in[3].fa_tile75 = 0.20;
    in[3].x_E = -0.35;
    in[3].es_n50 = 0.14;
    in[3].tdf = 0.8;
    in[3].tdm = 1.1;
    in[3].airy = 1.2;

    sharp_fusion_user usr;
    std::memset(&usr, 0, sizeof(usr));
    usr.b[0] = 0.2;
    usr.b[1] = -0.1;
    usr.b[2] = 0.3;
    usr.b[3] = -0.2;
    usr.n_scale = 0.05;
    usr.h_scale = -0.05;
    usr.c_shift = 0.1;

    // 1. Direct un-cached scoring
    sharp_fusion_result res_direct[4];
    ic_status st1 = sharp_fusion_score_burst(in, 4, 12.5, &usr, res_direct);
    CHECK(st1 == IC_OK, "sharp_fusion_score_burst direct failed");

    // 2. Cached scoring
    sharp_fusion_burst_cache *cache = nullptr;
    ic_status st2 = sharp_fusion_burst_cache_create(in, 4, 12.5, &cache);
    CHECK(st2 == IC_OK, "sharp_fusion_burst_cache_create failed");
    CHECK(cache != nullptr, "cache pointer null");
    CHECK(cache->count == 4, "expected count 4, got %d", cache->count);
    CHECK(cache->main_count == 3, "expected main_count 3, got %d", cache->main_count);

    sharp_fusion_result res_cached[4];
    ic_status st3 = sharp_fusion_score_burst_cached(cache, &usr, res_cached);
    CHECK(st3 == IC_OK, "sharp_fusion_score_burst_cached failed");

    // Check bit-exact identity
    for (int i = 0; i < 4; ++i) {
        CHECK(res_direct[i].model == res_cached[i].model, "frame %d model mismatch", i);
        CHECK(res_direct[i].level == res_cached[i].level, "frame %d level mismatch", i);
        CHECK(res_direct[i].capped == res_cached[i].capped, "frame %d capped mismatch", i);

        if (res_direct[i].model == 0) {
            CHECK(res_direct[i].score == res_cached[i].score, "frame %d score mismatch: %.15e vs %.15e", i,
                  res_direct[i].score, res_cached[i].score);
            CHECK(res_direct[i].u_hat == res_cached[i].u_hat, "frame %d u_hat mismatch", i);
            CHECK(res_direct[i].u_abs == res_cached[i].u_abs, "frame %d u_abs mismatch", i);
            CHECK(res_direct[i].u_lim == res_cached[i].u_lim, "frame %d u_lim mismatch", i);
            CHECK(res_direct[i].e == res_cached[i].e, "frame %d e mismatch", i);
            CHECK(res_direct[i].c_term == res_cached[i].c_term, "frame %d c_term mismatch", i);
        }
        CHECK(res_direct[i].logit == res_cached[i].logit, "frame %d logit mismatch", i);
        CHECK(res_direct[i].p_blur3 == res_cached[i].p_blur3, "frame %d p_blur3 mismatch", i);
    }

    sharp_fusion_burst_cache_free(cache);
}

int main()
{
    test_struct_sizes();
    test_arg_checks();
    test_j5_fallback();
    test_single_frame();
    test_burst_scoring();
    test_caps();
    test_weights();
    test_burst_cache();

    if (fails == 0) {
        printf("PASS: all fusion tests passed\n");
        return 0;
    } else {
        printf("FAIL: %d fusion tests failed\n", fails);
        return 1;
    }
}
