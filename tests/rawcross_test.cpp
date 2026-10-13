/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for RAW Edge Gated Cross (sharp_raw_mosaic_gated_cross, Spike S2).
 * Verifies exact Parseval identity against unmasked Fourier v1 (sharp_raw_lum_features),
 * fallback behavior on tiny/absent masks, and gated noise scaling.
 */
#include "abi_compat.h"
#include "sharp/rawcross.h"
#include "sharp/rawfeat.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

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

static uint32_t rng_state = 20261007u;
static uint32_t urand()
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}
static double gauss_rnd()
{
    double s = 0;
    for (int i = 0; i < 12; i++) s += (urand() & 0xffff) / 65536.0;
    return s - 6.0;
}

static const double kPi = 3.14159265358979323846;

static std::vector<uint16_t> make_synthetic_mosaic(int W, int H, int cfa, double noise_sd)
{
    std::vector<uint16_t> m((size_t)W * H);
    const int rr = cfa >> 1, rc = cfa & 1;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != rr, dc = (x & 1) != rc;
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;
            const double edge = 1.0 / (1.0 + std::exp(-(x - 0.5 * W + 0.2 * (y - H / 2.0)) / 1.5));
            const double v = 300.0 + 2.0 * x + 1.5 * y + 900.0 * edge + 120.0 * std::sin(2 * kPi * 0.18 * x + 0.5 * y);
            double d = 2048.0 + gain * v + noise_sd * gauss_rnd();
            m[(size_t)y * W + x] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(d)));
        }
    }
    return m;
}

static bool rel_close(double a, double b, double tol)
{
    if (std::isnan(a) && std::isnan(b)) return true;
    const double diff = std::fabs(a - b);
    const double denom = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return (diff / denom) <= tol;
}

int main()
{
    printf("running rawcross_test...\n");

    CHECK(sharp_struct_size(SHARP_STRUCT_RAW_GATED_CROSS) == (int32_t)sizeof(sharp_raw_gated_cross), "struct size");

    const double iso_val = 1600.0;
    const double a_table = 1.25;
    sharp_raw_noise noise_tab = {1, &iso_val, &a_table};
    const double black[4] = {512.0, 512.0, 512.0, 512.0};
    const double ob_var[4] = {12.0, 12.0, 12.0, 12.0};

    // -------------------------------------------------------------------------
    // Test 1: Hostile and argument checking
    // -------------------------------------------------------------------------
    {
        sharp_raw_gated_cross out;
        uint16_t dummy[64] = {0};
        ic_image img = t_cfa_u16(dummy, 8, 8, 8);

        // Null out
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, 1600.0, &noise_tab, nullptr, nullptr, 0, nullptr) ==
                  IC_E_ARG,
              "null out should fail");

        // Null img
        CHECK(sharp_raw_mosaic_gated_cross(nullptr, 0, black, ob_var, 1600.0, &noise_tab, nullptr, nullptr, 0, &out) ==
                  IC_E_ARG,
              "null img should fail");

        // Invalid cfa
        CHECK(sharp_raw_mosaic_gated_cross(&img, 4, black, ob_var, 1600.0, &noise_tab, nullptr, nullptr, 0, &out) ==
                  IC_E_ARG,
              "invalid cfa should fail");

        // Window too small (< 8x8)
        ic_image small_img = t_cfa_u16(dummy, 6, 6, 8);
        CHECK(sharp_raw_mosaic_gated_cross(&small_img, 0, black, ob_var, 1600.0, &noise_tab, nullptr, nullptr, 0,
                                           &out) == IC_E_SMALL,
              "window < 8x8 should return IC_E_SMALL");
        CHECK(std::isnan(out.lum_r2post) && std::isnan(out.s_b2), "small window should have NaN features");
    }

    // -------------------------------------------------------------------------
    // Test 2: Parseval Identity (Unmasked S2 exactly matches Fourier v1)
    // -------------------------------------------------------------------------
    {
        const int W = 128, H = 128;
        for (int cfa = 0; cfa < 4; cfa++) {
            auto mosaic_data = make_synthetic_mosaic(W, H, cfa, 15.0);
            ic_image img = t_cfa_u16(mosaic_data.data(), W, H, W);

            // v1 Fourier features
            sharp_rawfeat v1_out;
            CHECK(sharp_raw_lum_features(&img, cfa, black, ob_var, iso_val, &noise_tab, 1, &v1_out) == IC_OK,
                  "v1 lum features failed");

            // S2 unmasked over the entire window (zone = 0, 0, W, H; mask = nullptr)
            ic_box full_box = {0, 0, W, H};
            sharp_raw_gated_cross s2_out;
            CHECK(sharp_raw_mosaic_gated_cross(&img, cfa, black, ob_var, iso_val, &noise_tab, &full_box, nullptr, 0,
                                               &s2_out) == IC_OK,
                  "s2 gated cross failed");

            CHECK(rel_close(s2_out.s_ref, v1_out.s_ref, 1e-6), "Parseval S_REF mismatch for CFA %d: S2=%.6f vs v1=%.6f",
                  cfa, s2_out.s_ref, v1_out.s_ref);
            CHECK(rel_close(s2_out.s_b2, v1_out.s_b2, 1e-6), "Parseval S_B2 mismatch for CFA %d: S2=%.6f vs v1=%.6f",
                  cfa, s2_out.s_b2, v1_out.s_b2);
            CHECK(rel_close(s2_out.n_ref, v1_out.n_ref, 1e-6), "n_ref mismatch");
            CHECK(rel_close(s2_out.n_b2, v1_out.n_b2, 1e-6), "n_b2 mismatch");
            CHECK(rel_close(s2_out.z_ref, v1_out.z_ref, 1e-6), "z_ref mismatch: S2=%.6f vs v1=%.6f", s2_out.z_ref,
                  v1_out.z_ref);
            CHECK(rel_close(s2_out.z_b2, v1_out.z_b2, 1e-6), "z_b2 mismatch: S2=%.6f vs v1=%.6f", s2_out.z_b2,
                  v1_out.z_b2);
            CHECK(rel_close(s2_out.r2, v1_out.r2, 1e-6), "r2 mismatch: S2=%.6f vs v1=%.6f", s2_out.r2, v1_out.r2);
            CHECK(rel_close(s2_out.lum_r2post, v1_out.lum_r2post, 1e-6), "lum_r2post mismatch: S2=%.6f vs v1=%.6f",
                  s2_out.lum_r2post, v1_out.lum_r2post);
            CHECK(rel_close(s2_out.gamma, 1.0, 1e-6), "gamma should be 1.0 for whole window");
            CHECK(s2_out.fallback == 1, "unmasked should flag fallback = 1");
            CHECK(s2_out.mask_px == W * H, "mask_px should equal full area");
        }
    }

    // -------------------------------------------------------------------------
    // Test 3: Fallback Logic on Tiny and Missing Masks
    // -------------------------------------------------------------------------
    {
        const int W = 128, H = 128;
        auto mosaic_data = make_synthetic_mosaic(W, H, 0, 10.0);
        ic_image img = t_cfa_u16(mosaic_data.data(), W, H, W);

        ic_box zone = {16, 16, 112, 112};
        const int zone_area = 96 * 96;

        // Baseline: NULL mask (zone fallback)
        sharp_raw_gated_cross base_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, nullptr, 0, &base_out) ==
                  IC_OK,
              "base call failed");
        CHECK(base_out.fallback == 1, "null mask must engage fallback");
        CHECK(base_out.mask_px == zone_area, "base mask_px must equal zone area");

        // Tiny mask: only 10 pixels (< 16 px)
        std::vector<uint8_t> tiny_mask((size_t)W * H, 0);
        for (int i = 0; i < 10; i++) tiny_mask[(size_t)(30 + i) * W + 30] = 1;
        sharp_raw_gated_cross tiny_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, tiny_mask.data(), W,
                                           &tiny_out) == IC_OK,
              "tiny mask call failed");
        CHECK(tiny_out.fallback == 1, "tiny mask (< 16 px) must engage fallback");
        CHECK(rel_close(tiny_out.lum_r2post, base_out.lum_r2post, 1e-10), "tiny mask fallback should match base");

        // Area-diluted tiny mask: 50 pixels in 9216 px zone (< 2% = 184 px)
        std::vector<uint8_t> frac_mask((size_t)W * H, 0);
        for (int i = 0; i < 50; i++) frac_mask[(size_t)(30 + i) * W + 30] = 1;
        sharp_raw_gated_cross frac_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, frac_mask.data(), W,
                                           &frac_out) == IC_OK,
              "frac mask call failed");
        CHECK(frac_out.fallback == 1, "frac mask (< 2%% zone) must engage fallback");
        CHECK(rel_close(frac_out.lum_r2post, base_out.lum_r2post, 1e-10), "frac mask fallback should match base");
    }

    // -------------------------------------------------------------------------
    // Test 4: Gated Mask Execution
    // -------------------------------------------------------------------------
    {
        const int W = 128, H = 128;
        auto mosaic_data = make_synthetic_mosaic(W, H, 0, 10.0);
        ic_image img = t_cfa_u16(mosaic_data.data(), W, H, W);

        ic_box zone = {16, 16, 112, 112};

        // Substantial mask: 8 px vertical stripe centered in zone (8 * 96 = 768 px ~ 8.3% of zone)
        std::vector<uint8_t> edge_mask((size_t)W * H, 0);
        int expected_px = 0;
        for (int y = 16; y < 112; y++) {
            for (int x = 60; x < 68; x++) {
                edge_mask[(size_t)y * W + x] = 1;
                expected_px++;
            }
        }

        sharp_raw_gated_cross gated_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, edge_mask.data(), W,
                                           &gated_out) == IC_OK,
              "gated call failed");
        CHECK(gated_out.fallback == 0, "sufficient mask must not engage fallback");
        CHECK(gated_out.mask_px == expected_px, "mask_px should match expected");
        CHECK(gated_out.gamma > 0.0 && gated_out.gamma < 1.0, "gamma should be between 0 and 1");
        CHECK(std::isfinite(gated_out.lum_r2post), "lum_r2post should be finite");
        CHECK(std::isfinite(gated_out.z_b2), "z_b2 should be finite");
        CHECK(std::isfinite(gated_out.z_ref), "z_ref should be finite");
    }

    // -------------------------------------------------------------------------
    // Test 5: the fallback follows the weighted coverage (gamma), not the pixel count
    // -------------------------------------------------------------------------
    {
        const int W = 128, H = 128;
        auto mosaic_data = make_synthetic_mosaic(W, H, 0, 10.0);
        ic_image img = t_cfa_u16(mosaic_data.data(), W, H, W);
        ic_box zone = {16, 16, 112, 112};

        sharp_raw_gated_cross base_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, nullptr, 0, &base_out) ==
                  IC_OK,
              "base call failed");

        // 8 columns x 96 rows in the left tail of the Hann window: 8.3 % of the zone's pixels (passes a pixel rule of
        // 2 %), but almost none of its weight (gamma well below 0.02)
        std::vector<uint8_t> tail_mask((size_t)W * H, 0);
        for (int y = 16; y < 112; y++)
            for (int x = 16; x < 24; x++) tail_mask[(size_t)y * W + x] = 1;
        sharp_raw_gated_cross tail_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, tail_mask.data(), W,
                                           &tail_out) == IC_OK,
              "tail mask call failed");
        CHECK(tail_out.fallback == 1, "a mask in the window tail (gamma < 0.02) must engage fallback");
        CHECK(rel_close(tail_out.lum_r2post, base_out.lum_r2post, 1e-10), "tail mask fallback should match base");
        CHECK(rel_close(tail_out.gamma, base_out.gamma, 1e-10), "tail mask fallback gamma should match base");

        // the same 8 x 96 stripe at the window centre holds a large share of the weight and is used
        std::vector<uint8_t> mid_mask((size_t)W * H, 0);
        for (int y = 16; y < 112; y++)
            for (int x = 60; x < 68; x++) mid_mask[(size_t)y * W + x] = 1;
        sharp_raw_gated_cross mid_out;
        CHECK(sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso_val, &noise_tab, &zone, mid_mask.data(), W,
                                           &mid_out) == IC_OK,
              "mid mask call failed");
        CHECK(mid_out.fallback == 0 && mid_out.gamma >= 0.02, "a central stripe must keep the mask (gamma %.4f)",
              mid_out.gamma);
    }

    if (fails == 0) {
        printf("rawcross_test passed all checks!\n");
        return 0;
    } else {
        printf("rawcross_test failed %d checks!\n", fails);
        return 1;
    }
}
