/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Unit tests for Generic Landmark/Patch Tracker with Texture Saliency & Drift Gating. */
#include "sharp/patch.h"

#include <algorithm>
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

static inline ic_image make_ic_image(const uint8_t *data, int w, int h)
{
    ic_image im = {(void *)data, w, h, (ptrdiff_t)w, IC_U8, IC_GREY};
    return im;
}

// Generate textured pattern with distinct 2D corners and structure
static void generate_textured_box(std::vector<uint8_t> &buf, int W, int H, float cx, float cy)
{
    buf.assign((size_t)W * H, 100);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = (float)x - cx;
            float dy = (float)y - cy;
            // 2D corner pattern (quadrant box + sine waves)
            float val = 100.0f;
            if (std::abs(dx) <= 12.0f && std::abs(dy) <= 12.0f) {
                if (dx >= 0.0f && dy >= 0.0f) {
                    val = 220.0f;
                } else if (dx < 0.0f && dy < 0.0f) {
                    val = 30.0f;
                } else {
                    val = 140.0f;
                }
            } else {
                val = 120.0f + 25.0f * std::sin(0.3f * dx) * std::cos(0.3f * dy);
            }
            buf[(size_t)y * W + x] = (uint8_t)std::round(std::max(0.0f, std::min(255.0f, val)));
        }
    }
}

int main()
{
    printf("patch_test: testing texture saliency and patch tracking step...\n");

    // 1. Saliency on textured corner/box vs flat gray vs 1D gradient
    {
        const int W = 32, H = 32;
        std::vector<uint8_t> textured;
        generate_textured_box(textured, W, H, 16.0f, 16.0f);
        ic_image im_tex = make_ic_image(textured.data(), W, H);

        sharp_patch_saliency_result res_tex = {};
        ic_status st = sharp_patch_saliency(&im_tex, &res_tex);
        CHECK(st == IC_OK, "saliency textured should return IC_OK");
        CHECK(res_tex.is_trackable == 1, "textured corner must be trackable");
        CHECK(res_tex.min_eigenvalue >= 15.0f, "min_eigenvalue >= 15.0 (got %.1f)", res_tex.min_eigenvalue);
        CHECK(res_tex.rms_contrast >= 10.0f, "rms_contrast >= 10.0 (got %.1f)", res_tex.rms_contrast);

        // Flat gray
        std::vector<uint8_t> flat((size_t)W * H, 128);
        ic_image im_flat = make_ic_image(flat.data(), W, H);
        sharp_patch_saliency_result res_flat = {};
        st = sharp_patch_saliency(&im_flat, &res_flat);
        CHECK(st == IC_OK, "saliency flat should return IC_OK");
        CHECK(res_flat.is_trackable == 0, "flat patch must NOT be trackable");
        CHECK(res_flat.min_eigenvalue < 1.0f, "flat min_eigenvalue should be near zero (got %.1f)",
              res_flat.min_eigenvalue);
        CHECK(res_flat.rms_contrast < 1.0f, "flat contrast should be near zero (got %.1f)", res_flat.rms_contrast);

        // Linear 1D gradient (no 2D corners)
        std::vector<uint8_t> grad((size_t)W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) { grad[(size_t)y * W + x] = (uint8_t)(50 + 2 * x); }
        }
        ic_image im_grad = make_ic_image(grad.data(), W, H);
        sharp_patch_saliency_result res_grad = {};
        st = sharp_patch_saliency(&im_grad, &res_grad);
        CHECK(st == IC_OK, "saliency grad should return IC_OK");
        CHECK(res_grad.is_trackable == 0, "1D gradient must NOT be trackable");
        CHECK(res_grad.min_eigenvalue < 1.0f, "1D gradient lambda_min must be near 0 (got %.1f)",
              res_grad.min_eigenvalue);
    }

    // 2. Tracking step on centered patch (dx=0, dy=0: fb_error < 0.1 px, is_valid == 1)
    {
        const int W = 64, H = 64;
        std::vector<uint8_t> ref_buf, cur_buf;
        generate_textured_box(ref_buf, W, H, 32.0f, 32.0f);
        cur_buf = ref_buf;

        ic_image ref_im = make_ic_image(ref_buf.data(), W, H);
        ic_image cur_im = make_ic_image(cur_buf.data(), W, H);

        sharp_patch_step_result res = {};
        ic_status st = sharp_patch_step(&ref_im, &cur_im, 16.0f, &res);
        printf("  centered: dx=%.4f, dy=%.4f, fb_error=%.4f, ncc=%.4f, is_valid=%d\n", res.dx, res.dy, res.fb_error,
               res.ncc, res.is_valid);
        CHECK(st == IC_OK, "patch_step on centered patch should return IC_OK");
        CHECK(res.is_valid == 1, "centered patch must be valid (is_valid=1)");
        CHECK(std::abs(res.dx) <= 0.05f, "centered dx must be near 0 (got %.2f)", res.dx);
        CHECK(std::abs(res.dy) <= 0.05f, "centered dy must be near 0 (got %.2f)", res.dy);
        CHECK(res.fb_error < 0.1f, "centered fb_error must be < 0.1 px (got %.4f)", res.fb_error);
        CHECK(res.ncc >= 0.99f, "centered ncc must be near 1.0 (got %.2f)", res.ncc);
    }

    // 3. Tracking step on shifted patch (dx=5, dy=-3: fb_error < 0.5 px, is_valid == 1)
    {
        const int W = 64, H = 64;
        const float true_dx = 5.0f;
        const float true_dy = -3.0f;

        std::vector<uint8_t> ref_buf, cur_buf;
        generate_textured_box(ref_buf, W, H, 32.0f, 32.0f);
        generate_textured_box(cur_buf, W, H, 32.0f + true_dx, 32.0f + true_dy);

        // Add subtle noise
        for (size_t i = 0; i < cur_buf.size(); ++i) {
            int noise = ((int)(i % 7) - 3);
            int v = (int)cur_buf[i] + noise;
            cur_buf[i] = (uint8_t)std::clamp(v, 0, 255);
        }

        ic_image ref_im = make_ic_image(ref_buf.data(), W, H);
        ic_image cur_im = make_ic_image(cur_buf.data(), W, H);

        sharp_patch_step_result res = {};
        ic_status st = sharp_patch_step(&ref_im, &cur_im, 16.0f, &res);
        printf("  shifted:  dx=%.4f, dy=%.4f, fb_error=%.4f, ncc=%.4f, psr=%.2f, is_valid=%d\n", res.dx, res.dy,
               res.fb_error, res.ncc, res.psr, res.is_valid);
        CHECK(st == IC_OK, "patch_step on shifted patch should return IC_OK");
        CHECK(res.is_valid == 1, "shifted patch must be valid (is_valid=1)");
        CHECK(std::abs(res.dx - true_dx) <= 0.5f, "recovered dx must match (got %.2f, expected %.2f)", res.dx, true_dx);
        CHECK(std::abs(res.dy - true_dy) <= 0.5f, "recovered dy must match (got %.2f, expected %.2f)", res.dy, true_dy);
        CHECK(res.fb_error < 0.5f, "shifted fb_error must be < 0.5 px (got %.2f)", res.fb_error);
        CHECK(res.ncc >= 0.80f, "ncc must be high (got %.2f)", res.ncc);
        CHECK(res.psr >= 3.0f, "psr must be distinct (got %.2f)", res.psr);
    }

    // 4. Occluded / drifted patch (fb_error > 3.0 px, is_valid == 0)
    {
        const int W = 64, H = 64;
        std::vector<uint8_t> ref_buf, cur_buf;
        generate_textured_box(ref_buf, W, H, 32.0f, 32.0f);

        // cur_buf is completely different (grass/noise background texture)
        cur_buf.resize((size_t)W * H);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) { cur_buf[(size_t)y * W + x] = (uint8_t)(80 + ((x * 17 + y * 31) % 90)); }
        }

        ic_image ref_im = make_ic_image(ref_buf.data(), W, H);
        ic_image cur_im = make_ic_image(cur_buf.data(), W, H);

        sharp_patch_step_result res = {};
        ic_status st = sharp_patch_step(&ref_im, &cur_im, 16.0f, &res);
        printf("  occluded: dx=%.4f, dy=%.4f, fb_error=%.4f, ncc=%.4f, is_valid=%d\n", res.dx, res.dy, res.fb_error,
               res.ncc, res.is_valid);
        CHECK(st == IC_OK, "patch_step on occluded patch should return IC_OK");
        CHECK(res.is_valid == 0, "occluded patch must be invalid (is_valid=0)");
        CHECK(res.fb_error > 3.0f, "occluded fb_error must be > 3.0 px (got %.2f)", res.fb_error);
    }

    // 5. Hostile arguments
    {
        sharp_patch_saliency_result sres = {};
        sharp_patch_step_result pres = {};
        CHECK(sharp_patch_saliency(nullptr, &sres) == IC_E_ARG, "null patch check");
        ic_image dummy = make_ic_image(nullptr, 16, 16);
        CHECK(sharp_patch_saliency(&dummy, nullptr) == IC_E_ARG, "null res check");
        CHECK(sharp_patch_step(nullptr, nullptr, 10.0f, &pres) == IC_E_ARG, "null step check");
    }

    if (fails == 0) {
        printf("patch_test: PASS (all checks passed)\n");
        return 0;
    } else {
        printf("patch_test: FAIL (%d failures)\n", fails);
        return 1;
    }
}
