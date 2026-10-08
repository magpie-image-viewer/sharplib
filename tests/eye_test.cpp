/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Unit tests for Bird Eye & Rigid Head Tracker (sharp_eye_detect, sharp_head_step). */
#include "sharp/eye.h"

#include <chrono>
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

// Generate synthetic eye image:
// pupil (val 20, r=10), iris (val 160, r=18), glint (val 250, r=2 at offset (-3, -3))
static void generate_synthetic_eye(std::vector<uint8_t> &buf, int W, int H, float cx, float cy, bool with_glint)
{
    buf.assign((size_t)W * H, 100);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = (float)x - cx;
            float dy = (float)y - cy;
            float dist = std::sqrt(dx * dx + dy * dy);

            float val = 100.0f;
            if (dist <= 10.0f) {
                val = 20.0f;
            } else if (dist <= 18.0f) {
                // Smooth transition from pupil to iris
                val = 160.0f;
            } else if (dist <= 22.0f) {
                // Outer iris transition to surround
                float t = (dist - 18.0f) / 4.0f;
                val = 160.0f * (1.0f - t) + 100.0f * t;
            }

            // Catchlight glint at offset (-3, -3)
            if (with_glint) {
                float gdx = (float)x - (cx - 3.0f);
                float gdy = (float)y - (cy - 3.0f);
                float gdist = std::sqrt(gdx * gdx + gdy * gdy);
                if (gdist <= 2.2f) { val = 250.0f; }
            }

            buf[(size_t)y * W + x] = (uint8_t)std::round(std::max(0.0f, std::min(255.0f, val)));
        }
    }
}

// Generate head patch with eye and distinct head contour/texture
static void generate_synthetic_head(std::vector<uint8_t> &buf, int W, int H, float eye_x, float eye_y)
{
    buf.assign((size_t)W * H, 120);

    // Diagonal contour (skull edge / beak boundary)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float pattern =
                120.0f + 30.0f * std::sin(0.15f * (float)x + 0.1f * (float)y) + 20.0f * std::cos(0.2f * (float)y);
            buf[(size_t)y * W + x] = (uint8_t)std::round(std::max(0.0f, std::min(255.0f, pattern)));
        }
    }

    // Embed eye
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float dx = (float)x - eye_x;
            float dy = (float)y - eye_y;
            float dist = std::sqrt(dx * dx + dy * dy);

            if (dist <= 18.0f) {
                float val = 160.0f;
                if (dist <= 9.0f) { val = 25.0f; }
                // Glint
                float gdx = (float)x - (eye_x - 2.5f);
                float gdy = (float)y - (eye_y - 2.5f);
                if (std::sqrt(gdx * gdx + gdy * gdy) <= 2.0f) { val = 250.0f; }
                buf[(size_t)y * W + x] = (uint8_t)std::round(val);
            }
        }
    }
}

int main()
{
    printf("=== sharp_eye unit tests ===\n");

    // 1. Test sharp_eye_detect on synthetic eye
    {
        printf("1. Testing sharp_eye_detect...\n");
        const int W = 128, H = 128;
        const float true_cx = 64.2f;
        const float true_cy = 63.8f;
        std::vector<uint8_t> img;
        generate_synthetic_eye(img, W, H, true_cx, true_cy, true);

        ic_image crop = make_ic_image(img.data(), W, H);
        sharp_eye_result res{};

        auto t0 = std::chrono::high_resolution_clock::now();
        ic_status st = sharp_eye_detect(&crop, 6.0f, 24.0f, &res);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        CHECK(st == IC_OK, "sharp_eye_detect returned error: %d", (int)st);
        CHECK(std::abs(res.x - true_cx) < 0.5f, "eye x error too large: got %.2f, expected %.2f", res.x, true_cx);
        CHECK(std::abs(res.y - true_cy) < 0.5f, "eye y error too large: got %.2f, expected %.2f", res.y, true_cy);
        CHECK(std::abs(res.radius - 10.0f) <= 3.0f, "detected radius unexpected: %.1f", res.radius);
        CHECK(res.score > 0.0f, "symmetry score not positive: %.2f", res.score);
        CHECK(res.has_glint == 1, "glint not detected");
        CHECK(std::abs(res.glint_x - (true_cx - 3.0f)) <= 1.0f, "glint x wrong: %.1f", res.glint_x);
        CHECK(std::abs(res.glint_y - (true_cy - 3.0f)) <= 1.0f, "glint y wrong: %.1f", res.glint_y);
        CHECK(res.contrast >= 60.0f, "contrast too low: %.1f", res.contrast);

        printf("   OK: eye detected at (%.2f, %.2f) r=%.1f glint=(%.1f, %.1f) in %.3f ms\n", res.x, res.y, res.radius,
               res.glint_x, res.glint_y, elapsed_ms);
    }

    // 2. Test sharp_eye_detect without glint
    {
        printf("2. Testing sharp_eye_detect without glint...\n");
        const int W = 96, H = 96;
        const float true_cx = 48.0f, true_cy = 48.0f;
        std::vector<uint8_t> img;
        generate_synthetic_eye(img, W, H, true_cx, true_cy, false);

        ic_image crop = make_ic_image(img.data(), W, H);
        sharp_eye_result res{};
        ic_status st = sharp_eye_detect(&crop, 6.0f, 20.0f, &res);

        CHECK(st == IC_OK, "sharp_eye_detect returned error: %d", (int)st);
        CHECK(std::abs(res.x - true_cx) < 0.5f, "eye x error: got %.2f", res.x);
        CHECK(std::abs(res.y - true_cy) < 0.5f, "eye y error: got %.2f", res.y);
        CHECK(res.has_glint == 0, "false positive glint reported");
        printf("   OK: eye without glint detected at (%.2f, %.2f) has_glint=%d\n", res.x, res.y, res.has_glint);
    }

    // 3. Test sharp_head_step: rigid LK tracking with known translation and rotation
    {
        printf("3. Testing sharp_head_step rigid tracking...\n");
        const int W = 64, H = 64;
        const float ref_eye_x = 28.0f, ref_eye_y = 28.0f;
        std::vector<uint8_t> ref_img;
        generate_synthetic_head(ref_img, W, H, ref_eye_x, ref_eye_y);

        // Target warped with known translation and small rotation
        const double true_dx = 2.5;
        const double true_dy = -1.5;
        const double true_theta = 0.03;

        std::vector<uint8_t> cur_img(W * H, 120);
        const double cx = (double)W * 0.5;
        const double cy = (double)H * 0.5;

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                // Map current frame (x, y) back to reference frame (tx, ty)
                double x_prime = (double)x - cx - true_dx;
                double y_prime = (double)y - cy - true_dy;
                double cos_t = std::cos(-true_theta);
                double sin_t = std::sin(-true_theta);
                double tx = cx + (cos_t * x_prime - sin_t * y_prime);
                double ty = cy + (sin_t * x_prime + cos_t * y_prime);

                int ix = (int)std::round(tx);
                int iy = (int)std::round(ty);
                if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                    cur_img[(size_t)y * W + x] = ref_img[(size_t)iy * W + ix];
                }
            }
        }

        ic_image ref_head = make_ic_image(ref_img.data(), W, H);
        ic_image cur_crop = make_ic_image(cur_img.data(), W, H);
        sharp_head_step_result step_res{};

        auto t0 = std::chrono::high_resolution_clock::now();
        ic_status st = sharp_head_step(&ref_head, &cur_crop, ref_eye_x, ref_eye_y, &step_res);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        CHECK(st == IC_OK, "sharp_head_step failed: %d", (int)st);
        CHECK(step_res.is_occluded == 0, "false occlusion detected");
        CHECK(std::abs(step_res.dx - true_dx) < 0.6f, "dx error: got %.2f, expected %.2f", step_res.dx, true_dx);
        CHECK(std::abs(step_res.dy - true_dy) < 0.6f, "dy error: got %.2f, expected %.2f", step_res.dy, true_dy);
        CHECK(std::abs(step_res.dtheta - true_theta) < 0.03f, "dtheta error: got %.3f", step_res.dtheta);
        CHECK(step_res.lk_residual < 0.15f, "lk_residual too high: %.3f", step_res.lk_residual);
        CHECK(step_res.eye_score > 0.0f, "eye_score not positive: %.2f", step_res.eye_score);

        float expected_eye_x =
            (float)(cx + true_dx + std::cos(true_theta) * (ref_eye_x - cx) - std::sin(true_theta) * (ref_eye_y - cy));
        float expected_eye_y =
            (float)(cy + true_dy + std::sin(true_theta) * (ref_eye_x - cx) + std::cos(true_theta) * (ref_eye_y - cy));
        CHECK(std::abs(step_res.eye_x - expected_eye_x) < 1.0f, "eye_x error: got %.2f, expected %.2f", step_res.eye_x,
              expected_eye_x);
        CHECK(std::abs(step_res.eye_y - expected_eye_y) < 1.0f, "eye_y error: got %.2f, expected %.2f", step_res.eye_y,
              expected_eye_y);

        printf("   OK: tracked dx=%.2f dy=%.2f dtheta=%.3f eye=(%.2f, %.2f) in %.3f ms\n", step_res.dx, step_res.dy,
               step_res.dtheta, step_res.eye_x, step_res.eye_y, elapsed_ms);
    }

    // 4. Test sharp_head_step occlusion detection
    {
        printf("4. Testing sharp_head_step occlusion handling...\n");
        const int W = 64, H = 64;
        const float ref_eye_x = 28.0f, ref_eye_y = 28.0f;
        std::vector<uint8_t> ref_img;
        generate_synthetic_head(ref_img, W, H, ref_eye_x, ref_eye_y);

        // Copy image but occlude eye region with continuous head pattern
        std::vector<uint8_t> occ_img = ref_img;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float dx = (float)x - ref_eye_x;
                float dy = (float)y - ref_eye_y;
                if (std::sqrt(dx * dx + dy * dy) <= 22.0f) {
                    float pattern = 120.0f + 30.0f * std::sin(0.15f * (float)x + 0.1f * (float)y) +
                                    20.0f * std::cos(0.2f * (float)y);
                    occ_img[(size_t)y * W + x] = (uint8_t)std::round(std::max(0.0f, std::min(255.0f, pattern)));
                }
            }
        }

        ic_image ref_head = make_ic_image(ref_img.data(), W, H);
        ic_image cur_crop = make_ic_image(occ_img.data(), W, H);
        sharp_head_step_result step_res{};

        ic_status st = sharp_head_step(&ref_head, &cur_crop, ref_eye_x, ref_eye_y, &step_res);
        CHECK(st == IC_OK, "sharp_head_step failed: %d", (int)st);
        CHECK(step_res.is_occluded == 1, "failed to detect occlusion when eye is erased");

        printf("   OK: occlusion detected correctly: is_occluded=%d, eye_score=%.1f\n", step_res.is_occluded,
               step_res.eye_score);
    }

    if (fails == 0) {
        printf("=== ALL SHARP_EYE TESTS PASSED ===\n");
        return 0;
    } else {
        printf("=== %d TESTS FAILED ===\n", fails);
        return 1;
    }
}
