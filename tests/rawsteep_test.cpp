/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Split-Green Steepness prototype (sharp_raw_split_green_steepness). */
#include "abi_compat.h"
#include "sharp/rawsteep.h"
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

static double normal_cdf(double x) { return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))); }

// Generate synthetic edge on G1 and G2 planes
static void make_edge(int n, double sigma_sensor, double theta, double offset, double lo, double hi, double noise_sd,
                      std::vector<uint16_t> &g1, std::vector<uint16_t> &g2, std::vector<uint8_t> &mask)
{
    g1.resize((size_t)n * n);
    g2.resize((size_t)n * n);
    mask.resize((size_t)n * n);

    const double c = (double)n;
    const double cos_t = std::cos(theta), sin_t = std::sin(theta);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            // G1 at (2i, 2j+1)
            const double y1 = 2.0 * i, x1 = 2.0 * j + 1.0;
            const double d1 = (x1 - c) * cos_t + (y1 - c) * sin_t - offset;
            const double t1 = -(x1 - c) * sin_t + (y1 - c) * cos_t;
            const double s1 = lo + (hi - lo) * normal_cdf(d1 / sigma_sensor);
            const double n1 = s1 + noise_sd * gauss_rnd();
            g1[(size_t)i * n + j] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(n1)));

            // G2 at (2i+1, 2j)
            const double y2 = 2.0 * i + 1.0, x2 = 2.0 * j;
            const double d2 = (x2 - c) * cos_t + (y2 - c) * sin_t - offset;
            const double s2 = lo + (hi - lo) * normal_cdf(d2 / sigma_sensor);
            const double n2 = s2 + noise_sd * gauss_rnd();
            g2[(size_t)i * n + j] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(n2)));

            // Mask: edge points within 1 sensor px of edge line, within length +-24 sensor px
            const bool is_edge = (std::abs(d1) < 1.0) && (std::abs(t1) < 24.0);
            mask[(size_t)i * n + j] = is_edge ? 1 : 0;
        }
    }
}

int main()
{
    printf("running rawsteep_test...\n");

    // Test 1: hostile and edge arguments
    {
        sharp_rawsteep res;
        uint16_t dummy[16] = {0};
        CHECK(sharp_raw_split_green_steepness(nullptr, 4, dummy, 4, 4, 4, 0, 0, 0.7, 2.0, nullptr, 0, &res) == IC_E_ARG,
              "null g1 should fail");
        CHECK(sharp_raw_split_green_steepness(dummy, 4, nullptr, 4, 4, 4, 0, 0, 0.7, 2.0, nullptr, 0, &res) == IC_E_ARG,
              "null g2 should fail");
        CHECK(sharp_raw_split_green_steepness(dummy, 4, dummy, 4, 4, 4, 0, 0, 0.7, 2.0, nullptr, 0, nullptr) ==
                  IC_E_ARG,
              "null out should fail");
        CHECK(sharp_raw_split_green_steepness(dummy, 2, dummy, 2, 2, 2, 0, 0, 0.7, 2.0, nullptr, 0, &res) == IC_E_SMALL,
              "too small window should fail");
        CHECK(sharp_raw_split_green_steepness(dummy, 4, dummy, 4, 4, 4, 0, 0, 2.0, 0.7, nullptr, 0, &res) == IC_E_ARG,
              "sc <= sf should fail");
    }

    // Test 2: clean synthetic edge blur recovery
    {
        const int n = 48;
        const double true_sigma = 1.0; // sensor px
        std::vector<uint16_t> g1, g2;
        std::vector<uint8_t> mask;
        make_edge(n, true_sigma, 0.4, 0.2, 600.0, 1400.0, 0.0, g1, g2, mask);

        sharp_rawsteep res;
        ic_status st = sharp_raw_split_green_steepness(g1.data(), n, g2.data(), n, n, n, -0.5, 0.5, 0.7, 2.0,
                                                       mask.data(), n, &res);

        CHECK(st == IC_OK, "sharp_raw_split_green_steepness failed: %d", (int)st);
        CHECK(res.n_points > 10, "expected >10 edge points, got %d", res.n_points);
        CHECK(std::abs(res.sigma_eq - 1.15) < 0.15, "clean edge recovery: expected sigma ~1.15, got %.3f",
              res.sigma_eq);
        CHECK(std::abs(res.sigma_naive - 1.15) < 0.15, "clean edge naive: expected sigma ~1.15, got %.3f",
              res.sigma_naive);
        printf("Clean edge: true=%.2f, recovered=%.3f (naive=%.3f), rho2=%.2f, time=%.2f ms\n", true_sigma,
               res.sigma_eq, res.sigma_naive, res.rho2, res.total_ms);
    }

    // Test 3: noisy edge test (high noise: cross product resists noise bias while naive fails)
    {
        const int n = 48;
        const double true_sigma = 1.5; // sensor px
        // High noise: sigma_noise = 80 DN on low-contrast C = 200 edge
        std::vector<uint16_t> g1, g2;
        std::vector<uint8_t> mask;
        make_edge(n, true_sigma, 0.3, 0.0, 900.0, 1100.0, 60.0, g1, g2, mask);

        sharp_rawsteep res;
        ic_status st = sharp_raw_split_green_steepness(g1.data(), n, g2.data(), n, n, n, -0.5, 0.5, 0.7, 2.0,
                                                       mask.data(), n, &res);

        CHECK(st == IC_OK, "sharp_raw_split_green_steepness failed: %d", (int)st);
        printf("High noise C=200: true=%.2f, cross=%.3f, naive=%.3f, q_f=%.1f, q_naive_f=%.1f\n", true_sigma,
               res.sigma_eq, res.sigma_naive, res.q_f, res.q_naive_f);
        // Naive fine-scale energy should be heavily inflated by noise
        CHECK(res.q_naive_f > res.q_f, "naive fine energy should be inflated by noise: naive=%.1f, cross=%.1f",
              res.q_naive_f, res.q_f);
    }

    // Test 4: mosaic wrapper check
    {
        const int W = 64, H = 64;
        std::vector<uint16_t> win((size_t)W * H, 1000);
        // Add a vertical edge down the center
        for (int y = 0; y < H; y++) {
            for (int x = 32; x < W; x++) { win[(size_t)y * W + x] = 2000; }
        }
        ic_image img;
        img.data = win.data();
        img.pixel = IC_U16;
        img.layout = IC_CFA_RGGB;
        img.width = W;
        img.height = H;
        img.stride = W;

        double black[4] = {512, 512, 512, 512};
        sharp_rawsteep res;
        ic_status st = sharp_raw_mosaic_split_green_steepness(&img, SHARP_CFA_RGGB, black, 0.7, 2.0, nullptr, 0, &res);
        CHECK(st == IC_OK, "mosaic steepness failed: %d", (int)st);
        CHECK(std::isfinite(res.sigma_eq), "mosaic sigma_eq should be finite, got %.3f", res.sigma_eq);
        printf("Mosaic edge test: sigma_eq=%.3f, time=%.2f ms\n", res.sigma_eq, res.total_ms);
    }

    if (fails == 0) {
        printf("PASS: all rawsteep tests passed.\n");
        return 0;
    } else {
        printf("FAIL: %d failures in rawsteep tests.\n", fails);
        return 1;
    }
}
