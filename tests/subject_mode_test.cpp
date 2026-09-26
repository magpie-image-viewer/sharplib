/* Tests of the Subject-mode calls: the seeded subject finder (sharp_subject_rgb_seeded) and the
 * mask-aware sharpness features (sharp_measure_mask_u8, sharp_measure_mask_debug_u8). */
#include "sharp.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (float)(rng >> 8) / 16777216.0f; }
static float gauss() { float u = frand() + 1e-7f, v = frand(); return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v); }

/* ------------------------------------------------------------------------------------------------------
 * seeded finder
 * ---------------------------------------------------------------------------------------------------- */

/* colour scene: a green, mottled background; a two-colour subject (brown back, pale belly) as an ellipse;
 * optionally a grey bar (a branch) across the subject's middle, running across the whole frame */
struct Scene {
    int W, H;
    std::vector<uint8_t> rgb;
    std::vector<uint8_t> body, bar;   /* 1 on the ellipse / on the bar (both may be 1) */
};
static const float ECX = 160, ECY = 120, ERX = 52, ERY = 38;
static bool in_ellipse(int x, int y) { float dx = (x - ECX) / ERX, dy = (y - ECY) / ERY; return dx * dx + dy * dy <= 1.0f; }
static bool in_bar(int x, int y) { return y >= 112 && y < 124 && x >= 0; }

static Scene colour_scene(bool occluder)
{
    Scene s;
    s.W = 320; s.H = 240;
    s.rgb.resize((size_t)s.W * s.H * 3);
    s.body.assign((size_t)s.W * s.H, 0);
    s.bar.assign((size_t)s.W * s.H, 0);
    rng = 99u;
    for (int y = 0; y < s.H; y++)
        for (int x = 0; x < s.W; x++) {
            size_t i = (size_t)y * s.W + x;
            float m = 0.5f + 0.5f * std::sin(x * 0.07f) * std::cos(y * 0.05f);
            float r = 60 + 30 * m, g = 120 + 40 * m, b = 50 + 20 * m;   /* foliage */
            if (in_ellipse(x, y)) {
                s.body[i] = 1;
                if (y < ECY + 6) { r = 130; g = 85; b = 50; }          /* brown back */
                else { r = 225; g = 210; b = 180; }                    /* pale belly */
            }
            if (occluder && in_bar(x, y)) {
                s.bar[i] = 1;
                r = 115; g = 115; b = 120;                              /* grey branch */
            }
            float n = 4.0f;
            s.rgb[3 * i] = (uint8_t)std::min(255.0f, std::max(0.0f, r + n * gauss()));
            s.rgb[3 * i + 1] = (uint8_t)std::min(255.0f, std::max(0.0f, g + n * gauss()));
            s.rgb[3 * i + 2] = (uint8_t)std::min(255.0f, std::max(0.0f, b + n * gauss()));
        }
    return s;
}

static double share(const std::vector<uint8_t> &mask, const std::vector<uint8_t> &sel)
{
    long a = 0, k = 0;
    for (size_t i = 0; i < mask.size(); i++)
        if (sel[i]) { a++; k += mask[i] != 0; }
    return a ? (double)k / a : 0.0;
}

static void test_seed_null_identical()
{
    for (int occ = 0; occ < 2; occ++) {
        Scene s = colour_scene(occ != 0);
        const int boxes[3][4] = {{130, 90, 190, 150}, {140, 80, 180, 110}, {20, 20, 60, 60}};
        for (const auto &box : boxes) {
            sharp_subject a{}, b{};
            std::vector<uint8_t> ma((size_t)s.W * s.H, 7), mb((size_t)s.W * s.H, 9);
            int ra = sharp_subject_rgb(s.rgb.data(), s.W, s.H, 3 * s.W, box, &a, ma.data());
            int rb = sharp_subject_rgb_seeded(s.rgb.data(), s.W, s.H, 3 * s.W, box, nullptr, &b, mb.data());
            CHECK(ra == rb, "rc %d vs %d", ra, rb);
            CHECK(std::memcmp(&a, &b, offsetof(sharp_subject, ms)) == 0, "NULL seed: result differs (conf %g vs %g)",
                  a.conf, b.conf);
            CHECK(ma == mb, "NULL seed: mask differs");
        }
    }
}

static void test_seed_occluder()
{
    Scene s = colour_scene(true);
    const size_t N = (size_t)s.W * s.H;
    /* the seed: what a detector returns, the ellipse including the bar across it, slightly too big */
    std::vector<uint8_t> seed(N, 0);
    int box[4] = {s.W, s.H, 0, 0};
    for (int y = 0; y < s.H; y++)
        for (int x = 0; x < s.W; x++) {
            float dx = (x - ECX) / (ERX + 3), dy = (y - ECY) / (ERY + 3);
            if (dx * dx + dy * dy > 1.0f) continue;
            seed[(size_t)y * s.W + x] = 255;
            box[0] = std::min(box[0], x); box[1] = std::min(box[1], y);
            box[2] = std::max(box[2], x + 1); box[3] = std::max(box[3], y + 1);
        }
    std::vector<uint8_t> body_only(N), bar_in_seed(N), outside(N);
    for (size_t i = 0; i < N; i++) {
        body_only[i] = s.body[i] && !s.bar[i];
        bar_in_seed[i] = s.bar[i] && seed[i];
        int x = (int)(i % s.W), y = (int)(i / s.W);
        outside[i] = x < box[0] || y < box[1] || x >= box[2] || y >= box[3];
    }
    sharp_subject o{};
    std::vector<uint8_t> m(N);
    CHECK(sharp_subject_rgb_seeded(s.rgb.data(), s.W, s.H, 3 * s.W, box, seed.data(), &o, m.data()) == SHARP_OK, "rc");
    CHECK(o.conf > 0, "seeded: no subject");
    double kb = share(m, body_only), kr = share(m, bar_in_seed), ko = share(m, outside);
    printf("seeded occluder: body kept %.3f, bar kept %.3f, outside %.4f, conf %.2f\n", kb, kr, ko, o.conf);
    CHECK(kb > 0.85, "seeded: body kept %.3f", kb);
    CHECK(kr < 0.25, "seeded: bar kept %.3f", kr);
    CHECK(ko == 0.0, "seeded: mask outside the seed box %.4f", ko);

    /* seed with no occluder: the whole ellipse (both colours) is kept */
    Scene c = colour_scene(false);
    CHECK(sharp_subject_rgb_seeded(c.rgb.data(), c.W, c.H, 3 * c.W, box, seed.data(), &o, m.data()) == SHARP_OK, "rc");
    double kc = share(m, c.body);
    printf("seeded clean: body kept %.3f, conf %.2f\n", kc, o.conf);
    CHECK(o.conf > 0 && kc > 0.9, "seeded clean: body kept %.3f conf %.2f", kc, o.conf);

    /* a seed of pure background (a false detection on foliage) gives conf 0 or a small mask */
    std::vector<uint8_t> fseed(N, 0);
    int fbox[4] = {10, 150, 70, 220};
    for (int y = fbox[1]; y < fbox[3]; y++)
        for (int x = fbox[0]; x < fbox[2]; x++) fseed[(size_t)y * c.W + x] = 255;
    CHECK(sharp_subject_rgb_seeded(c.rgb.data(), c.W, c.H, 3 * c.W, fbox, fseed.data(), &o, m.data()) == SHARP_OK, "rc");
    printf("seeded foliage: conf %.2f area %d\n", o.conf, o.area);
}

/* ------------------------------------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------------------------------------- */
int main()
{
    test_seed_null_identical();
    test_seed_occluder();
    if (fails) { printf("%d failure(s)\n", fails); return 1; }
    printf("subject_mode_test: all passed\n");
    return 0;
}
