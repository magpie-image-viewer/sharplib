/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the Subject-mode calls: the seeded subject finder (sharp_subject_rgb_seeded) and the
 * mask-aware sharpness features (sharp_measure_mask_u8, sharp_measure_mask_debug_u8, and
 * sharp_measure_mask_ex_u8 with occluder rejection). */
#include "sharp.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

static uint32_t rng = 12345u;
static float frand()
{
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f;
}
static float gauss()
{
    float u = frand() + 1e-7f, v = frand();
    return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v);
}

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
static bool in_ellipse(int x, int y)
{
    float dx = (x - ECX) / ERX, dy = (y - ECY) / ERY;
    return dx * dx + dy * dy <= 1.0f;
}
static bool in_bar(int x, int y) { return y >= 112 && y < 124 && x >= 0; }

static Scene colour_scene(bool occluder)
{
    Scene s;
    s.W = 320;
    s.H = 240;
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
                if (y < ECY + 6) {
                    r = 130;
                    g = 85;
                    b = 50;
                }          /* brown back */
                else {
                    r = 225;
                    g = 210;
                    b = 180;
                }                    /* pale belly */
            }
            if (occluder && in_bar(x, y)) {
                s.bar[i] = 1;
                r = 115;
                g = 115;
                b = 120;                              /* grey branch */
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
        if (sel[i]) {
            a++;
            k += mask[i] != 0;
        }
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
            box[0] = std::min(box[0], x);
            box[1] = std::min(box[1], y);
            box[2] = std::max(box[2], x + 1);
            box[3] = std::max(box[3], y + 1);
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
    CHECK(sharp_subject_rgb_seeded(c.rgb.data(), c.W, c.H, 3 * c.W, fbox, fseed.data(), &o, m.data()) == SHARP_OK,
          "rc");
    printf("seeded foliage: conf %.2f area %d\n", o.conf, o.area);
}

/* hybrid call (sharp_subject_rgb_hybrid): a pale blade lying inside the subject (the colour of the belly, so
 * the colour models cannot separate it and it does not run out of the seed, so the occluder rule does not
 * see it). The camera mask without the blade removes it; a camera mask that misses the thick belly (an
 * under-segmented two-colour subject) keeps the belly; no camera mask, an empty one or one elsewhere gives
 * the seeded call bit for bit. */
static bool in_blade(int x, int y) { return y >= 99 && y < 103 && x >= 128 && x < 196; }

static void test_hybrid_camera()
{
    Scene s = colour_scene(false);
    const int W = s.W, H = s.H;
    const size_t N = (size_t)W * H;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if (in_blade(x, y) && s.body[(size_t)y * W + x]) {
                uint8_t *p = &s.rgb[3 * ((size_t)y * W + x)];
                p[0] = 225;
                p[1] = 210;
                p[2] = 180;
            }
    std::vector<uint8_t> seed(N, 0), blade(N, 0), body(N, 0), belly(N, 0), cam(N, 0), back(N, 0), none(N, 0), far(N, 0);
    int box[4] = {W, H, 0, 0};
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            size_t i = (size_t)y * W + x;
            if (!s.body[i]) {
                if (x < 60 && y < 60) far[i] = 255;
                continue;
            }
            seed[i] = 255;
            box[0] = std::min(box[0], x);
            box[1] = std::min(box[1], y);
            box[2] = std::max(box[2], x + 1);
            box[3] = std::max(box[3], y + 1);
            blade[i] = in_blade(x, y);
            body[i] = !blade[i];
            belly[i] = y >= ECY + 10;
            cam[i] = blade[i] ? 0 : 255;
            back[i] = y < ECY + 6 && !blade[i] ? 255 : 0;
        }
    sharp_subject a{}, b{};
    std::vector<uint8_t> ms(N), mh(N);
    int how = -1;
    CHECK(sharp_subject_rgb_seeded(s.rgb.data(), W, H, 3 * W, box, seed.data(), &a, ms.data()) == SHARP_OK, "rc");
    CHECK(sharp_subject_rgb_hybrid(s.rgb.data(), W, H, 3 * W, box, seed.data(), cam.data(), &b, mh.data(), &how) ==
              SHARP_OK,
          "rc");
    double sb = share(ms, blade), hb = share(mh, blade), hk = share(mh, body);
    printf("hybrid blade: seeded keeps blade %.3f; hybrid keeps blade %.3f, body %.3f, how %d, conf %.2f\n", sb, hb, hk,
           how, b.conf);
    CHECK(sb > 0.8, "seeded call should keep the blade (test premise), kept %.3f", sb);
    CHECK(how == 1, "hybrid: camera rule not applied (how %d)", how);
    CHECK(hb < 0.05, "hybrid: blade kept %.3f", hb);
    CHECK(hk > 0.9, "hybrid: body kept %.3f", hk);
    CHECK(b.conf == a.conf, "hybrid conf %.3f != seeded %.3f", b.conf, a.conf);

    /* under-segmented camera mask (the brown back only): the pale belly is thick and stays */
    CHECK(sharp_subject_rgb_hybrid(s.rgb.data(), W, H, 3 * W, box, seed.data(), back.data(), &b, mh.data(), &how) ==
              SHARP_OK,
          "rc");
    double kb = share(mh, belly), ks = share(ms, belly);
    printf("hybrid under-segmented camera: belly kept %.3f (seeded %.3f), how %d\n", kb, ks, how);
    CHECK(how == 1 && kb > ks - 0.02, "hybrid: belly kept %.3f vs seeded %.3f (how %d)", kb, ks, how);

    /* no camera mask, an empty one, one outside the seed: the seeded call bit for bit */
    const uint8_t *cams[3] = {nullptr, none.data(), far.data()};
    for (int k = 0; k < 3; k++) {
        std::vector<uint8_t> m2(N, 7);
        how = -1;
        CHECK(sharp_subject_rgb_hybrid(s.rgb.data(), W, H, 3 * W, box, seed.data(), cams[k], &b, m2.data(), &how) ==
                  SHARP_OK,
              "rc");
        CHECK(m2 == ms && b.conf == a.conf && b.area == a.area && how == 0,
              "hybrid with camera mask %d differs from the seeded call (how %d)", k, how);
    }
    /* no seed: the plain finder */
    sharp_subject p{};
    std::vector<uint8_t> mp(N), m3(N);
    CHECK(sharp_subject_rgb(s.rgb.data(), W, H, 3 * W, box, &p, mp.data()) == SHARP_OK, "rc");
    CHECK(sharp_subject_rgb_hybrid(s.rgb.data(), W, H, 3 * W, box, nullptr, cam.data(), &b, m3.data(), nullptr) ==
                  SHARP_OK &&
              m3 == mp && b.conf == p.conf,
          "hybrid without a seed differs from sharp_subject_rgb");
}

/* images too big for the finder's int pixel counts and max-flow indices (more than 2^28 pixels) give
 * SHARP_E_ARG before any pixel is read (the buffers here are tiny on purpose) */
static void test_subject_too_big()
{
    uint8_t px[3] = {0, 0, 0}, sd[1] = {255};
    const int W = 1 << 15, H = (1 << 13) + 1;   /* 2^28 + 2^15 pixels */
    int box[4] = {0, 0, 64, 64};
    sharp_subject o{};
    int how = 0;
    CHECK(sharp_subject_rgb(px, W, H, 3 * (ptrdiff_t)W, box, &o, nullptr) == SHARP_E_ARG, "too big: plain");
    CHECK(sharp_subject_rgb_seeded(px, W, H, 3 * (ptrdiff_t)W, box, sd, &o, nullptr) == SHARP_E_ARG, "too big: seeded");
    CHECK(sharp_subject_rgb_hybrid(px, W, H, 3 * (ptrdiff_t)W, box, sd, sd, &o, nullptr, &how) == SHARP_E_ARG,
          "too big: hybrid");
    const int W2 = 1 << 30, H2 = 4;   /* width x height overflows int */
    CHECK(sharp_subject_rgb(px, W2, H2, 3 * (ptrdiff_t)W2, box, &o, nullptr) == SHARP_E_ARG, "too big: int overflow");
}

/* a seed that fills nearly the whole image (a close, large subject): the default dilation (at least 2 cells,
 * here about 16) leaves no background cells outside it, so the background model had no sample and the call
 * gave conf 0. The dilation now shrinks until enough cells stay outside it. A seed covering the whole image
 * still gives conf 0 (nothing to model the background from). */
static void test_seed_large()
{
    const int W = 160, H = 120, B = 8;   /* the subject leaves a B px border of foliage */
    const size_t N = (size_t)W * H;
    std::vector<uint8_t> rgb(N * 3), body(N, 0), seed(N, 0), all(N, 255);
    rng = 7u;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            size_t i = (size_t)y * W + x;
            float m = 0.5f + 0.5f * std::sin(x * 0.07f) * std::cos(y * 0.05f);
            float r = 60 + 30 * m, g = 120 + 40 * m, b = 50 + 20 * m;   /* foliage */
            /* a rounded rectangle, B px from the image edges */
            float dx = std::max(0.0f, std::fabs(x + 0.5f - 0.5f * W) - (0.5f * W - B - 10)),
                  dy = std::max(0.0f, std::fabs(y + 0.5f - 0.5f * H) - (0.5f * H - B - 10));
            if (dx * dx + dy * dy <= 100.0f) {
                body[i] = 1;
                seed[i] = 255;
                if (y < H / 2) {
                    r = 130;
                    g = 85;
                    b = 50;
                }             /* brown back */
                else {
                    r = 225;
                    g = 210;
                    b = 180;
                }                     /* pale belly */
            }
            rgb[3 * i] = (uint8_t)std::min(255.0f, std::max(0.0f, r + 4.0f * gauss()));
            rgb[3 * i + 1] = (uint8_t)std::min(255.0f, std::max(0.0f, g + 4.0f * gauss()));
            rgb[3 * i + 2] = (uint8_t)std::min(255.0f, std::max(0.0f, b + 4.0f * gauss()));
        }
    const int box[4] = {B, B, W - B, H - B};
    sharp_subject o{};
    std::vector<uint8_t> m(N);
    CHECK(sharp_subject_rgb_seeded(rgb.data(), W, H, 3 * W, box, seed.data(), &o, m.data()) == SHARP_OK, "rc");
    double kb = share(m, body);
    printf("seeded large seed: body kept %.3f, conf %.2f, area %d\n", kb, o.conf, o.area);
    CHECK(o.conf > 0, "large seed: conf 0 (no background sample outside the dilated seed)");
    CHECK(kb > 0.9, "large seed: body kept %.3f", kb);

    const int fbox[4] = {0, 0, W, H};
    CHECK(sharp_subject_rgb_seeded(rgb.data(), W, H, 3 * W, fbox, all.data(), &o, m.data()) == SHARP_OK, "rc");
    printf("seeded whole-image seed: conf %.2f, area %d\n", o.conf, o.area);
    CHECK(o.conf == 0, "whole-image seed: conf %.2f, expected 0", o.conf);
}

/* ------------------------------------------------------------------------------------------------------
 * mask-aware features
 * ---------------------------------------------------------------------------------------------------- */

static std::vector<float> blur_f(const std::vector<float> &a, int W, int H, double sigma)
{
    if (sigma <= 0) return a;
    int r = (int)std::ceil(3 * sigma);
    std::vector<float> k(2 * r + 1), t(a.size()), o(a.size());
    double s = 0;
    for (int i = -r; i <= r; i++) {
        k[i + r] = (float)std::exp(-0.5 * i * i / (sigma * sigma));
        s += k[i + r];
    }
    for (auto &v : k) v = (float)(v / s);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float acc = 0;
            for (int i = -r; i <= r; i++) acc += k[i + r] * a[(size_t)y * W + std::min(std::max(x + i, 0), W - 1)];
            t[(size_t)y * W + x] = acc;
        }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float acc = 0;
            for (int i = -r; i <= r; i++) acc += k[i + r] * t[(size_t)std::min(std::max(y + i, 0), H - 1) * W + x];
            o[(size_t)y * W + x] = acc;
        }
    return o;
}

/* grey scene with edges everywhere: discs of random grey on a flat background (flat areas for the grain
 * estimate), defocus blur `sigma`, then white grain of sd `noise` */
static std::vector<float> edges_f(int W, int H, uint32_t seed)
{
    std::vector<float> a((size_t)W * H, 90.0f);
    rng = seed;
    const int nd = W * H / 5000;
    for (int k = 0; k < nd; k++) {
        float cx = frand() * W, cy = frand() * H, r = 8 + frand() * 32, v = 30 + frand() * 190;
        int ya = std::max(0, (int)(cy - r)), yb = std::min(H, (int)(cy + r) + 1);
        int xa = std::max(0, (int)(cx - r)), xb = std::min(W, (int)(cx + r) + 1);
        for (int y = ya; y < yb; y++)
            for (int x = xa; x < xb; x++)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r) a[(size_t)y * W + x] = v;
    }
    return a;
}
static std::vector<uint8_t> to_u8(const std::vector<float> &a, float noise, uint32_t seed)
{
    std::vector<uint8_t> out(a.size());
    rng = seed;
    for (size_t i = 0; i < a.size(); i++)
        out[i] = (uint8_t)std::min(255.0f, std::max(0.0f, a[i] + noise * gauss() + 0.5f));
    return out;
}
static std::vector<uint8_t> textured(int W, int H, double sigma, float noise = 3.0f)
{ return to_u8(blur_f(edges_f(W, H, 777u), W, H, sigma), noise, 4242u); }
static std::vector<uint8_t> disc_mask(int W, int H, float cx, float cy, float r)
{
    std::vector<uint8_t> m((size_t)W * H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if ((x + 0.5f - cx) * (x + 0.5f - cx) + (y + 0.5f - cy) * (y + 0.5f - cy) <= r * r)
                m[(size_t)y * W + x] = 255;
    return m;
}
static double rel(double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-9); }

static void test_mask_box_equivalence()
{
    const int W = 1200, H = 900;
    std::vector<uint8_t> g = textured(W, H, 0.0);
    int box[4] = {300, 200, 900, 700};
    sharp_features fb{};
    CHECK(sharp_measure_u8(g.data(), W, H, W, box, 1600, &fb) == SHARP_OK, "box rc");
    std::vector<uint8_t> m((size_t)W * H, 0);
    for (int y = box[1]; y < box[3]; y++)
        for (int x = box[0]; x < box[2]; x++) m[(size_t)y * W + x] = 1;
    sharp_subject_features fm{};
    CHECK(sharp_measure_mask_u8(g.data(), W, H, W, m.data(), 1600, &fm) == SHARP_OK, "mask rc");
    printf("mask box: es_c50 %.4f / box %.4f, es_n50 %.4f / %.4f, ob_q25 %.3f / %.3f, best %.4f, zone %d %d %d %d, "
           "tiles %d / %d (box tiles_c %d), %.1f ms\n",
           fm.es_c50_all, fb.es_c50, fm.es_n50_all, fb.es_n50, fm.ob_q25_all, fb.ob_q25, fm.es_c50_best, fm.zone[0],
           fm.zone[1], fm.zone[2], fm.zone[3], fm.tiles_q, fm.tiles_total, fb.tiles_c, fm.ms);
    CHECK(rel(fm.es_c50_all, fb.es_c50) < 0.10, "es_c50_all %.4f vs box %.4f", fm.es_c50_all, fb.es_c50);
    CHECK(rel(fm.es_n50_all, fb.es_n50) < 0.10, "es_n50_all %.4f vs box %.4f", fm.es_n50_all, fb.es_n50);
    CHECK(std::fabs(fm.ob_q25_all - fb.ob_q25) < 0.25, "ob_q25_all %.3f vs box %.3f", fm.ob_q25_all, fb.ob_q25);
    /* zone: SHARP_MASK_ZONE x SHARP_MASK_ZONE tiles (default 3 x 3) */
    CHECK(fm.zone[2] - fm.zone[0] >= 160 && fm.zone[2] - fm.zone[0] <= 520, "zone width %d", fm.zone[2] - fm.zone[0]);
    CHECK(fm.zone[0] >= box[0] - 8 && fm.zone[2] <= box[2] + 8 && fm.zone[1] >= box[1] - 8 && fm.zone[3] <= box[3] + 8,
          "zone outside the band");
    /* uniform texture: the best block's median is not guaranteed above the mean of the grid medians, only close */
    CHECK(fm.es_c50_best >= 0.98f * fm.es_c50_all, "best %.4f well below all %.4f", fm.es_c50_best, fm.es_c50_all);
    /* empty and tiny masks */
    std::vector<uint8_t> z((size_t)W * H, 0);
    CHECK(sharp_measure_mask_u8(g.data(), W, H, W, z.data(), 1600, &fm) == SHARP_E_SMALL, "empty mask rc");
    CHECK(std::isnan(fm.es_c50_best) && fm.zone[0] == -1, "empty mask: features not reset");
    z[(size_t)400 * W + 400] = 1;
    CHECK(sharp_measure_mask_u8(g.data(), W, H, W, z.data(), 1600, &fm) == SHARP_E_SMALL, "one-pixel mask rc");
}

static void test_mask_blur_monotone()
{
    const int W = 1000, H = 800;
    std::vector<uint8_t> m = disc_mask(W, H, 500, 400, 300);
    float prev = 1e9f, prev_all = 1e9f;
    for (double s : {0.0, 1.0, 2.0, 3.0, 4.5}) {
        std::vector<uint8_t> g = textured(W, H, s);
        sharp_subject_features f{};
        CHECK(sharp_measure_mask_u8(g.data(), W, H, W, m.data(), 800, &f) == SHARP_OK, "rc");
        printf("mask blur %.1f: best %.4f all %.4f n_best %.4f ob_best %.3f ob_all %.3f tiles %d/%d\n", s,
               f.es_c50_best, f.es_c50_all, f.es_n50_best, f.ob_q25_best, f.ob_q25_all, f.tiles_q, f.tiles_total);
        CHECK(f.es_c50_best < prev, "blur %.1f: best %.4f not below %.4f", s, f.es_c50_best, prev);
        CHECK(f.es_c50_all < prev_all, "blur %.1f: all %.4f not below %.4f", s, f.es_c50_all, prev_all);
        prev = f.es_c50_best;
        prev_all = f.es_c50_all;
    }
}

/* sharp texture only well outside the mask, blurred inside and around it: the features equal those of
 * the image blurred everywhere */
static void test_mask_outside_ignored()
{
    const int W = 1000, H = 800;
    const float cx = 500, cy = 400, r = 220;
    std::vector<float> e = edges_f(W, H, 777u), eb = blur_f(e, W, H, 3.0);
    std::vector<float> mix(e);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= (r + 40) * (r + 40))
                mix[(size_t)y * W + x] = eb[(size_t)y * W + x];
    std::vector<uint8_t> gm = to_u8(mix, 3.0f, 4242u), gb = to_u8(eb, 3.0f, 4242u), gs = to_u8(e, 3.0f, 4242u);
    std::vector<uint8_t> m = disc_mask(W, H, cx, cy, r);
    sharp_subject_features fm{}, fb{}, fs{};
    CHECK(sharp_measure_mask_u8(gm.data(), W, H, W, m.data(), 800, &fm) == SHARP_OK, "rc");
    CHECK(sharp_measure_mask_u8(gb.data(), W, H, W, m.data(), 800, &fb) == SHARP_OK, "rc");
    CHECK(sharp_measure_mask_u8(gs.data(), W, H, W, m.data(), 800, &fs) == SHARP_OK, "rc");
    printf("mask outside: mixed %.4f / %.4f, all blurred %.4f / %.4f, all sharp %.4f / %.4f (all / best)\n",
           fm.es_c50_all, fm.es_c50_best, fb.es_c50_all, fb.es_c50_best, fs.es_c50_all, fs.es_c50_best);
    CHECK(rel(fm.es_c50_all, fb.es_c50_all) < 0.05, "all: mixed %.4f vs blurred %.4f", fm.es_c50_all, fb.es_c50_all);
    CHECK(rel(fm.es_c50_best, fb.es_c50_best) < 0.05, "best: mixed %.4f vs blurred %.4f", fm.es_c50_best,
          fb.es_c50_best);
    CHECK(fs.es_c50_all > 1.3 * fb.es_c50_all, "sharp %.4f not above blurred %.4f", fs.es_c50_all, fb.es_c50_all);
    /* the box call on the disc's bounding box does see the sharp surroundings */
    int box[4] = {(int)(cx - r), (int)(cy - r), (int)(cx + r), (int)(cy + r)};
    sharp_features f{};
    CHECK(sharp_measure_u8(gm.data(), W, H, W, box, 800, &f) == SHARP_OK, "box rc");
    printf("mask outside: box call on the mixed image %.4f\n", f.es_c50);
}

static void test_mask_isa_and_debug()
{
    const int W = 1000, H = 800;
    std::vector<uint8_t> g = textured(W, H, 1.0);
    std::vector<uint8_t> m = disc_mask(W, H, 470, 380, 260);
    sharp_subject_features ref{};
    bool have_ref = false;
    for (int isa = 0; isa <= 2; isa++) {
        if (!sharp_isa_available(isa)) continue;
        sharp_set_isa(isa);
        sharp_subject_features f{}, fd{};
        CHECK(sharp_measure_mask_u8(g.data(), W, H, W, m.data(), 1600, &f) == SHARP_OK, "rc");
        sharp_debug d;
        CHECK(sharp_measure_mask_debug_u8(g.data(), W, H, W, m.data(), 1600, &fd, &d) == SHARP_OK, "debug rc");
        CHECK(std::memcmp(&f, &fd, offsetof(sharp_subject_features, ms)) == 0, "isa %d: debug features differ", isa);
        printf("mask isa %s: best %.5f all %.5f n %.5f ob %.4f zone %d %d %d %d, debug tiles %d points %d\n",
               sharp_isa_name(isa), f.es_c50_best, f.es_c50_all, f.es_n50_best, f.ob_q25_best, f.zone[0], f.zone[1],
               f.zone[2], f.zone[3], d.n_tiles, d.n_points);
        /* every debug tile holds at least half band (mask dilated 8 px, square), counted on the half-res samples */
        int bad = 0;
        for (int i = 0; i < d.n_tiles; i++) {
            const sharp_debug_tile &t = d.tiles[i];
            long in = 0, all = 0;
            for (int y = t.y0 + ((t.y0 + d.y0) & 1); y < t.y1; y += 2)
                for (int x = t.x0 + ((t.x0 + d.x0) & 1); x < t.x1; x += 2) {
                    const int ix = x + d.x0 - ((x + d.x0) & 1), iy = y + d.y0 - ((y + d.y0) & 1);
                    bool hit = false;
                    for (int yy = std::max(0, iy - 8); yy <= std::min(H - 1, iy + 9) && !hit; yy++)
                        for (int xx = std::max(0, ix - 8); xx <= std::min(W - 1, ix + 9); xx++)
                            if (m[(size_t)yy * W + xx]) {
                                hit = true;
                                break;
                            }
                    in += hit;
                    all++;
                }
            if (all == 0 || in < 0.5 * all - 2) bad++;
        }
        CHECK(bad == 0, "isa %d: %d debug tiles under half band", isa, bad);
        CHECK(d.n_tiles > 0 && d.n_points > 0, "isa %d: empty debug capture", isa);
        sharp_debug_free(&d);
        if (!have_ref) {
            ref = f;
            have_ref = true;
            continue;
        }
        CHECK(rel(f.es_c50_best, ref.es_c50_best) < 0.02, "isa %d: best %.5f vs scalar %.5f", isa, f.es_c50_best,
              ref.es_c50_best);
        CHECK(rel(f.es_c50_all, ref.es_c50_all) < 0.02, "isa %d: all %.5f vs scalar %.5f", isa, f.es_c50_all,
              ref.es_c50_all);
        CHECK(std::memcmp(f.zone, ref.zone, sizeof f.zone) == 0, "isa %d: zone differs from scalar", isa);
    }
    sharp_set_isa(-1);
}

/* occluder rejection: a sharp bar (a twig or grass blade in focus) across a blurred subject */
static void draw_bar(std::vector<float> &a, int W, int H, float y0, float slope, float half, float grey,
                     float xa = -1e9f, float xb = 1e9f)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            if (x < xa || x >= xb) continue;
            const float d = std::fabs((y + 0.5f) - (y0 + slope * (x + 0.5f))) / std::sqrt(1.0f + slope * slope);
            const float cov = std::min(1.0f, std::max(0.0f, half - d + 0.5f)); /* anti-aliased edge */
            if (cov > 0) a[(size_t)y * W + x] = (1 - cov) * a[(size_t)y * W + x] + cov * grey;
        }
}

static void test_mask_occluder()
{
    const int W = 1000, H = 800;
    const float cx = 500, cy = 400, r = 260;
    std::vector<uint8_t> m = disc_mask(W, H, cx, cy, r);
    std::vector<float> soft = blur_f(edges_f(W, H, 777u), W, H, 3.0);
    std::vector<float> occ(soft);
    draw_bar(occ, W, H, 300.0f, 0.25f, 4.0f, 235.0f); /* runs across the whole frame */
    std::vector<uint8_t> gs = to_u8(soft, 3.0f, 4242u), go = to_u8(occ, 3.0f, 4242u);
    sharp_subject_features plain{}, e0{}, clean{}, rej{};
    sharp_subject_features_ex x0{}, xc{}, xo{};
    /* flags 0, no exclusion: exactly the plain call */
    CHECK(sharp_measure_mask_u8(go.data(), W, H, W, m.data(), 800, &plain) == SHARP_OK, "rc");
    CHECK(sharp_measure_mask_ex_u8(go.data(), W, H, W, m.data(), nullptr, 800, 0, &e0, &x0, nullptr, 0, nullptr) ==
              SHARP_OK,
          "rc");
    CHECK(std::memcmp(&plain, &e0, offsetof(sharp_subject_features, ms)) == 0,
          "ex call without flags differs from the plain call");
    CHECK(x0.tiles_rejected == 0 && x0.es_c50_all_raw == plain.es_c50_all, "ex without flags: raw fields");
    /* no occluder: nothing rejected, the features unchanged */
    CHECK(sharp_measure_mask_ex_u8(gs.data(), W, H, W, m.data(), nullptr, 800, SHARP_MASK_REJECT, &clean, &xc, nullptr,
                                   0, nullptr) == SHARP_OK,
          "rc");
    printf("occluder: clean all %.4f (raw %.4f) ob %.3f (raw %.3f), rejected %d of %d, rejection %.1f ms\n",
           clean.es_c50_all, xc.es_c50_all_raw, clean.ob_q25_all, xc.ob_q25_all_raw, xc.tiles_rejected,
           xc.tiles_measured, xc.reject_ms);
    CHECK(xc.tiles_rejected == 0, "clean: %d tiles rejected", xc.tiles_rejected);
    CHECK(clean.es_c50_all == xc.es_c50_all_raw && clean.ob_q25_all == xc.ob_q25_all_raw, "clean: features changed");
    /* the bar: lifts the raw features, rejection brings them back near the clean ones */
    std::vector<sharp_mask_tile> tiles(2048);
    CHECK(sharp_measure_mask_ex_u8(go.data(), W, H, W, m.data(), nullptr, 800, SHARP_MASK_REJECT, &rej, &xo,
                                   tiles.data(), (int)tiles.size(), nullptr) == SHARP_OK,
          "rc");
    printf("occluder: bar raw all %.4f ob %.3f, after rejection all %.4f best %.4f ob %.3f, rejected %d of %d\n",
           xo.es_c50_all_raw, xo.ob_q25_all_raw, rej.es_c50_all, rej.es_c50_best, rej.ob_q25_all, xo.tiles_rejected,
           xo.tiles_measured);
    CHECK(xo.es_c50_all_raw > 1.15f * clean.es_c50_all, "bar: raw %.4f does not lift clean %.4f (test not sensitive)",
          xo.es_c50_all_raw, clean.es_c50_all);
    CHECK(rel(rej.es_c50_all, clean.es_c50_all) < 0.08, "bar: after rejection %.4f vs clean %.4f", rej.es_c50_all,
          clean.es_c50_all);
    CHECK(rej.es_c50_best < 1.1f * clean.es_c50_best, "bar: best %.4f vs clean %.4f", rej.es_c50_best,
          clean.es_c50_best);
    CHECK(xo.tiles_rejected > 0 && xo.n_tiles > 0 && xo.n_tiles <= (int)tiles.size(), "bar: counts");
    int nrej = 0, bad = 0;
    for (int i = 0; i < xo.n_tiles; i++) {
        const sharp_mask_tile &t = tiles[(size_t)i];
        nrej += t.rejected && std::isfinite(t.es_c);
        /* a rejected tile touches the bar (within 40 px) */
        const float yc0 = 300.0f + 0.25f * t.box[0], yc1 = 300.0f + 0.25f * t.box[2];
        if (t.rejected && (std::min(yc0, yc1) > t.box[3] + 40 || std::max(yc0, yc1) < t.box[1] - 40)) bad++;
    }
    CHECK(nrej == xo.tiles_rejected, "tiles: %d rejected vs count %d", nrej, xo.tiles_rejected);
    CHECK(bad == 0, "%d rejected tiles away from the bar", bad);
    /* a bar inside the mask only (not reaching the ring) is left alone, unless the caller excludes it */
    std::vector<float> inner(soft);
    draw_bar(inner, W, H, 300.0f, 0.25f, 4.0f, 235.0f, 300.0f, 560.0f);
    std::vector<uint8_t> gi = to_u8(inner, 3.0f, 4242u);
    std::vector<uint8_t> ex((size_t)W * H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 300; x < 560; x++)
            if (std::fabs((y + 0.5f) - (300.0f + 0.25f * (x + 0.5f))) <= 24.0f && m[(size_t)y * W + x])
                ex[(size_t)y * W + x] = 1;
    sharp_subject_features fi{}, fe{};
    sharp_subject_features_ex xi{}, xe{};
    CHECK(sharp_measure_mask_ex_u8(gi.data(), W, H, W, m.data(), nullptr, 800, SHARP_MASK_REJECT, &fi, &xi, nullptr, 0,
                                   nullptr) == SHARP_OK,
          "rc");
    CHECK(sharp_measure_mask_ex_u8(gi.data(), W, H, W, m.data(), ex.data(), 800, SHARP_MASK_REJECT, &fe, &xe, nullptr,
                                   0, nullptr) == SHARP_OK,
          "rc");
    printf("occluder: inner bar raw %.4f, no exclusion %.4f (%d rejected), excluded %.4f (%d rejected)\n",
           xi.es_c50_all_raw, fi.es_c50_all, xi.tiles_rejected, fe.es_c50_all, xe.tiles_rejected);
    CHECK(xe.tiles_rejected > xi.tiles_rejected, "exclusion rejects nothing more");
    CHECK(fe.es_c50_all < fi.es_c50_all || fe.es_c50_all <= 1.08f * clean.es_c50_all, "exclusion: %.4f vs %.4f",
          fe.es_c50_all, fi.es_c50_all);
    /* every tile rejected: NaN features, or all tiles with SHARP_MASK_KEEP_ALL */
    std::vector<float> cage(soft);
    for (int k = -6; k <= 6; k++) draw_bar(cage, W, H, 400.0f + 45.0f * k - 0.3f * 500.0f, 0.3f, 3.0f, 235.0f);
    std::vector<uint8_t> gc = to_u8(cage, 3.0f, 4242u);
    std::vector<uint8_t> small = disc_mask(W, H, cx, cy, 90);
    sharp_subject_features fa{}, fk{};
    sharp_subject_features_ex xa{}, xk{};
    CHECK(sharp_measure_mask_ex_u8(gc.data(), W, H, W, small.data(), nullptr, 800, SHARP_MASK_REJECT, &fa, &xa, nullptr,
                                   0, nullptr) == SHARP_OK,
          "rc");
    CHECK(sharp_measure_mask_ex_u8(gc.data(), W, H, W, small.data(), nullptr, 800,
                                   SHARP_MASK_REJECT | SHARP_MASK_KEEP_ALL, &fk, &xk, nullptr, 0, nullptr) == SHARP_OK,
          "rc");
    printf("occluder: fence over a small subject: rejected %d of %d, all %.4f, keep-all %.4f (raw %.4f)\n",
           xa.tiles_rejected, xa.tiles_measured, fa.es_c50_all, fk.es_c50_all, xk.es_c50_all_raw);
    if (xa.tiles_rejected == xa.tiles_measured && xa.tiles_measured > 0) {
        CHECK(std::isnan(fa.es_c50_all) && std::isnan(fa.es_c50_best) && fa.tiles_q == 0,
              "all rejected: features not NaN");
        CHECK(fk.es_c50_all == xk.es_c50_all_raw, "keep-all: %.4f vs raw %.4f", fk.es_c50_all, xk.es_c50_all_raw);
    }
}

/* ------------------------------------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------------------------------------- */
int main()
{
    test_seed_null_identical();
    test_seed_occluder();
    test_hybrid_camera();
    test_subject_too_big();
    test_seed_large();
    test_mask_box_equivalence();
    test_mask_blur_monotone();
    test_mask_outside_ignored();
    test_mask_isa_and_debug();
    test_mask_occluder();
    if (fails) {
        printf("%d failure(s)\n", fails);
        return 1;
    }
    printf("subject_mode_test: all passed\n");
    return 0;
}
