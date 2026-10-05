/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the Defocus Cue (src/subject_dfx.cpp: sharp_subject_dfx_rgb; src/crawl.cpp: sharp_crawl_at_dfx).
 * Scene: a sharp checker-textured ellipse on a blurred background of nearly the same two colours (the subject's
 * hue differs by HUE). Checks:
 *   - the Defocus Map reads the ellipse sharper than the background;
 *   - without a cue (NULL, or map NULL) the results are bit-identical to sharp_subject_rgb,
 *     sharp_subject_rgb_seeded and sharp_crawl_at;
 *   - with the map the cue still finds the ellipse (IoU >= 0.9, no worse than colour alone), unseeded and in a
 *     crawl. The cue's gain on real frames is measured in Magpie's notes, not here (the unseeded finder's stuff
 *     rule rejects a synthetic subject of the background's own colours with or without the cue);
 *   - a map of NaN only and a map rectangle outside the image are handled (no crash, SHARP_OK);
 *   - hostile cue arguments (bad sizes, lo / hi, negative weights, NaN, an inverted rect) return SHARP_E_ARG.
 * Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#ifndef HUE
#define HUE 20
#endif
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

static uint32_t rng = 7u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

static bool same(const sharp_subject &a, const sharp_subject &b)
{
    return a.box[0] == b.box[0] && a.box[1] == b.box[1] && a.box[2] == b.box[2] && a.box[3] == b.box[3] &&
           a.conf == b.conf && a.area == b.area;
}

int main()
{
    const int W = 512, H = 384;
    const float ex = 270, ey = 190, ea = 70, eb = 50;
    /* two-colour checker: sharp inside the ellipse, box-blurred (radius 6, three passes) outside */
    std::vector<float> t((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) t[(size_t)y * W + x] = (((x / 5) + (y / 5)) & 1) ? 1.f : 0.f;
    std::vector<float> b = t, tmp(t.size());
    for (int pass = 0; pass < 3; pass++) {
        const int r = 6;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float s = 0;
                int c = 0;
                for (int d = -r; d <= r; d++) {
                    int xx = x + d;
                    if (xx >= 0 && xx < W) {
                        s += b[(size_t)y * W + xx];
                        c++;
                    }
                }
                tmp[(size_t)y * W + x] = s / c;
            }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float s = 0;
                int c = 0;
                for (int d = -r; d <= r; d++) {
                    int yy = y + d;
                    if (yy >= 0 && yy < H) {
                        s += tmp[(size_t)yy * W + x];
                        c++;
                    }
                }
                b[(size_t)y * W + x] = s / c;
            }
    }
    std::vector<uint8_t> img((size_t)W * H * 3), gray((size_t)W * H);
    std::vector<uint8_t> truth((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float dx = (x - ex) / ea, dy = (y - ey) / eb;
            const bool in = dx * dx + dy * dy <= 1.f;
            truth[(size_t)y * W + x] = in;
            const float v = in ? t[(size_t)y * W + x] : b[(size_t)y * W + x];
            const int n = (int)(urand() % 7) - 3;
            uint8_t *p = &img[((size_t)y * W + x) * 3];
            /* colour A (dark brown) at v = 0, colour B (light tan) at v = 1 */
            const int dc = in ? HUE : 0;   /* the subject's hue differs a little */
            p[0] = (uint8_t)std::lround(60 + dc + v * 140 + n);
            p[1] = (uint8_t)std::lround(45 + v * 120 + n);
            p[2] = (uint8_t)std::lround(30 - dc / 2 + v * 90 + n);
            gray[(size_t)y * W + x] = (uint8_t)std::lround(0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]);
        }
    const int box[4] = {(int)(ex - 30), (int)(ey - 22), (int)(ex + 30), (int)(ey + 22)};
    const ptrdiff_t st = (ptrdiff_t)W * 3;

    /* Defocus Map of the scene */
    sharp_defocus_params dp;
    sharp_defocus_params_default(&dp);
    const int dw = W / dp.step, dh = H / dp.step;
    std::vector<float> map((size_t)dw * dh);
    int rc = sharp_defocus_map_u8(gray.data(), W, H, W, &dp, nullptr, nullptr, map.data(), nullptr);
    CHECK(rc == SHARP_OK, "defocus map rc %d", rc);
    {
        double si = 0, so = 0;
        int ni = 0, no = 0;
        for (int y = 0; y < dh; y++)
            for (int x = 0; x < dw; x++) {
                const float v = map[(size_t)y * dw + x];
                if (!std::isfinite(v)) continue;
                const float dx = ((x + 0.5f) * dp.step - ex) / ea, dy = ((y + 0.5f) * dp.step - ey) / eb;
                const float r2 = dx * dx + dy * dy;
                if (r2 < 0.6f) {
                    si += std::log(v);
                    ni++;
                } else if (r2 > 1.6f) {
                    so += std::log(v);
                    no++;
                }
            }
        const double gi = ni ? std::exp(si / ni) : 0, go = no ? std::exp(so / no) : 0;
        printf("map: sigma inside %.2f px (%d cells), outside %.2f px (%d cells)\n", gi, ni, go, no);
        CHECK(ni > 50 && no > 50 && go > 2 * gi, "map does not separate: inside %.2f outside %.2f", gi, go);
    }

    auto iou = [&](const std::vector<uint8_t> &m) {
        long in = 0, un = 0;
        for (size_t i = 0; i < m.size(); i++) {
            in += (m[i] > 0) && truth[i];
            un += (m[i] > 0) || truth[i];
        }
        return un ? (double)in / un : 0.0;
    };

    /* no cue: identical to the colour-only finders */
    sharp_subject o0, o1;
    std::vector<uint8_t> m0((size_t)W * H), m1((size_t)W * H);
    CHECK(sharp_subject_rgb(img.data(), W, H, st, box, &o0, m0.data()) == SHARP_OK, "base rc");
    int how = -1;
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, nullptr, &o1, m1.data(), &how) == SHARP_OK,
          "NULL cue rc");
    CHECK(same(o0, o1) && m0 == m1 && how == 0, "NULL cue differs from sharp_subject_rgb");
    sharp_defocus_cue cue;
    sharp_defocus_cue_default(&cue);
    CHECK(cue.map == nullptr && cue.w == 5.0f && cue.margin == 0.4f && cue.flat == 0.5f && cue.found == 0.7f,
          "cue defaults");
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &cue, &o1, m1.data(), nullptr) == SHARP_OK,
          "map NULL rc");
    CHECK(same(o0, o1) && m0 == m1, "map NULL differs from sharp_subject_rgb");
    std::vector<uint8_t> seed((size_t)W * H, 0);
    for (int y = box[1]; y < box[3]; y++)
        for (int x = box[0]; x < box[2]; x++) seed[(size_t)y * W + x] = 255;
    CHECK(sharp_subject_rgb_seeded(img.data(), W, H, st, box, seed.data(), &o0, m0.data()) == SHARP_OK, "seeded rc");
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, seed.data(), nullptr, &o1, m1.data(), nullptr) == SHARP_OK,
          "seeded NULL cue rc");
    CHECK(same(o0, o1) && m0 == m1, "seeded NULL cue differs from sharp_subject_rgb_seeded");
    const float fb[4] = {ex - ea, ey - eb, ex + ea, ey + eb};   /* the crawl candidate: the ellipse's box */
    sharp_crawl_res c0, c1;
    std::vector<uint8_t> q0(64 * 64), q1(64 * 64);
    CHECK(sharp_crawl_at(img.data(), W, H, st, nullptr, 0, 0, fb, 0.5f, 0.15f, 320, &c0, q0.data(), 64, 64) == SHARP_OK,
          "crawl rc");
    CHECK(sharp_crawl_at_dfx(img.data(), W, H, st, nullptr, 0, 0, fb, 0.5f, 0.15f, 320, nullptr, &c1, q1.data(), 64,
                             64) == SHARP_OK,
          "crawl NULL cue rc");
    CHECK(std::memcmp(c0.box, c1.box, sizeof c0.box) == 0 && c0.conf == c1.conf && c0.area == c1.area && q0 == q1,
          "crawl NULL cue differs from sharp_crawl_at");

    /* with the map: the cue separates the sharp ellipse at least as well as colour */
    CHECK(sharp_subject_rgb(img.data(), W, H, st, box, &o0, m0.data()) == SHARP_OK, "base rc");
    cue.map = map.data();
    cue.dw = dw;
    cue.dh = dh;
    rc = sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &cue, &o1, m1.data(), &how);
    CHECK(rc == SHARP_OK, "cue rc %d", rc);
    const double i0 = o0.conf > 0 ? iou(m0) : 0.0, i1 = o1.conf > 0 ? iou(m1) : 0.0;
    printf("colour IoU %.3f conf %.3f, cue IoU %.3f conf %.3f how %d\n", i0, o0.conf, i1, o1.conf, how);
    CHECK(i1 >= 0.9 && i1 >= i0 - 0.02, "cue IoU %.3f (colour %.3f)", i1, i0);
    /* the crawl with the map (rect given explicitly in frame px) */
    sharp_defocus_cue cr = cue;
    cr.rect[0] = 0;
    cr.rect[1] = 0;
    cr.rect[2] = (float)(dw * dp.step);
    cr.rect[3] = (float)(dh * dp.step);
    rc = sharp_crawl_at_dfx(img.data(), W, H, st, nullptr, 0, 0, fb, 0.5f, 0.15f, 320, &cr, &c1, q1.data(), 64, 64);
    CHECK(rc == SHARP_OK, "crawl cue rc %d", rc);
    CHECK(c1.conf > 0 && c1.area > 0.9f * 3.14159f * ea * eb && c1.area < 1.1f * 3.14159f * ea * eb,
          "crawl cue area %g", c1.area);
    printf("crawl colour conf %.3f area %.0f, cue conf %.3f area %.0f (ellipse %.0f)\n", c0.conf, c0.area, c1.conf,
           c1.area, 3.14159f * ea * eb);

    /* degenerate maps */
    std::vector<float> nanmap(map.size(), std::numeric_limits<float>::quiet_NaN());
    sharp_defocus_cue cn = cue;
    cn.map = nanmap.data();
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &cn, &o1, m1.data(), nullptr) == SHARP_OK,
          "NaN map rc");
    cn = cue;
    cn.rect[0] = 2000;
    cn.rect[1] = 2000;
    cn.rect[2] = 3000;
    cn.rect[3] = 3000;
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &cn, &o1, m1.data(), nullptr) == SHARP_OK,
          "outside rect rc");
    CHECK(sharp_crawl_at_dfx(img.data(), W, H, st, nullptr, 0, 0, fb, 0.5f, 0.15f, 320, &cn, &c1, nullptr, 0, 0) ==
              SHARP_OK,
          "crawl outside rect rc");

    /* hostile arguments */
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (int k = 0; k < 13; k++) {
        sharp_defocus_cue h = cue;
        switch (k) {
        case 0: h.dw = 0; break;
        case 1: h.dh = -3; break;
        case 2: h.lo = 0; break;
        case 3: h.hi = h.lo; break;
        case 4: h.hi = inf; break;
        case 5: h.w = -1; break;
        case 6: h.pw = nan; break;
        case 7: h.margin = -0.1f; break;
        case 8:
            h.rect[0] = 10;
            h.rect[2] = 5;
            h.rect[3] = 5;
            break;
        case 9:
            h.rect[0] = nan;
            h.rect[2] = 5;
            h.rect[3] = 5;
            break;
        case 10: h.a = 0; break;
        case 11: h.found = 1.5f; break;
        case 12: h.found = nan; break;
        }
        CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &h, &o1, m1.data(), nullptr) == SHARP_E_ARG,
              "hostile cue %d accepted", k);
    }
    CHECK(sharp_subject_dfx_rgb(nullptr, W, H, st, box, nullptr, &cue, &o1, nullptr, nullptr) == SHARP_E_ARG,
          "NULL rgb");
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, nullptr, nullptr, &cue, &o1, nullptr, nullptr) == SHARP_E_ARG,
          "NULL box");
    CHECK(sharp_subject_dfx_rgb(img.data(), W, H, st, box, nullptr, &cue, nullptr, nullptr, nullptr) == SHARP_E_ARG,
          "NULL out");

    if (fails) {
        printf("%d failure(s)\n", fails);
        return 1;
    }
    printf("defocus_cue_test OK\n");
    return 0;
}
