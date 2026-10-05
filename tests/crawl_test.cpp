/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the Crawl Tracker step (src/crawl.cpp: sharp_crawl_at): a coloured ellipse on a textured background
 * is crawled from an offset candidate box, with and without a prior mask, and the crawled box lands on the
 * ellipse; a candidate box on plain background separates nothing or stays small; hostile arguments (NaN or
 * infinite boxes, tiny or inverted boxes, boxes outside the frame, bad grow / dilate / max_side, bad strides,
 * NULL pointers) return an error or a clean result and never read out of bounds.
 * Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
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

static uint32_t rng = 11u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

static float iou(const float *a, const float *b)
{
    float ix = std::fmax(0.f, std::fmin(a[2], b[2]) - std::fmax(a[0], b[0]));
    float iy = std::fmax(0.f, std::fmin(a[3], b[3]) - std::fmax(a[1], b[1]));
    float u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
    return u > 0 ? ix * iy / u : 0.f;
}

int main()
{
    const int W = 480, H = 320;
    /* green-grey textured background, a red-brown ellipse centred at (260, 150), semi-axes 60 x 40 */
    const float ex = 260, ey = 150, ea = 60, eb = 40;
    std::vector<uint8_t> img((size_t)W * H * 3);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint8_t *p = &img[((size_t)y * W + x) * 3];
            float dx = (x - ex) / ea, dy = (y - ey) / eb;
            int n = (int)(urand() % 17) - 8;
            if (dx * dx + dy * dy <= 1.f) {
                p[0] = (uint8_t)(170 + n);
                p[1] = (uint8_t)(70 + n);
                p[2] = (uint8_t)(40 + n);
            } else {
                int t = (int)(20 * std::sin(0.05 * x) * std::cos(0.07 * y));
                p[0] = (uint8_t)(90 + t + n);
                p[1] = (uint8_t)(130 + t + n);
                p[2] = (uint8_t)(100 + t + n);
            }
        }
    const float truth[4] = {ex - ea, ey - eb, ex + ea, ey + eb};
    sharp_crawl_res r;
    std::vector<uint8_t> mask(64 * 64);

    /* found from an offset box, ellipse prior */
    const float off[4] = {truth[0] + 18, truth[1] - 12, truth[2] + 18, truth[3] - 12};
    int rc = sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 320, &r, mask.data(),
                            64, 64);
    CHECK(rc == SHARP_OK, "offset crawl rc %d", rc);
    CHECK(r.conf > 0, "offset crawl conf %g", r.conf);
    CHECK(iou(r.box, truth) >= 0.7f, "offset crawl box (%g %g %g %g) IoU %g", r.box[0], r.box[1], r.box[2], r.box[3],
          iou(r.box, truth));
    CHECK(r.rgb[0] > r.rgb[1] + 50, "mask colour (%g %g %g) is not the ellipse's", r.rgb[0], r.rgb[1], r.rgb[2]);
    int on = 0;
    for (uint8_t v : mask) on += v != 0;
    CHECK(on > 64 * 64 / 2, "mask cells on %d of %d", on, 64 * 64);

    /* with the crawled mask as the next prior: still on the ellipse */
    const float off2[4] = {truth[0] - 10, truth[1] + 8, truth[2] - 10, truth[3] + 8};
    sharp_crawl_res r2;
    rc = sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, mask.data(), 64, 64, off2, 0.5f, 0.15f, 320, &r2, nullptr,
                        0, 0);
    CHECK(rc == SHARP_OK && r2.conf > 0 && iou(r2.box, truth) >= 0.7f, "prior crawl rc %d conf %g IoU %g", rc, r2.conf,
          iou(r2.box, truth));

    /* plain background: nothing, or nothing that looks like the ellipse */
    const float bg[4] = {20, 200, 100, 280};
    rc = sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, bg, 0.5f, 0.15f, 320, &r, nullptr, 0, 0);
    CHECK(rc == SHARP_OK || rc < 0, "background crawl rc %d", rc);
    if (rc == SHARP_OK && r.conf > 0)
        CHECK(iou(r.box, truth) < 0.1f, "background crawl reached the ellipse, IoU %g", iou(r.box, truth));

    /* hostile arguments */
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float bad[][4] = {{nan, 0, 10, 10},
                            {0, 0, inf, 10},
                            {-inf, -inf, inf, inf},
                            {10, 10, 11, 11},
                            {50, 50, 40, 60},
                            {1e9f, 1e9f, 1e9f + 100, 1e9f + 100},
                            {-500, -500, -300, -300},
                            {-1e30f, -1e30f, 1e30f, 1e30f},
                            {W - 3.f, H - 3.f, W + 50.f, H + 50.f}};
    for (const auto &b : bad) {
        rc = sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, b, 0.5f, 0.15f, 320, &r, mask.data(), 64,
                            64);
        CHECK(rc == SHARP_OK || rc < 0, "box (%g %g %g %g) rc %d", b[0], b[1], b[2], b[3], rc);
        if (rc == SHARP_OK && r.conf > 0)
            CHECK(r.box[0] >= 0 && r.box[1] >= 0 && r.box[2] <= W && r.box[3] <= H, "box outside the frame");
    }
    const float gs[] = {-1.f, 9.f, nan}, ds[] = {-0.1f, 3.f, nan};
    for (float g : gs)
        CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, g, 0.15f, 320, &r, nullptr, 0, 0) <
                  0,
              "grow %g accepted", g);
    for (float d : ds)
        CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, d, 320, &r, nullptr, 0, 0) <
                  0,
              "dilate %g accepted", d);
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 8, &r, nullptr, 0, 0) < 0,
          "max_side 8 accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 5000, &r, nullptr, 0, 0) <
              0,
          "max_side 5000 accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 2, nullptr, 0, 0, off, 0.5f, 0.15f, 320, &r, nullptr, 0, 0) <
              0,
          "short stride accepted");
    CHECK(sharp_crawl_at(nullptr, W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 320, &r, nullptr, 0, 0) < 0,
          "NULL image accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, nullptr, 0.5f, 0.15f, 320, &r, nullptr, 0,
                         0) < 0,
          "NULL box accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 320, nullptr, nullptr, 0,
                         0) < 0,
          "NULL result accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, mask.data(), 0, 64, off, 0.5f, 0.15f, 320, &r, nullptr, 0,
                         0) < 0,
          "prior width 0 accepted");
    CHECK(sharp_crawl_at(img.data(), W, H, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 320, &r, mask.data(), 64,
                         0) < 0,
          "mask height 0 accepted");
    /* a tiny image */
    rc = sharp_crawl_at(img.data(), 4, 4, (ptrdiff_t)W * 3, nullptr, 0, 0, off, 0.5f, 0.15f, 320, &r, nullptr, 0, 0);
    CHECK(rc == SHARP_OK || rc < 0, "tiny image rc %d", rc);

    printf("%s (%d failures)\n", fails ? "FAIL" : "OK", fails);
    return fails ? 1 : 0;
}
