/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the burst tracker's template search (src/track.cpp: sharp_track_peaks, sharp_track_match):
 * a template cut from a textured image is found where it was cut, at scale 1 and at a changed scale, with
 * and without weights; hostile arguments (NaN, infinite or huge centres and radii, bad scales, a template
 * larger than the image, flat images) return an error or a clean result and never read out of bounds.
 * Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

static uint32_t rng = 7u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

/* smooth random texture: sum of a few random sinusoids plus a little noise, 0..255 */
static std::vector<uint8_t> texture(int w, int h)
{
    std::vector<uint8_t> im((size_t)w * h);
    double fx[6], fy[6], ph[6];
    for (int i = 0; i < 6; i++) {
        fx[i] = 0.02 + (urand() % 1000) * 1e-4;
        fy[i] = 0.02 + (urand() % 1000) * 1e-4;
        ph[i] = (urand() % 628) * 0.01;
    }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = 0;
            for (int i = 0; i < 6; i++) v += std::sin(fx[i] * x + fy[i] * y + ph[i]) * std::cos(fy[i] * x - fx[i] * y);
            v = 128 + 20 * v + (int)(urand() % 9) - 4;
            im[(size_t)y * w + x] = (uint8_t)std::fmin(255.0, std::fmax(0.0, v));
        }
    return im;
}

int main()
{
    const int W = 320, H = 200, TW = 40, TH = 30, TX = 170, TY = 90;
    std::vector<uint8_t> img = texture(W, H);
    std::vector<uint8_t> tpl((size_t)TW * TH), wgt((size_t)TW * TH, 255);
    for (int y = 0; y < TH; y++)
        for (int x = 0; x < TW; x++) tpl[(size_t)y * TW + x] = img[(size_t)(TY + y) * W + TX + x];
    const float cx = TX + TW / 2.f, cy = TY + TH / 2.f;
    const float s1[1] = {1.f}, s3[3] = {1.f, 0.94f, 1.06f};
    float pk[4 * 6], o8[8];

    /* found where it was cut: from an offset prediction, weighted and unweighted, one and three scales */
    for (int wv = 0; wv < 2; wv++) {
        const uint8_t *wp = wv ? wgt.data() : nullptr;
        int n =
            t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wp, TW, cx + 9, cy - 7, 20, 20, s3, 3, 6, pk);
        CHECK(n >= 1, "peaks n %d (weights %d)", n, wv);
        if (n >= 1) {
            CHECK(std::fabs(pk[0] - cx) <= 0.5f && std::fabs(pk[1] - cy) <= 0.5f && pk[2] == 1.f && pk[3] > 0.999f,
                  "best peak (%g, %g) scale %g score %g, want (%g, %g) 1 1", pk[0], pk[1], pk[2], pk[3], cx, cy);
            for (int j = 1; j < n; j++) CHECK(pk[4 * j + 3] <= pk[4 * (j - 1) + 3], "peaks not best first at %d", j);
        }
        int rc = t_track_match(img.data(), W, H, W, tpl.data(), TW, TH, TW, wp, TW, cx, cy, 10, 10, s1, 1, o8);
        CHECK(rc == IC_OK && std::fabs(o8[0] - cx) <= 0.5f && std::fabs(o8[1] - cy) <= 0.5f && o8[3] > 0.999f,
              "match rc %d (%g, %g) score %g", rc, o8[0], o8[1], o8[3]);
        CHECK(rc != IC_OK || o8[4] < o8[3], "match second %g not below best %g", o8[4], o8[3]);
    }
    /* the thread count changes nothing: the same peaks for 1, 2, 4 and 8 threads as for the default */
    {
        ic_image ia = t_grey_u8(img.data(), W, H, W), it = t_grey_u8(tpl.data(), TW, TH, TW),
                 iw = t_grey_u8(wgt.data(), TW, TH, TW);
        float ref[4 * 6];
        int32_t nref = 0;
        CHECK(sharp_track_peaks(&ia, &it, &iw, cx + 9, cy - 7, 20, 20, s3, 3, 6, ref, &nref) == IC_OK && nref >= 1,
              "track peaks reference");
        for (int th : {1, 2, 4, 8}) {
            float q[4 * 6];
            int32_t nq = 0;
            CHECK(sharp_track_peaks_mt(&ia, &it, &iw, cx + 9, cy - 7, 20, 20, s3, 3, 6, th, q, &nq) == IC_OK &&
                      nq == nref && std::memcmp(q, ref, sizeof(float) * 4 * (size_t)nq) == 0,
                  "track peaks with %d threads differ", th);
        }
    }
    /* a window at the image edge, and a prediction far outside it: clipped, no out-of-bounds read */
    int n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, 0, 0, 30, 30, s3, 3, 6, pk);
    CHECK(n >= 1 || n == IC_E_SMALL, "corner window: %d", n);
    n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, -5000, 9000, 30, 30, s3, 3, 6, pk);
    CHECK(n == IC_E_SMALL, "window outside the image: %d, want IC_E_SMALL", n);

    /* hostile arguments: an error, never undefined behaviour */
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const float bad[] = {nan, inf, -inf, 1e30f, -1e30f};
    for (float b : bad) {
        n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, b, cy, 10, 10, s1, 1, 6, pk);
        CHECK(n < 0, "cx %g: %d, want an error", b, n);
        n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, b, 10, 10, s1, 1, 6, pk);
        CHECK(n < 0, "cy %g: %d, want an error", b, n);
        n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, b, 10, s1, 1, 6, pk);
        CHECK(n < 0 || b == 1e30f, "rx %g: %d", b, n);
        n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, b, s1, 1, 6, pk);
        CHECK(n < 0 || b == 1e30f, "ry %g: %d", b, n);
        const float sb[2] = {1.f, b};
        n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, 10, sb, 2, 6, pk);
        CHECK(b == 1e30f ? n >= 1 : n < 0, "scale %g: %d", b, n);     /* too big a scale is skipped */
    }
    /* a huge radius is a whole-image search, not an overflow */
    n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 1e30f, 1e30f, s1, 1, 6, pk);
    CHECK(n >= 1 && std::fabs(pk[0] - cx) <= 0.5f && std::fabs(pk[1] - cy) <= 0.5f, "huge radius: %d (%g, %g)", n,
          pk[0], pk[1]);
    const float zero[1] = {0.f}, neg[1] = {-1.f};
    CHECK(t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, 10, zero, 1, 6, pk) <
              0,
          "scale 0 accepted");
    CHECK(t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, 10, neg, 1, 6, pk) < 0,
          "scale -1 accepted");
    /* a template larger than the image at every scale: nothing to search */
    std::vector<uint8_t> big((size_t)(W + 8) * (H + 8), 100);
    n = t_track_peaks(img.data(), W, H, W, big.data(), W + 8, H + 8, W + 8, nullptr, 0, cx, cy, 10, 10, s1, 1, 6, pk);
    CHECK(n == IC_E_SMALL, "template larger than the image: %d", n);
    /* flat image, flat template: no correlation defined, no peaks, no NaN */
    std::vector<uint8_t> flat((size_t)W * H, 77), ftpl((size_t)TW * TH, 77);
    n = t_track_peaks(flat.data(), W, H, W, tpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, 10, s1, 1, 6, pk);
    CHECK(n == IC_E_SMALL || (n >= 1 && std::isfinite(pk[3])), "flat image: %d", n);
    n = t_track_peaks(img.data(), W, H, W, ftpl.data(), TW, TH, TW, wgt.data(), TW, cx, cy, 10, 10, s1, 1, 6, pk);
    CHECK(n == IC_E_SMALL || (n >= 1 && std::isfinite(pk[3])), "flat template: %d", n);
    /* all-zero weights: no footprint */
    std::vector<uint8_t> w0((size_t)TW * TH, 0);
    n = t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, w0.data(), TW, cx, cy, 10, 10, s1, 1, 6, pk);
    CHECK(n == IC_E_SMALL, "zero weights: %d", n);
    /* argument checks */
    CHECK(t_track_peaks(nullptr, W, H, W, tpl.data(), TW, TH, TW, nullptr, 0, cx, cy, 10, 10, s1, 1, 6, pk) == IC_E_ARG,
          "null image");
    CHECK(t_track_peaks(img.data(), W, H, W, tpl.data(), TW, TH, TW, nullptr, 0, cx, cy, 10, 10, s1, 1, 0, pk) ==
              IC_E_ARG,
          "k 0");
    CHECK(t_track_peaks(img.data(), W, H, W - 1, tpl.data(), TW, TH, TW, nullptr, 0, cx, cy, 10, 10, s1, 1, 6, pk) ==
              IC_E_ARG,
          "stride < w");
    CHECK(t_track_match(img.data(), W, H, W, tpl.data(), TW, TH, TW, nullptr, 0, cx, cy, 10, 10, s1, 1, nullptr) ==
              IC_E_ARG,
          "null out8");
    /* the smallest sizes the checks allow */
    std::vector<uint8_t> small = texture(8, 8);
    n = t_track_peaks(small.data(), 8, 8, 8, small.data(), 4, 4, 8, nullptr, 0, 2, 2, 8, 8, s3, 3, 6, pk);
    CHECK(n >= 1 || n == IC_E_SMALL, "8x8 image, 4x4 template: %d", n);

    if (fails) {
        printf("track_test: %d failures\n", fails);
        return 1;
    }
    printf("track_test: ok\n");
    return 0;
}
