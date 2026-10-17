/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Unit tests for the Subject Measure kernels (include/sharp/submeasure.h). The bit-for-bit comparison with the numpy
 * reference (Magpie's field/focus_abs.py) lives in Magpie; here: the cell grid against a naive count, the cut
 * invariance (the same image embedded in a larger one gives the same numbers), the capacity contract, the steepness
 * and blur values on a synthetic step-edge image, thread determinism and hostile arguments. */
#include "sharp/submeasure.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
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

/* Gaussian taps as focus_abs._gkernel: radius max(1, ceil(3 sigma)), normalised */
static void gkernel(double s, std::vector<double> &k, int &r)
{
    r = (int)std::ceil(3 * s);
    if (r < 1) r = 1;
    k.resize(2 * r + 1);
    double sum = 0;
    for (int i = -r; i <= r; i++) {
        k[i + r] = std::exp(-0.5 * (i / s) * (i / s));
        sum += k[i + r];
    }
    for (auto &v : k) v /= sum;
}

/* a W x H image of vertical stripes (period 40 px, 30 and 210 grey) and horizontal bars, blurred by a Gaussian of
 * sigma sg, plus a deterministic ripple; (ox, oy) shifts the pattern so an embedded copy matches */
static void make_image(std::vector<float> &img, int W, int H, int ox, int oy, double sg)
{
    std::vector<double> k;
    int r;
    gkernel(sg, k, r);
    std::vector<double> a((size_t)W * H), t((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int px = x - ox, py = y - oy;
            double v = ((px / 20 + py / 70) % 2 == 0) ? 30.0 : 210.0;
            v += 3.0 * std::sin(0.37 * px) * std::cos(0.23 * py);
            a[(size_t)y * W + x] = v;
        }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double s = 0;
            for (int i = -r; i <= r; i++) {
                int c = x + i;
                c = c < 0 ? 0 : (c >= W ? W - 1 : c);
                s += k[i + r] * a[(size_t)y * W + c];
            }
            t[(size_t)y * W + x] = s;
        }
    img.resize((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double s = 0;
            for (int i = -r; i <= r; i++) {
                int c = y + i;
                c = c < 0 ? 0 : (c >= H ? H - 1 : c);
                s += k[i + r] * t[(size_t)c * W + x];
            }
            img[(size_t)y * W + x] = (float)s;
        }
}

struct Tiles {
    std::vector<int32_t> x, y;
    std::vector<double> v;
    int rc = 0;
};

static Tiles tiles_of(const std::vector<float> &img, int W, int H, const int32_t box[4], const uint8_t *sel)
{
    std::vector<double> k;
    int r;
    gkernel(1.5, k, r);
    Tiles o;
    o.x.resize(4096);
    o.y.resize(4096);
    o.v.resize(4096);
    int32_t n = 0;
    o.rc = sharp_sm_tile_values(img.data(), H, W, W, box, sel, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 4096,
                                o.x.data(), o.y.data(), o.v.data(), &n);
    o.x.resize(n);
    o.y.resize(n);
    o.v.resize(n);
    return o;
}

static bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

int main()
{
    /* 1. the cell grid against a naive count, ragged sizes */
    {
        const int cases[][4] = {{97, 61, 13, 7}, {300, 200, 25, 17}, {64, 64, 64, 64}, {10, 400, 3, 40}, {1, 1, 1, 1}};
        for (auto &c : cases) {
            const int w = c[0], h = c[1], gw = c[2], gh = c[3];
            std::vector<uint8_t> m((size_t)w * h), out((size_t)gw * gh), ref((size_t)gw * gh);
            uint32_t s = 12345;
            for (auto &v : m) {
                s = s * 1664525u + 1013904223u;
                v = (s >> 20) % 3 == 0 ? 1 : 0;
            }
            CHECK(sharp_sm_mask_cells(m.data(), h, w, gw, gh, out.data()) == IC_OK, "mask_cells rc");
            for (int i = 0; i < gh; i++)
                for (int j = 0; j < gw; j++) {
                    long set = 0, area = 0;
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++)
                            if ((long)y * gh / h == i && (long)x * gw / w == j) {
                                area++;
                                set += m[(size_t)y * w + x] != 0;
                            }
                    ref[(size_t)i * gw + j] = (2 * set >= area) ? 1 : 0;
                }
            CHECK(out == ref, "mask_cells %dx%d to %dx%d differs from the naive count", w, h, gw, gh);
        }
        uint8_t m1[4] = {1, 0, 0, 0}, o1[16];
        CHECK(sharp_sm_mask_cells(m1, 2, 2, 3, 3, o1) == IC_E_ARG, "more cells than pixels is refused");
    }

    /* 2. tile values: found, finite, a sharper image reads steeper, a selection removes tiles */
    const int W = 420, H = 380;
    std::vector<float> img, soft;
    make_image(img, W, H, 0, 0, 1.0);
    make_image(soft, W, H, 0, 0, 2.5);
    const int32_t box[4] = {40, 40, 380, 340};
    Tiles ts = tiles_of(img, W, H, box, nullptr), tf = tiles_of(soft, W, H, box, nullptr);
    CHECK(ts.rc == IC_OK && !ts.v.empty(), "tile_values finds tiles (rc %d, n %zu)", ts.rc, ts.v.size());
    for (size_t i = 0; i < ts.v.size(); i++)
        CHECK(std::isfinite(ts.v[i]) && ts.v[i] > 0, "tile value %zu is finite and positive", i);
    if (!ts.v.empty() && !tf.v.empty())
        CHECK(ts.v[0] > tf.v[0], "a sharper image reads steeper (%g vs %g)", ts.v[0], tf.v[0]);
    std::vector<uint8_t> none((size_t)W * H, 0);
    CHECK(tiles_of(img, W, H, box, none.data()).v.empty(), "an empty selection leaves no tile");

    /* 3. capacity contract */
    {
        std::vector<double> k;
        int r;
        gkernel(1.5, k, r);
        int32_t tx[1], ty[1], n = -1;
        double v[1];
        int rc = sharp_sm_tile_values(img.data(), H, W, W, box, nullptr, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 1, tx,
                                      ty, v, &n);
        if (ts.v.size() > 1)
            CHECK(rc == IC_E_ARG && (size_t)n == ts.v.size(), "small cap: rc %d, n %d (need %zu)", rc, n, ts.v.size());
    }

    /* 4. cut invariance: the image inside a larger one (even offset >= the cut margin) gives the same numbers */
    {
        const int PX = 50, PY = 50, W2 = W + 2 * PX, H2 = H + 2 * PY;
        std::vector<float> big((size_t)W2 * H2, 99.0f);
        for (int y = 0; y < H; y++)
            std::memcpy(&big[(size_t)(y + PY) * W2 + PX], &img[(size_t)y * W], sizeof(float) * W);
        const int32_t b2[4] = {box[0] + PX, box[1] + PY, box[2] + PX, box[3] + PY};
        Tiles tb = tiles_of(big, W2, H2, b2, nullptr);
        CHECK(tb.v.size() == ts.v.size(), "cut invariance: tile count %zu vs %zu", tb.v.size(), ts.v.size());
        for (size_t i = 0; i < tb.v.size() && i < ts.v.size(); i++)
            CHECK(tb.x[i] == ts.x[i] + PX && tb.y[i] == ts.y[i] + PY && same_bits(tb.v[i], ts.v[i]),
                  "cut invariance: tile %zu differs", i);
    }

    /* 5. outline points: step edges of a known blur give a blur sigma near it; take frees; repeatable */
    {
        std::vector<float> o1;
        make_image(o1, W, H, 0, 0, 1.2); /* blur sigma 1.2 px */
        std::vector<double> kf, kc, kj;
        int rf, rc_, rj;
        gkernel(2.0, kf, rf);
        gkernel(4.0, kc, rc_);
        gkernel(3.0, kj, rj);
        auto run = [&](std::vector<int64_t> &ey, std::vector<uint8_t> &keep, std::vector<double> &sb) {
            sharp_sm_points *p = nullptr;
            int64_t n = 0;
            int rc = sharp_sm_outline_points(o1.data(), H, W, W, box, 1.0, kf.data(), rf, kc.data(), rc_, kj.data(), rj,
                                             2.0, 4.0, 50.0, 2.1, 30, 32, &p, &n);
            CHECK(rc == IC_OK, "outline_points rc %d", rc);
            if (rc != IC_OK || !p || n <= 0) {
                CHECK(false, "outline_points returned no points (n %lld)", (long long)n);
                sharp_sm_points_free(p);
                return 0;
            }
            std::vector<int64_t> ex((size_t)n);
            std::vector<double> nx((size_t)n), ny((size_t)n), w((size_t)n);
            ey.resize((size_t)n);
            sb.resize((size_t)n);
            keep.resize((size_t)n);
            CHECK(sharp_sm_points_take(p, ey.data(), ex.data(), nx.data(), ny.data(), sb.data(), w.data(),
                                       keep.data()) == IC_OK,
                  "points_take rc");
            return (int)n;
        };
        std::vector<int64_t> ey1, ey2;
        std::vector<uint8_t> k1, k2;
        std::vector<double> sb1, sb2;
        const int n1 = run(ey1, k1, sb1), n2 = run(ey2, k2, sb2);
        CHECK(n1 == n2 && n1 > 0, "outline_points is repeatable (%d, %d)", n1, n2);
        CHECK(sb1 == sb2 && ey1 == ey2, "outline_points repeats bit for bit");
        int used = 0;
        double sum = 0;
        for (int i = 0; i < n1; i++)
            if (k1[i]) {
                used++;
                sum += sb1[i];
            }
        CHECK(used > 20, "kept edge points %d", used);
        if (used) {
            const double mean = sum / used;
            CHECK(mean > 0.8 && mean < 1.8, "mean blur sigma %.3f for a 1.2 px edge", mean);
        }
        /* fewer candidate points than min_n, and a non-finite noise sigma: no points, rc OK */
        sharp_sm_points *p = nullptr;
        int64_t n = 5;
        CHECK(sharp_sm_outline_points(o1.data(), H, W, W, box, NAN, kf.data(), rf, kc.data(), rc_, kj.data(), rj, 2.0,
                                      4.0, 50.0, 2.1, 30, 32, &p, &n) == IC_OK &&
                  p == nullptr && n == 0,
              "a NaN noise sigma gives no points");
        CHECK(sharp_sm_outline_points(o1.data(), H, W, W, box, 1.0, kf.data(), rf, kc.data(), rc_, kj.data(), rj, 2.0,
                                      4.0, 50.0, 2.1, 1000000, 32, &p, &n) == IC_OK &&
                  p == nullptr && n == 0,
              "too few candidate points gives no points");
    }

    /* 6. threads: the same call from four threads gives the same numbers (the library keeps no state) */
    {
        std::vector<Tiles> res(4);
        std::vector<std::thread> th;
        for (int i = 0; i < 4; i++)
            th.emplace_back([&, i] {
                for (int rep = 0; rep < 3; rep++) res[i] = tiles_of(img, W, H, box, nullptr);
            });
        for (auto &t : th) t.join();
        for (int i = 1; i < 4; i++) {
            bool same = res[i].v.size() == res[0].v.size();
            for (size_t j = 0; same && j < res[0].v.size(); j++) same = same_bits(res[i].v[j], res[0].v[j]);
            CHECK(same, "thread %d differs from thread 0", i);
        }
    }

    /* 7. hostile arguments */
    {
        std::vector<double> k;
        int r;
        gkernel(1.5, k, r);
        int32_t tx[8], ty[8], n = 0;
        double v[8];
        const int32_t bad[4] = {40, 40, 40, 340};  /* empty */
        const int32_t out[4] = {40, 40, 4000, 340}; /* outside */
        CHECK(sharp_sm_tile_values(nullptr, H, W, W, box, nullptr, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 8, tx, ty,
                                   v, &n) == IC_E_ARG,
              "null image");
        CHECK(sharp_sm_tile_values(img.data(), H, W, W, bad, nullptr, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 8, tx,
                                   ty, v, &n) == IC_E_ARG,
              "empty box");
        CHECK(sharp_sm_tile_values(img.data(), H, W, W, out, nullptr, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 8, tx,
                                   ty, v, &n) == IC_E_ARG,
              "box outside");
        CHECK(sharp_sm_tile_values(img.data(), H, W, W - 1, box, nullptr, W, k.data(), r, 160, 40, 40, 0.7, 7, 32, 8,
                                   tx, ty, v, &n) == IC_E_ARG,
              "stride below width");
        sharp_sm_points *p = nullptr;
        int64_t pn = 0;
        CHECK(sharp_sm_outline_points(img.data(), H, W, W, box, 1.0, nullptr, 1, k.data(), r, k.data(), r, 2.0, 4.0,
                                      50.0, 2.1, 30, 32, &p, &pn) == IC_E_ARG,
              "null taps");
        CHECK(sharp_sm_points_take(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == IC_E_ARG,
              "take of NULL");
        sharp_sm_points_free(nullptr);
        CHECK(sharp_sm_mask_cells(nullptr, 4, 4, 2, 2, nullptr) == IC_E_ARG, "null mask");
    }

    if (fails == 0) {
        printf("submeasure_test: PASS (all checks passed)\n");
        return 0;
    }
    printf("submeasure_test: FAIL (%d failures)\n", fails);
    return 1;
}
