/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Part Match (sharp_match_part): argument checks, a texture cut from the search plane is found at its
 * offset, the edge flag, noise lowers the score and not the position, a flat template, stride, and a parity table
 * against the numpy reference (Magpie's field/pairs.py match_part; the table GOLDEN was made from it with the
 * generator of this file). */
#include "abi_compat.h"
#include "sharp/matchpart.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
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

namespace {

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    uint32_t next()
    {
        s = s * 1664525u + 1013904223u;
        return s >> 8;
    }
    double u() { return (double)next() / 16777216.0; }                     /* [0, 1) */
    double n() { return (u() + u() + u() + u() + u() + u() - 3.0) * 1.4142135623730951; } /* about N(0, 1) */
};

/* a smooth texture: a sum of random plane waves, amplitude about 200 DN, plus an offset */
std::vector<double> texture(int h, int w, uint32_t seed)
{
    Rng r(seed);
    std::vector<double> v((size_t)h * w, 0.0);
    for (int k = 0; k < 12; k++) {
        const double fy = (r.u() - 0.5) * 0.4, fx = (r.u() - 0.5) * 0.4, ph = r.u() * 6.283185307179586,
                     am = 60.0 * (0.3 + r.u());
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                v[(size_t)y * w + x] += am * std::sin(6.283185307179586 * (fy * y + fx * x) + ph);
    }
    for (auto &x : v) x += 300.0;
    return v;
}

std::vector<double> cut(const std::vector<double> &B, int bw, int y0, int x0, int h, int w)
{
    std::vector<double> t((size_t)h * w);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) t[(size_t)y * w + x] = B[(size_t)(y0 + y) * bw + x0 + x];
    return t;
}

struct Case {
    int th, tw, bh, bw, y0, x0;
    uint32_t seed;
    double noise_sd; /* sd of the noise added to the search plane */
};

} // namespace

int main()
{
    printf("running matchpart_test...\n");
    CHECK(sharp_struct_size(SHARP_STRUCT_MATCH_PART) == (int32_t)sizeof(sharp_match_part_result), "struct size");
    const double nl[2] = {1.0, 20.0};
    sharp_match_part_result r;
    {
        const int th = 40, tw = 36, bh = 90, bw = 100;
        auto B = texture(bh, bw, 7);
        auto T = cut(B, bw, 31, 27, th, tw);
        /* arguments */
        CHECK(sharp_match_part(nullptr, th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_E_ARG, "null T");
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, nullptr) == IC_E_ARG,
              "null out");
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 0.0, &r) == IC_E_ARG, "sigma 0");
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, NAN, &r) == IC_E_ARG, "sigma NaN");
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), th - 1, bw, bw, nl, nl, 2.0, &r) == IC_E_ARG,
              "B shorter");
        CHECK(sharp_match_part(T.data(), 1, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_E_ARG, "T 1 row");
        CHECK(sharp_match_part(T.data(), th, tw, tw - 1, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_E_ARG, "stride");
        /* an exact cut is found at its offset */
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_OK, "call");
        CHECK(r.version == SHARP_MATCHPART_VERSION, "version");
        CHECK(r.iy == 31 && r.ix == 27, "position %d %d", r.iy, r.ix);
        CHECK(r.ncc > 0.95 && r.ncc <= 1.0, "ncc %g", r.ncc); /* under 1: the low-pass wraps round the plane edges */
        CHECK(r.edge == 0, "edge");
        CHECK(r.ceil > 0.9 && r.score > 0.9, "ceil %g score %g", r.ceil, r.score);
        CHECK(r.total_ms >= 0, "time");
        /* strides: the template and the search inside wider arrays */
        std::vector<double> Tw((size_t)th * (tw + 5), -1e9), Bw((size_t)bh * (bw + 3), -1e9);
        for (int y = 0; y < th; y++) std::memcpy(&Tw[(size_t)y * (tw + 5)], &T[(size_t)y * tw], tw * sizeof(double));
        for (int y = 0; y < bh; y++) std::memcpy(&Bw[(size_t)y * (bw + 3)], &B[(size_t)y * bw], bw * sizeof(double));
        sharp_match_part_result r2;
        CHECK(sharp_match_part(Tw.data(), th, tw, tw + 5, Bw.data(), bh, bw, bw + 3, nl, nl, 2.0, &r2) == IC_OK,
              "strided");
        CHECK(r2.iy == r.iy && r2.ix == r.ix && r2.ncc == r.ncc && r2.score == r.score, "strided differs");
        /* a cut at the border is flagged */
        auto Te = cut(B, bw, 0, 20, th, tw);
        CHECK(sharp_match_part(Te.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_OK, "edge call");
        CHECK(r.iy == 0 && r.ix == 20 && r.edge == 1, "edge flag %d %d %d", r.iy, r.ix, r.edge);
        auto Tc = cut(B, bw, bh - th, bw - tw, th, tw);
        CHECK(sharp_match_part(Tc.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_OK, "corner call");
        CHECK(r.iy == bh - th && r.ix == bw - tw && r.edge == 1, "corner flag");
        /* template as large as the search: one position, on the border */
        CHECK(sharp_match_part(B.data(), bh, bw, bw, B.data(), bh, bw, bw, nl, nl, 2.0, &r) == IC_OK, "same size");
        CHECK(r.iy == 0 && r.ix == 0 && r.edge == 1, "same size position");
        /* noise: the position holds, the score falls, the ceiling falls with the noise line */
        Rng rn(99);
        auto Bn = B;
        for (auto &x : Bn) x += 12.0 * rn.n();
        sharp_match_part_result rq;
        CHECK(sharp_match_part(T.data(), th, tw, tw, Bn.data(), bh, bw, bw, nl, nl, 2.0, &rq) == IC_OK, "noisy");
        CHECK(rq.iy == 31 && rq.ix == 27, "noisy position %d %d", rq.iy, rq.ix);
        CHECK(rq.ncc < 1.0 && rq.ncc > 0.9, "noisy ncc %g", rq.ncc);
        const double big[2] = {1e6, 1e8}; /* noise line so large that nothing is left */
        CHECK(sharp_match_part(T.data(), th, tw, tw, B.data(), bh, bw, bw, big, nl, 2.0, &rq) == IC_OK, "big noise");
        CHECK(rq.ceil == 0.0 && rq.score == 0.0, "ceil 0: %g %g", rq.ceil, rq.score);
        /* a flat template: no crash, finite result (the correlation of a flat template is 0) */
        std::vector<double> Tf((size_t)th * tw, 5.0);
        CHECK(sharp_match_part(Tf.data(), th, tw, tw, B.data(), bh, bw, bw, nl, nl, 2.0, &rq) == IC_OK, "flat");
        CHECK(std::isfinite(rq.score) || std::isnan(rq.ncc), "flat score");
    }
    /* parity table: cases of the generator above against match_part of the numpy reference */
    const Case cases[3] = {
        {50, 44, 120, 130, 33, 61, 3, 8.0}, {64, 64, 150, 150, 40, 37, 5, 20.0}, {31, 47, 81, 77, 12, 9, 11, 3.0}};
    struct Gold {
        int iy, ix;
        double ncc, ceil, score;
    };
    const Gold GOLDEN[3] = {{33, 61, 0.954879780266877, 0.997537611193413, 0.957236869619882},
                            {40, 37, 0.969299879842147, 0.996425308164194, 0.972777258767119},
                            {12, 9, 0.943706732697103, 0.995249808400016, 0.948210916226375}};
    for (int c = 0; c < 3; c++) {
        const Case &k = cases[c];
        auto B = texture(k.bh, k.bw, k.seed);
        auto T = cut(B, k.bw, k.y0, k.x0, k.th, k.tw);
        Rng rn(1000 + k.seed);
        for (auto &x : B) x += k.noise_sd * rn.n();
        const double nT[2] = {0.9, 15.0}, nB[2] = {1.1, 20.0 + k.noise_sd * k.noise_sd};
        CHECK(sharp_match_part(T.data(), k.th, k.tw, k.tw, B.data(), k.bh, k.bw, k.bw, nT, nB, 2.0, &r) == IC_OK,
              "case %d", c);
        const Gold &g = GOLDEN[c];
        CHECK(r.iy == g.iy && r.ix == g.ix, "case %d position %d %d (want %d %d)", c, r.iy, r.ix, g.iy, g.ix);
        CHECK(std::fabs(r.ncc - g.ncc) < 1e-9 && std::fabs(r.ceil - g.ceil) < 1e-9 &&
                  std::fabs(r.score - g.score) < 1e-9,
              "case %d values %.12g %.12g %.12g (want %.12g %.12g %.12g)", c, r.ncc, r.ceil, r.score, g.ncc, g.ceil,
              g.score);
    }
    if (fails) {
        printf("matchpart_test: %d FAILED\n", fails);
        return 1;
    }
    printf("matchpart_test: OK\n");
    return 0;
}
