/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Green Detail heat (sharp_raw_mosaic_heat_green): the scalars equal the scored reading bit for bit (the
 * scored code runs with a trace), gd_z recomputed from the summed counted tiles equals the scored one (relative 1e-12),
 * the counted flags follow the clean px, clipping empties tiles, truncation, a count-only call, the grid geometry,
 * strided windows, argument errors, the missing model and the struct id. */
#include "abi_compat.h"
#include "sharp/heatgreen.h"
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

const double kBlack = 2048.0, kWhite = 16383.0;
const double kBlackV[4] = {kBlack, kBlack + 1.5, kBlack - 2.0, kBlack + 0.5};
const double kShot = 2.0, kRead = 30.0; /* the noise line var = a m + b (DN^2) */
const double PI = 3.14159265358979323846;

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    uint32_t next()
    {
        s = s * 1664525u + 1013904223u;
        return s >> 8;
    }
    double uni() { return (next() & 0xffff) / 65536.0; }
    double gauss()
    {
        double t = 0;
        for (int i = 0; i < 12; i++) t += uni();
        return t - 6.0;
    }
};

/* A mosaic of a scene of 60 random cosines (frequencies up to 0.3 cycles per sensor px, amplitude falling as 1 / f),
 * each cut by the Gaussian blur of sigma `blur` sensor px, mean `level` DN, contrast 0.5, plus noise of variance
 * a m + b per photosite; the CFA only decides which plane a site belongs to. blur < 0: no scene (noise alone).
 * Samples above `clip` are cut (a saturated stretch: columns right of `clip_x` read `clip_hi`). */
std::vector<uint16_t> make_mosaic(int W, int H, int cfa, double blur, double level, uint32_t seed, double clip_x = 1e9)
{
    std::vector<uint16_t> m((size_t)W * H);
    Rng rng(seed);
    double fx[60], fy[60], ph[60], am[60];
    double tot = 0; /* variance of the unblurred scene: the contrast is fixed, the blur only takes detail away */
    for (int k = 0; k < 60; k++) {
        fx[k] = (rng.uni() - 0.5) * 0.6;
        fy[k] = (rng.uni() - 0.5) * 0.6;
        ph[k] = rng.uni() * 2 * PI;
        const double f = std::max(std::hypot(fx[k], fy[k]), 0.01);
        am[k] = (1.0 / f) * std::exp(-2 * PI * PI * blur * blur * f * f);
        tot += 1.0 / (f * f) / 2;
    }
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != ((cfa >> 1) & 1), dc = (x & 1) != (cfa & 1);
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;
            double s = 0;
            if (blur >= 0)
                for (int k = 0; k < 60; k++) s += am[k] * std::cos(2 * PI * (fx[k] * x + fy[k] * y) + ph[k]);
            const double mean = gain * level * (1.0 + (blur >= 0 ? 0.5 * s / std::sqrt(tot) : 0.0));
            double v = mean + std::sqrt(kShot * std::max(mean, 0.0) + kRead) * rng.gauss();
            if (x >= clip_x) v = 20000.0;
            double d16 = std::round(kBlack + v);
            if (d16 < 0) d16 = 0;
            if (d16 > 65535) d16 = 65535;
            m[(size_t)y * W + x] = (uint16_t)d16;
        }
    }
    return m;
}

bool eq(double x, double y) { return (std::isnan(x) && std::isnan(y)) || x == y; }

} // namespace

int main()
{
    CHECK(sharp_struct_size(SHARP_STRUCT_HEAT_GREEN) == (int32_t)sizeof(sharp_heat_green), "struct size");
    CHECK(SHARP_STRUCT_HEAT_GREEN == 48, "struct id");
    struct Case {
        int W, H, cfa;
        double blur, level;
        uint32_t seed;
        double clip_x;
        int margin;
    };
    const Case cases[] = {{224, 224, 0, 1.0, 3000.0, 11u, 1e9, 8},  {240, 208, 1, 2.0, 2500.0, 12u, 1e9, 8},
                          {256, 256, 2, 0.5, 3500.0, 13u, 1e9, 12}, {300, 240, 3, 3.0, 4000.0, 14u, 1e9, 8},
                          {224, 224, 0, -1.0, 3000.0, 16u, 1e9, 8}, {224, 224, 0, 1.0, 3000.0, 17u, 100.0, 8}};
    for (const Case &c : cases) {
        auto m = make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed, c.clip_x);
        ic_image img = t_cfa_u16(m.data(), c.W, c.H, c.W);
        sharp_raw_green_detail g;
        CHECK(sharp_raw_mosaic_green_detail(&img, c.cfa, kBlackV, kShot, kRead, kWhite, c.margin, &g) == IC_OK,
              "scored call");
        sharp_heat_green h;
        CHECK(sharp_raw_mosaic_heat_green(&img, c.cfa, kBlackV, kShot, kRead, kWhite, c.margin, nullptr, 0, &h) ==
                  IC_OK,
              "count-only call");
        CHECK(h.version == SHARP_HEATGREEN_VERSION && h.tile_px == 16 && h.margin == c.margin, "header");
        CHECK(h.state == g.state && h.tiles == g.tiles && h.tiles_total == g.tiles_total && eq(h.gd_z, g.gd_z) &&
                  eq(h.e_s, g.e_s) && eq(h.var_hp, g.var_hp) && eq(h.ok_share, g.ok_share),
              "scalars differ from the scored reading (blur %.1f)", c.blur);
        CHECK(h.tiles_written == 0, "count-only writes nothing");
        const int ny = ((c.H & ~1) / 2 - 1 - 2 * c.margin) / 16, nx = ((c.W & ~1) / 2 - 1 - 2 * c.margin) / 16;
        CHECK(h.ny == ny && h.nx == nx && h.tiles_total == ny * nx, "grid %d x %d", h.ny, h.nx);
        CHECK(h.origin_x == (1 - (c.cfa & 1)) && h.origin_y == ((c.cfa >> 1) & 1), "origin");
        std::vector<sharp_heat_green_tile> t((size_t)h.tiles_total);
        sharp_heat_green f;
        CHECK(sharp_raw_mosaic_heat_green(&img, c.cfa, kBlackV, kShot, kRead, kWhite, c.margin, t.data(), h.tiles_total,
                                          &f) == IC_OK,
              "full call");
        CHECK(f.tiles_written == h.tiles_total, "written");
        double e = 0, v = 0;
        int counted = 0;
        for (const auto &x : t) {
            CHECK(x.n >= 0 && x.n <= 256 && x.counted == (x.n > 128 ? 1 : 0), "counted flag n %d", x.n);
            if (x.n > 0) CHECK(std::isfinite(x.gd) && x.gd == x.e / x.var, "tile gd");
            else CHECK(std::isnan(x.gd), "empty tile gd");
            if (x.counted) {
                e += x.e;
                v += x.var;
                counted++;
            }
        }
        CHECK(counted == g.tiles, "counted tiles %d vs %d", counted, g.tiles);
        if (g.state == SHARP_GD_OK) {
            const double rel = std::fabs(e / v - g.gd_z) / std::fabs(g.gd_z);
            CHECK(rel <= 1e-12, "gd_z from the tiles %.17g vs scored %.17g (rel %.2g)", e / v, g.gd_z, rel);
        } else CHECK(c.clip_x < 1e8, "state %d", g.state);
        /* a short buffer truncates */
        sharp_heat_green_tile t2[3];
        sharp_heat_green s;
        CHECK(sharp_raw_mosaic_heat_green(&img, c.cfa, kBlackV, kShot, kRead, kWhite, c.margin, t2, 3, &s) == IC_OK,
              "short buffer");
        CHECK(s.tiles_written == 3 && t2[2].e == t[2].e && s.tiles_total == h.tiles_total, "truncation");
        /* a strided window reads the same */
        std::vector<uint16_t> wide((size_t)(c.W + 5) * c.H, 0);
        for (int y = 0; y < c.H; y++) std::memcpy(&wide[(size_t)y * (c.W + 5)], &m[(size_t)y * c.W], (size_t)c.W * 2);
        ic_image simg = t_cfa_u16(wide.data(), c.W, c.H, c.W + 5);
        sharp_heat_green sh;
        CHECK(sharp_raw_mosaic_heat_green(&simg, c.cfa, kBlackV, kShot, kRead, kWhite, c.margin, nullptr, 0, &sh) ==
                  IC_OK,
              "strided");
        CHECK(eq(sh.gd_z, g.gd_z), "strided differs");
    }
    {
        auto m = make_mosaic(224, 224, 0, 1.0, 3000.0, 3u);
        ic_image img = t_cfa_u16(m.data(), 224, 224, 224);
        sharp_heat_green h;
        sharp_heat_green_tile t;
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, kShot, kRead, kWhite, 8, nullptr, 0, nullptr) == IC_E_ARG,
              "null out");
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, kShot, kRead, kWhite, 8, nullptr, 2, &h) == IC_E_ARG,
              "null buffer with capacity");
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, kShot, kRead, kWhite, 8, &t, -1, &h) == IC_E_ARG,
              "negative capacity");
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, kShot, kRead, kWhite, -1, nullptr, 0, &h) == IC_E_ARG,
              "negative margin");
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, kShot, kRead, kWhite, 8, &t, 1, &h) == IC_OK, "one tile");
        CHECK(sharp_raw_mosaic_heat_green(&img, 0, kBlackV, NAN, kRead, kWhite, 8, &t, 1, &h) == IC_OK &&
                  h.state == SHARP_GD_NO_MODEL && h.ny == 0 && h.tiles_written == 0,
              "missing model: no tiles");
        auto sm = make_mosaic(64, 64, 0, 1.0, 3000.0, 2u);
        ic_image simg = t_cfa_u16(sm.data(), 64, 64, 64);
        CHECK(sharp_raw_mosaic_heat_green(&simg, 0, kBlackV, kShot, kRead, kWhite, 8, nullptr, 0, &h) == IC_E_SMALL,
              "small window");
    }
    printf(fails ? "heatgreen_test: %d FAILED\n" : "heatgreen_test: all passed\n", fails);
    return fails ? 1 : 0;
}
