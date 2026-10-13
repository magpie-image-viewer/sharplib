/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Green Detail (sharp_raw_mosaic_green_detail): argument checks, a scene of falling blur gives a falling
 * reading, the pure-noise null, the clipping rule, all CFA phases, strided windows, a missing noise model, the struct
 * id, threads, and a parity table against the numpy reference (Magpie's field/regdetail.py green_detail).
 * `greendetail_test dump CASE FILE` writes the mosaic of a golden case as little-endian uint16 for that reference (the
 * table GOLDEN below was made from it). */
#include "abi_compat.h"
#include "sharp/greendetail.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

sharp_raw_green_detail run(const std::vector<uint16_t> &m, int W, int H, int cfa, double a = kShot, double b = kRead,
                           double white = kWhite, int margin = 8, ptrdiff_t stride = 0, ic_status *rc_out = nullptr)
{
    ic_image img = t_cfa_u16(m.data(), W, H, stride ? stride : W);
    sharp_raw_green_detail o;
    std::memset(&o, 0, sizeof(o));
    const ic_status rc = sharp_raw_mosaic_green_detail(&img, cfa, kBlackV, a, b, white, margin, &o);
    if (rc_out) *rc_out = rc;
    return o;
}

bool same_reading(const sharp_raw_green_detail &a, const sharp_raw_green_detail &b)
{
    auto eq = [](double x, double y) { return (std::isnan(x) && std::isnan(y)) || x == y; };
    return a.state == b.state && a.tiles == b.tiles && a.tiles_total == b.tiles_total && eq(a.gd_z, b.gd_z) &&
           eq(a.e_s, b.e_s) && eq(a.var_hp, b.var_hp) && eq(a.ok_share, b.ok_share);
}

/* the golden cases: the same mosaics go to the numpy reference with `dump` */
struct Case {
    const char *name;
    int W, H, cfa;
    double blur, level;
    uint32_t seed;
    double clip_x;
    int margin;
    double white;
};
const Case CASES[] = {
    {"sharp", 544, 544, 0, 0.0, 800.0, 21u, 1e9, 16, kWhite},
    {"blur 1.5 cfa1", 544, 544, 1, 1.5, 800.0, 22u, 1e9, 16, kWhite},
    {"blur 3 cfa2", 520, 480, 2, 3.0, 1500.0, 23u, 1e9, 16, kWhite},
    {"blur 6 cfa3", 400, 400, 3, 6.0, 400.0, 24u, 1e9, 8, kWhite},
    {"noise only", 544, 544, 0, -1.0, 800.0, 25u, 1e9, 16, kWhite},
    {"clipped stretch", 544, 544, 0, 1.0, 800.0, 26u, 300.0, 16, kWhite},
    {"no clipping rule", 400, 400, 1, 2.0, 600.0, 27u, 1e9, 10, 0.0},
};
const int NCASES = (int)(sizeof(CASES) / sizeof(CASES[0]));

struct Golden {
    int state, tiles, tiles_total;
    double gd_z, e_s, var_hp, ok_share;
};
/* from field/regdetail.py green_detail on the mosaics of CASES (the dump of this program); the integers must match, the
 * values to 1e-9 relative */
const Golden GOLDEN[] = {
    {0, 196, 196, 42.22940774114507, 96491.38007355989, 2284.933302049277, 1.0}, /* sharp */
    {0, 196, 196, 14.074493305236787, 32113.62943009559, 2281.689914772766, 1.0}, /* blur 1.5 cfa1 */
    {0, 168, 168, 3.263263392683758, 13837.58052469225, 4240.411777889621, 1.0}, /* blur 3 cfa2 */
    {0, 121, 121, 0.07049098842473085, 82.07582155346638, 1164.344881347573, 1.0}, /* blur 6 cfa3 */
    {0, 196, 196, -0.03145799475715397, -71.8016191214693, 2282.4601401251316, 1.0}, /* noise only */
    {0, 112, 196, 43.799976422511826, 99990.63859106938, 2282.89252091189, 0.5714285714285714}, /* clipped stretch */
    {0, 121, 121, 1.0357992962961955, 1788.434800268791, 1726.6229149448784, 1.0}, /* no clipping rule */
};

} // namespace

int main(int argc, char **argv)
{
    if (argc == 4 && std::string(argv[1]) == "dump") {
        const Case &c = CASES[atoi(argv[2])];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed, c.clip_x);
        FILE *f = fopen(argv[3], "wb");
        if (!f) return 2;
        fwrite(m.data(), sizeof(uint16_t), m.size(), f);
        fclose(f);
        return 0;
    }

    ic_status rc = IC_OK;
    // ---- the struct id
    CHECK(sharp_struct_size(SHARP_STRUCT_RAW_GREEN_DETAIL) == (int32_t)sizeof(sharp_raw_green_detail), "struct size");

    // ---- argument errors
    {
        auto m = make_mosaic(256, 256, 0, 1.0, 800.0, 1u);
        ic_image img = t_cfa_u16(m.data(), 256, 256, 256);
        sharp_raw_green_detail o;
        CHECK(sharp_raw_mosaic_green_detail(nullptr, 0, kBlackV, kShot, kRead, kWhite, 8, &o) == IC_E_ARG,
              "null window");
        CHECK(sharp_raw_mosaic_green_detail(&img, 0, kBlackV, kShot, kRead, kWhite, 8, nullptr) == IC_E_ARG,
              "null out");
        CHECK(sharp_raw_mosaic_green_detail(&img, 4, kBlackV, kShot, kRead, kWhite, 8, &o) == IC_E_ARG, "cfa 4");
        CHECK(sharp_raw_mosaic_green_detail(&img, 0, nullptr, kShot, kRead, kWhite, 8, &o) == IC_E_ARG, "null black");
        CHECK(sharp_raw_mosaic_green_detail(&img, 0, kBlackV, kShot, kRead, kWhite, -1, &o) == IC_E_ARG, "margin < 0");
        CHECK(sharp_raw_mosaic_green_detail(&img, 0, kBlackV, kShot, kRead, kWhite, 200, &o) == IC_E_ARG, "margin big");
        const double bad[4] = {kBlack, std::nan(""), kBlack, kBlack};
        CHECK(sharp_raw_mosaic_green_detail(&img, 0, bad, kShot, kRead, kWhite, 8, &o) == IC_E_ARG, "nan black");
        run(m, 60, 60, 0, kShot, kRead, kWhite, 8, 256, &rc);
        CHECK(rc == IC_E_SMALL, "a 60 px window is IC_E_SMALL (got %d)", (int)rc);
    }

    // ---- a missing noise model is a state, not an error
    {
        auto m = make_mosaic(256, 256, 0, 1.0, 800.0, 2u);
        const double bads[][2] = {{std::nan(""), 30.0}, {2.0, std::nan("")}, {-1.0, 30.0}, {0.0, 0.0}, {0.0, -5.0}};
        for (auto &ab : bads) {
            sharp_raw_green_detail o = run(m, 256, 256, 0, ab[0], ab[1], kWhite, 8, 0, &rc);
            CHECK(rc == IC_OK && o.state == SHARP_GD_NO_MODEL && std::isnan(o.gd_z) && o.tiles == 0,
                  "model a %g b %g: state %d", ab[0], ab[1], o.state);
        }
        sharp_raw_green_detail o = run(m, 256, 256, 0, 0.0, 5.0, kWhite, 8, 0, &rc); /* a = 0, b > 0 is a model */
        CHECK(o.state == SHARP_GD_OK, "a 0 b 5: state %d", o.state);
    }

    // ---- the reading falls with blur; the noise null is about 0
    {
        const double blurs[] = {0.0, 1.5, 3.0, 4.5, 6.0};
        double prev = 1e9;
        for (double s : blurs) {
            auto m = make_mosaic(544, 544, 0, s, 800.0, 31u);
            sharp_raw_green_detail o = run(m, 544, 544, 0, kShot, kRead, kWhite, 16);
            CHECK(o.state == SHARP_GD_OK && std::isfinite(o.gd_z), "blur %g: state %d", s, o.state);
            CHECK(o.gd_z < prev, "gd_z does not fall with blur: %g after %g at blur %g", o.gd_z, prev, s);
            CHECK(o.ok_share > 0.99, "clean scene: ok_share %g", o.ok_share);
            prev = o.gd_z;
        }
        auto m = make_mosaic(544, 544, 0, -1.0, 800.0, 32u);
        sharp_raw_green_detail o = run(m, 544, 544, 0, kShot, kRead, kWhite, 16);
        CHECK(o.state == SHARP_GD_OK && std::fabs(o.gd_z) < 0.1, "noise null: gd_z %g", o.gd_z);
    }

    // ---- clipping: a stretch of saturated columns is excluded, and a window with no clean tiles has no reading
    {
        auto m = make_mosaic(544, 544, 0, 1.0, 800.0, 33u, 300.0);
        sharp_raw_green_detail o = run(m, 544, 544, 0, kShot, kRead, kWhite, 16);
        CHECK(o.state == SHARP_GD_OK && o.ok_share > 0.3 && o.ok_share < 0.7, "half clipped: ok_share %g state %d",
              o.ok_share, o.state);
        auto all = make_mosaic(544, 544, 0, 1.0, 800.0, 34u, 0.0);
        o = run(all, 544, 544, 0, kShot, kRead, kWhite, 16);
        CHECK(o.state == SHARP_GD_FEW_TILES && std::isnan(o.gd_z) && o.tiles == 0, "all clipped: state %d", o.state);
        o = run(all, 544, 544, 0, kShot, kRead, 0.0, 16); /* white <= 0: no rule */
        CHECK(o.state == SHARP_GD_OK, "white 0 keeps every px: state %d", o.state);
    }

    // ---- the CFA phases: the same scene shifted to each phase reads about the same; an odd or strided window works
    {
        double g[4];
        for (int cfa = 0; cfa < 4; cfa++) {
            auto m = make_mosaic(544, 544, cfa, 2.0, 800.0, 35u);
            g[cfa] = run(m, 544, 544, cfa, kShot, kRead, kWhite, 16).gd_z;
            CHECK(std::isfinite(g[cfa]) && g[cfa] > 1.0, "cfa %d: gd_z %g", cfa, g[cfa]);
        }
        auto m = make_mosaic(545, 543, 0, 2.0, 800.0, 36u);
        sharp_raw_green_detail o = run(m, 545, 543, 0, kShot, kRead, kWhite, 16);
        CHECK(o.state == SHARP_GD_OK, "odd window: state %d", o.state);
        /* the same pixels in a wider row pitch */
        auto m0 = make_mosaic(400, 400, 1, 2.0, 800.0, 37u);
        std::vector<uint16_t> wide((size_t)400 * 700, 7);
        for (int y = 0; y < 400; y++) std::memcpy(&wide[(size_t)y * 700], &m0[(size_t)y * 400], 400 * sizeof(uint16_t));
        sharp_raw_green_detail a = run(m0, 400, 400, 1, kShot, kRead, kWhite, 10);
        sharp_raw_green_detail b = run(wide, 400, 400, 1, kShot, kRead, kWhite, 10, 700);
        CHECK(same_reading(a, b), "a row pitch of 700 changes the reading");
    }

    // ---- threads: each runs every case; all agree with the serial reading
    {
        std::vector<std::vector<uint16_t>> ms;
        std::vector<sharp_raw_green_detail> ref;
        for (int k = 0; k < NCASES; k++) {
            const Case &c = CASES[k];
            ms.push_back(make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed, c.clip_x));
            ref.push_back(run(ms[k], c.W, c.H, c.cfa, kShot, kRead, c.white, c.margin));
        }
        std::vector<int> bad(4, 0);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&, t]() {
                for (int rep = 0; rep < 3; rep++)
                    for (int k = 0; k < NCASES; k++) {
                        const int kk = (k + t + rep) % NCASES;
                        const Case &c = CASES[kk];
                        if (!same_reading(run(ms[kk], c.W, c.H, c.cfa, kShot, kRead, c.white, c.margin), ref[kk]))
                            bad[t]++;
                    }
            });
        for (auto &x : th) x.join();
        for (int t = 0; t < 4; t++) CHECK(bad[t] == 0, "thread %d: %d readings differ from the serial ones", t, bad[t]);
    }

    // ---- parity with the numpy reference
    for (int k = 0; k < NCASES && k < (int)(sizeof(GOLDEN) / sizeof(GOLDEN[0])); k++) {
        const Case &c = CASES[k];
        const Golden &g = GOLDEN[k];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed, c.clip_x);
        sharp_raw_green_detail o = run(m, c.W, c.H, c.cfa, kShot, kRead, c.white, c.margin);
        CHECK(o.state == g.state && o.tiles == g.tiles && o.tiles_total == g.tiles_total,
              "golden '%s': state %d/%d tiles %d/%d of %d/%d", c.name, o.state, g.state, o.tiles, g.tiles,
              o.tiles_total, g.tiles_total);
        if (g.state == SHARP_GD_OK) {
            auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-12); };
            CHECK(rel(o.gd_z, g.gd_z) < 1e-9 && rel(o.e_s, g.e_s) < 1e-9 && rel(o.var_hp, g.var_hp) < 1e-9 &&
                      rel(o.ok_share, g.ok_share) < 1e-9,
                  "golden '%s': gd_z %.12g/%.12g e_s %.12g/%.12g var_hp %.12g/%.12g share %.12g/%.12g", c.name, o.gd_z,
                  g.gd_z, o.e_s, g.e_s, o.var_hp, g.var_hp, o.ok_share, g.ok_share);
        }
    }

    if (fails) {
        printf("greendetail_test: %d FAILED\n", fails);
        return 1;
    }
    printf("greendetail_test: OK\n");
    return 0;
}
