/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Band Ladder (sharp_raw_mosaic_band_ladder): argument checks, the too-small state, the white-noise gains of
 * the octaves, a scene of falling blur gives falling fine octaves, all CFA phases, strided and larger windows, the struct
 * id, threads, and a parity table against the numpy reference (Magpie's field/bandladder.py window_features).
 * `bandladder_test dump CASE FILE` writes the mosaic of a golden case as little-endian uint16 for that reference (the
 * table GOLDEN below was made from it). */
#include "abi_compat.h"
#include "sharp/bandladder.h"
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

const double kBlack = 2048.0;
const double kBlackV[4] = {kBlack, kBlack + 1.5, kBlack - 2.0, kBlack + 0.5};
const double kShot = 2.0, kRead = 30.0; /* the noise line var = a m + b (DN^2) */
const double PI = 3.14159265358979323846;
/* the white-noise gains of the octaves of Magpie's field/bandladder.py G_CAL (mean E_k / 2 for unit-variance noise) */
const double kGain[3] = {0.22213424138402393, 0.03533192068174547, 0.008727782280341729};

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
 * each cut by the Gaussian blur of sigma `blur` sensor px, mean `level` DN, contrast 0.5, a pattern of row and column
 * offsets (the rows and columns the reading removes), plus noise of variance a m + b per photosite; the CFA only decides
 * which plane a site belongs to. blur < 0: no scene (noise and pattern alone). */
std::vector<uint16_t> make_mosaic(int W, int H, int cfa, double blur, double level, uint32_t seed)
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
        const double rowoff = 4.0 * std::sin(1.7 * y) + 2.0 * std::cos(0.37 * y);
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != ((cfa >> 1) & 1), dc = (x & 1) != (cfa & 1);
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;
            double s = 0;
            if (blur >= 0)
                for (int k = 0; k < 60; k++) s += am[k] * std::cos(2 * PI * (fx[k] * x + fy[k] * y) + ph[k]);
            const double mean = gain * level * (1.0 + (blur >= 0 ? 0.5 * s / std::sqrt(tot) : 0.0));
            const double coloff = 3.0 * std::cos(2.3 * x) + 1.5 * std::sin(0.11 * x);
            double v = mean + rowoff + coloff + std::sqrt(kShot * std::max(mean, 0.0) + kRead) * rng.gauss();
            double d16 = std::round(kBlack + v);
            if (d16 < 0) d16 = 0;
            if (d16 > 65535) d16 = 65535;
            m[(size_t)y * W + x] = (uint16_t)d16;
        }
    }
    return m;
}

sharp_raw_band_ladder run(const std::vector<uint16_t> &m, int W, int H, int cfa, ptrdiff_t stride = 0,
                          ic_status *rc_out = nullptr)
{
    ic_image img = t_cfa_u16(m.data(), W, H, stride ? stride : W);
    sharp_raw_band_ladder o;
    std::memset(&o, 0, sizeof(o));
    const ic_status rc = sharp_raw_mosaic_band_ladder(&img, cfa, kBlackV, &o);
    if (rc_out) *rc_out = rc;
    return o;
}

bool same_reading(const sharp_raw_band_ladder &a, const sharp_raw_band_ladder &b)
{
    auto eq = [](double x, double y) { return (std::isnan(x) && std::isnan(y)) || x == y; };
    bool ok = a.state == b.state && eq(a.mloc, b.mloc) && eq(a.m, b.m);
    for (int k = 0; k < 5; k++) ok = ok && eq(a.E[k], b.E[k]);
    return ok;
}

/* the golden cases: the same mosaics go to the numpy reference with `dump` */
struct Case {
    const char *name;
    int W, H, cfa;
    double blur, level;
    uint32_t seed;
};
const Case CASES[] = {
    {"sharp", 544, 544, 0, 0.0, 800.0, 21u},        {"blur 1.5 cfa1", 544, 544, 1, 1.5, 800.0, 22u},
    {"blur 3 cfa2", 560, 548, 2, 3.0, 1500.0, 23u}, {"blur 6 cfa3", 600, 560, 3, 6.0, 400.0, 24u},
    {"noise only", 544, 544, 0, -1.0, 800.0, 25u},  {"dark noise only cfa2", 544, 544, 2, -1.0, 0.0, 26u},
};
const int NCASES = (int)(sizeof(CASES) / sizeof(CASES[0]));

struct Golden {
    double E[5], mloc, m;
};
/* from field/bandladder.py window_features on the mosaics of CASES (the dump of this program), the black levels kBlackV
 * and the plane offsets of the cfa; the values must match to 1e-9 relative */
const Golden GOLDEN[] = {
    {{38693.718996994125, 25342.810573235805, 40340.43480914378, 62910.24927471497, 2065.316007970034},
     802.0801439223087,
     804.097384183813}, /* sharp */
    {{16870.74906993257, 38948.26297165052, 35284.55476925061, 907.7541708197505, 1.659741077990634},
     800.4152951893286,
     800.2491145702618}, /* blur 1.5 cfa1 */
    {{9318.34303939308, 46336.95905808243, 108862.74738531014, 7719.575651807098, 7.985695283133033},
     1500.053946831762,
     1499.5699841026221}, /* blur 3 cfa2 */
    {{440.54712791428415, 775.8591167494171, 4371.451020019947, 9830.814528303394, 1196.3964204520626},
     401.82610996673554,
     402.3100778648996}, /* blur 6 cfa3 */
    {{713.0107964935521, 114.78618502220621, 29.66643877108667, 7.220603562087608, 1.5465361041978445},
     800.4840213226798,
     800.474294331834}, /* noise only */
    {{13.247900671142832, 2.1351149326334697, 0.5410801120545362, 0.12775367489542924, 0.02271699715516325},
     0.5014322547302469,
     0.3353460302384883}, /* dark noise only cfa2 */
};

} // namespace

int main(int argc, char **argv)
{
    if (argc == 4 && std::string(argv[1]) == "dump") {
        const Case &c = CASES[atoi(argv[2])];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed);
        FILE *f = fopen(argv[3], "wb");
        if (!f) return 2;
        fwrite(m.data(), sizeof(uint16_t), m.size(), f);
        fclose(f);
        return 0;
    }

    ic_status rc = IC_OK;
    // ---- the struct id
    CHECK(sharp_struct_size(SHARP_STRUCT_RAW_BAND_LADDER) == (int32_t)sizeof(sharp_raw_band_ladder), "struct size");

    // ---- argument errors
    {
        auto m = make_mosaic(544, 544, 0, 1.0, 800.0, 1u);
        ic_image img = t_cfa_u16(m.data(), 544, 544, 544);
        sharp_raw_band_ladder o;
        CHECK(sharp_raw_mosaic_band_ladder(nullptr, 0, kBlackV, &o) == IC_E_ARG, "null window");
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, kBlackV, nullptr) == IC_E_ARG, "null out");
        CHECK(sharp_raw_mosaic_band_ladder(&img, 4, kBlackV, &o) == IC_E_ARG, "cfa 4");
        CHECK(sharp_raw_mosaic_band_ladder(&img, -1, kBlackV, &o) == IC_E_ARG, "cfa -1");
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, nullptr, &o) == IC_E_ARG, "null black");
        const double bad[4] = {kBlack, std::nan(""), kBlack, kBlack};
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, bad, &o) == IC_E_ARG, "nan black");
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, kBlackV, &o) == IC_OK && o.state == SHARP_BL_OK &&
                  o.version == SHARP_BANDLADDER_VERSION,
              "good call: state %d version %d", o.state, o.version);
    }

    // ---- too small is a state, not an error: under 544 sensor px a side
    {
        const int sizes[][2] = {{543, 600}, {600, 543}, {300, 300}, {16, 16}, {543, 543}};
        for (auto &s : sizes) {
            auto m = make_mosaic(s[0], s[1], 0, 1.0, 800.0, 2u);
            sharp_raw_band_ladder o = run(m, s[0], s[1], 0, 0, &rc);
            CHECK(rc == IC_OK && o.state == SHARP_BL_TOO_SMALL && std::isnan(o.m) && std::isnan(o.mloc) &&
                      std::isnan(o.E[0]) && std::isnan(o.E[4]),
                  "%d x %d: rc %d state %d", s[0], s[1], (int)rc, o.state);
        }
        auto m = make_mosaic(544, 544, 0, 1.0, 800.0, 2u);
        sharp_raw_band_ladder o = run(m, 544, 544, 0, 0, &rc);
        CHECK(rc == IC_OK && o.state == SHARP_BL_OK, "544 x 544 is enough: state %d", o.state);
    }

    // ---- noise only: the octave energies are the white-noise gains times the noise variance of S (2 var); the signal
    //      level is the level
    {
        auto m = make_mosaic(544, 544, 0, -1.0, 800.0, 3u);
        sharp_raw_band_ladder o = run(m, 544, 544, 0);
        const double v = 2.0 * (kShot * 800.0 + kRead + 1.0 / 12.0); /* S = two samples; 1 / 12 is the DN rounding */
        for (int k = 0; k < 3; k++)
            CHECK(std::fabs(o.E[k] / (kGain[k] * v) - 1.0) < 0.15, "noise-only E[%d] = %g, expected about %g", k,
                  o.E[k], kGain[k] * v);
        CHECK(std::fabs(o.m / 800.0 - 1.0) < 0.01 && std::fabs(o.mloc / 800.0 - 1.0) < 0.01, "level: m %g mloc %g", o.m,
              o.mloc);
        for (int k = 0; k < 5; k++) CHECK(o.E[k] > 0 && std::isfinite(o.E[k]), "E[%d] = %g", k, o.E[k]);
    }

    // ---- a clipped (negative) signal: mloc takes the box mean cut at 0, m keeps the sign
    {
        const double low[4] = {kBlack + 400, kBlack + 400, kBlack + 400, kBlack + 400}; /* signal 800 - 400 = 400 */
        auto m = make_mosaic(544, 544, 0, -1.0, 800.0, 4u);
        ic_image img = t_cfa_u16(m.data(), 544, 544, 544);
        sharp_raw_band_ladder o;
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, low, &o) == IC_OK && std::fabs(o.m / 400.0 - 1.0) < 0.01,
              "black 400 higher: m %g", o.m);
        const double high[4] = {kBlack + 1200, kBlack + 1200, kBlack + 1200, kBlack + 1200};
        CHECK(sharp_raw_mosaic_band_ladder(&img, 0, high, &o) == IC_OK && o.m < -300 && o.mloc == 0.0,
              "black above the signal: m %g mloc %g (mloc must be 0)", o.m, o.mloc);
    }

    // ---- the fine octaves fall with blur
    {
        const double blurs[] = {0.0, 1.5, 3.0, 6.0};
        double prev0 = 1e30, prev1 = 1e30;
        for (double s : blurs) {
            auto m = make_mosaic(544, 544, 0, s, 800.0, 31u);
            sharp_raw_band_ladder o = run(m, 544, 544, 0);
            CHECK(o.state == SHARP_BL_OK, "blur %g: state %d", s, o.state);
            CHECK(o.E[0] < prev0 && o.E[1] < prev1, "E[0], E[1] do not fall with blur: %g, %g after %g, %g at blur %g",
                  o.E[0], o.E[1], prev0, prev1, s);
            prev0 = o.E[0];
            prev1 = o.E[1];
        }
    }

    // ---- the CFA phases: the same scene read at each phase gives about the same octaves and level
    {
        sharp_raw_band_ladder o[4];
        for (int cfa = 0; cfa < 4; cfa++) {
            auto m = make_mosaic(544, 544, cfa, 2.0, 800.0, 35u);
            o[cfa] = run(m, 544, 544, cfa);
            CHECK(o[cfa].state == SHARP_BL_OK && std::isfinite(o[cfa].E[0]), "cfa %d: state %d", cfa, o[cfa].state);
        }
        for (int cfa = 1; cfa < 4; cfa++) {
            CHECK(std::fabs(o[cfa].m / o[0].m - 1.0) < 0.02, "cfa %d: m %g against %g", cfa, o[cfa].m, o[0].m);
            for (int k = 2; k < 5; k++)
                CHECK(std::fabs(o[cfa].E[k] / o[0].E[k] - 1.0) < 0.15, "cfa %d: E[%d] %g against %g", cfa, k,
                      o[cfa].E[k], o[0].E[k]);
        }
    }

    // ---- strides and larger windows: the pixels in a wider row pitch give the same reading; a larger window is read
    //      from its top-left 544 x 544 sensor px
    {
        auto m0 = make_mosaic(544, 544, 1, 2.0, 800.0, 37u);
        std::vector<uint16_t> wide((size_t)544 * 800, 7);
        for (int y = 0; y < 544; y++) std::memcpy(&wide[(size_t)y * 800], &m0[(size_t)y * 544], 544 * sizeof(uint16_t));
        sharp_raw_band_ladder a = run(m0, 544, 544, 1);
        sharp_raw_band_ladder b = run(wide, 544, 544, 1, 800);
        CHECK(same_reading(a, b), "a row pitch of 800 changes the reading");
        std::vector<uint16_t> big((size_t)700 * 650, 9);
        for (int y = 0; y < 544; y++) std::memcpy(&big[(size_t)y * 650], &m0[(size_t)y * 544], 544 * sizeof(uint16_t));
        sharp_raw_band_ladder c = run(big, 650, 700, 1);
        CHECK(same_reading(a, c), "a 650 x 700 window does not read from its top-left 544 x 544");
    }

    // ---- threads: each runs every case; all agree with the serial reading
    {
        std::vector<std::vector<uint16_t>> ms;
        std::vector<sharp_raw_band_ladder> ref;
        for (int k = 0; k < NCASES; k++) {
            const Case &c = CASES[k];
            ms.push_back(make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed));
            ref.push_back(run(ms[k], c.W, c.H, c.cfa));
        }
        std::vector<int> bad(4, 0);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&, t]() {
                for (int rep = 0; rep < 2; rep++)
                    for (int k = 0; k < NCASES; k++) {
                        const int kk = (k + t + rep) % NCASES;
                        const Case &c = CASES[kk];
                        if (!same_reading(run(ms[kk], c.W, c.H, c.cfa), ref[kk])) bad[t]++;
                    }
            });
        for (auto &x : th) x.join();
        for (int t = 0; t < 4; t++) CHECK(bad[t] == 0, "thread %d: %d readings differ from the serial ones", t, bad[t]);
    }

    // ---- parity with the numpy reference
    for (int k = 0; k < NCASES && k < (int)(sizeof(GOLDEN) / sizeof(GOLDEN[0])); k++) {
        const Case &c = CASES[k];
        const Golden &g = GOLDEN[k];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.blur, c.level, c.seed);
        sharp_raw_band_ladder o = run(m, c.W, c.H, c.cfa);
        CHECK(o.state == SHARP_BL_OK, "golden '%s': state %d", c.name, o.state);
        auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-12); };
        for (int q = 0; q < 5; q++)
            CHECK(rel(o.E[q], g.E[q]) < 1e-9, "golden '%s': E[%d] %.12g/%.12g", c.name, q, o.E[q], g.E[q]);
        CHECK(rel(o.mloc, g.mloc) < 1e-9 && rel(o.m, g.m) < 1e-9, "golden '%s': mloc %.12g/%.12g m %.12g/%.12g", c.name,
              o.mloc, g.mloc, o.m, g.m);
    }

    if (fails) {
        printf("bandladder_test: %d FAILED\n", fails);
        return 1;
    }
    printf("bandladder_test: OK\n");
    return 0;
}
