/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for RAW Edge Width (sharp_raw_mosaic_edge_width): argument checks, edges of known blur, the pure-noise null,
 * the saturation rule, strided and odd windows, every ISA path bit for bit, threads, and a parity table against the
 * numpy reference (Magpie's field/rawedge.py). `rawedge_test dump CASE FILE` writes the mosaic of a golden case as
 * little-endian uint16 for that reference (the table GOLDEN below was made from it). */
#include "abi_compat.h"
#include "sharp/rawedge.h"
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
const double kBlackV[4] = {kBlack, kBlack, kBlack, kBlack};
const double kObVar[4] = {16.0, 15.0, 17.0, 18.0};
const double kShot = 2.0; /* a: DN^2 per DN above black */

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    uint32_t next()
    {
        s = s * 1664525u + 1013904223u;
        return s >> 8;
    }
    double gauss()
    {
        double t = 0;
        for (int i = 0; i < 12; i++) t += (next() & 0xffff) / 65536.0;
        return t - 6.0;
    }
};

/* A mosaic of a straight step edge blurred to the Gaussian sigma s (sensor px) at `angle` through the window centre,
 * contrast `amp` DN, plus noise of variance a m + b per photosite (the model of the detector). s < 0: no edge (flat
 * scene: the noise alone). clip: samples above it are cut (a saturated half). Photosites sit at integer sensor
 * coordinates; the CFA only decides which plane a site belongs to (the mosaic has a plane per site parity). */
std::vector<uint16_t> make_mosaic(int W, int H, int cfa, double s, double angle, double amp, uint32_t seed,
                                  double clip = 1e9)
{
    std::vector<uint16_t> m((size_t)W * H);
    Rng rng(seed);
    const double cx = 0.5 * W, cy = 0.5 * H, ca = std::cos(angle), sa = std::sin(angle);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != ((cfa >> 1) & 1), dc = (x & 1) != (cfa & 1);
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;
            const double d = (x - cx) * ca + (y - cy) * sa;
            const double e = s > 0 ? 0.5 * (1.0 + std::erf(d / (s * std::sqrt(2.0)))) : 0.5;
            const double mean = gain * (400.0 + amp * e) + 0.02 * x;
            const double v = mean + std::sqrt(kShot * mean + 16.0) * rng.gauss();
            double d16 = std::round(kBlack + std::min(v, clip));
            if (d16 < 0) d16 = 0;
            if (d16 > 65535) d16 = 65535;
            m[(size_t)y * W + x] = (uint16_t)d16;
        }
    }
    return m;
}

sharp_raw_edge_width run(const std::vector<uint16_t> &m, int W, int H, int cfa, ptrdiff_t stride = 0,
                         ic_status *rc_out = nullptr)
{
    ic_image img = t_cfa_u16(m.data(), W, H, stride ? stride : W);
    sharp_raw_edge_width o;
    std::memset(&o, 0, sizeof(o));
    const ic_status rc = sharp_raw_mosaic_edge_width(&img, cfa, kBlackV, kObVar, kShot, kWhite, &o);
    if (rc_out) *rc_out = rc;
    return o;
}

bool same_reading(const sharp_raw_edge_width &a, const sharp_raw_edge_width &b)
{
    auto eq = [](double x, double y) { return (std::isnan(x) && std::isnan(y)) || x == y; };
    return a.state == b.state && a.core == b.core && a.zone_px == b.zone_px && a.sat_px == b.sat_px &&
           a.blocks == b.blocks && eq(a.share, b.share) && eq(a.x_e, b.x_e) && eq(a.s_hat, b.s_hat) && eq(a.se, b.se) &&
           eq(a.p, b.p) && eq(a.t, b.t);
}

/* the golden cases: the same mosaics go to the numpy reference with `dump` */
struct Case {
    const char *name;
    int W, H, cfa;
    double s, angle, amp;
    uint32_t seed;
    double clip;
};
const Case CASES[] = {
    {"edge s1.0", 224, 224, 0, 1.0, 0.4, 3000.0, 11u, 1e9},
    {"edge s2.0 cfa1", 240, 208, 1, 2.0, 1.1, 2500.0, 12u, 1e9},
    {"edge s3.5 cfa2", 256, 256, 2, 3.5, -0.7, 3500.0, 13u, 1e9},
    {"edge s6 cfa3", 300, 240, 3, 6.0, 2.0, 4000.0, 14u, 1e9},
    {"faint s2", 224, 224, 0, 2.0, 0.9, 120.0, 15u, 1e9},
    {"noise only", 224, 224, 0, -1.0, 0.0, 0.0, 16u, 1e9},
    {"saturated half", 224, 224, 0, 1.5, 0.3, 14000.0, 17u, 14400.0},
};
const int NCASES = (int)(sizeof(CASES) / sizeof(CASES[0]));

struct Golden {
    int state, core, zone_px, sat_px;
    double x_e, s_hat, se;
};
/* from field/rawedge.py read_numpy on the mosaics of CASES (the dump of this program); the integers must match, the
 * values to 1e-9 relative */
const Golden GOLDEN[] = {
    {2, 903, 9025, 0, 0.07371042532446213, 0.9494893295830561, 0.03},
    {2, 1124, 8961, 0, -0.986642972601202, 1.9836440453879005, 0.03},
    {2, 1808, 12321, 0, -1.819033911998251, 3.5370984023538976, 0.03},
    {2, 2538, 13699, 0, -2.616364063747701, 6.155318802248412, 0.03},
    {2, 630, 9025, 0, -0.5951241025194942, 1.5424532739070247, 0.22014625542085686},
    {0, 0, 9025, 0, 0, 0, 0},
    {0, 0, 3845, 6939, 0, 0, 0},
};

} // namespace

int main(int argc, char **argv)
{
    if (argc == 4 && std::string(argv[1]) == "dump") {
        const Case &c = CASES[atoi(argv[2])];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.s, c.angle, c.amp, c.seed, c.clip);
        FILE *f = fopen(argv[3], "wb");
        if (!f) return 2;
        fwrite(m.data(), sizeof(uint16_t), m.size(), f);
        fclose(f);
        printf("%s %d %d %d\n", c.name, c.W, c.H, c.cfa);
        return 0;
    }
    printf("running rawedge_test...\n");

    // ---- arguments
    {
        std::vector<uint16_t> m = make_mosaic(120, 120, 0, 2.0, 0.5, 3000.0, 1u);
        ic_image img = t_cfa_u16(m.data(), 120, 120, 120);
        sharp_raw_edge_width o;
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, kObVar, kShot, kWhite, nullptr) == IC_E_ARG, "null out");
        CHECK(sharp_raw_mosaic_edge_width(nullptr, 0, kBlackV, kObVar, kShot, kWhite, &o) == IC_E_ARG, "null image");
        CHECK(sharp_raw_mosaic_edge_width(&img, 4, kBlackV, kObVar, kShot, kWhite, &o) == IC_E_ARG, "cfa 4");
        CHECK(sharp_raw_mosaic_edge_width(&img, -1, kBlackV, kObVar, kShot, kWhite, &o) == IC_E_ARG, "cfa -1");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, nullptr, kObVar, kShot, kWhite, &o) == IC_E_ARG, "null black");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, nullptr, kShot, kWhite, &o) == IC_E_ARG, "null ob_var");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, kObVar, NAN, kWhite, &o) == IC_E_ARG, "NaN a");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, kObVar, 0.0, kWhite, &o) == IC_E_ARG, "a = 0");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, kObVar, -1.0, kWhite, &o) == IC_E_ARG, "a < 0");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, kObVar, kShot, INFINITY, &o) == IC_E_ARG, "inf white");
        const double nan4[4] = {NAN, 1, 1, 1};
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, nan4, kObVar, kShot, kWhite, &o) == IC_E_ARG, "NaN black");
        CHECK(sharp_raw_mosaic_edge_width(&img, 0, kBlackV, nan4, kShot, kWhite, &o) == IC_E_ARG, "NaN ob_var");
        ic_image f32 = img;
        f32.pixel = IC_F32;
        CHECK(sharp_raw_mosaic_edge_width(&f32, 0, kBlackV, kObVar, kShot, kWhite, &o) != IC_OK, "float window");
        // a plane under 32 samples a side: 64 x 64 sensor px give 31 x 31 planes
        std::vector<uint16_t> sm = make_mosaic(64, 64, 0, 2.0, 0.5, 3000.0, 2u);
        ic_status rc;
        o = run(sm, 64, 64, 0, 0, &rc);
        CHECK(rc == IC_E_SMALL, "small window gives IC_E_SMALL, got %d", (int)rc);
        CHECK(o.state == SHARP_EDGE_NONE && std::isnan(o.x_e) && std::isnan(o.s_hat) && std::isnan(o.se),
              "small window: state none, NaN values");
        std::vector<uint16_t> ok = make_mosaic(66, 66, 0, 2.0, 0.5, 3000.0, 2u);
        o = run(ok, 66, 66, 0, 0, &rc);
        CHECK(rc == IC_OK, "the smallest window reads, got %d", (int)rc);
        CHECK(o.version == SHARP_RAWEDGE_VERSION, "version");
        CHECK(sharp_struct_size(SHARP_STRUCT_RAW_EDGE_WIDTH) == (int32_t)sizeof(sharp_raw_edge_width), "struct size");
    }

    // ---- edges of known blur: the reading follows s, in every CFA phase and angle
    {
        const double ss[4] = {1.0, 2.0, 3.5, 6.0};
        for (int cfa = 0; cfa < 4; cfa++) {
            double prev_s = 0.0, prev_x = 1e9;
            for (int k = 0; k < 4; k++) {
                auto m = make_mosaic(240, 240, cfa, ss[k], 0.3 + 0.4 * cfa, 3000.0, 100u + 4 * cfa + k);
                sharp_raw_edge_width o = run(m, 240, 240, cfa);
                CHECK(o.state == SHARP_EDGE_EDGE || o.state == SHARP_EDGE_TEXTURE, "cfa %d s %.1f: state %d", cfa,
                      ss[k], o.state);
                CHECK(std::isfinite(o.s_hat) && o.s_hat > 0.5 * ss[k] && o.s_hat < 1.6 * ss[k],
                      "cfa %d s %.1f: s_hat %.3f out of range", cfa, ss[k], o.s_hat);
                CHECK(o.s_hat > prev_s, "cfa %d: s_hat must rise with s (%.3f after %.3f)", cfa, o.s_hat, prev_s);
                CHECK(o.x_e < prev_x, "cfa %d: x_e must fall with s", cfa);
                CHECK(o.se > 0.0 && o.se < 1.0 && o.blocks >= 4, "cfa %d s %.1f: se %.3f blocks %d", cfa, ss[k], o.se,
                      o.blocks);
                prev_s = o.s_hat;
                prev_x = o.x_e;
            }
        }
    }

    // ---- the null: noise only gives no edge
    {
        int nonnone = 0;
        for (int k = 0; k < 24; k++) {
            auto m = make_mosaic(224, 224, k & 3, -1.0, 0.0, 0.0, 500u + k);
            sharp_raw_edge_width o = run(m, 224, 224, k & 3);
            if (o.state != SHARP_EDGE_NONE) nonnone++;
            CHECK(std::isnan(o.x_e) || o.state == SHARP_EDGE_EDGE || o.state == SHARP_EDGE_TEXTURE, "NaN contract");
        }
        CHECK(nonnone <= 1, "pure noise: %d of 24 windows gave a state other than none", nonnone);
    }

    // ---- saturation: a clipped half is left out of the zone, the edge in the clean half still reads
    {
        auto m = make_mosaic(240, 240, 0, 1.5, 0.0, 14000.0, 21u, 14400.0);
        sharp_raw_edge_width o = run(m, 240, 240, 0);
        CHECK(o.sat_px > 0, "saturated half: sat_px %d", o.sat_px);
        CHECK(o.zone_px > 0 && o.zone_px < (120 - 16) * (120 - 16) + 4000, "zone px %d", o.zone_px);
        auto flat = make_mosaic(240, 240, 0, -1.0, 0.0, 0.0, 22u);
        sharp_raw_edge_width f = run(flat, 240, 240, 0);
        CHECK(f.sat_px == 0 && f.zone_px == (119 - 16) * (119 - 16), "no saturation: sat %d zone %d", f.sat_px,
              f.zone_px);
    }

    // ---- a window with a stride and an odd size reads as its compact even crop
    {
        const int W = 237, H = 231; /* odd sizes: the last column and row are not used */
        auto big = make_mosaic(W, H, 1, 2.5, 0.8, 3000.0, 31u);
        sharp_raw_edge_width a = run(big, W, H, 1);
        std::vector<uint16_t> pad((size_t)(W + 9) * H, 7);
        for (int y = 0; y < H; y++) std::memcpy(&pad[(size_t)y * (W + 9)], &big[(size_t)y * W], W * sizeof(uint16_t));
        sharp_raw_edge_width b = run(pad, W, H, 1, W + 9);
        CHECK(same_reading(a, b), "stride must not change the reading");
        std::vector<uint16_t> crop((size_t)236 * 230);
        for (int y = 0; y < 230; y++) std::memcpy(&crop[(size_t)y * 236], &big[(size_t)y * W], 236 * sizeof(uint16_t));
        sharp_raw_edge_width c = run(crop, 236, 230, 1);
        CHECK(same_reading(a, c), "an odd window reads as its even crop");
    }

    // ---- every ISA path gives the same bits; the thread count and the order of calls change nothing
    {
        const int cur = t_get_isa();
        std::vector<std::vector<uint16_t>> ms;
        for (int k = 0; k < NCASES; k++)
            ms.push_back(make_mosaic(CASES[k].W, CASES[k].H, CASES[k].cfa, CASES[k].s, CASES[k].angle, CASES[k].amp,
                                     CASES[k].seed, CASES[k].clip));
        std::vector<sharp_raw_edge_width> ref;
        t_set_isa(SHARP_ISA_SCALAR);
        for (int k = 0; k < NCASES; k++) ref.push_back(run(ms[k], CASES[k].W, CASES[k].H, CASES[k].cfa));
        for (int isa = SHARP_ISA_AVX2; isa <= SHARP_ISA_AVX512; isa++) {
            if (!t_isa_available(isa)) continue;
            t_set_isa(isa);
            for (int k = 0; k < NCASES; k++) {
                sharp_raw_edge_width o = run(ms[k], CASES[k].W, CASES[k].H, CASES[k].cfa);
                CHECK(same_reading(o, ref[k]), "ISA %d differs from scalar on case '%s'", isa, CASES[k].name);
            }
        }
        // threads: each runs every case several times in its own order; all agree with the serial reading
        t_set_isa(cur >= 0 ? cur : -1);
        std::vector<int> bad(4, 0);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&, t]() {
                for (int rep = 0; rep < 6; rep++)
                    for (int k = 0; k < NCASES; k++) {
                        const int kk = (k + t + rep) % NCASES;
                        sharp_raw_edge_width o = run(ms[kk], CASES[kk].W, CASES[kk].H, CASES[kk].cfa);
                        if (!same_reading(o, ref[kk])) bad[t]++;
                    }
            });
        for (auto &x : th) x.join();
        for (int t = 0; t < 4; t++) CHECK(bad[t] == 0, "thread %d: %d readings differ from the serial ones", t, bad[t]);
    }

    // ---- parity with the numpy reference
    for (int k = 0; k < NCASES; k++) {
        const Case &c = CASES[k];
        const Golden &g = GOLDEN[k];
        auto m = make_mosaic(c.W, c.H, c.cfa, c.s, c.angle, c.amp, c.seed, c.clip);
        sharp_raw_edge_width o = run(m, c.W, c.H, c.cfa);
        CHECK(o.state == g.state && o.core == g.core && o.zone_px == g.zone_px && o.sat_px == g.sat_px,
              "golden '%s': state %d/%d core %d/%d zone %d/%d sat %d/%d", c.name, o.state, g.state, o.core, g.core,
              o.zone_px, g.zone_px, o.sat_px, g.sat_px);
        if (g.state == SHARP_EDGE_EDGE || g.state == SHARP_EDGE_TEXTURE) {
            auto rel = [](double a, double b) { return std::fabs(a - b) / std::max(std::fabs(b), 1e-12); };
            CHECK(rel(o.x_e, g.x_e) < 1e-9 && rel(o.s_hat, g.s_hat) < 1e-9 && rel(o.se, g.se) < 1e-9,
                  "golden '%s': x_e %.12g/%.12g s_hat %.12g/%.12g se %.12g/%.12g", c.name, o.x_e, g.x_e, o.s_hat,
                  g.s_hat, o.se, g.se);
        }
    }

    if (fails) {
        printf("rawedge_test: %d FAILED\n", fails);
        return 1;
    }
    printf("rawedge_test: OK\n");
    return 0;
}
