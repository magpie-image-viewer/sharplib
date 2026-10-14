/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for RAW Edge Width heat (sharp_raw_mosaic_heat_edge): the scalars equal the scored reading bit for bit (the
 * scored code runs with a trace), the core points lie in the blocks that hold them, the blocks' band px and energies
 * are consistent, a short buffer only truncates, a null count-only call, argument errors, all CFA phases, strided
 * windows, the struct id and the noise-only null. */
#include "abi_compat.h"
#include "sharp/heatedge.h"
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

bool eq(double x, double y) { return (std::isnan(x) && std::isnan(y)) || x == y; }

} // namespace

int main()
{
    CHECK(sharp_struct_size(SHARP_STRUCT_HEAT_EDGE) == (int32_t)sizeof(sharp_heat_edge), "struct size");
    CHECK(SHARP_STRUCT_HEAT_EDGE == 47, "struct id");
    struct Case {
        int W, H, cfa;
        double s, angle, amp;
        uint32_t seed;
    };
    const Case cases[] = {{224, 224, 0, 1.0, 0.4, 3000.0, 11u},
                          {240, 208, 1, 2.0, 1.1, 2500.0, 12u},
                          {256, 256, 2, 3.5, -0.7, 3500.0, 13u},
                          {300, 240, 3, 6.0, 2.0, 4000.0, 14u},
                          {224, 224, 0, -1.0, 0.0, 0.0, 16u}};
    for (const Case &c : cases) {
        auto m = make_mosaic(c.W, c.H, c.cfa, c.s, c.angle, c.amp, c.seed);
        ic_image img = t_cfa_u16(m.data(), c.W, c.H, c.W);
        sharp_raw_edge_width w;
        CHECK(sharp_raw_mosaic_edge_width(&img, c.cfa, kBlackV, kObVar, kShot, kWhite, &w) == IC_OK, "scored call");
        sharp_heat_edge h;
        std::memset(&h, 0, sizeof(h));
        CHECK(sharp_raw_mosaic_heat_edge(&img, c.cfa, kBlackV, kObVar, kShot, kWhite, nullptr, 0, nullptr, 0, &h) ==
                  IC_OK,
              "count-only call");
        CHECK(h.version == SHARP_HEATEDGE_VERSION && h.block_px == 32, "version %d", h.version);
        CHECK(h.state == w.state && h.core == w.core && h.zone_px == w.zone_px && h.sat_px == w.sat_px &&
                  h.blocks == w.blocks && eq(h.share, w.share) && eq(h.x_e, w.x_e) && eq(h.s_hat, w.s_hat) &&
                  eq(h.se, w.se) && eq(h.p, w.p) && eq(h.t, w.t),
              "scalars differ from the scored reading (s %.1f)", c.s);
        CHECK(h.points_written == 0 && h.blocks_written == 0, "count-only writes nothing");
        CHECK(h.origin_x == (1 - (c.cfa & 1)) && h.origin_y == ((c.cfa >> 1) & 1), "origin %d %d", h.origin_x,
              h.origin_y);
        if (c.s < 0) {
            CHECK(h.state == SHARP_EDGE_NONE && h.core == 0 && h.blocks == 0, "noise only: no band");
            continue;
        }
        CHECK(h.state == SHARP_EDGE_EDGE && h.core >= 20 && h.blocks >= 4, "edge s %.1f: state %d", c.s, h.state);
        std::vector<sharp_heat_edge_point> pts((size_t)h.core);
        std::vector<sharp_heat_edge_block> bl((size_t)h.blocks);
        sharp_heat_edge f;
        CHECK(sharp_raw_mosaic_heat_edge(&img, c.cfa, kBlackV, kObVar, kShot, kWhite, pts.data(), h.core, bl.data(),
                                         h.blocks, &f) == IC_OK,
              "full call");
        CHECK(f.points_written == h.core && f.blocks_written == h.blocks, "written %d %d", f.points_written,
              f.blocks_written);
        CHECK(eq(f.x_e, w.x_e), "x_e of the full call");
        int solved = 0, bad_block = 0, bad_in = 0;
        std::vector<int> n_in((size_t)h.blocks, 0);
        for (const auto &p : pts) {
            if (p.block < 0 || p.block >= h.blocks) {
                bad_block++;
                continue;
            }
            n_in[(size_t)p.block]++;
            const auto &b = bl[(size_t)p.block];
            if (p.x < b.x0 || p.x >= b.x0 + 32 || p.y < b.y0 || p.y >= b.y0 + 32) bad_in++;
            if ((p.x - f.origin_x) % 2 || (p.y - f.origin_y) % 2) bad_in++;
        }
        CHECK(bad_block == 0 && bad_in == 0, "core px outside their block: %d %d", bad_block, bad_in);
        double esum[3] = {0, 0, 0};
        for (int k = 0; k < h.blocks; k++) {
            const auto &b = bl[(size_t)k];
            CHECK(b.band_px >= 1 && b.band_px <= 256, "band px %d", b.band_px);
            CHECK(n_in[(size_t)k] <= b.band_px, "more core px than band px in block %d", k);
            CHECK((b.x0 - f.origin_x) % 32 == 0 && (b.y0 - f.origin_y) % 32 == 0, "block origin");
            if (b.status == SHARP_HEAT_EDGE_BLOCK_SOLVED) {
                solved++;
                CHECK(std::isfinite(b.log2_s) && std::isfinite(b.p), "solved block values");
            } else CHECK(std::isnan(b.log2_s), "unsolved block value");
            for (int q = 0; q < 3; q++) esum[q] += b.energy[q];
        }
        CHECK(solved > 0, "no solved block");
        /* the energies of the whole reading are the sums of the blocks: ln(E_f / E_m) of the sums gives a blur of the
         * same order as s_hat (loose: the step table and the exponent are applied in the scored solve) */
        CHECK(esum[0] > esum[1] && esum[1] > esum[2] && esum[2] > 0, "summed energies out of order");
        /* a short buffer truncates */
        sharp_heat_edge_point p2[3];
        sharp_heat_edge_block b2[2];
        sharp_heat_edge t;
        CHECK(sharp_raw_mosaic_heat_edge(&img, c.cfa, kBlackV, kObVar, kShot, kWhite, p2, 3, b2, 2, &t) == IC_OK,
              "short buffers");
        CHECK(t.points_written == 3 && t.blocks_written == 2 && t.core == h.core && t.blocks == h.blocks &&
                  p2[2].x == pts[2].x && b2[1].x0 == bl[1].x0,
              "truncation keeps the first elements");
        /* a strided window reads the same */
        std::vector<uint16_t> wide((size_t)(c.W + 7) * c.H, 0);
        for (int y = 0; y < c.H; y++) std::memcpy(&wide[(size_t)y * (c.W + 7)], &m[(size_t)y * c.W], (size_t)c.W * 2);
        ic_image simg = t_cfa_u16(wide.data(), c.W, c.H, c.W + 7);
        sharp_heat_edge sh;
        CHECK(sharp_raw_mosaic_heat_edge(&simg, c.cfa, kBlackV, kObVar, kShot, kWhite, nullptr, 0, nullptr, 0, &sh) ==
                  IC_OK,
              "strided");
        CHECK(eq(sh.x_e, w.x_e) && sh.core == w.core, "strided differs");
    }
    {
        auto m = make_mosaic(224, 224, 0, 2.0, 0.5, 3000.0, 3u);
        ic_image img = t_cfa_u16(m.data(), 224, 224, 224);
        sharp_heat_edge h;
        sharp_heat_edge_point p;
        CHECK(sharp_raw_mosaic_heat_edge(&img, 0, kBlackV, kObVar, kShot, kWhite, nullptr, 0, nullptr, 0, nullptr) ==
                  IC_E_ARG,
              "null out");
        CHECK(sharp_raw_mosaic_heat_edge(&img, 0, kBlackV, kObVar, kShot, kWhite, nullptr, 4, nullptr, 0, &h) ==
                  IC_E_ARG,
              "null buffer with capacity");
        CHECK(sharp_raw_mosaic_heat_edge(&img, 0, kBlackV, kObVar, kShot, kWhite, &p, -1, nullptr, 0, &h) == IC_E_ARG,
              "negative capacity");
        CHECK(sharp_raw_mosaic_heat_edge(&img, 0, kBlackV, kObVar, 0.0, kWhite, nullptr, 0, nullptr, 0, &h) == IC_E_ARG,
              "a = 0");
        CHECK(sharp_raw_mosaic_heat_edge(nullptr, 0, kBlackV, kObVar, kShot, kWhite, nullptr, 0, nullptr, 0, &h) ==
                  IC_E_ARG,
              "null window");
        auto sm = make_mosaic(64, 64, 0, 2.0, 0.5, 3000.0, 2u);
        ic_image simg = t_cfa_u16(sm.data(), 64, 64, 64);
        CHECK(sharp_raw_mosaic_heat_edge(&simg, 0, kBlackV, kObVar, kShot, kWhite, nullptr, 0, nullptr, 0, &h) ==
                  IC_E_SMALL,
              "small window");
    }
    printf(fails ? "heatedge_test: %d FAILED\n" : "heatedge_test: all passed\n", fails);
    return fails ? 1 : 0;
}
