/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for the Heat Box maps (sharp_heatbox_*): struct ids, AF Box Edges (the tile list gives the scored es_q75 bit for
 * bit, and the scored scalars of sharp_measure are unchanged), RAW Noise (blocks give the scored noise_sigma bit for
 * bit), RAW Detail (the tile sums add up to the scored cross-spectrum sums of sharp_raw_lum_features to float
 * rounding, for several window sizes, CFA phases and tile sizes), capacity and argument errors. */
#include "abi_compat.h"
#include "sharp/heatbox.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

/* a scene of random cosines with 1 / f amplitudes (frequencies up to 0.3 cycles per px), values in about 0 .. 1 */
struct Scene {
    double fx[60], fy[60], ph[60], am[60], tot = 0;
    explicit Scene(uint32_t seed)
    {
        Rng r(seed);
        for (int k = 0; k < 60; k++) {
            fx[k] = (r.uni() - 0.5) * 0.6;
            fy[k] = (r.uni() - 0.5) * 0.6;
            ph[k] = r.uni() * 2 * PI;
            const double f = std::max(std::hypot(fx[k], fy[k]), 0.01);
            am[k] = 1.0 / f;
            tot += 1.0 / (f * f) / 2;
        }
    }
    double at(int x, int y) const
    {
        double s = 0;
        for (int k = 0; k < 60; k++) s += am[k] * std::cos(2 * PI * (fx[k] * x + fy[k] * y) + ph[k]);
        return 0.5 + 0.5 * s / std::sqrt(tot) / 2.0;
    }
};

std::vector<uint8_t> make_grey(int W, int H, uint32_t seed)
{
    Scene sc(seed);
    Rng rng(seed + 7);
    std::vector<uint8_t> g((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            /* hard-edged squares on a textured ground: gives gradients that qualify tiles */
            double v = 90 + 120 * sc.at(x, y) + (((x / 37 + y / 41) & 1) ? 30 : 0) + 2.5 * rng.gauss();
            g[(size_t)y * W + x] = (uint8_t)std::min(250.0, std::max(5.0, v));
        }
    return g;
}

std::vector<uint16_t> make_mosaic(int W, int H, int cfa, uint32_t seed)
{
    Scene sc(seed);
    Rng rng(seed + 3);
    std::vector<uint16_t> m((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != ((cfa >> 1) & 1), dc = (x & 1) != (cfa & 1);
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;
            const double m0 = 2048 + 1500.0 * gain * sc.at(x, y);
            m[(size_t)y * W + x] = (uint16_t)std::max(0.0, m0 + std::sqrt(2.0 * (m0 - 2048) + 30.0) * rng.gauss());
        }
    return m;
}

} // namespace

int main()
{
    CHECK(sharp_struct_size(SHARP_STRUCT_HEATBOX_EDGES) == (int32_t)sizeof(sharp_heatbox_edges), "edges struct size");
    CHECK(sharp_struct_size(SHARP_STRUCT_HEATBOX_DETAIL) == (int32_t)sizeof(sharp_heatbox_detail),
          "detail struct size");
    CHECK(sharp_struct_size(SHARP_STRUCT_HEATBOX_NOISE) == (int32_t)sizeof(sharp_heatbox_noise), "noise struct size");
    CHECK(SHARP_STRUCT_HEATBOX_EDGES == 44 && SHARP_STRUCT_HEATBOX_DETAIL == 45 && SHARP_STRUCT_HEATBOX_NOISE == 46,
          "struct ids 44, 45, 46");

    /* ---- AF Box Edges and RAW Noise on a grey image, at two sizes (the second has a box inside the image) */
    for (int cs = 0; cs < 2; cs++) {
        const int W = cs ? 640 : 520, H = cs ? 480 : 400;
        auto g = make_grey(W, H, 11 + (uint32_t)cs);
        ic_image im = t_grey_u8(g.data(), W, H, W);
        ic_box box = cs ? ic_box{70, 40, 590, 440} : ic_box{0, 0, W, H};
        sharp_features f;
        CHECK(sharp_measure(&im, &box, 800.0f, &f) == IC_OK, "sharp_measure");

        /* sharp_measure_tile: 160 px is sharp_measure bit for bit; other tiles read, repeat and refuse bad sizes */
        {
            sharp_features t160, t120, t120b, t240;
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 160, &t160) == IC_OK, "measure_tile 160");
            CHECK(memcmp(&t160.es_q75, &f.es_q75, sizeof(float)) == 0 &&
                      memcmp(&t160.es_q50, &f.es_q50, sizeof(float)) == 0 &&
                      memcmp(&t160.es_max, &f.es_max, sizeof(float)) == 0 && t160.tiles == f.tiles &&
                      memcmp(&t160.noise_sigma, &f.noise_sigma, sizeof(float)) == 0,
                  "measure_tile 160 equals sharp_measure");
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 120, &t120) == IC_OK, "measure_tile 120");
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 120, &t120b) == IC_OK, "measure_tile 120 again");
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 240, &t240) == IC_OK, "measure_tile 240");
            CHECK(memcmp(&t120.es_q75, &t120b.es_q75, sizeof(float)) == 0, "measure_tile repeats");
            CHECK(std::isfinite(t120.es_q75) && t120.tiles > 0, "tile 120 reads (es_q75 %g, tiles %d)", t120.es_q75,
                  t120.tiles);
            CHECK(std::isfinite(t240.es_q75) || t240.tiles == 0, "tile 240 reading");
            CHECK(sharp_measure(&im, &box, 800.0f, &t160) == IC_OK &&
                      memcmp(&t160.es_q75, &f.es_q75, sizeof(float)) == 0,
                  "sharp_measure unchanged after tile calls");
            /* sharp_measure_tiles: out is sharp_measure's, es_q75[i] is sharp_measure_tile's at tiles[i], bit for bit */
            {
                const int32_t tl[3] = {120, 240, 96};
                float q[3] = {0, 0, 0};
                sharp_features o;
                sharp_features r[3];
                CHECK(sharp_measure_tiles(&im, &box, 800.0f, tl, 3, &o, q) == IC_OK, "measure_tiles");
                CHECK(memcmp(&o.es_q75, &f.es_q75, sizeof(float)) == 0 &&
                          memcmp(&o.es_n75, &f.es_n75, sizeof(float)) == 0 &&
                          memcmp(&o.noise_sigma, &f.noise_sigma, sizeof(float)) == 0 && o.tiles == f.tiles,
                      "measure_tiles out equals sharp_measure");
                for (int i = 0; i < 3; i++) {
                    CHECK(sharp_measure_tile(&im, &box, 800.0f, tl[i], &r[i]) == IC_OK, "measure_tile %d", tl[i]);
                    CHECK(memcmp(&q[i], &r[i].es_q75, sizeof(float)) == 0, "measure_tiles es_q75 tile %d: %.9g vs %.9g",
                          tl[i], q[i], r[i].es_q75);
                }
                CHECK(sharp_measure_tiles(&im, &box, 800.0f, nullptr, 0, &o, nullptr) == IC_OK, "measure_tiles none");
                const int32_t bad[1] = {150};
                CHECK(sharp_measure_tiles(&im, &box, 800.0f, bad, 1, &o, q) != IC_OK, "measure_tiles tile 150 refused");
            }
            /* sharp_measure_tiles_nf: NULL and an all-zero floor give sharp_measure_tiles bit for bit (out and es_q75); a
             * floor above every range leaves no tile (NaN), out unchanged; a negative or NaN floor is refused */
            {
                const int32_t tl[2] = {120, 240};
                float q0[2], q1[2], q2[2], q3[2];
                sharp_features o0, o1, o2, o3;
                const int hw = (W + 1) / 2, hh = (H + 1) / 2;
                std::vector<float> zv((size_t)hw * hh, 0.0f), hv((size_t)hw * hh, 1000.0f), bv((size_t)hw * hh, 0.0f);
                ic_image zero = {zv.data(), hw, hh, (ptrdiff_t)hw, IC_F32, IC_GREY};
                ic_image high = {hv.data(), hw, hh, (ptrdiff_t)hw, IC_F32, IC_GREY};
                ic_image bad = {bv.data(), hw, hh, (ptrdiff_t)hw, IC_F32, IC_GREY};
                ic_image small = {zv.data(), hw - 1, hh, (ptrdiff_t)hw, IC_F32, IC_GREY};
                CHECK(sharp_measure_tiles(&im, &box, 800.0f, tl, 2, &o0, q0) == IC_OK, "tiles for nf");
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o1, q1, nullptr) == IC_OK, "nf null");
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o2, q2, &zero) == IC_OK, "nf zero");
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o3, q3, &high) == IC_OK, "nf high");
                CHECK(memcmp(q0, q1, sizeof(q0)) == 0 && memcmp(q0, q2, sizeof(q0)) == 0, "nf null / zero equal tiles");
                o0.ms = o1.ms = o2.ms = o3.ms = 0.0f; /* wall time */
                CHECK(memcmp(&o0, &o1, sizeof(o0)) == 0 && memcmp(&o0, &o2, sizeof(o0)) == 0 &&
                          memcmp(&o0, &o3, sizeof(o0)) == 0,
                      "nf out equals sharp_measure_tiles");
                CHECK(std::isnan(q3[0]) && std::isnan(q3[1]), "nf high floor: no tile (%g, %g)", q3[0], q3[1]);
                bv[7] = -1.0f;
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o3, q3, &bad) != IC_OK, "nf negative refused");
                bv[7] = NAN;
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o3, q3, &bad) != IC_OK, "nf NaN refused");
                CHECK(sharp_measure_tiles_nf(&im, &box, 800.0f, tl, 2, &o3, q3, &small) != IC_OK,
                      "nf short map refused");
                /* sharp_measure_tiles_tp: taper 0 is nf bit for bit; a taper leaves out unchanged and every tile finite
                 * where nf has one; an alpha outside 0..1 or a w_min of 0 is refused */
                float q4[2], q5[2];
                sharp_features o4, o5;
                CHECK(sharp_measure_tiles_tp(&im, &box, 800.0f, tl, 2, &o4, q4, &zero, 0.0f, 0.15f) == IC_OK, "tp off");
                CHECK(memcmp(q2, q4, sizeof(q2)) == 0, "tp off equals nf tiles");
                CHECK(sharp_measure_tiles_tp(&im, &box, 800.0f, tl, 2, &o5, q5, &zero, 0.25f, 0.15f) == IC_OK, "tp on");
                o4.ms = o5.ms = 0.0f;
                CHECK(memcmp(&o2, &o4, sizeof(o2)) == 0, "tp off out equals nf");
                CHECK(memcmp(&o4, &o5, sizeof(o4)) == 0, "tp out unchanged by the taper");
                CHECK(std::isfinite(q5[0]) == std::isfinite(q2[0]) && std::isfinite(q5[1]) == std::isfinite(q2[1]),
                      "tp tiles finite where nf has them (%g %g vs %g %g)", q5[0], q5[1], q2[0], q2[1]);
                CHECK(sharp_measure_tiles_tp(&im, &box, 800.0f, tl, 2, &o5, q5, nullptr, 1.5f, 0.15f) != IC_OK,
                      "tp alpha 1.5 refused");
                CHECK(sharp_measure_tiles_tp(&im, &box, 800.0f, tl, 2, &o5, q5, nullptr, 0.25f, 0.0f) != IC_OK,
                      "tp w_min 0 refused");
            }
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 150, &t120) != IC_OK, "tile 150 refused");
            CHECK(sharp_measure_tile(&im, &box, 800.0f, 16, &t120) != IC_OK, "tile 16 refused");
        }
        std::vector<sharp_heatbox_edge_tile> tiles(256);
        sharp_heatbox_edges e;
        ic_status rc = sharp_heatbox_edge_map(&im, &box, 800.0f, &e, tiles.data(), (int32_t)tiles.size());
        CHECK(rc == IC_OK, "edge_map rc %d", (int)rc);
        CHECK(e.n_tiles > 0 && e.n_qualified > 0 && e.n_qualified <= e.n_tiles, "tile counts %d %d", e.n_tiles,
              e.n_qualified);
        CHECK(std::isfinite(f.es_q75), "the frame has a scored es_q75");
        CHECK(memcmp(&e.es_q75, &f.es_q75, sizeof(float)) == 0, "recomputed es_q75 %.9g equals sharp_measure %.9g",
              e.es_q75, f.es_q75);
        CHECK(memcmp(&e.es_q75_scored, &f.es_q75, sizeof(float)) == 0, "debug-kernel es_q75 equals sharp_measure");
        CHECK(memcmp(&e.es_q50, &f.es_q50, sizeof(float)) == 0, "es_q50 equal");
        CHECK(memcmp(&e.es_max, &f.es_max, sizeof(float)) == 0, "es_max equal");
        CHECK(e.n_qualified == f.tiles, "n_qualified %d equals features.tiles %d", e.n_qualified, f.tiles);
        int nq = 0;
        bool inside = true;
        for (int i = 0; i < e.n_tiles; i++) {
            const auto &t = tiles[(size_t)i];
            nq += t.qualified;
            CHECK((t.qualified == 1) == std::isfinite(t.value), "qualified flag and value agree, tile %d", i);
            inside = inside && t.x0 >= box.x0 && t.y0 >= box.y0 && t.x1 <= box.x1 && t.y1 <= box.y1 && t.x1 > t.x0 &&
                     t.y1 > t.y0;
        }
        CHECK(nq == e.n_qualified, "flags count");
        CHECK(inside, "every tile rectangle lies inside the box");
        /* capacity: count out, short buffer is an argument error, a zero capacity is a count query */
        sharp_heatbox_edges e2;
        rc = sharp_heatbox_edge_map(&im, &box, 800.0f, &e2, tiles.data(), 1);
        CHECK(rc == IC_E_ARG && e2.n_tiles == e.n_tiles, "short buffer: rc %d, n_tiles %d", (int)rc, e2.n_tiles);
        rc = sharp_heatbox_edge_map(&im, &box, 800.0f, &e2, nullptr, 0);
        CHECK(rc == IC_E_ARG && e2.n_tiles == e.n_tiles, "count query");

        std::vector<sharp_heatbox_noise_block> blocks(4096);
        sharp_heatbox_noise nz;
        rc = sharp_heatbox_noise_map(&im, &box, 800.0f, &nz, blocks.data(), (int32_t)blocks.size());
        CHECK(rc == IC_OK, "noise_map rc %d", (int)rc);
        CHECK(std::isfinite(f.noise_sigma), "scored noise_sigma finite");
        CHECK(memcmp(&nz.noise_sigma, &f.noise_sigma, sizeof(float)) == 0,
              "recomputed noise_sigma %.9g equals scored %.9g", nz.noise_sigma, f.noise_sigma);
        CHECK(memcmp(&nz.noise_sigma_scored, &f.noise_sigma, sizeof(float)) == 0,
              "debug-kernel noise_sigma equals scored");
        int used = 0;
        for (int i = 0; i < nz.n_blocks; i++) {
            used += blocks[(size_t)i].used;
            CHECK(!(blocks[(size_t)i].used && blocks[(size_t)i].clipped), "a used block is not clipped");
            CHECK(!blocks[(size_t)i].used || blocks[(size_t)i].range <= nz.range_thr, "used blocks are flat");
        }
        CHECK(used == nz.n_used && used > 0, "used blocks %d", used);
        CHECK(nz.blocks_x * nz.blocks_y == nz.n_blocks, "block grid");
        rc = sharp_heatbox_noise_map(&im, &box, 800.0f, &nz, blocks.data(), 3);
        CHECK(rc == IC_E_ARG, "short block buffer");
    }

    /* ---- RAW Detail: the tile sums equal the scored band sums */
    const double black[4] = {2048.0, 2049.5, 2046.0, 2048.5}, obv[4] = {28.0, 30.0, 31.0, 29.0};
    const double iso_t[2] = {100.0, 25600.0}, a_t[2] = {0.9, 14.0};
    sharp_raw_noise table = {2, iso_t, a_t};
    const int sizes[3][2] = {{512, 384}, {420, 340}, {302, 255}}; /* the last has odd sides */
    for (int s = 0; s < 3; s++)
        for (int cfa = 0; cfa < 4; cfa++) {
            const int W = sizes[s][0], H = sizes[s][1];
            auto m = make_mosaic(W, H, cfa, 5 + (uint32_t)s * 4 + (uint32_t)cfa);
            ic_image im = {m.data(), W, H, W, IC_U16, IC_CFA_RGGB};
            sharp_rawfeat rf;
            CHECK(sharp_raw_lum_features(&im, cfa, black, obv, 3200.0, &table, 1, &rf) == IC_OK, "lum_features");
            const int tile = s == 0 ? 64 : (s == 1 ? 100 : 48);
            std::vector<sharp_heatbox_detail_tile> tl(400);
            sharp_heatbox_detail d;
            ic_status rc =
                sharp_heatbox_detail_map(&im, cfa, black, obv, 3200.0, &table, tile, &d, tl.data(), (int32_t)tl.size());
            CHECK(rc == IC_OK, "detail_map rc %d", (int)rc);
            double sb = 0, sr = 0, sh = 0;
            for (int i = 0; i < d.n_tiles; i++) {
                sb += tl[(size_t)i].s_b2;
                sr += tl[(size_t)i].s_ref;
                sh += tl[(size_t)i].w2_share;
            }
            CHECK(std::fabs(sb - d.s_b2) <= 1e-12 * std::fabs(d.s_b2) &&
                      std::fabs(sr - d.s_ref) <= 1e-12 * std::fabs(d.s_ref),
                  "the struct sums are the tile sums");
            CHECK(std::fabs(sh - 1.0) < 1e-12, "window shares add to 1 (%.15g)", sh);
            const double eb = std::fabs(d.s_b2 - rf.s_b2) / std::fabs(rf.s_b2);
            const double er = std::fabs(d.s_ref - rf.s_ref) / std::fabs(rf.s_ref);
            CHECK(eb < 2e-4 && er < 2e-4, "size %d cfa %d: rel diff S_B2 %.3g, S_REF %.3g", s, cfa, eb, er);
            CHECK(d.n_b2 == rf.n_b2 && d.n_ref == rf.n_ref, "cell counts %g %g vs %g %g", d.n_b2, d.n_ref, rf.n_b2,
                  rf.n_ref);
            CHECK(std::fabs(d.lum_r2post - rf.lum_r2post) < 2e-4 && std::fabs(d.lum_z2_log10 - rf.lum_z2_log10) < 2e-4,
                  "lum values %.9g %.9g vs %.9g %.9g", d.lum_r2post, d.lum_z2_log10, rf.lum_r2post, rf.lum_z2_log10);
            CHECK(std::fabs(d.w2 - rf.w2) < 1e-6 * rf.w2, "window energy");
            if (cfa == 0 && s == 0)
                printf("detail parity: rel diff S_B2 %.3g S_REF %.3g, r2post %.3g z2 %.3g\n", eb, er,
                       std::fabs(d.lum_r2post - rf.lum_r2post), std::fabs(d.lum_z2_log10 - rf.lum_z2_log10));
            /* capacity */
            sharp_heatbox_detail d2;
            rc = sharp_heatbox_detail_map(&im, cfa, black, obv, 3200.0, &table, tile, &d2, tl.data(), 1);
            CHECK(rc == IC_E_ARG && d2.n_tiles == d.n_tiles, "short tile buffer");
        }
    {
        std::vector<uint16_t> m(6 * 6, 2100);
        ic_image im = {m.data(), 6, 6, 6, IC_U16, IC_CFA_RGGB};
        sharp_heatbox_detail d;
        sharp_heatbox_detail_tile t[4];
        CHECK(sharp_heatbox_detail_map(&im, 0, black, obv, 100.0, &table, 8, &d, t, 4) == IC_E_SMALL, "small window");
        std::vector<uint16_t> m2(64 * 64, 2100);
        ic_image im2 = {m2.data(), 64, 64, 64, IC_U16, IC_CFA_RGGB};
        CHECK(sharp_heatbox_detail_map(&im2, 0, black, obv, 100.0, &table, 9, &d, t, 4) == IC_E_ARG, "odd tile");
        CHECK(sharp_heatbox_detail_map(&im2, 4, black, obv, 100.0, &table, 8, &d, t, 4) == IC_E_ARG, "bad cfa");
        CHECK(sharp_heatbox_detail_map(&im2, 0, black, obv, 100.0, nullptr, 8, &d, t, 4) == IC_E_ARG, "null table");
    }
    if (fails) {
        printf("%d check(s) failed\n", fails);
        return 1;
    }
    printf("heatbox_test: all passed\n");
    return 0;
}
