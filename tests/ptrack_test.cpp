/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the Point Runner (src/ptrack_core.cpp: sharp_ptrack_*): a synthetic burst panned by a known shift per
 * frame is followed by the H3 and M2 carries and by Leapfrog Steering over candidates (one near the truth that needs
 * the NCC refine, one far decoy with a lower score); every ISA path and a threaded run give the same points to the
 * last bit; hostile arguments return an error. */
#include "abi_compat.h"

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

static const int NF = 8;
static const int G2W = 512, G2H = 512; // the 1/2 grey; the 1/4 grey is half of it, the full frame twice
static const double FULLW = 2.0 * G2W;
static const double SX = 3.0, SY = -2.0; // pan per frame, 1/2 grey px

static double tex(double x, double y)
{
    double v = 0;
    static const double f[6][3] = {{0.071, 0.043, 0.3}, {0.033, 0.091, 1.1}, {0.123, 0.017, 2.0},
                                   {0.051, 0.137, 0.7}, {0.191, 0.083, 2.9}, {0.011, 0.029, 1.7}};
    for (int i = 0; i < 6; i++)
        v += std::sin(f[i][0] * x + f[i][1] * y + f[i][2]) * std::cos(f[i][1] * x - f[i][0] * y);
    return 128 + 20 * v;
}

int main()
{
    std::vector<std::vector<uint8_t>> g2(NF), g4(NF);
    std::vector<ic_image> i2(NF), i4(NF);
    std::vector<const ic_image *> p2(NF), p4(NF);
    for (int k = 0; k < NF; k++) {
        g2[k].resize((size_t)G2W * G2H);
        for (int y = 0; y < G2H; y++)
            for (int x = 0; x < G2W; x++)
                g2[k][(size_t)y * G2W + x] = (uint8_t)std::fmin(255.0, std::fmax(0.0, tex(x - SX * k, y - SY * k)));
        g4[k].resize((size_t)(G2W / 2) * (G2H / 2));
        for (int y = 0; y < G2H / 2; y++)
            for (int x = 0; x < G2W / 2; x++) {
                const uint8_t *a = &g2[k][(size_t)(2 * y) * G2W + 2 * x];
                g4[k][(size_t)y * (G2W / 2) + x] = (uint8_t)((a[0] + a[1] + a[G2W] + a[G2W + 1] + 2) / 4);
            }
        i2[k] = t_grey_u8(g2[k].data(), G2W, G2H, G2W);
        i4[k] = t_grey_u8(g4[k].data(), G2W / 2, G2H / 2, G2W / 2);
        p2[k] = &i2[k];
        p4[k] = &i4[k];
    }
    std::vector<double> pan((size_t)NF * 2);
    for (int k = 0; k < NF; k++) {
        pan[(size_t)k * 2] = k ? 2 * SX : 0;
        pan[(size_t)k * 2 + 1] = k ? 2 * SY : 0;
    }
    const double x0 = 500, y0 = 520; // full px
    auto truth = [&](int k, double *t) {
        t[0] = x0 + 2 * SX * k;
        t[1] = y0 + 2 * SY * k;
    };

    /* candidates: frame j has one near the truth (needs the refine) and a decoy; frame 0 none */
    std::vector<sharp_ptrack_cand> cand;
    std::vector<int32_t> off(NF + 1, 0);
    std::vector<double> src((size_t)NF * 2);
    std::vector<uint8_t> coast(NF, 0);
    for (int j = 1; j < NF; j++) {
        double t[2];
        truth(j, t);
        cand.push_back({t[0] + 5.0, t[1] - 4.0, 0.8, 0, 0});
        cand.push_back({t[0] + 300.0, t[1] + 200.0, 0.7, 0, 0});
        off[j + 1] = (int32_t)cand.size();
        src[(size_t)j * 2] = t[0];
        src[(size_t)j * 2 + 1] = t[1];
    }
    off[1] = 0;
    for (int j = 1; j <= NF; j++)
        if (off[j] < off[j - 1]) off[j] = off[j - 1];

    std::vector<double> ref[3];
    const int isas[3] = {SHARP_ISA_SCALAR, SHARP_ISA_AVX2, SHARP_ISA_AVX512};
    for (int mode = 0; mode < 3; mode++) {
        for (int ii = 0; ii < 4; ii++) {
            const bool threaded = ii == 3;
            const int isa = threaded ? -1 : isas[ii];
            if (!threaded && !t_isa_available(isa)) continue;
            if (t_set_isa(isa) < 0) continue;
            sharp_ptrack_params pp;
            sharp_ptrack_params_default(&pp);
            pp.mode = mode;
            pp.prior = SHARP_PTRACK_PRIOR_H3;
            pp.threads = threaded ? 3 : 1;
            sharp_ptrack *h = nullptr;
            sharp_ptrack_times tm;
            ic_status rc = sharp_ptrack_open(p4.data(), p2.data(), NF, FULLW, pan.data(), nullptr, &pp, &h, &tm);
            CHECK(rc == IC_OK && h, "open mode %d isa %d: %d %s", mode, isa, (int)rc, sharp_last_error());
            if (!h) continue;
            sharp_ptrack_input in;
            std::memset(&in, 0, sizeof(in));
            in.k0 = 0;
            in.m = NF;
            in.x0 = x0;
            in.y0 = y0;
            in.cand = cand.data();
            in.cand_off = off.data();
            in.src_xy = src.data();
            in.src_coast = coast.data();
            std::vector<double> out((size_t)NF * 2);
            std::vector<uint8_t> fl(NF);
            rc = sharp_ptrack_run(h, &in, out.data(), fl.data(), &tm);
            CHECK(rc == IC_OK, "run mode %d: %d %s", mode, (int)rc, sharp_last_error());
            for (int k = 0; k < NF; k++) {
                double t[2];
                truth(k, t);
                const double e = std::hypot(out[(size_t)k * 2] - t[0], out[(size_t)k * 2 + 1] - t[1]);
                CHECK(e < 1.5, "mode %d isa %d frame %d: error %.3f px (%.2f, %.2f)", mode, isa, k, e,
                      out[(size_t)k * 2], out[(size_t)k * 2 + 1]);
            }
            if (mode == SHARP_PTRACK_MODE_LF) CHECK(tm.refines > 0 && tm.anchors > 1, "LF: no refine or anchor");
            CHECK(tm.klt_tracks >= 64, "only %d KLT tracks (the threaded track loop needs 64)", tm.klt_tracks);
            if (ref[mode].empty()) ref[mode] = out;
            else
                CHECK(std::memcmp(ref[mode].data(), out.data(), sizeof(double) * out.size()) == 0,
                      "mode %d: isa %d (threads %d) differs from the first path", mode, isa, pp.threads);
            /* hostile arguments */
            in.m = NF + 1;
            CHECK(sharp_ptrack_run(h, &in, out.data(), nullptr, nullptr) == IC_E_ARG, "m past the burst accepted");
            in.m = NF;
            in.x0 = NAN;
            CHECK(sharp_ptrack_run(h, &in, out.data(), nullptr, nullptr) == IC_E_ARG, "NaN seed accepted");
            sharp_ptrack_close(h);
        }
    }
    t_set_isa(-1);
    sharp_ptrack *h = nullptr;
    CHECK(sharp_ptrack_open(p4.data(), p2.data(), 1, FULLW, pan.data(), nullptr, nullptr, &h, nullptr) == IC_E_ARG,
          "one frame accepted");
    CHECK(sharp_ptrack_open(p4.data(), p2.data(), NF, FULLW, nullptr, nullptr, nullptr, &h, nullptr) == IC_E_ARG,
          "no pan accepted");
    CHECK(sharp_ptrack_params_default(nullptr) == IC_E_ARG, "null params accepted");
    printf(fails ? "ptrack_test: %d failures\n" : "ptrack_test: ok\n", fails);
    return fails ? 1 : 0;
}
