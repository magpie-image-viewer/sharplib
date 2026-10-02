/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the RAW denoiser (sharp_raw_denoise_grey): perfect reconstruction without a
 * filter, the noise-model calibration on pure model noise (kappa near 1, cross-spectra near 0), a lower
 * error against the clean scene after filtering, agreement of the ISA paths and of the thread counts,
 * the documented defaults, row strides and the argument checks. */
#include "sharp.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

static uint32_t rng = 11u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}
static double gauss()
{
    double s = 0;
    for (int i = 0; i < 12; i++) s += (urand() & 0xffff) / 65536.0;
    return s - 6.0;
}

static const double kPi = 3.14159265358979323846;
static const double kBlack[4] = {512, 511, 513, 512};
static const double kGain[4] = {2.0, 1.0, 1.0, 1.6};
static const double kOb[4] = {9.0, 8.0, 8.5, 9.5};

static int plane_of(int y, int x, int cfa)
{
    const int rr = (y & 1) == ((cfa >> 1) & 1), rc = (x & 1) == (cfa & 1);
    return (rr && rc) ? 0 : rr ? 1 : rc ? 2 : 3;
}

/* neutral scene v(y, x) (grey DN after gain): shading, a soft edge and fine stripes */
static double scene(int y, int x, int W, int H)
{
    const double edge = 1.0 / (1.0 + std::exp(-(x - 0.4 * W + 0.3 * (y - H / 2.0)) / 1.2));
    return 400 + 1.5 * x + 1.0 * y + 1200 * edge + 150 * std::sin(2 * kPi * 0.07 * x + 0.02 * y);
}

/* raw mosaic of the scene (or of a flat level when flat > 0), with model noise a * mean + ob per plane */
static std::vector<uint16_t> mosaic(int W, int H, int cfa, double a, double flat, std::vector<double> *clean)
{
    std::vector<uint16_t> m((size_t)W * H);
    if (clean) clean->assign((size_t)W * H, 0.0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int p = plane_of(y, x, cfa);
            const double v = flat > 0 ? flat : scene(y, x, W, H);
            const double raw = v / kGain[p];
            if (clean) (*clean)[(size_t)y * W + x] = v;
            const double sd = std::sqrt(a * raw + kOb[p]);
            const double d = kBlack[p] + raw + sd * gauss();
            m[(size_t)y * W + x] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(d)));
        }
    return m;
}

static int run(const std::vector<uint16_t> &m, int W, int H, int cfa, double iso, const sharp_dn_params *p, int threads,
               std::vector<float> &out, sharp_dn_info *info)
{
    out.assign((size_t)W * H, -1.0f);
    return sharp_raw_denoise_grey(m.data(), W, H, W, cfa, kBlack, kGain, kOb, iso, nullptr, p, threads, out.data(), W,
                                  info);
}

int main()
{
    CHECK(sharp_denoise_version() == SHARP_DENOISE_VERSION, "version");
    const double iso = 6400;
    const double a = sharp_raw_noise_a(iso, nullptr);

    /* perfect reconstruction: no filter, plane means kept, interior equals the grey mosaic */
    for (int cfa = 0; cfa < 4; cfa++) {
        const int W = 224, H = 160;
        std::vector<uint16_t> m = mosaic(W, H, cfa, a, 0, nullptr);
        sharp_dn_params p;
        sharp_dn_params_default(&p);
        p.gain = SHARP_DN_GAIN_ID;
        p.dc = 1;
        std::vector<float> out;
        sharp_dn_info info;
        const int rc = run(m, W, H, cfa, iso, &p, 1, out, &info);
        CHECK(rc == SHARP_OK, "pr rc %d", rc);
        CHECK(info.tiles_x == 6 && info.tiles_y == 4, "tiles %d x %d", info.tiles_x, info.tiles_y);
        double err = 0;
        for (int y = 32; y < H - 32; y++)
            for (int x = 32; x < W - 32; x++) {
                const int pl = plane_of(y, x, cfa);
                const double g = std::max((double)m[(size_t)y * W + x] - kBlack[pl], 0.0) * kGain[pl];
                err = std::max(err, std::fabs(out[(size_t)y * W + x] - g) / std::max(1.0, g));
            }
        CHECK(err < 1e-6, "pr cfa %d rel err %g", cfa, err);
    }

    /* pure model noise on a flat field: kappa near 1, cross-spectra near 0, P / N near 1 */
    {
        const int W = 640, H = 512;
        std::vector<uint16_t> m = mosaic(W, H, 0, a, 1500, nullptr);
        std::vector<float> out;
        sharp_dn_info info;
        const int rc = run(m, W, H, 0, iso, nullptr, 0, out, &info);
        CHECK(rc == SHARP_OK, "flat rc %d", rc);
        CHECK(std::fabs(info.kappa - 1.0) < 0.03, "kappa %g", info.kappa);
        /* rings 0-3 lose some noise power to the per-tile plane-mean removal; check 4-11 */
        for (int r = 4; r < 12; r++) {
            CHECK(std::fabs(info.ring_c[r]) < 0.1, "ring %d C/N %g", r, info.ring_c[r]);
            CHECK(std::fabs(info.ring_c12[r]) < 0.1, "ring %d C12/N %g", r, info.ring_c12[r]);
            CHECK(std::fabs(info.ring_p[r] - 1.0) < 0.1, "ring %d P/N %g", r, info.ring_p[r]);
        }
        /* the output is nearly flat: its noise far below the input's */
        double s = 0, s2 = 0, n = 0;
        for (int y = 64; y < H - 64; y++)
            for (int x = 64; x < W - 64; x++) {
                const double v = out[(size_t)y * W + x];
                s += v;
                s2 += v * v;
                n += 1;
            }
        const double sd = std::sqrt(std::max(0.0, s2 / n - (s / n) * (s / n)));
        const double sd_in = std::sqrt(a * 1500 + 8.0);   /* green plane, gain 1 */
        CHECK(std::fabs(s / n - 1500) < 3 && sd < 0.3 * sd_in, "flat mean %g sd %g (input %g)", s / n, sd, sd_in);
    }

    /* the filter moves the image toward the clean scene */
    {
        const int W = 384, H = 320;
        std::vector<double> clean;
        std::vector<uint16_t> m = mosaic(W, H, 3, a, 0, &clean);
        std::vector<float> out, ref;
        const int rc = run(m, W, H, 3, iso, nullptr, 1, out, nullptr);
        CHECK(rc == SHARP_OK, "scene rc %d", rc);
        double e_in = 0, e_out = 0;
        for (int y = 32; y < H - 32; y++)
            for (int x = 32; x < W - 32; x++) {
                const int pl = plane_of(y, x, 3);
                const double g = std::max((double)m[(size_t)y * W + x] - kBlack[pl], 0.0) * kGain[pl];
                const double c = clean[(size_t)y * W + x];
                e_in += (g - c) * (g - c);
                e_out += (out[(size_t)y * W + x] - c) * (out[(size_t)y * W + x] - c);
            }
        CHECK(e_out < 0.5 * e_in, "rmse in %g out %g", std::sqrt(e_in), std::sqrt(e_out));

        /* thread counts: bit-identical */
        for (int t : {2, 5, 0}) {
            std::vector<float> o2;
            run(m, W, H, 3, iso, nullptr, t, o2, nullptr);
            CHECK(o2 == out, "threads %d differ", t);
        }
        /* ISA paths: equal within float rounding */
        const int isa0 = sharp_get_isa();
        for (int isa = 0; isa < 3; isa++) {
            if (!sharp_isa_available(isa)) continue;
            sharp_set_isa(isa);
            std::vector<float> o2;
            run(m, W, H, 3, iso, nullptr, 1, o2, nullptr);
            double d = 0;
            for (size_t i = 0; i < o2.size(); i++) d = std::max(d, (double)std::fabs(o2[i] - out[i]));
            CHECK(d < 1e-2, "isa %s max diff %g", sharp_isa_name(isa), d);
        }
        sharp_set_isa(isa0);

        /* every estimator and gain form runs and stays finite */
        for (int est = 0; est < 4; est++)
            for (int gn = 0; gn < 4; gn++) {
                sharp_dn_params p;
                sharp_dn_params_default(&p);
                p.est = est;
                p.gain = gn;
                p.mono = (est + gn) & 1;
                p.smooth = gn % 3;
                p.k_sig = 0.5 * est;
                p.sectors = 1 + 3 * gn;
                std::vector<float> o2;
                const int r2 = run(m, W, H, 3, iso, &p, 1, o2, nullptr);
                bool fin = r2 == SHARP_OK;
                for (float v : o2) fin = fin && std::isfinite(v);
                CHECK(fin, "est %d gain %d rc %d", est, gn, r2);
            }
    }

    /* the documented defaults (include/sharp.h, docs/API.md): Magpie's display panel relies on them */
    {
        sharp_dn_params p;
        sharp_dn_params_default(&p);
        CHECK(p.est == SHARP_DN_EST_GRB && p.gain == SHARP_DN_GAIN_MODEL && p.mono == 0 && p.smooth == 1 &&
                  p.calib == 1 && p.dc == 0 && p.sectors == 8 && p.k_sig == 0 && p.nscale == 1 &&
                  std::fabs(p.taper - 0.06) < 1e-12 && p.wmin == 0,
              "defaults");
    }

    /* row strides: a window inside a wider mosaic, written to a wider output buffer, gives the same pixels,
     * and the output's padding columns are left alone */
    {
        const int W = 256, H = 192, PW = W + 37, OW = W + 11;
        std::vector<uint16_t> m = mosaic(W, H, 1, a, 0, nullptr);
        std::vector<uint16_t> big((size_t)PW * H, 0);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) big[(size_t)y * PW + x] = m[(size_t)y * W + x];
        std::vector<float> ref, o((size_t)OW * H, -7.0f);
        CHECK(run(m, W, H, 1, iso, nullptr, 1, ref, nullptr) == SHARP_OK, "stride ref");
        const int rc = sharp_raw_denoise_grey(big.data(), W, H, PW, 1, kBlack, kGain, kOb, iso, nullptr, nullptr, 1,
                                              o.data(), OW, nullptr);
        CHECK(rc == SHARP_OK, "stride rc %d", rc);
        bool same = true, pad = true;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) same = same && o[(size_t)y * OW + x] == ref[(size_t)y * W + x];
            for (int x = W; x < OW; x++) pad = pad && o[(size_t)y * OW + x] == -7.0f;
        }
        CHECK(same, "strided output differs");
        CHECK(pad, "output padding written");
    }

    /* argument checks */
    {
        std::vector<uint16_t> m = mosaic(96, 96, 0, a, 800, nullptr);
        std::vector<float> out((size_t)96 * 96);
        sharp_dn_info info;
        CHECK(sharp_raw_denoise_grey(m.data(), 62, 96, 96, 0, kBlack, kGain, kOb, iso, nullptr, nullptr, 1, out.data(),
                                     96, &info) == SHARP_E_SMALL,
              "small");
        sharp_dn_params p;
        sharp_dn_params_default(&p);
        p.sectors = 0;
        CHECK(sharp_raw_denoise_grey(m.data(), 96, 96, 96, 0, kBlack, kGain, kOb, iso, nullptr, &p, 1, out.data(), 96,
                                     &info) == SHARP_E_ARG,
              "sectors 0");
        const double g0[4] = {1, 0, 1, 1};
        CHECK(sharp_raw_denoise_grey(m.data(), 96, 96, 96, 0, kBlack, g0, kOb, iso, nullptr, nullptr, 1, out.data(), 96,
                                     &info) == SHARP_E_ARG,
              "gain 0");
        CHECK(sharp_raw_denoise_grey(m.data(), 96, 96, 96, 4, kBlack, kGain, kOb, iso, nullptr, nullptr, 1, out.data(),
                                     96, &info) == SHARP_E_ARG,
              "cfa 4");
        CHECK(sharp_raw_denoise_grey(m.data(), 96, 96, 96, 0, kBlack, kGain, kOb, iso, nullptr, nullptr, 1, nullptr, 96,
                                     &info) == SHARP_E_ARG,
              "out NULL");
    }

    if (fails) {
        printf("denoise_test: %d failure(s)\n", fails);
        return 1;
    }
    printf("denoise_test: ok\n");
    return 0;
}
