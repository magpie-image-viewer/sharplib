/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests for Spectral Cutoff (sharp_raw_cutoff): argument checks, the struct id, the too-small and no-signal states,
 * a scene blurred by a disc of known diameter D (the reading falls as D grows, sits at 0.25 while the disc MTF's first zero 1.22 / D
 * is past Nyquist, and stays at or under that zero), the pure-noise null, the Hermitian halves (the radial bin counts add up to the half plane
 * only, once), all four CFA phases (the half-pixel phase correction has the right sign: the reading does not depend
 * on which sites are G1 and G2), a strided window, a mask on the sharp or the blurred half, and threads. */
#include "abi_compat.h"
#include "sharp/rawcutoff.h"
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

/* MTF of a disc of diameter D sensor px at f cycles per sensor px: 2 J1(x) / x, x = pi D f */
double disc_mtf(double D, double f)
{
    const double x = PI * D * f;
    if (x < 1e-9) return 1.0;
    return 2.0 * std::cyl_bessel_j(1.0, x) / x;
}

/* A scene of K random cosines (frequencies up to 0.25 cycles per sensor px, so nothing aliases; amplitude 1 / f times
 * the disc MTF), sampled at the sensor position of every photosite. `diam` (disc diameter) may differ for the left
 * and right half of the window (x >= W / 2 uses diam2). Mean `level`, contrast `contrast` of the unblurred scene's
 * standard deviation, plus noise of variance a m + b per photosite. diam < 0: noise alone. */
struct Scene {
    static const int K = 500;
    double fx[K], fy[K], ph[K], a1[K], a2[K];
    double norm;
    Scene(uint32_t seed, double diam, double diam2)
    {
        Rng rng(seed);
        double tot = 0;
        for (int k = 0; k < K; k++) {
            const double f = 0.004 + 0.246 * rng.uni(), th = PI * rng.uni();
            fx[k] = f * std::cos(th);
            fy[k] = f * std::sin(th);
            ph[k] = rng.uni() * 2 * PI;
            a1[k] = diam < 0 ? 0.0 : disc_mtf(diam, f) / f;
            a2[k] = diam2 < 0 ? 0.0 : disc_mtf(diam2, f) / f;
            tot += 1.0 / (f * f) / 2;
        }
        norm = std::sqrt(tot);
    }
};

std::vector<uint16_t> make_mosaic(int W, int H, int cfa, const Scene &sc, double level, double contrast, uint32_t seed)
{
    std::vector<uint16_t> m((size_t)W * H);
    Rng rng(seed ^ 0x9e3779b9u);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const double *am = x < W / 2 ? sc.a1 : sc.a2;
            double v = 0;
            for (int k = 0; k < Scene::K; k++) v += am[k] * std::cos(2 * PI * (sc.fx[k] * x + sc.fy[k] * y) + sc.ph[k]);
            const double mean = level + contrast * level * v / sc.norm;
            const double var = kShot * std::max(mean, 0.0) + kRead;
            const double s = mean + std::sqrt(var) * rng.gauss() + kBlack;
            m[(size_t)y * W + x] = (uint16_t)std::min(std::max(s, 0.0), 16383.0);
        }
    (void)cfa; /* the scene is sampled at the sensor position whatever the CFA: the phase only decides G1 and G2 */
    return m;
}

ic_image img_of(std::vector<uint16_t> &m, int W, int H, ptrdiff_t stride) { return t_cfa_u16(m.data(), W, H, stride); }

double read_cut(std::vector<uint16_t> &m, int W, int H, int cfa, sharp_raw_cutoff_result *o = nullptr,
                const uint8_t *mask = nullptr, ptrdiff_t sm = 0)
{
    ic_image img = img_of(m, W, H, W);
    sharp_raw_cutoff_result r;
    ic_status rc = sharp_raw_cutoff(&img, cfa, kBlackV, kShot, kRead, mask, sm, &r);
    CHECK(rc == IC_OK, "status %d", (int)rc);
    if (o) *o = r;
    return r.cut_i;
}

} // namespace

/* the spec's test vectors (eagle's cutoff-spec-ref.py --dump DIR: Vn_g1.bin, Vn_g2.bin float64 240 x 240 plane px,
 * Vn_expected.json): rebuilt as an RGGB mosaic scaled by 14 (z does not depend on the scale; the rounding to integers
 * is then 0.02 DN of the original) with black 0; f_cut_i within 1e-4 relative and the same run length */
int run_vectors(const char *dir)
{
    const int h = 240, w = 240, W = 2 * w, H = 2 * h;
    const double kScale = 14.0, zeros[4] = {0, 0, 0, 0};
    for (int v = 1; v <= 3; v++) {
        char p1[512], p2[512], pj[512];
        snprintf(p1, sizeof p1, "%s/V%d_g1.bin", dir, v);
        snprintf(p2, sizeof p2, "%s/V%d_g2.bin", dir, v);
        snprintf(pj, sizeof pj, "%s/V%d_expected.json", dir, v);
        std::vector<double> g1((size_t)h * w), g2((size_t)h * w);
        FILE *f1 = fopen(p1, "rb"), *f2 = fopen(p2, "rb"), *fj = fopen(pj, "rb");
        if (!f1 || !f2 || !fj) {
            printf("cannot open the vectors in %s\n", dir);
            return 2;
        }
        CHECK(fread(g1.data(), 8, g1.size(), f1) == g1.size() && fread(g2.data(), 8, g2.size(), f2) == g2.size(),
              "read");
        char js[512] = {0};
        CHECK(fread(js, 1, sizeof js - 1, fj) > 0, "json");
        fclose(f1), fclose(f2), fclose(fj);
        const char *a = strstr(js, "\"f_cut_i\": "), *k = strstr(js, "\"k\": ");
        const double want = a ? atof(a + 11) : -1;
        const int wk = k ? atoi(k + 5) : -1;
        std::vector<uint16_t> m((size_t)W * H, 0);
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++) {
                m[(size_t)(2 * i) * W + 2 * j + 1] = (uint16_t)std::lround(g1[(size_t)i * w + j] * kScale); /* G1 */
                m[(size_t)(2 * i + 1) * W + 2 * j] = (uint16_t)std::lround(g2[(size_t)i * w + j] * kScale); /* G2 */
            }
        ic_image img = img_of(m, W, H, W);
        sharp_raw_cutoff_result r;
        CHECK(sharp_raw_cutoff(&img, 0, zeros, kShot, kRead, nullptr, 0, &r) == IC_OK, "status");
        const double rel = std::fabs(r.cut_i - want) / want;
        printf("V%d: cut_i %.6f expected %.6f rel %.2e  run %d (k %d)\n", v, r.cut_i, want, rel, r.run_bins, wk);
        CHECK(rel < 1e-4, "V%d cut_i %.6f vs %.6f", v, r.cut_i, want);
        CHECK(r.run_bins + 2 == wk, "V%d run %d vs k %d", v, r.run_bins, wk);
    }
    printf(fails ? "vectors: %d FAILED\n" : "vectors: all passed\n", fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc == 3 && std::string(argv[1]) == "vec") return run_vectors(argv[2]);
    CHECK(sharp_struct_size(SHARP_STRUCT_RAW_CUTOFF) == (int32_t)sizeof(sharp_raw_cutoff_result), "struct size");

    const int W = 256, H = 256;
    Scene sharp(11, 0.0, 0.0);
    auto base = make_mosaic(W, H, 0, sharp, 3000.0, 0.5, 1u);

    // ---- argument errors
    {
        ic_image img = img_of(base, W, H, W);
        sharp_raw_cutoff_result o;
        CHECK(sharp_raw_cutoff(nullptr, 0, kBlackV, kShot, kRead, nullptr, 0, &o) == IC_E_ARG, "null window");
        CHECK(sharp_raw_cutoff(&img, 0, kBlackV, kShot, kRead, nullptr, 0, nullptr) == IC_E_ARG, "null out");
        CHECK(sharp_raw_cutoff(&img, 4, kBlackV, kShot, kRead, nullptr, 0, &o) == IC_E_ARG, "cfa 4");
        CHECK(sharp_raw_cutoff(&img, 0, nullptr, kShot, kRead, nullptr, 0, &o) == IC_E_ARG, "null black");
        const double bad[4] = {kBlack, std::nan(""), kBlack, kBlack};
        CHECK(sharp_raw_cutoff(&img, 0, bad, kShot, kRead, nullptr, 0, &o) == IC_E_ARG, "nan black");
        const uint8_t one = 1;
        CHECK(sharp_raw_cutoff(&img, 0, kBlackV, kShot, kRead, &one, 0, &o) == IC_E_ARG, "mask stride 0");
        // the noise line is not used: NaN is fine
        CHECK(sharp_raw_cutoff(&img, 0, kBlackV, std::nan(""), std::nan(""), nullptr, 0, &o) == IC_OK, "nan a b");
    }

    // ---- too small: a plane under 32 samples a side, a mask under 32 x 32 plane px
    {
        auto small = make_mosaic(62, 256, 0, sharp, 3000.0, 0.5, 2u);
        sharp_raw_cutoff_result o;
        read_cut(small, 62, 256, 0, &o);
        CHECK(o.state == SHARP_CUT_TOO_SMALL && std::isnan(o.cut_i), "narrow window state %d", o.state);
        std::vector<uint8_t> mk((size_t)(W / 2) * (H / 2), 0);
        for (int i = 0; i < 20; i++)
            for (int j = 0; j < 20; j++) mk[(size_t)i * (W / 2) + j] = 1; /* 400 px */
        read_cut(base, W, H, 0, &o, mk.data(), W / 2);
        CHECK(o.state == SHARP_CUT_TOO_SMALL, "small mask state %d", o.state);
    }

    // ---- disc blur at known diameters: the reading falls as D grows and stays under the MTF's first zero
    {
        const double Ds[] = {1.5, 3.0, 6.0, 8.0, 12.0};
        double prev = 1.0;
        for (double D : Ds) {
            Scene sc(11, D, D);
            auto m = make_mosaic(W, H, 0, sc, 3000.0, 0.5, 3u);
            sharp_raw_cutoff_result o;
            const double c = read_cut(m, W, H, 0, &o);
            const double zero = 1.22 / D;
            printf("disc D=%5.1f  cut_i %.4f  cut_run %.4f  first zero %.4f  state %d  run %d  z_low %.1f\n", D, c,
                   o.cut_run, zero, o.state, o.run_bins, o.z_low);
            CHECK(o.state == SHARP_CUT_OK, "D=%g state %d", D, o.state);
            CHECK(c < prev || (prev >= 0.25 && c >= 0.25), "D=%g: cut_i %.4f not under the previous %.4f", D, c, prev);
            if (zero > 0.26)
                CHECK(c == 0.25, "D=%g: the first zero is past Nyquist, cut_i %.4f should read 0.25", D, c);
            CHECK(c <= std::min(zero, 0.25) + 0.02, "D=%g: cut_i %.4f above the first zero %.4f", D, c, zero);
            CHECK(c >= 0.7 * std::min(zero, 0.25), "D=%g: cut_i %.4f far below the first zero %.4f", D, c, zero);
            CHECK(o.cut_i >= o.cut_run - 1e-12 && o.cut_i <= o.cut_run + 0.25 / SHARP_CUT_BINS + 1e-12,
                  "D=%g: cut_i between cut_run and the next bin edge", D);
            prev = c;
        }
    }

    // ---- pure noise: z is about N(0, 1) per bin; bin 2 passes z >= 3 in about 0.1 % of the draws
    {
        Scene none(5, -1.0, -1.0);
        int nosig = 0;
        double zs = 0, zq = 0;
        int nz = 0;
        for (uint32_t s = 1; s <= 24; s++) {
            auto m = make_mosaic(W, H, 0, none, 3000.0, 0.5, 100 + s);
            sharp_raw_cutoff_result o;
            read_cut(m, W, H, 0, &o);
            nosig += o.state == SHARP_CUT_NO_SIGNAL;
            for (int k = 2; k < SHARP_CUT_BINS; k++) zs += o.z[k], zq += o.z[k] * o.z[k], nz++;
            CHECK(std::fabs(o.cut_i - 0.5 * (2.5 * 0.25 / SHARP_CUT_BINS)) < 1e-12 || o.state == SHARP_CUT_OK,
                  "no-signal value");
        }
        const double zm = zs / nz, zv = zq / nz - zm * zm;
        printf("noise only: %d / 24 no-signal, z mean %.3f var %.3f\n", nosig, zm, zv);
        CHECK(nosig >= 22, "noise-only no-signal count %d", nosig);
        CHECK(std::fabs(zm) < 0.15 && zv > 0.7 && zv < 1.6, "noise z mean %.3f var %.3f", zm, zv);
    }

    // ---- Hermitian halves: the bins counted are the half plane fx > 0, fy != 0, f <= 0.25, once
    {
        sharp_raw_cutoff_result o;
        read_cut(base, W, H, 0, &o);
        const int h = H / 2, w = W / 2;
        long half = 0, full = 0;
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++) {
                const double fy = (i < (h + 1) / 2 ? i : i - h) * (1.0 / h),
                             fx = (j < (w + 1) / 2 ? j : j - w) * (1.0 / w);
                if (fy == 0.0 || fx == 0.0 || !(std::hypot(fy, fx) / 2.0 <= 0.25)) continue;
                full++;
                if (fx > 0.0) half++;
            }
        long got = 0;
        for (int k = 0; k < SHARP_CUT_BINS; k++) got += o.n[k];
        printf("hermitian: counted %ld, half plane %ld, full plane %ld\n", got, half, full);
        CHECK(got == half, "counted %ld bins, half plane has %ld", got, half);
        CHECK(2 * got == full, "half %ld is not half of the full plane %ld", got, full);
    }

    // ---- all four CFA phases read the same scene alike (G1 and G2 swap places; the phase correction must follow)
    {
        double c[4];
        for (int cfa = 0; cfa < 4; cfa++) {
            Scene sc(11, 8.0, 8.0);
            auto m = make_mosaic(W, H, cfa, sc, 3000.0, 0.5, 7u);
            sharp_raw_cutoff_result o;
            c[cfa] = read_cut(m, W, H, cfa, &o);
            CHECK(o.state == SHARP_CUT_OK, "cfa %d state %d", cfa, o.state);
        }
        printf("cfa phases: %.4f %.4f %.4f %.4f\n", c[0], c[1], c[2], c[3]);
        CHECK(c[0] < 0.2, "cfa 0 reads %.4f for an 8 px disc", c[0]);
        for (int cfa = 1; cfa < 4; cfa++)
            CHECK(std::fabs(c[cfa] - c[0]) < 0.02, "cfa %d reads %.4f against %.4f", cfa, c[cfa], c[0]);
    }

    // ---- a strided window reads the same as the packed one
    {
        Scene sc(11, 3.0, 3.0);
        auto m = make_mosaic(W, H, 0, sc, 3000.0, 0.5, 9u);
        const int S = W + 24;
        std::vector<uint16_t> wide((size_t)S * H, 7);
        for (int y = 0; y < H; y++) std::memcpy(&wide[(size_t)y * S], &m[(size_t)y * W], W * sizeof(uint16_t));
        ic_image a = img_of(m, W, H, W), b = img_of(wide, W, H, S);
        sharp_raw_cutoff_result ra, rb;
        CHECK(sharp_raw_cutoff(&a, 0, kBlackV, kShot, kRead, nullptr, 0, &ra) == IC_OK, "packed");
        CHECK(sharp_raw_cutoff(&b, 0, kBlackV, kShot, kRead, nullptr, 0, &rb) == IC_OK, "strided");
        CHECK(ra.cut_i == rb.cut_i, "strided %.12f vs packed %.12f", rb.cut_i, ra.cut_i);
    }

    // ---- a mask on the sharp left half reads higher than one on the blurred right half
    {
        Scene sc(11, 1.5, 12.0);
        auto m = make_mosaic(W, H, 0, sc, 3000.0, 0.5, 13u);
        const int h = H / 2, w = W / 2;
        std::vector<uint8_t> left((size_t)h * w, 0), right((size_t)h * w, 0), all((size_t)h * w, 1);
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++)
                (j < w / 2 - 2 ? left : right)[(size_t)i * w + j] = j < w / 2 - 2 || j >= w / 2 + 2;
        sharp_raw_cutoff_result ol, orr, oa;
        const double cl = read_cut(m, W, H, 0, &ol, left.data(), w);
        const double cr = read_cut(m, W, H, 0, &orr, right.data(), w);
        const double ca = read_cut(m, W, H, 0, &oa, all.data(), w);
        printf("mask: left (sharp) %.4f  right (blur) %.4f  all-ones %.4f\n", cl, cr, ca);
        CHECK(ol.state == SHARP_CUT_OK && orr.state == SHARP_CUT_OK, "mask states %d %d", ol.state, orr.state);
        CHECK(cl > cr + 0.03, "sharp half %.4f not above blurred half %.4f", cl, cr);
    }

    // ---- threads: the call keeps no state
    {
        Scene sc(11, 3.0, 3.0);
        auto m = make_mosaic(W, H, 0, sc, 3000.0, 0.5, 21u);
        const double ref = read_cut(m, W, H, 0);
        std::vector<double> got(4, -1.0);
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&, t]() {
                ic_image img = img_of(m, W, H, W);
                sharp_raw_cutoff_result r;
                for (int k = 0; k < 5; k++) sharp_raw_cutoff(&img, 0, kBlackV, kShot, kRead, nullptr, 0, &r);
                got[t] = r.cut_i;
            });
        for (auto &t : th) t.join();
        for (int t = 0; t < 4; t++) CHECK(got[t] == ref, "thread %d reads %.12f, single %.12f", t, got[t], ref);
    }

    printf(fails ? "rawcutoff_test: %d FAILED\n" : "rawcutoff_test: all passed\n", fails);
    return fails ? 1 : 0;
}
