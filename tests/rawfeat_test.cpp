/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the RAW luminance features (sharp_raw_*): the band sums and features against a direct
 * full-resolution DFT of the zero-filled planes (the reference definition, Magpie field/rawfeat.py) for
 * every CFA phase and several window sizes (odd half-res sizes included), agreement of the ISA paths and
 * of the threaded transforms, the optical-black variance, the noise table and the argument checks. */
#include "abi_compat.h"
#include <algorithm>
#include <cmath>
#include <complex>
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

static uint32_t rng = 7u;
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

/* synthetic Bayer mosaic: black + per-colour gain x (smooth shading + a soft edge + fine stripes) + noise */
static std::vector<uint16_t> mosaic(int W, int H, int cfa, double noise_sd)
{
    std::vector<uint16_t> m((size_t)W * H);
    const int rr = cfa >> 1, rc = cfa & 1;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const int dr = (y & 1) != rr, dc = (x & 1) != rc;
            const double gain = (!dr && !dc) ? 0.55 : (dr && dc) ? 0.7 : 1.0;   /* R, B, G */
            const double edge = 1.0 / (1.0 + std::exp(-(x - 0.4 * W + 0.3 * (y - H / 2.0)) / 1.5));
            const double v = 300 + 2.0 * x + 1.5 * y + 900 * edge + 120 * std::sin(2 * kPi * 0.19 * x + 0.8 * y);
            double d = 2048 + gain * v + noise_sd * gauss();
            m[(size_t)y * W + x] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(d)));
        }
    return m;
}

struct Ref {
    double s_ref = 0, s_b2 = 0, n_ref = 0, n_b2 = 0, abs_ref = 0, abs_b2 = 0;
    double mean[4], w2 = 0;
};

/* direct separable 2-D DFT of a real H x W array */
static std::vector<std::complex<double>> dft2(const std::vector<double> &a, int H, int W)
{
    std::vector<std::complex<double>> t((size_t)H * W), o((size_t)H * W);
    for (int y = 0; y < H; y++)
        for (int k = 0; k < W; k++) {
            std::complex<double> s = 0;
            for (int x = 0; x < W; x++) {
                const double ang = -2 * kPi * (double)(((long long)k * x) % W) / W;
                s += a[(size_t)y * W + x] * std::complex<double>(std::cos(ang), std::sin(ang));
            }
            t[(size_t)y * W + k] = s;
        }
    for (int k = 0; k < W; k++)
        for (int ky = 0; ky < H; ky++) {
            std::complex<double> s = 0;
            for (int y = 0; y < H; y++) {
                const double ang = -2 * kPi * (double)(((long long)ky * y) % H) / H;
                s += t[(size_t)y * W + k] * std::complex<double>(std::cos(ang), std::sin(ang));
            }
            o[(size_t)ky * W + k] = s;
        }
    return o;
}

static Ref reference(const uint16_t *m, int W, int H, ptrdiff_t stride, int cfa, const double black[4])
{
    Ref r;
    H &= ~1;
    W &= ~1;
    std::vector<double> hy(H), hx(W);
    for (int i = 0; i < H; i++) hy[i] = 0.5 + 0.5 * std::cos(kPi * (1 - H + 2 * i) / (double)(H - 1));
    for (int i = 0; i < W; i++) hx[i] = 0.5 + 0.5 * std::cos(kPi * (1 - W + 2 * i) / (double)(W - 1));
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) r.w2 += (hy[y] * hx[x]) * (hy[y] * hx[x]);
    const int rr = cfa >> 1, rc = cfa & 1;
    const int pr[4] = {rr, rr, 1 - rr, 1 - rr}, pc[4] = {rc, 1 - rc, rc, 1 - rc};
    std::vector<double> g((size_t)H * W, 0.0), rb((size_t)H * W, 0.0);
    for (int p = 0; p < 4; p++) {
        double s = 0;
        int n = 0;
        for (int y = pr[p]; y < H; y += 2)
            for (int x = pc[p]; x < W; x += 2) {
                s += m[y * stride + x] - black[p];
                n++;
            }
        r.mean[p] = s / n;
        for (int y = pr[p]; y < H; y += 2)
            for (int x = pc[p]; x < W; x += 2)
                (p == 1 || p == 2 ? g : rb)[(size_t)y * W + x] =
                    (m[y * stride + x] - black[p] - r.mean[p]) * hy[y] * hx[x];
    }
    auto G = dft2(g, H, W), C = dft2(rb, H, W);
    for (int ky = 0; ky < H; ky++)
        for (int kx = 0; kx < W; kx++) {
            const double fy = (ky < H / 2 ? ky : ky - H) * (1.0 / H), fx = (kx < W / 2 ? kx : kx - W) * (1.0 / W);
            const double fr = std::hypot(fx, fy);
            const double X = std::real(G[(size_t)ky * W + kx] * std::conj(C[(size_t)ky * W + kx]));
            if (fr >= 0.05 && fr < 0.1) {
                r.s_ref += X;
                r.n_ref += 1;
                r.abs_ref += std::fabs(X);
            }
            if (fr >= 0.15 && fr < 0.25) {
                r.s_b2 += X;
                r.n_b2 += 1;
                r.abs_b2 += std::fabs(X);
            }
        }
    return r;
}

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static void check_features(const sharp_rawfeat &f, const Ref &r, const double ob[4], double a, const char *what)
{
    const double w24 = r.w2 / 4,
                 noise[4] = {(a * std::max(r.mean[0], 0.0) + ob[0]) * w24, (a * std::max(r.mean[1], 0.0) + ob[1]) * w24,
                             (a * std::max(r.mean[2], 0.0) + ob[2]) * w24,
                             (a * std::max(r.mean[3], 0.0) + ob[3]) * w24};
    const double vpb = (noise[1] + noise[2]) * (noise[0] + noise[3]);
    const double zr = r.s_ref / std::sqrt(std::max(vpb * r.n_ref, 1e-9));
    const double z2 = r.s_b2 / std::sqrt(std::max(vpb * r.n_b2, 1e-9));
    const double r2 = r.s_ref > 0 ? std::log10(std::max(r.s_b2, 1e-3 * std::fabs(r.s_ref)) / r.s_ref) : NAN;
    const double v =
        (1 / std::pow(std::max(z2, 0.3), 2) + 1 / std::pow(std::max(zr, 0.3), 2)) / std::pow(std::log(10.0), 2);
    const double post = ((std::isfinite(r2) ? r2 : -3.0) / v - 1.5 / 0.25) / (1 / v + 1 / 0.25);
    CHECK(f.n_ref == r.n_ref && f.n_b2 == r.n_b2, "%s cells %g %g vs %g %g", what, f.n_ref, f.n_b2, r.n_ref, r.n_b2);
    CHECK(near(f.s_ref, r.s_ref, 1e-6 * r.abs_ref), "%s s_ref %.12g vs %.12g", what, f.s_ref, r.s_ref);
    CHECK(near(f.s_b2, r.s_b2, 1e-6 * r.abs_b2), "%s s_b2 %.12g vs %.12g", what, f.s_b2, r.s_b2);
    for (int p = 0; p < 4; p++)
        CHECK(near(f.mean[p], r.mean[p], 1e-7 * std::fabs(r.mean[p]) + 1e-7), "%s mean %d", what, p);
    CHECK(near(f.w2, r.w2, 1e-6 * r.w2), "%s w2 %.12g vs %.12g", what, f.w2, r.w2);
    CHECK(near(f.z_ref, zr, 1e-5 * (1 + std::fabs(zr))) && near(f.z_b2, z2, 1e-5 * (1 + std::fabs(z2))),
          "%s z %g %g vs %g %g", what, f.z_ref, f.z_b2, zr, z2);
    CHECK(near(f.lum_r2post, post, 1e-5), "%s lum_r2post %.10g vs %.10g", what, f.lum_r2post, post);
    CHECK(near(f.lum_z2_log10, std::log10(std::max(z2, 0.3)), 1e-5), "%s lum_z2_log10 %.10g", what, f.lum_z2_log10);
    CHECK(std::isfinite(r2) ? near(f.r2, r2, 1e-5) : std::isnan(f.r2), "%s r2 %g vs %g", what, f.r2, r2);
}

int main()
{

    /* noise table (the caller's): interpolation, clamping, invalid tables, no built-in table */
    double ta[32];
    for (int k = 0; k < 13; k++) ta[k] = t_tab_a[k];
    CHECK(t_raw_noise_a(400, nullptr) == ta[0] && t_raw_noise_a(100, nullptr) == ta[0], "a at / below the table");
    CHECK(t_raw_noise_a(12800, nullptr) == ta[12] && t_raw_noise_a(51200, nullptr) == ta[12], "a above the table");
    CHECK(near(t_raw_noise_a(7200, nullptr), 0.5 * (ta[9] + ta[10]), 1e-12), "a interpolated");
    CHECK(std::isnan(t_raw_noise_a(NAN, nullptr)), "a of NaN");
    const double xi[2] = {100, 200}, xa[2] = {1, 3}, bad[2] = {200, 100};
    sharp_raw_noise tab = {2, xi, xa}, tbad = {2, bad, xa};
    CHECK(t_raw_noise_a(150, &tab) == 2.0 && t_raw_noise_a(50, &tab) == 1.0, "custom table");
    CHECK(std::isnan(t_raw_noise_a(150, &tbad)), "invalid table");
    {
        double v = 0;
        CHECK(sharp_raw_noise_a(800, nullptr, &v) == IC_E_ARG && std::isnan(v), "no table is an error");
    }

    /* features against the direct DFT, every CFA phase, even and odd half-res sizes, odd input sizes */
    const int sizes[][2] = {{64, 48}, {38, 50}, {94, 66}, {65, 49}, {16, 8}, {202, 118}};
    const double black[4] = {2047, 2048, 2049, 2046}, ob[4] = {30.5, 28.0, 29.1, 31.7};
    for (auto &sz : sizes)
        for (int cfa = 0; cfa < 4; cfa++) {
            const int W = sz[0], H = sz[1];
            auto m = mosaic(W, H, cfa, 6.0);
            char what[64];
            snprintf(what, sizeof what, "%dx%d cfa %d", W, H, cfa);
            sharp_rawfeat f;
            CHECK(t_raw_lum_features(m.data(), W, H, W, cfa, black, ob, 3200, nullptr, 1, &f) == 0, "%s call", what);
            CHECK(f.version == SHARP_RAWFEAT_VERSION && f.width == (W & ~1) && f.height == (H & ~1), "%s size", what);
            Ref r = reference(m.data(), W, H, W, cfa, black);
            check_features(f, r, ob, t_raw_noise_a(3200, nullptr), what);
            /* bottom-up rows (negative stride) give the mirrored window: same values with the flipped phase */
            if (H % 2 == 0) {
                std::vector<uint16_t> flip((size_t)W * H);
                for (int y = 0; y < H; y++)
                    std::copy(m.begin() + (size_t)y * W, m.begin() + (size_t)(y + 1) * W,
                              flip.begin() + (size_t)(H - 1 - y) * W);
                sharp_rawfeat g;
                CHECK(t_raw_lum_features(flip.data() + (size_t)(H - 1) * W, W, H, -(ptrdiff_t)W, cfa, black, ob, 3200,
                                         nullptr, 1, &g) == 0,
                      "%s negative stride", what);
                CHECK(near(g.s_b2, f.s_b2, 1e-6 * r.abs_b2) && near(g.lum_r2post, f.lum_r2post, 1e-6),
                      "%s negative stride values", what);
            }
        }

    /* a custom noise table and the iso interpolation reach the features */
    {
        auto m = mosaic(64, 48, 0, 6.0);
        sharp_rawfeat f;
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, 150, &tab, 1, &f) == 0 && f.a == 2.0,
              "custom table a %g", f.a);
        check_features(f, reference(m.data(), 64, 48, 64, 0, black), ob, 2.0, "custom table");
    }

    /* ISA paths and threads agree with the scalar single-thread result */
    {
        const int W = 612, H = 404; /* half-res 306 x 202 = 61812 samples: threads engage */
        auto m = mosaic(W, H, 1, 20.0);
        sharp_rawfeat ref, f;
        CHECK(t_set_isa(SHARP_ISA_SCALAR) == SHARP_ISA_SCALAR, "set scalar");
        CHECK(t_raw_lum_features(m.data(), W, H, W, 1, black, ob, 6400, nullptr, 1, &ref) == 0, "scalar");
        for (int isa = SHARP_ISA_SCALAR; isa <= SHARP_ISA_AVX512; isa++) {
            if (!t_isa_available(isa)) continue;
            CHECK(t_set_isa(isa) == isa, "set isa %d", isa);
            for (int th : {1, 0, 2, 4}) {
                CHECK(t_raw_lum_features(m.data(), W, H, W, 1, black, ob, 6400, nullptr, th, &f) == 0, "isa %d", isa);
                const double tol = isa == SHARP_ISA_SCALAR ? 0.0 : 1e-5;
                CHECK(near(f.s_b2, ref.s_b2, tol * std::fabs(ref.s_ref)) &&
                          near(f.s_ref, ref.s_ref, tol * std::fabs(ref.s_ref)),
                      "%s threads %d: s %.17g %.17g vs %.17g %.17g", sharp_isa_name(isa), th, f.s_ref, f.s_b2,
                      ref.s_ref, ref.s_b2);
                CHECK(near(f.lum_r2post, ref.lum_r2post, tol) && near(f.lum_z2_log10, ref.lum_z2_log10, tol),
                      "%s threads %d: features", sharp_isa_name(isa), th);
            }
        }
        t_set_isa(-1);
        auto m256 = mosaic(256, 256, 0, 10.0);
        sharp_rawfeat f256;
        t_raw_lum_features(m256.data(), 256, 256, 256, 0, black, ob, 6400, nullptr, 1, &f256);
        printf("rawfeat single-call 256x256 (1 thread): total=%.3f ms (fft=%.3f ms)\n", f256.total_ms, f256.fft_ms);
        printf("rawfeat single-call 612x404 (1 thread): total=%.3f ms (fft=%.3f ms)\n", ref.total_ms, ref.fft_ms);
    }

    /* optical-black variance: column means removed per plane, population variance */
    {
        const int W = 37, H = 21;
        std::vector<uint16_t> o((size_t)W * H);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                o[(size_t)y * W + x] = (uint16_t)(2048 + 3 * (x % 7) + 5 * gauss() + ((x & 1) ? 2 : 0));
        for (int cfa = 0; cfa < 4; cfa++) {
            double v[4];
            CHECK(t_raw_ob_variance(o.data(), W, H, W, cfa, v) == 0, "ob call");
            const int rr = cfa >> 1, rc = cfa & 1;
            const int pr[4] = {rr, rr, 1 - rr, 1 - rr}, pc[4] = {rc, 1 - rc, rc, 1 - rc};
            for (int p = 0; p < 4; p++) {
                double ss = 0;
                int cnt = 0;
                for (int x = pc[p]; x < W; x += 2) {
                    double s = 0;
                    int k = 0;
                    for (int y = pr[p]; y < H; y += 2) {
                        s += o[(size_t)y * W + x];
                        k++;
                    }
                    for (int y = pr[p]; y < H; y += 2) {
                        double d = o[(size_t)y * W + x] - s / k;
                        ss += d * d;
                        cnt++;
                    }
                }
                CHECK(near(v[p], ss / cnt, 1e-10 * ss / cnt), "ob cfa %d plane %d %g vs %g", cfa, p, v[p], ss / cnt);
            }
        }
    }

    /* arguments */
    {
        auto m = mosaic(64, 48, 0, 6.0);
        sharp_rawfeat f;
        const double nanb[4] = {NAN, 0, 0, 0};
        CHECK(t_raw_lum_features(nullptr, 64, 48, 64, 0, black, ob, 800, nullptr, 1, &f) == IC_E_ARG, "NULL win");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, 800, nullptr, 1, nullptr) == IC_E_ARG, "NULL out");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 63, 0, black, ob, 800, nullptr, 1, &f) == IC_E_ARG, "short stride");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 4, black, ob, 800, nullptr, 1, &f) == IC_E_ARG, "cfa 4");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, nanb, ob, 800, nullptr, 1, &f) == IC_E_ARG, "NaN black");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, nullptr, 800, nullptr, 1, &f) == IC_E_ARG, "NULL ob");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, 0, nullptr, 1, &f) == IC_E_ARG, "iso 0");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, NAN, nullptr, 1, &f) == IC_E_ARG, "iso NaN");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, 800, nullptr, -1, &f) == IC_OK,
              "threads -1 means all cores");
        CHECK(t_raw_lum_features(m.data(), 64, 48, 64, 0, black, ob, 800, &tbad, 1, &f) == IC_E_ARG, "bad table");
        CHECK(t_raw_lum_features(m.data(), 64, 7, 64, 0, black, ob, 800, nullptr, 1, &f) == IC_E_SMALL &&
                  f.width == 64 && f.height == 6 && std::isnan(f.lum_r2post) && std::isnan(f.lum_z2_log10),
              "small window");
        CHECK(t_raw_lum_features(m.data(), 9, 48, 64, 0, black, ob, 800, nullptr, 1, &f) == IC_OK && f.width == 8 &&
                  f.height == 48 && std::isfinite(f.lum_z2_log10),
              "9 px wide window uses 8");
        double v[4];
        CHECK(t_raw_ob_variance(m.data(), 1, 48, 64, 0, v) == IC_E_SMALL, "ob too narrow");
        CHECK(t_raw_ob_variance(m.data(), 64, 48, 64, -1, v) == IC_E_ARG, "ob cfa");
        CHECK(t_raw_ob_variance(m.data(), 64, 48, 64, 0, nullptr) == IC_E_ARG, "ob NULL out");
        {
            const ic_image wi = t_cfa_u16(m.data(), 64, 48, 64);
            CHECK(sharp_raw_lum_features(&wi, 0, black, ob, 800, nullptr, 1, &f) == IC_E_ARG, "NULL noise table");
        }
    }

    /* Frame Noise: a smooth ramp of signal, noise var = a m + b on every plane; a is recovered, the exclusion
     * rectangle removes tiles, clipped tiles are dropped, a small band is refused */
    {
        const int W = 1024, H = 768, cfa = 0;
        const double a_true = 6.0, b_true = 20.0, blk = 2048, white = 15000;
        std::vector<uint16_t> m((size_t)W * H);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const double s = 60 + 4000.0 * x / W + 800.0 * y / H;
                m[(size_t)y * W + x] = (uint16_t)std::round(blk + s + std::sqrt(a_true * s + b_true) * gauss());
            }
        const double bl4[4] = {blk, blk, blk, blk}, ob4[4] = {b_true, b_true, b_true, b_true};
        const ic_image im = t_cfa_u16(m.data(), W, H, W);
        sharp_noise_frame nf;
        CHECK(sharp_raw_noise_frame(&im, cfa, bl4, white, ob4, nullptr, &nf) == IC_OK && nf.status == SHARP_NF_OK,
              "noise frame call");
        CHECK(nf.version == SHARP_NOISE_FRAME_VERSION && nf.n_bins >= 3 && nf.n_tiles > 100, "noise frame stats");
        CHECK(near(nf.a, a_true, 0.06 * a_true), "noise frame a %g vs %g", nf.a, a_true);
        CHECK(nf.a_se > 0 && nf.a_se < 0.1 * a_true && nf.contam > 0.5 && nf.contam < 1.6,
              "noise frame se %g contam %g", nf.a_se, nf.contam);
        const int32_t ex[4] = {0, 0, W / 4, H / 4};
        sharp_noise_frame ne;
        CHECK(sharp_raw_noise_frame(&im, cfa, bl4, white, ob4, ex, &ne) == IC_OK && ne.n_tiles < nf.n_tiles &&
                  near(ne.a, a_true, 0.06 * a_true),
              "noise frame exclusion: tiles %d -> %d", nf.n_tiles, ne.n_tiles);
        sharp_noise_frame nc;
        CHECK(sharp_raw_noise_frame(&im, cfa, bl4, 2048 + 2500, ob4, nullptr, &nc) == IC_OK && nc.n_tiles < nf.n_tiles,
              "noise frame clipping drops tiles");
        const ic_image small = t_cfa_u16(m.data(), 64, 64, W);
        CHECK(sharp_raw_noise_frame(&small, cfa, bl4, white, ob4, nullptr, &nf) == IC_E_SMALL &&
                  nf.status == SHARP_NF_FEW_TILES && std::isnan(nf.a),
              "noise frame small band");
        CHECK(sharp_raw_noise_frame(nullptr, cfa, bl4, white, ob4, nullptr, &nf) == IC_E_ARG, "noise frame NULL band");
    }

    /* Frame Noise with the refined slope (sharp_raw_noise_frame2) on tile means over a 250x range, where the first
     * estimator reads low; and the Empty Target reading with its level moments (sharp_raw_empty_target2), whose common
     * fields equal sharp_raw_empty_target's */
    {
        const int W = 1024, H = 768, cfa = 0;
        const double a_true = 6.0, b_true = 20.0, blk = 2048, white = 15000;
        std::vector<uint16_t> m((size_t)W * H);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                /* the level rises along the diagonal, so the tiles of one bin of the mean hold many different means */
                const double s = 30.0 * std::pow(250.0, 0.5 * (double)x / W + 0.5 * (double)y / H);
                m[(size_t)y * W + x] = (uint16_t)std::round(blk + s + std::sqrt(a_true * s + b_true) * gauss());
            }
        const double bl4[4] = {blk, blk, blk, blk}, ob4[4] = {b_true, b_true, b_true, b_true};
        const ic_image im = t_cfa_u16(m.data(), W, H, W);
        sharp_noise_frame n1, n2;
        CHECK(sharp_raw_noise_frame(&im, cfa, bl4, white, ob4, nullptr, &n1) == IC_OK && n1.status == SHARP_NF_OK &&
                  sharp_raw_noise_frame2(&im, cfa, bl4, white, ob4, nullptr, &n2) == IC_OK && n2.status == SHARP_NF_OK,
              "noise frame2 call");
        CHECK(n1.version == SHARP_NOISE_FRAME_VERSION && n2.version == SHARP_NOISE_FRAME2_VERSION &&
                  n2.n_tiles == n1.n_tiles && n2.n_bins == n1.n_bins,
              "noise frame2 version and counts");
        CHECK(near(n2.a, a_true, 0.025 * a_true) && n1.a < n2.a && std::fabs(n2.a - a_true) < std::fabs(n1.a - a_true),
              "noise frame2 a %g against the first estimator's %g, true %g", n2.a, n1.a, a_true);
        CHECK(n2.a_se > 0 && n2.a_se < 0.1 * a_true && n2.contam > 0.5 && n2.contam < 1.6,
              "noise frame2 se %g contam %g", n2.a_se, n2.contam);
        const ic_image small = t_cfa_u16(m.data(), 64, 64, W);
        CHECK(sharp_raw_noise_frame2(&small, cfa, bl4, white, ob4, nullptr, &n2) == IC_E_SMALL && std::isnan(n2.a),
              "noise frame2 small band");

        const ic_image wi = t_cfa_u16(m.data() + 512, 256, 256, W);
        sharp_empty_target e1;
        sharp_empty_target2 e2;
        CHECK(sharp_raw_empty_target(&wi, cfa, bl4, nullptr, &e1) == IC_OK &&
                  sharp_raw_empty_target2(&wi, cfa, bl4, nullptr, &e2) == IC_OK &&
                  e2.version == SHARP_EMPTY_TARGET2_VERSION,
              "empty target2 call");
        bool same = e1.n_px == e2.n_px && e1.kappa == e2.kappa && e1.m == e2.m;
        for (int k = 0; k < 3; k++) same = same && e1.nb[k] == e2.nb[k] && e1.s[k] == e2.s[k];
        CHECK(same, "empty target2 common fields equal the first export's");
        CHECK(e2.m4 > 0.5 * e2.m && e2.m4 < 1.5 * e2.m && e2.s4 > e2.m4 * e2.m4,
              "empty target2 moments m %g m4 %g s4 %g", e2.m, e2.m4, e2.s4);
        CHECK(sharp_struct_size(SHARP_STRUCT_EMPTY_TARGET2) == (int32_t)sizeof(sharp_empty_target2),
              "empty target2 struct size");
        const ic_image tiny = t_cfa_u16(m.data(), 40, 40, W);
        CHECK(sharp_raw_empty_target2(&tiny, cfa, bl4, nullptr, &e2) == IC_E_SMALL &&
                  e2.version == SHARP_EMPTY_TARGET2_VERSION && e2.m4 == 0.0,
              "empty target2 small window");
        CHECK(sharp_raw_empty_target2(&wi, cfa, bl4, nullptr, nullptr) == IC_E_ARG, "empty target2 NULL out");
    }

    if (fails) {
        printf("rawfeat_test: %d failures\n", fails);
        return 1;
    }
    printf("rawfeat_test: ok\n");
    return 0;
}
