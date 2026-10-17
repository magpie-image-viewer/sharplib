/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the per-ISA image-map kernels (src/vecops.h) and the Defocus Map on every path the CPU has.
 *
 *   isa_test                      run the checks
 *   isa_test bench [W H [REPS]]   time every kernel on every path (default 2048 x 1366, 9 repetitions;
 *                                 pin it to one core, e.g. taskset -c 2)
 *
 * Checks, all bit for bit (memcmp, NaN payloads included, except in the correlations, where any NaN matches
 * any NaN: see same_nan):
 *   - every kernel of every path against a copy of the scalar code it replaced (reference functions below),
 *     on random data with ties, NaN, +-inf and -0, at sizes from 1 x 1 up, radii larger than the image
 *     included;
 *   - sharp_raw_mosaic_gated_cross on every path: close to the scalar path, and the path set with sharp_set_isa
 *     is the one the call runs;
 *   - sharp_defocus_map_u8 (both methods) on every path against the scalar path, on a synthetic image and,
 *     with SHARP_ISA_TEST_PGM=<file> (binary 8-bit PGM), on a real one.
 * The kernels are compiled into this executable from the library's own units (vecops_<isa>.cpp, with the
 * same per-unit options), since they are internal. Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"
#include "vecops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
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

static uint32_t rng = 12345u;
static uint32_t urand()
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}
static float frand() { return (float)(urand() >> 8) / 16777216.0f; }

/* ---- reference: the scalar code of src/defocus.cpp before the per-ISA kernels ---- */

static void ref_conv_h(const float *in, int w, int h, const float *k, int r, float *out)
{
    std::vector<float> buf((size_t)w + 2 * r);
    for (int y = 0; y < h; y++) {
        const float *s = in + (size_t)y * w;
        for (int i = 0; i < r; i++) {
            buf[i] = s[0];
            buf[(size_t)w + r + i] = s[w - 1];
        }
        std::memcpy(&buf[r], s, sizeof(float) * w);
        float *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = 0.0f;
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *b = &buf[j];
            for (int x = 0; x < w; x++) o[x] += c * b[x];
        }
    }
}

static void ref_conv_v(const float *in, int w, int h, const float *k, int r, float *out)
{
    for (size_t i = 0; i < (size_t)w * h; i++) out[i] = 0.0f;
    for (int y = 0; y < h; y++) {
        float *o = out + (size_t)y * w;
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *s = in + (size_t)std::min(std::max(y + j - r, 0), h - 1) * w;
            for (int x = 0; x < w; x++) o[x] += c * s[x];
        }
    }
}

static void ref_argmax(const float *key, const float *pay, int w, int h, int r, float *okey, float *opay)
{
    const int L = 2 * r + 1;
    const bool hp = pay != nullptr;
    std::vector<float> k1((size_t)w * h), p1(hp ? (size_t)w * h : 0);
    {
        const int N = w + 2 * r;
        std::vector<float> bk(N), bp(N), pk(N), pp(N), sk(N), sp(N);
        for (int y = 0; y < h; y++) {
            std::fill(bk.begin(), bk.end(), -INFINITY);
            std::memcpy(&bk[r], key + (size_t)y * w, sizeof(float) * w);
            if (hp) {
                std::fill(bp.begin(), bp.end(), 0.0f);
                std::memcpy(&bp[r], pay + (size_t)y * w, sizeof(float) * w);
            }
            for (int j0 = 0; j0 < N; j0 += L) {
                const int j1 = std::min(N, j0 + L);
                pk[j0] = bk[j0];
                pp[j0] = hp ? bp[j0] : 0.0f;
                for (int j = j0 + 1; j < j1; j++) {
                    const bool keep = pk[j - 1] >= bk[j];
                    pk[j] = keep ? pk[j - 1] : bk[j];
                    if (hp) pp[j] = keep ? pp[j - 1] : bp[j];
                }
                sk[j1 - 1] = bk[j1 - 1];
                sp[j1 - 1] = hp ? bp[j1 - 1] : 0.0f;
                for (int j = j1 - 2; j >= j0; j--) {
                    const bool keep = sk[j + 1] > bk[j];
                    sk[j] = keep ? sk[j + 1] : bk[j];
                    if (hp) sp[j] = keep ? sp[j + 1] : bp[j];
                }
            }
            float *ok = &k1[(size_t)y * w], *op = hp ? &p1[(size_t)y * w] : nullptr;
            for (int i = 0; i < w; i++) {
                const bool left = sk[i] >= pk[i + 2 * r];
                ok[i] = left ? sk[i] : pk[i + 2 * r];
                if (hp) op[i] = left ? sp[i] : pp[i + 2 * r];
            }
        }
    }
    const int N = h + 2 * r;
    std::vector<float> PK((size_t)N * w), SK((size_t)N * w), PP, SP;
    if (hp) {
        PP.resize((size_t)N * w);
        SP.resize((size_t)N * w);
    }
    std::vector<float> ninf(w, -INFINITY), zero(w, 0.0f);
    auto K = [&](int j) {
        const int y = j - r;
        return (y >= 0 && y < h) ? &k1[(size_t)y * w] : ninf.data();
    };
    auto Pr = [&](int j) {
        const int y = j - r;
        return (y >= 0 && y < h) ? &p1[(size_t)y * w] : zero.data();
    };
    for (int j0 = 0; j0 < N; j0 += L) {
        const int j1 = std::min(N, j0 + L);
        std::memcpy(&PK[(size_t)j0 * w], K(j0), sizeof(float) * w);
        if (hp) std::memcpy(&PP[(size_t)j0 * w], Pr(j0), sizeof(float) * w);
        for (int j = j0 + 1; j < j1; j++) {
            const float *a = &PK[(size_t)(j - 1) * w], *b = K(j);
            float *o = &PK[(size_t)j * w];
            if (hp) {
                const float *ap = &PP[(size_t)(j - 1) * w], *bpv = Pr(j);
                float *op = &PP[(size_t)j * w];
                for (int x = 0; x < w; x++) {
                    const bool keep = a[x] >= b[x];
                    o[x] = keep ? a[x] : b[x];
                    op[x] = keep ? ap[x] : bpv[x];
                }
            } else
                for (int x = 0; x < w; x++) o[x] = std::max(a[x], b[x]);
        }
        std::memcpy(&SK[(size_t)(j1 - 1) * w], K(j1 - 1), sizeof(float) * w);
        if (hp) std::memcpy(&SP[(size_t)(j1 - 1) * w], Pr(j1 - 1), sizeof(float) * w);
        for (int j = j1 - 2; j >= j0; j--) {
            const float *a = &SK[(size_t)(j + 1) * w], *b = K(j);
            float *o = &SK[(size_t)j * w];
            if (hp) {
                const float *ap = &SP[(size_t)(j + 1) * w], *bpv = Pr(j);
                float *op = &SP[(size_t)j * w];
                for (int x = 0; x < w; x++) {
                    const bool keep = a[x] > b[x];
                    o[x] = keep ? a[x] : b[x];
                    op[x] = keep ? ap[x] : bpv[x];
                }
            } else
                for (int x = 0; x < w; x++) o[x] = std::max(a[x], b[x]);
        }
    }
    for (int y = 0; y < h; y++) {
        const float *s = &SK[(size_t)y * w], *pv = &PK[(size_t)(y + 2 * r) * w];
        float *o = okey + (size_t)y * w;
        if (hp) {
            const float *sp_ = &SP[(size_t)y * w], *ppv = &PP[(size_t)(y + 2 * r) * w];
            float *op = opay + (size_t)y * w;
            for (int x = 0; x < w; x++) {
                const bool left = s[x] >= pv[x];
                o[x] = left ? s[x] : pv[x];
                op[x] = left ? sp_[x] : ppv[x];
            }
        } else
            for (int x = 0; x < w; x++) o[x] = std::max(s[x], pv[x]);
    }
}

static void ref_rr_select(const float *amx, const float *amn, const float *g, size_t n, float gn2, float amin,
                          float gsnr, float k, float *out)
{
    for (size_t i = 0; i < n; i++) {
        const float A = amx[i] - amn[i], g2 = g[i] - gn2;
        out[i] = (A > amin && g2 > gsnr * gsnr * gn2) ? A * k / std::sqrt(g2) : NAN;
    }
}

/* ---- the paths ---- */

struct Path {
    int isa;
    const char *name;
    const sharp::VecOps *ops;
};

static std::vector<Path> paths()
{
    std::vector<Path> p;
    for (int isa : {SHARP_ISA_SCALAR, SHARP_ISA_AVX2, SHARP_ISA_AVX512, SHARP_ISA_NEON})
        if (t_isa_available(isa) == 1) p.push_back({isa, sharp_isa_name(isa), &sharp::vecops_for(isa)});
    return p;
}

/* random data: kind 0 uniform, 1 few levels (ties), 2 uniform with NaN, +-inf and -0 sprinkled in */
static void fill(std::vector<float> &v, int kind)
{
    for (float &x : v) {
        if (kind == 1) {
            x = (float)(urand() % 4);
            continue;
        }
        x = frand() * 200.0f - 100.0f;
        if (kind == 2) {
            const uint32_t u = urand() % 64;
            if (u == 0) x = NAN;
            else if (u == 1) x = INFINITY;
            else if (u == 2) x = -INFINITY;
            else if (u == 3) x = -0.0f;
            else if (u == 4) x = 0.0f;
        }
    }
}

static bool same(const std::vector<float> &a, const std::vector<float> &b)
{ return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0; }

/* the same, except that any two NaN match: a sum of two NaN (or of +inf and -inf) carries the sign and payload of
 * whichever operand the compiler put first, which differs between builds of the same scalar code */
static bool same_nan(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 && !(a[i] != a[i] && b[i] != b[i])) return false;
    return true;
}

static size_t first_diff(const std::vector<float> &a, const std::vector<float> &b)
{
    for (size_t i = 0; i < a.size(); i++)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
    return a.size();
}

static const int SIZES[][2] = {{1, 1},   {1, 9},  {9, 1},   {2, 3},   {5, 7},    {7, 5},     {15, 17},  {16, 16},
                               {17, 33}, {31, 2}, {33, 40}, {64, 31}, {100, 37}, {257, 130}, {300, 301}};

static void check_kernels(const std::vector<Path> &P)
{
    int cases = 0;
    for (const auto &sz : SIZES) {
        const int w = sz[0], h = sz[1];
        const size_t n = (size_t)w * h;
        for (int kind = 0; kind < 3; kind++) {
            std::vector<float> a(n), b(n), c(n);
            fill(a, kind);
            fill(b, kind);
            fill(c, kind);
            /* correlations: Gaussian-like taps with a zero tap, radii 0..20 */
            for (int r : {0, 1, 3, 7, 20}) {
                std::vector<float> k(2 * r + 1);
                for (int j = 0; j <= 2 * r; j++) k[j] = std::exp(-0.5f * (float)((j - r) * (j - r)) / 4.0f) / 5.0f;
                if (r > 1) k[1] = 0.0f;
                std::vector<float> ref(n), out(n), buf((size_t)w + 2 * r);
                ref_conv_h(a.data(), w, h, k.data(), r, ref.data());
                for (const Path &p : P) {
                    std::fill(out.begin(), out.end(), 1.0f);
                    p.ops->conv_h(a.data(), w, h, k.data(), r, out.data(), buf.data());
                    CHECK(same_nan(ref, out), "conv_h %s %dx%d r %d kind %d: first difference at %zu", p.name, w, h, r,
                          kind, first_diff(ref, out));
                }
                ref_conv_v(a.data(), w, h, k.data(), r, ref.data());
                for (const Path &p : P) {
                    std::fill(out.begin(), out.end(), 1.0f);
                    p.ops->conv_v(a.data(), w, h, k.data(), r, out.data());
                    CHECK(same_nan(ref, out), "conv_v %s %dx%d r %d kind %d: first difference at %zu", p.name, w, h, r,
                          kind, first_diff(ref, out));
                }
                cases += 2;
            }
            /* element-wise maps */
            {
                std::vector<float> ref(n), out(n);
                for (size_t i = 0; i < n; i++) ref[i] = a[i] * a[i] + b[i] * b[i];
                for (const Path &p : P) {
                    p.ops->sqsum2(a.data(), b.data(), n, out.data());
                    CHECK(same(ref, out), "sqsum2 %s n %zu kind %d", p.name, n, kind);
                }
                for (size_t i = 0; i < n; i++) ref[i] = -a[i];
                for (const Path &p : P) {
                    p.ops->neg(a.data(), n, out.data());
                    CHECK(same(ref, out), "neg %s n %zu kind %d", p.name, n, kind);
                    out = a;
                    p.ops->neg(out.data(), n, out.data());
                    CHECK(same(ref, out), "neg in place %s n %zu kind %d", p.name, n, kind);
                }
                /* rr_select: g around gn2, ranges around amin */
                std::vector<float> g(n);
                for (size_t i = 0; i < n; i++) g[i] = std::fabs(c[i]) * 0.2f;
                for (float gsnr : {0.0f, 1.0f, 3.0f}) {
                    const float gn2 = 1.5f, amin = 4.0f, k = 1.0f / std::sqrt(2.0f * 3.14159265f);
                    ref_rr_select(a.data(), b.data(), g.data(), n, gn2, amin, gsnr, k, ref.data());
                    for (const Path &p : P) {
                        p.ops->rr_select(a.data(), b.data(), g.data(), n, gn2, amin, gsnr * gsnr * gn2, k, out.data());
                        CHECK(same(ref, out), "rr_select %s n %zu kind %d gsnr %g", p.name, n, kind, gsnr);
                    }
                }
                cases += 6;
            }
            /* running arg-max, with and without payload */
            for (int r : {1, 2, 4, 9, 40}) {
                for (int hp = 0; hp < 2; hp++) {
                    std::vector<float> rk(n), rp(n), ok(n), op(n), mid(n), midp(n);
                    ref_argmax(a.data(), hp ? b.data() : nullptr, w, h, r, rk.data(), hp ? rp.data() : nullptr);
                    for (const Path &p : P) {
                        std::vector<float> scr(p.ops->argmax_scratch(w, h, r));
                        std::fill(ok.begin(), ok.end(), 1.0f);
                        std::fill(op.begin(), op.end(), 1.0f);
                        p.ops->argmax2d(a.data(), hp ? b.data() : nullptr, w, h, r, ok.data(), hp ? op.data() : nullptr,
                                        mid.data(), hp ? midp.data() : nullptr, scr.data());
                        CHECK(same(rk, ok), "argmax2d key %s %dx%d r %d pay %d kind %d: first difference at %zu",
                              p.name, w, h, r, hp, kind, first_diff(rk, ok));
                        if (hp)
                            CHECK(same(rp, op), "argmax2d pay %s %dx%d r %d kind %d: first difference at %zu", p.name,
                                  w, h, r, kind, first_diff(rp, op));
                    }
                    cases++;
                }
            }
        }
    }
    printf("kernels: %d cases x %zu paths\n", cases, P.size());
}

/* the burst tracker's NCC sums (VecOps::ncc_block): every path against the scalar sequence of one window, bit for
 * bit, for window counts around the vector widths and a few template sizes; the image keeps the padding */
static void check_ncc(const std::vector<Path> &P)
{
    int cases = 0;
    const int IW = 150, IH = 40;
    for (int kind = 0; kind < 3; kind++) {
        std::vector<float> img((size_t)IW * IH + SHARP_NCC_PAD);
        fill(img, kind);
        for (float &x : img) x = std::isfinite(x) ? x : 1.0f; /* NaN and inf would make every sum NaN */
        for (int tw : {1, 4, 7, 16, 33})
            for (int th : {1, 3, 9}) {
                std::vector<float> wt((size_t)tw * th), w((size_t)tw * th);
                fill(wt, kind == 2 ? 0 : kind);
                fill(w, kind == 2 ? 0 : kind);
                for (int n : {1, 2, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 33, 47, 48, 49, 70}) {
                    std::vector<double> r((size_t)3 * n);
                    for (int p = 0; p < n; p++) {
                        double dc = 0, d1 = 0, d2 = 0;
                        for (int j = 0; j < th; j++) {
                            float cc = 0, s1 = 0, s2 = 0;
                            for (int i = 0; i < tw; i++) {
                                const float v = img[(size_t)(j + 3) * IW + p + i];
                                cc += wt[(size_t)j * tw + i] * v;
                                const float wv = w[(size_t)j * tw + i] * v;
                                s1 += wv;
                                s2 += wv * v;
                            }
                            dc += cc;
                            d1 += s1;
                            d2 += s2;
                        }
                        r[p] = dc;
                        r[n + p] = d1;
                        r[2 * n + p] = d2;
                    }
                    for (const Path &p : P) {
                        std::vector<double> o((size_t)3 * n, 0.0);
                        p.ops->ncc_block(img.data() + (size_t)3 * IW, (ptrdiff_t)IW, wt.data(), w.data(), tw, th, n,
                                         o.data(), o.data() + n, o.data() + 2 * n);
                        CHECK(std::memcmp(r.data(), o.data(), r.size() * sizeof(double)) == 0,
                              "ncc_block %s kind %d template %dx%d n %d", p.name, kind, tw, th, n);
                        cases++;
                    }
                }
            }
    }
    printf("ncc_block: %d cases\n", cases);
}

/* a grey test scene: blurred discs and bars of several blur levels, a texture, noise */
static std::vector<uint8_t> scene(int W, int H)
{
    std::vector<float> f((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float v = 90.0f + 40.0f * (((x / 7) + (y / 9)) & 1);
            for (int d = 0; d < 6; d++) {
                const float cx = W * (0.15f + 0.14f * d), cy = H * (0.3f + 0.08f * (d & 1)), rad = 0.08f * H;
                const float s = 0.6f + 1.4f * d, dist = std::sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) - rad;
                v += 70.0f * (0.5f - 0.5f * std::tanh(dist / s));
            }
            if (y > H * 2 / 3) v = 60.0f + 120.0f * (0.5f + 0.5f * std::tanh(std::sin(x * 0.05f) * (1.0f + x * 0.02f)));
            v += (frand() - 0.5f) * 6.0f;
            f[(size_t)y * W + x] = v;
        }
    std::vector<uint8_t> g(f.size());
    for (size_t i = 0; i < f.size(); i++) g[i] = (uint8_t)std::min(255.0f, std::max(0.0f, std::round(f[i])));
    return g;
}

static bool read_pgm(const char *path, std::vector<uint8_t> &g, int &W, int &H)
{
    FILE *fp = std::fopen(path, "rb");
    if (!fp) return false;
    int mx = 0;
    const bool ok = std::fscanf(fp, "P5 %d %d %d", &W, &H, &mx) == 3 && mx == 255 && W > 0 && H > 0 && W <= 20000 &&
                    H <= 20000 && std::fgetc(fp) != EOF;
    if (ok) {
        g.resize((size_t)W * H);
        if (std::fread(g.data(), 1, g.size(), fp) != g.size()) g.clear();
    }
    std::fclose(fp);
    return ok && !g.empty();
}

static void check_defocus(const std::vector<Path> &P, const std::vector<uint8_t> &g, int W, int H, const char *what)
{
    for (int method = 0; method < 2; method++)
        for (int step : {4, 16}) {
            sharp_defocus_params par;
            sharp_defocus_params_default(&par);
            par.method = method;
            par.step = step;
            const int gw = W / step, gh = H / step;
            std::vector<float> s0, c0, p0;
            for (const Path &p : P) {
                CHECK(t_set_isa(p.isa) == p.isa, "t_set_isa(%s)", p.name);
                std::vector<float> s((size_t)gw * gh), c(s.size()), sp(s.size());
                sharp_defocus_info info;
                const int rc = t_defocus_map_u8(g.data(), W, H, W, &par, s.data(), c.data(), sp.data(), &info);
                CHECK(rc == IC_OK && info.gw == gw && info.gh == gh, "defocus %s %s rc %d", what, p.name, rc);
                if (s0.empty()) {
                    s0 = s;
                    c0 = c;
                    p0 = sp;
                    int meas = 0;
                    for (float v : s) meas += v == v;
                    printf("defocus %s %dx%d method %d step %d: %d of %zu cells measured\n", what, W, H, method, step,
                           meas, s.size());
                    continue;
                }
                CHECK(same(s0, s) && same(c0, c) && same(p0, sp), "defocus %s method %d step %d: %s differs from %s",
                      what, method, step, p.name, P[0].name);
            }
        }
    t_set_isa(-1);
}

/* ---- Edge Gated Cross: the path set with sharp_set_isa is the path the next call uses ---- */

static bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

static void check_rawcross(const std::vector<Path> &P)
{
    const int W = 192, H = 160;
    std::vector<uint16_t> m((size_t)W * H);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const double edge = 1.0 / (1.0 + std::exp(-(x - 0.5 * W + 0.2 * (y - H / 2.0)) / 1.5));
            const double v = 2560.0 + 900.0 * edge + 120.0 * std::sin(0.18 * 6.2831853 * x + 0.5 * y);
            m[(size_t)y * W + x] = (uint16_t)(v + (double)(urand() % 21) - 10.0);
        }
    std::vector<uint8_t> mask((size_t)W * H, 0);
    for (int y = 16; y < H - 16; y++)
        for (int x = W / 2 - 12; x < W / 2 + 12; x++) mask[(size_t)y * W + x] = 1;
    const ic_image img = t_cfa_u16(m.data(), W, H, W);
    const ic_box zone = {16, 16, W - 16, H - 16};
    const double iso = 1600.0, a_tab = 1.25, black[4] = {512, 512, 512, 512}, ob_var[4] = {12, 12, 12, 12};
    const sharp_raw_noise tab = {1, &iso, &a_tab};
    auto run = [&](int isa, sharp_raw_gated_cross &o) {
        CHECK(t_set_isa(isa) == isa, "t_set_isa(%d)", isa);
        o = sharp_raw_gated_cross();
        const ic_status rc = sharp_raw_mosaic_gated_cross(&img, 0, black, ob_var, iso, &tab, &zone, mask.data(), W, &o);
        CHECK(rc == IC_OK && o.fallback == 0, "rawcross rc %d fallback %d", (int)rc, o.fallback);
    };
    std::vector<sharp_raw_gated_cross> r(P.size());
    // alternate the paths (scalar last again): each call must run its own path, and the scalar path must repeat itself
    for (size_t i = P.size(); i-- > 0;) run(P[i].isa, r[i]);
    sharp_raw_gated_cross again;
    run(P[0].isa, again);
    CHECK(same_bits(again.s_ref, r[0].s_ref) && same_bits(again.s_b2, r[0].s_b2) && same_bits(again.z_b2, r[0].z_b2),
          "rawcross: the scalar path differs from itself");
    bool differs = false;
    for (size_t i = 1; i < P.size(); i++) {
        CHECK(std::fabs(r[i].s_ref - r[0].s_ref) <= 1e-4 * std::fabs(r[0].s_ref) &&
                  std::fabs(r[i].s_b2 - r[0].s_b2) <= 1e-4 * std::fabs(r[0].s_b2) &&
                  std::fabs(r[i].gamma - r[0].gamma) <= 1e-5 * r[0].gamma && r[i].mask_px == r[0].mask_px,
              "rawcross: %s disagrees with %s (s_ref %.9g vs %.9g)", P[i].name, P[0].name, r[i].s_ref, r[0].s_ref);
        // the reductions run in another order on a vector path, so the sums differ in the last bits: identical bits
        // would mean the call ignored the switch (the path was frozen at the first call)
        differs |= !same_bits(r[i].s_ref, r[0].s_ref) || !same_bits(r[i].s_b2, r[0].s_b2) ||
                   !same_bits(r[i].z_b2, r[0].z_b2) || !same_bits(r[i].gamma, r[0].gamma);
    }
    if (P.size() > 1)
        CHECK(differs, "rawcross: no vector path differs from scalar in any bit: the path switch is ignored");
    t_set_isa(-1);
}

/* ---- bench ---- */

static double now_ms()
{ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static double best_of(int reps, F f)
{
    double best = 1e300;
    for (int i = 0; i < reps; i++) {
        const double t0 = now_ms();
        f();
        best = std::min(best, now_ms() - t0);
    }
    return best;
}

static int bench(const std::vector<Path> &P, int w, int h, int reps)
{
    const size_t n = (size_t)w * h;
    std::vector<float> a(n), b(n), c(n), o1(n), o2(n), mid(n), midp(n), buf((size_t)w + 64);
    fill(a, 0);
    fill(b, 0);
    for (size_t i = 0; i < n; i++) c[i] = std::fabs(b[i]) * 0.2f;
    const int r = 7;
    std::vector<float> k(2 * r + 1);
    for (int j = 0; j <= 2 * r; j++) k[j] = std::exp(-0.5f * (float)((j - r) * (j - r)) / 4.0f) / 5.0f;
    std::vector<float> rk(n), rp(n);
    printf("bench %dx%d, best of %d, ms\n%-8s", w, h, reps, "path");
    const char *names[] = {"conv_h", "conv_v", "sqsum2", "neg", "rr_sel", "amax", "amax+p", "dmap"};
    for (const char *s : names) printf(" %8s", s);
    printf("\n");
    std::vector<uint8_t> g = scene(w, h);
    {
        /* the reference functions: the code the kernels replaced, compiled like it (baseline ISA) */
        double t[7];
        t[0] = best_of(reps, [&] { ref_conv_h(a.data(), w, h, k.data(), r, o1.data()); });
        t[1] = best_of(reps, [&] { ref_conv_v(a.data(), w, h, k.data(), r, o1.data()); });
        t[2] = best_of(reps, [&] {
            for (size_t i = 0; i < n; i++) o1[i] = a[i] * a[i] + b[i] * b[i];
        });
        t[3] = best_of(reps, [&] {
            for (size_t i = 0; i < n; i++) o1[i] = -a[i];
        });
        t[4] =
            best_of(reps, [&] { ref_rr_select(a.data(), b.data(), c.data(), n, 1.5f, 4.0f, 3.0f, 0.4f, o1.data()); });
        t[5] = best_of(reps, [&] { ref_argmax(a.data(), nullptr, w, h, 4, o1.data(), nullptr); });
        t[6] = best_of(reps, [&] { ref_argmax(a.data(), b.data(), w, h, 4, o1.data(), o2.data()); });
        printf("%-8s", "ref");
        for (double v : t) printf(" %8.2f", v);
        printf(" %8s\n", "-");
    }
    for (const Path &p : P) {
        const sharp::VecOps &V = *p.ops;
        std::vector<float> scr(V.argmax_scratch(w, h, 4));
        double t[8];
        t[0] = best_of(reps, [&] { V.conv_h(a.data(), w, h, k.data(), r, o1.data(), buf.data()); });
        t[1] = best_of(reps, [&] { V.conv_v(a.data(), w, h, k.data(), r, o1.data()); });
        t[2] = best_of(reps, [&] { V.sqsum2(a.data(), b.data(), n, o1.data()); });
        t[3] = best_of(reps, [&] { V.neg(a.data(), n, o1.data()); });
        t[4] = best_of(reps, [&] { V.rr_select(a.data(), b.data(), c.data(), n, 1.5f, 4.0f, 13.5f, 0.4f, o1.data()); });
        t[5] = best_of(
            reps, [&] { V.argmax2d(a.data(), nullptr, w, h, 4, o1.data(), nullptr, mid.data(), nullptr, scr.data()); });
        t[6] = best_of(reps, [&] {
            V.argmax2d(a.data(), b.data(), w, h, 4, o1.data(), o2.data(), mid.data(), midp.data(), scr.data());
        });
        t_set_isa(p.isa);
        std::vector<float> s((size_t)(w / 4) * (h / 4));
        t[7] = best_of(std::max(1, reps / 3),
                       [&] { t_defocus_map_u8(g.data(), w, h, w, nullptr, s.data(), nullptr, nullptr, nullptr); });
        printf("%-8s", p.name);
        for (double v : t) printf(" %8.2f", v);
        printf("\n");
    }
    t_set_isa(-1);
    return 0;
}

int main(int argc, char **argv)
{
    const std::vector<Path> P = paths();
    std::string isas;
    for (const Path &p : P) isas += std::string(" ") + p.name;
    printf("paths:%s\n", isas.c_str());
    CHECK(!P.empty() && P[0].isa == SHARP_ISA_SCALAR, "the scalar path must be available");
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        const int w = argc > 3 ? std::atoi(argv[2]) : 2048, h = argc > 3 ? std::atoi(argv[3]) : 1366;
        const int reps = argc > 4 ? std::atoi(argv[4]) : 9;
        if (w < 64 || h < 64 || reps < 1) {
            printf("bench: W, H >= 64, REPS >= 1\n");
            return 2;
        }
        return bench(P, w, h, reps);
    }
    check_kernels(P);
    check_ncc(P);
    check_rawcross(P);
    {
        const int W = 640, H = 480;
        check_defocus(P, scene(W, H), W, H, "scene");
    }
    if (const char *pgm = std::getenv("SHARP_ISA_TEST_PGM")) {
        std::vector<uint8_t> g;
        int W = 0, H = 0;
        CHECK(read_pgm(pgm, g, W, H), "cannot read %s (binary 8-bit PGM)", pgm);
        if (!g.empty()) check_defocus(P, g, W, H, "pgm");
    }
    if (fails) printf("%d FAILED\n", fails);
    else printf("isa_test: OK\n");
    return fails ? 1 : 0;
}
