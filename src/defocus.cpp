/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Defocus Map (sharp_defocus_map_u8), prototype: a dense map of the blur sigma of a grey image, for
 * example the region around an AF box.
 *
 * 1. Pyramid: level 0 is the input; level l+1 is the 2 x 2 area mean of level l. A level-l pixel is
 *    then the area integral of the scene over 2^l x 2^l input pixels, so an edge blurred by a Gaussian
 *    of sigma s (input px) looks, at level l, like an edge blurred by s / 2^l level px and sampled
 *    by pixel integration: the same model at every level.
 * 2. Estimator, method 1 (range ratio, the default). Per level: G = |sigma-1 Gaussian-derivative
 *    gradient|^2, its noise power gn2 = p25(G) / ln(4/3) (the Rayleigh quantile of pure noise), sm = the
 *    sigma-1 smoothed level and A = max - min of sm over a (2r+1)^2 window (r = rr_win / 2). For a blurred
 *    step of contrast A the peak gradient is A / (sqrt(2 pi) S), so S = A / (sqrt(2 pi) sqrt(G - gn2)) at the
 *    window's strongest gradient: each pixel takes S from the arg-max of G within r (van Herk / Gil-Werman
 *    running max carrying the payload), valid where A > rr_amin and G - gn2 > rr_gsnr^2 gn2 (default 9 gn2). The kernel (sigma 1) and
 *    the pixel aperture (1/12) are removed in quadrature: s = sqrt(max(S^2 - 1.0833, 0)) x 2^l. Each output
 *    cell takes the finest level whose S lies in [rr_lo, rr_hi] (level px). This method measures texture and
 *    smooth gradients as well as clean edges, is not fooled by the camera's sharpening (which pushes the
 *    gradient ratio of method 0 past the sharp-step value) and costs about 35 ms per Mpx on one core.
 *    Cells with no valid level stay NaN in `sparse` (callers treat them as "no evidence", usually blurred).
 *    Steps 3 and 4 below belong to method 0; step 5 applies to both (method 1 splats log s with weight 1).
 * 2b. Method 0 (edge ratio). Per level: Gaussian-derivative gradients at sigma 1 and 2 (level px). Edge points are the
 *    non-maximum-suppressed points of the sigma-2 gradient whose amplitude, after removing the noise
 *    bias, is at least snr_min times the noise sigma of that gradient. At each point the ratio
 *    R = |grad_1| / |grad_2| (the sigma-1 gradient taken as the maximum of 3 samples along the
 *    normal, the noise bias removed from both) is turned into the edge's blur s by a table: R(s)
 *    computed once for a pixel-integrated erf step with the same discrete kernels and the same
 *    sampling (averaged over four sub-pixel phases). This is the re-blur gradient-ratio method
 *    (Zhuo and Sim 2011) at several scales. A level keeps the points whose blur lies where its ratio
 *    is well conditioned (level px: up to 2.5; from level 1 on at least 0.6, which the finer level
 *    measures better); their blur is s x 2^l input px.
 * 3. Weights: 1 at snr_min upward ramping in snr, times 1 / (1 + (d log s / 0.3)^2), d log s the
 *    ratio's noise (about 1.4 / snr relative) carried through the table's slope: blur values from
 *    nearly flat parts of the table count less.
 * 4. The points are splatted into the output grid (cells of step x step input pixels; step a power
 *    of two, the grid is pyramid level log2(step)) as weighted sums of log sigma.
 * 5. Edge-aware fill: normalised convolution of (sum w log s, sum w) with the recursive domain
 *    transform filter (Gastal and Oliveira 2011), guided by the grid's grey levels, fill_iters
 *    alternating horizontal and vertical passes. sigma = exp(num / den); conf = den / (den + conf_k)
 *    (den ~ weight density of the points nearby, 0 where no point reaches).
 *
 * Thresholds use the noise magnitude of the sigma-1 gradient (the noisier of the two).
 * The noise sigma of each level comes from the median absolute response of the Immerkaer Laplacian
 * mask (robust to edges), or for level 0 from the caller. Scalar C++; the inner loops are contiguous
 * and vectorise. Prototype: no model feature depends on it and it need not be bit-identical across
 * ISA paths (it has only one). */
#include "sharp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct Img {
    int w = 0, h = 0;
    std::vector<float> p;
    void init(int W, int H)
    {
        w = W;
        h = H;
        p.assign((size_t)W * H, 0.0f);
    }
    float *row(int y) { return p.data() + (size_t)y * w; }
    const float *row(int y) const { return p.data() + (size_t)y * w; }
};

struct Kern {
    int r = 0;
    std::vector<float> g, d;     /* Gaussian and its derivative, taps -r..r */
    double sg2 = 0, sd2 = 0;     /* sum of squared taps */
};

Kern make_kern(float s)
{
    Kern k;
    k.r = (int)std::ceil(3.0f * s) + 1;
    k.g.resize(2 * k.r + 1);
    k.d.resize(2 * k.r + 1);
    double sg = 0, sm = 0;
    for (int i = -k.r; i <= k.r; i++) {
        double v = std::exp(-0.5 * i * i / ((double)s * s));
        k.g[i + k.r] = (float)v;
        sg += v;
    }
    for (int i = -k.r; i <= k.r; i++) k.g[i + k.r] = (float)(k.g[i + k.r] / sg);
    /* derivative: -x / s^2 G, scaled so that a unit ramp gives 1 */
    for (int i = -k.r; i <= k.r; i++) {
        double v = -(double)i / ((double)s * s) * k.g[i + k.r];
        k.d[i + k.r] = (float)v;
        sm += -v * i;
    }
    for (int i = -k.r; i <= k.r; i++) k.d[i + k.r] = (float)(k.d[i + k.r] / sm);
    /* correlation form: out(x) = sum_j d[j] in(x + j), d[j] = -(-j) ... keep d antisymmetric: d(+j) > 0 */
    for (int i = 0; i < k.r; i++) std::swap(k.d[i], k.d[2 * k.r - i]);
    for (float v : k.g) k.sg2 += (double)v * v;
    for (float v : k.d) k.sd2 += (double)v * v;
    return k;
}

/* horizontal correlation with replicated borders */
void conv_h(const Img &in, const std::vector<float> &k, int r, Img &out)
{
    out.init(in.w, in.h);
    std::vector<float> buf((size_t)in.w + 2 * r);
    for (int y = 0; y < in.h; y++) {
        const float *s = in.row(y);
        for (int i = 0; i < r; i++) {
            buf[i] = s[0];
            buf[(size_t)in.w + r + i] = s[in.w - 1];
        }
        std::memcpy(&buf[r], s, sizeof(float) * in.w);
        float *o = out.row(y);
        for (int x = 0; x < in.w; x++) o[x] = 0.0f;
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *b = &buf[j];
            for (int x = 0; x < in.w; x++) o[x] += c * b[x];
        }
    }
}

/* vertical correlation with replicated borders */
void conv_v(const Img &in, const std::vector<float> &k, int r, Img &out)
{
    out.init(in.w, in.h);
    for (int y = 0; y < in.h; y++) {
        float *o = out.row(y);
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *s = in.row(std::min(std::max(y + j - r, 0), in.h - 1));
            for (int x = 0; x < in.w; x++) o[x] += c * s[x];
        }
    }
}

/* squared gradient magnitude and its components at one scale */
void grad(const Img &I, const Kern &k, Img &gx, Img &gy, Img &tmp)
{
    conv_h(I, k.d, k.r, tmp);
    conv_v(tmp, k.g, k.r, gx);
    conv_h(I, k.g, k.r, tmp);
    conv_v(tmp, k.d, k.r, gy);
}

/* noise sigma: median |Immerkaer mask response| / (0.6745 * 6), on every step-th pixel */
float noise_est(const Img &I)
{
    if (I.w < 3 || I.h < 3) return 0.0f;
    const int st = (I.w * I.h > 1 << 20) ? 2 : 1;
    std::vector<float> v;
    v.reserve((size_t)(I.w / st + 1) * (I.h / st + 1));
    for (int y = 1; y + 1 < I.h; y += st) {
        const float *a = I.row(y - 1), *b = I.row(y), *c = I.row(y + 1);
        for (int x = 1; x + 1 < I.w; x += st) {
            float m =
                a[x - 1] - 2 * a[x] + a[x + 1] - 2 * (b[x - 1] - 2 * b[x] + b[x + 1]) + c[x - 1] - 2 * c[x] + c[x + 1];
            v.push_back(std::fabs(m));
        }
    }
    if (v.empty()) return 0.0f;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2] / (0.6745f * 6.0f);
}

/* ---- the R(s) table ---- */
const float S1 = 1.0f, S2 = 2.0f;
const int TN = 401;               /* s = 0 .. 8 level px in steps of 0.02 */
const float TS = 0.02f;
struct Table {
    float R[TN];
    Kern k1, k2;
};

double Phi(double t) { return 0.5 * std::erfc(-t / std::sqrt(2.0)); }
/* antiderivative of Phi((x - ph) / s) */
double Fint(double x, double ph, double s)
{
    double t = x - ph;
    if (s < 1e-6) return std::max(t, 0.0);
    return t * Phi(t / s) + s * std::exp(-0.5 * (t / s) * (t / s)) / std::sqrt(2.0 * 3.14159265358979);
}

const Table &table()
{
    static Table T;
    static std::once_flag once;
    std::call_once(once, [] {
        T.k1 = make_kern(S1);
        T.k2 = make_kern(S2);
        const int n = 96, c = n / 2;
        std::vector<double> v(n);
        for (int ti = 0; ti < TN; ti++) {
            double s = ti * TS, racc = 0;
            const double phs[4] = {0.0, 0.25, 0.5, 0.75};
            for (double ph : phs) {
                for (int i = 0; i < n; i++) v[i] = Fint(i - c + 0.5, ph, s) - Fint(i - c - 0.5, ph, s);
                auto resp = [&](const Kern &k, int i) {
                    double a = 0;
                    for (int j = -k.r; j <= k.r; j++) a += k.d[j + k.r] * v[std::min(std::max(i + j, 0), n - 1)];
                    return std::fabs(a);
                };
                int ib = c;
                double gb = -1;
                for (int i = c - 4; i <= c + 4; i++) {
                    double g = resp(T.k2, i);
                    if (g > gb) {
                        gb = g;
                        ib = i;
                    }
                }
                double g1 = std::max(resp(T.k1, ib), std::max(resp(T.k1, ib - 1), resp(T.k1, ib + 1)));
                racc += g1 / gb;
            }
            T.R[ti] = (float)(racc / 4.0);
        }
        /* enforce strict decrease (it is decreasing; guard numerical ties) */
        for (int ti = 1; ti < TN; ti++) T.R[ti] = std::min(T.R[ti], T.R[ti - 1] - 1e-7f);
    });
    return T;
}

/* s for a ratio r (level px), and ds/dR there; s < 0 when r is below the table (blur beyond 8) */
float table_inv(const Table &T, float r, float *slope)
{
    if (r >= T.R[0]) {
        *slope = TS / (T.R[0] - T.R[1]);
        return 0.0f;
    }
    if (r <= T.R[TN - 1]) {
        *slope = 0;
        return -1.0f;
    }
    int lo = 0, hi = TN - 1;           /* R[lo] > r >= R[hi] */
    while (hi - lo > 1) {
        int m = (lo + hi) / 2;
        if (T.R[m] > r) lo = m;
        else hi = m;
    }
    float t = (T.R[lo] - r) / (T.R[lo] - T.R[hi]);
    *slope = TS / (T.R[lo] - T.R[hi]);
    return (lo + t) * TS;
}

/* recursive domain-transform filter, one horizontal and one vertical pass on a (num, den) pair */
void rf_pass(std::vector<float> &num, std::vector<float> &den, const std::vector<float> &dh,
             const std::vector<float> &dv, int w, int h, float sig_h)
{
    const float a = std::exp(-std::sqrt(2.0f) / sig_h);
    std::vector<float> wh((size_t)w * h), wv((size_t)w * h);
    for (size_t i = 0; i < wh.size(); i++) {
        wh[i] = std::pow(a, dh[i]);
        wv[i] = std::pow(a, dv[i]);
    }
    /* horizontal: dh[y*w+x] = domain distance between x-1 and x */
    for (int y = 0; y < h; y++) {
        float *n = &num[(size_t)y * w], *d = &den[(size_t)y * w];
        const float *ww = &wh[(size_t)y * w];
        for (int x = 1; x < w; x++) {
            n[x] += ww[x] * (n[x - 1] - n[x]);
            d[x] += ww[x] * (d[x - 1] - d[x]);
        }
        for (int x = w - 2; x >= 0; x--) {
            n[x] += ww[x + 1] * (n[x + 1] - n[x]);
            d[x] += ww[x + 1] * (d[x + 1] - d[x]);
        }
    }
    /* vertical: dv[y*w+x] = domain distance between y-1 and y */
    for (int y = 1; y < h; y++) {
        float *n = &num[(size_t)y * w], *d = &den[(size_t)y * w];
        const float *np = n - w, *dp = d - w, *ww = &wv[(size_t)y * w];
        for (int x = 0; x < w; x++) {
            n[x] += ww[x] * (np[x] - n[x]);
            d[x] += ww[x] * (dp[x] - d[x]);
        }
    }
    for (int y = h - 2; y >= 0; y--) {
        float *n = &num[(size_t)y * w], *d = &den[(size_t)y * w];
        const float *nn = n + w, *dn = d + w, *ww = &wv[(size_t)(y + 1) * w];
        for (int x = 0; x < w; x++) {
            n[x] += ww[x] * (nn[x] - n[x]);
            d[x] += ww[x] * (dn[x] - d[x]);
        }
    }
}


/* 2-D running arg-max over a (2 r + 1)^2 window (van Herk / Gil-Werman: prefix and suffix maxima in
   blocks of 2 r + 1, O(1) per sample), borders clipped. key: the values compared; pay: carried along
   with the maximum (nullptr: none). Rows first, then columns, both over whole rows so that the inner
   loops are contiguous. Ties prefer the suffix side. */
void run_argmax(const Img &key, const Img *pay, int r, Img &okey, Img *opay)
{
    const int w = key.w, h = key.h, L = 2 * r + 1;
    const bool hp = pay != nullptr;
    Img k1, p1;
    k1.init(w, h);
    if (hp) p1.init(w, h);
    {
        const int N = w + 2 * r;
        std::vector<float> bk(N), bp(N), pk(N), pp(N), sk(N), sp(N);
        for (int y = 0; y < h; y++) {
            std::fill(bk.begin(), bk.end(), -INFINITY);
            std::memcpy(&bk[r], key.row(y), sizeof(float) * w);
            if (hp) {
                std::fill(bp.begin(), bp.end(), 0.0f);
                std::memcpy(&bp[r], pay->row(y), sizeof(float) * w);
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
            float *ok = k1.row(y), *op = hp ? p1.row(y) : nullptr;
            for (int i = 0; i < w; i++) {
                const bool left = sk[i] >= pk[i + 2 * r];
                ok[i] = left ? sk[i] : pk[i + 2 * r];
                if (hp) op[i] = left ? sp[i] : pp[i + 2 * r];
            }
        }
    }
    /* columns: the same over padded row indices, vectorised across x */
    const int N = h + 2 * r;
    std::vector<float> PK((size_t)N * w), SK((size_t)N * w), PP, SP;
    if (hp) {
        PP.resize((size_t)N * w);
        SP.resize((size_t)N * w);
    }
    std::vector<float> ninf(w, -INFINITY), zero(w, 0.0f);
    auto K = [&](int j) {
        int y = j - r;
        return (y >= 0 && y < h) ? k1.row(y) : ninf.data();
    };
    auto Pr = [&](int j) {
        int y = j - r;
        return (y >= 0 && y < h) ? p1.row(y) : zero.data();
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
    okey.init(w, h);
    if (hp) opay->init(w, h);
    for (int y = 0; y < h; y++) {
        const float *s = &SK[(size_t)y * w], *pv = &PK[(size_t)(y + 2 * r) * w];
        float *o = okey.row(y);
        if (hp) {
            const float *sp_ = &SP[(size_t)y * w], *ppv = &PP[(size_t)(y + 2 * r) * w];
            float *op = opay->row(y);
            for (int x = 0; x < w; x++) {
                const bool left = s[x] >= pv[x];
                o[x] = left ? s[x] : pv[x];
                op[x] = left ? sp_[x] : ppv[x];
            }
        } else
            for (int x = 0; x < w; x++) o[x] = std::max(s[x], pv[x]);
    }
}

/* running max (mx = true) or min over a (2 r + 1)^2 window, borders clipped */
void run_ext(const Img &in, int r, bool mx, Img &out, Img &tmp)
{
    if (mx) {
        run_argmax(in, nullptr, r, out, nullptr);
        return;
    }
    tmp.init(in.w, in.h);
    for (size_t i = 0; i < in.p.size(); i++) tmp.p[i] = -in.p[i];
    run_argmax(tmp, nullptr, r, out, nullptr);
    for (float &v : out.p) v = -v;
}

/* Range ratio at one level: a blurred step of contrast A and Gaussian sigma s has a peak gradient
   A / (sqrt(2 pi) s); with A the local grey range and the local peak gradient (noise power removed)
   over a window a few sigma wide, s = A / (sqrt(2 pi) g). Valid where the range is real (rr_amin, and
   the gradient 3 x its noise) and s lies in [rr_lo, rr_hi] level px, so that the window holds the
   whole edge. Cells of the output grid not yet set take the estimate at their centre. */
int rr_level(const Img &I, const Kern &k1, const sharp_defocus_params &P, int l, int step, int gw, int gh,
             std::vector<float> &num, std::vector<float> &den, std::vector<uint8_t> &have, float *gnoise)
{
    Img gx, gy, tmp, sm, G, Amx, Amn;
    grad(I, k1, gx, gy, tmp);
    const int w = I.w, h = I.h;
    G.init(w, h);
    for (size_t i = 0; i < G.p.size(); i++) G.p[i] = gx.p[i] * gx.p[i] + gy.p[i] * gy.p[i];
    float gn2;
    {
        std::vector<float> v;
        const int st = (w * h > 1 << 18) ? 2 : 1;
        for (int y = 0; y < h; y += st)
            for (int x = 0; x < w; x += st) v.push_back(G.row(y)[x]);
        std::nth_element(v.begin(), v.begin() + v.size() / 4, v.end());
        gn2 = v[v.size() / 4] / (float)std::log(4.0 / 3.0);
    }
    if (gnoise) *gnoise = std::sqrt(gn2);
    const int r = std::max(1, P.rr_win / 2);
    conv_h(I, k1.g, k1.r, tmp);
    conv_v(tmp, k1.g, k1.r, sm);
    run_ext(sm, r, true, Amx, tmp);
    run_ext(sm, r, false, Amn, tmp);
    const float scl = (float)(1 << l), k = 1.0f / std::sqrt(2.0f * 3.14159265f);
    /* per pixel: the range centred on it and its blur estimate (NaN where not measurable) */
    Img S;
    S.init(w, h);
    for (size_t i = 0; i < S.p.size(); i++) {
        const float A = Amx.p[i] - Amn.p[i], g2 = G.p[i] - gn2;
        S.p[i] = (A > P.rr_amin && g2 > P.rr_gsnr * P.rr_gsnr * gn2) ? A * k / std::sqrt(g2) : NAN;
    }
    /* each pixel takes the estimate of the strongest gradient within r (arg-max carry) */
    Img Gv, Sv;
    run_argmax(G, &S, r, Gv, &Sv);
    int n = 0;
    for (int cy = 0; cy < gh; cy++)
        for (int cx = 0; cx < gw; cx++) {
            const size_t ci = (size_t)cy * gw + cx;
            if (have[ci]) continue;
            const int x = std::min(w - 1, (int)((cx + 0.5f) * step / scl)),
                      y = std::min(h - 1, (int)((cy + 0.5f) * step / scl));
            const float sm_ = Sv.p[(size_t)y * w + x];
            if (!(sm_ >= P.rr_lo && sm_ <= P.rr_hi)) continue;
            /* the sigma-1 derivative kernel and the pixel aperture add 1 + 1/12 level px^2 */
            const float s = std::sqrt(std::max(sm_ * sm_ - 1.0833f, 0.0f));
            num[ci] = std::log(std::max(s * scl, 0.25f));
            den[ci] = 1.0f;
            have[ci] = 1;
            n++;
        }
    return n;
}

}  // namespace

extern "C" {

SHARP_API int sharp_defocus_version(void) { return SHARP_DEFOCUS_VERSION; }

SHARP_API void sharp_defocus_params_default(sharp_defocus_params *p)
{
    if (!p) return;
    std::memset(p, 0, sizeof(*p));
    p->noise_sigma = 0.0f;
    p->step = 4;
    p->max_level = 4;
    p->snr_min = 5.0f;
    p->fill_ss = 24.0f;
    p->fill_sr = 12.0f;
    p->fill_iters = 3;
    p->conf_k = 0.02f;
    p->s_max = 2.5f;
    p->s_min_coarse = 0.6f;
    p->min_neigh = 1;
    p->noise_q = 1.0f;
    p->method = 1;
    p->rr_win = 13;
    p->rr_amin = 8.0f;
    p->rr_lo = 0.3f;
    p->rr_hi = 2.2f;
    p->rr_gsnr = 3.0f;
}

SHARP_API int sharp_defocus_map_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                   const sharp_defocus_params *par, float *sigma, float *conf, float *sparse,
                                   sharp_defocus_info *info)
{
    auto t0 = std::chrono::steady_clock::now();
    sharp_defocus_params P;
    if (par) P = *par;
    else sharp_defocus_params_default(&P);
    if (!gray || width < 16 || height < 16 || stride < width) return SHARP_E_ARG;
    if ((int64_t)width * height > ((int64_t)1 << 26)) return SHARP_E_ARG;
    int ls = 0;
    if (P.step < 1 || P.step > 16 || (P.step & (P.step - 1))) return SHARP_E_ARG;
    while ((1 << ls) < P.step) ls++;
    if (!(P.snr_min > 0) || !(P.fill_ss > 0) || !(P.fill_sr > 0) || P.fill_iters < 1 || P.fill_iters > 8 ||
        !(P.conf_k > 0) || !(P.s_max > 0) || P.max_level < 0 || !std::isfinite(P.noise_sigma) || P.method < 0 ||
        P.method > 1 || (P.method == 1 && (P.rr_win < 3 || P.rr_win > 63 || !(P.rr_hi > P.rr_lo) || !(P.rr_gsnr >= 0))))
        return SHARP_E_ARG;
    const int maxl = std::min(P.max_level, 6);
    const Table &T = table();

    /* pyramid */
    std::vector<Img> L(1);
    L[0].init(width, height);
    for (int y = 0; y < height; y++) {
        const uint8_t *s = gray + (ptrdiff_t)y * stride;
        float *o = L[0].row(y);
        for (int x = 0; x < width; x++) o[x] = (float)s[x];
    }
    while ((int)L.size() <= std::max(maxl, ls)) {
        const Img &a = L.back();
        if (a.w / 2 < 16 || a.h / 2 < 16) {
            if ((int)L.size() <= ls) return SHARP_E_ARG;
            break;
        }
        Img b;
        b.init(a.w / 2, a.h / 2);
        for (int y = 0; y < b.h; y++) {
            const float *r0 = a.row(2 * y), *r1 = a.row(2 * y + 1);
            float *o = b.row(y);
            for (int x = 0; x < b.w; x++) o[x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
        }
        L.push_back(std::move(b));
    }
    const int nl = std::min((int)L.size(), maxl + 1);
    const int gw = L[ls].w, gh = L[ls].h;
    const size_t gn = (size_t)gw * gh;
    std::vector<float> num(gn, 0.0f), den(gn, 0.0f);
    sharp_defocus_info inf;
    std::memset(&inf, 0, sizeof(inf));
    inf.gw = gw;
    inf.gh = gh;
    Img gx1, gy1, gx2, gy2, tmp;
    const float tan225 = 0.41421356f;
    if (P.method == 1) {
        std::vector<uint8_t> have(gn, 0);
        for (int l = 0; l < nl; l++) {
            float gnz = 0;
            int n = rr_level(L[l], T.k1, P, l, P.step, gw, gh, num, den, have, &gnz);
            if (l < 6) {
                inf.points_level[l] = n;
                inf.noise_level[l] = gnz;
            }
            inf.points += n;
        }
    }
    for (int l = 0; l < (P.method == 0 ? nl : 0); l++) {
        const Img &I = L[l];
        float sn = noise_est(I);
        if (l == 0 && P.noise_sigma > 0) sn = P.noise_sigma;
        sn = std::max(sn, 0.25f / (float)(1 << l));   /* 8-bit quantisation floor */
        if (l < 6) inf.noise_level[l] = sn;
        if (l == 0) inf.noise_sigma = sn;
        float b1 = (float)(2.0 * sn * sn * T.k1.sd2 * T.k1.sg2), b2 = (float)(2.0 * sn * sn * T.k2.sd2 * T.k2.sg2);
        grad(I, T.k1, gx1, gy1, tmp);
        grad(I, T.k2, gx2, gy2, tmp);
        const int w = I.w, h = I.h, m = T.k2.r;
        std::vector<float> M2((size_t)w * h), M1((size_t)w * h);
        for (size_t i = 0; i < M2.size(); i++) {
            M2[i] = gx2.p[i] * gx2.p[i] + gy2.p[i] * gy2.p[i];
            M1[i] = gx1.p[i] * gx1.p[i] + gy1.p[i] * gy1.p[i];
        }
        if (P.noise_q > 0) {
            /* empirical noise power of each gradient: 25th percentile of |g|^2; for a Rayleigh |g| with
               per-component sigma c, P25(|g|^2) = 2 c^2 ln(4/3), and the bias E|g|^2 = 2 c^2 */
            auto q25 = [&](const std::vector<float> &M) {
                std::vector<float> v;
                const int st = (w * h > 1 << 18) ? 2 : 1;
                v.reserve(M.size() / (st * st) + 1);
                for (int y = m; y < h - m; y += st)
                    for (int x = m; x < w - m; x += st) v.push_back(M[(size_t)y * w + x]);
                if (v.empty()) return 0.0f;
                std::nth_element(v.begin(), v.begin() + v.size() / 4, v.end());
                return v[v.size() / 4] / (float)std::log(4.0 / 3.0);
            };
            const float q = P.noise_q * P.noise_q;
            b1 = std::max(b1, q * q25(M1));
            b2 = std::max(b2, q * q25(M2));
        }
        /* the sigma-1 gradient is the noisier one: the thresholds use its noise magnitude sqrt(b1) */
        const float nb1 = std::sqrt(b1);
        const float thr2 = b2 + P.snr_min * P.snr_min * b1;
        /* edge candidates: NMS maxima of the sigma-2 gradient above the threshold */
        std::vector<uint8_t> E((size_t)w * h, 0);
        for (int y = m; y < h - m; y++) {
            const float *p = &M2[(size_t)y * w], *pu = p - w, *pd = p + w;
            const float *cx = gx2.row(y), *cy = gy2.row(y);
            for (int x = m; x < w - m; x++) {
                const float v = p[x];
                if (v < thr2) continue;
                float ax = std::fabs(cx[x]), ay = std::fabs(cy[x]);
                float n1, n2;
                if (tan225 * ax >= ay) {
                    n1 = p[x - 1];
                    n2 = p[x + 1];
                } else if (tan225 * ay >= ax) {
                    n1 = pu[x];
                    n2 = pd[x];
                } else if (cx[x] * cy[x] > 0.0f) {
                    n1 = pu[x - 1];
                    n2 = pd[x + 1];
                } else {
                    n1 = pu[x + 1];
                    n2 = pd[x - 1];
                }
                if (v >= n1 && v > n2) E[(size_t)y * w + x] = 1;
            }
        }
        const float scl = (float)(1 << l);
        int npts = 0;
        for (int y = m; y < h - m; y++) {
            const float *p = &M2[(size_t)y * w];
            const float *cx = gx2.row(y), *cy = gy2.row(y);
            for (int x = m; x < w - m; x++) {
                size_t i = (size_t)y * w + x;
                if (!E[i]) continue;
                if (P.min_neigh > 0) {
                    int nn = E[i - w - 1] + E[i - w] + E[i - w + 1] + E[i - 1] + E[i + 1] + E[i + w - 1] + E[i + w] +
                             E[i + w + 1];
                    if (nn < P.min_neigh) continue;
                }
                const float v = p[x];
                float ax = std::fabs(cx[x]), ay = std::fabs(cy[x]);
                int ox, oy;
                if (tan225 * ax >= ay) {
                    ox = 1;
                    oy = 0;
                } else if (tan225 * ay >= ax) {
                    ox = 0;
                    oy = 1;
                } else if (cx[x] * cy[x] > 0.0f) {
                    ox = 1;
                    oy = 1;
                } else {
                    ox = -1;
                    oy = 1;
                }
                /* sigma-1 gradient: max of 3 samples along the normal */
                float g1 = std::max(M1[i], std::max(M1[i - ox - (ptrdiff_t)oy * w], M1[i + ox + (ptrdiff_t)oy * w]));
                float g1c = std::sqrt(std::max(g1 - b1, 0.0f)), g2c = std::sqrt(std::max(v - b2, 0.0f));
                if (!(g2c > 0)) continue;
                float r = g1c / g2c, slope;
                float s = table_inv(T, r, &slope);
                if (s < 0 || s > P.s_max) continue;
                if (l > 0 && s < P.s_min_coarse) continue;
                float snr = g2c / nb1;
                /* relative noise of r: dominated by the sigma-1 amplitude, about 1 / (its snr) */
                float rel = nb1 / std::max(g1c, 1e-6f);
                float dlog = slope * r * rel / (s + 0.3f);
                float wv = std::min(1.0f, 0.25f + 0.75f * (snr - P.snr_min) / (2.0f * P.snr_min));
                wv *= 1.0f / (1.0f + (dlog / 0.3f) * (dlog / 0.3f));
                float sig = std::max(s * scl, 0.25f);
                /* full-res centre of the level pixel, then the grid cell */
                float X = (x + 0.5f) * scl - 0.5f, Y = (y + 0.5f) * scl - 0.5f;
                int gxx = std::min(gw - 1, std::max(0, (int)(X / P.step))),
                    gyy = std::min(gh - 1, std::max(0, (int)(Y / P.step)));
                num[(size_t)gyy * gw + gxx] += wv * std::log(sig);
                den[(size_t)gyy * gw + gxx] += wv;
                npts++;
            }
        }
        if (l < 6) inf.points_level[l] = npts;
        inf.points += npts;
    }
    if (sparse)
        for (size_t i = 0; i < gn; i++) sparse[i] = den[i] > 0 ? std::exp(num[i] / den[i]) : NAN;

    /* edge-aware fill on the grid */
    {
        const Img &G = L[ls];
        std::vector<float> dh(gn, 1.0f), dv(gn, 1.0f);
        const float k = P.fill_ss / P.fill_sr;
        for (int y = 0; y < gh; y++)
            for (int x = 0; x < gw; x++) {
                const float c = G.row(y)[x];
                if (x > 0) dh[(size_t)y * gw + x] = 1.0f + k * std::fabs(c - G.row(y)[x - 1]);
                if (y > 0) dv[(size_t)y * gw + x] = 1.0f + k * std::fabs(c - G.row(y - 1)[x]);
            }
        const int N = P.fill_iters;
        for (int it = 0; it < N; it++) {
            float sh = P.fill_ss * std::sqrt(3.0f) * std::pow(2.0f, (float)(N - it - 1)) /
                       std::sqrt(std::pow(4.0f, (float)N) - 1.0f);
            rf_pass(num, den, dh, dv, gw, gh, sh);
        }
        for (size_t i = 0; i < gn; i++) {
            const bool ok = den[i] > 1e-6f;
            if (sigma) sigma[i] = ok ? std::exp(num[i] / den[i]) : NAN;
            if (conf) conf[i] = ok ? den[i] / (den[i] + P.conf_k) : 0.0f;
        }
    }
    inf.ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (info) *info = inf;
    return SHARP_OK;
}

}  // extern "C"
