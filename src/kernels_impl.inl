/* Sharpness kernels, compiled once per ISA (see simd.h). Included by kernels_*.cpp inside a
 * namespace with SHARP_ISA_LEVEL and SHARP_ISA_NS set. Everything element-wise goes through the
 * VF vector type; the per-tile / per-point stages (quantiles, edge points) are scalar.
 *
 * Layout of the work (W x H crop = box + margin):
 *   full res:  Y, G1(Y) (noise residual, band-pass), G2(Y) and its gradient magnitude (fine
 *              scale of the outline blur), central-difference gradient magnitude (steepness)
 *   half res (2x2 binned): local range, structure-tensor coherence of the full-res gradient
 *              products, the coarse scale of the outline blur (G2 of the binned image ~ G4 at
 *              full res), its structure tensor and the NMS edge points.
 * The half-res stages cost a quarter of the pixels and half the taps; the quantities they
 * approximate are smooth at that scale (Gaussians of sigma >= 1.5 full-res px).
 */
#include "simd.h"
#include "internal.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace sharp { namespace SHARP_ISA_NS {

static const int N = VF::N;

/* ------------------------------------------------------------------ separable Gaussian blur */

/* horizontal pass of one row; p is the row padded by r edge values on each side. Symmetric
 * taps: out[x] = k[r] p[x+r] + sum_{i<r} k[i] (p[x+i] + p[x+n-1-i]) */
static inline void hpass_row(const float *p, int W, const float *k, int r, float *out)
{
    const int n = 2 * r + 1;
    int x = 0;
    for (; x + N <= W; x += N) {
        VF acc = VF::set1(k[r]) * VF::load(p + x + r);
        for (int i = 0; i < r; i++)
            acc = acc + VF::set1(k[i]) * (VF::load(p + x + i) + VF::load(p + x + n - 1 - i));
        acc.store(out + x);
    }
    if (x < W) {
        int m = W - x;
        VF acc = VF::set1(k[r]) * VF::loadn(p + x + r, m);
        for (int i = 0; i < r; i++)
            acc = acc + VF::set1(k[i]) * (VF::loadn(p + x + i, m) + VF::loadn(p + x + n - 1 - i, m));
        acc.storen(out + x, m);
    }
}

/* vertical pass: out row = sum over taps of tmp rows (pointers precomputed, clamped) */
static inline void vpass_row(const float *const *rows, int W, const float *k, int r, float *out)
{
    const int n = 2 * r + 1;
    int x = 0;
    for (; x + N <= W; x += N) {
        VF acc = VF::set1(k[r]) * VF::load(rows[r] + x);
        for (int i = 0; i < r; i++)
            acc = acc + VF::set1(k[i]) * (VF::load(rows[i] + x) + VF::load(rows[n - 1 - i] + x));
        acc.store(out + x);
    }
    if (x < W) {
        int m = W - x;
        VF acc = VF::set1(k[r]) * VF::loadn(rows[r] + x, m);
        for (int i = 0; i < r; i++)
            acc = acc + VF::set1(k[i]) * (VF::loadn(rows[i] + x, m) + VF::loadn(rows[n - 1 - i] + x, m));
        acc.storen(out + x, m);
    }
}

/* dst = gaussian(src) with edge replication; tmp: W*H scratch; pad: W + 2r scratch. dst may be src. */
static void gblur(const float *src, float *dst, float *tmp, float *pad, int W, int H, const GKernel &g)
{
    const int r = g.r, n = 2 * r + 1;
    for (int y = 0; y < H; y++) {
        const float *s = src + (size_t)y * W;
        for (int i = 0; i < r; i++) {
            pad[i] = s[0];
            pad[r + W + i] = s[W - 1];
        }
        memcpy(pad + r, s, sizeof(float) * (size_t)W);
        hpass_row(pad, W, g.k, r, tmp + (size_t)y * W);
    }
    const float *rows[64];
    for (int y = 0; y < H; y++) {
        for (int i = 0; i < n; i++)
            rows[i] = tmp + (size_t)clampi(y + i - r, 0, H - 1) * W;
        vpass_row(rows, W, g.k, r, dst + (size_t)y * W);
    }
}

/* ------------------------------------------------------------------ element-wise helpers */

static void u8_to_f32(const uint8_t *src, ptrdiff_t stride, int W, int H, float *dst)
{
    for (int y = 0; y < H; y++) {
        const uint8_t *s = src + (ptrdiff_t)y * stride;
        float *o = dst + (size_t)y * W;
        int x = 0;
        for (; x + N <= W; x += N)
            VF::load_u8(s + x).store(o + x);
        if (x < W)
            VF::loadn_u8(s + x, W - x).storen(o + x, W - x);
    }
}

/* central-difference gradients (scale s), 0 at the image border */
static void grads(const float *y, int W, int H, float s, float *gx, float *gy)
{
    const VF half = VF::set1(s);
    for (int r = 0; r < H; r++) {
        const float *row = y + (size_t)r * W;
        float *ox = gx + (size_t)r * W, *oy = gy + (size_t)r * W;
        ox[0] = 0.0f; ox[W - 1] = 0.0f;
        int x = 1;
        for (; x + N <= W - 1; x += N)
            (half * (VF::load(row + x + 1) - VF::load(row + x - 1))).store(ox + x);
        if (x < W - 1) {
            int m = W - 1 - x;
            (half * (VF::loadn(row + x + 1, m) - VF::loadn(row + x - 1, m))).storen(ox + x, m);
        }
        if (r == 0 || r == H - 1) {
            memset(oy, 0, sizeof(float) * (size_t)W);
            continue;
        }
        const float *up = row - W, *dn = row + W;
        x = 0;
        for (; x + N <= W; x += N)
            (half * (VF::load(dn + x) - VF::load(up + x))).store(oy + x);
        if (x < W)
            (half * (VF::loadn(dn + x, W - x) - VF::loadn(up + x, W - x))).storen(oy + x, W - x);
    }
}

/* gradient magnitude of the central differences (scale s) in one pass; 0 on the border */
static void grad_mag(const float *y, int W, int H, float s, float *out)
{
    const VF half = VF::set1(s);
    for (int r = 0; r < H; r++) {
        const float *row = y + (size_t)r * W;
        float *o = out + (size_t)r * W;
        if (r == 0 || r == H - 1) {
            memset(o, 0, sizeof(float) * (size_t)W);
            continue;
        }
        const float *up = row - W, *dn = row + W;
        o[0] = 0.0f; o[W - 1] = 0.0f;
        int x = 1;
        for (; x + N <= W - 1; x += N) {
            VF gx = half * (VF::load(row + x + 1) - VF::load(row + x - 1));
            VF gy = half * (VF::load(dn + x) - VF::load(up + x));
            vsqrt(gx * gx + gy * gy).store(o + x);
        }
        if (x < W - 1) {
            int m = W - 1 - x;
            VF gx = half * (VF::loadn(row + x + 1, m) - VF::loadn(row + x - 1, m));
            VF gy = half * (VF::loadn(dn + x, m) - VF::loadn(up + x, m));
            vsqrt(gx * gx + gy * gy).storen(o + x, m);
        }
    }
}

/* out = sqrt(a*a + b*b) */
static void hypot_map(const float *a, const float *b, size_t n, float *out)
{
    size_t i = 0;
    for (; i + N <= n; i += N) {
        VF va = VF::load(a + i), vb = VF::load(b + i);
        vsqrt(va * va + vb * vb).store(out + i);
    }
    if (i < n) {
        int m = (int)(n - i);
        VF va = VF::loadn(a + i, m), vb = VF::loadn(b + i, m);
        vsqrt(va * va + vb * vb).storen(out + i, m);
    }
}

/* a*a, b*b, a*b into three buffers (same grid) */
static void products(const float *a, const float *b, size_t n, float *aa, float *bb, float *ab)
{
    size_t i = 0;
    for (; i + N <= n; i += N) {
        VF va = VF::load(a + i), vb = VF::load(b + i);
        (va * va).store(aa + i);
        (vb * vb).store(bb + i);
        (va * vb).store(ab + i);
    }
    if (i < n) {
        int m = (int)(n - i);
        VF va = VF::loadn(a + i, m), vb = VF::loadn(b + i, m);
        (va * va).storen(aa + i, m);
        (vb * vb).storen(bb + i, m);
        (va * vb).storen(ab + i, m);
    }
}

/* 2x2 binned products of full-res gradients: aa, bb, ab on the (W/2 x H/2) grid = sums of the
 * four products (the tensor blur normalises them anyway) */
static void products_bin2(const float *gx, const float *gy, int W, int w, int h, float *aa, float *bb, float *ab)
{
    for (int i = 0; i < h; i++) {
        const float *x0 = gx + (size_t)(2 * i) * W, *x1 = x0 + W;
        const float *y0 = gy + (size_t)(2 * i) * W, *y1 = y0 + W;
        float *oa = aa + (size_t)i * w, *ob = bb + (size_t)i * w, *oc = ab + (size_t)i * w;
        for (int j = 0; j < w; j++) {
            float a0 = x0[2 * j], a1 = x0[2 * j + 1], a2 = x1[2 * j], a3 = x1[2 * j + 1];
            float b0 = y0[2 * j], b1 = y0[2 * j + 1], b2 = y1[2 * j], b3 = y1[2 * j + 1];
            oa[j] = ((a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3));
            ob[j] = ((b0 * b0 + b1 * b1) + (b2 * b2 + b3 * b3));
            oc[j] = ((a0 * b0 + a1 * b1) + (a2 * b2 + a3 * b3));
        }
    }
}

/* 2x2 mean binning of Y */
static void bin2(const float *y, int W, int w, int h, float *b)
{
    for (int i = 0; i < h; i++) {
        const float *r0 = y + (size_t)(2 * i) * W, *r1 = r0 + W;
        float *o = b + (size_t)i * w;
        for (int j = 0; j < w; j++) {
            float s = r0[2 * j] + r1[2 * j];
            s = s + r0[2 * j + 1];
            s = s + r1[2 * j + 1];
            o[j] = 0.25f * s;
        }
    }
}

/* coherence = sqrt((a-b)^2 + 4c^2) / (a + b + eps) of a blurred structure tensor; written over a */
static void coherence(float *a, const float *b, const float *c, size_t n, float eps)
{
    const VF four = VF::set1(4.0f), ve = VF::set1(eps);
    size_t i = 0;
    for (; i + N <= n; i += N) {
        VF va = VF::load(a + i), vb = VF::load(b + i), vc = VF::load(c + i);
        VF d = va - vb;
        (vsqrt(d * d + four * (vc * vc)) / (va + vb + ve)).store(a + i);
    }
    if (i < n) {
        int m = (int)(n - i);
        VF va = VF::loadn(a + i, m), vb = VF::loadn(b + i, m), vc = VF::loadn(c + i, m);
        VF d = va - vb;
        (vsqrt(d * d + four * (vc * vc)) / (va + vb + ve)).storen(a + i, m);
    }
}

/* ------------------------------------------------------------------ local range (half res) */

/* running max (mx) or min over a centred window of k samples along x or y (edges clamped), by
 * doubling; cur is w x h, tmp holds the padded copy */
static void run_axis(float *cur, float *tmp, int w, int h, int k, int axis, bool mx)
{
    int r = k / 2;
    int L = axis == 1 ? w : h;
    int P = L + k - 1;
    if (axis == 1) {
        const int PW = P;
        for (int y = 0; y < h; y++) {
            const float *s = cur + (size_t)y * w;
            float *o = tmp + (size_t)y * PW;
            for (int i = 0; i < P; i++)
                o[i] = s[clampi(i - r, 0, L - 1)];
        }
        int width = 1;
        while (width < k) {
            int step = std::min(width, k - width);
            int len = P - step;
            for (int y = 0; y < h; y++) {
                float *o = tmp + (size_t)y * PW;
                int x = 0;
                for (; x + N <= len; x += N) {
                    VF a = VF::load(o + x), b = VF::load(o + x + step);
                    (mx ? vmax(a, b) : vmin(a, b)).store(o + x);
                }
                for (; x < len; x++)
                    o[x] = mx ? std::max(o[x], o[x + step]) : std::min(o[x], o[x + step]);
            }
            width += step;
            P = len;
        }
        for (int y = 0; y < h; y++)
            memcpy(cur + (size_t)y * w, tmp + (size_t)y * PW, sizeof(float) * (size_t)w);
    } else {
        for (int i = 0; i < P; i++)
            memcpy(tmp + (size_t)i * w, cur + (size_t)clampi(i - r, 0, L - 1) * w, sizeof(float) * (size_t)w);
        int width = 1;
        while (width < k) {
            int step = std::min(width, k - width);
            int len = P - step;
            for (int y = 0; y < len; y++) {
                float *o = tmp + (size_t)y * w;
                const float *b2 = tmp + (size_t)(y + step) * w;
                int x = 0;
                for (; x + N <= w; x += N) {
                    VF a = VF::load(o + x), b = VF::load(b2 + x);
                    (mx ? vmax(a, b) : vmin(a, b)).store(o + x);
                }
                for (; x < w; x++)
                    o[x] = mx ? std::max(o[x], b2[x]) : std::min(o[x], b2[x]);
            }
            width += step;
            P = len;
        }
        memcpy(cur, tmp, sizeof(float) * (size_t)w * h);
    }
}

/* range on the binned image b (w x h): max - min over kb x kb, into rng; mxv/mnv/tmp scratch */
static void local_range_half(const float *b, int w, int h, int kb, float *rng, float *mnv, float *tmp)
{
    size_t n = (size_t)w * h;
    memcpy(rng, b, sizeof(float) * n);
    memcpy(mnv, b, sizeof(float) * n);
    run_axis(rng, tmp, w, h, kb, 0, true);
    run_axis(rng, tmp, w, h, kb, 1, true);
    run_axis(mnv, tmp, w, h, kb, 0, false);
    run_axis(mnv, tmp, w, h, kb, 1, false);
    size_t i = 0;
    for (; i + N <= n; i += N)
        (VF::load(rng + i) - VF::load(mnv + i)).store(rng + i);
    for (; i < n; i++)
        rng[i] = rng[i] - mnv[i];
}

/* ------------------------------------------------------------------ statistics helpers */

static float quantile_sorted(std::vector<float> &v, double q)
{
    if (v.empty())
        return NAN;
    std::sort(v.begin(), v.end());
    double pos = q * (double)(v.size() - 1);
    size_t lo = (size_t)pos;
    double f = pos - (double)lo;
    if (lo + 1 >= v.size())
        return v[lo];
    return (float)((1.0 - f) * v[lo] + f * v[lo + 1]);
}

/* weighted quantile: value at which the cumulative weight reaches q of the total */
static float weighted_quantile(std::vector<std::pair<float, float>> &sw, double q)
{
    if (sw.empty())
        return NAN;
    std::sort(sw.begin(), sw.end(), [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0;
    for (auto &p : sw) tot += p.second;
    double acc = 0.0;
    for (auto &p : sw) {
        acc += p.second;
        if (acc / tot >= q)
            return p.first;
    }
    return sw.back().first;
}

/* sum and sum of squares of (a - b) over a 16-wide row segment */
static inline void row16_stats(const float *a, const float *b, float &s1, float &s2)
{
    if (N >= 16) {
        VF d = VF::loadn(a, 16) - VF::loadn(b, 16);
        s1 = hsum(d);
        s2 = hsum(d * d);
    } else if (N == 8) {
        VF d0 = VF::load(a) - VF::load(b), d1 = VF::load(a + 8) - VF::load(b + 8);
        s1 = hsum(d0 + d1);
        s2 = hsum(d0 * d0 + d1 * d1);
    } else {
        s1 = 0.0f; s2 = 0.0f;
        for (int i = 0; i < 16; i++) { float d = a[i] - b[i]; s1 += d; s2 += d * d; }
    }
}

/* ------------------------------------------------------------------ the measurement */

/* Y: float crop W x H; box (x0, y0, x1, y1) inside it. Fills every feature of `f`. */
static void measure_crop(const float *Y, int W, int H, const int box[4], const Params &P, Workspace &ws, Features &f)
{
    Stopwatch sw_;
    const size_t n = (size_t)W * H;
    const int x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
    const int bw = x1 - x0, bh = y1 - y0;
    const int w = W / 2, h = H / 2;
    const size_t nh = (size_t)w * h;
    /* full-res buffers */
    float *B1 = ws.buf(0, n), *B2 = ws.buf(1, n), *GX = ws.buf(2, n), *GY = ws.buf(3, n), *MG = ws.buf(4, n);
    float *T = ws.buf(5, n), *pad = ws.buf(6, (size_t)W + 64);
    /* half-res buffers */
    float *Yb = ws.buf(7, nh), *RG = ws.buf(8, nh), *HA = ws.buf(9, nh), *HB = ws.buf(10, nh), *HC = ws.buf(11, nh);
    float *HT = ws.buf(12, nh + (size_t)(w + 32) * (h + 32)), *HCX = ws.buf(13, nh), *HCY = ws.buf(14, nh), *HP = ws.buf(15, nh);
    float *HCO = ws.buf(16, nh);
    float *B3 = ws.buf(17, n), *Ybs = ws.buf(18, nh), *RGs = ws.buf(19, nh);
    float *GX1 = ws.buf(20, n), *GY1 = ws.buf(21, n), *HA1 = ws.buf(22, nh), *HB1 = ws.buf(23, nh), *HC1 = ws.buf(24, nh);
    for (int i = 0; i < 16; i++) f.xf[i] = NAN;
    float Nop[7];                                  /* NLF-normalised noise energy per operator (see below) */
    for (int i = 0; i < 7; i++) Nop[i] = NAN;

    /* --- half-res image, local range, noise sigma ---------------------------------------- */
    bin2(Y, W, w, h, Yb);
    local_range_half(Yb, w, h, P.range_kb, RG, HA, HT);
    gblur(Yb, Ybs, HT, pad, w, h, P.gs_half);         /* Ybs = G_0.75(Yb): noise-suppressed half-res image */
    local_range_half(Ybs, w, h, P.range_kb, RGs, HA, HT);
    gblur(Y, B1, T, pad, W, H, P.g1);                 /* B1 = G_1(Y) */
    gblur(Y, B2, T, pad, W, H, P.g05);                /* B2 = G_0.5(Y) */
    gblur(Y, B3, T, pad, W, H, P.g2);                 /* B3 = G_2(Y) */
    {
        int nb_y = H / 16, nb_x = W / 16;
        std::vector<float> rb, hb, bmean;
        rb.reserve((size_t)nb_y * nb_x);
        hb.reserve((size_t)nb_y * nb_x);
        for (int by = 0; by < nb_y; by++)
            for (int bx = 0; bx < nb_x; bx++) {
                float sr = 0.0f, sm = 0.0f;
                double s1 = 0.0, s2 = 0.0;
                for (int yy = by * 8; yy < by * 8 + 8; yy++) {      /* range: 8 x 8 half-res samples */
                    const float *ry = RG + (size_t)yy * w + bx * 8, *my = Yb + (size_t)yy * w + bx * 8;
                    for (int xx = 0; xx < 8; xx++) { sr += ry[xx]; sm += my[xx]; }
                }
                bmean.push_back(sm / 64.0f);
                for (int yy = by * 16; yy < by * 16 + 16; yy++) {
                    float a, b;
                    row16_stats(Y + (size_t)yy * W + bx * 16, B1 + (size_t)yy * W + bx * 16, a, b);
                    s1 += a; s2 += b;
                }
                rb.push_back(sr / 64.0f);
                double m = s1 / 256.0;
                hb.push_back((float)std::sqrt(std::max(0.0, s2 / 256.0 - m * m)));
            }
        f.noise_sigma = NAN;
        if (nb_y >= 2 && nb_x >= 2) {
            std::vector<float> rs(rb);
            float thr = quantile_sorted(rs, 0.25);
            std::vector<float> sel;
            std::vector<float> ev[7];
            for (size_t i = 0; i < rb.size(); i++)
                if (rb[i] <= thr) {
                    sel.push_back(hb[i]);
                    /* noise energy of every operator the features use, in this flat block */
                    const int by = (int)(i / (size_t)nb_x), bx = (int)(i % (size_t)nb_x);
                    const float s2 = P.nlf2[clampi((int)(bmean[i] + 0.5f), 0, 255)];
                    double a[7][3];
                    for (int k = 0; k < 7; k++) a[k][0] = a[k][1] = a[k][2] = 0.0;
                    int cnt = 0, cntg = 0;
                    for (int yy = by * 16; yy < by * 16 + 16; yy++) {
                        const float *yr = Y + (size_t)yy * W, *b1 = B1 + (size_t)yy * W, *b2 = B2 + (size_t)yy * W, *b3 = B3 + (size_t)yy * W;
                        for (int xx = bx * 16; xx < bx * 16 + 16; xx++) {
                            float d1 = b2[xx] - b1[xx], d2 = b1[xx] - b3[xx];
                            a[1][0] += d1; a[1][2] += (double)d1 * d1;
                            a[2][0] += d2; a[2][2] += (double)d2 * d2;
                            cnt++;
                            if (yy < 1 || yy > H - 2 || xx < 1 || xx > W - 2) continue;
                            const float *img[4] = {yr, b2, b1, b3};
                            for (int k = 0; k < 4; k++) {
                                const float *q = img[k];
                                float gx = 0.5f * (q[xx + 1] - q[xx - 1]), gy = 0.5f * (q[xx + W] - q[xx - W]);
                                a[3 + k][0] += gx; a[3 + k][1] += gy; a[3 + k][2] += (double)gx * gx + (double)gy * gy;
                            }
                            cntg++;
                        }
                    }
                    ev[0].push_back(hb[i] * hb[i] / s2);
                    for (int k = 1; k < 3; k++) {
                        double m = a[k][0] / cnt;
                        ev[k].push_back((float)((a[k][2] / cnt - m * m) / s2));
                    }
                    if (cntg > 16)
                        for (int k = 3; k < 7; k++) {
                            double mx = a[k][0] / cntg, my = a[k][1] / cntg;
                            ev[k].push_back((float)((a[k][2] / cntg - mx * mx - my * my) / s2));
                        }
                }
            for (int k = 0; k < 7; k++)
                if (!ev[k].empty()) Nop[k] = quantile_sorted(ev[k], 0.5);
            if (!sel.empty()) {
                float med = quantile_sorted(sel, 0.5);
                float s = med / 0.62f;
                f.noise_sigma = s > 0.0f ? s : NAN;
            }
        }
    }
    const float sn = f.noise_sigma;
    sw_.mark(0);

    /* --- gradients; structure-tensor coherence on the half grid -------------------------- */
    grads(Y, W, H, 0.5f, GX, GY);
    hypot_map(GX, GY, n, MG);                          /* MG = |grad| */
    products_bin2(GX, GY, W, w, h, HA, HB, HC);
    gblur(HA, HA, HT, pad, w, h, P.gt_half);
    gblur(HB, HB, HT, pad, w, h, P.gt_half);
    gblur(HC, HC, HT, pad, w, h, P.gt_half);
    coherence(HA, HB, HC, nh, 1e-6f);                  /* HA = coherence (half) */
    const int gate = getenv("SHARP_GATE") ? atoi(getenv("SHARP_GATE")) : 1;
    const bool userg = getenv("SHARP_RG") != nullptr;
    const bool aggmed = getenv("SHARP_AGG") != nullptr;
    grads(gate == 3 ? B3 : B1, W, H, 0.5f, GX1, GY1);                   /* coherence of the G1 gradient: noise-robust gate */
    products_bin2(GX1, GY1, W, w, h, HA1, HB1, HC1);
    gblur(HA1, HA1, HT, pad, w, h, P.gt_half);
    gblur(HB1, HB1, HT, pad, w, h, P.gt_half);
    gblur(HC1, HC1, HT, pad, w, h, P.gt_half);
    coherence(HA1, HB1, HC1, nh, 1e-6f);
    sw_.mark(1);

    /* --- per-tile coherent edge steepness ------------------------------------------------ */
    {
        std::vector<float> tv, ratios;
        std::vector<std::pair<float, float>> cand;     /* (|grad|, |grad| / range) of the candidate pixels */
        std::vector<std::pair<uint32_t, uint32_t>> cpos;   /* (full-res index, half-res index) of the candidates */
        std::vector<float> tvv[5];
        double dbg_g2 = 0, dbg_n2 = 0, dbg_rg = 0, dbg_cnt = 0;
        std::vector<std::pair<float, float>> vc;
        int tiles_total = 0;
        f.edge_px = 0;
        for (int ty = y0; ty < std::max(y0 + 1, y1 - P.tile / 2); ty += P.tile)
            for (int tx = x0; tx < std::max(x0 + 1, x1 - P.tile / 2); tx += P.tile) {
                tiles_total++;
                int te = std::min(ty + P.tile, y1), tf = std::min(tx + P.tile, x1);
                cand.clear();
                cpos.clear();
                for (int yy = ty; yy < te; yy++) {
                    const size_t hr = (size_t)std::min(yy >> 1, h - 1) * w;
                    const float *co = HA + hr, *rg = RG + hr, *mg = MG + (size_t)yy * W;
                    int xx = tx;
                    const int xe = std::min(tf, 2 * w - 2);      /* xx >> 1 <= w - 2 here: no clamp needed */
                    for (; xx < xe; xx++) {
                        int xh = xx >> 1;
                        if (co[xh] >= P.coh && rg[xh] >= P.floor)
                            cand.emplace_back(mg[xx], mg[xx] / rg[xh]);
                        if ((gate == 0 ? true : gate == 2 ? co[xh] >= P.coh : HA1[hr + xh] >= P.coh) && RGs[hr + xh] >= P.floor)
                            cpos.emplace_back((uint32_t)((size_t)yy * W + xx), (uint32_t)(hr + xh));
                    }
                    for (; xx < tf; xx++) {
                        int xh = std::min(xx >> 1, w - 1);
                        if (co[xh] >= P.coh && rg[xh] >= P.floor)
                            cand.emplace_back(mg[xx], mg[xx] / rg[xh]);
                        if ((gate == 0 ? true : gate == 2 ? co[xh] >= P.coh : HA1[hr + xh] >= P.coh) && RGs[hr + xh] >= P.floor)
                            cpos.emplace_back((uint32_t)((size_t)yy * W + xx), (uint32_t)(hr + xh));
                    }
                }
                if ((int)cand.size() < P.min_cand)
                    continue;
                if ((int)cpos.size() >= P.min_cand / 2)
                /* noise-robust variants: the strongest 10 % selected by the G1 gradient (5 x less
                 * noise than the pixel gradient, so the selection does not pick noise peaks), then
                 * the mean of (|grad|^2 - NLF noise energy) / range^2 of Y / G0.5 / G1 over them */
                {
                    vc.clear();
                    for (size_t i = 0; i < cpos.size(); i++) {
                        uint32_t fi = cpos[i].first;
                        int yy = (int)(fi / (uint32_t)W), xx = (int)(fi % (uint32_t)W);
                        int xl = std::max(xx - 1, 0), xr = std::min(xx + 1, W - 1), yu = std::max(yy - 1, 0), yd = std::min(yy + 1, H - 1);
                        const float *SEL = getenv("SHARP_SEL") && getenv("SHARP_SEL")[0] == '1' ? B1 : B3;
                        float gx = SEL[(size_t)yy * W + xr] - SEL[(size_t)yy * W + xl];
                        float gy = SEL[(size_t)yd * W + xx] - SEL[(size_t)yu * W + xx];
                        vc.emplace_back(gx * gx + gy * gy, (float)i);
                    }
                    size_t kk = (size_t)(0.9 * (double)(vc.size() - 1));
                    std::nth_element(vc.begin(), vc.begin() + (ptrdiff_t)kk, vc.end(),
                                     [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
                    for (int v = 0; v < 4; v++) {
                        const float *img = v == 0 || v == 3 ? Y : v == 1 ? B2 : B1;
                        const int nk = v == 0 || v == 3 ? 3 : v == 1 ? 4 : 5;
                        const bool corr = v < 3;
                        double acc = 0.0;
                        std::vector<float> rr;
                        for (size_t j = kk; j < vc.size(); j++) {
                            size_t i = (size_t)vc[j].second;
                            uint32_t fi = cpos[i].first, hi = cpos[i].second;
                            int yy = (int)(fi / (uint32_t)W), xx = (int)(fi % (uint32_t)W);
                            int xl = std::max(xx - 1, 0), xr = std::min(xx + 1, W - 1), yu = std::max(yy - 1, 0), yd = std::min(yy + 1, H - 1);
                            float gx = 0.5f * (img[(size_t)yy * W + xr] - img[(size_t)yy * W + xl]);
                            float gy = 0.5f * (img[(size_t)yd * W + xx] - img[(size_t)yu * W + xx]);
                            float g2 = gx * gx + gy * gy;
                            float nn = Nop[nk] * P.nlf2[clampi((int)(Yb[hi] + 0.5f), 0, 255)];
                            if (v == 0) { dbg_g2 += g2; dbg_n2 += nn; dbg_rg += RGs[hi]; dbg_cnt += 1; }
                            if (corr) g2 = g2 - nn;
                            float rg = std::max(userg ? RG[hi] : RGs[hi], 1.0f);
                            acc += g2 / (rg * rg);
                            rr.push_back(std::sqrt(std::max(g2, 0.0f)) / rg);
                        }
                        acc /= (double)(vc.size() - kk);
                        if (aggmed) tvv[v].push_back(quantile_sorted(rr, 0.5));
                        else tvv[v].push_back((float)std::sqrt(std::max(acc, 0.0)));
                    }
                }
                /* the strongest 10 % gradients: everything from the 90th-percentile position up */
                size_t k = (size_t)(0.9 * (double)(cand.size() - 1));
                std::nth_element(cand.begin(), cand.begin() + (ptrdiff_t)k, cand.end(),
                                 [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
                ratios.clear();
                for (size_t i = k; i < cand.size(); i++)
                    ratios.push_back(cand[i].second);
                if ((int)ratios.size() < P.min_edge_px)
                    continue;
                f.edge_px += (int)ratios.size();
                tv.push_back(quantile_sorted(ratios, 0.5));
            }
        {
            const int slot[4][2] = {{5, 6}, {7, 8}, {9, 10}, {-1, -1}};
            for (int v = 0; v < 4; v++) {
                if (tvv[v].empty()) continue;
                std::vector<float> t2(tvv[v]);
                if (slot[v][0] >= 0) f.xf[slot[v][0]] = quantile_sorted(t2, 0.5);
                if (slot[v][1] >= 0) f.xf[slot[v][1]] = quantile_sorted(t2, 0.75);
            }
        }
        f.tiles = (int)tv.size();
        if (dbg_cnt > 0) { f.xf[13] = (float)(dbg_g2 / dbg_cnt); f.xf[14] = (float)(dbg_n2 / dbg_cnt); f.xf[15] = (float)(dbg_rg / dbg_cnt); }
        f.tiles_total = tiles_total;
        if (tv.empty()) {
            f.es_q50 = f.es_q75 = f.es_max = NAN;
        } else {
            std::vector<float> t2(tv);
            f.es_q50 = quantile_sorted(t2, 0.5);
            f.es_q75 = quantile_sorted(t2, 0.75);
            f.es_max = *std::max_element(tv.begin(), tv.end());
        }
    }
    sw_.mark(2);

    /* --- hf band (G0.5 - G1) and high pass (Y - G1) energy over the box ------------------ */
    {
        double e_dog = 0.0, e_hp = 0.0, e_lo = 0.0;
        for (int yy = y0; yy < y1; yy++) {
            const float *b1 = B1 + (size_t)yy * W, *b2 = B2 + (size_t)yy * W, *yr = Y + (size_t)yy * W, *b3 = B3 + (size_t)yy * W;
            VF acc1 = VF::zero(), acc2 = VF::zero(), acc3 = VF::zero();
            int xx = x0;
            for (; xx + N <= x1; xx += N) {
                VF v1 = VF::load(b1 + xx), v2 = VF::load(b2 + xx), vy = VF::load(yr + xx), v3 = VF::load(b3 + xx);
                VF d = v2 - v1, hp = vy - v1, lo = v1 - v3;
                acc1 = acc1 + d * d;
                acc2 = acc2 + hp * hp;
                acc3 = acc3 + lo * lo;
            }
            if (xx < x1) {
                int m = x1 - xx;
                VF v1 = VF::loadn(b1 + xx, m), v2 = VF::loadn(b2 + xx, m), vy = VF::loadn(yr + xx, m), v3 = VF::loadn(b3 + xx, m);
                VF d = v2 - v1, hp = vy - v1, lo = v1 - v3;
                acc1 = acc1 + d * d;
                acc2 = acc2 + hp * hp;
                acc3 = acc3 + lo * lo;
            }
            e_dog += hsum(acc1);
            e_hp += hsum(acc2);
            e_lo += hsum(acc3);
        }
        /* NLF over the box: mean relative noise variance at the box's grey levels */
        double s2b = 0.0;
        int ns2 = 0;
        for (int yy = std::max(0, y0 / 2); yy < std::min(h, y1 / 2); yy++)
            for (int xx = std::max(0, x0 / 2); xx < std::min(w, x1 / 2); xx++) {
                s2b += P.nlf2[clampi((int)(Yb[(size_t)yy * w + xx] + 0.5f), 0, 255)];
                ns2++;
            }
        s2b = ns2 ? s2b / ns2 : 1.0;

        f.xf[0] = std::sqrt(Nop[0]);
        if (std::isfinite(Nop[1]) && std::isfinite(Nop[2])) {
            double px = (double)bw * bh;
            double sd = e_dog / px - Nop[1] * s2b, sl = e_lo / px - Nop[2] * s2b, sh = e_hp / px - Nop[0] * s2b;
            double fl = std::max(sl, 1e-3);
            f.xf[1] = (float)std::log(std::max(sd, 0.02 * fl) / fl);
            f.xf[2] = (float)std::log(std::max(sd, 0.05));

            f.xf[3] = (float)std::log(std::max(sh, 0.02 * fl) / fl);
            f.xf[4] = (float)std::log(std::max(sh, 0.05));
        }
        double px = (double)bw * bh;
        f.band_energy = (float)(e_dog / px);
        f.hp_energy = (float)(e_hp / px);
        if (std::isfinite(sn) && sn > 0) {
            f.hf_snr = (float)std::log((e_dog / px) / ((double)sn * sn * P.dog_norm));
            f.hp_snr = (float)std::log((e_hp / px) / ((double)sn * sn * P.hp_norm));
        } else {
            f.hf_snr = f.hp_snr = NAN;
        }
    }
    /* --- fine scale (sigma 2, full res) for the outline blur ----------------------------- */
    grad_mag(B3, W, H, 0.5f, MG);                      /* MG = fine |grad| (full res) */
    sw_.mark(3);

    /* --- coarse scale on the half grid: G_2(Yb) ~ G_4(Y); gradient in full-res units ------ */
    gblur(Yb, HB, HT, pad, w, h, P.gc_half);           /* HB = coarse image */
    grads(HB, w, h, 0.25f, HCX, HCY);                  /* d/dx_full = 0.5 d/dx_half, central diff 0.5 */
    hypot_map(HCX, HCY, nh, HP);                       /* HP = coarse |grad| */
    products(HCX, HCY, nh, HCO, HB, HC);
    gblur(HCO, HCO, HT, pad, w, h, P.gct_half);
    gblur(HB, HB, HT, pad, w, h, P.gct_half);
    gblur(HC, HC, HT, pad, w, h, P.gct_half);
    coherence(HCO, HB, HC, nh, 1e-9f);                 /* HCO = coarse coherence */
    sw_.mark(4);

    /* --- outline blur: NMS points of the coarse gradient inside the box ------------------ */
    {
        f.ob_n = f.ob_cand = 0;
        f.ob_med = f.ob_q25 = f.ob_q75 = NAN;
        if (std::isfinite(sn)) {
            const float tan225 = 0.41421356f;
            std::vector<std::pair<float, float>> sw, swc;
            const float sf2 = P.ob_sf * P.ob_sf, sc2 = P.ob_sc * P.ob_sc;
            const float noise_bias = 2.0f * sn * sn / (4.0f * 3.14159265f * sf2 * sf2);
            const float amin = std::max(P.ob_amin, 8.0f * sn);
            int cand = 0;
            const int hx0 = std::max(0, x0 / 2), hy0 = std::max(0, y0 / 2), hx1 = std::min(w, (x1 + 1) / 2), hy1 = std::min(h, (y1 + 1) / 2);
            const VF vt = VF::set1(tan225), vzero = VF::zero(), vcoh = VF::set1(P.ob_coh);
            std::vector<uint32_t> hits;
            for (int yy = hy0; yy < hy1; yy++) {
                const float *p = HP + (size_t)yy * w, *cx = HCX + (size_t)yy * w, *cy = HCY + (size_t)yy * w;
                const float *co = HCO + (size_t)yy * w;
                const float *pu = HP + (size_t)clampi(yy - 1, 0, h - 1) * w, *pd = HP + (size_t)clampi(yy + 1, 0, h - 1) * w;
                /* vector pass over the interior columns: NMS + coherence mask, hits collected */
                hits.clear();
                int xa = std::max(hx0, 1), xb = std::min(hx1, w - 1);
                for (int xx = xa; xx < xb; xx += N) {
                    int m = std::min(N, xb - xx);
                    VF vp = VF::loadn(p + xx, m), vcx = VF::loadn(cx + xx, m), vcy = VF::loadn(cy + xx, m);
                    VF ax = vabs(vcx), ay = vabs(vcy);
                    VM mh = cmp_ge(vt * ax, ay);               /* horizontal gradient */
                    VM mv = cmp_ge(vt * ay, ax);               /* vertical */
                    VM diag = mandnot(mandnot(cmp_ge(vp, vp), mh), mv);   /* all-true and not mh and not mv */
                    VM same = cmp_gt(vcx * vcy, vzero);
                    VF pl = VF::loadn(p + xx - 1, m), pr = VF::loadn(p + xx + 1, m);
                    VF ul = VF::loadn(pu + xx - 1, m), uc = VF::loadn(pu + xx, m), ur = VF::loadn(pu + xx + 1, m);
                    VF dl = VF::loadn(pd + xx - 1, m), dc = VF::loadn(pd + xx, m), dr = VF::loadn(pd + xx + 1, m);
                    VF n1 = pl, n2 = pr;
                    n1 = blend(mv, n1, uc); n2 = blend(mv, n2, dc);
                    VM d45 = mand(diag, same), d135 = mandnot(diag, same);
                    n1 = blend(d45, n1, dr); n2 = blend(d45, n2, ul);
                    n1 = blend(d135, n1, dl); n2 = blend(d135, n2, ur);
                    VM ok = mand(mand(cmp_gt(vp, vzero), mand(cmp_ge(vp, n1), cmp_ge(vp, n2))), cmp_ge(VF::loadn(co + xx, m), vcoh));
                    uint32_t bits = mbits(ok) & (m >= 32 ? 0xffffffffu : ((1u << m) - 1u));
                    while (bits) {
                        int b = 0;
                        while (!((bits >> b) & 1u)) b++;
                        bits &= bits - 1u;
                        hits.push_back((uint32_t)(xx + b));
                    }
                }
                /* border columns (clamped neighbours) scalar */
                for (int xx : {hx0, hx1 - 1}) {
                    if (xx < hx0 || xx >= hx1 || (xx >= xa && xx < xb)) continue;
                    float wgt = p[xx];
                    if (wgt <= 0.0f) continue;
                    float ax = std::fabs(cx[xx]), ay = std::fabs(cy[xx]);
                    int xl = clampi(xx - 1, 0, w - 1), xr = clampi(xx + 1, 0, w - 1);
                    float n1, n2;
                    if (tan225 * ax >= ay) { n1 = p[xl]; n2 = p[xr]; }
                    else if (tan225 * ay >= ax) { n1 = pu[xx]; n2 = pd[xx]; }
                    else if (cx[xx] * cy[xx] > 0.0f) { n1 = pd[xr]; n2 = pu[xl]; }
                    else { n1 = pd[xl]; n2 = pu[xr]; }
                    if (wgt >= n1 && wgt >= n2 && co[xx] >= P.ob_coh) hits.push_back((uint32_t)xx);
                }
                for (uint32_t xx : hits) {
                    float wgt = p[xx];
                    cand++;
                    float nx = cx[xx] / (wgt + 1e-9f), ny = cy[xx] / (wgt + 1e-9f);
                    /* fine peak within +-3 full-res px along the normal from the full-res position */
                    const int fx = 2 * (int)xx, fy = 2 * yy;
                    float gfm = MG[(size_t)fy * W + fx];
                    for (int t = -3; t <= 3; t++) {
                        if (t == 0) continue;
                        int py = clampi((int)std::floor(fy + t * ny + 0.5f), 0, H - 1);
                        int px = clampi((int)std::floor(fx + t * nx + 0.5f), 0, W - 1);
                        gfm = std::max(gfm, MG[(size_t)py * W + px]);
                    }
                    float gfc = std::sqrt(std::max(gfm * gfm - noise_bias, 0.0f));
                    float r = std::max(gfc / (wgt + 1e-9f), 1.0005f);
                    float sb2 = (sc2 - r * r * sf2) / (r * r - 1.0f);
                    float sb = std::sqrt(std::min(std::max(sb2, 0.25f), 100.0f));
                    float amp = wgt * std::sqrt(2.0f * 3.14159265f * (sb * sb + sc2));
                    if (amp >= amin && r <= P.ob_rstep)
                        sw.emplace_back(sb, wgt);
                    if (std::isfinite(Nop[6])) {
                        float nb2 = 2.0f * Nop[6] * P.nlf2[clampi((int)(Yb[(size_t)yy * w + xx] + 0.5f), 0, 255)];
                        float gc2 = std::sqrt(std::max(gfm * gfm - nb2, 0.0f));
                        float rc = std::max(gc2 / (wgt + 1e-9f), 1.0005f);
                        float sbc2 = (sc2 - rc * rc * sf2) / (rc * rc - 1.0f);
                        float sbc = std::sqrt(std::min(std::max(sbc2, 0.25f), 100.0f));
                        float ampc = wgt * std::sqrt(2.0f * 3.14159265f * (sbc * sbc + sc2));
                        if (ampc >= amin && rc <= P.ob_rstep)
                            swc.emplace_back(sbc, wgt);
                    }
                }
            }
            f.ob_cand = cand;
            f.ob_n = (int)sw.size();
            if (cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n) {
                std::vector<std::pair<float, float>> s2(sw);
                f.ob_med = weighted_quantile(sw, 0.5);
                f.ob_q25 = weighted_quantile(s2, 0.25);
                f.ob_q75 = weighted_quantile(s2, 0.75);
            }
            if (cand >= P.ob_min_cand && (int)swc.size() >= P.ob_min_n) {
                std::vector<std::pair<float, float>> s3(swc);
                f.xf[11] = weighted_quantile(swc, 0.5);
                f.xf[12] = weighted_quantile(s3, 0.25);
            }
        }
    }
    sw_.mark(5);
}

}} // namespace sharp::SHARP_ISA_NS
