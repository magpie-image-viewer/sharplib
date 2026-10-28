/* SPDX-License-Identifier: GPL-3.0-or-later */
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
#include "fpcontract.h"
#include "simd.h"
#include "internal.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdlib>

namespace sharp {
namespace SHARP_ISA_NS {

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
        for (int i = 0; i < r; i++) acc = acc + VF::set1(k[i]) * (VF::load(p + x + i) + VF::load(p + x + n - 1 - i));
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
        for (int i = 0; i < n; i++) rows[i] = tmp + (size_t)clampi(y + i - r, 0, H - 1) * W;
        vpass_row(rows, W, g.k, r, dst + (size_t)y * W);
    }
}

/* three blurs in a single streaming pass (of one image, or of three images of the same size; dst[c] may
 * be src[c], since a row is overwritten only after the rows it feeds are in the ring): each source row
 * is padded (once when the sources are shared) and run through
 * the three horizontal kernels into per-kernel rings of rows, and each output row is formed from its
 * ring as soon as the rows below it exist, so the horizontal intermediates stay in L2 instead of
 * making a full-size round trip per blur. Per pixel the arithmetic is gblur's (same taps, same order,
 * same edge replication), so the outputs are identical. ring: (sum of (r_i + rmax + 1)) * W floats;
 * pad: W + 2 rmax. */
static void gblur3(const float *const src[3], int W, int H, const GKernel *const g[3], float *const dst[3], float *ring,
                   float *pad)
{
    const int rmax = std::max({g[0]->r, g[1]->r, g[2]->r});
    int RS[3];
    float *rg[3];
    size_t off = 0;
    for (int c = 0; c < 3; c++) {
        RS[c] = g[c]->r + rmax + 1;
        rg[c] = ring + off;
        off += (size_t)RS[c] * W;
    }
    int made = 0;                                      /* source rows [0, made) are in the rings */
    const float *rows[64];
    for (int y = 0; y < H; y++) {
        const int need = std::min(y + rmax, H - 1);
        for (; made <= need; made++)
            for (int c = 0; c < 3; c++) {
                if (c == 0 || src[c] != src[c - 1]) {  /* pad the source row (once when the sources are shared) */
                    const float *s = src[c] + (size_t)made * W;
                    for (int i = 0; i < rmax; i++) {
                        pad[i] = s[0];
                        pad[rmax + W + i] = s[W - 1];
                    }
                    memcpy(pad + rmax, s, sizeof(float) * (size_t)W);
                }
                hpass_row(pad + (rmax - g[c]->r), W, g[c]->k, g[c]->r, rg[c] + (size_t)(made % RS[c]) * W);
            }
        for (int c = 0; c < 3; c++) {
            const int r = g[c]->r, n = 2 * r + 1;
            for (int i = 0; i < n; i++) rows[i] = rg[c] + (size_t)(clampi(y + i - r, 0, H - 1) % RS[c]) * W;
            vpass_row(rows, W, g[c]->k, r, dst[c] + (size_t)y * W);
        }
    }
}

/* ------------------------------------------------------------------ element-wise helpers */

[[maybe_unused]] static void u8_to_f32(const uint8_t *src, ptrdiff_t stride, int W, int H, float *dst)
{
    for (int y = 0; y < H; y++) {
        const uint8_t *s = src + (ptrdiff_t)y * stride;
        float *o = dst + (size_t)y * W;
        int x = 0;
        for (; x + N <= W; x += N) VF::load_u8(s + x).store(o + x);
        if (x < W) VF::loadn_u8(s + x, W - x).storen(o + x, W - x);
    }
}

/* central-difference gradients (scale s), 0 at the image border */
static void grads(const float *y, int W, int H, float s, float *gx, float *gy)
{
    const VF half = VF::set1(s);
    for (int r = 0; r < H; r++) {
        const float *row = y + (size_t)r * W;
        float *ox = gx + (size_t)r * W, *oy = gy + (size_t)r * W;
        ox[0] = 0.0f;
        ox[W - 1] = 0.0f;
        int x = 1;
        for (; x + N <= W - 1; x += N) (half * (VF::load(row + x + 1) - VF::load(row + x - 1))).store(ox + x);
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
        for (; x + N <= W; x += N) (half * (VF::load(dn + x) - VF::load(up + x))).store(oy + x);
        if (x < W) (half * (VF::loadn(dn + x, W - x) - VF::loadn(up + x, W - x))).storen(oy + x, W - x);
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
        o[0] = 0.0f;
        o[W - 1] = 0.0f;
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

/* grads (scale 0.5) + hypot_map + 2x2 binned products of the full-res gradients (aa, bb, ab on the
 * W/2 x H/2 grid = sums of the four products; the tensor blur normalises them anyway), in one pass over
 * the rows: the gradient rows live in two L1-sized row buffers (gxr, gyr: 2 W floats each) instead of
 * full-size planes. Same arithmetic per element as grads and hypot_map. */
static void grad_tensor_bin2(const float *y, int W, int H, int w, int h, float *mg, float *aa, float *bb, float *ab,
                             float *gxr, float *gyr)
{
    const VF half = VF::set1(0.5f);
    for (int r = 0; r < H; r++) {
        const float *row = y + (size_t)r * W;
        float *ox = gxr + (size_t)(r & 1) * W, *oy = gyr + (size_t)(r & 1) * W, *om = mg + (size_t)r * W;
        ox[0] = 0.0f;
        ox[W - 1] = 0.0f;
        int x = 1;
        for (; x + N <= W - 1; x += N) (half * (VF::load(row + x + 1) - VF::load(row + x - 1))).store(ox + x);
        if (x < W - 1) {
            int m = W - 1 - x;
            (half * (VF::loadn(row + x + 1, m) - VF::loadn(row + x - 1, m))).storen(ox + x, m);
        }
        if (r == 0 || r == H - 1) {
            memset(oy, 0, sizeof(float) * (size_t)W);
        } else {
            const float *up = row - W, *dn = row + W;
            x = 0;
            for (; x + N <= W; x += N) (half * (VF::load(dn + x) - VF::load(up + x))).store(oy + x);
            if (x < W) (half * (VF::loadn(dn + x, W - x) - VF::loadn(up + x, W - x))).storen(oy + x, W - x);
        }
        x = 0;
        for (; x + N <= W; x += N) {
            VF va = VF::load(ox + x), vb = VF::load(oy + x);
            vsqrt(va * va + vb * vb).store(om + x);
        }
        if (x < W) {
            int m = W - x;
            VF va = VF::loadn(ox + x, m), vb = VF::loadn(oy + x, m);
            vsqrt(va * va + vb * vb).storen(om + x, m);
        }
        if ((r & 1) && (r >> 1) < h) {
            const int i = r >> 1;
            const float *x0 = gxr, *x1 = gxr + W, *y0 = gyr, *y1 = gyr + W;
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

/* noise-corrected coherence into out: sqrt((a-b)^2 + 4c^2) / (a + b - k nl), 0 where the corrected trace
 * is not positive (only compared against the gate threshold, so not clamped) */
static void coherence_nc(const float *a, const float *b, const float *c, const float *nl, size_t n, float k, float *out)
{
    const VF four = VF::set1(4.0f), vk = VF::set1(k), tiny = VF::set1(1e-6f);
    size_t i = 0;
    for (; i + N <= n; i += N) {
        VF va = VF::load(a + i), vb = VF::load(b + i), vc = VF::load(c + i);
        VF d = va - vb, tr = va + vb - vk * VF::load(nl + i);
        VF co = vsqrt(d * d + four * (vc * vc)) / vmax(tr, tiny);
        blend(cmp_gt(tr, tiny), VF::zero(), co).store(out + i);
    }
    for (; i < n; i++) {
        float d = a[i] - b[i], tr = a[i] + b[i] - k * nl[i];
        out[i] = tr > 1e-6f ? std::sqrt(d * d + 4.0f * c[i] * c[i]) / tr : 0.0f;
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
            for (int i = 0; i < P; i++) o[i] = s[clampi(i - r, 0, L - 1)];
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
                for (; x < len; x++) o[x] = mx ? std::max(o[x], o[x + step]) : std::min(o[x], o[x + step]);
            }
            width += step;
            P = len;
        }
        for (int y = 0; y < h; y++) memcpy(cur + (size_t)y * w, tmp + (size_t)y * PW, sizeof(float) * (size_t)w);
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
                for (; x < w; x++) o[x] = mx ? std::max(o[x], b2[x]) : std::min(o[x], b2[x]);
            }
            width += step;
            P = len;
        }
        memcpy(cur, tmp, sizeof(float) * (size_t)w * h);
    }
}

/* range on the binned image b (w x h): max - min over kb x kb (edges clamped), into rng; mnv and tmp
 * (>= 2 (w + kb) floats) scratch. One direct pass per axis that keeps the running max and min together
 * (kb loads, 2 (kb - 1) min/max per vector): the vertical pass writes the column max and min to rng
 * and mnv, the horizontal pass reads them through a padded row and writes max - min. Min and max are
 * exact, so the result equals the separable doubling (run_axis) bit for bit. */
static void local_range_half(const float *b, int w, int h, int kb, float *rng, float *mnv, float *tmp)
{
    if (kb > 64 || N == 1) {   /* beyond the row-pointer table, or scalar (where the doubling is faster) */
        size_t n = (size_t)w * h;
        memcpy(rng, b, sizeof(float) * n);
        memcpy(mnv, b, sizeof(float) * n);
        run_axis(rng, tmp, w, h, kb, 0, true);
        run_axis(rng, tmp, w, h, kb, 1, true);
        run_axis(mnv, tmp, w, h, kb, 0, false);
        run_axis(mnv, tmp, w, h, kb, 1, false);
        for (size_t i = 0; i < n; i++) rng[i] = rng[i] - mnv[i];
        return;
    }
    const int r = kb / 2;
    const float *rows[64];
    for (int y = 0; y < h; y++) {
        for (int j = 0; j < kb; j++) rows[j] = b + (size_t)clampi(y - r + j, 0, h - 1) * w;
        float *omx = rng + (size_t)y * w, *omn = mnv + (size_t)y * w;
        int x = 0;
        for (; x + N <= w; x += N) {
            VF mx = VF::load(rows[0] + x), mn = mx;
            for (int j = 1; j < kb; j++) {
                const VF v = VF::load(rows[j] + x);
                mx = vmax(mx, v);
                mn = vmin(mn, v);
            }
            mx.store(omx + x);
            mn.store(omn + x);
        }
        if (x < w) {
            const int m = w - x;
            VF mx = VF::loadn(rows[0] + x, m), mn = mx;
            for (int j = 1; j < kb; j++) {
                const VF v = VF::loadn(rows[j] + x, m);
                mx = vmax(mx, v);
                mn = vmin(mn, v);
            }
            mx.storen(omx + x, m);
            mn.storen(omn + x, m);
        }
    }
    const int P = w + kb - 1;
    float *pmx = tmp, *pmn = tmp + P + N;
    for (int y = 0; y < h; y++) {
        float *omx = rng + (size_t)y * w;
        const float *omn = mnv + (size_t)y * w;
        for (int i = 0; i < r; i++) {
            pmx[i] = omx[0];
            pmn[i] = omn[0];
        }
        memcpy(pmx + r, omx, sizeof(float) * (size_t)w);
        memcpy(pmn + r, omn, sizeof(float) * (size_t)w);
        for (int i = r + w; i < P; i++) {
            pmx[i] = omx[w - 1];
            pmn[i] = omn[w - 1];
        }
        int x = 0;
        for (; x + N <= w; x += N) {
            VF mx = VF::load(pmx + x), mn = VF::load(pmn + x);
            for (int j = 1; j < kb; j++) {
                mx = vmax(mx, VF::load(pmx + x + j));
                mn = vmin(mn, VF::load(pmn + x + j));
            }
            (mx - mn).store(omx + x);
        }
        if (x < w) {
            const int m = w - x;
            VF mx = VF::loadn(pmx + x, m), mn = VF::loadn(pmn + x, m);
            for (int j = 1; j < kb; j++) {
                mx = vmax(mx, VF::loadn(pmx + x + j, m));
                mn = vmin(mn, VF::loadn(pmn + x + j, m));
            }
            (mx - mn).storen(omx + x, m);
        }
    }
}

/* ------------------------------------------------------------------ statistics helpers */

/* the quantile q of v by linear interpolation between the two neighbouring order statistics. The two values
 * are the ones a full sort would put at v[lo] and v[lo + 1] (nth_element, then the minimum of the upper part),
 * so the result is the same as sorting; v is only partially reordered. */
static float quantile_sorted(float *v, size_t n, double q)
{
    if (n == 0) return NAN;
    double pos = q * (double)(n - 1);
    size_t lo = (size_t)pos;
    double f = pos - (double)lo;
    std::nth_element(v, v + lo, v + n);
    if (lo + 1 >= n) return v[lo];
    const float a = v[lo], b = *std::min_element(v + lo + 1, v + n);
    return (float)((1.0 - f) * a + f * b);
}

static float quantile_sorted(std::vector<float> &v, double q) { return quantile_sorted(v.data(), v.size(), q); }

/* weighted quantile: value at which the cumulative weight reaches q of the total */
[[maybe_unused]] static float weighted_quantile(std::pair<float, float> *sw, size_t n, double q)
{
    if (n == 0) return NAN;
    std::sort(sw, sw + n,
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0;
    for (size_t i = 0; i < n; i++) tot += (double)sw[i].second;
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double)sw[i].second;
        if (acc / tot >= q) return sw[i].first;
    }
    return sw[n - 1].first;
}

[[maybe_unused]] static float weighted_quantile(std::vector<std::pair<float, float>> &sw, double q)
{ return weighted_quantile(sw.data(), sw.size(), q); }

/* single-pass calculation of 25%, 50%, and 75% weighted quantiles */
static void weighted_quantiles_3(std::pair<float, float> *sw, size_t n, float &q25, float &q50, float &q75)
{
    if (n == 0) {
        q25 = q50 = q75 = NAN;
        return;
    }
    std::sort(sw, sw + n,
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0;
    for (size_t i = 0; i < n; i++) tot += (double)sw[i].second;
    double acc = 0.0;
    bool have_25 = false, have_50 = false, have_75 = false;
    for (size_t i = 0; i < n; i++) {
        acc += (double)sw[i].second;
        double ratio = acc / tot;
        if (!have_25 && ratio >= 0.25) {
            q25 = sw[i].first;
            have_25 = true;
        }
        if (!have_50 && ratio >= 0.50) {
            q50 = sw[i].first;
            have_50 = true;
        }
        if (!have_75 && ratio >= 0.75) {
            q75 = sw[i].first;
            have_75 = true;
        }
    }
    if (!have_25) q25 = sw[n - 1].first;
    if (!have_50) q50 = sw[n - 1].first;
    if (!have_75) q75 = sw[n - 1].first;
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
        s1 = 0.0f;
        s2 = 0.0f;
        for (int i = 0; i < 16; i++) {
            float d = a[i] - b[i];
            s1 += d;
            s2 += d * d;
        }
    }
}

/* sums of (a - b) and (a - b)^2 over rows [ya, yb) of a 16-wide column strip (row stride W);
 * vector accumulators, one horizontal sum per strip */
static inline void strip_diff_stats(const float *a, const float *b, int W, int ya, int yb, double &s1, double &s2)
{
    VF acc1 = VF::zero(), acc2 = VF::zero();
    for (int yy = ya; yy < yb; yy++) {
        const float *pa = a + (size_t)yy * W, *pb = b + (size_t)yy * W;
        for (int i = 0; i < 16; i += N) {
            VF d = VF::load(pa + i) - VF::load(pb + i);
            acc1 = acc1 + d;
            acc2 = acc2 + d * d;
        }
    }
    s1 += hsum(acc1);
    s2 += hsum(acc2);
}

/* ------------------------------------------------------------------ the measurement */

#if !SHARP_KERNEL_MASK && !SHARP_KERNEL_DEBUG
/* es_q75 (legacy Box Edges) of the box at another tile size, from the maps the measurement above has already
 * computed: MG (|grad Y|, full res), RG (local range) and HA (coherence), the last two on the half grid. It runs the
 * legacy steps of measure_crop (candidates per cell, tiles of 4 x 4 cells on every grid, top 10 % of the keys, tile
 * median, 75th percentile of the qualifying tiles) with the same arithmetic and the same order, and nothing else:
 * the grain, texture and es_n / es_c work of a full measurement does not enter es_q75. Returns NaN when no tile
 * qualifies. The caller passes the tile constants of sharp_measure_tile (api_measure.cpp, tile_params). */
static float legacy_es_q75(const float *MG, const float *RG, const float *HA, int W, int H, const int box[4],
                           const Params &P, const LegacyReq &rq, Workspace &ws)
{
    const int x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
    const int w = W / 2, h = H / 2;
    const int tile = rq.tile;
    const int CS = std::max(tile / 4, 1), CPT = tile / CS;
    const int ncx = std::max((x1 - x0 + CS - 1) / CS, 1), ncy = std::max((y1 - y0 + CS - 1) / CS, 1);
    const size_t tcap = (size_t)tile * tile + 2 * N;
    const size_t rcap = (size_t)(x1 - x0) * (size_t)(y1 - y0) + 2 * N;
    float *const lk = ws.buf(22, rcap), *const lv = ws.buf(23, rcap);
    float *const tmp = ws.buf(31, tcap), *const tk = ws.buf(32, tcap), *const tvv = ws.buf(33, tcap);
    uint16_t *const bin = ws.tbuf<uint16_t>(1, tcap);
    size_t *const cell_l = ws.tbuf<size_t>(9, (size_t)ncx * ncy + 1);

    /* Border Taper: the separable Tukey weights of the box columns and rows (wx[x - x0], wy[y - y0]); none when off */
    const bool taper = rq.taper_alpha > 0.0f;
    std::vector<float> twx, twy;
    if (taper) {
        auto tukey = [&](int n, std::vector<float> &o) {
            o.assign((size_t)n + N, 1.0f);
            const double PI_D = 3.14159265358979323846, a2 = 0.5 * (double)rq.taper_alpha, wm = (double)rq.taper_wmin;
            for (int i = 0; i < n; i++) {
                const double u = ((double)i + 0.5) / (double)n;
                double r = 1.0;
                if (u < a2) r = 0.5 * (1.0 - std::cos(PI_D * u / a2));
                else if (u > 1.0 - a2) r = 0.5 * (1.0 - std::cos(PI_D * (1.0 - u) / a2));
                o[(size_t)i] = (float)(wm + (1.0 - wm) * r);
            }
        };
        tukey(x1 - x0, twx);
        tukey(y1 - y0, twy);
    }
    auto collect_px = [&](int yy, int xx, size_t hr, size_t &cl) {
        const size_t hi = hr + (size_t)std::min(xx >> 1, w - 1), fi = (size_t)yy * W + xx;
        const float m = MG[fi];
        if (HA[hi] >= P.coh && RG[hi] >= P.floor) {
            lk[cl] = taper ? m * (twy[(size_t)(yy - y0)] * twx[(size_t)(xx - x0)]) : m;
            lv[cl] = m / RG[hi];
            cl++;
        }
    };
    auto collect = [&](int tx, int tf, int ty, int te, size_t &cl_ref) {
        size_t cl = cl_ref;
        const VF vcoh = VF::set1(P.coh), vfl = VF::set1(P.floor);
        for (int yy = ty; yy < te; yy++) {
            const size_t hr = (size_t)std::min(yy >> 1, h - 1) * w, fr = (size_t)yy * W;
            int xx = tx;
            if (N > 1 && yy >= 1 && yy < H - 1) {
                if (xx & 1) collect_px(yy, xx++, hr, cl);
                const int xe = std::min({tf, W - 1, 2 * w});
                const float *mg = MG + fr;
                for (; xx < xe && xx >= 1; xx += N) {
                    const bool full = xx + N <= xe;
                    if (!full && !(xx + N <= W - 1 && (xx >> 1) + N / 2 <= w)) break;
                    const VM lm = full ? lanes_lt(N) : lanes_lt(xe - xx);
                    const int xh = xx >> 1;
                    const VF rg = dup_half(RG + hr + xh);
                    const VM gl = mand(lm, mand(cmp_ge(dup_half(HA + hr + xh), vcoh), cmp_ge(rg, vfl)));
                    if (!mbits(gl)) {
                        if (!full) {
                            xx = xe;
                            break;
                        }
                        continue;
                    }
                    const VF m = VF::load(mg + xx);
                    if (taper) {
                        const VF tw = VF::load(twx.data() + (xx - x0)) * VF::set1(twy[(size_t)(yy - y0)]);
                        cl += (size_t)compress2(lk + cl, lv + cl, gl, m * tw, m / rg);
                    } else {
                        cl += (size_t)compress2(lk + cl, lv + cl, gl, m, m / rg);
                    }
                    if (!full) {
                        xx = xe;
                        break;
                    }
                }
            }
            for (; xx < tf; xx++) collect_px(yy, xx, hr, cl);
        }
        cl_ref = cl;
    };
    size_t cl = 0;
    for (int cy = 0; cy < ncy; cy++)
        for (int cx = 0; cx < ncx; cx++) {
            cell_l[(size_t)cy * ncx + cx] = cl;
            const int ty = y0 + cy * CS, tx = x0 + cx * CS;
            collect(tx, std::min(tx + CS, x1), ty, std::min(ty + CS, y1), cl);
        }
    cell_l[(size_t)ncx * ncy] = cl;

    /* the values of the top (c - k) keys, k = 0.9 (c - 1); as top_values in measure_crop */
    const int NBIN = 2048;
    alignas(64) uint32_t hist[NBIN];
    std::vector<float> sel;
    sel.reserve(tcap);
    auto top_values = [&](const float *dk, const float *dv, size_t c) {
        const size_t k = (size_t)(0.9 * (double)(c - 1));
        float mx = 0.0f;
        for (size_t i = 0; i < c; i++) mx = std::max(mx, dk[i]);
        const float sc = mx > 0.0f ? (float)(NBIN - 1) / mx : 0.0f;
        std::memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < c; i++) {
            const int bi = bin_top(dk[i] * sc, NBIN - 1);
            bin[i] = (uint16_t)bi;
            hist[bi]++;
        }
        size_t cum = 0;
        int bk = 0;
        for (; bk < NBIN - 1 && cum + hist[bk] <= k; bk++) cum += hist[bk];
        size_t nt = 0;
        for (size_t i = 0; i < c; i++)
            if (bin[i] == bk) tmp[nt++] = dk[i];
        std::nth_element(tmp, tmp + (k - cum), tmp + nt);
        const float thr = tmp[k - cum];
        const size_t need = c - k;
        sel.clear();
        for (size_t i = 0; i < c; i++)
            if (bin[i] >= bk && dk[i] > thr) sel.push_back(dv[i]);
        for (size_t i = 0; i < c && sel.size() < need; i++)
            if (dk[i] == thr) sel.push_back(dv[i]);
    };
    auto spans = [&](int nc, int extent, int k, std::vector<std::pair<int, int>> &out) {
        out.clear();
        for (int s = -k; s < nc; s += CPT) {
            const int a = std::max(s, 0), b = std::min(s + CPT, nc);
            if (b <= a) continue;
            const int len = std::min(b * CS, extent) - a * CS;
            if (len * 2 > tile || (a == 0 && b == nc)) out.emplace_back(a, b);
        }
    };
    const int n_off = std::max(1, std::min(P.n_off, CPT));
    const int n_grid = P.tile_indep ? n_off * n_off : n_off;
    int grid_k[SHARP_MAX_GRIDS][2];
    {
        int g = 0;
        for (int i = 0; i < n_off; i++) {
            grid_k[g][0] = grid_k[g][1] = i * CPT / n_off;
            g++;
        }
        if (P.tile_indep)
            for (int j = 0; j < n_off; j++)
                for (int i = 0; i < n_off; i++)
                    if (i != j) {
                        grid_k[g][0] = i * CPT / n_off;
                        grid_k[g][1] = j * CPT / n_off;
                        g++;
                    }
    }
    std::vector<std::pair<int, int>> sx, sy;
    sx.reserve(32);
    sy.reserve(32);
    std::vector<float> tv;
    tv.reserve(256);
    for (int oi = 0; oi < n_grid; oi++) {
        spans(ncx, x1 - x0, grid_k[oi][0], sx);
        spans(ncy, y1 - y0, grid_k[oi][1], sy);
        for (const auto &ry : sy)
            for (const auto &rx : sx) {
                size_t c = 0;
                for (int cy = ry.first; cy < ry.second; cy++)
                    for (int cx = rx.first; cx < rx.second; cx++) {
                        const size_t ci = (size_t)cy * ncx + cx, a = cell_l[ci], b = cell_l[ci + 1];
                        std::copy(lk + a, lk + b, tk + c);
                        std::copy(lv + a, lv + b, tvv + c);
                        c += b - a;
                    }
                if ((int)c < rq.min_cand) continue;
                top_values(tk, tvv, c);
                if ((int)sel.size() < rq.min_edge_px) continue;
                const float val = quantile_sorted(sel, 0.5);
                if (std::isfinite(val)) tv.push_back(val);
            }
    }
    if (tv.empty()) return NAN;
    return quantile_sorted(tv.data(), tv.size(), 0.75);
}
#endif

/* Noise model used by the noise-robust features. The grain of the embedded JPEG is not white and
 * its level depends on the grey level (Canon's noise reduction, demosaic and tone curve), so no
 * analytic white-noise gain is used: for every linear operator a feature applies (high pass Y - G1,
 * band pass G0.5 - G1, central-difference gradient of Y, gradient of G2), its noise energy is
 * measured directly in the flattest quarter of the 16 px blocks, divided by the relative noise
 * variance P.nlf2 at the block's grey level, and the median over those blocks is taken. The noise
 * energy expected at a pixel or over the box is then that value times nlf2 at the local grey. */

/* Y: float crop W x H; box (x0, y0, x1, y1) inside it; iso: the frame's ISO (unused here: the grain
 * estimate takes no ISO, grain.cpp). Fills every feature of `f`.
 * With SHARP_KERNEL_DEBUG (kernels_<isa>_dbg.cpp) the same source is the debug kernel measure_dbg
 * (sharp_measure_debug_*), which also records into *dc what the measurement looked at. Every recording
 * statement sits in an #if SHARP_KERNEL_DEBUG block that only reads values the measurement computes anyway
 * (or records candidate positions in buffers of its own), so the arithmetic is the same in both kernels.
 * The normal kernel is compiled in a unit without the debug one, from the plain measurement source, so its
 * machine code is the same as without the debug API.
 * With SHARP_KERNEL_MASK (kernels_<isa>_mask.cpp, _mask_dbg.cpp) it is the mask kernel measure_mask
 * (sharp_measure_mask_*): band is a (W/2) x (H/2) map, nonzero where the half-res sample lies in the
 * subject's band (the mask dilated, sharp.cpp). Samples outside the band feed no edge candidate and no
 * outline point; a tile is measured only when at least P.mask_cover of its half-res samples lie in the band;
 * every measured tile and every outline candidate is recorded into mc for the zone search in sharp.cpp. */
#if SHARP_KERNEL_MASK && SHARP_KERNEL_DEBUG
void measure_mask_dbg(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,
                      Features &f, const uint8_t *band, MaskCapture &mc, DebugCapture &dc_)
{
    DebugCapture *const dc = &dc_;
#elif SHARP_KERNEL_MASK
void measure_mask(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,
                  Features &f, const uint8_t *band, MaskCapture &mc)
{
#elif SHARP_KERNEL_DEBUG
void measure_dbg(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws, Features &f,
                 DebugCapture &dc_)
{
    DebugCapture *const dc = &dc_;
#else
static void measure_crop(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,
                         Features &f)
{
#endif
    (void)iso;
    Stopwatch sw_;
    const size_t n = (size_t)W * H;
    const int x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
    const int bw = x1 - x0, bh = y1 - y0;
    const int w = W / 2, h = H / 2;
    const size_t nh = (size_t)w * h;
    /* full-res buffers */
    float *B1 = ws.buf(0, n), *B2 = ws.buf(1, n), *GX = ws.buf(2, (size_t)2 * W), *GY = ws.buf(3, (size_t)2 * W),
          *MG = ws.buf(4, n);
    float *pad = ws.buf(6, (size_t)W + 64), *B3 = ws.buf(17, n);
    /* half-res buffers */
    float *Yb = ws.buf(7, nh), *RG = ws.buf(8, nh), *HA = ws.buf(9, nh), *HB = ws.buf(10, nh), *HC = ws.buf(11, nh);
    float *HT = ws.buf(12, nh + (size_t)(w + 32) * (h + 32)), *HCX = ws.buf(13, nh), *HCY = ws.buf(14, nh),
          *HP = ws.buf(15, nh);
    float *HCO = ws.buf(16, nh), *Ybs = ws.buf(18, nh), *RGs = ws.buf(19, nh);
    float *HN = ws.buf(20, nh), *NLh = ws.buf(21, nh);
    float Nop[NOP_COUNT];
    for (int i = 0; i < NOP_COUNT; i++) Nop[i] = NAN;
    auto nlf2_at = [&](float grey) { return P.nlf2[clampf_i(grey + 0.5f, 0, 255)]; };
    TexRaw &tex = ws.tex;              /* texture measure sums; finished in measure.cpp */
    tex.valid = false;
    tex.k2 = tex.k3 = tex.k0 = NAN;
    tex.nhist = 0;
    tex.E2 = tex.E3 = tex.E0 = 0.0;

    /* --- half-res image, local ranges, blurs, noise ----------------------------------------- */
    bin2(Y, W, w, h, Yb);
    local_range_half(Yb, w, h, P.range_kb, RG, HA, HT);
    sw_.mark(6);
    gblur(Yb, Ybs, HT, pad, w, h, P.gs_half); /* Ybs = G_0.75(Yb): the binned image with the grain suppressed */
    local_range_half(Ybs, w, h, P.range_kb, RGs, HA, HT); /* RGs: local range that noise does not inflate */
    for (size_t i = 0; i < nh; i++) NLh[i] = nlf2_at(Yb[i]); /* relative grain variance at each half-res pixel */
    sw_.mark(7);
    { /* B1 = G_1(Y), B2 = G_0.5(Y), B3 = G_2(Y) in one pass */
        const GKernel *const gk[3] = {&P.g1, &P.g05, &P.g2};
        const float *const gs[3] = {Y, Y, Y};
        float *const gd[3] = {B1, B2, B3};
        const int rmax = std::max({P.g1.r, P.g05.r, P.g2.r});
        float *ring = ws.buf(29, (size_t)(P.g1.r + P.g05.r + P.g2.r + 3 * rmax + 3) * W);
        float *pad3 = ws.buf(30, (size_t)W + 2 * rmax + 64);
        gblur3(gs, W, H, gk, gd, ring, pad3);
    }
    sw_.mark(8);
    const size_t max_blocks = (size_t)(W / 16) * (size_t)(H / 16);
    int *const tx_blocks = ws.tbuf<int>(8, max_blocks);
    float *const tx_s2 = ws.buf(43, max_blocks);
    size_t n_tx = 0;
    const int tx_nbx = W / 16;
    {
        int nb_y = H / 16, nb_x = W / 16;
        GrainBlocks &gb = ws.grain;
        const size_t nbk = (size_t)nb_y * nb_x;
        gb.nb_x = nb_x;
        gb.nb_y = nb_y;
        gb.range.resize(nbk);
        gb.mean.resize(nbk);
        gb.ok.resize(nbk);
        for (int k = 0; k < NOP_COUNT; k++) gb.e[k].assign(nbk, NAN);
        float *const hb = ws.buf(44, nbk);
        for (int by = 0; by < nb_y; by++)
            for (int bx = 0; bx < nb_x; bx++) {
                float sr = 0.0f, sm = 0.0f;
                double s1 = 0.0, s2 = 0.0;
                for (int yy = by * 8; yy < by * 8 + 8; yy++) { /* range: 8 x 8 half-res samples */
                    const float *ry = RG + (size_t)yy * w + bx * 8, *my = Yb + (size_t)yy * w + bx * 8;
                    for (int xx = 0; xx < 8; xx++) {
                        sr += ry[xx];
                        sm += my[xx];
                    }
                }
                strip_diff_stats(Y + bx * 16, B1 + bx * 16, W, by * 16, by * 16 + 16, s1, s2);
                int nclip = 0; /* clipped pixels (internal.h) */
                for (int yy = by * 16; yy < by * 16 + 16; yy++) {
                    const float *py = Y + (size_t)yy * W + bx * 16;
                    for (int xx = 0; xx < 16; xx++) nclip += (py[xx] > CLIP_HI) | (py[xx] < CLIP_LO);
                }
                const size_t i = (size_t)by * nb_x + bx;
                gb.range[i] = sr / 64.0f;
                gb.mean[i] = sm / 64.0f;
                gb.ok[i] = nclip <= CLIP_MAX_PX;
                double m = s1 / 256.0;
                hb[i] = (float)std::sqrt(std::max(0.0, s2 / 256.0 - m * m));
            }
#if SHARP_KERNEL_DEBUG
        {
            dc->blocks_x = nb_x;
            dc->blocks_y = nb_y;
            dc->block_sigma.assign(hb, hb + nbk);
            dc->block_range = gb.range;
            dc->block_grey = gb.mean;
            dc->block_used.assign(nbk, 0);
            dc->block_ok.assign(nbk, 0);
            for (size_t i = 0; i < nbk; i++) dc->block_ok[i] = gb.ok[i] ? 1 : 0;
            for (int k = 0; k < NOP_COUNT; k++) gb.measured[k] = gb.limit[k] = NAN; /* when not estimated below */
        }
#endif
        f.noise_sigma = NAN;
        if (nb_y >= 2 && nb_x >= 2) {
            /* the flattest quarter of the unclipped blocks: clipped ones neither enter it nor move thr
             * (every block clipped: thr NaN, no block is flat, noise_sigma and Nop stay NaN) */
            float *const rs = ws.buf(45, nbk);
            size_t n_rs = 0;
            for (size_t i = 0; i < nbk; i++)
                if (gb.ok[i]) rs[n_rs++] = gb.range[i];
            float thr = quantile_sorted(rs, n_rs, 0.25);
#if SHARP_KERNEL_DEBUG
            dc->range_thr = thr;
#endif
            const bool all = grain_all_blocks();
            float *const sel = ws.buf(46, nbk);
            float *const ev_t2 = ws.buf(47, nbk);
            float *const ev_t0 = ws.buf(48, nbk);
            size_t n_sel = 0, n_evt2 = 0, n_evt0 = 0;
            for (size_t i = 0; i < nbk; i++) {
                const bool flat = gb.ok[i] && gb.range[i] <= thr;
                if (flat) sel[n_sel++] = hb[i];
#if SHARP_KERNEL_DEBUG
                if (flat) dc->block_used[i] = 1;
#endif
                if (!flat && !all) continue;
                const int by = (int)(i / (size_t)nb_x), bx = (int)(i % (size_t)nb_x);
                const double s2 = nlf2_at(gb.mean[i]);
                gb.e[NOP_HP][i] = (float)(hb[i] * hb[i] / s2);
                double d1 = 0.0, d2 = 0.0;
                strip_diff_stats(B2 + bx * 16, B1 + bx * 16, W, by * 16, by * 16 + 16, d1, d2);
                gb.e[NOP_DOG][i] = (float)((d2 / 256.0 - (d1 / 256.0) * (d1 / 256.0)) / s2);
                if (flat) { /* texture measure: grain of b2 = G1 - G2 and b0 = Y - G0.5 in the flat blocks */
                    tx_blocks[n_tx] = (int)i;
                    tx_s2[n_tx++] = (float)s2;
                    d1 = d2 = 0.0;
                    strip_diff_stats(B1 + bx * 16, B3 + bx * 16, W, by * 16, by * 16 + 16, d1, d2);
                    ev_t2[n_evt2++] = (float)((d2 / 256.0 - (d1 / 256.0) * (d1 / 256.0)) / s2);
                    d1 = d2 = 0.0;
                    strip_diff_stats(Y + bx * 16, B2 + bx * 16, W, by * 16, by * 16 + 16, d1, d2);
                    ev_t0[n_evt0++] = (float)((d2 / 256.0 - (d1 / 256.0) * (d1 / 256.0)) / s2);
                }
                /* gradient energy (central differences, factor 0.5), interior blocks only */
                const int xs = bx * 16, ya = std::max(by * 16, 1), yb = std::min(by * 16 + 16, H - 1);
                if (xs < 1 || xs + 17 > W || yb - ya < 8) continue;
                const float *img[3] = {Y, B3, B2};
                const int k_of[3] = {NOP_GY, NOP_G2, NOP_G05};
                for (int k = 0; k < 3; k++) {
                    const float *q = img[k] + xs;
                    double gx1 = 0.0, gx2 = 0.0, gy1 = 0.0, gy2 = 0.0;
                    strip_diff_stats(q + 1, q - 1, W, ya, yb, gx1, gx2);
                    strip_diff_stats(q + W, q - W, W, ya, yb, gy1, gy2);
                    const double cnt = 16.0 * (yb - ya);
                    double mx = 0.5 * gx1 / cnt, my = 0.5 * gy1 / cnt;
                    gb.e[k_of[k]][i] = (float)((0.25 * (gx2 + gy2) / cnt - mx * mx - my * my) / s2);
                }
            }
            grain_estimate(gb, thr, W, H, box, Nop);
            if (n_evt2 > 0) {
                tex.k2 = std::max(quantile_sorted(ev_t2, n_evt2, 0.5), 0.0f);
                tex.k0 = std::max(quantile_sorted(ev_t0, n_evt0, 0.5), 0.0f);
            }
            if (n_sel > 0) {
                float med = quantile_sorted(sel, n_sel, 0.5);
                float s = med / 0.62f;
                f.noise_sigma = s > 0.0f ? s : NAN;
            }
        }
    }
    const float sn = f.noise_sigma;
    f.noise_ref = std::isfinite(Nop[NOP_HP]) && Nop[NOP_HP] > 0.0f ? std::sqrt(Nop[NOP_HP]) : NAN;
#if SHARP_KERNEL_DEBUG
    {
        for (int k = 0; k < NOP_COUNT; k++) {
            dc->nop[k] = Nop[k];
            dc->nop_measured[k] = ws.grain.measured[k];
            dc->nop_limit[k] = ws.grain.limit[k];
        }
        dc->grain.assign(nh, NAN);
        if (std::isfinite(f.noise_ref))
            for (size_t i = 0; i < nh; i++) dc->grain[i] = std::sqrt(Nop[NOP_HP] * NLh[i]);
    }
#endif
    sw_.mark(0);

    /* --- gradients; structure-tensor coherence on the half grid -------------------------- */
    grad_tensor_bin2(Y, W, H, w, h, MG, HA, HB, HC, GX, GY); /* MG = |grad|; HA, HB, HC = binned gx^2, gy^2, gx gy */
    {
        const GKernel *const gk[3] = {&P.gt_half, &P.gt_half, &P.gt_half};
        const float *const gs[3] = {HA, HB, HC};
        float *const gd[3] = {HA, HB, HC};
        const int rr = P.gt_half.r;
        gblur3(gs, w, h, gk, gd, ws.buf(29, (size_t)6 * (rr + 1) * w), ws.buf(30, (size_t)w + 2 * rr + 64));
    }
    /* es_c gate: the grain adds E|n_g|^2 / 2 to each diagonal element per pixel (isotropic), 4 pixels
     * per binned cell, so trace - 2 * coh_nc * 2 N(grey) is the structure's trace; (a - b) and c are
     * unchanged in expectation. coh_nc = 0.8 (chosen label-free: it zeroes es_c's bias on the ladder) */
    coherence_nc(HA, HB, HC, NLh, nh, 4.0f * P.coh_nc * (std::isfinite(Nop[NOP_GY]) ? Nop[NOP_GY] : 0.0f), HN);
    coherence(HA, HB, HC, nh, 1e-6f); /* HA = coherence (half) */
    sw_.mark(1);

    /* --- coarse scale on the half grid: G_2(Yb) ~ G_4(Y); gradient in full-res units ------ */
    gblur(Yb, HB, HT, pad, w, h, P.gc_half); /* HB = coarse image */
    { /* texture measure, coarse band b3 = G1(Yb) - G2(Yb) (half res): box energy, flat-block grain,
         * and the histogram of Yb over the box (for the grain at the box's grey levels) */
        float *G1h = ws.buf(31, nh);
        gblur(Yb, G1h, HT, pad, w, h, P.gh1_half);
        const int hx0 = std::max(0, x0 / 2), hx1 = std::min(w, x1 / 2), hy0 = std::max(0, y0 / 2),
                  hy1 = std::min(h, y1 / 2);
        double e3 = 0.0;
        for (int yy = hy0; yy < hy1; yy++) {
            const float *a = G1h + (size_t)yy * w, *b = HB + (size_t)yy * w;
            VF acc = VF::zero();
            int xx = hx0;
            for (; xx + N <= hx1; xx += N) {
                VF d = VF::load(a + xx) - VF::load(b + xx);
                acc = acc + d * d;
            }
            if (xx < hx1) {
                VF d = VF::loadn(a + xx, hx1 - xx) - VF::loadn(b + xx, hx1 - xx);
                acc = acc + d * d;
            }
            e3 += hsum(acc);
        }
        memset(tex.hist, 0, sizeof tex.hist);
        for (int yy = hy0; yy < hy1; yy++) {
            const float *yb = Yb + (size_t)yy * w;
            for (int xx = hx0; xx < hx1; xx++) tex.hist[clampf_i(yb[xx] + 0.5f, 0, 255)]++;
        }
        tex.nhist = (uint32_t)(std::max(hx1 - hx0, 0) * std::max(hy1 - hy0, 0));
        tex.E3 = tex.nhist ? e3 / tex.nhist : 0.0;
        float *const ev3 = ws.buf(49, n_tx);
        size_t n_ev3 = 0;
        for (size_t j = 0; j < n_tx; j++) {
            const int by = tx_blocks[j] / tx_nbx, bx = tx_blocks[j] % tx_nbx;
            double d1 = 0.0, d2 = 0.0;
            for (int yy = by * 8; yy < by * 8 + 8; yy++) {
                const float *a = G1h + (size_t)yy * w + bx * 8, *b = HB + (size_t)yy * w + bx * 8;
                for (int xx = 0; xx < 8; xx++) {
                    const float d = a[xx] - b[xx];
                    d1 += d;
                    d2 += (double)d * d;
                }
            }
            ev3[n_ev3++] = (float)((d2 / 64.0 - (d1 / 64.0) * (d1 / 64.0)) / tx_s2[j]);
        }
        if (n_ev3 > 0) tex.k3 = std::max(quantile_sorted(ev3, n_ev3, 0.5), 0.0f);
    }
    grads(HB, w, h, 0.25f, HCX, HCY); /* d/dx_full = 0.5 d/dx_half, central diff 0.5 */
    hypot_map(HCX, HCY, nh, HP); /* HP = coarse |grad| */
    products(HCX, HCY, nh, HCO, HB, HC);
    {
        const GKernel *const gk[3] = {&P.gct_half, &P.gct_half, &P.gct_half};
        const float *const gs[3] = {HCO, HB, HC};
        float *const gd[3] = {HCO, HB, HC};
        const int rr = P.gct_half.r;
        gblur3(gs, w, h, gk, gd, ws.buf(29, (size_t)6 * (rr + 1) * w), ws.buf(30, (size_t)w + 2 * rr + 64));
    }
    coherence(HCO, HB, HC, nh, 1e-9f); /* HCO = coarse coherence */
#if SHARP_KERNEL_MASK
    for (size_t i = 0; i < nh; i++) /* outside the band: below every coherence gate */
        if (!band[i]) HA[i] = HN[i] = HCO[i] = -1.0f;
#endif
    sw_.mark(4);

    /* --- per-tile coherent edge steepness: legacy (es_*) and noise-robust (es_n*) ----------
     * es_n differs from es in the three places where noise enters es:
     *   gate:      coherence of the coarse (sigma ~4) structure tensor instead of the pixel-gradient
     *              tensor, whose coherence noise lowers, which shifts the population to strong edges;
     *   selection: the strongest 10 % by the G1 gradient instead of the pixel gradient, whose noise
     *              would pick the pixels where noise adds to the edge (positive bias 2 g.n);
     *   value:     sqrt(mean((|grad G0.5|^2 - expected noise energy of that gradient) / range^2))
     *              over the selection, with the range taken on the pre-smoothed binned image (RGs).
     *              The G0.5 gradient (instead of the pixel gradient) lowers the ladder spread of
     *              es_n / es_c by 5-14 % at ISO 12800-25600 (README, "Method"). */
    {
        std::vector<float> tv, tvn, tvc;
        tv.reserve(256);
        tvn.reserve(256);
        tvc.reserve(256);
        const float n_g05 = std::isfinite(Nop[NOP_G05]) ? Nop[NOP_G05] : 0.0f;
        /* Per tile, one fused pass collects the gated (key, value) pairs of the three measures:
         *   legacy: key |grad Y| (MG) where HA >= coh and RG >= floor; value |grad Y| / RG
         *   es_n:   key |grad G1|^2 where HCO >= coh and RGs >= floor; value (|grad G0.5|^2 - expected
         *           noise energy of that gradient at the pixel's grey) / max(RGs, 1)^2
         *   es_c:   as es_n with the gate HN >= coh (noise-corrected fine coherence) and RGs >= floor
         * The gates, ranges and the per-pixel noise terms live on the half grid (each sample covers
         * 2 x 2 pixels), so the pass reads only MG, B1, B2 and the half-res maps; nothing full-res is written. */
        float *S2h = HB, *IRh = HC; /* free after the coarse coherence */
        for (size_t i = 0; i < nh; i++) {
            S2h[i] = n_g05 * nlf2_at(Yb[i]);
            float r = std::max(RGs[i], 1.0f);
            IRh[i] = 1.0f / (r * r);
        }
        /* Candidates are collected once, cell by cell (cells of tile/4 px anchored at the box corner), and
         * the 160 px tiles are assembled from 4 x 4 cells. es_n / es_c average their tile medians over the
         * grids of every pair of x and y offsets (0, 40, 80, 120 px each, 16 grids), so they do not depend
         * on where the tile grid happens to fall on the subject; the legacy es_* pool the qualifying tiles of all 16 grids. */
        const int CS = std::max(P.tile / 4, 1), CPT = P.tile / CS;
        const int ncx = std::max((x1 - x0 + CS - 1) / CS, 1), ncy = std::max((y1 - y0 + CS - 1) / CS, 1);
        const size_t tcap = (size_t)P.tile * P.tile + 2 * N;
        const size_t rcap = (size_t)(x1 - x0) * (size_t)(y1 - y0) + 2 * N;
        /* candidate tables in the workspace: no per-frame allocation or zero fill of box-sized arrays */
        struct Tab {
            float *p;
            float *data() const { return p; }
            float &operator[](size_t i) const { return p[i]; }
        };
        const Tab lk{ws.buf(22, rcap)}, lv{ws.buf(23, rcap)}, nk{ws.buf(24, rcap)}, nv{ws.buf(25, rcap)};
        const Tab ck{ws.buf(26, rcap)}, cv{ws.buf(27, rcap)};
        float *const tmp = ws.buf(31, tcap);
        std::vector<float> sel;
        sel.reserve(tcap);
        const Tab tk{ws.buf(32, tcap)}, tvv{ws.buf(33, tcap)}; /* one assembled tile */
        const size_t ncell_sz = (size_t)ncx * ncy + 1;
        size_t *const cell_l = ws.tbuf<size_t>(9, ncell_sz);
        size_t *const cell_n = ws.tbuf<size_t>(10, ncell_sz);
        size_t *const cell_c = ws.tbuf<size_t>(11, ncell_sz);
        /* debug: crop pixel index (exact in float below 2^24) of every es_n / es_c candidate, parallel to nk / ck */
#if SHARP_KERNEL_DEBUG
        float *const ixn = ws.buf(38, rcap), *const ixc = ws.buf(39, rcap), *const ixd = ws.buf(40, rcap);
#endif
#if SHARP_KERNEL_DEBUG
        {
            dc->edge_c.assign(n, 0);
            dc->edge_n.assign(n, 0);
        }
#endif
        auto collect_px = [&](int yy, int xx, size_t hr, size_t &cl, size_t &cn, size_t &cc) {
            const size_t hi = hr + (size_t)std::min(xx >> 1, w - 1), fi = (size_t)yy * W + xx;
            const float m = MG[fi];
            float g1x = 0.0f, g1y = 0.0f;
            if (xx >= 1 && xx < W - 1) g1x = 0.5f * (B1[fi + 1] - B1[fi - 1]);
            if (yy >= 1 && yy < H - 1) g1y = 0.5f * (B1[fi + W] - B1[fi - W]);
            float hx = 0.0f, hy = 0.0f; /* G0.5 gradient */
            if (xx >= 1 && xx < W - 1) hx = 0.5f * (B2[fi + 1] - B2[fi - 1]);
            if (yy >= 1 && yy < H - 1) hy = 0.5f * (B2[fi + W] - B2[fi - W]);
            const float vn = (hx * hx + hy * hy - S2h[hi]) * IRh[hi];
            if (HA[hi] >= P.coh && RG[hi] >= P.floor) {
                lk[cl] = m;
                lv[cl] = m / RG[hi];
                cl++;
            }
            if (HCO[hi] >= P.coh && RGs[hi] >= P.floor) {
                nk[cn] = g1x * g1x + g1y * g1y;
                nv[cn] = vn;
#if SHARP_KERNEL_DEBUG
                ixn[cn] = (float)fi;
#endif
                cn++;
            }
            if (HN[hi] >= P.coh && RGs[hi] >= P.floor) {
                ck[cc] = g1x * g1x + g1y * g1y;
                cv[cc] = vn;
#if SHARP_KERNEL_DEBUG
                ixc[cc] = (float)fi;
#endif
                cc++;
            }
        };
        auto collect = [&](int tx, int tf, int ty, int te, size_t &cl_ref, size_t &cn_ref, size_t &cc_ref) {
            /* appends to the running counts; the counts and every pointer are held in locals, since the
             * vector stores (may_alias) would otherwise force them back to memory after each store */
            size_t cl = cl_ref, cn = cn_ref, cc = cc_ref;
            float *const lkp = lk.data(), *const lvp = lv.data(), *const nkp = nk.data(), *const nvp = nv.data();
            float *const ckp = ck.data(), *const cvp = cv.data();
            const float *const RGp = RG, *const RGsp = RGs, *const HAp = HA, *const HCOp = HCO, *const HNp = HN;
            const float *const S2p = S2h, *const IRp = IRh;
            const int Wl = W;
            const VF vcoh = VF::set1(P.coh), vfl = VF::set1(P.floor), vh = VF::set1(0.5f);
            for (int yy = ty; yy < te; yy++) {
                const size_t hr = (size_t)std::min(yy >> 1, h - 1) * w, fr = (size_t)yy * W;
                int xx = tx;
                if (N > 1 && yy >= 1 && yy < H - 1) {
                    if (xx & 1) collect_px(yy, xx++, hr, cl, cn, cc);
                    const int xe = std::min({tf, W - 1, 2 * w});
                    const float *mg = MG + fr, *b = B1 + fr, *b2 = B2 + fr;
                    /* full vectors, then one masked vector for the row's tail when its loads stay inside
                     * the row (full res) and the half-res row; cells are 40 px, so the tail matters */
                    for (; xx < xe && xx >= 1; xx += N) {
                        const bool full = xx + N <= xe;
                        if (!full && !(xx + N <= W - 1 && (xx >> 1) + N / 2 <= w)) break;
                        const VM lm = full ? lanes_lt(N) : lanes_lt(xe - xx);
                        const int xh = xx >> 1;
                        const VF rg = dup_half(RGp + hr + xh), rs = dup_half(RGsp + hr + xh);
                        const VM gl = mand(lm, mand(cmp_ge(dup_half(HAp + hr + xh), vcoh), cmp_ge(rg, vfl)));
                        const VM rsok = mand(lm, cmp_ge(rs, vfl));
                        const VM gn = mand(cmp_ge(dup_half(HCOp + hr + xh), vcoh), rsok);
                        const VM gc = mand(cmp_ge(dup_half(HNp + hr + xh), vcoh), rsok);
                        if (!mbits(mor(gl, mor(gn, gc)))) { /* no lane passes a gate (about 2/3 of the vectors) */
                            if (!full) {
                                xx = xe;
                                break;
                            }
                            continue;
                        }
                        const VF m = VF::load(mg + xx);
                        const VF gx = vh * (VF::load(b + xx + 1) - VF::load(b + xx - 1));
                        const VF gy = vh * (VF::load(b + xx + Wl) - VF::load(b + xx - Wl));
#if SHARP_KERNEL_DEBUG
                        { /* positions of the es_n / es_c candidates of this vector */
                            alignas(64) float t[N];
                            for (int l = 0; l < N; l++) t[l] = (float)(fr + (size_t)xx + (size_t)l);
                            const VF vi = VF::load(t);
                            compress2(ixn + cn, ixd + cn, gn, vi, vi);
                            compress2(ixc + cc, ixd + cc, gc, vi, vi);
                        }
#endif
                        cl += (size_t)compress2(lkp + cl, lvp + cl, gl, m, m / rg);
                        const VF hx = vh * (VF::load(b2 + xx + 1) - VF::load(b2 + xx - 1));
                        const VF hy = vh * (VF::load(b2 + xx + Wl) - VF::load(b2 + xx - Wl));
                        const VF g1 = gx * gx + gy * gy,
                                 v = (hx * hx + hy * hy - dup_half(S2p + hr + xh)) * dup_half(IRp + hr + xh);
                        cn += (size_t)compress2(nkp + cn, nvp + cn, gn, g1, v);
                        cc += (size_t)compress2(ckp + cc, cvp + cc, gc, g1, v);
                        if (!full) {
                            xx = xe;
                            break;
                        }
                    }
                }
                for (; xx < tf; xx++) collect_px(yy, xx, hr, cl, cn, cc);
            }
            cl_ref = cl;
            cn_ref = cn;
            cc_ref = cc;
        };
        /* the values of the top (c - k) keys, k = 0.9 (c - 1). The k-th smallest key is found with a
         * linear histogram (keys >= 0, 2048 bins up to the tile maximum) and a partial sort of only the
         * keys in the bin that holds rank k; same threshold as a full nth_element, a fraction of the cost. */
        const int NBIN = 2048;
        alignas(64) uint32_t hist[NBIN];
        uint16_t *const bin = ws.tbuf<uint16_t>(1, tcap);
        auto top_values = [&](const float *dk, const float *dv, size_t c, std::vector<float> &out) {
            const size_t k = (size_t)(0.9 * (double)(c - 1));
            float mx = 0.0f;
            for (size_t i = 0; i < c; i++) mx = std::max(mx, dk[i]);
            const float sc = mx > 0.0f ? (float)(NBIN - 1) / mx : 0.0f;
            std::memset(hist, 0, sizeof(hist));
            for (size_t i = 0; i < c; i++) {
                const int bi = bin_top(dk[i] * sc, NBIN - 1); /* a NaN key goes to the top bin */
                bin[i] = (uint16_t)bi;
                hist[bi]++;
            }
            size_t cum = 0;
            int bk = 0;
            for (; bk < NBIN - 1 && cum + hist[bk] <= k; bk++) cum += hist[bk];
            size_t nt = 0;
            for (size_t i = 0; i < c; i++)
                if (bin[i] == bk) tmp[nt++] = dk[i];
            std::nth_element(tmp, tmp + (k - cum), tmp + nt);
            const float thr = tmp[k - cum];
            const size_t need = c - k;
            out.clear();
            for (size_t i = 0; i < c; i++)
                if (bin[i] >= bk && dk[i] > thr) out.push_back(dv[i]);
            for (size_t i = 0; i < c && out.size() < need; i++)
                if (dk[i] == thr) out.push_back(dv[i]);
        };
        { /* collect every cell once */
            size_t cl = 0, cn = 0, cc = 0;
            for (int cy = 0; cy < ncy; cy++)
                for (int cx = 0; cx < ncx; cx++) {
                    const size_t ci = (size_t)cy * ncx + cx;
                    cell_l[ci] = cl;
                    cell_n[ci] = cn;
                    cell_c[ci] = cc;
                    const int ty = y0 + cy * CS, tx = x0 + cx * CS;
                    collect(tx, std::min(tx + CS, x1), ty, std::min(ty + CS, y1), cl, cn, cc);
                }
            const size_t ce = (size_t)ncx * ncy;
            cell_l[ce] = cl;
            cell_n[ce] = cn;
            cell_c[ce] = cc;
#if SHARP_KERNEL_DEBUG
            {
                for (size_t i = 0; i < cn; i++) dc->edge_n[(size_t)ixn[i]] = 1;
                for (size_t i = 0; i < cc; i++) dc->edge_c[(size_t)ixc[i]] = 1;
            }
#endif
        }
        /* gather the candidates of cells [cx0, cx1) x [cy0, cy1) of one set into tk / tvv */
        auto gather = [&](const size_t *cs, const float *dk, const float *dv, int cx0, int cx1, int cy0, int cy1) {
            size_t c = 0;
            for (int cy = cy0; cy < cy1; cy++)
                for (int cx = cx0; cx < cx1; cx++) {
                    const size_t ci = (size_t)cy * ncx + cx, a = cs[ci], b = cs[ci + 1];
                    std::copy(dk + a, dk + b, tk.data() + c);
                    std::copy(dv + a, dv + b, tvv.data() + c);
                    c += b - a;
                }
            return c;
        };
        /* es_n, es_c tile value: sqrt of the mean grain-subtracted squared steepness over the top 10 % of
         * the tile's candidates by key. Every tile at every grid offset is a union of whole cells, so the
         * selection works from per-cell tables built once: each cell's candidates are bucketed (256 bins on
         * sqrt(key), scaled to the box maximum, so the bin is monotone in the key) with cumulative bin counts
         * and suffix sums of the values. Per tile, a binary search over the summed cumulative counts finds
         * the bin that holds the threshold rank, the suffix sums give the values above it, and only the
         * candidates inside that bin are partially sorted. The selected set is the top (c - k) keys,
         * k = 0.9 (c - 1), as in top_values (ties at the threshold broken by value). */
        const int HBN = 256, HB1 = HBN + 1;
#if SHARP_KERNEL_DEBUG
        struct SetIdx {
            uint32_t *cum;
            double *suf;
            float *sk, *sv;
            const float *ix;
            float *sx;
        }; /* ix, sx: candidate positions */
#else
        struct SetIdx {
            uint32_t *cum;
            double *suf;
            float *sk, *sv;
        };   /* workspace storage */
#endif
        auto prep = [&](const float *dk, const float *dv, const size_t *cs, SetIdx &si) {
            const size_t ncell = (size_t)ncx * ncy, total = cs[ncell];
            VF vmx = VF::zero(); /* keys >= 0, so the zero padding of loadn is harmless */
            size_t i0 = 0;
            for (; i0 + N <= total; i0 += N) vmx = vmax(vmx, VF::load(dk + i0));
            if (i0 < total) vmx = vmax(vmx, VF::loadn(dk + i0, (int)(total - i0)));
            const float mx = hmax(vmx);
            const float sc = mx > 0.0f ? (float)(HBN - 1) / std::sqrt(mx) : 0.0f;
            /* bin position sqrt(key) * sc of every candidate, vectorised (truncated to the bin below) */
            float *const bpos = ws.buf(28, total + N);
            const VF vsc = VF::set1(sc);
            for (i0 = 0; i0 + N <= total; i0 += N) (vsqrt(VF::load(dk + i0)) * vsc).store(bpos + i0);
            if (i0 < total) (vsqrt(VF::loadn(dk + i0, (int)(total - i0))) * vsc).storen(bpos + i0, (int)(total - i0));
            memset(si.cum, 0, sizeof(uint32_t) * ncell * HB1);
            uint8_t *const bi = ws.tbuf<uint8_t>(7, tcap);
            uint32_t pos[HBN];
            double vs[HBN];
            for (size_t ci = 0; ci < ncell; ci++) {
                const size_t a0 = cs[ci], n = cs[ci + 1] - a0;
                uint32_t *cu = si.cum + ci * HB1;
                double *su = si.suf + ci * HB1;
                su[HBN] = 0.0;
                std::fill(vs, vs + HBN, 0.0);
                for (size_t i = 0; i < n; i++) {
                    const int bb = bin_top(bpos[a0 + i], HBN - 1); /* a NaN key goes to the top bin */
                    bi[i] = (uint8_t)bb;
                    cu[bb + 1]++;
                    vs[bb] += dv[a0 + i];
                }
                for (int bb = 0; bb < HBN; bb++) {
                    cu[bb + 1] += cu[bb];
                    pos[bb] = cu[bb];
                }
                for (int bb = HBN - 1; bb >= 0; bb--) su[bb] = su[bb + 1] + vs[bb];
                for (size_t i = 0; i < n; i++) {
                    const uint32_t q = pos[bi[i]]++;
                    si.sk[a0 + q] = dk[a0 + i];
                    si.sv[a0 + q] = dv[a0 + i];
#if SHARP_KERNEL_DEBUG
                    si.sx[a0 + q] = si.ix[a0 + i];
#endif
                }
            }
        };
        const size_t ncell_all = (size_t)ncx * ncy;
#if SHARP_KERNEL_DEBUG
        SetIdx sin_{ws.tbuf<uint32_t>(2, ncell_all * HB1),
                    ws.tbuf<double>(3, ncell_all * HB1),
                    ws.buf(34, cell_n[ncell_all] + 1),
                    ws.buf(35, cell_n[ncell_all] + 1),
                    ixn,
                    ws.buf(41, cell_n[ncell_all] + 1)};
        SetIdx sic_{ws.tbuf<uint32_t>(4, ncell_all * HB1),
                    ws.tbuf<double>(5, ncell_all * HB1),
                    ws.buf(36, cell_c[ncell_all] + 1),
                    ws.buf(37, cell_c[ncell_all] + 1),
                    ixc,
                    ws.buf(42, cell_c[ncell_all] + 1)};
#else
        SetIdx sin_{ws.tbuf<uint32_t>(2, ncell_all * HB1), ws.tbuf<double>(3, ncell_all * HB1),
                    ws.buf(34, cell_n[ncell_all] + 1), ws.buf(35, cell_n[ncell_all] + 1)};
        SetIdx sic_{ws.tbuf<uint32_t>(4, ncell_all * HB1), ws.tbuf<double>(5, ncell_all * HB1),
                    ws.buf(36, cell_c[ncell_all] + 1), ws.buf(37, cell_c[ncell_all] + 1)};
#endif
        prep(nk.data(), nv.data(), cell_n, sin_);
        prep(ck.data(), cv.data(), cell_c, sic_);
        std::pair<float, float> *const tb = ws.tbuf<std::pair<float, float>>(6, tcap);
#if SHARP_KERNEL_DEBUG
        uint8_t *mark_to = nullptr; /* the edge map that rms_tile marks its selection in */
#endif
        auto rms_tile = [&](const SetIdx &si, const size_t *cs, int cx0, int cx1, int cy0, int cy1,
                            std::vector<float> &tvx) {
            size_t cell[64];
            int nce = 0;
            for (int cy = cy0; cy < cy1; cy++)
                for (int cx = cx0; cx < cx1 && nce < 64; cx++) cell[nce++] = (size_t)cy * ncx + cx;
            auto C = [&](int bb) { /* candidates of the tile with bin < bb */
                                   size_t t = 0;
                                   for (int j = 0; j < nce; j++) t += si.cum[cell[j] * HB1 + bb];
                                   return t;
            };
            const size_t c = C(HBN);
            if ((int)c < P.min_cand) return;
            const size_t k = (size_t)(0.9 * (double)(c - 1)), need = c - k;
            if ((int)need < P.min_edge_px) return;
            int lo = 0, hi = HBN - 1; /* smallest bin bk with C(bk + 1) > k */
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (C(mid + 1) > k) hi = mid;
                else lo = mid + 1;
            }
            const int bk = lo;
            const size_t below = C(bk), inb = C(bk + 1) - below, above = c - below - inb, take = need - above;
            double acc = 0.0;
            size_t nt = 0;
            for (int j = 0; j < nce; j++) {
                const size_t ci = cell[j], a0 = cs[ci];
                acc += si.suf[ci * HB1 + bk + 1];
                for (size_t i = a0 + si.cum[ci * HB1 + bk]; i < a0 + si.cum[ci * HB1 + bk + 1]; i++)
                    tb[nt++] = {si.sk[i], si.sv[i]};
            }
            auto gt = [](const std::pair<float, float> &x, const std::pair<float, float> &y) {
                return x.first > y.first || (x.first == y.first && x.second > y.second);
            };
            if (take < nt) std::nth_element(tb, tb + take, tb + nt, gt);
            for (size_t i = 0; i < take && i < nt; i++) acc += tb[i].second;
            tvx.push_back((float)std::sqrt(std::max(acc / (double)need, 0.0)));
#if SHARP_KERNEL_DEBUG
            { /* mark the selection: every candidate in the bins above bk, and the top `take` of bin bk */
                struct Kv {
                    float k, v, i;
                };
                std::vector<Kv> kv;
                for (int j = 0; j < nce; j++) {
                    const size_t ci = cell[j], a0 = cs[ci];
                    for (size_t i = a0 + si.cum[ci * HB1 + bk + 1]; i < a0 + si.cum[ci * HB1 + HBN]; i++)
                        mark_to[(size_t)si.sx[i]]++;
                    for (size_t i = a0 + si.cum[ci * HB1 + bk]; i < a0 + si.cum[ci * HB1 + bk + 1]; i++)
                        kv.push_back({si.sk[i], si.sv[i], si.sx[i]});
                }
                std::sort(kv.begin(), kv.end(),
                          [](const Kv &x, const Kv &y) { return x.k > y.k || (x.k == y.k && x.v > y.v); });
                for (size_t i = 0; i < take && i < kv.size(); i++) mark_to[(size_t)kv[i].i]++;
            }
#endif
        };
        /* tile spans in cells at grid offset k (in cells): starts at -k, CPT cells wide, clipped to the box;
         * a clipped tile is kept when it is longer than half a tile or spans the whole box */
        auto spans = [&](int nc, int extent, int k, std::vector<std::pair<int, int>> &out) {
            out.clear();
            for (int s = -k; s < nc; s += CPT) {
                const int a = std::max(s, 0), b = std::min(s + CPT, nc);
                if (b <= a) continue;
                const int len = std::min(b * CS, extent) - a * CS;
                if (len * 2 > P.tile || (a == 0 && b == nc)) out.emplace_back(a, b);
            }
        };
        /* The grids: every pair (kx, ky) of the n_off offsets 0, 1/4, 1/2, 3/4 tile, the x and y offsets
         * independent (n_off^2 grids), the diagonal grids kx = ky first. With the legacy grids (kx = ky
         * only) a box under two tiles wide had one tile per grid, anchored at the top-left or bottom-right
         * corner; the independent offsets add the top-right and bottom-left placements. */
        const int n_off = std::max(1, std::min(P.n_off, CPT));
        const int n_grid = P.tile_indep ? n_off * n_off : n_off;
        int grid_k[SHARP_MAX_GRIDS][2];
        {
            int g = 0;
            for (int i = 0; i < n_off; i++) {
                grid_k[g][0] = grid_k[g][1] = i * CPT / n_off;
                g++;
            }
            if (P.tile_indep)
                for (int j = 0; j < n_off; j++)
                    for (int i = 0; i < n_off; i++)
                        if (i != j) {
                            grid_k[g][0] = i * CPT / n_off;
                            grid_k[g][1] = j * CPT / n_off;
                            g++;
                        }
        }
#if SHARP_KERNEL_DEBUG
        {
            dc->cell = CS;
            dc->n_off = n_off;
            dc->n_grid = n_grid;
        }
#endif
#if SHARP_KERNEL_MASK
        /* band coverage per cell: half-res samples (by their top-left pixel) inside the box, and those in the band */
        std::vector<int> cov_in((size_t)ncx * ncy, 0), cov_all((size_t)ncx * ncy, 0);
        for (int yy = (y0 + 1) / 2; yy < h && 2 * yy < y1; yy++)
            for (int xx = (x0 + 1) / 2; xx < w && 2 * xx < x1; xx++) {
                const size_t ci = (size_t)((2 * yy - y0) / CS) * ncx + (size_t)((2 * xx - x0) / CS);
                cov_all[ci]++;
                cov_in[ci] += band[(size_t)yy * w + xx] != 0;
            }
        mc.tiles.clear();
        mc.n_grid = n_grid;
        mc.tiles_cov_max = 0;
#endif
        double sn50 = 0.0, sn75 = 0.0, sc50 = 0.0, sc75 = 0.0;
        int kn = 0, kc = 0, tn_max = 0, tc_max = 0, tiles_total = 0;
        f.edge_px = 0;
        std::vector<std::pair<int, int>> sx, sy;
        sx.reserve(32);
        sy.reserve(32);
        for (int oi = 0; oi < n_grid; oi++) {
            const int kx = grid_k[oi][0], ky = grid_k[oi][1];
            spans(ncx, x1 - x0, kx, sx);
            spans(ncy, y1 - y0, ky, sy);
            tvn.clear();
            tvc.clear();
#if SHARP_KERNEL_MASK
            int n_cov = 0;
#endif
            for (const auto &ry : sy)
                for (const auto &rx : sx) {
#if SHARP_KERNEL_MASK
                    long ci_in = 0, ci_all = 0;
                    for (int cy = ry.first; cy < ry.second; cy++)
                        for (int cx = rx.first; cx < rx.second; cx++) {
                            ci_in += cov_in[(size_t)cy * ncx + cx];
                            ci_all += cov_all[(size_t)cy * ncx + cx];
                        }
                    const float cover = ci_all ? (float)ci_in / (float)ci_all : 0.0f;
                    if (!(cover >= P.mask_cover) || ci_in == 0) continue;
                    n_cov++;
                    const size_t mbn = tvn.size(), mbc = tvc.size();
#endif
#if SHARP_KERNEL_DEBUG
                    const size_t bn = tvn.size(), bc = tvc.size();
                    mark_to = dc->edge_n.data();
#endif
                    rms_tile(sin_, cell_n, rx.first, rx.second, ry.first, ry.second, tvn);
#if SHARP_KERNEL_DEBUG
                    mark_to = dc->edge_c.data();
#endif
                    rms_tile(sic_, cell_c, rx.first, rx.second, ry.first, ry.second, tvc);
#if SHARP_KERNEL_DEBUG
                    {
                        DebugTile t;
                        t.off = oi;
                        t.x0 = x0 + rx.first * CS;
                        t.x1 = std::min(x0 + rx.second * CS, x1);
                        t.y0 = y0 + ry.first * CS;
                        t.y1 = std::min(y0 + ry.second * CS, y1);
                        size_t cnn = 0, ccc = 0;
                        for (int cy = ry.first; cy < ry.second; cy++)
                            for (int cx = rx.first; cx < rx.second; cx++) {
                                const size_t ci = (size_t)cy * ncx + cx;
                                cnn += cell_n[ci + 1] - cell_n[ci];
                                ccc += cell_c[ci + 1] - cell_c[ci];
                            }
                        t.cand_n = (int)cnn;
                        t.cand_c = (int)ccc;
                        t.es_n = tvn.size() > bn ? tvn.back() : NAN;
                        t.es_c = tvc.size() > bc ? tvc.back() : NAN;
                        dc->tiles.push_back(t);
                    }
#endif
#if SHARP_KERNEL_MASK
                    {
                        MaskTile t;
                        t.grid = oi;
                        t.ix = (int)(&rx - sx.data());
                        t.iy = (int)(&ry - sy.data());
                        t.x0 = x0 + rx.first * CS;
                        t.x1 = std::min(x0 + rx.second * CS, x1);
                        t.y0 = y0 + ry.first * CS;
                        t.y1 = std::min(y0 + ry.second * CS, y1);
                        t.cover = cover;
                        t.es_n = tvn.size() > mbn ? tvn.back() : NAN;
                        t.es_c = tvc.size() > mbc ? tvc.back() : NAN;
                        mc.tiles.push_back(t);
                    }
#endif
                }
#if SHARP_KERNEL_MASK
            mc.tiles_cov_max = std::max(mc.tiles_cov_max, n_cov);
#endif
            tn_max = std::max(tn_max, (int)tvn.size());
            tc_max = std::max(tc_max, (int)tvc.size());
#if SHARP_KERNEL_DEBUG
            {
                dc->offsets[oi] = kx * CS;
                dc->offsets_y[oi] = ky * CS;
                dc->tiles_n_off[oi] = (int)tvn.size();
                dc->tiles_c_off[oi] = (int)tvc.size();
            }
#endif
            if (!tvn.empty()) {
                sn50 += quantile_sorted(tvn, 0.5);
                sn75 += quantile_sorted(tvn, 0.75);
                kn++;
            }
#if SHARP_KERNEL_DEBUG
            if (!tvn.empty()) dc->es_n50_off[oi] = quantile_sorted(tvn, 0.5); /* the same median again */
#endif
            if (!tvc.empty()) {
                sc50 += quantile_sorted(tvc, 0.5);
                sc75 += quantile_sorted(tvc, 0.75);
                kc++;
            }
#if SHARP_KERNEL_DEBUG
            if (!tvc.empty()) dc->es_c50_off[oi] = quantile_sorted(tvc, 0.5); /* the same median again */
#endif
        }
        /* legacy es_q50 / es_q75 / es_max: sample across overlapping grids */
        struct LTileRec {
            int x0, y0, x1, y1, ncand, nsel;
            float val;
        };
        std::vector<LTileRec> all_l_tiles;
        for (int oi = 0; oi < n_grid; oi++) {
            const int kx = grid_k[oi][0], ky = grid_k[oi][1];
            spans(ncx, x1 - x0, kx, sx);
            spans(ncy, y1 - y0, ky, sy);
            for (const auto &ry : sy)
                for (const auto &rx : sx) {
                    tiles_total++;
                    const size_t nl = gather(cell_l, lk.data(), lv.data(), rx.first, rx.second, ry.first, ry.second);
                    LTileRec rec{x0 + rx.first * CS,
                                 y0 + ry.first * CS,
                                 std::min(x0 + rx.second * CS, x1),
                                 std::min(y0 + ry.second * CS, y1),
                                 (int)nl,
                                 0,
                                 NAN};
                    if ((int)nl >= P.min_cand) {
                        top_values(tk.data(), tvv.data(), nl, sel);
                        rec.nsel = (int)sel.size();
                        if (rec.nsel >= P.min_edge_px) { rec.val = quantile_sorted(sel, 0.5); }
                    }
                    all_l_tiles.push_back(rec);
                }
        }
#if SHARP_KERNEL_DEBUG
        for (size_t i = 0; i < all_l_tiles.size(); i++) {
            const auto &rec = all_l_tiles[i];
            dc->legacy.push_back({rec.x0, rec.y0, rec.x1, rec.y1, rec.ncand, rec.nsel, rec.val});
        }
#endif
        for (const auto &rec : all_l_tiles) {
            if (std::isfinite(rec.val)) {
                tv.push_back(rec.val);
                f.edge_px += rec.nsel;
            }
        }
        f.tiles = (int)tv.size();
        f.tiles_total = tiles_total;
        if (tv.empty()) {
            f.es_q50 = f.es_q75 = f.es_max = NAN;
        } else {
            std::sort(tv.begin(), tv.end());
            f.es_max = tv.back();
            f.es_q50 = quantile_sorted(tv.data(), tv.size(), 0.5);
            f.es_q75 = quantile_sorted(tv.data(), tv.size(), 0.75);
        }
        /* tiles_n / tiles_c: the most tiles that qualified at any offset (0 only when none did) */
        f.tiles_n = tn_max;
        f.es_n50 = kn ? (float)(sn50 / kn) : NAN;
        f.es_n75 = kn ? (float)(sn75 / kn) : NAN;
        f.tiles_c = tc_max;
        f.es_c50 = kc ? (float)(sc50 / kc) : NAN;
        f.es_c75 = kc ? (float)(sc75 / kc) : NAN;
#if !SHARP_KERNEL_MASK && !SHARP_KERNEL_DEBUG
        /* extra tile sizes asked for by the caller (sharp_measure_tiles): es_q75 only, from the maps above */
        if (ws.n_legacy > 0) {
            /* noise-relative floor (sharp_measure_tiles_nf): a half-res sample whose range is below the range its grey
             * level's noise alone reaches gets range 0, so the legacy gate (RG >= P.floor) drops it; a sample that passes
             * keeps its range, so its steepness m / RG is unchanged */
            const float *RGl = RG;
            if (ws.legacy_floor) {
                float *const RGe = ws.buf(50, nh);
                for (int hy = 0; hy < h; hy++) {
                    const float *const lf =
                        ws.legacy_floor + (ptrdiff_t)((ws.legacy_oy + 2 * hy) >> 1) * ws.legacy_floor_stride;
                    const size_t r = (size_t)hy * w;
                    for (int hx = 0; hx < w; hx++)
                        RGe[r + hx] = RG[r + hx] >= lf[(ws.legacy_ox + 2 * hx) >> 1] ? RG[r + hx] : 0.0f;
                }
                RGl = RGe;
            }
            for (int i = 0; i < ws.n_legacy; i++)
                ws.legacy[i].q75 = legacy_es_q75(MG, RGl, HA, W, H, box, P, ws.legacy[i], ws);
        }
#endif
    }
    sw_.mark(2);

    /* --- hf band (G0.5 - G1) and high pass (Y - G1) energy over the box ------------------ */
    {
        double e_dog = 0.0, e_hp = 0.0, e_t2 = 0.0, e_t0 = 0.0;
        for (int yy = y0; yy < y1; yy++) {
            const float *b1 = B1 + (size_t)yy * W, *b2 = B2 + (size_t)yy * W, *b3 = B3 + (size_t)yy * W,
                        *yr = Y + (size_t)yy * W;
            VF acc1 = VF::zero(), acc2 = VF::zero(), acc3 = VF::zero(), acc4 = VF::zero();
            int xx = x0;
            for (; xx + N <= x1; xx += N) {
                VF v1 = VF::load(b1 + xx), v2 = VF::load(b2 + xx), v3 = VF::load(b3 + xx), vy = VF::load(yr + xx);
                VF d = v2 - v1, hp = vy - v1, t2 = v1 - v3, t0 = vy - v2;
                acc1 = acc1 + d * d;
                acc2 = acc2 + hp * hp;
                acc3 = acc3 + t2 * t2;
                acc4 = acc4 + t0 * t0;
            }
            if (xx < x1) {
                int m = x1 - xx;
                VF v1 = VF::loadn(b1 + xx, m), v2 = VF::loadn(b2 + xx, m), v3 = VF::loadn(b3 + xx, m),
                   vy = VF::loadn(yr + xx, m);
                VF d = v2 - v1, hp = vy - v1, t2 = v1 - v3, t0 = vy - v2;
                acc1 = acc1 + d * d;
                acc2 = acc2 + hp * hp;
                acc3 = acc3 + t2 * t2;
                acc4 = acc4 + t0 * t0;
            }
            e_dog += hsum(acc1);
            e_hp += hsum(acc2);
            e_t2 += hsum(acc3);
            e_t0 += hsum(acc4);
        }
        double px = (double)bw * bh;
        tex.E2 = e_t2 / px;
        tex.E0 = e_t0 / px;
        tex.valid = tex.nhist > 0;
        f.band_energy = (float)(e_dog / px);
        f.hp_energy = (float)(e_hp / px);
        if (std::isfinite(sn) && sn > 0) {
            f.hf_snr = (float)std::log((e_dog / px) / ((double)sn * sn * P.dog_norm));
            f.hp_snr = (float)std::log((e_hp / px) / ((double)sn * sn * P.hp_norm));
        } else {
            f.hf_snr = f.hp_snr = NAN;
        }
        /* noise-robust: band energy minus the grain's energy in that band at the box's grey levels
         * (mean relative noise variance over the box), floored, natural log */
        f.hf_n = f.hp_n = NAN;
        if (std::isfinite(Nop[NOP_DOG]) && std::isfinite(Nop[NOP_HP])) {
            const int hx0 = std::max(0, x0 / 2), hx1 = std::min(w, x1 / 2);
            double s2b = 0.0;
            int ns2 = 0;
            for (int yy = std::max(0, y0 / 2); yy < std::min(h, y1 / 2); yy++) {
                const float *yb = Yb + (size_t)yy * w;
                for (int xx = hx0; xx < hx1; xx++) s2b += nlf2_at(yb[xx]);
                ns2 += std::max(hx1 - hx0, 0);
            }
            s2b = ns2 ? s2b / ns2 : 1.0;
            f.hf_n = (float)std::log(std::max(e_dog / px - Nop[NOP_DOG] * s2b, (double)P.hf_n_floor));
            f.hp_n = (float)std::log(std::max(e_hp / px - Nop[NOP_HP] * s2b, (double)P.hf_n_floor));
        }
    }
    /* --- fine scale (sigma 2, full res) for the outline blur ----------------------------- */
    grad_mag(B3, W, H, 0.5f, MG); /* MG = fine |grad| (full res) */
    sw_.mark(3);

    /* --- outline blur: NMS points of the coarse gradient inside the box ------------------ */
    {
        f.ob_n = f.ob_cand = 0;
        f.ob_med = f.ob_q25 = f.ob_q75 = NAN;
        if (std::isfinite(sn)) {
            const float tan225 = 0.41421356f;
            std::vector<std::pair<float, float>> sw;
            sw.reserve(512);
            const float sf2 = P.ob_sf * P.ob_sf, sc2 = P.ob_sc * P.ob_sc;
            /* noise bias of the fine-gradient peak (the maximum over 7 samples along the normal):
             * twice the measured G2-gradient noise energy at the point's grey level; the white-noise
             * formula only when the flat blocks gave no measurement */
            const bool have_g2 = std::isfinite(Nop[NOP_G2]);
            const float noise_bias_white = 2.0f * sn * sn / (4.0f * 3.14159265f * sf2 * sf2);
            const float amin = std::max(P.ob_amin, 8.0f * sn);
#if SHARP_KERNEL_DEBUG
            {
                dc->ob_amin = amin;
                dc->ob_rstep = P.ob_rstep;
            }
#endif
            int cand = 0;
            const int hx0 = std::max(0, x0 / 2), hy0 = std::max(0, y0 / 2), hx1 = std::min(w, (x1 + 1) / 2),
                      hy1 = std::min(h, (y1 + 1) / 2);
            const VF vt = VF::set1(tan225), vzero = VF::zero(), vcoh = VF::set1(P.ob_coh);
            std::vector<uint32_t> hits;
            hits.reserve(512);
#if SHARP_KERNEL_MASK
            mc.points.clear();
#endif
            for (int yy = hy0; yy < hy1; yy++) {
                const float *p = HP + (size_t)yy * w, *cx = HCX + (size_t)yy * w, *cy = HCY + (size_t)yy * w;
                const float *co = HCO + (size_t)yy * w;
                const float *pu = HP + (size_t)clampi(yy - 1, 0, h - 1) * w,
                            *pd = HP + (size_t)clampi(yy + 1, 0, h - 1) * w;
                /* vector pass over the interior columns: NMS + coherence mask, hits collected */
                hits.clear();
                int xa = std::max(hx0, 1), xb = std::min(hx1, w - 1);
                for (int xx = xa; xx < xb; xx += N) {
                    int m = std::min(N, xb - xx);
                    VF vp = VF::loadn(p + xx, m), vcx = VF::loadn(cx + xx, m), vcy = VF::loadn(cy + xx, m);
                    VF ax = vabs(vcx), ay = vabs(vcy);
                    VM mh = cmp_ge(vt * ax, ay); /* horizontal gradient */
                    VM mv = cmp_ge(vt * ay, ax); /* vertical */
                    VM diag = mandnot(mandnot(cmp_ge(vp, vp), mh), mv); /* all-true and not mh and not mv */
                    VM same = cmp_gt(vcx * vcy, vzero);
                    VF pl = VF::loadn(p + xx - 1, m), pr = VF::loadn(p + xx + 1, m);
                    VF ul = VF::loadn(pu + xx - 1, m), uc = VF::loadn(pu + xx, m), ur = VF::loadn(pu + xx + 1, m);
                    VF dl = VF::loadn(pd + xx - 1, m), dc = VF::loadn(pd + xx, m), dr = VF::loadn(pd + xx + 1, m);
                    VF n1 = pl, n2 = pr;
                    n1 = blend(mv, n1, uc);
                    n2 = blend(mv, n2, dc);
                    VM d45 = mand(diag, same), d135 = mandnot(diag, same);
                    n1 = blend(d45, n1, dr);
                    n2 = blend(d45, n2, ul);
                    n1 = blend(d135, n1, dl);
                    n2 = blend(d135, n2, ur);
                    VM ok = mand(mand(cmp_gt(vp, vzero), mand(cmp_ge(vp, n1), cmp_ge(vp, n2))),
                                 cmp_ge(VF::loadn(co + xx, m), vcoh));
                    uint32_t bits = mbits(ok) & (m >= 32 ? 0xffffffffu : ((1u << m) - 1u));
                    while (bits) {
                        hits.push_back((uint32_t)(xx + ctz32(bits)));
                        bits &= bits - 1u;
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
                    if (tan225 * ax >= ay) {
                        n1 = p[xl];
                        n2 = p[xr];
                    } else if (tan225 * ay >= ax) {
                        n1 = pu[xx];
                        n2 = pd[xx];
                    } else if (cx[xx] * cy[xx] > 0.0f) {
                        n1 = pd[xr];
                        n2 = pu[xl];
                    } else {
                        n1 = pd[xl];
                        n2 = pu[xr];
                    }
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
                        int py = clampf_i(std::floor(fy + t * ny + 0.5f), 0, H - 1);
                        int px = clampf_i(std::floor(fx + t * nx + 0.5f), 0, W - 1);
                        gfm = std::max(gfm, MG[(size_t)py * W + px]);
                    }
                    const float nb2 =
                        have_g2 ? 2.0f * Nop[NOP_G2] * nlf2_at(Yb[(size_t)yy * w + xx]) : noise_bias_white;
                    float gfc = std::sqrt(std::max(gfm * gfm - nb2, 0.0f));
                    float r = std::max(gfc / (wgt + 1e-9f), 1.0005f);
                    float sb2 = (sc2 - r * r * sf2) / (r * r - 1.0f);
                    float sb = std::sqrt(std::min(std::max(sb2, 0.25f), 100.0f));
                    float amp = wgt * std::sqrt(2.0f * 3.14159265f * (sb * sb + sc2));
#if SHARP_KERNEL_DEBUG
                    /* centre of the 2 x 2 full-res pixels of the half-res sample */
                    dc->points.push_back({2.0f * (float)xx + 1.0f, 2.0f * (float)yy + 1.0f, sb, wgt, r, amp,
                                          (amp >= amin && r <= P.ob_rstep) ? 1 : 0});
#endif
#if SHARP_KERNEL_MASK
                    mc.points.push_back({2.0f * (float)xx + 1.0f, 2.0f * (float)yy + 1.0f, sb, wgt,
                                         (amp >= amin && r <= P.ob_rstep) ? 1 : 0});
#endif
                    if (amp >= amin && r <= P.ob_rstep) sw.emplace_back(sb, wgt);
                }
            }
            f.ob_cand = cand;
            f.ob_n = (int)sw.size();
            if (cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n) {
                weighted_quantiles_3(sw.data(), sw.size(), f.ob_q25, f.ob_med, f.ob_q75);
            }
        }
    }
    sw_.mark(5);
}

} // namespace SHARP_ISA_NS
} // namespace sharp
