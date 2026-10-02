/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Occluder rejection for the mask-aware features (Subject mode, sharp_measure_mask_ex_u8).
 *
 * A foreground object that crosses the subject in focus (a leaf, a twig, a grass blade, a fence wire)
 * puts sharp, coherent edges into the subject's band while the subject itself may be soft. Such an
 * object almost always continues outside the subject mask. The rule: sharp coherent structure in a ring
 * around the mask (the ring is measured from the mask minus the pixels the caller marks as not subject)
 * seeds; sharp coherent band candidates within occ_rho px of a seed are flagged as occluder edges. The
 * flags then grow along their own edge line into the subject (same orientation within occ_dang, gaps
 * of up to occ_gap samples bridged), so a twig that crosses the whole subject is followed to its middle
 * while the subject's texture and outline, which turn, stop the growth. A tile whose strongest
 * candidates are mostly flagged is rejected, and outline points on flagged pixels are dropped.
 *
 * All maps are half resolution ((W/2) x (H/2) of the crop), scalar code: the maps cost a few ms per
 * subject against the kernel's tens of ms. Constants were chosen on unrated frames and synthetic
 * occluders (Magpie analysis-scripts/focus_abs/subject_mode.py, docs/FOCUS-MODEL.md). */
#include "internal.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sharp {

namespace {

/* separable Gaussian blur of a w x h float image, edge samples repeated; both passes run along rows (the
 * inner loops are contiguous and vectorise), each output sums its taps in kernel order */
void blur(const float *src, int w, int h, const GKernel &g, float *dst, std::vector<float> &tmp)
{
    const int r = g.r;
    tmp.resize((size_t)w * h);
    std::vector<float> line((size_t)w + 2 * r);
    for (int y = 0; y < h; y++) {
        const float *s = src + (size_t)y * w;
        for (int i = 0; i < w + 2 * r; i++) line[(size_t)i] = s[clampi(i - r, 0, w - 1)];
        float *o = tmp.data() + (size_t)y * w;
        std::fill(o, o + w, 0.0f);
        for (int k = 0; k <= 2 * r; k++) {
            const float kk = g.k[k];
            const float *l = line.data() + k;
            for (int x = 0; x < w; x++) o[x] += kk * l[x];
        }
    }
    for (int y = 0; y < h; y++) {
        float *o = dst + (size_t)y * w;
        std::fill(o, o + w, 0.0f);
        for (int k = 0; k <= 2 * r; k++) {
            const float kk = g.k[k];
            const float *l = tmp.data() + (size_t)clampi(y + k - r, 0, h - 1) * w;
            for (int x = 0; x < w; x++) o[x] += kk * l[x];
        }
    }
}

/* running max (or min) over a window of 2 r + 1 samples along a row of n values */
template <bool MAX> void run_ext(const float *s, int n, int r, float *o)
{
    for (int i = 0; i < n; i++) {
        const int a = std::max(0, i - r), b = std::min(n - 1, i + r);
        float v = s[a];
        for (int j = a + 1; j <= b; j++) v = MAX ? std::max(v, s[j]) : std::min(v, s[j]);
        o[i] = v;
    }
}

/* local range: max - min over a k x k window (k odd), window clipped at the edges; the vertical pass runs
 * along rows */
void local_range(const float *s, int w, int h, int k, float *out)
{
    const int r = k / 2;
    std::vector<float> mx((size_t)w * h), mn((size_t)w * h), vx((size_t)w), vn((size_t)w);
    for (int y = 0; y < h; y++) {
        run_ext<true>(s + (size_t)y * w, w, r, mx.data() + (size_t)y * w);
        run_ext<false>(s + (size_t)y * w, w, r, mn.data() + (size_t)y * w);
    }
    for (int y = 0; y < h; y++) {
        const int a = std::max(0, y - r), b = std::min(h - 1, y + r);
        std::copy(mx.data() + (size_t)a * w, mx.data() + (size_t)(a + 1) * w, vx.data());
        std::copy(mn.data() + (size_t)a * w, mn.data() + (size_t)(a + 1) * w, vn.data());
        for (int j = a + 1; j <= b; j++) {
            const float *px = mx.data() + (size_t)j * w, *pn = mn.data() + (size_t)j * w;
            for (int x = 0; x < w; x++) {
                vx[(size_t)x] = std::max(vx[(size_t)x], px[x]);
                vn[(size_t)x] = std::min(vn[(size_t)x], pn[x]);
            }
        }
        float *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = vx[(size_t)x] - vn[(size_t)x];
    }
}

} // namespace

/* Chebyshev dilation of a w x h 0/1 map by r samples (separable running counts) */
void dilate_map(const uint8_t *m, int w, int h, int r, uint8_t *out)
{
    if (r <= 0) {
        std::copy(m, m + (size_t)w * h, out);
        return;
    }
    std::vector<uint8_t> t((size_t)w * h);
    for (int y = 0; y < h; y++) {
        const uint8_t *a = m + (size_t)y * w;
        uint8_t *o = t.data() + (size_t)y * w;
        int run = 0;
        for (int x = 0; x < r && x < w; x++) run += a[x] != 0;
        for (int x = 0; x < w; x++) {
            if (x + r < w) run += a[x + r] != 0;
            if (x - r - 1 >= 0) run -= a[x - r - 1] != 0;
            o[x] = run > 0;
        }
    }
    /* vertical pass along rows: per-column running counts */
    std::vector<int> run((size_t)w, 0);
    for (int y = 0; y < r && y < h; y++)
        for (int x = 0; x < w; x++) run[(size_t)x] += t[(size_t)y * w + x];
    for (int y = 0; y < h; y++) {
        if (y + r < h)
            for (int x = 0; x < w; x++) run[(size_t)x] += t[(size_t)(y + r) * w + x];
        if (y - r - 1 >= 0)
            for (int x = 0; x < w; x++) run[(size_t)x] -= t[(size_t)(y - r - 1) * w + x];
        uint8_t *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = run[(size_t)x] > 0;
    }
}

/* The half-res maps of the full-res crop Y (W x H floats): S = the steepest full-res gradient of G0.5(Y)
 * in each 2 x 2 block over the local range RGs (11 x 11 range of G0.75 of the binned image, the kernel's
 * es scale without its grain term), key = |grad G0.75(Yb)| (the candidate order), gate = RGs >= floor and
 * the structure-tensor coherence (sigma 1.5 half res) >= coh. */
void occluder_maps(const float *Y, int W, int H, const Params &P, OccMaps &m)
{
    const int w = W / 2, h = H / 2;
    m.w = w;
    m.h = h;
    const size_t n = (size_t)w * h;
    m.S.assign(n, 0.0f);
    m.key.assign(n, 0.0f);
    m.gate.assign(n, 0);
    m.theta.assign(n, 0.0f);
    if (w < 3 || h < 3) return;
    std::vector<float> yb(n), ys(n), rg(n), tmp, gx(n, 0.0f), gy(n, 0.0f);
    for (int y = 0; y < h; y++) {
        const float *r0 = Y + (size_t)(2 * y) * W, *r1 = r0 + W;
        for (int x = 0; x < w; x++)
            yb[(size_t)y * w + x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
    }
    blur(yb.data(), w, h, P.gs_half, ys.data(), tmp);
    local_range(ys.data(), w, h, P.range_kb, rg.data());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            if (x > 0 && x < w - 1) gx[i] = 0.5f * (ys[i + 1] - ys[i - 1]);
            if (y > 0 && y < h - 1) gy[i] = 0.5f * (ys[i + w] - ys[i - w]);
            m.key[i] = std::sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
        }
    /* coherence of the structure tensor */
    std::vector<float> a(n), b(n), c(n), ta(n), tb(n), tc(n);
    for (size_t i = 0; i < n; i++) {
        a[i] = gx[i] * gx[i];
        b[i] = gy[i] * gy[i];
        c[i] = gx[i] * gy[i];
    }
    blur(a.data(), w, h, P.gct_half, ta.data(), tmp);
    blur(b.data(), w, h, P.gct_half, tb.data(), tmp);
    blur(c.data(), w, h, P.gct_half, tc.data(), tmp);
    /* full-res G0.5 gradient, max over each 2 x 2 block; the squared gradient of two full-res rows at a
     * time (contiguous loops), edge samples 0 as in a per-sample loop */
    const int FW = 2 * w, FH = 2 * h;
    std::vector<float> bf((size_t)FW * FH), yf;
    if (W == FW) {
        blur(Y, FW, FH, P.g05, bf.data(), tmp);
    } else {
        yf.resize((size_t)FW * FH);
        for (int y = 0; y < FH; y++) std::copy(Y + (size_t)y * W, Y + (size_t)y * W + FW, yf.data() + (size_t)y * FW);
        blur(yf.data(), FW, FH, P.g05, bf.data(), tmp);
    }
    std::vector<float> g2((size_t)2 * FW);
    for (int y = 0; y < h; y++) {
        for (int dy = 0; dy < 2; dy++) {
            const int Yy = 2 * y + dy;
            const float *r = bf.data() + (size_t)Yy * FW;
            float *o = g2.data() + (size_t)dy * FW;
            const bool vy = Yy > 0 && Yy < FH - 1;
            for (int X = 0; X < FW; X++) {
                const float fx = (X > 0 && X < FW - 1) ? 0.5f * (r[X + 1] - r[X - 1]) : 0.0f;
                const float fy = vy ? 0.5f * (r[X + FW] - r[X - FW]) : 0.0f;
                o[X] = fx * fx + fy * fy;
            }
        }
        for (int x = 0; x < w; x++) {
            const float best = std::max(std::max(0.0f, std::max(g2[(size_t)2 * x], g2[(size_t)2 * x + 1])),
                                        std::max(g2[(size_t)FW + 2 * x], g2[(size_t)FW + 2 * x + 1]));
            const size_t i = (size_t)y * w + x;
            m.S[i] = std::sqrt(best) / std::max(rg[i], 1.0f);
            const float tr = ta[i] + tb[i];
            const float coh = std::sqrt((ta[i] - tb[i]) * (ta[i] - tb[i]) + 4.0f * tc[i] * tc[i]) / (tr + 1e-6f);
            m.gate[i] = rg[i] >= P.floor && coh >= P.coh;
            /* the orientation only where the directional growth reads it (flags and growth candidates) */
            if (P.occ_dang > 0.0f && m.gate[i] && m.S[i] >= P.occ_low)
                m.theta[i] = 0.5f * std::atan2(2.0f * tc[i], ta[i] - tb[i]);
        }
    }
}

/* Occluder flags (w x h, 0/1) from the maps, the half-res mask hm, the half-res exclusion hx (mask
 * pixels that are not subject, or NULL) and the band: seeds are gated samples with S >= occ_seed in
 * the ring (outside the band of hm minus hx, within occ_ring / 2 px beyond it) and on hx; flagged are
 * gated band samples with S >= occ_low within occ_rho / 2 samples of a seed. With occ_flood > 0 the
 * flags then grow along gated band samples with S >= occ_low (8-connected, gaps of up to occ_gap - 1
 * samples bridged) for at most occ_flood samples: an occluder that crosses the whole subject. */
void occluder_flags(const OccMaps &m, const uint8_t *hm, const uint8_t *hx, const uint8_t *band, int band_r,
                    const Params &P, std::vector<uint8_t> &flag)
{
    const int w = m.w, h = m.h;
    const size_t n = (size_t)w * h;
    flag.assign(n, 0);
    if (!n) return;
    std::vector<uint8_t> core(n), cb(n), outer(n), seed(n), near(n);
    for (size_t i = 0; i < n; i++) core[i] = hm[i] && !(hx && hx[i]);
    dilate_map(core.data(), w, h, band_r, cb.data());
    dilate_map(core.data(), w, h, band_r + P.occ_ring / 2, outer.data());
    for (size_t i = 0; i < n; i++)
        seed[i] = ((outer[i] && !cb[i]) || (P.occ_xseed && hx && hx[i])) && m.gate[i] && m.S[i] >= P.occ_seed;
    dilate_map(seed.data(), w, h, P.occ_rho / 2, near.data());
    for (size_t i = 0; i < n; i++) flag[i] = band[i] && near[i] && m.gate[i] && m.S[i] >= P.occ_low;
    if (P.occ_flood <= 0) return;
    /* breadth-first growth, one ring of neighbours (Chebyshev radius g) per step; with occ_dang each flag
     * carries the orientation of the seed-side flag it grew from and grows only along its edge line, so the
     * growth follows a straight-ish structure (a twig, a blade) across low-contrast gaps of up to occ_gap
     * samples and stops where the structure turns (the subject's own outline, its texture) */
    const int g = std::max(1, P.occ_gap);
    const bool dir = P.occ_dang > 0.0f;
    const float cmax = std::cos(P.occ_dang * 3.14159265f / 180.0f);
    std::vector<float> ot;
    if (dir) ot = m.theta;
    std::vector<int> cur, nxt;
    for (size_t i = 0; i < n; i++)
        if (flag[i]) cur.push_back((int)i);
    for (int step = 0; step < (P.occ_flood + g - 1) / g && !cur.empty(); step++) {
        nxt.clear();
        for (int i : cur) {
            const int x = i % w, y = i / w;
            if (dir) {
                /* directional: walk along the edge (perpendicular to the gradient orientation carried by the
                 * flag) up to occ_gap samples each way, at most 1 sample off the line; accept samples whose own
                 * orientation is within occ_dang of the carried one */
                const float ci = std::cos(ot[(size_t)i]), si = std::sin(ot[(size_t)i]);
                for (int t = -g; t <= g; t++)
                    for (int o = -1; o <= 1; o++) {
                        const int xx = x + (int)std::lround(-t * si + o * ci),
                                  yy = y + (int)std::lround(t * ci + o * si);
                        if (xx < 0 || xx >= w || yy < 0 || yy >= h) continue;
                        const size_t j = (size_t)yy * w + xx;
                        if (flag[j] || !band[j] || !m.gate[j] || m.S[j] < P.occ_low) continue;
                        if (std::fabs(std::cos(m.theta[j] - ot[(size_t)i])) < cmax) continue;
                        ot[j] = ot[(size_t)i];
                        flag[j] = 1;
                        nxt.push_back((int)j);
                    }
                continue;
            }
            for (int dy = -g; dy <= g; dy++) {
                const int yy = y + dy;
                if (yy < 0 || yy >= h) continue;
                for (int dx = -g; dx <= g; dx++) {
                    const int xx = x + dx;
                    if (xx < 0 || xx >= w) continue;
                    const size_t j = (size_t)yy * w + xx;
                    if (flag[j] || !band[j] || !m.gate[j] || m.S[j] < P.occ_low) continue;
                    flag[j] = 1;
                    nxt.push_back((int)j);
                }
            }
        }
        cur.swap(nxt);
    }
}

/* share of flagged samples among the tile's strongest candidates (gated band samples with key at or
 * above the 90 % quantile of the tile's candidates, linear interpolation as numpy); NaN without any
 * candidate. x0..y1: the tile in crop pixels. */
float occluder_tile_frac(const OccMaps &m, const uint8_t *band, const std::vector<uint8_t> &flag, int x0, int y0,
                         int x1, int y1, std::vector<float> &buf)
{
    const int ya = std::max(0, y0 / 2), yb = std::min(m.h, (y1 + 1) / 2);
    const int xa = std::max(0, x0 / 2), xb = std::min(m.w, (x1 + 1) / 2);
    buf.clear();
    for (int y = ya; y < yb; y++)
        for (int x = xa; x < xb; x++) {
            const size_t i = (size_t)y * m.w + x;
            if (band[i] && m.gate[i]) buf.push_back(m.key[i]);
        }
    if (buf.empty()) return NAN;
    const size_t k = buf.size();
    const double pos = 0.9 * (double)(k - 1);
    const size_t lo = (size_t)pos;
    std::nth_element(buf.begin(), buf.begin() + (ptrdiff_t)lo, buf.end());
    float thr = buf[lo];
    if (lo + 1 < k) {
        const float nx = *std::min_element(buf.begin() + (ptrdiff_t)lo + 1, buf.end());
        thr = (float)(thr + (pos - (double)lo) * (nx - thr));
    }
    int top = 0, fl = 0;
    for (int y = ya; y < yb; y++)
        for (int x = xa; x < xb; x++) {
            const size_t i = (size_t)y * m.w + x;
            if (band[i] && m.gate[i] && m.key[i] >= thr) {
                top++;
                fl += flag[i] != 0;
            }
        }
    return top ? (float)fl / (float)top : NAN;
}

} // namespace sharp
