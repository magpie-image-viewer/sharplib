/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Pan Diff Blobs (sharp_pdiff_*): pan-compensated differencing of a burst, the C++ port of the numpy spike "idea F"
 * of Magpie (analysis-scripts/motion/track_diff.py, branch track-diff, mode 2: each frame against the one before).
 *
 * A subject the photographer follows sits still in the frame while the background slides by. The pan is found by
 * phase correlation, the previous frame is warped by it and subtracted; what is left over is what moved against
 * the background. Stages, all per frame step and in the order of sharp_pdiff_push:
 *   pan:    the input reduced by pan_reduce, cropped to a multiple of 16, mean-free and Hann-windowed spectrum (kept
 *           for the next step), cross spectrum, surface, the `hyps` strongest sub-pixel peaks as hypotheses; with
 *           several, the hypothesis whose warped previous frame matches best on a sample grid (mean of the clipped
 *           gradient-normalised residual) is the pan. The spike took the strongest peak only (hyps = 1);
 *   resid:  both frames blurred ([1 2 1] / 4 each way), the previous one warped by the pan (bilinear, edges
 *           replicated), |difference| over the (5 x 5 max of the larger local gradient + eps); strips of the border
 *           that the warp had to invent are zeroed. Computed in bands of rows so the temporaries stay in cache;
 *   blobs:  level = max(r_floor, median + k_sig x 1.4826 x MAD) over every 4th pixel each way; `cell` px cells with
 *           more than cell_frac of their pixels over the level; cells with fewer than 3 set cells in their 3 x 3
 *           dropped; one-cell dilation; 8-connected components of at least min_cells cells; each with its box, area,
 *           mean residual, centroid and, with chroma planes, its mean Cb and Cr;
 *   assoc:  (sharp_pdiff_finish, pdiff_assoc.cpp) ids for all blobs by a gated constant-velocity association, and the
 *           target track of the seed box forward and backward in time.
 * The numerics follow the numpy spike in float32 with the same operation order (the FFT differs, and so does the
 * hypothesis choice when hyps > 1). Scalar single-thread C++17 at the baseline ISA, deterministic. */
#include "motion_pc.h"
#include "pdiff_assoc.h"
#include "sharp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <numeric>
#include <vector>

namespace {

using pdiffx::Box;
using pdiffx::Cand;
using Clock = std::chrono::steady_clock;
static float ms_since(Clock::time_point t)
{ return (float)std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int BAND = 32; // rows per band of the residual
constexpr int SAMPLE = 4; // sample grid of the hypothesis score and of the level statistics, px
constexpr float SCORE_CLIP = 3.f; // a sample's normalised residual is clipped to this in the hypothesis score
constexpr float PAN_EPS_ABS = 1e-9f; // phase-correlation cross-spectrum regularisation: |R| + abs + rel x max |R|
constexpr float PAN_EPS_REL = 1e-3f;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* ---- blur, warp, residual ---------------------------------------------------------------------------------- */

/* the [1 2 1] / 4 blur of a uint8 grey image (row stride `stride` bytes, may be negative) in both directions, edges
 * replicated, into out (w x h floats); tmp: w floats x 3 */
void blur_u8(const uint8_t *g, ptrdiff_t stride, int w, int h, float *out)
{
    std::vector<float> v((size_t)w * h);
    for (int y = 0; y < h; y++) {
        const uint8_t *a = g + (ptrdiff_t)std::max(y - 1, 0) * stride, *b = g + (ptrdiff_t)y * stride,
                      *c = g + (ptrdiff_t)std::min(y + 1, h - 1) * stride;
        float *d = v.data() + (size_t)y * w;
        for (int x = 0; x < w; x++) d[x] = (float)((int)a[x] + 2 * (int)b[x] + (int)c[x]) * 0.25f;
    }
    for (int y = 0; y < h; y++) {
        const float *s = v.data() + (size_t)y * w;
        float *d = out + (size_t)y * w;
        d[0] = (s[0] + 2 * s[0] + s[std::min(1, w - 1)]) * 0.25f;
        for (int x = 1; x < w - 1; x++) d[x] = (s[x - 1] + 2 * s[x] + s[x + 1]) * 0.25f;
        if (w > 1) d[w - 1] = (s[w - 2] + 2 * s[w - 1] + s[w - 1]) * 0.25f;
    }
}

/* b(x, y) = a(x - sx, y - sy): bilinear, coordinates clamped to the image (the numpy spike's warp) */
struct Warp {
    int w, h, ix, iy;
    float fx, fy, wx0, wy0;
    Warp(int w_, int h_, float sx, float sy) : w(w_), h(h_)
    {
        ix = (int)std::floor(sx);
        iy = (int)std::floor(sy);
        fx = sx - (float)ix;
        fy = sy - (float)iy;
        wx0 = 1.f - fx;
        wy0 = 1.f - fy;
    }
    void row(const float *a, int y, float *out) const
    {
        const float *ra = a + (size_t)clampi(y - iy, 0, h - 1) * w, *rb = a + (size_t)clampi(y - iy - 1, 0, h - 1) * w;
        auto px = [&](int x) {
            const int xa = clampi(x - ix, 0, w - 1), xb = clampi(x - ix - 1, 0, w - 1);
            out[x] = wy0 * (wx0 * ra[xa] + fx * ra[xb]) + fy * (wx0 * rb[xa] + fx * rb[xb]);
        };
        // x - ix - 1 >= 0 and x - ix <= w - 1: both source columns inside
        const int lo = clampi(ix + 1, 0, w), hi = clampi(w + ix, lo, w);
        for (int x = 0; x < lo; x++) px(x);
        const float *a0 = ra - ix, *a1 = ra - ix - 1, *b0 = rb - ix, *b1 = rb - ix - 1;
        for (int x = lo; x < hi; x++) out[x] = wy0 * (wx0 * a0[x] + fx * a1[x]) + fy * (wx0 * b0[x] + fx * b1[x]);
        for (int x = hi; x < w; x++) px(x);
    }
};

/* gradient magnitude of the row y of an image given rows y - 1, y, y + 1 (already clamped): sqrt(gx^2 + gy^2) / 2 with
 * central differences, the x ends replicated */
inline void gradmag_row(const float *up, const float *mid, const float *dn, int w, float *out)
{
    auto at = [&](int x) {
        const float gx = mid[std::min(x + 1, w - 1)] - mid[std::max(x - 1, 0)], gy = dn[x] - up[x];
        out[x] = std::sqrt(gx * gx + gy * gy) * 0.5f;
    };
    at(0);
    for (int x = 1; x < w - 1; x++) {
        const float gx = mid[x + 1] - mid[x - 1], gy = dn[x] - up[x];
        out[x] = std::sqrt(gx * gx + gy * gy) * 0.5f;
    }
    if (w > 1) at(w - 1);
}

/* the residual R of the blurred frame bt against the blurred previous frame bp warped by (sx, sy) (w x h floats):
 * |bt - bw| / (5 x 5 max of max(|grad bt|, |grad bw|) + eps), in bands of rows */
void residual_map(const float *bt, const float *bp, int w, int h, float sx, float sy, float eps, float *R)
{
    const Warp wp(w, h, sx, sy);
    const int rows = BAND + 6;
    std::vector<float> bw((size_t)rows * w), gm(w), gmh((size_t)(BAND + 4) * w);
    for (int y0 = 0; y0 < h; y0 += BAND) {
        const int y1 = std::min(h, y0 + BAND);
        const int r0 = std::max(0, y0 - 3), r1 = std::min(h, y1 + 3); // warped rows
        for (int r = r0; r < r1; r++) wp.row(bp, r, bw.data() + (size_t)(r - r0) * w);
        const int g0 = std::max(0, y0 - 2), g1 = std::min(h, y1 + 2); // rows of the horizontal max
        for (int r = g0; r < g1; r++) {
            const int rm = std::max(r - 1, 0), rp = std::min(r + 1, h - 1);
            const float *wu = bw.data() + (size_t)(rm - r0) * w, *wm = bw.data() + (size_t)(r - r0) * w,
                        *wd = bw.data() + (size_t)(rp - r0) * w;
            const float *tu = bt + (size_t)rm * w, *tm = bt + (size_t)r * w, *td = bt + (size_t)rp * w;
            float *g = gmh.data() + (size_t)(r - g0) * w;
            gradmag_row(tm == tu ? tm : tu, tm, td, w, g); // gradient of bt (into g, then merged)
            gradmag_row(wu, wm, wd, w, gm.data());
            for (int x = 0; x < w; x++) g[x] = std::max(g[x], gm[x]);
            // horizontal 5-max, in place via gm as the source copy
            std::memcpy(gm.data(), g, sizeof(float) * w);
            for (int x = 0; x < w; x++) {
                float m = gm[clampi(x - 2, 0, w - 1)];
                for (int k = -1; k <= 2; k++) m = std::max(m, gm[clampi(x + k, 0, w - 1)]);
                g[x] = m;
            }
        }
        for (int y = y0; y < y1; y++) {
            const float *p0 = gmh.data() + (size_t)(clampi(y - 2, 0, h - 1) - g0) * w,
                        *p1 = gmh.data() + (size_t)(clampi(y - 1, 0, h - 1) - g0) * w,
                        *p2 = gmh.data() + (size_t)(y - g0) * w,
                        *p3 = gmh.data() + (size_t)(clampi(y + 1, 0, h - 1) - g0) * w,
                        *p4 = gmh.data() + (size_t)(clampi(y + 2, 0, h - 1) - g0) * w;
            const float *t = bt + (size_t)y * w, *b = bw.data() + (size_t)(y - r0) * w;
            float *o = R + (size_t)y * w;
            for (int x = 0; x < w; x++) {
                const float m = std::max(std::max(std::max(p0[x], p1[x]), std::max(p2[x], p3[x])), p4[x]);
                o[x] = std::fabs(t[x] - b[x]) / (m + eps);
            }
        }
    }
}

/* the score of a pan hypothesis: the mean of the clipped normalised residual over a sample grid (positions whose
 * source lies inside the previous frame); lower is a better match. The local gradient is taken at the sample only. */
float hyp_score(const float *bt, const float *bp, int w, int h, float sx, float sy, float eps)
{
    const Warp wp(w, h, sx, sy);
    double sum = 0;
    long n = 0;
    auto grad = [&](const float *a, int x, int y) {
        const float gx = a[(size_t)y * w + x + 1] - a[(size_t)y * w + x - 1],
                    gy = a[(size_t)(y + 1) * w + x] - a[(size_t)(y - 1) * w + x];
        return std::sqrt(gx * gx + gy * gy) * 0.5f;
    };
    for (int y = SAMPLE; y < h - SAMPLE; y += SAMPLE) {
        const int ya = y - wp.iy, yb = ya - 1;
        if (ya < 1 || yb < 1 || ya > h - 2 || yb > h - 2) continue;
        const float *ra = bp + (size_t)ya * w, *rb = bp + (size_t)yb * w;
        for (int x = SAMPLE; x < w - SAMPLE; x += SAMPLE) {
            const int xa = x - wp.ix, xb = xa - 1;
            if (xa < 1 || xb < 1 || xa > w - 2 || xb > w - 2) continue;
            const float v = wp.wy0 * (wp.wx0 * ra[xa] + wp.fx * ra[xb]) + wp.fy * (wp.wx0 * rb[xa] + wp.fx * rb[xb]);
            const float g = std::max(grad(bt, x, y), grad(bp, xa, ya));
            sum += std::min(std::fabs(bt[(size_t)y * w + x] - v) / (g + eps), SCORE_CLIP);
            n++;
        }
    }
    return n ? (float)(sum / (double)n) : 1e30f;
}

/* ---- blobs --------------------------------------------------------------------------------------------------- */

/* numpy.median of v (reorders it) */
float median_of(std::vector<float> &v)
{
    const size_t n = v.size(), m = n / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    const float hi = v[m];
    if (n % 2) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + m);
    return 0.5f * (lo + hi);
}

/* the mean of a uint8 plane (cw x ch, row stride cs) over the input-px rect [x0, x1) x [y0, y1) of a w x h frame */
inline void chroma_sum(const uint8_t *p, int cw, int ch, ptrdiff_t cs, int w, int h, int x0, int y0, int x1, int y1,
                       double &sum, long &n)
{
    const int a0 = (int)((long long)x0 * cw / w), a1 = std::max(a0 + 1, (int)(((long long)x1 * cw + w - 1) / w));
    const int b0 = (int)((long long)y0 * ch / h), b1 = std::max(b0 + 1, (int)(((long long)y1 * ch + h - 1) / h));
    for (int y = std::min(b0, ch - 1); y < std::min(b1, ch); y++)
        for (int x = std::min(a0, cw - 1); x < std::min(a1, cw); x++) {
            sum += p[(ptrdiff_t)y * cs + x];
            n++;
        }
}

struct Chroma {
    const uint8_t *cb = nullptr, *cr = nullptr;
    int cw = 0, ch = 0;
    ptrdiff_t cs = 0;
};

} // namespace

struct sharp_pdiff {
    sharp_pdiff_params P;
    int W = 0, H = 0, pw = 0, ph = 0, nframes = 0;
    bool finished = false;
    struct Seed {
        int frame;
        Box box;
    };
    std::vector<Seed> seeds;
    // per-frame working state
    sharp_motion::Spectrum spec_prev;
    std::vector<float> bp, bt, R;
    // results
    std::vector<sharp_pdiff_frame> frames;
    std::vector<std::vector<Cand>> cands;
    std::vector<std::vector<uint8_t>> maps;
    std::vector<std::vector<float>> resid;
    std::vector<sharp_pdiff_blob> blobs;
    std::vector<sharp_pdiff_target> target;
    int map_w = 0, map_h = 0;
    float ms_pan = 0, ms_resid = 0, ms_blobs = 0, ms_assoc = 0;

    int push(const uint8_t *grey, ptrdiff_t stride, const Chroma &cc);
    int finish();
    void analyse(int f, const float *cur, const float *prev, float sx, float sy, bool use, const Chroma &cc);
    std::vector<uint8_t> c0cb, c0cr; // chroma planes of frame 0, until frame 1 gives it its residual
    int c0w = 0, c0h = 0;
};

namespace {

/* the cells of the mask -> the blobs: see the file header */
void blobs_of(const float *R, int w, int h, float level, const sharp_pdiff_params &P, const Chroma &cc,
              std::vector<Cand> &out)
{
    const int C = P.cell, gw = w / C, gh = h / C;
    std::vector<uint8_t> m((size_t)gw * gh, 0);
    {
        std::vector<int> cnt(gw);
        const double lim = (double)P.cell_frac * (double)(C * C);
        for (int cy = 0; cy < gh; cy++) {
            std::fill(cnt.begin(), cnt.end(), 0);
            for (int y = cy * C; y < (cy + 1) * C; y++) {
                const float *r = R + (size_t)y * w;
                for (int cx = 0; cx < gw; cx++) {
                    int c = 0;
                    for (int k = 0; k < C; k++) c += r[cx * C + k] > level;
                    cnt[cx] += c;
                }
            }
            for (int cx = 0; cx < gw; cx++) m[(size_t)cy * gw + cx] = (double)cnt[cx] > lim ? 1 : 0;
        }
    }
    auto nbr = [&](const std::vector<uint8_t> &a, int x, int y) {
        int n = 0;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                const int xx = x + dx, yy = y + dy;
                if (xx >= 0 && yy >= 0 && xx < gw && yy < gh) n += a[(size_t)yy * gw + xx];
            }
        return n;
    };
    std::vector<uint8_t> k2((size_t)gw * gh, 0);
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) k2[(size_t)y * gw + x] = m[(size_t)y * gw + x] && nbr(m, x, y) >= 3;
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) m[(size_t)y * gw + x] = nbr(k2, x, y) > 0; // one-cell dilation
    // 8-connected components, labelled in raster order of their first cell
    std::vector<int> lab((size_t)gw * gh, 0), stack;
    int nl = 0;
    struct Comp {
        int x0, y0, x1, y1, n;
        double sx, sy;
    };
    std::vector<Comp> comps;
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            if (!m[(size_t)y * gw + x] || lab[(size_t)y * gw + x]) continue;
            nl++;
            Comp c{x, y, x + 1, y + 1, 0, 0, 0};
            stack.assign(1, y * gw + x);
            lab[(size_t)y * gw + x] = nl;
            while (!stack.empty()) {
                const int cur = stack.back();
                stack.pop_back();
                const int cx = cur % gw, cy = cur / gw;
                c.n++;
                c.x0 = std::min(c.x0, cx);
                c.y0 = std::min(c.y0, cy);
                c.x1 = std::max(c.x1, cx + 1);
                c.y1 = std::max(c.y1, cy + 1);
                c.sx += cx;
                c.sy += cy;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        const int xx = cx + dx, yy = cy + dy;
                        if (xx < 0 || yy < 0 || xx >= gw || yy >= gh) continue;
                        const size_t o = (size_t)yy * gw + xx;
                        if (m[o] && !lab[o]) {
                            lab[o] = nl;
                            stack.push_back((int)o);
                        }
                    }
            }
            comps.push_back(c);
        }
    std::vector<int> want(nl + 1, -1);
    for (int i = 0; i < nl; i++)
        if (comps[i].n >= P.min_cells) {
            want[i + 1] = (int)out.size();
            Cand b;
            b.box = {(float)(comps[i].x0 * C), (float)(comps[i].y0 * C), (float)(comps[i].x1 * C),
                     (float)(comps[i].y1 * C)};
            b.area = comps[i].n;
            b.cx = (float)((comps[i].sx / comps[i].n + 0.5) * C); // replaced by the weighted centroid below
            b.cy = (float)((comps[i].sy / comps[i].n + 0.5) * C);
            out.push_back(b);
        }
    if (out.empty()) return;
    // mean residual and mean chroma over the pixels of each blob's cells, one pass over the cells
    std::vector<double> rs(out.size(), 0), wx(out.size(), 0), wy(out.size(), 0), cbs(out.size(), 0), crs(out.size(), 0);
    std::vector<long> cn(out.size(), 0), pn(out.size(), 0);
    for (int cy = 0; cy < gh; cy++)
        for (int cx = 0; cx < gw; cx++) {
            const int l = lab[(size_t)cy * gw + cx];
            if (!l || want[l] < 0) continue;
            const int b = want[l];
            // the pixels above the level, weighted by their residual (capped at 10)
            for (int y = cy * C; y < (cy + 1) * C; y++) {
                const float *r = R + (size_t)y * w + cx * C;
                for (int k = 0; k < C; k++)
                    if (r[k] > level) {
                        const double v = std::min(r[k], 10.f);
                        rs[b] += v;
                        wx[b] += v * (cx * C + k);
                        wy[b] += v * y;
                        pn[b]++;
                    }
            }
            if (cc.cb && cc.cr) {
                long n1 = 0, n2 = 0;
                chroma_sum(cc.cb, cc.cw, cc.ch, cc.cs, w, h, cx * C, cy * C, (cx + 1) * C, (cy + 1) * C, cbs[b], n1);
                chroma_sum(cc.cr, cc.cw, cc.ch, cc.cs, w, h, cx * C, cy * C, (cx + 1) * C, (cy + 1) * C, crs[b], n2);
                cn[b] += n1;
            }
        }
    for (size_t b = 0; b < out.size(); b++) {
        if (pn[b] > 0) {
            out[b].mean_res = (float)(rs[b] / (double)pn[b]);
            out[b].cx = (float)(wx[b] / rs[b]);
            out[b].cy = (float)(wy[b] / rs[b]);
        }
        if (cc.cb && cc.cr && cn[b] > 0) {
            out[b].has_feat = true;
            out[b].feat[0] = (float)(cbs[b] / (double)cn[b]);
            out[b].feat[1] = (float)(crs[b] / (double)cn[b]);
        }
    }
    size_t keep = 0; // a blob without a pixel over the level (the dilation grew it from nothing) is dropped
    for (size_t b = 0; b < out.size(); b++)
        if (pn[b] > 0) out[keep++] = out[b];
    out.resize(keep);
}

} // namespace

/* the residual of the frame `cur` against `prev` warped by (sx, sy), its level, blobs and maps, into the records of
 * frame f (both blurred, W x H); use = false (a pan that is not trusted) gives no blobs */
void sharp_pdiff::analyse(int f, const float *cur, const float *prev, float sx, float sy, bool use, const Chroma &cc)
{
    auto t0 = Clock::now();
    sharp_pdiff_frame &fr = frames[f];
    const size_t npx = (size_t)W * H;
    R.resize(npx);
    residual_map(cur, prev, W, H, sx, sy, P.eps, R.data());
    // border strips the warp had to invent
    {
        const int mx = std::min(W, (int)std::ceil(std::fabs(sx)) + 3),
                  my = std::min(H, (int)std::ceil(std::fabs(sy)) + 3);
        for (int y = 0; y < H; y++) {
            float *r = R.data() + (size_t)y * W;
            if (sx >= 0) std::fill(r, r + mx, 0.f);
            else std::fill(r + W - mx, r + W, 0.f);
        }
        if (sy >= 0) std::fill(R.begin(), R.begin() + (size_t)my * W, 0.f);
        else std::fill(R.end() - (size_t)my * W, R.end(), 0.f);
    }
    ms_resid += ms_since(t0);

    t0 = Clock::now();
    {
        std::vector<float> v;
        v.reserve((size_t)((H + SAMPLE - 1) / SAMPLE) * ((W + SAMPLE - 1) / SAMPLE));
        for (int y = 0; y < H; y += SAMPLE)
            for (int x = 0; x < W; x += SAMPLE) v.push_back(R[(size_t)y * W + x]);
        const float med = median_of(v);
        for (float &e : v) e = std::fabs(e - med);
        const float mad = median_of(v);
        fr.med = med;
        fr.mad = mad;
        fr.level = std::max(P.r_floor, med + P.k_sig * 1.4826f * mad);
    }
    if (use) blobs_of(R.data(), W, H, fr.level, P, cc, cands[f]);
    fr.nblobs = (int)cands[f].size();
    if (P.keep_maps >= 1) {
        std::vector<uint8_t> &mp = maps[f];
        const int D = P.map_div;
        mp.assign((size_t)map_w * map_h, 0);
        const float sc = 255.f / (3.f * fr.level);
        for (int my = 0; my < map_h; my++)
            for (int mx = 0; mx < map_w; mx++) {
                const int x0 = mx * D, x1 = std::min(W, x0 + D), y0 = my * D, y1 = std::min(H, y0 + D);
                double s = 0;
                for (int y = y0; y < y1; y++)
                    for (int x = x0; x < x1; x++) s += std::min(R[(size_t)y * W + x] * sc, 255.f);
                mp[(size_t)my * map_w + mx] = (uint8_t)std::min(255.0, s / ((double)(x1 - x0) * (y1 - y0)) + 0.5);
            }
    }
    if (P.keep_maps >= 2) resid[f] = R;
    ms_blobs += ms_since(t0);
}

int sharp_pdiff::push(const uint8_t *grey, ptrdiff_t stride, const Chroma &cc)
{
    const int i = nframes;
    const size_t npx = (size_t)W * H;
    auto t0 = Clock::now();
    // pan scale frame
    sharp_motion::Spectrum spec;
    {
        const int r = P.pan_reduce;
        std::vector<float> a;
        if (r == 2) a = sharp_motion::reduce2(grey, stride, pw, ph);
        else {
            a.resize((size_t)pw * ph);
            const float inv = 1.f / (float)(r * r);
            for (int y = 0; y < ph; y++)
                for (int x = 0; x < pw; x++) {
                    int s = 0;
                    for (int dy = 0; dy < r; dy++)
                        for (int dx = 0; dx < r; dx++) s += grey[(ptrdiff_t)(y * r + dy) * stride + x * r + dx];
                    a[(size_t)y * pw + x] = (float)s * inv;
                }
        }
        spec = sharp_motion::pc_spectrum(a, pw, ph);
    }
    float ms = ms_since(t0);
    ms_pan += ms;
    t0 = Clock::now();
    bt.resize(npx);
    blur_u8(grey, stride, W, H, bt.data());
    ms_resid += ms_since(t0);

    frames.emplace_back();
    sharp_pdiff_frame &fr = frames.back();
    std::memset(&fr, 0, sizeof(fr));
    cands.emplace_back();
    maps.emplace_back();
    resid.emplace_back();
    if (i > 0) {
        t0 = Clock::now();
        const std::vector<float> c = sharp_motion::pc_surface(spec_prev, spec, PAN_EPS_ABS, PAN_EPS_REL);
        std::vector<sharp_motion::SubPeak> pk = sharp_motion::pc_peaks_sub(c, pw, ph, P.hyps);
        if (pk.empty()) pk.push_back({0.f, 0.f, 0.f});
        const float k = (float)P.pan_reduce;
        fr.nhyp = (int)pk.size();
        int best = 0;
        for (int j = 0; j < fr.nhyp; j++) {
            fr.hyp_x[j] = k * pk[j].dx;
            fr.hyp_y[j] = k * pk[j].dy;
            fr.hyp_res[j] = fr.nhyp > 1 ? hyp_score(bt.data(), bp.data(), W, H, fr.hyp_x[j], fr.hyp_y[j], P.eps) : 0.f;
            if (fr.hyp_res[j] < fr.hyp_res[best]) best = j;
        }
        fr.hyp = best;
        fr.pan_x = fr.hyp_x[best];
        fr.pan_y = fr.hyp_y[best];
        fr.pan_z = pk[best].z;
        ms_pan += ms_since(t0);

        analyse(i, bt.data(), bp.data(), fr.pan_x, fr.pan_y, fr.pan_z >= P.pan_min_z, cc);
        if (i == 1) { // frame 0 against frame 1 warped back by the pan of frame 1
            Chroma c0;
            if (!c0cb.empty()) {
                c0.cb = c0cb.data();
                c0.cr = c0cr.data();
                c0.cw = c0w;
                c0.ch = c0h;
                c0.cs = c0w;
            }
            analyse(0, bp.data(), bt.data(), -fr.pan_x, -fr.pan_y, frames[1].pan_z >= P.pan_min_z, c0);
            c0cb.clear();
            c0cr.clear();
        }
    } else {
        if (cc.cb) { // frame 0 keeps its chroma until frame 1 arrives
            c0w = cc.cw;
            c0h = cc.ch;
            c0cb.resize((size_t)cc.cw * cc.ch);
            c0cr.resize((size_t)cc.cw * cc.ch);
            for (int y = 0; y < cc.ch; y++) {
                std::memcpy(&c0cb[(size_t)y * cc.cw], cc.cb + (ptrdiff_t)y * cc.cs, (size_t)cc.cw);
                std::memcpy(&c0cr[(size_t)y * cc.cw], cc.cr + (ptrdiff_t)y * cc.cs, (size_t)cc.cw);
            }
        }
    }
    spec_prev = std::move(spec);
    bp.swap(bt);
    nframes++;
    return SHARP_OK;
}

int sharp_pdiff::finish()
{
    const auto t0 = Clock::now();
    const int n = nframes;
    // ids for all blobs
    pdiffx::BlobIds ids(P);
    blobs.clear();
    for (int f = 0; f < n; f++) {
        std::vector<int> id, age;
        std::vector<float> vx, vy;
        ids.step(frames[f].pan_x, frames[f].pan_y, cands[f], id, age, vx, vy);
        // order by id within the frame
        std::vector<int> ord(cands[f].size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return id[a] < id[b]; });
        for (int o : ord) {
            const Cand &c = cands[f][o];
            sharp_pdiff_blob b;
            std::memset(&b, 0, sizeof(b));
            b.frame = f;
            b.id = id[o];
            b.x0 = c.box.x0;
            b.y0 = c.box.y0;
            b.x1 = c.box.x1;
            b.y1 = c.box.y1;
            b.area = c.area;
            b.mean_res = c.mean_res;
            b.cx = c.cx;
            b.cy = c.cy;
            b.vx = vx[o];
            b.vy = vy[o];
            b.age = age[o];
            b.has_feat = c.has_feat ? 1 : 0;
            b.feat[0] = c.feat[0];
            b.feat[1] = c.feat[1];
            blobs.push_back(b);
        }
    }
    // the target tracks: from the seed frames forward, and backward, all tracks of a pass stepped together
    target.clear();
    const int ns = (int)seeds.size();
    if (ns) {
        target.assign((size_t)ns * n, sharp_pdiff_target());
        auto put = [&](int k, int f, const pdiffx::TargetStep &s, int id) {
            sharp_pdiff_target &t = target[(size_t)k * n + f];
            t.track = k;
            t.frame = f;
            t.state = s.state;
            t.id = id;
            t.x0 = s.box.x0;
            t.y0 = s.box.y0;
            t.x1 = s.box.x1;
            t.y1 = s.box.y1;
            t.nmerge = s.nmerge;
        };
        for (int dir = 1; dir >= -1; dir -= 2) {
            pdiffx::TargetSet ts(P);
            std::vector<int> member; // seed index of each track in ts
            for (int f = dir > 0 ? 0 : n - 1; f >= 0 && f < n; f += dir) {
                if (!member.empty()) {
                    const float px = dir > 0 ? frames[f].pan_x : -frames[f - dir].pan_x,
                                py = dir > 0 ? frames[f].pan_y : -frames[f - dir].pan_y;
                    const std::vector<pdiffx::TargetStep> st = ts.step(cands[f], px, py);
                    for (size_t j = 0; j < member.size(); j++) put(member[j], f, st[j], ts.id((int)j));
                }
                for (int k = 0; k < ns; k++)
                    if (seeds[k].frame == f) {
                        put(k, f, {SHARP_PDIFF_OK, seeds[k].box, 0}, 1);
                        ts.start(seeds[k].box, cands[f]);
                        member.push_back(k);
                    }
            }
        }
    }
    ms_assoc = ms_since(t0);
    finished = true;
    return SHARP_OK;
}

namespace {

bool params_ok(const sharp_pdiff_params &p)
{
    auto fin = [](float v) { return std::isfinite(v); };
    return (p.pan_reduce == 1 || p.pan_reduce == 2 || p.pan_reduce == 4) && p.hyps >= 1 &&
           p.hyps <= SHARP_PDIFF_MAX_HYP && fin(p.pan_min_z) && p.pan_min_z >= 0 && fin(p.eps) && p.eps > 0 &&
           fin(p.k_sig) && p.k_sig >= 0 && fin(p.r_floor) && p.r_floor >= 0 && p.cell >= 2 && p.cell <= 32 &&
           fin(p.cell_frac) && p.cell_frac > 0 && p.cell_frac <= 1 && p.min_cells >= 1 && fin(p.blob_gate) &&
           p.blob_gate >= 0 && p.blob_gap >= 0 && p.blob_gap <= 16 && fin(p.feat_gate) && p.feat_gate >= 0 &&
           fin(p.gate) && p.gate >= 0 && fin(p.gate_grow) && p.gate_grow >= 0 && (p.pick == 0 || p.pick == 1) &&
           fin(p.neigh) && p.neigh >= 0 && fin(p.str_frac) && p.str_frac >= 0 && fin(p.str_ema) && p.str_ema >= 0 &&
           p.str_ema <= 1 && p.lost_n >= 0 && p.lost_n <= 64 && fin(p.size_smooth) && p.size_smooth >= 0 &&
           p.size_smooth <= 1 && fin(p.size_lo) && p.size_lo > 0 && fin(p.size_hi) && p.size_hi >= p.size_lo &&
           fin(p.merge_max) && p.merge_max > 0 && fin(p.area_lo) && p.area_lo >= 0 && fin(p.area_hi) &&
           p.area_hi >= p.area_lo && fin(p.reacq_lo) && p.reacq_lo >= 0 && fin(p.reacq_hi) &&
           p.reacq_hi >= p.reacq_lo && fin(p.vel_smooth) && p.vel_smooth >= 0 && p.vel_smooth <= 1 &&
           p.keep_maps >= 0 && p.keep_maps <= 2 && p.map_div >= 1 && p.map_div <= 16;
}

} // namespace

extern "C" SHARP_API int sharp_pdiff_version(void) { return SHARP_PDIFF_VERSION; }

extern "C" SHARP_API void sharp_pdiff_params_default(sharp_pdiff_params *p)
{
    if (!p) return;
    p->pan_reduce = 2;
    p->hyps = 1;
    p->pan_min_z = 0.f;
    p->eps = 8.f;
    p->k_sig = 8.f;
    p->r_floor = 0.6f;
    p->cell = 4;
    p->cell_frac = 0.3f;
    p->min_cells = 6;
    p->blob_gate = 0.5f;
    p->blob_gap = 2;
    p->feat_gate = 0.f;
    p->gate = 1.f;
    p->gate_grow = 0.5f;
    p->pick = 1;
    p->neigh = 0.3f;
    p->str_frac = 0.5f;
    p->str_ema = 0.3f;
    p->lost_n = 2;
    p->size_smooth = 0.5f;
    p->size_lo = 0.8f;
    p->size_hi = 1.25f;
    p->merge_max = 2.f;
    p->area_lo = 0.05f;
    p->area_hi = 9.f;
    p->reacq_lo = 0.3f;
    p->reacq_hi = 2.5f;
    p->vel_smooth = 0.5f;
    p->keep_maps = 0;
    p->map_div = 4;
}

extern "C" SHARP_API int sharp_pdiff_open(int width, int height, const sharp_pdiff_params *params, sharp_pdiff **out)
{
    if (!out) return SHARP_E_ARG;
    *out = nullptr;
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536) return SHARP_E_ARG;
    sharp_pdiff_params par;
    sharp_pdiff_params_default(&par);
    if (params) par = *params;
    if (!params_ok(par)) return SHARP_E_ARG;
    if (width < 64 || height < 64) return SHARP_E_SMALL;
    const int rw = width / par.pan_reduce, rh = height / par.pan_reduce;
    const int pw = rw >= 16 ? rw & ~15 : rw, ph = rh >= 16 ? rh & ~15 : rh;
    if (pw < 16 || ph < 16 || width / par.cell < 3 || height / par.cell < 3) return SHARP_E_SMALL;
    try {
        std::unique_ptr<sharp_pdiff> d(new sharp_pdiff());
        d->P = par;
        d->W = width;
        d->H = height;
        d->pw = pw;
        d->ph = ph;
        if (par.keep_maps >= 1) {
            d->map_w = (width + par.map_div - 1) / par.map_div;
            d->map_h = (height + par.map_div - 1) / par.map_div;
        }
        *out = d.release();
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_pdiff_push(sharp_pdiff *d, const uint8_t *grey, ptrdiff_t stride, const uint8_t *cb,
                                          const uint8_t *cr, int cw, int ch, ptrdiff_t cstride)
{
    if (!d || !grey || d->finished) return SHARP_E_ARG;
    const ptrdiff_t as = stride < 0 ? -stride : stride;
    if (stride == PTRDIFF_MIN || as < d->W || as > PTRDIFF_MAX / d->H) return SHARP_E_ARG;
    Chroma cc;
    if (cb || cr) {
        if (!cb || !cr || cw <= 0 || ch <= 0 || cstride < cw) return SHARP_E_ARG;
        if (cstride > PTRDIFF_MAX / ch) return SHARP_E_ARG;
        cc.cb = cb;
        cc.cr = cr;
        cc.cw = cw;
        cc.ch = ch;
        cc.cs = cstride;
    }
    try {
        return d->push(grey, stride, cc);
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_pdiff_seed(sharp_pdiff *d, int frame, const float box[4])
{
    if (!d || !box || d->finished || frame < 0 || (int)d->seeds.size() >= SHARP_PDIFF_MAX_SEEDS) return SHARP_E_ARG;
    for (int i = 0; i < 4; i++)
        if (!std::isfinite(box[i])) return SHARP_E_ARG;
    if (!(box[2] > box[0]) || !(box[3] > box[1])) return SHARP_E_ARG;
    try {
        d->seeds.push_back({frame, {box[0], box[1], box[2], box[3]}});
    } catch (...) {
        return SHARP_E_NOMEM;
    }
    return SHARP_OK;
}

extern "C" SHARP_API int sharp_pdiff_seed_auto(sharp_pdiff *d, float box_out[4])
{
    if (!d || !box_out || d->finished || d->nframes < 3 || (int)d->seeds.size() >= SHARP_PDIFF_MAX_SEEDS)
        return SHARP_E_ARG;
    const float tol = 0.015f * (float)d->W;
    const pdiffx::Cand *best = nullptr;
    float bs = 0;
    for (const pdiffx::Cand &x : d->cands[0]) {
        float cx = x.box.cx(), cy = x.box.cy();
        const float sx = std::max(x.box.w(), tol), sy = std::max(x.box.h(), tol);
        bool ok = true;
        for (int i = 1; i <= 2 && ok; i++) {
            cx += d->frames[i].pan_x;
            cy += d->frames[i].pan_y;
            bool any = false;
            for (const pdiffx::Cand &y : d->cands[i])
                if (std::fabs(y.box.cx() - cx) <= sx && std::fabs(y.box.cy() - cy) <= sy) any = true;
            ok = any;
        }
        const float sc = (float)x.area * x.mean_res;
        if (ok && sc > bs) {
            bs = sc;
            best = &x;
        }
    }
    if (!best) return SHARP_E_ARG;
    box_out[0] = best->box.x0;
    box_out[1] = best->box.y0;
    box_out[2] = best->box.x1;
    box_out[3] = best->box.y1;
    return sharp_pdiff_seed(d, 0, box_out);
}

extern "C" SHARP_API int sharp_pdiff_finish(sharp_pdiff *d, sharp_pdiff_info *info)
{
    if (!d || !info || d->nframes < 2) return SHARP_E_ARG;
    for (const auto &sd : d->seeds)
        if (sd.frame >= d->nframes) return SHARP_E_ARG;
    try {
        if (!d->finished) {
            const int rc = d->finish();
            if (rc != SHARP_OK) return rc;
        }
        info->frames = d->nframes;
        info->blobs = (int)d->blobs.size();
        info->targets = (int)d->seeds.size();
        info->map_w = d->map_w;
        info->map_h = d->map_h;
        info->ms_pan = d->ms_pan;
        info->ms_resid = d->ms_resid;
        info->ms_blobs = d->ms_blobs;
        info->ms_assoc = d->ms_assoc;
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_pdiff_get(const sharp_pdiff *d, sharp_pdiff_frame *frames, sharp_pdiff_blob *blobs,
                                         sharp_pdiff_target *target)
{
    if (!d || !d->finished) return SHARP_E_ARG;
    if (frames && !d->frames.empty())
        std::memcpy(frames, d->frames.data(), sizeof(sharp_pdiff_frame) * d->frames.size());
    if (blobs && !d->blobs.empty()) std::memcpy(blobs, d->blobs.data(), sizeof(sharp_pdiff_blob) * d->blobs.size());
    if (target && !d->target.empty())
        std::memcpy(target, d->target.data(), sizeof(sharp_pdiff_target) * d->target.size());
    return SHARP_OK;
}

extern "C" SHARP_API int sharp_pdiff_map(const sharp_pdiff *d, int frame, uint8_t *out, ptrdiff_t stride)
{
    if (!d || !out || !d->finished || d->P.keep_maps < 1 || frame < 0 || frame >= d->nframes) return SHARP_E_ARG;
    if (stride == PTRDIFF_MIN || (stride < 0 ? -stride : stride) < d->map_w) return SHARP_E_ARG;
    for (int y = 0; y < d->map_h; y++)
        std::memcpy(out + (ptrdiff_t)y * stride, d->maps[frame].data() + (size_t)y * d->map_w, (size_t)d->map_w);
    return SHARP_OK;
}

extern "C" SHARP_API int sharp_pdiff_residual(const sharp_pdiff *d, int frame, float *out, ptrdiff_t stride)
{
    if (!d || !out || !d->finished || d->P.keep_maps < 2 || frame < 0 || frame >= d->nframes) return SHARP_E_ARG;
    if (stride == PTRDIFF_MIN || (stride < 0 ? -stride : stride) < d->W) return SHARP_E_ARG;
    for (int y = 0; y < d->H; y++)
        std::memcpy(out + (ptrdiff_t)y * stride, d->resid[frame].data() + (size_t)y * d->W, sizeof(float) * d->W);
    return SHARP_OK;
}

extern "C" SHARP_API void sharp_pdiff_close(sharp_pdiff *d) { delete d; }
