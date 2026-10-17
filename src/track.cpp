/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Burst subject tracking, prototype (sharp_track_peaks, sharp_track_match): weighted normalised
 * cross-correlation of a template over a grey search image, coarse to fine, over a few template scales.
 *
 * The caller (Magpie field/track.py) keeps the tracker state: the template (a grey patch of the
 * subject on a downscaled frame), its weights (the subject mask, so background inside the box counts
 * less), the predicted centre and the search radius. This function only does the search:
 *
 *   for every scale s: resample the template and its weights to s times their size (bilinear);
 *   coarse: 2x box-downsampled image and template, exhaustive search over the centre range;
 *   keep the best few separated peaks; fine: -2..+3 px around each at full search resolution;
 *   result: up to k separated peaks (centre, scale, score), best first, so the caller can score them
 *   against its own priors (sharp_track_peaks), or the best one and the runner-up's score, a
 *   distractor measure (sharp_track_match).
 *
 * Weighted NCC at offset p: sum w (T - mT)(I - mI) / sqrt(sum w (T - mT)^2 * sum w (I - mI)^2), with
 * the weighted means over the template footprint. The window sums come from the per-ISA kernel
 * VecOps::ncc_block (vecops.h): one vector lane a window, each lane in the scalar order of operations, so the
 * scores are bit-identical on every ISA path. The coarse map rows and the fine searches of the peaks run on
 * threads (ic::parallel_for), each output written by one task: the same result for every thread count. */
#include "sharp.h"
#include "api_util.h"
#include "vecops.h"

#include <imgcore/pool.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

struct Img {
    int w = 0, h = 0;
    std::vector<float> p;
    float *row(int y) { return p.data() + (size_t)y * w; }
    const float *row(int y) const { return p.data() + (size_t)y * w; }
};

Img resample(const Img &src, int nw, int nh)
{
    Img o;
    o.w = nw;
    o.h = nh;
    o.p.assign((size_t)nw * nh, 0.f);
    const float sx = (float)src.w / nw, sy = (float)src.h / nh;
    for (int y = 0; y < nh; y++) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = (int)std::floor(fy);
        float ay = fy - y0;
        int ya = std::clamp(y0, 0, src.h - 1), yb = std::clamp(y0 + 1, 0, src.h - 1);
        for (int x = 0; x < nw; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = (int)std::floor(fx);
            float ax = fx - x0;
            int xa = std::clamp(x0, 0, src.w - 1), xb = std::clamp(x0 + 1, 0, src.w - 1);
            float v = (1 - ay) * ((1 - ax) * src.row(ya)[xa] + ax * src.row(ya)[xb]) +
                      ay * ((1 - ax) * src.row(yb)[xa] + ax * src.row(yb)[xb]);
            o.row(y)[x] = v;
        }
    }
    return o;
}

Img half(const Img &s)
{
    Img o;
    o.w = std::max(1, s.w / 2);
    o.h = std::max(1, s.h / 2);
    o.p.resize((size_t)o.w * o.h);
    for (int y = 0; y < o.h; y++) {
        const float *a = s.row(std::min(2 * y, s.h - 1)), *b = s.row(std::min(2 * y + 1, s.h - 1));
        for (int x = 0; x < o.w; x++) {
            int x0 = std::min(2 * x, s.w - 1), x1 = std::min(2 * x + 1, s.w - 1);
            o.row(y)[x] = 0.25f * (a[x0] + a[x1] + b[x0] + b[x1]);
        }
    }
    return o;
}

/* template prepared for weighted NCC: t' = w (T - mT), sw = sum w, st2 = sum w (T - mT)^2 */
struct Tpl {
    Img wt, w;        /* w * (T - mT) and w */
    double sw = 0, st2 = 0;
};

Tpl prepare(const Img &t, const Img &w)
{
    Tpl o;
    o.wt = t;
    o.w = w;
    double sw = 0, s = 0;
    for (size_t i = 0; i < t.p.size(); i++) {
        sw += w.p[i];
        s += (double)w.p[i] * t.p[i];
    }
    double m = sw > 0 ? s / sw : 0, s2 = 0;
    for (size_t i = 0; i < t.p.size(); i++) {
        double d = t.p[i] - m;
        o.wt.p[i] = (float)(w.p[i] * d);
        s2 += w.p[i] * d * d;
    }
    o.sw = sw;
    o.st2 = s2;
    return o;
}

/* weighted NCC of the template with its top-left at (x .. x + n - 1, y) of img (every window fully inside), the
 * n scores into out. The sums come from the per-ISA kernel (vecops.h: one window a lane, the scalar operation
 * order of the window), the rest is the same scalar code for every path. */
void ncc_row(const sharp::VecOps &V, const Img &img, const Tpl &t, int x, int y, int n, float *out)
{
    std::vector<double> sums((size_t)3 * n);
    double *c = sums.data(), *si = c + n, *si2 = si + n;
    V.ncc_block(img.row(y) + x, (ptrdiff_t)img.w, t.wt.p.data(), t.w.p.data(), t.w.w, t.w.h, n, c, si, si2);
    for (int p = 0; p < n; p++) {
        double vi = si2[p] - si[p] * si[p] / t.sw;
        out[p] = (vi <= 1e-6 || t.st2 <= 1e-6) ? -1.f : (float)(c[p] / std::sqrt(vi * t.st2));
    }
}

struct Peak {
    float score;
    int x, y;
};

/* v rounded down (up: ceil) and clamped to [lo, hi] before the cast: no float-to-int overflow for a huge
 * or infinite v (the same float arithmetic as before, so in-range results do not change) */
int floor_in(float v, int lo, int hi) { return (int)std::fmin((float)hi, std::fmax((float)lo, std::floor(v))); }
int ceil_in(float v, int lo, int hi) { return (int)std::fmin((float)hi, std::fmax((float)lo, std::ceil(v))); }

/* the search; peaks (k x 4: cx, cy, scale, score) of up to k separated peaks, best first; -> count or < 0 */
int search(const uint8_t *img, int w, int h, ptrdiff_t stride, const uint8_t *tmpl, int tw, int th, ptrdiff_t tstride,
           const uint8_t *weight, ptrdiff_t wstride, float cx, float cy, float rx, float ry, const float *scales,
           int nscales, int k, int threads, float *peaks)
{
    if (!img || !tmpl || !peaks || k < 1 || w < 8 || h < 8 || tw < 4 || th < 4 || nscales < 1 || !scales ||
        stride < w || tstride < tw || (weight && wstride < tw) || !std::isfinite(cx) || !std::isfinite(cy) ||
        !std::isfinite(rx) || !std::isfinite(ry) || rx < 0 || ry < 0)
        return SHARP_E_ARG;
    for (int q = 0; q < nscales; q++)
        if (!std::isfinite(scales[q]) || !(scales[q] > 0)) return SHARP_E_ARG;
    Img I;
    I.w = w;
    I.h = h;
    I.p.resize((size_t)w * h + SHARP_NCC_PAD); /* + the padding the NCC kernel may read (vecops.h) */
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) I.row(y)[x] = img[y * stride + x];
    Img T0;
    T0.w = tw;
    T0.h = th;
    T0.p.resize((size_t)tw * th);
    Img W0 = T0;
    for (int y = 0; y < th; y++)
        for (int x = 0; x < tw; x++) {
            T0.row(y)[x] = tmpl[y * tstride + x];
            W0.row(y)[x] = weight ? weight[y * wstride + x] / 255.f : 1.f;
        }
    Img Ih = half(I);
    Ih.p.resize(Ih.p.size() + SHARP_NCC_PAD);
    const sharp::VecOps &V = sharp::vecops();
    const int nt = ic::resolve_threads(threads, 8);
    struct Hit {
        float score, cx, cy, s;
    };
    std::vector<Hit> hits;
    const int npk = std::max(3, k);
    for (int q = 0; q < nscales; q++) {
        float s = scales[q];
        if ((double)tw * s >= w || (double)th * s >= h) continue;     /* before the cast: s may be huge */
        int sw = std::max(4, (int)std::lround(tw * s)), sh = std::max(4, (int)std::lround(th * s));
        if (sw >= w || sh >= h) continue;
        Img Ts = resample(T0, sw, sh), Ws = resample(W0, sw, sh);
        Tpl tf = prepare(Ts, Ws);
        Img Th = half(Ts), Wh = half(Ws);
        Tpl tc = prepare(Th, Wh);
        if (tc.sw <= 0 || tf.sw <= 0) continue;
        /* coarse: top-left range from the centre range, clamped to the image in double (a huge centre or
         * radius must not overflow the int cast; a radius past the image is a whole-image search) */
        int x0 = floor_in((cx - rx - sw / 2.f) / 2, 0, Ih.w), x1 = ceil_in((cx + rx - sw / 2.f) / 2, -1, Ih.w - Th.w);
        int y0 = floor_in((cy - ry - sh / 2.f) / 2, 0, Ih.h), y1 = ceil_in((cy + ry - sh / 2.f) / 2, -1, Ih.h - Th.h);
        if (x1 < x0 || y1 < y0) continue;
        int gw = x1 - x0 + 1, gh = y1 - y0 + 1;
        std::vector<float> map((size_t)gw * gh);
        /* every map row on its own task: each row has one writer, so the map is the same for any thread count */
        ic::parallel_for(nt, gh, [&](int r, int) { ncc_row(V, Ih, tc, x0, y0 + r, gw, map.data() + (size_t)r * gw); });
        /* top peaks, non-maximum suppressed over half the coarse template */
        std::vector<Peak> pk;
        int sup = std::max(2, std::min(Th.w, Th.h) / 2);
        for (int n = 0; n < npk; n++) {
            size_t bi = std::max_element(map.begin(), map.end()) - map.begin();
            if (map[bi] <= -1.5f) break;
            int px = (int)(bi % gw), py = (int)(bi / gw);
            pk.push_back({map[bi], px + x0, py + y0});
            for (int yy = std::max(0, py - sup); yy <= std::min(gh - 1, py + sup); yy++)
                for (int xx = std::max(0, px - sup); xx <= std::min(gw - 1, px + sup); xx++)
                    map[(size_t)yy * gw + xx] = -2.f;
        }
        /* fine: every peak on its own task; its 6 x 6 offsets are scored row by row, then picked in the scalar
         * order (dy, dx; the first of equal scores wins) */
        std::vector<Hit> fine(pk.size());
        std::vector<char> ok(pk.size(), 0);
        ic::parallel_for(nt, (int)pk.size(), [&](int i, int) {
            const Peak &p = pk[(size_t)i];
            float fb = -2.f, sc[6];
            int fx = 0, fy = 0;
            for (int dy = -2; dy <= 3; dy++) {
                const int y = 2 * p.y + dy;
                if (y < 0 || y + sh > h) continue;
                int lo = -2, hi = 3;
                while (lo <= hi && 2 * p.x + lo < 0) lo++;
                while (hi >= lo && 2 * p.x + hi + sw > w) hi--;
                if (lo > hi) continue;
                ncc_row(V, I, tf, 2 * p.x + lo, y, hi - lo + 1, sc);
                for (int dx = lo; dx <= hi; dx++)
                    if (sc[dx - lo] > fb) {
                        fb = sc[dx - lo];
                        fx = 2 * p.x + dx;
                        fy = y;
                    }
            }
            if (fb > -1.5f) {
                fine[(size_t)i] = {fb, fx + sw / 2.f, fy + sh / 2.f, s};
                ok[(size_t)i] = 1;
            }
        });
        for (size_t i = 0; i < pk.size(); i++)
            if (ok[i]) hits.push_back(fine[i]);
    }
    if (hits.empty()) return SHARP_E_SMALL;
    std::sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) { return a.score > b.score; });
    /* separated peaks across scales: a hit within half the template of a better one is the same peak */
    int n = 0;
    const float dmin = 0.5f * std::min(tw, th);
    for (const Hit &h1 : hits) {
        bool near = false;
        for (int j = 0; j < n && !near; j++)
            near = std::hypot(h1.cx - peaks[4 * j], h1.cy - peaks[4 * j + 1]) < dmin * h1.s;
        if (near) continue;
        peaks[4 * n] = h1.cx;
        peaks[4 * n + 1] = h1.cy;
        peaks[4 * n + 2] = h1.s;
        peaks[4 * n + 3] = h1.score;
        if (++n == k) break;
    }
    return n;
}

} // namespace

/* the three images of a track call, checked: the grey search image, the grey template and the optional weight
 * (IC_GREY, IC_U8, as large as the template); the core wants top-down rows */
struct TrackViews {
    ic::ImageView<const uint8_t> img, tmpl, wgt;
    bool has_weight = false;
    TrackViews(const ic_image *im, const ic_image *tm, const ic_image *wg)
    {
        img = sharp::view_of<const uint8_t>(im, IC_GREY);
        tmpl = sharp::view_of<const uint8_t>(tm, IC_GREY);
        if (wg) {
            wgt = sharp::view_of<const uint8_t>(wg, IC_GREY);
            ic::require(wgt.width == tmpl.width && wgt.height == tmpl.height,
                        "the weight image must be as large as the template");
            has_weight = true;
        }
        ic::require(img.stride > 0 && tmpl.stride > 0 && (!has_weight || wgt.stride > 0),
                    "the strides of the tracker images must be positive");
    }
};

extern "C" SHARP_API ic_status sharp_track_peaks_mt(const ic_image *img, const ic_image *tmpl, const ic_image *weight,
                                                    float cx, float cy, float rx, float ry, const float *scales,
                                                    int32_t nscales, int32_t k, int32_t threads, float *peaks,
                                                    int32_t *n_out)
{
    if (n_out) *n_out = 0;
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && tmpl && peaks && n_out, "null argument");
        TrackViews t(img, tmpl, weight);
        const int n = search(t.img.data, t.img.width, t.img.height, t.img.stride, t.tmpl.data, t.tmpl.width,
                             t.tmpl.height, t.tmpl.stride, t.has_weight ? t.wgt.data : nullptr,
                             t.has_weight ? t.wgt.stride : 0, cx, cy, rx, ry, scales, nscales, k, threads, peaks);
        if (n < 0) return sharp::to_status(n);
        *n_out = n;
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_track_peaks(const ic_image *img, const ic_image *tmpl, const ic_image *weight,
                                                 float cx, float cy, float rx, float ry, const float *scales,
                                                 int32_t nscales, int32_t k, float *peaks, int32_t *n_out)
{ return sharp_track_peaks_mt(img, tmpl, weight, cx, cy, rx, ry, scales, nscales, k, 0, peaks, n_out); }

extern "C" SHARP_API ic_status sharp_track_match(const ic_image *img, const ic_image *tmpl, const ic_image *weight,
                                                 float cx, float cy, float rx, float ry, const float *scales,
                                                 int32_t nscales, float *out8)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && tmpl && out8, "null argument");
        TrackViews t(img, tmpl, weight);
        float pk[8];
        const int n = search(t.img.data, t.img.width, t.img.height, t.img.stride, t.tmpl.data, t.tmpl.width,
                             t.tmpl.height, t.tmpl.stride, t.has_weight ? t.wgt.data : nullptr,
                             t.has_weight ? t.wgt.stride : 0, cx, cy, rx, ry, scales, nscales, 2, 0, pk);
        if (n < 1) return sharp::to_status(n < 0 ? n : SHARP_E_SMALL);
        out8[0] = pk[0];
        out8[1] = pk[1];
        out8[2] = pk[2];
        out8[3] = pk[3];
        out8[4] = n > 1 ? pk[7] : -2.f;
        out8[5] = (float)n;
        out8[6] = 0;
        out8[7] = 0;
        return IC_OK;
    });
}
