/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Subject Measure kernels: the per-frame hot loops of Magpie's AF-box-mode subject stage (field/focus_abs.py
 * tile_values and outline_points, subject_cpu.pack_mask's cell grid) in C++; see include/sharp/submeasure.h.
 *
 * Every function reproduces the numpy reference operation for operation, so the results are bit-identical to it:
 *   - The Gaussian is the separable sum over the taps, added left to right from 0.0 in double precision, the edge
 *     replicated (a float32 image is promoted to double in the product k[i] * p, as numpy does).
 *   - The gradient is the float32 (tile values) or double (outline) central difference times 0.5, zero on the border.
 *   - np.quantile (float32, linear) and np.median (float32) are done by selection with the same interpolation
 *     arithmetic in single precision.
 *   - The libm functions (hypot, atan2, pow, sqrt) are those numpy calls for float64 and float32 scalar loops. The
 *     power of a scalar goes through a volatile exponent so the compiler cannot fold it into a product.
 * The work is cut to the part of the image that the result reads (the box, plus the Gaussian reach): every output
 * is an element-wise function of its neighbours, so the cut changes no value. No FMA (-ffp-contract=off). */
#include "sharp/submeasure.h"
#include "api_util.h"
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>


namespace {

const double PI = 3.14159265358979323846;

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* pow as libm computes it (an unfolded call: a constant exponent 2.0 must not become x * x) */
inline double libm_pow(double x, double y)
{
    volatile double yy = y;
    return std::pow(x, yy);
}

/* ------------------------------------------------------------------------------------------------ the window
 * focus_abs._window: the image cut to the box plus margin, the origin even (the 2 x 2 binning of the local range) */
struct Window {
    int ox, oy, hw, ww; /* origin in the image, size */
    int box[4];         /* the box in the cut */
};

Window make_window(int h, int w, const int *box, int margin)
{
    Window o;
    o.ox = std::max(0, box[0] - margin) & ~1;
    o.oy = std::max(0, box[1] - margin) & ~1;
    const int ex = std::min(w, box[2] + margin), ey = std::min(h, box[3] + margin);
    o.ww = ex - o.ox;
    o.hw = ey - o.oy;
    o.box[0] = box[0] - o.ox;
    o.box[1] = box[1] - o.oy;
    o.box[2] = box[2] - o.ox;
    o.box[3] = box[3] - o.oy;
    return o;
}

/* ------------------------------------------------------------------------------------------------ the Gaussian
 * Output rectangle [r0, r1) x [c0, c1) of the separable Gaussian of a source (an object with double at(row, col) for
 * 0 <= row < H, 0 <= col < W), the edge replicated. Each output is 0.0 + k[0] v[0] + k[1] v[1] + ... as numpy. */
#define SM_XB 32

template <class S>
void blur_rect(const S &src, int H, int W, int r0, int r1, int c0, int c1, const double *k, int r,
               std::vector<double> &dst)
{
    const int n = 2 * r + 1, bw = c1 - c0, bh = r1 - r0;
    const int t0 = clampi(r0 - r, 0, H - 1), t1 = clampi(r1 - 1 + r, 0, H - 1); /* source rows needed */
    std::vector<double> t((size_t)(t1 - t0 + 1) * bw), p((size_t)(bw + 2 * r));
    for (int y = t0; y <= t1; y++) {
        for (int i = 0; i < bw + 2 * r; i++) p[i] = src.at(y, clampi(c0 - r + i, 0, W - 1));
        double *o = &t[(size_t)(y - t0) * bw];
        int x = 0;
        for (; x + SM_XB <= bw; x += SM_XB) {
            double acc[SM_XB];
            for (int j = 0; j < SM_XB; j++) acc[j] = 0.0;
            for (int i = 0; i < n; i++) {
                const double ki = k[i];
                const double *q = &p[x + i];
                for (int j = 0; j < SM_XB; j++) acc[j] += ki * q[j];
            }
            std::memcpy(o + x, acc, sizeof acc);
        }
        for (; x < bw; x++) {
            double a = 0.0;
            for (int i = 0; i < n; i++) a += k[i] * p[x + i];
            o[x] = a;
        }
    }
    dst.assign((size_t)bh * bw, 0.0);
    std::vector<const double *> rows((size_t)n);
    for (int y = r0; y < r1; y++) {
        double *o = &dst[(size_t)(y - r0) * bw];
        for (int i = 0; i < n; i++) rows[i] = &t[(size_t)(clampi(y + i - r, 0, H - 1) - t0) * bw];
        int x = 0;
        for (; x + SM_XB <= bw; x += SM_XB) {
            double acc[SM_XB];
            for (int j = 0; j < SM_XB; j++) acc[j] = 0.0;
            for (int i = 0; i < n; i++) {
                const double ki = k[i];
                const double *q = rows[i] + x;
                for (int j = 0; j < SM_XB; j++) acc[j] += ki * q[j];
            }
            std::memcpy(o + x, acc, sizeof acc);
        }
        for (; x < bw; x++) {
            double a = 0.0;
            for (int i = 0; i < n; i++) a += k[i] * rows[i][x];
            o[x] = a;
        }
    }
}

/* a double plane that holds the rectangle [r0, r1) x [c0, c1) of an image; at() outside it sets the failure flag */
struct Plane {
    int r0 = 0, r1 = 0, c0 = 0, c1 = 0;
    std::vector<double> v;
    mutable bool oob = false;
    inline double at(int r, int c) const
    {
        if (r < r0 || r >= r1 || c < c0 || c >= c1) {
            oob = true;
            return 0.0;
        }
        return v[(size_t)(r - r0) * (c1 - c0) + (c - c0)];
    }
};

/* a float32 image as a source */
struct F32Src {
    const float *a;
    int W;
    inline double at(int r, int c) const { return (double)a[(size_t)r * W + c]; }
};

/* the central-difference gradient (focus_abs._grads) of a blurred plane at (r, c) of an H x W image: 0.5 (b[+1] -
 * b[-1]) inside, 0 on the border row / column */
inline double gradx(const Plane &b, int r, int c, int W)
{ return (c > 0 && c < W - 1) ? 0.5 * (b.at(r, c + 1) - b.at(r, c - 1)) : 0.0; }
inline double grady(const Plane &b, int r, int c, int H)
{ return (r > 0 && r < H - 1) ? 0.5 * (b.at(r + 1, c) - b.at(r - 1, c)) : 0.0; }

/* gradient planes of a blurred plane over the rectangle [r0, r1) x [c0, c1) */
void grad_planes(const Plane &b, int H, int W, int r0, int r1, int c0, int c1, Plane &gx, Plane &gy)
{
    gx.r0 = gy.r0 = r0;
    gx.r1 = gy.r1 = r1;
    gx.c0 = gy.c0 = c0;
    gx.c1 = gy.c1 = c1;
    gx.v.resize((size_t)(r1 - r0) * (c1 - c0));
    gy.v.resize(gx.v.size());
    size_t i = 0;
    for (int r = r0; r < r1; r++)
        for (int c = c0; c < c1; c++, i++) {
            gx.v[i] = gradx(b, r, c, W);
            gy.v[i] = grady(b, r, c, H);
        }
}

/* ------------------------------------------------------------------------------------------------ local range
 * sharp.local_range on a float32 image (2 x 2 binning, running max / min over kb samples per axis with edge
 * clamping, expansion back to full size, edge-padded): the max / min are exact, the binned sum is
 * 0.25 * (((a00 + a10) + a01) + a11) in float32. */
void run_f32(const float *a, int H, int W, int k, int axis, int mx, float *out)
{
    const int r = k / 2;
    if (axis == 1) {
        for (int y = 0; y < H; y++) {
            const float *s = a + (size_t)y * W;
            float *o = out + (size_t)y * W;
            for (int x = 0; x < W; x++) {
                const int lo = x - r, hi = x - r + k - 1;
                float v = s[clampi(lo, 0, W - 1)];
                for (int j = lo + 1; j <= hi; j++) {
                    const float q = s[clampi(j, 0, W - 1)];
                    v = mx ? (q > v ? q : v) : (q < v ? q : v);
                }
                o[x] = v;
            }
        }
    } else {
        for (int y = 0; y < H; y++) {
            float *o = out + (size_t)y * W;
            std::memcpy(o, a + (size_t)clampi(y - r, 0, H - 1) * W, sizeof(float) * W);
            for (int j = y - r + 1; j <= y - r + k - 1; j++) {
                const float *s = a + (size_t)clampi(j, 0, H - 1) * W;
                if (mx) {
                    for (int x = 0; x < W; x++) o[x] = s[x] > o[x] ? s[x] : o[x];
                } else {
                    for (int x = 0; x < W; x++) o[x] = s[x] < o[x] ? s[x] : o[x];
                }
            }
        }
    }
}

bool local_range(const float *y, int H, int W, int k, std::vector<float> &out)
{
    const int h = H / 2, w = W / 2;
    if (h <= 0 || w <= 0) return false;
    int kb = (k / 2) | 1;
    if (kb < 3) kb = 3;
    const size_t n = (size_t)h * w;
    std::vector<float> b(n), t(n), u(n);
    for (int i = 0; i < h; i++) {
        const float *r0 = y + (size_t)(2 * i) * W, *r1 = r0 + W;
        float *o = &b[(size_t)i * w];
        for (int j = 0; j < w; j++) {
            float s = r0[2 * j] + r1[2 * j];
            s = s + r0[2 * j + 1];
            s = s + r1[2 * j + 1];
            o[j] = 0.25f * s;
        }
    }
    run_f32(b.data(), h, w, kb, 0, 1, t.data());
    run_f32(t.data(), h, w, kb, 1, 1, u.data()); /* u = max */
    run_f32(b.data(), h, w, kb, 0, 0, t.data());
    run_f32(t.data(), h, w, kb, 1, 0, b.data()); /* b = min */
    for (size_t i = 0; i < n; i++) u[i] = u[i] - b[i];
    out.resize((size_t)H * W);
    for (int Y = 0; Y < H; Y++) {
        const float *s = &u[(size_t)(Y / 2 < h ? Y / 2 : h - 1) * w];
        float *o = &out[(size_t)Y * W];
        for (int X = 0; X < W; X++) o[X] = s[X / 2 < w ? X / 2 : w - 1];
    }
    return true;
}

/* ------------------------------------------------------------------------------------------------ quantile, median
 * np.quantile(v, q) of a float32 array, method linear, q a Python float: virtual index (n - 1) q, the neighbours
 * interpolated in float32 with the weight rounded to float32; np.median of a float32 array: the middle value, the
 * mean (a + b) / 2 in float32 of the two middle values when n is even. Both select, they do not sort. */
float quantile_f32(std::vector<float> &v, double q)
{
    const size_t n = v.size();
    const double vi = (double)(n - 1) * q;
    const size_t lo = (size_t)std::floor(vi);
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const float a = v[lo];
    float b = a;
    if (lo + 1 < n) { b = *std::min_element(v.begin() + lo + 1, v.end()); }
    const float t = (float)(vi - (double)lo); /* the weight, rounded to float32 as numpy casts it */
    const float d = b - a;
    float r = a + d * t;
    if (t >= 0.5f) r = b - d * (1.0f - t);
    return r;
}

float median_f32(std::vector<float> &v)
{
    const size_t n = v.size(), mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    const float hi = v[mid];
    if (n % 2) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + mid);
    return (lo + hi) / 2.0f;
}

/* a dense float32 copy of the window of y (the reference slices a view; the copy changes no value) */
void cut_window(const float *y, ptrdiff_t stride, const Window &win, std::vector<float> &out)
{
    out.resize((size_t)win.hw * win.ww);
    for (int r = 0; r < win.hw; r++)
        std::memcpy(&out[(size_t)r * win.ww], y + (ptrdiff_t)(r + win.oy) * stride + win.ox, sizeof(float) * win.ww);
}

bool box_ok(const int32_t *box, int h, int w)
{ return box && box[0] >= 0 && box[1] >= 0 && box[0] < box[2] && box[1] < box[3] && box[2] <= w && box[3] <= h; }

} // namespace

/* ================================================================================================ tile_values */

extern "C" SHARP_API ic_status sharp_sm_tile_values(const float *y, int32_t h, int32_t w, ptrdiff_t stride,
                                                    const int32_t box[4], const uint8_t *sel, ptrdiff_t sel_stride,
                                                    const double *k, int32_t r, int32_t tile, int32_t floor_,
                                                    int32_t min_edge_px, double coh, int32_t k_range, int32_t margin,
                                                    int32_t cap, int32_t *tx, int32_t *ty, double *val, int32_t *n)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(y && k && n && h >= 2 && w >= 2 && stride >= w && r >= 1 && tile >= 2 && margin >= 0 && cap >= 0 &&
                        box_ok(box, h, w) && (cap == 0 || (tx && ty && val)) && (!sel || sel_stride >= w),
                    "invalid argument");
        const Window win = make_window(h, w, box, margin);
        const int H = win.hw, W = win.ww;
        const int x0 = win.box[0], y0 = win.box[1], x1 = win.box[2], y1 = win.box[3];
        std::vector<float> yw;
        cut_window(y, stride, win, yw);
        /* gradients (float32), zero on the border */
        std::vector<float> gx((size_t)H * W, 0.0f), gy((size_t)H * W, 0.0f);
        for (int rr = 0; rr < H; rr++)
            for (int c = 1; c < W - 1; c++) {
                const float d = yw[(size_t)rr * W + c + 1] - yw[(size_t)rr * W + c - 1];
                gx[(size_t)rr * W + c] = 0.5f * d;
            }
        for (int rr = 1; rr < H - 1; rr++)
            for (int c = 0; c < W; c++) {
                const float d = yw[(size_t)(rr + 1) * W + c] - yw[(size_t)(rr - 1) * W + c];
                gy[(size_t)rr * W + c] = 0.5f * d;
            }
        /* the structure tensor over the box only (the tiles never leave it) */
        struct Prod {
            const float *a, *b;
            int W;
            inline double at(int rr, int c) const
            {
                const size_t i = (size_t)rr * W + c;
                const float p = a[i] * b[i]; /* float32 product, as gx * gx in numpy */
                return (double)p;
            }
        };
        std::vector<double> jxx, jyy, jxy;
        blur_rect(Prod{gx.data(), gx.data(), W}, H, W, y0, y1, x0, x1, k, r, jxx);
        blur_rect(Prod{gy.data(), gy.data(), W}, H, W, y0, y1, x0, x1, k, r, jyy);
        blur_rect(Prod{gx.data(), gy.data(), W}, H, W, y0, y1, x0, x1, k, r, jxy);
        std::vector<float> rng;
        if (!local_range(yw.data(), H, W, k_range, rng)) return IC_E_ARG;
        const int bw = x1 - x0;
        std::vector<float> m, sv, ratio;
        int count = 0;
        std::vector<int> cx, cy;
        std::vector<double> cv;
        const int ylim = std::max(y0 + 1, y1 - tile / 2), xlim = std::max(x0 + 1, x1 - tile / 2);
        for (int tyy = y0; tyy < ylim; tyy += tile) {
            const int ye = std::min(tyy + tile, y1);
            for (int txx = x0; txx < xlim; txx += tile) {
                const int xe = std::min(txx + tile, x1);
                m.clear();
                for (int rr = tyy; rr < ye; rr++)
                    for (int c = txx; c < xe; c++) {
                        const size_t bi = (size_t)(rr - y0) * bw + (c - x0);
                        const double a = jxx[bi], b = jyy[bi], cc = jxy[bi];
                        const double d = a - b, e = cc * cc;
                        const bool keep = std::sqrt(d * d + 4 * e) / (a + b + 1e-6) >= coh;
                        if (!keep || !(rng[(size_t)rr * W + c] >= (float)floor_)) continue;
                        if (sel && !sel[(ptrdiff_t)(rr + win.oy) * sel_stride + (c + win.ox)]) continue;
                        const size_t gi = (size_t)rr * W + c;
                        m.push_back(std::hypot(gx[gi], gy[gi]));
                    }
                if (m.size() < 400) continue;
                sv = m;
                const float q = quantile_f32(sv, 0.9);
                ratio.clear();
                for (int rr = tyy; rr < ye; rr++)
                    for (int c = txx; c < xe; c++) {
                        const size_t bi = (size_t)(rr - y0) * bw + (c - x0);
                        const double a = jxx[bi], b = jyy[bi], cc = jxy[bi];
                        const double d = a - b, e = cc * cc;
                        const bool keep = std::sqrt(d * d + 4 * e) / (a + b + 1e-6) >= coh;
                        const float rv = rng[(size_t)rr * W + c];
                        if (!keep || !(rv >= (float)floor_)) continue;
                        if (sel && !sel[(ptrdiff_t)(rr + win.oy) * sel_stride + (c + win.ox)]) continue;
                        const size_t gi = (size_t)rr * W + c;
                        const float mv = std::hypot(gx[gi], gy[gi]);
                        if (mv >= q) ratio.push_back(mv / rv);
                    }
                if ((int)ratio.size() >= min_edge_px) {
                    cx.push_back(txx + win.ox);
                    cy.push_back(tyy + win.oy);
                    cv.push_back((double)median_f32(ratio));
                    count++;
                }
            }
        }
        *n = count;
        if (count > cap) return IC_E_ARG;
        for (int i = 0; i < count; i++) {
            tx[i] = cx[i];
            ty[i] = cy[i];
            val[i] = cv[i];
        }
        return IC_OK;
    });
}

/* ================================================================================================ outline_points */

struct sharp_sm_points {
    std::vector<int64_t> ey, ex;
    std::vector<double> nx, ny, sb, w;
    std::vector<uint8_t> keep;
};

extern "C" SHARP_API ic_status sharp_sm_outline_points(const float *y, int32_t h, int32_t w, ptrdiff_t stride,
                                                       const int32_t box[4], double sn, const double *kf, int32_t rf,
                                                       const double *kc, int32_t rc, const double *kj, int32_t rj,
                                                       double sf, double sc, double amin, double rstep, int32_t min_n,
                                                       int32_t margin, sharp_sm_points **out, int64_t *n)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(y && kf && kc && kj && out && n && h >= 2 && w >= 2 && stride >= w && rf >= 1 && rc >= 1 &&
                        rj >= 1 && margin >= 0 && box_ok(box, h, w),
                    "invalid argument");
        *out = nullptr;
        *n = 0;
        if (!std::isfinite(sn)) return IC_OK;
        const Window win = make_window(h, w, box, margin);
        const int H = win.hw, W = win.ww;
        const int x0 = win.box[0], y0 = win.box[1], x1 = win.box[2], y1 = win.box[3];
        std::vector<float> yw;
        cut_window(y, stride, win, yw);
        const F32Src src{yw.data(), W};
        /* rectangles (clamped to the image) that each stage reads: the box grown by the reach of what follows */
        auto grow = [&](int g, int &a, int &b, int &c, int &d) {
            a = std::max(0, y0 - g);
            b = std::min(H, y1 + g);
            c = std::max(0, x0 - g);
            d = std::min(W, x1 + g);
        };
        /* the structure tensor: coarse gradient over the box +- rj, from the coarse blur over +- (rj + 1) */
        Plane Bc, cgx, cgy;
        grow(rj + 1, Bc.r0, Bc.r1, Bc.c0, Bc.c1);
        blur_rect(src, H, W, Bc.r0, Bc.r1, Bc.c0, Bc.c1, kc, rc, Bc.v);
        int gr0, gr1, gc0, gc1;
        grow(rj, gr0, gr1, gc0, gc1);
        grad_planes(Bc, H, W, gr0, gr1, gc0, gc1, cgx, cgy);
        struct Sq {
            const Plane *a, *b;
            inline double at(int r, int c) const { return a->at(r, c) * b->at(r, c); }
        };
        Plane jxx, jyy, jxy;
        for (Plane *J : {&jxx, &jyy, &jxy}) {
            J->r0 = y0;
            J->r1 = y1;
            J->c0 = x0;
            J->c1 = x1;
        }
        blur_rect(Sq{&cgx, &cgx}, H, W, y0, y1, x0, x1, kj, rj, jxx.v);
        blur_rect(Sq{&cgy, &cgy}, H, W, y0, y1, x0, x1, kj, rj, jyy.v);
        blur_rect(Sq{&cgx, &cgy}, H, W, y0, y1, x0, x1, kj, rj, jxy.v);
        /* the NMS: the coarse gradient magnitude over the box + 1 px (edge-replicated at the image border), computed on
         * demand (a negative entry is not yet computed; a magnitude is never negative), and only where the coherence
         * of the structure tensor passes, which is the cheaper test and what the reference ANDs with the NMS */
        const int bh = y1 - y0, bw = x1 - x0, ph = bh + 2, pw = bw + 2;
        std::vector<double> P((size_t)ph * pw, -1.0);
        auto mag = [&](int i, int j) -> double {
            double &m = P[(size_t)i * pw + j];
            if (m < 0) {
                const int rr = clampi(y0 - 1 + i, 0, H - 1), cc = clampi(x0 - 1 + j, 0, W - 1);
                m = std::hypot(cgx.at(rr, cc), cgy.at(rr, cc));
            }
            return m;
        };
        static const int DY[4] = {0, 1, 1, 1}, DX[4] = {1, 1, 0, -1};
        const double quarter_pi = PI / 4;
        std::vector<int> iy, ix;
        for (int i = 0; i < bh; i++)
            for (int j = 0; j < bw; j++) {
                const size_t bi = (size_t)i * bw + j;
                const double ta = jxx.v[bi], tb = jyy.v[bi], tc = jxy.v[bi];
                const double d = ta - tb, e = tc * tc;
                if (!(std::sqrt(d * d + 4 * e) / (ta + tb + 1e-9) >= 0.5)) continue;
                const int rr = y0 + i, cc = x0 + j;
                const double vv = std::nearbyint(std::atan2(cgy.at(rr, cc), cgx.at(rr, cc)) / quarter_pi);
                const int a = (((int)vv % 4) + 4) % 4;
                const int dy = DY[a], dx = DX[a];
                const double gc = mag(1 + i, 1 + j);
                if (gc >= mag(1 + i + dy, 1 + j + dx) && gc >= mag(1 + i - dy, 1 + j - dx)) {
                    iy.push_back(i);
                    ix.push_back(j);
                }
            }
        if ((int64_t)iy.size() < min_n) return IC_OK;
        /* fine gradient: the fine blur over the box +- 4, its gradient over the box +- 3 */
        Plane Bf, fgx, fgy;
        grow(4, Bf.r0, Bf.r1, Bf.c0, Bf.c1);
        blur_rect(src, H, W, Bf.r0, Bf.r1, Bf.c0, Bf.c1, kf, rf, Bf.v);
        grow(3, gr0, gr1, gc0, gc1);
        grad_planes(Bf, H, W, gr0, gr1, gc0, gc1, fgx, fgy);
        const size_t np = iy.size();
        auto pts = new sharp_sm_points;
        pts->ey.resize(np);
        pts->ex.resize(np);
        pts->nx.resize(np);
        pts->ny.resize(np);
        pts->sb.resize(np);
        pts->w.resize(np);
        pts->keep.resize(np);
        const double sf2 = libm_pow(sf, 2.0), sc2 = libm_pow(sc, 2.0);
        const double noise_term = 2 * libm_pow(sn, 2.0) / (4 * PI * libm_pow(sf, 4.0));
        const double amp = std::max(amin, 8 * sn);
        for (size_t p = 0; p < np; p++) {
            const int rr = y0 + iy[p], cc = x0 + ix[p];
            const double wgt = mag(1 + iy[p], 1 + ix[p]);
            const double nx = cgx.at(rr, cc) / (wgt + 1e-9), ny = cgy.at(rr, cc) / (wgt + 1e-9);
            double gfm = std::hypot(fgx.at(rr, cc), fgy.at(rr, cc));
            for (int t = -3; t <= 3; t++) {
                if (t == 0) continue;
                const int py = clampi((int)std::nearbyint((double)rr + (double)t * ny), 0, H - 1);
                const int px = clampi((int)std::nearbyint((double)cc + (double)t * nx), 0, W - 1);
                const double g = std::hypot(fgx.at(py, px), fgy.at(py, px));
                gfm = std::max(gfm, g);
            }
            const double gfc = std::sqrt(std::max(gfm * gfm - noise_term, 0.0));
            const double rt = std::max(gfc / (wgt + 1e-9), 1.0005);
            const double rr2 = rt * rt;
            const double sbv = std::sqrt(std::min(std::max((sc2 - rr2 * sf2) / (rr2 - 1), 0.25), 100.0));
            const bool kp = (wgt * std::sqrt(2 * PI * (sbv * sbv + sc2)) >= amp) && (rt <= rstep);
            pts->ey[p] = (int64_t)rr + win.oy;
            pts->ex[p] = (int64_t)cc + win.ox;
            pts->nx[p] = nx;
            pts->ny[p] = ny;
            pts->sb[p] = sbv;
            pts->w[p] = wgt;
            pts->keep[p] = kp ? 1 : 0;
        }
        if (Bc.oob || cgx.oob || cgy.oob || jxx.oob || jyy.oob || jxy.oob || Bf.oob || fgx.oob || fgy.oob) {
            delete pts;
            return IC_E_INTERNAL;
        }
        *out = pts;
        *n = (int64_t)np;
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_sm_points_take(sharp_sm_points *p, int64_t *ey, int64_t *ex, double *nx,
                                                    double *ny, double *sb, double *w, uint8_t *keep)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(p && ey && ex && nx && ny && sb && w && keep, "invalid argument");
        const size_t n = p->ey.size();
        std::memcpy(ey, p->ey.data(), n * sizeof(int64_t));
        std::memcpy(ex, p->ex.data(), n * sizeof(int64_t));
        std::memcpy(nx, p->nx.data(), n * sizeof(double));
        std::memcpy(ny, p->ny.data(), n * sizeof(double));
        std::memcpy(sb, p->sb.data(), n * sizeof(double));
        std::memcpy(w, p->w.data(), n * sizeof(double));
        std::memcpy(keep, p->keep.data(), n);
        delete p;
        return IC_OK;
    });
}

extern "C" SHARP_API void sharp_sm_points_free(sharp_sm_points *p) { delete p; }

/* ================================================================================================ mask cells */

extern "C" SHARP_API ic_status sharp_sm_mask_cells(const uint8_t *mask, int32_t h, int32_t w, int32_t gw, int32_t gh,
                                                   uint8_t *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(mask && out && h >= 1 && w >= 1 && gw >= 1 && gh >= 1 && gw <= w && gh <= h, "invalid argument");
        /* cell i starts at ceil(i n / g) (subject_cpu._cells); the last cell ends at n */
        auto start = [](int64_t i, int64_t n, int64_t g) { return (i * n + g - 1) / g; };
        std::vector<int32_t> col((size_t)gw + 1);
        for (int j = 0; j <= gw; j++) col[j] = j == gw ? w : (int32_t)start(j, w, gw);
        std::vector<int64_t> sum((size_t)gw);
        for (int i = 0; i < gh; i++) {
            const int ra = i == 0 ? 0 : (int)start(i, h, gh), rb = i == gh - 1 ? h : (int)start(i + 1, h, gh);
            std::fill(sum.begin(), sum.end(), 0);
            for (int r = ra; r < rb; r++) {
                const uint8_t *s = mask + (size_t)r * w;
                for (int j = 0; j < gw; j++) {
                    int64_t a = 0;
                    for (int c = col[j]; c < col[j + 1]; c++) a += s[c] != 0;
                    sum[j] += a;
                }
            }
            for (int j = 0; j < gw; j++) {
                const int64_t area = (int64_t)(rb - ra) * (col[j + 1] - col[j]);
                out[(size_t)i * gw + j] = (2 * sum[j] >= area) ? 1 : 0;
            }
        }
        return IC_OK;
    });
}
