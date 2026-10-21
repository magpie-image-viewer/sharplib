/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Green Detail: the noise-debiased in-band fine-detail power of the two green planes of a RAW Bayer window. The same
 * definitions and constants as Magpie's field/regdetail.py green_detail (the numpy reference); see
 * include/sharp/greendetail.h. Plain double loops (no FMA contraction, see CMakeLists.txt), the taps added in the
 * numpy order, so the reading agrees with the reference to double precision. */
#include "api_util.h"
#include "heat_internal.h"
#include "internal.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace sharp {
namespace {

const int SHIFT_N = 8; /* half-width of the Lanczos window of the half-px shift (field/aliasmap.py SHIFT_TAPS) */
const double HP_SIGMA = 1.0; /* plane px, the Gaussian of the high-pass */
const int HP_R = 3; /* ceil(3 sigma) */
const int TILE = 16; /* plane px, the tile of the clipping rule */
const double SAT = 0.9; /* a px above this share of (white - black) counts as clipped */
const int MIN_TILES = 4; /* tiles needed for a reading */
const int MIN_PLANE = 32; /* smallest plane side: the reflection of the shift needs more samples than its taps */
const int SIGNAL_R = 2; /* the local signal is the (2 r + 1)^2 box mean */
const int CLIP_R = 4; /* no clipped px within 4 plane px */
const double PI = 3.14159265358979323846;

/* plane offsets of R, G1, G2, B for a cfa code (as rawfeat.cpp) */
void plane_offsets(int cfa, int r[4], int c[4])
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r[0] = rr;
    c[0] = rc;
    r[1] = rr;
    c[1] = 1 - rc;
    r[2] = 1 - rr;
    c[2] = rc;
    r[3] = 1 - rr;
    c[3] = 1 - rc;
}

double sinc(double x)
{
    const double y = PI * x;
    return y == 0.0 ? 1.0 : std::sin(y) / y;
}

/* index of i reflected into [0, n) without repeating the edge sample (numpy pad mode 'reflect') */
inline int reflect(int i, int n)
{
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    return i;
}

/* taps h[k], k = 0 .. 2 SHIFT_N - 1, of m = k - SHIFT_N + 1 (m = -7 .. 8) for a sample at index i + s; sum 1 */
struct ShiftTaps {
    double h[2 * SHIFT_N];
    explicit ShiftTaps(double s)
    {
        double t = 0.0;
        for (int k = 0; k < 2 * SHIFT_N; k++) {
            const double x = s - (double)(k - SHIFT_N + 1);
            h[k] = sinc(x) * sinc(x / (double)SHIFT_N);
        }
        for (int k = 0; k < 2 * SHIFT_N; k++)
            t += h[k]; /* np.sum is pairwise; the taps are few, the difference ~1e-16 */
        for (int k = 0; k < 2 * SHIFT_N; k++) h[k] /= t;
    }
};

/* per-thread scratch buffers to eliminate heap allocations in green_detail */
struct GreenScratch {
    std::vector<double> G1, G2, t1, t2, pad, S, blur, tmp, half_s, box;
    std::vector<uint8_t> ok, sat, rows;
    std::vector<double> te, tv, tn;

    void ensure(size_t N, size_t W, int nt, size_t ntiles)
    {
        if (G1.size() < N) {
            G1.resize(N);
            G2.resize(N);
            t1.resize(N);
            t2.resize(N);
            S.resize(N);
            blur.resize(N);
            tmp.resize(N);
            half_s.resize(N);
            box.resize(N);
            ok.resize(N);
            sat.resize(N);
            rows.resize(N);
        }
        if (pad.size() < W + (size_t)nt) pad.resize(W + (size_t)nt);
        if (te.size() < ntiles) {
            te.resize(ntiles);
            tv.resize(ntiles);
            tn.resize(ntiles);
        }
    }
};
thread_local GreenScratch t_gs;

/* out[i, j] = sum_k taps[k] x[reflect(i + k - left), j], the taps added in order of k (rows) */
void filter_rows(const double *x, int H, int W, const double *taps, int nt, int left, double *out)
{
    std::memset(out, 0, sizeof(double) * (size_t)H * W);
    for (int k = 0; k < nt; k++) {
        const double c = taps[k];
        for (int i = 0; i < H; i++) {
            const double *__restrict src = &x[(size_t)reflect(i + k - left, H) * W];
            double *__restrict dst = &out[(size_t)i * W];
            for (int j = 0; j < W; j++) dst[j] += c * src[j];
        }
    }
}

/* out[i, j] = sum_k taps[k] x[i, reflect(j + k - left)], the taps added in order of k (columns): each row is copied
 * with its reflected border so the tap loop runs on contiguous memory */
void filter_cols(const double *x, int H, int W, const double *taps, int nt, int left, double *out, double *pad)
{
    std::memset(out, 0, sizeof(double) * (size_t)H * W);
    for (int i = 0; i < H; i++) {
        const double *src = &x[(size_t)i * W];
        for (int q = 0; q < W + nt - 1; q++) pad[(size_t)q] = src[reflect(q - left, W)];
        double *__restrict dst = &out[(size_t)i * W];
        for (int k = 0; k < nt; k++) {
            const double c = taps[k];
            for (int j = 0; j < W; j++) dst[j] += c * pad[(size_t)(j + k)];
        }
    }
}

/* mark[i, j] = 1 when no clipped px lies within CLIP_R of (i, j); the window is cut at the borders: a reflected px
 * is never farther from the centre than an in-window one, so this equals the reflect-padded box mean being 0 */
void clean_mask(const uint8_t *sat, int H, int W, uint8_t *ok, uint8_t *rows)
{
    std::memset(rows, 0, (size_t)H * W);
    std::memset(ok, 1, (size_t)H * W);
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            uint8_t any = 0;
            const int lo = j - CLIP_R < 0 ? 0 : j - CLIP_R, hi = j + CLIP_R >= W ? W - 1 : j + CLIP_R;
            for (int q = lo; q <= hi; q++) any |= sat[(size_t)i * W + q];
            rows[(size_t)i * W + j] = any;
        }
    for (int i = 0; i < H; i++) {
        const int lo = i - CLIP_R < 0 ? 0 : i - CLIP_R, hi = i + CLIP_R >= H ? H - 1 : i + CLIP_R;
        for (int j = 0; j < W; j++) {
            uint8_t any = 0;
            for (int q = lo; q <= hi; q++) any |= rows[(size_t)q * W + j];
            ok[(size_t)i * W + j] = any ? 0 : 1;
        }
    }
}

} // namespace
} // namespace sharp

using namespace sharp;

ic_status sharp::green_detail_traced(const ic_image *win_img, int32_t cfa, const double black[4], double a, double b,
                                     double white, int32_t margin, sharp_raw_green_detail *out, GreenTrace *trace)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && black && cfa >= 0 && cfa <= 3 && std::isfinite(black[0]) &&
                        std::isfinite(black[1]) && std::isfinite(black[2]) && std::isfinite(black[3]) &&
                        !std::isnan(white) && margin >= 0,
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const auto t0 = std::chrono::steady_clock::now();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        sharp_raw_green_detail o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_GREENDETAIL_VERSION;
        o.state = SHARP_GD_NO_MODEL;
        o.gd_z = o.e_s = o.var_hp = nan;
        const int H = (wv.height & ~1) / 2 - 1, W = (wv.width & ~1) / 2 - 1;
        if (H < MIN_PLANE || W < MIN_PLANE) {
            *out = o;
            return to_status(SHARP_E_SMALL);
        }
        ic::require((int64_t)margin * 2 < H && (int64_t)margin * 2 < W, "invalid argument");
        auto finish = [&]() {
            o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            *out = o;
            return IC_OK;
        };
        if (!(std::isfinite(a) && std::isfinite(b)) || a < 0 || a * 1000 + b <= 0) return finish();

        int pr[4], pc[4];
        plane_offsets(cfa, pr, pc);
        if (trace) {
            trace->pr1 = pr[1];
            trace->pc1 = pc[1];
            trace->margin = margin;
        }
        const size_t N = (size_t)H * W;
        const int Hi = H - 2 * margin, Wi = W - 2 * margin;
        const int ny = Hi / TILE, nx = Wi / TILE;
        const size_t ntiles = (size_t)ny * nx;
        t_gs.ensure(N, (size_t)W, 2 * SHIFT_N, ntiles);

        double *const G1 = t_gs.G1.data();
        double *const G2 = t_gs.G2.data();
        for (int i = 0; i < H; i++) {
            const uint16_t *r1 = wv.data + (ptrdiff_t)(2 * i + pr[1]) * wv.stride + pc[1];
            const uint16_t *r2 = wv.data + (ptrdiff_t)(2 * i + pr[2]) * wv.stride + pc[2];
            for (int j = 0; j < W; j++) {
                G1[(size_t)i * W + j] = (double)r1[2 * (ptrdiff_t)j] - black[1];
                G2[(size_t)i * W + j] = (double)r2[2 * (ptrdiff_t)j] - black[2];
            }
        }
        /* G1 sample (i, j) sits at G2 index (i - off_r, j - off_c); off = ((pr2 - pr1) / 2, (pc2 - pc1) / 2) */
        const double off_r = (pr[2] - pr[1]) / 2.0, off_c = (pc[2] - pc[1]) / 2.0;
        double *const t1 = t_gs.t1.data();
        double *const t2 = t_gs.t2.data();
        double *const pad = t_gs.pad.data();
        const ShiftTaps tr(-off_r), tc(-off_c);
        filter_rows(G2, H, W, tr.h, 2 * SHIFT_N, SHIFT_N - 1, t1);
        filter_cols(t1, H, W, tc.h, 2 * SHIFT_N, SHIFT_N - 1, t2, pad); /* t2: G2 on the G1 positions */
        double *const S = t_gs.S.data();
        for (size_t k = 0; k < N; k++) S[k] = G1[k] + t2[k];

        double g[2 * HP_R + 1], gsum = 0.0;
        for (int k = 0; k < 2 * HP_R + 1; k++) {
            const double q = (double)(k - HP_R) / HP_SIGMA;
            g[k] = std::exp(-0.5 * (q * q));
            gsum += g[k];
        }
        double g2sum = 0.0;
        for (int k = 0; k < 2 * HP_R + 1; k++) {
            g[k] /= gsum;
            g2sum += g[k] * g[k];
        }
        const double g_hp = 1.0 - 2.0 * (g[HP_R] * g[HP_R]) + g2sum * g2sum; /* white noise gain of the high-pass */
        const ShiftTaps half(0.5);
        double hs2 = 0.0;
        for (int k = 0; k < 2 * SHIFT_N; k++) hs2 += half.h[k] * half.h[k];
        const double gs = hs2 * hs2; /* variance gain of the 2-D half-px shift */
        const double gain = (1.0 + gs) * g_hp;

        double *const blur = t_gs.blur.data();
        double *const tmp = t_gs.tmp.data();
        filter_rows(S, H, W, g, 2 * HP_R + 1, HP_R, tmp);
        filter_cols(tmp, H, W, g, 2 * HP_R + 1, HP_R, blur, pad);
        double *const half_s = t_gs.half_s.data();
        double *const box = t_gs.box.data();
        for (size_t k = 0; k < N; k++) half_s[k] = S[k] / 2;
        const double ones[2 * SIGNAL_R + 1] = {1.0, 1.0, 1.0, 1.0, 1.0};
        filter_rows(half_s, H, W, ones, 2 * SIGNAL_R + 1, SIGNAL_R, tmp);
        filter_cols(tmp, H, W, ones, 2 * SIGNAL_R + 1, SIGNAL_R, box, pad);
        const double nbox = (double)((2 * SIGNAL_R + 1) * (2 * SIGNAL_R + 1));

        uint8_t *const ok = t_gs.ok.data();
        std::memset(ok, 1, N);
        if (white > 0) {
            const double thr = SAT * (white - std::fmax(std::fmax(black[0], black[1]), std::fmax(black[2], black[3])));
            uint8_t *const sat = t_gs.sat.data();
            for (size_t k = 0; k < N; k++) sat[k] = (G1[k] > thr || G2[k] > thr) ? 1 : 0;
            clean_mask(sat, H, W, ok, t_gs.rows.data());
        }

        o.tiles_total = ny * nx;
        double *const te = t_gs.te.data();
        double *const tv = t_gs.tv.data();
        double *const tn = t_gs.tn.data();
        std::memset(te, 0, sizeof(double) * ntiles);
        std::memset(tv, 0, sizeof(double) * ntiles);
        std::memset(tn, 0, sizeof(double) * ntiles);
        for (int i = 0; i < ny * TILE; i++)
            for (int j = 0; j < nx * TILE; j++) {
                const size_t k = (size_t)(i + margin) * W + (j + margin);
                if (!ok[k]) continue;
                double m = box[k] / nbox;
                if (m < 0.0) m = 0.0;
                const double v = (a * m + b) * gain;
                const double hp = S[k] - blur[k];
                const size_t t = (size_t)(i / TILE) * nx + (j / TILE);
                te[t] += hp * hp - v;
                tv[t] += v;
                tn[t] += 1.0;
            }
        if (trace) {
            trace->ny = ny;
            trace->nx = nx;
            trace->e.assign(te, te + ntiles);
            trace->var.assign(tv, tv + ntiles);
            trace->n.assign(tn, tn + ntiles);
        }
        int kept = 0;
        double n_ok = 0.0, e_sum = 0.0, v_sum = 0.0;
        for (size_t t = 0; t < ntiles; t++) {
            if (!(tn[t] > 0.5 * TILE * TILE)) continue; /* a tile counts when more than half of it is clean */
            kept++;
            n_ok += tn[t];
            e_sum += te[t];
            v_sum += tv[t];
        }
        if (kept < MIN_TILES) {
            o.state = SHARP_GD_FEW_TILES;
            o.tiles = kept;
            return finish();
        }
        o.state = SHARP_GD_OK;
        o.tiles = kept;
        o.e_s = e_sum / n_ok;
        o.var_hp = v_sum / n_ok;
        o.gd_z = o.e_s / o.var_hp;
        o.ok_share = n_ok / ((double)o.tiles_total * TILE * TILE);
        return finish();
    });
}

extern "C" SHARP_API ic_status sharp_raw_mosaic_green_detail(const ic_image *win_img, int32_t cfa,
                                                             const double black[4], double a, double b, double white,
                                                             int32_t margin, sharp_raw_green_detail *out)
{ return sharp::green_detail_traced(win_img, cfa, black, a, b, white, margin, out, nullptr); }
