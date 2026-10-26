/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The Blur Meter (sharp_blur_region): the motion blur of a grey region as a length, a direction and the per-tile values
 * the page's Motion overlay draws. A port of magpie's field/blurmeter.py rate_region; the constants arrive in the
 * parameter struct, so the Python module stays the one place that owns them. The numpy code sums in float32; this code
 * sums rows in float and rows in double, so values differ in the last digits, not in the decisions. */
#include "api_util.h"
#include "sharp/measure.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr int NS = 4; /* directions: (1,0) (1,1) (0,1) (-1,1) */
constexpr int STEP[NS][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}};

/* a 2-D float plane */
struct Plane {
    int h = 0, w = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int h_, int w_) : h(h_), w(w_), v((size_t)h_ * w_, 0.f) {}
    float *row(int y) { return v.data() + (size_t)y * w; }
    const float *row(int y) const { return v.data() + (size_t)y * w; }
};

/* 2x2 box mean, an odd edge dropped; the add order of numpy's _bin2 */
Plane bin2(const Plane &a)
{
    Plane o(a.h / 2, a.w / 2);
    for (int y = 0; y < o.h; y++) {
        const float *r0 = a.row(2 * y), *r1 = a.row(2 * y + 1);
        float *q = o.row(y);
        for (int x = 0; x < o.w; x++) q[x] = 0.25f * (((r0[2 * x] + r1[2 * x]) + r0[2 * x + 1]) + r1[2 * x + 1]);
    }
    return o;
}

/* square dilation by r px of a 0/1 plane */
Plane dilate(const Plane &m, int r)
{
    if (r <= 0) return m;
    const int h = m.h, w = m.w;
    std::vector<int> a((size_t)h * w);
    std::vector<int> c(w + 1);
    for (int y = 0; y < h; y++) { /* horizontal: window count of set pixels */
        c[0] = 0;
        for (int x = 0; x < w; x++) c[x + 1] = c[x] + (m.row(y)[x] > 0.f ? 1 : 0);
        for (int x = 0; x < w; x++) a[(size_t)y * w + x] = c[std::min(w, x + r + 1)] - c[std::max(0, x - r)];
    }
    Plane o(h, w);
    std::vector<int> d(h + 1);
    for (int x = 0; x < w; x++) { /* vertical */
        d[0] = 0;
        for (int y = 0; y < h; y++) d[y + 1] = d[y] + a[(size_t)y * w + x];
        for (int y = 0; y < h; y++) o.row(y)[x] = d[std::min(h, y + r + 1)] - d[std::max(0, y - r)] > 0 ? 1.f : 0.f;
    }
    return o;
}

/* linear-interpolated quantile q of v (numpy's default method); v is reordered */
double quantile(std::vector<float> &v, double q)
{
    const size_t n = v.size();
    const double vi = (double)(n - 1) * q;
    const size_t p = (size_t)std::floor(vi);
    const size_t nx = std::min(p + 1, n - 1);
    std::nth_element(v.begin(), v.begin() + p, v.end());
    const double a = v[p];
    if (nx == p) return a;
    const double b = *std::min_element(v.begin() + p + 1, v.end());
    return a + (b - a) * (vi - (double)p);
}

/* mean of the squared increments S(x + o) - S(x) weighted by W at x, over the pixels whose both ends lie in the t x t
 * tile; 0 when no pixel pair exists */
double incr_mean(const float *S, const float *W, int t, int ox, int oy)
{
    const int xa = std::max(0, -ox), xb = t - std::max(0, ox);
    const int ya = std::max(0, -oy), yb = t - std::max(0, oy);
    if (xb <= xa || yb <= ya) return 0.0;
    double num = 0, den = 0;
    for (int y = ya; y < yb; y++) {
        const float *a = S + (size_t)(y + oy) * t + xa + ox, *b = S + (size_t)y * t + xa, *m = W + (size_t)y * t + xa;
        float rn = 0.f, rd = 0.f;
        for (int x = 0; x < xb - xa; x++) {
            const float d = a[x] - b[x];
            rn += d * d * m[x];
            rd += m[x];
        }
        num += rn;
        den += rd;
    }
    return num / std::max(den, 1e-6);
}

/* lag of the first downward crossing of the slope `slope_x` by the log-log slope of d(lag): see blurmeter._crossover */
double crossover(const double *d_all, const double *lags_all, int n_all, int lo, double slope_x)
{
    const double base = lags_all[0];
    bool all_flat = true;
    for (int i = lo; i < n_all; i++)
        if (d_all[i] > 1e-3) {
            all_flat = false;
            break;
        }
    if (all_flat) return base;
    const int n = n_all - lo;
    if (n < 3) return lags_all[lo];
    std::vector<double> ld(n), ll(n), s(n - 1);
    for (int i = 0; i < n; i++) {
        ld[i] = std::log(std::max(d_all[lo + i], 1e-3));
        ll[i] = std::log(lags_all[lo + i]);
    }
    for (int i = 0; i + 1 < n; i++) s[i] = (ld[i + 1] - ld[i]) / (ll[i + 1] - ll[i]);
    if (s[0] < slope_x) return lags_all[lo];
    int k = -1;
    for (int i = 0; i + 1 < n; i++)
        if (s[i] < slope_x) {
            k = i;
            break;
        }
    if (k < 0) return lags_all[n_all - 1];
    const double m0 = 0.5 * (ll[k - 1] + ll[k]), m1 = 0.5 * (ll[k] + ll[k + 1]); /* logs of the geometric mid-lags */
    const double f = (s[k - 1] - slope_x) / std::max(s[k - 1] - s[k], 1e-6);
    return std::exp(m0 + f * (m1 - m0));
}

struct Tile {
    int ty, tx;
    float ne;
};

} // namespace

SHARP_API ic_status sharp_blur_region(const ic_image *g, const ic_image *mask, double min_frac,
                                      const sharp_blur_params *P, sharp_blur_result *R)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(g && P && R, "invalid argument");
        ic::require(g->pixel == IC_U8 || g->pixel == IC_F32, "blur needs a u8 or f32 grey region");
        ic::require(!mask || mask->pixel == IC_U8, "the mask is a u8 grey image");
        ic::require(P->n_ks >= 1 && P->n_ks <= SHARP_BLUR_MAX_KS, "bad lag list");
        const double nan = std::nan("");
        std::memset(R, 0, sizeof *R);
        R->blur_px = R->blur_dir = R->blur_la = R->blur_lc = nan;
        R->median = -1;
        const int gh = g->height, gw = g->width;
        if (gh < 1 || gw < 1) return IC_E_SMALL;
        if (mask) ic::require(mask->width == gw && mask->height == gh, "mask size differs");

        /* the working scale: longest side at most work_max, 4 at most */
        int s = 1;
        while (std::max(gw, gh) / (double)s > P->work_max && s < 4) s *= 2;
        Plane y0(gh, gw), m0(gh, gw);
        for (int r = 0; r < gh; r++) {
            float *q = y0.row(r);
            if (g->pixel == IC_U8) {
                const uint8_t *p = (const uint8_t *)g->data + (ptrdiff_t)r * g->stride;
                for (int c = 0; c < gw; c++) q[c] = p[c];
            } else {
                std::memcpy(q, (const float *)g->data + (ptrdiff_t)r * g->stride, sizeof(float) * gw);
            }
            if (mask) {
                const uint8_t *p = (const uint8_t *)mask->data + (ptrdiff_t)r * mask->stride;
                float *mq = m0.row(r);
                for (int c = 0; c < gw; c++) mq[c] = p[c] ? 1.f : 0.f;
            }
        }
        Plane Y = std::move(y0), M = std::move(m0);
        for (int k = s; k > 1; k /= 2) {
            Y = bin2(Y);
            if (mask) M = bin2(M);
        }
        const int H = Y.h, W = Y.w;
        R->scale = s;
        const bool has_mask = mask != nullptr;
        bool any_mask = false;
        if (has_mask)
            for (size_t i = 0; i < M.v.size(); i++)
                if (M.v[i] > 0.5f) {
                    any_mask = true;
                    break;
                }

        const int t = (int)std::min<double>(P->tile_max, std::max<double>(P->tile_min, std::min(W, H) / 3)) / 8 * 8;
        R->tile = t * s;
        std::vector<int> ks;
        for (int i = 0; i < P->n_ks; i++)
            if (P->ks[i] <= std::max(P->lag_full, t / 3)) ks.push_back(P->ks[i]);
        const int nk = (int)ks.size();
        const int i4 = (int)(std::find(ks.begin(), ks.end(), 4) - ks.begin());
        const int edge_min = std::max(P->edge_min_floor, (int)std::nearbyint(P->edge_min * ((double)t / P->tile_max) *
                                                                             ((double)t / P->tile_max)));
        const int ny = H / t, nx = W / t;
        if (ny < 1 || nx < 1 || i4 >= nk) return IC_OK;

        /* the region: the mask dilated by pad (the whole crop without a mask) */
        Plane reg;
        if (any_mask) {
            Plane mb(H, W);
            for (size_t i = 0; i < M.v.size(); i++) mb.v[i] = M.v[i] > 0.5f ? 1.f : 0.f;
            reg = dilate(mb, P->pad);
        } else {
            reg = Plane(H, W);
            std::fill(reg.v.begin(), reg.v.end(), 1.f);
        }
        /* the tile grid is centred on the crop */
        const int oy0 = (H - ny * t) / 2, ox0 = (W - nx * t) / 2;
        const int hh = ny * t, ww = nx * t;
        Plane y(hh, ww), w(hh, ww);
        for (int r = 0; r < hh; r++) {
            std::memcpy(y.row(r), Y.row(r + oy0) + ox0, sizeof(float) * ww);
            std::memcpy(w.row(r), reg.row(r + oy0) + ox0, sizeof(float) * ww);
        }
        /* strong-edge pixels per tile, on the 2x-binned crop */
        const Plane yb = bin2(y), wbn = bin2(w);
        const int bh = yb.h, bw = yb.w, tb = t / 2;
        std::vector<float> ne((size_t)ny * nx, 0.f);
        const float g2 = (float)(P->gate_g * P->gate_g);
        for (int r = 0; r < bh; r++)
            for (int c = 0; c < bw; c++) {
                float gx = 0.f, gy = 0.f;
                if (c >= 1 && c < bw - 1) gx = 0.5f * (yb.row(r)[c + 1] - yb.row(r)[c - 1]);
                if (r >= 1 && r < bh - 1) gy = 0.5f * (yb.row(r + 1)[c] - yb.row(r - 1)[c]);
                if (gx * gx + gy * gy >= g2 && wbn.row(r)[c] > 0.5f) ne[(size_t)(r / tb) * nx + c / tb] += 1.f;
            }
        std::vector<Tile> cand;
        for (int a = 0; a < ny; a++)
            for (int b = 0; b < nx; b++) {
                double wt = 0;
                for (int r = 0; r < t; r++) {
                    const float *p = w.row(a * t + r) + b * t;
                    float rs = 0.f;
                    for (int c = 0; c < t; c++) rs += p[c];
                    wt += rs;
                }
                const float nn = ne[(size_t)a * nx + b];
                if (wt >= min_frac * t * t && nn >= edge_min) cand.push_back({a, b, nn});
            }
        R->grid = ny * nx;
        R->ox0 = ox0;
        R->oy0 = oy0;
        if (cand.empty()) {
            R->edge_poor = ny * nx;
            return IC_OK;
        }
        const int max_tiles = std::min(P->max_tiles, SHARP_BLUR_MAX_TILES);
        std::vector<Tile> capped;
        if ((int)cand.size() > max_tiles) {
            std::stable_sort(cand.begin(), cand.end(), [](const Tile &a, const Tile &b) { return a.ne > b.ne; });
            capped.assign(cand.begin() + max_tiles, cand.end());
            cand.resize(max_tiles);
        }
        const int n = (int)cand.size();
        R->n_cand = n;
        R->n_capped = (int32_t)capped.size();
        for (int i = 0; i < std::min((int)capped.size(), SHARP_BLUR_MAX_CAPPED); i++) {
            R->capped[i][0] = capped[i].ty;
            R->capped[i][1] = capped[i].tx;
        }
        R->edge_poor = ny * nx - n - (int)capped.size();

        std::vector<double> dist((size_t)NS * nk);
        for (int a = 0; a < NS; a++)
            for (int l = 0; l < nk; l++)
                dist[(size_t)a * nk + l] = ks[l] * std::hypot((double)STEP[a][0], (double)STEP[a][1]);

        const size_t tt = (size_t)t * t, bb = (size_t)tb * tb;
        std::vector<float> S(tt), Wt(tt), Sb(bb), Wb(bb), buf;
        std::vector<double> Draw((size_t)NS * nk), D((size_t)NS * nk);
        std::vector<double> La, Lc, Us;
        std::vector<int> kept;
        for (int i = 0; i < n; i++) {
            sharp_blur_tile *ct = &R->cand[i];
            ct->ty = cand[i].ty;
            ct->tx = cand[i].tx;
            for (int r = 0; r < t; r++) {
                std::memcpy(&S[(size_t)r * t], y.row(cand[i].ty * t + r) + cand[i].tx * t, sizeof(float) * t);
                std::memcpy(&Wt[(size_t)r * t], w.row(cand[i].ty * t + r) + cand[i].tx * t, sizeof(float) * t);
            }
            /* noise floor of the lag-1 increment variance: lower quartile of the squared x-differences inside the region,
             * over the Gaussian value of that quartile */
            buf.clear();
            for (int r = 0; r < t; r++)
                for (int c = 0; c + 1 < t; c++)
                    if (Wt[(size_t)r * t + c] > 0.f) {
                        const float d = S[(size_t)r * t + c + 1] - S[(size_t)r * t + c];
                        buf.push_back(d * d);
                    }
            const double nz = buf.empty() ? 0.0 : quantile(buf, 0.25) / 0.1015;
            for (int r = 0; r < tb; r++)
                for (int c = 0; c < tb; c++) {
                    const size_t o = (size_t)(2 * r) * t + 2 * c;
                    Sb[(size_t)r * tb + c] = 0.25f * (((S[o] + S[o + t]) + S[o + 1]) + S[o + t + 1]);
                    Wb[(size_t)r * tb + c] =
                        0.25f * (((Wt[o] + Wt[o + t]) + Wt[o + 1]) + Wt[o + t + 1]) > 0.5f ? 1.f : 0.f;
                }
            for (int a = 0; a < NS; a++)
                for (int l = 0; l < nk; l++) {
                    const int k = ks[l], sx = STEP[a][0] * k, sy = STEP[a][1] * k;
                    double v;
                    if (k <= P->lag_full) v = incr_mean(S.data(), Wt.data(), t, sx, sy);
                    else v = incr_mean(Sb.data(), Wb.data(), tb, (int)std::floor(sx / 2.0), (int)std::floor(sy / 2.0));
                    Draw[(size_t)a * nk + l] = v;
                    D[(size_t)a * nk + l] = std::max(v - nz, 0.0);
                }
            double dmax4 = 0;
            for (int a = 0; a < NS; a++) dmax4 = std::max(dmax4, D[(size_t)a * nk + i4]);
            if (dmax4 < P->d_min) {
                ct->status = SHARP_BLUR_FLAT;
                continue;
            }
            int lo[NS];
            bool any_quad = false;
            for (int a = 0; a < NS; a++) {
                lo[a] = 0;
                for (int l = 0; l < nk; l++)
                    if (Draw[(size_t)a * nk + l] >= P->noise_k * nz) {
                        lo[a] = l;
                        break;
                    }
                for (int l = lo[a]; l + 1 < nk; l++) {
                    const double d0 = std::max(D[(size_t)a * nk + l], 1e-3),
                                 d1 = std::max(D[(size_t)a * nk + l + 1], 1e-3);
                    const double sl =
                        std::log(d1 / d0) / std::log(dist[(size_t)a * nk + l + 1] / dist[(size_t)a * nk + l]);
                    if (sl >= P->slope_x) any_quad = true;
                }
            }
            double c[NS], c2[NS];
            for (int a = 0; a < NS; a++) {
                c[a] = crossover(&D[(size_t)a * nk], &dist[(size_t)a * nk], nk, lo[a], P->slope_x);
                c2[a] = c[a] * c[a];
            }
            /* the ellipse c^2 = m + b cos 2 theta + c sin 2 theta over the four orthogonal directions: closed form */
            const double m = 0.25 * (c2[0] + c2[1] + c2[2] + c2[3]);
            const double bb_ = 0.5 * (c2[0] - c2[2]), cc = 0.5 * (c2[1] - c2[3]);
            const double Rr = std::hypot(bb_, cc);
            double u = std::fmod(0.5 * std::atan2(cc, bb_) * 180.0 / PI, 180.0);
            if (u < 0) u += 180.0;
            const double res = std::fabs(c2[0] + c2[2] - c2[1] - c2[3]) / std::max(c2[0] + c2[1] + c2[2] + c2[3], 1e-6);
            const double la = std::sqrt(std::max(m + Rr, 0.0)), lc = std::sqrt(std::max(m - Rr, 0.0));
            if (res > P->fit_tol) {
                ct->status = SHARP_BLUR_MISFIT;
                continue;
            }
            if (lc <= 1.05 && la <= 2.2) {
                ct->status = SHARP_BLUR_LINE;
                continue;
            }
            /* structure tensor coherence of the tile's central gradients */
            double jxx = 0, jyy = 0, jxy = 0;
            for (int r = 1; r < t - 1; r++)
                for (int cx = 1; cx < t - 1; cx++) {
                    const double gx = 0.5f * (S[(size_t)r * t + cx + 1] - S[(size_t)r * t + cx - 1]);
                    const double gy = 0.5f * (S[(size_t)(r + 1) * t + cx] - S[(size_t)(r - 1) * t + cx]);
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            const double cnt = (double)(t - 2) * (t - 2);
            jxx /= cnt;
            jyy /= cnt;
            jxy /= cnt;
            const double diff = std::sqrt(std::max(0.0, (jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy));
            const double coh = diff / std::max(jxx + jyy, 1e-6);
            if ((coh > 0.85 && lc <= 1.20) || (coh > 0.70 && !any_quad)) {
                ct->status = SHARP_BLUR_LINE;
                continue;
            }
            ct->status = SHARP_BLUR_KEPT;
            ct->la = la;
            ct->lc = lc;
            ct->u = u;
            for (int a = 0; a < NS; a++) ct->c[a] = c[a];
            kept.push_back(i);
            La.push_back(la);
            Lc.push_back(lc);
            Us.push_back(u);
        }
        const int nkept = (int)kept.size();
        R->tiles = nkept;
        if (nkept >= P->min_tiles) {
            std::vector<double> Mo(nkept);
            for (int j = 0; j < nkept; j++) Mo[j] = std::max(La[j] - Lc[j], 0.0);
            std::vector<int> o(nkept);
            std::iota(o.begin(), o.end(), 0);
            std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return Mo[a] < Mo[b]; });
            const int j = o[std::min(nkept - 1, (int)std::ceil(P->top_q * nkept) - 1)];
            R->median = kept[j];
            R->blur_px = P->cal[s == 1 ? 0 : s == 2 ? 1 : 2] * Mo[j] * s;
            R->blur_dir = Us[j];
            R->blur_la = La[j] * s;
            std::vector<double> lcs = Lc;
            std::sort(lcs.begin(), lcs.end());
            R->blur_lc = (nkept % 2 ? lcs[nkept / 2] : 0.5 * (lcs[nkept / 2 - 1] + lcs[nkept / 2])) * s;
        }
        return IC_OK;
    });
}
