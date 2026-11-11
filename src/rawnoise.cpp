/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Frame Noise (sharp_raw_noise_frame): the per-frame noise slope a of var = a m + b from the quincunx residual of
 * the two green planes. See include/sharp/rawfeat.h for the method. Plain C++17, one thread; the estimator reads
 * the mosaic in place (no plane copies). */
#include "api_util.h"
#include "internal.h"
#include "rawfeat.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace sharp {
namespace {

const int kTile = 32;           /* tile side in plane px (64 sensor px) */
const int kBins = 16;           /* log-spaced bins of the tile mean */
const int kMinPerBin = 8;       /* tiles a bin needs */
const double kMMin = 20.0;      /* DN: tiles darker than this carry almost no information on a */
const double kClipFrac = 0.6;   /* tiles above this share of (white - black) are dropped */
const double kQuinc = 1.25;     /* var(D) / sigma^2 for white noise: 1 + 4 x (1/4)^2 */
const double kPileFrac = 5e-4;  /* share of samples at the band maximum that makes it a clipping pile-up */

/* Lower quartile and decile of (tile variance of D) / kQuinc for unit-variance white noise in both green planes,
 * kTile x kTile tiles: a property of the residual and the tile size, not of any camera. Simulated once (numpy
 * default_rng seed 1, 4000 tiles from 640 x 640 plane-px fields) because the tile variance is not chi-square:
 * the residual is spatially correlated. Dividing a bin's lower quartile by kWhiteQ25 gives its noise variance. */
const double kWhiteQ25 = 0.9679090819887177;
const double kWhiteQ10 = 0.9410011489257842;

/* numpy.quantile (linear) of a sorted vector */
double quantile_sorted(const std::vector<double> &s, double q)
{
    const double pos = q * (double)(s.size() - 1);
    const size_t lo = (size_t)std::floor(pos);
    const size_t hi = std::min(lo + 1, s.size() - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - (double)lo);
}

/* numpy.median */
double median_sorted(const std::vector<double> &s)
{
    const size_t n = s.size();
    return (n & 1) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

/* mosaic samples of one plane: position of plane (i, j) is (2 i + r, 2 j + c) */
struct Plane {
    const uint16_t *p;
    ptrdiff_t stride;
    int r, c;
    int max_ok;     /* largest code that is not clipped (see scan_plane) */
    /* first sample of the plane's row i; sample j is row(i)[2 j] */
    const uint16_t *row(int i) const { return p + (ptrdiff_t)(2 * i + r) * stride + c; }
};

#if defined(SHARP_RAWNOISE_FALLBACK)
/* Legacy unoptimized scan_plane preserved for dialect fallback */
void scan_plane_fallback(Plane &pl, int h, int w, double white)
{
    uint16_t mx = 0;
    size_t cnt = 0;
    for (int i = 0; i < h; i++) {
        const uint16_t *row = pl.p + (ptrdiff_t)(2 * i + pl.r) * pl.stride + pl.c;
        for (int j = 0; j < w; j++) {
            const uint16_t v = row[2 * j];
            if (v > mx) {
                mx = v;
                cnt = 0;
            }
            if (v == mx) cnt++;
        }
    }
    const bool pile = (double)mx >= 0.5 * white && (double)cnt / ((double)h * (double)w) > kPileFrac;
    double lim = std::ceil(white) - 1;
    if (pile) lim = std::min(lim, (double)mx - 2);
    pl.max_ok = (int)std::max(-1.0, std::min(lim, 65535.0));
}
#endif

/* Optimized scan_plane: branchless autovectorized max, with gated pile-up counting */
void scan_plane(Plane &pl, int h, int w, double white)
{
    uint16_t mx = 0;
    for (int i = 0; i < h; i++) {
        const uint16_t *row = pl.p + (ptrdiff_t)(2 * i + pl.r) * pl.stride + pl.c;
        for (int j = 0; j < w; j++) {
            const uint16_t v = row[2 * j];
            if (v > mx) mx = v;
        }
    }
    bool pile = false;
    if ((double)mx >= 0.5 * white) {
        size_t cnt = 0;
        for (int i = 0; i < h; i++) {
            const uint16_t *row = pl.p + (ptrdiff_t)(2 * i + pl.r) * pl.stride + pl.c;
            for (int j = 0; j < w; j++) {
                if (row[2 * j] == mx) cnt++;
            }
        }
        pile = (double)cnt / ((double)h * (double)w) > kPileFrac;
    }
    double lim = std::ceil(white) - 1;
    if (pile) lim = std::min(lim, (double)mx - 2);
    pl.max_ok = (int)std::max(-1.0, std::min(lim, 65535.0));
}

/* numpy.geomspace(lo, hi, kBins + 1) */
void geom_edges(double lo, double hi, double *e)
{
    const double l0 = std::log10(lo), l1 = std::log10(hi);
    for (int k = 0; k <= kBins; k++) e[k] = std::pow(10.0, l0 + (l1 - l0) * (double)k / (double)kBins);
    e[0] = lo;
    e[kBins] = hi;
}

/* The estimator behind both exports. passes = 0: the first estimator (sharp_raw_noise_frame), unchanged. passes > 0
 * (sharp_raw_noise_frame2): after the first fit, each bin's point is re-read `passes` times from the lower quartile
 * of the mean-free ratio u = v / (a m + b_G) of its tiles, y = q25(u) / kWhiteQ25 x (a x + b_G) at the bin's median
 * mean x, and the line is refitted. The first estimator pairs the lower quartile of the tile variances with the
 * median tile mean; the variance grows with the mean inside a bin, so that quartile belongs to a darker tile than the
 * median and a reads low (1 % over a 10x range of tile means, 4 % over 160x; synthetic). */
ic_status noise_frame(const ic_image *band_img, int32_t cfa, const double black[4], double white,
                      const double ob_var[4], const int32_t *exclude, sharp_noise_frame *out, int passes)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && band_img && cfa >= 0 && cfa <= 3 && black && ob_var && std::isfinite(white) && white > 0,
                    "invalid argument");
        for (int i = 0; i < 4; i++)
            ic::require(std::isfinite(black[i]) && std::isfinite(ob_var[i]), "invalid argument");
        const auto t0 = std::chrono::steady_clock::now();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        sharp_noise_frame o;
        std::memset(&o, 0, sizeof(o));
        o.version = passes > 0 ? SHARP_NOISE_FRAME2_VERSION : SHARP_NOISE_FRAME_VERSION;
        o.status = SHARP_NF_FEW_TILES;
        o.a = o.a_se = o.resid = o.contam = o.m_lo = o.m_hi = nan;
        o.b_g = 0.5 * (ob_var[1] + ob_var[2]);
        auto finish = [&](ic_status rc) {
            o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            *out = o;
            return rc;
        };

        auto bv = view_of<const uint16_t>(band_img, IC_CFA_RGGB);
        const int h = bv.height / 2, w = bv.width / 2; /* plane size */
        const int nI = (h - 2) / kTile, nJ = (w - 2) / kTile; /* tiles of the interior (h - 2) x (w - 2) */
        if (nI < 1 || nJ < 1) return finish(to_status(SHARP_E_SMALL));

        /* G1 = the green on the red row, G2 the other green (CFA phase code as sharp_raw_lum_features) */
        const int rr = (cfa >> 1) & 1, rc = cfa & 1;
        Plane g1{bv.data, bv.stride, rr, 1 - rc, 0}, g2{bv.data, bv.stride, 1 - rr, rc, 0};
        scan_plane(g1, h, w, white);
        scan_plane(g2, h, w, white);
        /* integer plane shifts of the two diagonal neighbour rows and columns (floor division by 2) */
        const int di[2] = {(g1.r - 1 - g2.r) >> 1, (g1.r + 1 - g2.r) >> 1};
        const int dj[2] = {(g1.c - 1 - g2.c) >> 1, (g1.c + 1 - g2.c) >> 1};
        const double bk1 = black[1], bk2 = black[2];
        const double m_hi = kClipFrac * (white - bk1);

        std::vector<double> tm, tv; /* usable tiles: mean of G1 above black, noise variance */
        tm.reserve((size_t)nI * nJ);
        tv.reserve((size_t)nI * nJ);
        std::array<double, (size_t)kTile * kTile> dbuf;
        int n_used = 0;
        for (int ti = 0; ti < nI; ti++) {
            for (int tj = 0; tj < nJ; tj++) {
                if (exclude && (tj + 1) * kTile + 1 > exclude[0] && tj * kTile + 1 < exclude[2] &&
                    (ti + 1) * kTile + 1 > exclude[1] && ti * kTile + 1 < exclude[3])
                    continue;
                bool ok = true;
                double sum_ref = 0, sum_d = 0;
                for (int y = 0; y < kTile && ok; y++) {
                    const int i = 1 + ti * kTile + y;
                    const int j0 = 1 + tj * kTile;
                    /* row pointers at plane column 0 of the planes' rows i, i + di[0], i + di[1] (stride 2 in x) */
                    const uint16_t *r1 = g1.row(i), *r2 = g2.row(i), *n0 = g2.row(i + di[0]), *n1 = g2.row(i + di[1]);
                    double *dr = &dbuf[(size_t)y * kTile];
                    int top1 = 0, top2 = 0;
                    for (int x = 0; x < kTile; x++) {
                        const int j = j0 + x;
                        const int a1 = r1[2 * j], a2 = r2[2 * j];
                        top1 = std::max(top1, a1);
                        top2 = std::max(top2, a2);
                        const double nb = (double)(n0[2 * (j + dj[0])] + n0[2 * (j + dj[1])] + n1[2 * (j + dj[0])] +
                                                   n1[2 * (j + dj[1])]);
                        const double ref = (double)a1 - bk1;
                        const double d = ref - (nb / 4.0 - bk2);
                        dr[x] = d;
                        sum_ref += ref;
                        sum_d += d;
                    }
                    ok = top1 <= g1.max_ok && top2 <= g2.max_ok;
                }
                if (!ok) continue;
                const double n = (double)(kTile * kTile);
                const double md = sum_d / n;
                double ss = 0;
                for (double d : dbuf) ss += (d - md) * (d - md);
                n_used++;
                tm.push_back(sum_ref / n);
                tv.push_back(ss / n / kQuinc);
            }
        }
        o.n_tiles = n_used;

        /* tiles in the usable range of the mean */
        std::vector<double> m, v;
        for (size_t k = 0; k < tm.size(); k++)
            if (tm[k] > kMMin && tm[k] < m_hi) {
                m.push_back(tm[k]);
                v.push_back(tv[k]);
            }
        if (m.size() < (size_t)kMinPerBin) return finish(IC_OK);

        const double mn = *std::min_element(m.begin(), m.end()), mx = *std::max_element(m.begin(), m.end());
        double edges[kBins + 1];
        geom_edges(mn, mx * 1.0001, edges);
        std::vector<std::vector<double>> bm(kBins), bvv(kBins);
        for (size_t k = 0; k < m.size(); k++) {
            int b = (int)(std::upper_bound(edges, edges + kBins + 1, m[k]) - edges) - 1;
            b = std::max(0, std::min(kBins - 1, b));
            bm[(size_t)b].push_back(m[k]);
            bvv[(size_t)b].push_back(v[k]);
        }
        const double r_noise = kWhiteQ10 / kWhiteQ25;
        std::vector<double> xb, yb, nb, cb;
        std::vector<std::vector<double>> pm, pv; /* the tiles of each used bin, mean and variance paired (refinement) */
        for (int b = 0; b < kBins; b++) {
            auto &mv = bm[(size_t)b];
            auto &vv = bvv[(size_t)b];
            if (vv.size() < (size_t)kMinPerBin) continue;
            if (passes > 0) {
                pm.push_back(mv);
                pv.push_back(vv);
            }
            std::sort(mv.begin(), mv.end());
            std::sort(vv.begin(), vv.end());
            const double q25 = quantile_sorted(vv, 0.25), q10 = quantile_sorted(vv, 0.10);
            xb.push_back(median_sorted(mv));
            yb.push_back(q25 / kWhiteQ25);
            nb.push_back((double)vv.size());
            cb.push_back((q10 / std::max(q25, 1e-12)) / r_noise);
        }
        const size_t nbin = xb.size();
        o.n_bins = (int)nbin;
        if (nbin < 2) {
            o.status = SHARP_NF_FEW_BINS;
            return finish(IC_OK);
        }
        /* weighted least squares of (q - b_G) = a m through the origin, weight n / q^2 */
        double sxy = 0, sxx = 0;
        std::vector<double> wt(nbin), yy(nbin);
        auto fit = [&]() {
            sxy = sxx = 0;
            for (size_t k = 0; k < nbin; k++) {
                wt[k] = nb[k] / std::pow(std::max(yb[k], 1e-9), 2);
                yy[k] = yb[k] - o.b_g;
                sxy += wt[k] * xb[k] * yy[k];
                sxx += wt[k] * xb[k] * xb[k];
            }
            return sxy / sxx;
        };
        double a = fit();
        for (int it = 0; it < passes && std::isfinite(a) && a > 0; it++) {
            std::vector<double> yn(nbin), cn(nbin), u;
            bool ok = true;
            for (size_t k = 0; k < nbin && ok; k++) {
                u.resize(pm[k].size());
                for (size_t i = 0; i < u.size() && ok; i++) {
                    const double den = a * pm[k][i] + o.b_g;
                    ok = den > 0;
                    u[i] = ok ? pv[k][i] / den : 0.0;
                }
                if (!ok) break;
                std::sort(u.begin(), u.end());
                const double q25 = quantile_sorted(u, 0.25), q10 = quantile_sorted(u, 0.10);
                yn[k] = q25 / kWhiteQ25 * (a * xb[k] + o.b_g);
                cn[k] = (q10 / std::max(q25, 1e-12)) / r_noise;
            }
            if (!ok) break; /* a tile whose modelled variance is not positive: keep the last fit */
            yb = yn;
            cb = cn;
            a = fit();
        }
        double rs = 0;
        for (size_t k = 0; k < nbin; k++) rs += wt[k] * std::pow(yy[k] - a * xb[k], 2);
        const double s2 = rs / (double)std::max<int>((int)nbin - 1, 1);
        std::sort(cb.begin(), cb.end());
        o.status = SHARP_NF_OK;
        o.a = a;
        o.a_se = std::sqrt(s2 / sxx);
        o.resid = std::sqrt(s2);
        o.contam = median_sorted(cb);
        o.m_lo = xb.front();
        o.m_hi = xb.back();
        return finish(IC_OK);
    });
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_noise_frame(const ic_image *band_img, int32_t cfa, const double black[4],
                                                     double white, const double ob_var[4], const int32_t *exclude,
                                                     sharp_noise_frame *out)
{ return noise_frame(band_img, cfa, black, white, ob_var, exclude, out, 0); }

extern "C" SHARP_API ic_status sharp_raw_noise_frame2(const ic_image *band_img, int32_t cfa, const double black[4],
                                                      double white, const double ob_var[4], const int32_t *exclude,
                                                      sharp_noise_frame *out)
{ return noise_frame(band_img, cfa, black, white, ob_var, exclude, out, 2); }
