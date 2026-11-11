/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Empty Target reading of one RAW target window: Magpie's field/emptytarget.py measure() (the numpy reference), see
 * include/sharp/rawfeat.h. The same operators in the same order, double precision: numpy's pairwise sums are reproduced
 * (a float64 .sum() equals 0 + pairwise(a)), the FFT is pocketfft like numpy's (one packed transform of G1 + i G2 for both
 * planes), so the readings agree with the reference to rounding. One translation unit, no ISA paths: the work is two small FFTs. */
#include "api_util.h"
#include "internal.h"
#define POCKETFFT_NAMESPACE sharp_pocketfft_emptytarget
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <vector>

namespace sharp {
namespace {

namespace pf = POCKETFFT_NAMESPACE;
typedef std::complex<double> cd;

const double PI = 3.14159265358979323846;
const int MIN_PLANE = 32;     /* green-plane px a side below which the rule abstains */
const int MASK_BLUR = 4;      /* box of a mask ROI, green-plane px */
const double TUKEY_ALPHA = 0.25;
const double F_LO_MIN = 0.008, F_E1 = 0.03, F_E2 = 0.08, F_HI = 0.25;

/* numpy's pairwise sum of n doubles (DOUBLE_pairwise_sum), added to 0 */
double pw(const double *a, size_t n)
{
    if (n < 8) {
        double r = 0.0;
        for (size_t i = 0; i < n; i++) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pw(a, n2) + pw(a + n2, n - n2);
}
inline double pwsum(const double *a, size_t n) { return 0.0 + pw(a, n); }

/* r2 lies within 1e-12 (relative) of one of the four squared band edges */
inline bool near_edge(double r2, const double e2[4])
{
    for (int q = 0; q < 4; q++)
        if (std::fabs(r2 - e2[q]) <= 1e-12 * e2[q]) return true;
    return false;
}

/* numpy fftfreq(n)[k] */
inline double freq(int k, int n) { return (double)(k < (n + 1) / 2 ? k : k - n) * (1.0 / (double)n); }

std::vector<double> tukey(int n)
{
    std::vector<double> w((size_t)n, 1.0);
    const double d = (double)std::max(n - 1, 1), t = TUKEY_ALPHA / 2.0;
    for (int i = 0; i < n; i++) {
        const double x = (double)i / d;
        if (x < t) w[(size_t)i] = 0.5 * (1 - std::cos(PI * x / t));
        else if (x > 1 - t) w[(size_t)i] = 0.5 * (1 - std::cos(PI * (1 - x) / t));
    }
    return w;
}

/* P (h x w, dense) minus its least-squares plane -> residual in place, returns the mean (field/emptytarget.py _detrend) */
double detrend(std::vector<double> &P, int h, int w)
{
    std::vector<double> yc((size_t)h), xc((size_t)w), t((size_t)std::max(h, w));
    for (int i = 0; i < h; i++) yc[(size_t)i] = (double)i - (double)(h - 1) / 2.0;
    for (int j = 0; j < w; j++) xc[(size_t)j] = (double)j - (double)(w - 1) / 2.0;
    const double mean = pwsum(P.data(), P.size()) / (double)P.size();
    double cy = 0.0, cx = 0.0;
    if (h > 1) {
        for (int i = 0; i < h; i++) t[(size_t)i] = pwsum(&P[(size_t)i * w], (size_t)w) * yc[(size_t)i];
        const double num = pwsum(t.data(), (size_t)h);
        for (int i = 0; i < h; i++) t[(size_t)i] = yc[(size_t)i] * yc[(size_t)i];
        cy = num / ((double)w * pwsum(t.data(), (size_t)h));
    }
    if (w > 1) {
        std::vector<double> cs((size_t)w, 0.0);
        for (int i = 0; i < h; i++)
            for (int j = 0; j < w; j++) cs[(size_t)j] += P[(size_t)i * w + j];
        for (int j = 0; j < w; j++) t[(size_t)j] = cs[(size_t)j] * xc[(size_t)j];
        const double num = pwsum(t.data(), (size_t)w);
        for (int j = 0; j < w; j++) t[(size_t)j] = xc[(size_t)j] * xc[(size_t)j];
        cx = num / ((double)h * pwsum(t.data(), (size_t)w));
    }
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) P[(size_t)i * w + j] -= (mean + cy * yc[(size_t)i]) + cx * xc[(size_t)j];
    return mean;
}

/* 3 x 3 solve with partial pivoting; false when singular */
bool solve3(double A[3][3], double r[3], double c[3])
{
    int piv[3] = {0, 1, 2};
    for (int k = 0; k < 3; k++) {
        int p = k;
        for (int i = k + 1; i < 3; i++)
            if (std::fabs(A[i][k]) > std::fabs(A[p][k])) p = i;
        if (A[p][k] == 0.0) return false;
        if (p != k) {
            for (int j = 0; j < 3; j++) std::swap(A[k][j], A[p][j]);
            std::swap(r[k], r[p]);
        }
        for (int i = k + 1; i < 3; i++) {
            const double f = A[i][k] / A[k][k];
            for (int j = k + 1; j < 3; j++) A[i][j] -= f * A[k][j];
            r[i] -= f * r[k];
        }
    }
    (void)piv;
    for (int i = 2; i >= 0; i--) {
        double s = r[i];
        for (int j = i + 1; j < 3; j++) s -= A[i][j] * c[j];
        c[i] = s / A[i][i];
    }
    return true;
}

/* _detrend_w: P minus its weighted least-squares plane, returns the weighted mean of P */
double detrend_w(std::vector<double> &P, const std::vector<double> &wt, int h, int w)
{
    const size_t n = P.size();
    std::vector<double> yc(n), xc(n), a(n);
    for (int i = 0; i < h; i++)
        for (int j = 0; j < w; j++) {
            yc[(size_t)i * w + j] = (double)i - (double)(h - 1) / 2.0;
            xc[(size_t)i * w + j] = (double)j - (double)(w - 1) / 2.0;
        }
    const double s = pwsum(wt.data(), n);
    double A[3][3], r[3];
    for (size_t i = 0; i < n; i++) a[i] = wt[i] * yc[i];
    const double wy = pwsum(a.data(), n);
    for (size_t i = 0; i < n; i++) a[i] = wt[i] * xc[i];
    const double wx = pwsum(a.data(), n);
    for (size_t i = 0; i < n; i++) a[i] = (wt[i] * yc[i]) * yc[i];
    const double wyy = pwsum(a.data(), n);
    for (size_t i = 0; i < n; i++) a[i] = (wt[i] * yc[i]) * xc[i];
    const double wyx = pwsum(a.data(), n);
    for (size_t i = 0; i < n; i++) a[i] = (wt[i] * xc[i]) * xc[i];
    const double wxx = pwsum(a.data(), n);
    A[0][0] = s;
    A[0][1] = wy;
    A[0][2] = wx;
    A[1][0] = wy;
    A[1][1] = wyy;
    A[1][2] = wyx;
    A[2][0] = wx;
    A[2][1] = wyx;
    A[2][2] = wxx;
    for (size_t i = 0; i < n; i++) a[i] = wt[i] * P[i];
    r[0] = pwsum(a.data(), n);
    const double wp = r[0];
    for (size_t i = 0; i < n; i++) a[i] = (wt[i] * P[i]) * yc[i];
    r[1] = pwsum(a.data(), n);
    for (size_t i = 0; i < n; i++) a[i] = (wt[i] * P[i]) * xc[i];
    r[2] = pwsum(a.data(), n);
    double c[3];
    if (!solve3(A, r, c)) {
        c[0] = wp / std::max(s, 1e-12);
        c[1] = c[2] = 0.0;
    }
    for (size_t i = 0; i < n; i++) P[i] -= (c[0] + c[1] * yc[i]) + c[2] * xc[i];
    return wp / std::max(s, 1e-12);
}

const int LEVEL_BOX = 8; /* green-plane px: box of the local level behind the moments m4 and s4 */

/* mean of a over a k x k box, edges clamped: k / 2 samples before and k - k / 2 - 1 after (Magpie's emptytarget._box_blur) */
void box_mean(const std::vector<double> &a, int H, int W, int k, std::vector<double> &out)
{
    const int lo = k / 2, hi = k - k / 2 - 1;
    std::vector<double> t((size_t)H * W);
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            double s = 0.0;
            for (int d = -lo; d <= hi; d++) s += a[(size_t)i * W + (size_t)std::min(std::max(j + d, 0), W - 1)];
            t[(size_t)i * W + j] = s;
        }
    out.resize((size_t)H * W);
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            double s = 0.0;
            for (int d = -lo; d <= hi; d++) s += t[(size_t)std::min(std::max(i + d, 0), H - 1) * W + j];
            out[(size_t)i * W + j] = s / (double)(k * k);
        }
}

/* The reading behind both exports. mom: NULL (sharp_raw_empty_target), or two doubles that receive the level moments
 * m4 = sum w^4 l / sum w^4 and s4 = sum w^4 l^2 / sum w^4 (sharp_raw_empty_target2), w the actual window and l the local
 * level: the LEVEL_BOX box mean of (G1 + G2) / 2 above black, not below 0. The values of *out do not depend on mom. */
ic_status empty_target(const ic_image *win_img, int32_t cfa, const double black[4], const ic_image *mask_img,
                       sharp_empty_target *out, double *mom)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && cfa >= 0 && cfa <= 3 && black && std::isfinite(black[1]) &&
                        std::isfinite(black[2]),
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        std::memset(out, 0, sizeof(*out));
        out->version = SHARP_EMPTY_TARGET_VERSION;
        const int H2 = wv.height / 2, W2 = wv.width / 2;
        if (std::min(H2, W2) < MIN_PLANE) return to_status(SHARP_E_SMALL);
        const int rr = (cfa >> 1) & 1, rc = cfa & 1;
        const int r1 = rr, c1 = 1 - rc, r2 = 1 - rr, c2 = rc; /* G1: the green on the red row */
        const size_t n = (size_t)H2 * W2;
        std::vector<double> G1(n), G2(n), win2(n);
        for (int i = 0; i < H2; i++) {
            const uint16_t *p1 = wv.data + (ptrdiff_t)(r1 + 2 * i) * wv.stride + c1;
            const uint16_t *p2 = wv.data + (ptrdiff_t)(r2 + 2 * i) * wv.stride + c2;
            for (int j = 0; j < W2; j++) {
                G1[(size_t)i * W2 + j] = (double)p1[2 * j] - black[1];
                G2[(size_t)i * W2 + j] = (double)p2[2 * j] - black[2];
            }
        }
        const double dy = (double)(r2 - r1) / 2.0, dx = (double)(c2 - c1) / 2.0;
        std::vector<double> lvl; /* the local level, taken before the planes lose their fitted plane */
        if (mom) {
            std::vector<double> g(n);
            for (size_t i = 0; i < n; i++) g[i] = 0.5 * (G1[i] + G2[i]);
            box_mean(g, H2, W2, LEVEL_BOX, lvl);
            for (size_t i = 0; i < n; i++) lvl[i] = std::max(lvl[i], 0.0);
        }
        {
            const std::vector<double> wy = tukey(H2), wx = tukey(W2);
            for (int i = 0; i < H2; i++)
                for (int j = 0; j < W2; j++) win2[(size_t)i * W2 + j] = wy[(size_t)i] * wx[(size_t)j];
        }
        double m1, m2;
        if (!mask_img) {
            m1 = detrend(G1, H2, W2);
            m2 = detrend(G2, H2, W2);
        } else {
            auto mv = view_of<const uint8_t>(mask_img, IC_GREY);
            if (mv.height < H2 || mv.width < W2) return to_status(SHARP_E_SMALL);
            std::vector<int> mk(n);
            long covered = 0;
            for (int i = 0; i < H2; i++)
                for (int j = 0; j < W2; j++) {
                    const int v = mv.data[(ptrdiff_t)i * mv.stride + j] ? 1 : 0;
                    mk[(size_t)i * W2 + j] = v;
                    covered += v;
                }
            if (covered < (long)MIN_PLANE * MIN_PLANE) return to_status(SHARP_E_SMALL);
            /* the mask blurred by a MASK_BLUR box, edges clamped: a count of 0/1 cells over k * k */
            const int a = MASK_BLUR / 2, b = MASK_BLUR - MASK_BLUR / 2 - 1;
            for (int i = 0; i < H2; i++)
                for (int j = 0; j < W2; j++) {
                    int cnt = 0;
                    for (int y = i - a; y <= i + b; y++)
                        for (int x = j - a; x <= j + b; x++)
                            cnt += mk[(size_t)std::min(std::max(y, 0), H2 - 1) * W2 + std::min(std::max(x, 0), W2 - 1)];
                    win2[(size_t)i * W2 + j] *= (double)cnt / (double)(MASK_BLUR * MASK_BLUR);
                }
            m1 = detrend_w(G1, win2, H2, W2);
            m2 = detrend_w(G2, win2, H2, W2);
        }
        for (size_t i = 0; i < n; i++) {
            G1[i] *= win2[i];
            G2[i] *= win2[i];
        }
        /* one complex transform of G1 + i G2 (numpy's fft2 order: last axis first) carries both planes' spectra:
         * S1(k) = (Z(k) + conj Z(-k)) / 2, S2(k) = (Z(k) - conj Z(-k)) / (2 i). The values agree with two separate
         * transforms to rounding (about 1e-15 relative in the band sums). */
        std::vector<cd> Z(n);
        for (size_t i = 0; i < n; i++) Z[i] = cd(G1[i], G2[i]);
        {
            const pf::shape_t shape{(size_t)H2, (size_t)W2};
            const pf::stride_t st{(ptrdiff_t)(W2 * sizeof(cd)), (ptrdiff_t)sizeof(cd)};
            const pf::shape_t axes{1, 0};
            pf::c2c<double>(shape, st, st, axes, true, Z.data(), Z.data(), 1.0, 1);
        }
        /* band bins of the spectrum, raster order (numpy gathers C[mask]); the half-pixel shift of G2 as separable
         * twiddles exp(-2 pi i fyN dy) exp(-2 pi i fxN dx) */
        const double e[4] = {std::max(F_LO_MIN, 2.0 / (2.0 * (double)std::min(H2, W2))), F_E1, F_E2, F_HI + 1e-9};
        const double e2[4] = {e[0] * e[0], e[1] * e[1], e[2] * e[2], e[3] * e[3]};
        std::vector<cd> ty((size_t)H2), tx((size_t)W2);
        for (int k = 0; k < H2; k++) ty[(size_t)k] = std::polar(1.0, (-2.0 * PI) * (freq(k, H2) * dy));
        for (int k = 0; k < W2; k++) tx[(size_t)k] = std::polar(1.0, (-2.0 * PI) * (freq(k, W2) * dx));
        std::vector<double> band[3];
        for (int ky = 1; ky < H2; ky++) { /* ky = 0 and kx = 0 have fy or fx 0: never in a band */
            const double fy = freq(ky, H2) / 2.0;
            const int my = (H2 - ky) % H2;
            for (int kx = 1; kx < W2; kx++) {
                const double fx = freq(kx, W2) / 2.0;
                /* the band from the squared radius; within 1e-12 of an edge, from hypot as numpy does */
                const double r2 = fy * fy + fx * fx;
                int k;
                if (near_edge(r2, e2)) {
                    const double fr = std::hypot(fy, fx);
                    k = -1;
                    for (int q = 0; q < 3; q++)
                        if (fr >= e[q] && fr < e[q + 1]) k = q;
                } else k = (r2 < e2[0] || r2 >= e2[3]) ? -1 : (r2 < e2[1] ? 0 : (r2 < e2[2] ? 1 : 2));
                if (k < 0) continue;
                const int mx = (W2 - kx) % W2;
                const cd z = Z[(size_t)ky * W2 + kx], zm = std::conj(Z[(size_t)my * W2 + mx]);
                const cd f1 = 0.5 * (z + zm), f2 = cd(0.0, -0.5) * (z - zm);
                const cd f2s = f2 * (ty[(size_t)ky] * tx[(size_t)kx]);
                band[k].push_back(f1.real() * f2s.real() + f1.imag() * f2s.imag());
            }
        }
        std::vector<double> sq(n);
        for (size_t i = 0; i < n; i++) sq[i] = win2[i] * win2[i];
        const double W2s = pwsum(sq.data(), n);
        const double N = (double)H2 * (double)W2;
        for (int k = 0; k < 3; k++) {
            out->nb[k] = (int32_t)band[k].size();
            out->s[k] = band[k].empty() ? std::nan("") : pwsum(band[k].data(), band[k].size()) / (N * W2s);
        }
        for (size_t i = 0; i < n; i++) sq[i] = std::pow(win2[i], 4.0);
        const double w4 = pwsum(sq.data(), n);
        out->n_px = N;
        out->kappa = std::sqrt((double)n * w4 / (W2s * W2s));
        out->m = 0.5 * (m1 + m2);
        if (mom) {
            std::vector<double> t(n);
            for (size_t i = 0; i < n; i++) t[i] = sq[i] * lvl[i];
            mom[0] = pwsum(t.data(), n) / w4;
            for (size_t i = 0; i < n; i++) t[i] = (sq[i] * lvl[i]) * lvl[i];
            mom[1] = pwsum(t.data(), n) / w4;
        }
        return IC_OK;
    });
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_empty_target(const ic_image *win_img, int32_t cfa, const double black[4],
                                                      const ic_image *mask_img, sharp_empty_target *out)
{ return empty_target(win_img, cfa, black, mask_img, out, nullptr); }

extern "C" SHARP_API ic_status sharp_raw_empty_target2(const ic_image *win_img, int32_t cfa, const double black[4],
                                                       const ic_image *mask_img, sharp_empty_target2 *out)
{
    if (!out) return IC_E_ARG;
    sharp_empty_target o;
    double mom[2] = {0.0, 0.0};
    const ic_status rc = empty_target(win_img, cfa, black, mask_img, &o, mom);
    std::memset(out, 0, sizeof(*out));
    out->version = SHARP_EMPTY_TARGET2_VERSION;
    if (rc != IC_OK) return rc;
    for (int k = 0; k < 3; k++) {
        out->nb[k] = o.nb[k];
        out->s[k] = o.s[k];
    }
    out->n_px = o.n_px;
    out->kappa = o.kappa;
    out->m = o.m;
    out->m4 = mom[0];
    out->s4 = mom[1];
    return rc;
}
