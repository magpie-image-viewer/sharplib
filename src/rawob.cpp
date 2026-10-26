/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Dark Strip of a frame: Magpie's field/rawfeat.py _band (ob_measure, settle_rows, ob_measure on the settled rows), see
 * include/sharp/rawfeat.h. The same operators in the same order, double precision. Pixel sums are integers (exact in a
 * double for any band), the scatter of settle_rows uses numpy's pairwise sum, medians are exact, so every output equals
 * the numpy reference. One translation unit, no ISA paths: the work is a column profile of a few hundred rows. */
#include "api_util.h"
#include "internal.h"
#include <sharp/rawfeat.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sharp {
namespace {

/* numpy's pairwise sum of n doubles (DOUBLE_pairwise_sum), added to 0 (as src/emptytarget.cpp) */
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

/* numpy median of a[0..n) (n >= 1): the middle value, or the mean of the two middle values */
double median(std::vector<double> v)
{
    const size_t n = v.size(), h = n / 2;
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)h, v.end());
    const double hi = v[h];
    if (n % 2) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + (ptrdiff_t)h);
    return (lo + hi) / 2.0;
}

struct Rows {
    const uint16_t *p;
    ptrdiff_t stride;
    int w, h;
    const uint16_t *row(int y) const { return p + (ptrdiff_t)y * stride; }
};

/* exact sum of the pixels of one CFA plane (offsets r, c) of columns [x0, x1), and its pixel count */
void plane_sum(const Rows &m, int x0, int x1, int r, int c, double *sum, double *cnt)
{
    uint64_t s = 0;
    int ny = 0, nx = 0;
    for (int y = r; y < m.h; y += 2) {
        const uint16_t *q = m.row(y);
        nx = 0;
        for (int x = x0 + c; x < x1; x += 2, nx++) s += q[x];
        ny++;
    }
    *sum = (double)s;
    *cnt = (double)ny * (double)nx;
}

void plane_offsets(int cfa, int r[4], int c[4])
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r[0] = rr, c[0] = rc, r[1] = rr, c[1] = 1 - rc, r[2] = 1 - rr, c[2] = rc, r[3] = 1 - rr, c[3] = 1 - rc;
}

/* rawfeat.ob_measure with x0 = 0 */
void ob_measure(const Rows &m, int cfa, int lm, const sharp_ob_params &P, sharp_ob_measure &o)
{
    o.kind = SHARP_OB_KIND_UNMEASURABLE, o.why = SHARP_OB_WHY_NONE, o.has_black = o.has_cols = 0, o.edge = -1;
    o.cols[0] = o.cols[1] = o.black_cols[0] = o.black_cols[1] = 0;
    for (double &b : o.black) b = NAN;
    const int hi = (lm - P.inset1) & ~1;
    if (hi - P.inset0 < P.min_w) {
        o.kind = SHARP_OB_KIND_NARROW, o.why = SHARP_OB_WHY_MARGIN_NARROW;
        return;
    }
    const int nc = lm + P.scan_past;
    if (m.h < 4 || m.w < nc || P.inset0 < 0) {
        o.why = SHARP_OB_WHY_NO_COVER;
        return;
    }
    /* prof: mean over the rows of each column (float64, rows added in order: exact integer sums) */
    const int ncol = nc & ~1;
    std::vector<uint64_t> acc((size_t)ncol, 0);
    for (int y = 0; y < m.h; y++) {
        const uint16_t *q = m.row(y);
        for (int x = 0; x < ncol; x++) acc[(size_t)x] += q[x];
    }
    const int np2 = ncol / 2;
    std::vector<double> c2((size_t)np2);
    for (int i = 0; i < np2; i++)
        c2[(size_t)i] =
            0.5 * ((double)acc[(size_t)(2 * i)] / (double)m.h + (double)acc[(size_t)(2 * i + 1)] / (double)m.h);
    auto col = [](int i) { return 2 * i; };
    auto idx = [](int c) { return c >> 1; }; /* (c - 0) // 2, c >= 0 here */
    const int r0 = idx(lm - P.ref0), r1 = idx(lm - P.ref1), a0 = idx(P.inset0);
    if (r0 < 0 || r1 > np2 || a0 + 1 >= r1 || r0 >= r1) {
        o.why =
            SHARP_OB_WHY_NO_COVER; /* the reference raised in numpy: "could not be measured" in practice unreachable */
        return;
    }
    std::vector<double> d;
    for (int i = a0; i + 1 < r1; i++) d.push_back(std::fabs(c2[(size_t)(i + 1)] - c2[(size_t)i]));
    const double s = 1.048 * median(d);
    const double t6 = 6.0 * s;
    const double T = t6 > P.step_min ? t6 : P.step_min; /* Python max(step_min, 6 s) */
    const double L = median(std::vector<double>(c2.begin() + r0, c2.begin() + r1));
    double mx = 0;
    for (int i = r0; i < r1; i++) mx = std::max(mx, std::fabs(c2[(size_t)i] - L));
    if (mx > T) {
        o.why = SHARP_OB_WHY_NOT_FLAT;
        return;
    }
    int edge = lm;
    for (int i = r1; i + 1 < np2; i++) {
        if (std::fabs(c2[(size_t)i] - L) > T && std::fabs(c2[(size_t)(i + 1)] - L) > T) {
            edge = col(i);
            break;
        }
    }
    o.edge = edge;
    const int x1 = std::min(hi, edge - P.guard) & ~1;
    if (x1 - P.inset0 < P.black_min_w) {
        o.kind = SHARP_OB_KIND_NARROW, o.why = SHARP_OB_WHY_BLACK_NARROW;
        return;
    }
    const int e1 = idx(x1);
    const double Lb = median(std::vector<double>(c2.begin() + std::max(a0, e1 - 16), c2.begin() + e1));
    int b0 = a0;
    for (int i = e1 - 17; i > a0 - 1; i--) {
        if (std::fabs(c2[(size_t)i] - Lb) > T && std::fabs(c2[(size_t)std::max(i - 1, a0)] - Lb) > T && i > a0) {
            b0 = i + 2;
            break;
        }
    }
    if (x1 - col(b0) < P.black_min_w) b0 = a0;
    const int bx0 = col(b0);
    int pr[4], pc[4];
    plane_offsets(cfa, pr, pc);
    for (int k = 0; k < 4; k++) {
        double sum, cnt;
        plane_sum(m, bx0, x1, pr[k], pc[k], &sum, &cnt);
        o.black[k] = sum / cnt;
    }
    o.has_black = 1, o.black_cols[0] = bx0, o.black_cols[1] = x1;
    if (x1 - P.inset0 < P.min_w) {
        o.kind = SHARP_OB_KIND_NARROW, o.why = SHARP_OB_WHY_STRIP_NARROW;
        return;
    }
    o.kind = SHARP_OB_KIND_OK, o.has_cols = 1, o.cols[0] = P.inset0, o.cols[1] = x1;
}

/* rawfeat.settle_rows */
int settle_rows(const Rows &m, int c0, int c1, const sharp_ob_params &P)
{
    const int w = c1 - c0, B = P.block;
    const int nb = m.h / B;
    if (nb < 4 || w <= 0) return 0;
    const int n = nb * B;
    std::vector<double> bm((size_t)nb), rowmean((size_t)n);
    for (int b = 0; b < nb; b++) {
        uint64_t sb = 0;
        for (int y = b * B; y < (b + 1) * B; y++) {
            const uint16_t *q = m.row(y) + c0;
            uint64_t sr = 0;
            for (int x = 0; x < w; x++) sr += q[x];
            rowmean[(size_t)y] = (double)sr / (double)w;
            sb += sr;
        }
        bm[(size_t)b] = (double)sb / ((double)B * (double)w);
    }
    /* (z - z.mean(1)).std(): numpy _var on the contiguous deviations, pairwise sums */
    std::vector<double> x((size_t)n * (size_t)w);
    for (int y = 0; y < n; y++) {
        const uint16_t *q = m.row(y) + c0;
        double *xr = x.data() + (size_t)y * (size_t)w;
        for (int k = 0; k < w; k++) xr[k] = (double)q[k] - rowmean[(size_t)y];
    }
    const double N = (double)x.size();
    const double mean = pwsum(x.data(), x.size()) / N;
    for (double &v : x) {
        v = v - mean;
        v = v * v;
    }
    const double sd = std::sqrt(pwsum(x.data(), x.size()) / N);
    const double se = sd / std::sqrt((double)(B * w));
    const double med = median(std::vector<double>(bm.begin() + nb / 2, bm.end()));
    for (int i = 0; i + 1 < nb; i++) {
        const bool ok0 = std::fabs(bm[(size_t)i] - med) <= P.settle_k * se;
        const bool ok1 = std::fabs(bm[(size_t)(i + 1)] - med) <= P.settle_k * se;
        if (ok0 && ok1) return i * B;
    }
    return 0;
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_ob_measure(const ic_image *m_img, int32_t cfa, int32_t left_margin,
                                                    const sharp_ob_params *p, sharp_ob_measure *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(m_img && p && out && cfa >= 0 && cfa <= 3 && left_margin > 0 && p->block > 0 && p->inset0 >= 0 &&
                        (p->inset0 % 2) == 0,
                    "invalid argument");
        auto v = view_of<const uint16_t>(m_img, IC_CFA_RGGB);
        const Rows m{v.data, v.stride, v.width, v.height};
        sharp_ob_measure o{};
        o.version = SHARP_OB_MEASURE_VERSION;
        ob_measure(m, cfa, left_margin, *p, o);
        o.skip = 0;
        if (o.has_black) {
            const int skip = settle_rows(m, o.black_cols[0], o.black_cols[1], *p);
            if (skip && m.h - skip >= p->band_min) {
                /* skip is a multiple of block; an odd block would change the phase: the caller passes even blocks */
                const Rows ms{m.row(skip), m.stride, m.w, m.h - skip};
                const int cfa2 = (skip & 1) ? (cfa ^ 2) : cfa;
                ob_measure(ms, cfa2, left_margin, *p, o);
                o.skip = skip;
            }
        }
        *out = o;
        return IC_OK;
    });
}
