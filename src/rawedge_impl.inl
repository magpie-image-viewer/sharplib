/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Width row kernels, compiled once per ISA. Included by rawedge_<isa>.cpp with SHARP_ISA_LEVEL and
 * SHARP_ISA_NS set. The loops are plain C++ for the compiler to vectorise; every output element is the same sequence
 * of IEEE operations on every path (the taps added in order, no reduction across elements, no FMA contraction), so the
 * paths are bit-identical. No standard-library templates are instantiated here (see vecops.h). */
#include "fpcontract.h"
#include "rawedge_internal.h"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sharp {
namespace SHARP_ISA_NS {

namespace {

/* columns per register block of the filters: 4 vectors of double per output */
#if SHARP_ISA_LEVEL == 2
const int BLK = 32;
#elif SHARP_ISA_LEVEL == 1
const int BLK = 16;
#else
const int BLK = 8;
#endif

/* the thresholds of the z grid and the direction cosine of the confirmation (field/rawedge.py T_GRID, COS_MIN) */
const double T0 = 3.0, T1 = 3.25, T2 = 3.5, T3 = 4.0, T4 = 4.5, T5 = 5.0, COS_MIN = 0.87;

void vert2(const double *const *rows, const double *wa, const double *wb, int nt, int n, double *__restrict oa,
           double *__restrict ob)
{
    int j = 0;
    for (; j + BLK <= n; j += BLK) {
        double a[BLK], b[BLK];
        const double *r0 = rows[0] + j;
        const double ca0 = wa[0], cb0 = wb[0];
        for (int u = 0; u < BLK; u++) {
            a[u] = r0[u] * ca0;
            b[u] = r0[u] * cb0;
        }
        for (int t = 1; t < nt; t++) {
            const double *r = rows[t] + j;
            const double ca = wa[t], cb = wb[t];
            for (int u = 0; u < BLK; u++) {
                a[u] += r[u] * ca;
                b[u] += r[u] * cb;
            }
        }
        for (int u = 0; u < BLK; u++) {
            oa[j + u] = a[u];
            ob[j + u] = b[u];
        }
    }
    for (; j < n; j++) {
        double a = rows[0][j] * wa[0], b = rows[0][j] * wb[0];
        for (int t = 1; t < nt; t++) {
            a += rows[t][j] * wa[t];
            b += rows[t][j] * wb[t];
        }
        oa[j] = a;
        ob[j] = b;
    }
}

void vert1(const double *const *rows, const double *wa, int nt, int n, double *__restrict oa)
{
    int j = 0;
    for (; j + BLK <= n; j += BLK) {
        double a[BLK];
        const double *r0 = rows[0] + j;
        const double ca0 = wa[0];
        for (int u = 0; u < BLK; u++) a[u] = r0[u] * ca0;
        for (int t = 1; t < nt; t++) {
            const double *r = rows[t] + j;
            const double ca = wa[t];
            for (int u = 0; u < BLK; u++) a[u] += r[u] * ca;
        }
        for (int u = 0; u < BLK; u++) oa[j + u] = a[u];
    }
    for (; j < n; j++) {
        double a = rows[0][j] * wa[0];
        for (int t = 1; t < nt; t++) a += rows[t][j] * wa[t];
        oa[j] = a;
    }
}

void horiz(const double *__restrict v, const double *w, int nt, int n, double *__restrict out)
{
    int j = 0;
    for (; j + BLK <= n; j += BLK) {
        double a[BLK];
        const double *r0 = v + j + nt - 1;
        const double c0 = w[0];
        for (int u = 0; u < BLK; u++) a[u] = r0[u] * c0;
        for (int q = 1; q < nt; q++) {
            const double *r = v + j + nt - 1 - q;
            const double c = w[q];
            for (int u = 0; u < BLK; u++) a[u] += r[u] * c;
        }
        for (int u = 0; u < BLK; u++) out[j + u] = a[u];
    }
    for (; j < n; j++) {
        double a = v[j + nt - 1] * w[0];
        for (int q = 1; q < nt; q++) a += v[j + nt - 1 - q] * w[q];
        out[j] = a;
    }
}

void extract(const uint16_t *__restrict src, int n, double black, double *__restrict out)
{
    for (int j = 0; j < n; j++) out[j] = (double)src[2 * (ptrdiff_t)j] - black;
}

int sat_or(const double *__restrict plane, int n, double thr, uint8_t *__restrict sat)
{
    uint8_t any = 0;
    for (int j = 0; j < n; j++) {
        const uint8_t s = plane[j] >= thr ? 1 : 0;
        sat[j] |= s;
        any |= s;
    }
    return any;
}

void prod(const double *__restrict ay, const double *__restrict by, const double *__restrict ax,
          const double *__restrict bx, int n, double *__restrict out)
{
    for (int j = 0; j < n; j++) out[j] = ay[j] * by[j] + ax[j] * bx[j];
}

void classify(const double *__restrict g1y, const double *__restrict g1x, const double *__restrict g2y,
              const double *__restrict g2x, const double *__restrict sm1, const double *__restrict sm2,
              const uint8_t *__restrict excl, int n, double a, double b1, double b2, double k, uint8_t *__restrict code)
{
    for (int j = 0; j < n; j++) {
        const double h1 = std::sqrt(g1y[j] * g1y[j] + g1x[j] * g1x[j]);
        const double h2 = std::sqrt(g2y[j] * g2y[j] + g2x[j] * g2x[j]);
        const double m1 = sm2[j] > 0.0 ? sm2[j] : 0.0; /* the other plane's local mean: independent noise */
        const double m2 = sm1[j] > 0.0 ? sm1[j] : 0.0;
        const double z1 = h1 / (std::sqrt(a * m1 + b1) * k);
        const double z2 = h2 / (std::sqrt(a * m2 + b2) * k);
        const double hh = h1 * h2;
        const double cs = (g1y[j] * g2y[j] + g1x[j] * g2x[j]) / (hh > 1e-12 ? hh : 1e-12);
        const double z = z1 < z2 ? z1 : z2;
        const int lvl = (z >= T0) + (z >= T1) + (z >= T2) + (z >= T3) + (z >= T4) + (z >= T5);
        const int al = cs >= COS_MIN, op = cs <= -COS_MIN;
        int c = al ? (16 + lvl) : (op ? (32 + lvl) : 0);
        if (excl && excl[j]) c = 0;
        code[j] = (uint8_t)c;
    }
}

void count_codes(const uint8_t *__restrict code, int n, int64_t *nal, int64_t *nop)
{
    for (int k = 1; k <= 6; k++) {
        int32_t al = 0, op = 0;
        for (int j = 0; j < n; j++) {
            const int c = code[j];
            const int lv = c & 15;
            al += ((c & 48) == 16) & (lv >= k);
            op += ((c & 48) == 32) & (lv >= k);
        }
        nal[k] += al;
        nop[k] += op;
    }
}

} // namespace

const EdgeOps &edge_ops()
{
    static const EdgeOps t = {&vert2, &vert1, &horiz, &extract, &sat_or, &prod, &classify, &count_codes};
    return t;
}

} // namespace SHARP_ISA_NS
} // namespace sharp
