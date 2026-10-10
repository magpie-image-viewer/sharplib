/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Width: the per-ISA row kernels (rawedge_impl.inl) and the table rawedge.cpp calls them through.
 * Every kernel is element-wise (no horizontal reduction, no FMA contraction), so the paths are bit-identical. */
#pragma once
#include <cstdint>

namespace sharp {

struct EdgeOps {
    /* oa[j] = sum_t wa[t] rows[t][j], ob[j] likewise with wb, j < n, the taps added in order of t */
    void (*vert2)(const double *const *rows, const double *wa, const double *wb, int nt, int n, double *oa, double *ob);
    /* the same for one output */
    void (*vert1)(const double *const *rows, const double *wa, int nt, int n, double *oa);
    /* out[j] = sum_q w[q] v[j + nt - 1 - q], j < n, the taps added in order of q */
    void (*horiz)(const double *v, const double *w, int nt, int n, double *out);
    /* out[j] = (double)src[2 j] - black */
    void (*extract)(const uint16_t *src, int n, double black, double *out);
    /* sat[j] |= plane[j] >= thr; returns 1 when a sample was at or above thr in this row */
    int (*sat_or)(const double *plane, int n, double thr, uint8_t *sat);
    /* out[j] = ay[j] by[j] + ax[j] bx[j] */
    void (*prod)(const double *ay, const double *by, const double *ax, const double *bx, int n, double *out);
    /* the mask code of each zone pixel: 0 (neither aligned nor opposed, or excluded), 16 + level (aligned) or
     * 32 + level (opposed), level the number of thresholds of T_GRID both z reach (0..6); a = shot slope, b1 and b2
     * the read variances of G1 and G2, k the white-noise gain of the detection gradient; sm1 and sm2 the local means
     * of G1 and G2; excl (may be null): 1 = left out of the zone */
    void (*classify)(const double *g1y, const double *g1x, const double *g2y, const double *g2x, const double *sm1,
                     const double *sm2, const uint8_t *excl, int n, double a, double b1, double b2, double k,
                     uint8_t *code);
    /* nal[k], nop[k] (k = 1..6) += the codes aligned / opposed with a level of at least k */
    void (*count_codes)(const uint8_t *code, int n, int64_t *nal, int64_t *nop);
};

namespace isa_scalar {
const EdgeOps &edge_ops();
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
const EdgeOps &edge_ops();
}
namespace isa_avx512 {
const EdgeOps &edge_ops();
}
#endif

} // namespace sharp
