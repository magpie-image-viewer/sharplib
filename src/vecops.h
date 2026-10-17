/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Per-ISA vector kernels of the image-map stages (Defocus Map, ...), compiled once per ISA from
 * vecops_impl.inl (vecops_scalar.cpp, vecops_avx2.cpp, vecops_avx512.cpp, vecops_neon.cpp) and
 * selected at run time with the measurement kernels' path (sharp_get_isa()).
 *
 * Unlike the measurement kernels, every function here is bit-identical on every path: each output
 * element is computed by the same sequence of IEEE operations as the scalar code it replaced (no
 * horizontal reductions, no FMA contraction, no transcendental calls), and selections use the same
 * comparisons. tests/isa_test.cpp checks this on every path the CPU has.
 *
 * The functions take raw pointers and caller-owned scratch: the per-ISA units instantiate no
 * standard-library templates, so no inline function compiled with AVX instructions can be shared
 * (as a COMDAT symbol) with the baseline units. */
#pragma once
#include <cstddef>

namespace sharp {

/* the floats a caller keeps readable after the image of VecOps::ncc_block */
#define SHARP_NCC_PAD 48

struct VecOps {
    /* horizontal correlation out(x, y) = sum_j k[j] in(clamp(x + j - r), y), taps with k[j] == 0 skipped,
     * summed from +0 in the order of j. buf: w + 2 r floats. */
    void (*conv_h)(const float *in, int w, int h, const float *k, int r, float *out, float *buf);
    /* vertical correlation, the same over rows (borders replicated) */
    void (*conv_v)(const float *in, int w, int h, const float *k, int r, float *out);
    /* out[i] = a[i] * a[i] + b[i] * b[i] */
    void (*sqsum2)(const float *a, const float *b, size_t n, float *out);
    /* out[i] = -in[i] (in place allowed) */
    void (*neg)(const float *in, size_t n, float *out);
    /* Defocus Map range-ratio estimate: A = amx - amn, g2 = g - gn2;
     * out = (A > amin && g2 > thr) ? A * k / sqrt(g2) : NaN */
    void (*rr_select)(const float *amx, const float *amn, const float *g, size_t n, float gn2, float amin, float thr,
                      float k, float *out);
    /* 2-D running maximum over (2 r + 1)^2 windows (borders clipped) of the w x h image key, carrying pay
     * (nullptr: none) with the maximum: van Herk / Gil-Werman prefix and suffix maxima in blocks of
     * 2 r + 1, rows first, then columns; ties prefer the suffix side (see defocus.cpp, run_argmax).
     * mid / mid_pay: w x h scratch for the row pass result; scratch: argmax_scratch(w, h, r) floats. */
    void (*argmax2d)(const float *key, const float *pay, int w, int h, int r, float *okey, float *opay, float *mid,
                     float *mid_pay, float *scratch);
    size_t (*argmax_scratch)(int w, int h, int r);
    /* weighted NCC sums of n windows side by side (burst tracker, src/track.cpp): window p has its top-left at
     * img + p (rows istride apart), the template is th rows of tw columns (wt = w * (T - mT) and w, tw floats a
     * row). For every row j: cc += wt[i] * v, s1 += w[i] * v, s2 += (w[i] * v) * v over the columns i in
     * float from +0 (v = the image value), then c += cc, si += s1, si2 += s2 in double over the rows; c[p],
     * si[p], si2[p] are those sums. Each window runs the same operations in the same order on every path, so
     * the results are bit-identical. Vector paths read up to SHARP_NCC_PAD - 1 floats past the last window's last
     * pixel (the lanes of a partial vector): the image buffer must have that many floats after its last row. */
    void (*ncc_block)(const float *img, ptrdiff_t istride, const float *wt, const float *w, int tw, int th, int n,
                      double *c, double *si, double *si2);
};

/* the table of the path in use (sharp_get_isa()), and of a given path (tests) */
const VecOps &vecops();
const VecOps &vecops_for(int isa);

/* vecops_<isa>.cpp */
namespace isa_scalar {
const VecOps &vecops_table();
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
const VecOps &vecops_table();
}
namespace isa_avx512 {
const VecOps &vecops_table();
}
#endif
#if defined(SHARP_HAVE_NEON)
namespace isa_neon {
const VecOps &vecops_table();
}
#endif

} // namespace sharp
