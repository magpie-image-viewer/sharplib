/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Per-ISA vector kernels of the image-map stages (see vecops.h). Included by vecops_<isa>.cpp with
 * SHARP_ISA_LEVEL and SHARP_ISA_NS set. Every output element is computed by the same IEEE operations,
 * in the same order, as the scalar code these functions replaced, so all paths are bit-identical:
 * accumulators start at +0 and add the taps in index order, selections use the same comparisons
 * (ordered, so a NaN compares false exactly as in C++), and there is no FMA contraction
 * (-ffp-contract=off, /fp:precise). No standard-library templates are instantiated here (see vecops.h). */
#include "fpcontract.h"
#include "simd.h"
#include "vecops.h"
#include <cmath>
#include <cstddef>
#include <cstring>

namespace sharp {
namespace SHARP_ISA_NS {

static const int VN = VF::N;

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int iclamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* ------------------------------------------------------------------ separable correlation */

#if SHARP_ISA_LEVEL == 0
/* The baseline path keeps the replaced code's loop order (one tap at a time over the row, the sum in out),
 * which compilers vectorise at the baseline ISA (SSE2 on x86-64); one lane of the register-blocked loops
 * below would be several times slower. */
static void v_conv_h(const float *in, int w, int h, const float *k, int r, float *out, float *buf)
{
    for (int y = 0; y < h; y++) {
        const float *s = in + (size_t)y * w;
        for (int i = 0; i < r; i++) {
            buf[i] = s[0];
            buf[(size_t)w + r + i] = s[w - 1];
        }
        std::memcpy(buf + r, s, sizeof(float) * (size_t)w);
        float *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = 0.0f;
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *b = buf + j;
            for (int x = 0; x < w; x++) o[x] = o[x] + c * b[x];
        }
    }
}

static void v_conv_v(const float *in, int w, int h, const float *k, int r, float *out)
{
    for (int y = 0; y < h; y++) {
        float *o = out + (size_t)y * w;
        for (int x = 0; x < w; x++) o[x] = 0.0f;
        for (int j = 0; j <= 2 * r; j++) {
            const float c = k[j];
            if (c == 0.0f) continue;
            const float *s = in + (size_t)iclamp(y + j - r, 0, h - 1) * w;
            for (int x = 0; x < w; x++) o[x] = o[x] + c * s[x];
        }
    }
}
#else
static void v_conv_h(const float *in, int w, int h, const float *k, int r, float *out, float *buf)
{
    const int n = 2 * r + 1;
    for (int y = 0; y < h; y++) {
        const float *s = in + (size_t)y * w;
        for (int i = 0; i < r; i++) {
            buf[i] = s[0];
            buf[(size_t)w + r + i] = s[w - 1];
        }
        std::memcpy(buf + r, s, sizeof(float) * (size_t)w);
        float *o = out + (size_t)y * w;
        int x = 0;
        for (; x + 2 * VN <= w; x += 2 * VN) {
            VF a0 = VF::zero(), a1 = VF::zero();
            for (int j = 0; j < n; j++) {
                const float c = k[j];
                if (c == 0.0f) continue;
                const VF vc = VF::set1(c);
                a0 = a0 + vc * VF::load(buf + j + x);
                a1 = a1 + vc * VF::load(buf + j + x + VN);
            }
            a0.store(o + x);
            a1.store(o + x + VN);
        }
        for (; x < w; x += VN) {
            const int m = imin(VN, w - x);
            VF a0 = VF::zero();
            for (int j = 0; j < n; j++) {
                const float c = k[j];
                if (c == 0.0f) continue;
                a0 = a0 + VF::set1(c) * VF::loadn(buf + j + x, m);
            }
            a0.storen(o + x, m);
        }
    }
}

static void v_conv_v(const float *in, int w, int h, const float *k, int r, float *out)
{
    const int n = 2 * r + 1;
    enum { MAXT = 128 };
    const float *rp[MAXT];
    float kc[MAXT];
    for (int y = 0; y < h; y++) {
        float *o = out + (size_t)y * w;
        if (n > MAXT) {   /* not reached by the callers (r <= 63); kept correct for any r */
            for (int x = 0; x < w; x++) {
                float acc = 0.0f;
                for (int j = 0; j < n; j++) {
                    const float c = k[j];
                    if (c == 0.0f) continue;
                    acc = acc + c * in[(size_t)iclamp(y + j - r, 0, h - 1) * w + x];
                }
                o[x] = acc;
            }
            continue;
        }
        int m = 0;
        for (int j = 0; j < n; j++) {
            if (k[j] == 0.0f) continue;
            rp[m] = in + (size_t)iclamp(y + j - r, 0, h - 1) * w;
            kc[m] = k[j];
            m++;
        }
        int x = 0;
        for (; x + 2 * VN <= w; x += 2 * VN) {
            VF a0 = VF::zero(), a1 = VF::zero();
            for (int t = 0; t < m; t++) {
                const VF vc = VF::set1(kc[t]);
                a0 = a0 + vc * VF::load(rp[t] + x);
                a1 = a1 + vc * VF::load(rp[t] + x + VN);
            }
            a0.store(o + x);
            a1.store(o + x + VN);
        }
        for (; x < w; x += VN) {
            const int nn = imin(VN, w - x);
            VF a0 = VF::zero();
            for (int t = 0; t < m; t++) a0 = a0 + VF::set1(kc[t]) * VF::loadn(rp[t] + x, nn);
            a0.storen(o + x, nn);
        }
    }
}
#endif

/* ------------------------------------------------------------------ element-wise */

static void v_sqsum2(const float *a, const float *b, size_t n, float *out)
{
    size_t i = 0;
    for (; i + VN <= n; i += VN) {
        const VF va = VF::load(a + i), vb = VF::load(b + i);
        (va * va + vb * vb).store(out + i);
    }
    for (; i < n; i++) out[i] = a[i] * a[i] + b[i] * b[i];
}

static void v_neg(const float *in, size_t n, float *out)
{
    size_t i = 0;
    for (; i + VN <= n; i += VN) vneg(VF::load(in + i)).store(out + i);
    for (; i < n; i++) out[i] = -in[i];
}

static void v_rr_select(const float *amx, const float *amn, const float *g, size_t n, float gn2, float amin, float thr,
                        float k, float *out)
{
    const VF vgn2 = VF::set1(gn2), vamin = VF::set1(amin), vthr = VF::set1(thr), vk = VF::set1(k), vnan = VF::set1(NAN);
    size_t i = 0;
    for (; SHARP_ISA_LEVEL != 0 && i + VN <= n; i += VN) {
        const VF A = VF::load(amx + i) - VF::load(amn + i), g2 = VF::load(g + i) - vgn2;
        const VM m = mand(cmp_gt(A, vamin), cmp_gt(g2, vthr));
        blend(m, vnan, A * vk / vsqrt(g2)).store(out + i);
    }
    for (; i < n; i++) {   /* the whole map on the baseline path (one lane of the loop above is no faster) */
        const float A = amx[i] - amn[i], g2 = g[i] - gn2;
        out[i] = (A > amin && g2 > thr) ? A * k / std::sqrt(g2) : NAN;
    }
}

/* ------------------------------------------------------------------ running arg-max */

/* the three selections of the van Herk / Gil-Werman pass:
 *   C_GE:  a >= b ? a : b   (prefix maxima and the output; ties keep a)
 *   C_GT:  a > b ? a : b    (suffix maxima; ties take b)
 *   C_MAX: a < b ? b : a    (std::max(a, b); the key-only column pass)
 * The payload follows the key's choice (C_GE / C_GT only). */
enum { C_GE = 0, C_GT = 1, C_MAX = 2 };

template <int C, bool HP>
static inline void sel_row(const float *a, const float *b, float *o, const float *ap, const float *bp, float *op, int n)
{
    int x = 0;
    for (; x + VN <= n; x += VN) {
        const VF va = VF::load(a + x), vb = VF::load(b + x);
        if (C == C_MAX) {
            blend(cmp_lt(va, vb), va, vb).store(o + x);
        } else {
            const VM m = C == C_GE ? cmp_ge(va, vb) : cmp_gt(va, vb);
            blend(m, vb, va).store(o + x);
            if (HP) blend(m, VF::load(bp + x), VF::load(ap + x)).store(op + x);
        }
    }
    for (; x < n; x++) {
        if (C == C_MAX) {
            o[x] = a[x] < b[x] ? b[x] : a[x];
        } else {
            const bool keep = C == C_GE ? a[x] >= b[x] : a[x] > b[x];
            o[x] = keep ? a[x] : b[x];
            if (HP) op[x] = keep ? ap[x] : bp[x];
        }
    }
}

/* Running arg-max down the columns of the w x h image key (row stride ks) over windows of 2 r + 1 rows,
 * rows outside the image being -inf (payload 0): blocks of L = 2 r + 1 padded rows j (row j - r), prefix
 * maxima PK and suffix maxima SK within each block, out(y) = sel(SK[y], PK[y + 2 r]). Strip-mined in
 * columns of S floats and streamed block by block (PK of the current and the next block, SK of the
 * current one), so the working set stays in cache. MX: no payload, std::max form (C_MAX) throughout;
 * otherwise C_GE / C_GT / C_GE. scr: cols_scratch(r, S) floats. */
static size_t cols_scratch(int r, int S) { return ((size_t)6 * (2 * r + 1) + 2) * (size_t)S; }

template <bool HP, bool MX>
static void cols_pass(const float *key, const float *pay, int w, int h, size_t ks, int r, float *okey, float *opay,
                      size_t os, float *scr, int S)
{
    const int L = 2 * r + 1, N = h + 2 * r, nb = (N + L - 1) / L;
    const size_t BS = (size_t)L * S;
    float *ninf = scr, *zero = scr + S, *PKa = scr + 2 * (size_t)S, *PKb = PKa + BS, *SK = PKb + BS, *PPa = SK + BS,
          *PPb = PPa + BS, *SP = PPb + BS;
    for (int i = 0; i < S; i++) {
        ninf[i] = -INFINITY;
        zero[i] = 0.0f;
    }
    /* static constexpr: MSVC does not take a captured local const as a template argument inside the lambdas */
    static constexpr int CPRE = MX ? C_MAX : C_GE, CSUF = MX ? C_MAX : C_GT;
    for (int xs = 0; xs < w; xs += S) {
        const int sw = imin(S, w - xs);
        auto K = [&](int j) -> const float * {
            const int y = j - r;
            return (y >= 0 && y < h) ? key + (size_t)y * ks + xs : ninf;
        };
        auto Pr = [&](int j) -> const float * {
            const int y = j - r;
            return (HP && y >= 0 && y < h) ? pay + (size_t)y * ks + xs : zero;
        };
        auto prefix = [&](int b, float *PK, float *PP) {
            const int j0 = b * L, j1 = imin(N, j0 + L);
            std::memcpy(PK, K(j0), sizeof(float) * (size_t)sw);
            if (HP) std::memcpy(PP, Pr(j0), sizeof(float) * (size_t)sw);
            for (int j = j0 + 1; j < j1; j++) {
                const size_t c = (size_t)(j - j0) * S, p = c - S;
                sel_row<CPRE, HP>(PK + p, K(j), PK + c, PP + p, Pr(j), PP + c, sw);
            }
        };
        auto suffix = [&](int b) {
            const int j0 = b * L, j1 = imin(N, j0 + L);
            std::memcpy(SK + (size_t)(j1 - 1 - j0) * S, K(j1 - 1), sizeof(float) * (size_t)sw);
            if (HP) std::memcpy(SP + (size_t)(j1 - 1 - j0) * S, Pr(j1 - 1), sizeof(float) * (size_t)sw);
            for (int j = j1 - 2; j >= j0; j--) {
                const size_t c = (size_t)(j - j0) * S, n = c + S;
                sel_row<CSUF, HP>(SK + n, K(j), SK + c, SP + n, Pr(j), SP + c, sw);
            }
        };
        float *PKc = PKa, *PKn = PKb, *PPc = PPa, *PPn = PPb;
        prefix(0, PKc, PPc);
        for (int b = 0; b < nb; b++) {
            const int j0 = b * L, j1 = imin(N, j0 + L);
            if (j0 >= h) break;   /* no output row left (the blocks after this one only fed PK) */
            suffix(b);
            if (b + 1 < nb) prefix(b + 1, PKn, PPn);
            /* out(y) takes PK at padded row y + 2 r: the last row of this block for the block's first row,
               else row t - 1 of the next block */
            for (int y = j0; y < j1 && y < h; y++) {
                const int t = y - j0;
                const size_t pi = t == 0 ? (size_t)(L - 1) * S : (size_t)(t - 1) * S;
                const float *pk = (t == 0 ? PKc : PKn) + pi, *pp = (t == 0 ? PPc : PPn) + pi;
                float *ok = okey + (size_t)y * os + xs, *op = HP ? opay + (size_t)y * os + xs : nullptr;
                if (MX) sel_row<C_MAX, false>(SK + (size_t)t * S, pk, ok, nullptr, nullptr, nullptr, sw);
                else sel_row<C_GE, HP>(SK + (size_t)t * S, pk, ok, SP + (size_t)t * S, pp, op, sw);
            }
            float *t = PKc;
            PKc = PKn;
            PKn = t;
            t = PPc;
            PPc = PPn;
            PPn = t;
        }
    }
}

/* dst[c * ds + r] = src[r * ss + c] for r < rows, c < cols */
#if SHARP_ISA_LEVEL == 1 || SHARP_ISA_LEVEL == 2
static inline void tr8x8(const float *s, size_t ss, float *d, size_t ds)
{
    const __m256 r0 = _mm256_loadu_ps(s), r1 = _mm256_loadu_ps(s + ss), r2 = _mm256_loadu_ps(s + 2 * ss),
                 r3 = _mm256_loadu_ps(s + 3 * ss), r4 = _mm256_loadu_ps(s + 4 * ss), r5 = _mm256_loadu_ps(s + 5 * ss),
                 r6 = _mm256_loadu_ps(s + 6 * ss), r7 = _mm256_loadu_ps(s + 7 * ss);
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1), t2 = _mm256_unpacklo_ps(r2, r3),
                 t3 = _mm256_unpackhi_ps(r2, r3), t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5),
                 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0)),
                 u1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2)),
                 u2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0)),
                 u3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2)),
                 u4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0)),
                 u5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2)),
                 u6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0)),
                 u7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    _mm256_storeu_ps(d, _mm256_permute2f128_ps(u0, u4, 0x20));
    _mm256_storeu_ps(d + ds, _mm256_permute2f128_ps(u1, u5, 0x20));
    _mm256_storeu_ps(d + 2 * ds, _mm256_permute2f128_ps(u2, u6, 0x20));
    _mm256_storeu_ps(d + 3 * ds, _mm256_permute2f128_ps(u3, u7, 0x20));
    _mm256_storeu_ps(d + 4 * ds, _mm256_permute2f128_ps(u0, u4, 0x31));
    _mm256_storeu_ps(d + 5 * ds, _mm256_permute2f128_ps(u1, u5, 0x31));
    _mm256_storeu_ps(d + 6 * ds, _mm256_permute2f128_ps(u2, u6, 0x31));
    _mm256_storeu_ps(d + 7 * ds, _mm256_permute2f128_ps(u3, u7, 0x31));
}
#define SHARP_VO_TB 8
#elif SHARP_ISA_LEVEL == 3
static inline void tr4x4(const float *s, size_t ss, float *d, size_t ds)
{
    const float32x4x2_t ab = vtrnq_f32(vld1q_f32(s), vld1q_f32(s + ss));
    const float32x4x2_t cd = vtrnq_f32(vld1q_f32(s + 2 * ss), vld1q_f32(s + 3 * ss));
    vst1q_f32(d, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
    vst1q_f32(d + ds, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
    vst1q_f32(d + 2 * ds, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
    vst1q_f32(d + 3 * ds, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
}
#define SHARP_VO_TB 4
#else
#define SHARP_VO_TB 8
#endif

static void transpose(const float *src, int cols, int rows, size_t ss, float *dst, size_t ds)
{
    const int B = SHARP_VO_TB;
    int r0 = 0;
    for (; r0 + B <= rows; r0 += B) {
        int c0 = 0;
        for (; c0 + B <= cols; c0 += B) {
            const float *s = src + (size_t)r0 * ss + c0;
            float *d = dst + (size_t)c0 * ds + r0;
#if SHARP_ISA_LEVEL == 1 || SHARP_ISA_LEVEL == 2
            tr8x8(s, ss, d, ds);
#elif SHARP_ISA_LEVEL == 3
            tr4x4(s, ss, d, ds);
#else
            for (int i = 0; i < B; i++)
                for (int j = 0; j < B; j++) d[(size_t)j * ds + i] = s[(size_t)i * ss + j];
#endif
        }
        for (; c0 < cols; c0++)
            for (int i = 0; i < B; i++) dst[(size_t)c0 * ds + r0 + i] = src[(size_t)(r0 + i) * ss + c0];
    }
    for (; r0 < rows; r0++)
        for (int c = 0; c < cols; c++) dst[(size_t)c * ds + r0] = src[(size_t)r0 * ss + c];
}
#undef SHARP_VO_TB

/* rows of the row pass handled together: transposed into an RS-wide strip, they become RS lanes of the
 * column pass. The column pass of the image proper uses strips of CS floats. */
/* Measured on Zen 5 (2048 x 1366, r 4, one core): RS 16 and 8 ran the arg-max with payload in 7-9 ms on
 * AVX2 and AVX-512, RS 32 in 10-17 ms on AVX-512 (its four w x RS strips no longer fit in L2); CS 128 to
 * 512 were within noise. */
#ifndef SHARP_VO_RS
#define SHARP_VO_RS (VN >= 4 ? 16 : 8)
#endif
#ifndef SHARP_VO_CS
#define SHARP_VO_CS 256
#endif
enum { RS = SHARP_VO_RS, CS = SHARP_VO_CS };

/* the row pass: the same running arg-max along each row (C_GE / C_GT / C_GE with or without payload) */
template <bool HP>
static void rows_pass(const float *key, const float *pay, int w, int h, int r, float *okey, float *opay, float *scr)
{
    const size_t TS = (size_t)w * RS;
    float *Tk = scr, *Tp = Tk + TS, *Ok = Tp + TS, *Op = Ok + TS, *cs = Op + TS;
    for (int y0 = 0; y0 < h; y0 += RS) {
        const int rs = imin(RS, h - y0);
        transpose(key + (size_t)y0 * w, w, rs, (size_t)w, Tk, RS);
        if (HP) transpose(pay + (size_t)y0 * w, w, rs, (size_t)w, Tp, RS);
        cols_pass<HP, false>(Tk, Tp, rs, w, RS, r, Ok, Op, RS, cs, RS);
        transpose(Ok, rs, w, RS, okey + (size_t)y0 * w, (size_t)w);
        if (HP) transpose(Op, rs, w, RS, opay + (size_t)y0 * w, (size_t)w);
    }
}

static size_t v_argmax_scratch(int w, int, int r)
{
    const size_t a = (size_t)4 * w * RS + cols_scratch(r, RS), b = cols_scratch(r, CS);
    return a > b ? a : b;
}

static void v_argmax2d(const float *key, const float *pay, int w, int h, int r, float *okey, float *opay, float *mid,
                       float *mid_pay, float *scratch)
{
    if (pay) {
        rows_pass<true>(key, pay, w, h, r, mid, mid_pay, scratch);
        cols_pass<true, false>(mid, mid_pay, w, h, (size_t)w, r, okey, opay, (size_t)w, scratch, CS);
    } else {
        rows_pass<false>(key, nullptr, w, h, r, mid, nullptr, scratch);
        cols_pass<false, true>(mid, nullptr, w, h, (size_t)w, r, okey, nullptr, (size_t)w, scratch, CS);
    }
}

/* ------------------------------------------------------------------ weighted NCC sums (burst tracker) */

#if SHARP_ISA_LEVEL == 0
/* the scalar path: the sums of one window at a time, in the tracker's original order */
static void v_ncc_block(const float *img, ptrdiff_t istride, const float *wt, const float *w, int tw, int th, int n,
                        double *c, double *si, double *si2)
{
    for (int p = 0; p < n; p++) {
        double dc = 0, ds1 = 0, ds2 = 0;
        for (int j = 0; j < th; j++) {
            const float *ir = img + (ptrdiff_t)j * istride + p, *wr = w + (ptrdiff_t)j * tw,
                        *tr = wt + (ptrdiff_t)j * tw;
            float cc = 0, s1 = 0, s2 = 0;
            for (int i = 0; i < tw; i++) {
                float v = ir[i];
                cc += tr[i] * v;
                float wv = wr[i] * v;
                s1 += wv;
                s2 += wv * v;
            }
            dc += cc;
            ds1 += s1;
            ds2 += s2;
        }
        c[p] = dc;
        si[p] = ds1;
        si2[p] = ds2;
    }
}
#else
/* One vector lane is one window: lane l holds the sums of the window at column p + l and runs exactly the
 * scalar sequence (the row sums cc, s1, s2 in float, in the order of the template columns, then added to the
 * double sums row by row), so the results equal the scalar path's bit for bit. NB vectors of windows go through
 * the template together, to hide the latency of the add chains. The lanes past the last window read the
 * padding of the image (SHARP_NCC_PAD floats) and are dropped. */
template <int NB>
static inline void ncc_vec(const float *img, ptrdiff_t istride, const float *wt, const float *w, int tw, int th, int n,
                           double *c, double *si, double *si2)
{
    const int L = NB * VN;
    double ac[L], as1[L], as2[L];
    for (int l = 0; l < L; l++) ac[l] = as1[l] = as2[l] = 0;
    for (int j = 0; j < th; j++) {
        const float *ir = img + (ptrdiff_t)j * istride, *wr = w + (ptrdiff_t)j * tw, *tr = wt + (ptrdiff_t)j * tw;
        VF cc[NB], s1[NB], s2[NB];
        for (int u = 0; u < NB; u++) cc[u] = s1[u] = s2[u] = VF::zero();
        for (int i = 0; i < tw; i++) {
            const VF t = VF::set1(tr[i]), wv0 = VF::set1(wr[i]);
            for (int u = 0; u < NB; u++) {
                const VF v = VF::load(ir + i + u * VN);
                cc[u] = cc[u] + t * v;
                const VF wv = wv0 * v;
                s1[u] = s1[u] + wv;
                s2[u] = s2[u] + wv * v;
            }
        }
        float fc[L], f1[L], f2[L];
        for (int u = 0; u < NB; u++) {
            cc[u].store(fc + u * VN);
            s1[u].store(f1 + u * VN);
            s2[u].store(f2 + u * VN);
        }
        for (int l = 0; l < L; l++) {
            ac[l] += fc[l];
            as1[l] += f1[l];
            as2[l] += f2[l];
        }
    }
    for (int l = 0; l < n; l++) {
        c[l] = ac[l];
        si[l] = as1[l];
        si2[l] = as2[l];
    }
}

#ifndef SHARP_NCC_NB
#define SHARP_NCC_NB 3
#endif
static void v_ncc_block(const float *img, ptrdiff_t istride, const float *wt, const float *w, int tw, int th, int n,
                        double *c, double *si, double *si2)
{
    static_assert(SHARP_NCC_NB >= 1 && SHARP_NCC_NB <= 3 && 3 * VN <= SHARP_NCC_PAD, "see SHARP_NCC_PAD");
    const int B = SHARP_NCC_NB * VN;
    int p = 0;
    for (; p + B <= n; p += B) ncc_vec<SHARP_NCC_NB>(img + p, istride, wt, w, tw, th, B, c + p, si + p, si2 + p);
    /* the rest, fewer than NB vectors: as many vectors as it needs (the lanes past n read the padding) */
    const int r = n - p;
    if (r <= 0) return;
#if SHARP_NCC_NB >= 3
    if (r > 2 * VN) {
        ncc_vec<3>(img + p, istride, wt, w, tw, th, r, c + p, si + p, si2 + p);
        return;
    }
#endif
#if SHARP_NCC_NB >= 2
    if (r > VN) {
        ncc_vec<2>(img + p, istride, wt, w, tw, th, r, c + p, si + p, si2 + p);
        return;
    }
#endif
    ncc_vec<1>(img + p, istride, wt, w, tw, th, r, c + p, si + p, si2 + p);
}
#endif

const VecOps &vecops_table()
{
    static const VecOps t = {&v_conv_h,    &v_conv_v,   &v_sqsum2,         &v_neg,
                             &v_rr_select, &v_argmax2d, &v_argmax_scratch, &v_ncc_block};
    return t;
}

} // namespace SHARP_ISA_NS
} // namespace sharp
