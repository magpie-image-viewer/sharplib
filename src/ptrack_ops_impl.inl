/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The Point Runner's cross-correlation kernel (see ptrack_ops.h). Included by ptrack_ops_<isa>.cpp with
 * SHARP_ISA_LEVEL and SHARP_ISA_NS set. Integer products and sums only, so every path is exact and equal.
 * The vector paths keep 8 windows (dx .. dx + 7) in 8 accumulators and load each template chunk once for
 * them; pmaddwd multiplies int16 pairs and adds neighbours into int32 lanes. */
#include "ptrack_ops.h"

#if SHARP_ISA_LEVEL == 1 || SHARP_ISA_LEVEL == 2
#include <immintrin.h>
#endif

namespace sharp {
namespace SHARP_ISA_NS {

#if SHARP_ISA_LEVEL == 2
typedef __m512i PtV;
static const int PT_L = 32; // int16 lanes
static inline PtV pt_zero() { return _mm512_setzero_si512(); }
static inline PtV pt_load(const int16_t *p) { return _mm512_loadu_si512((const void *)p); }
static inline PtV pt_madd(PtV acc, PtV a, PtV b) { return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b)); }
static inline int32_t pt_hsum(PtV v) { return _mm512_reduce_add_epi32(v); }
#elif SHARP_ISA_LEVEL == 1
typedef __m256i PtV;
static const int PT_L = 16;
static inline PtV pt_zero() { return _mm256_setzero_si256(); }
static inline PtV pt_load(const int16_t *p) { return _mm256_loadu_si256((const __m256i *)p); }
static inline PtV pt_madd(PtV acc, PtV a, PtV b) { return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b)); }
static inline int32_t pt_hsum(PtV v)
{
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
}
#endif

static void k_xcorr(const int16_t *reg, ptrdiff_t rs, const int16_t *t, int s, int ny, int nx, int32_t *out,
                    ptrdiff_t os)
{
#if SHARP_ISA_LEVEL == 1 || SHARP_ISA_LEVEL == 2
    for (int dy = 0; dy < ny; dy++) {
        for (int dx = 0; dx < nx; dx += 8) {
            PtV a0 = pt_zero(), a1 = pt_zero(), a2 = pt_zero(), a3 = pt_zero();
            PtV a4 = pt_zero(), a5 = pt_zero(), a6 = pt_zero(), a7 = pt_zero();
            for (int ty = 0; ty < s; ty++) {
                const int16_t *r = reg + (ptrdiff_t)(dy + ty) * rs + dx;
                const int16_t *tr = t + (ptrdiff_t)ty * s;
                for (int c = 0; c < s; c += PT_L) {
                    const PtV tv = pt_load(tr + c);
                    a0 = pt_madd(a0, pt_load(r + c), tv);
                    a1 = pt_madd(a1, pt_load(r + c + 1), tv);
                    a2 = pt_madd(a2, pt_load(r + c + 2), tv);
                    a3 = pt_madd(a3, pt_load(r + c + 3), tv);
                    a4 = pt_madd(a4, pt_load(r + c + 4), tv);
                    a5 = pt_madd(a5, pt_load(r + c + 5), tv);
                    a6 = pt_madd(a6, pt_load(r + c + 6), tv);
                    a7 = pt_madd(a7, pt_load(r + c + 7), tv);
                }
            }
            int32_t *o = out + (ptrdiff_t)dy * os + dx;
            o[0] = pt_hsum(a0);
            o[1] = pt_hsum(a1);
            o[2] = pt_hsum(a2);
            o[3] = pt_hsum(a3);
            o[4] = pt_hsum(a4);
            o[5] = pt_hsum(a5);
            o[6] = pt_hsum(a6);
            o[7] = pt_hsum(a7);
        }
    }
#else
    for (int dy = 0; dy < ny; dy++) {
        for (int dx = 0; dx < nx; dx++) {
            int32_t acc = 0;
            for (int ty = 0; ty < s; ty++) {
                const int16_t *r = reg + (ptrdiff_t)(dy + ty) * rs + dx;
                const int16_t *tr = t + (ptrdiff_t)ty * s;
                int32_t a = 0;
                for (int x = 0; x < s; x++) a += (int32_t)r[x] * (int32_t)tr[x];
                acc += a;
            }
            out[(ptrdiff_t)dy * os + dx] = acc;
        }
    }
#endif
}

const PtrackOps &ptrack_ops_table()
{
    static const PtrackOps t = {&k_xcorr};
    return t;
}

} // namespace SHARP_ISA_NS
} // namespace sharp
