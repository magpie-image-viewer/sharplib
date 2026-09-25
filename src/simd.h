/* Minimal float SIMD abstraction for the sharpness kernels.
 *
 * Each ISA translation unit (kernels_scalar.cpp, kernels_avx2.cpp, kernels_avx512.cpp) defines
 * SHARP_ISA_LEVEL before including this header, and the header selects a vector type of width
 * VF::N: 1 (scalar), 8 (AVX2) or 16 (AVX-512). The kernels are written once against this type
 * (kernels_impl.inl), so every path performs the same per-lane operations in the same order: no
 * fused multiply-add is ever emitted (mul and add are separate intrinsics; the scalar build uses
 * -ffp-contract=off / MSVC /fp:precise), so element-wise results are bit-identical across paths.
 * Only horizontal reductions (sums over many pixels) differ in summation order.
 */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cfloat>

#ifndef SHARP_ISA_LEVEL
#define SHARP_ISA_LEVEL 0
#endif

#if SHARP_ISA_LEVEL >= 1
#include <immintrin.h>
#endif

namespace sharp {

#if SHARP_ISA_LEVEL == 2
/* ---------------------------------------------------------------- AVX-512 (F/BW/VL/DQ) */
struct VF {
    static constexpr int N = 16;
    __m512 v;
    VF() = default;
    explicit VF(__m512 x) : v(x) {}
    static VF set1(float a) { return VF(_mm512_set1_ps(a)); }
    static VF zero() { return VF(_mm512_setzero_ps()); }
    static VF load(const float *p) { return VF(_mm512_loadu_ps(p)); }
    static VF load_u8(const uint8_t *p) {
        return VF(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p))));
    }
    void store(float *p) const { _mm512_storeu_ps(p, v); }
    static VF loadn(const float *p, int n) { return VF(_mm512_maskz_loadu_ps((__mmask16)((1u << n) - 1u), p)); }
    void storen(float *p, int n) const { _mm512_mask_storeu_ps(p, (__mmask16)((1u << n) - 1u), v); }
    static VF loadn_u8(const uint8_t *p, int n) {
        return VF(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8((__mmask16)((1u << n) - 1u), p))));
    }
};
typedef __mmask16 VM;
static inline VF operator+(VF a, VF b) { return VF(_mm512_add_ps(a.v, b.v)); }
static inline VF operator-(VF a, VF b) { return VF(_mm512_sub_ps(a.v, b.v)); }
static inline VF operator*(VF a, VF b) { return VF(_mm512_mul_ps(a.v, b.v)); }
static inline VF operator/(VF a, VF b) { return VF(_mm512_div_ps(a.v, b.v)); }
static inline VF vmax(VF a, VF b) { return VF(_mm512_max_ps(a.v, b.v)); }
static inline VF vmin(VF a, VF b) { return VF(_mm512_min_ps(a.v, b.v)); }
static inline VF vsqrt(VF a) { return VF(_mm512_sqrt_ps(a.v)); }
static inline VF vabs(VF a) { return VF(_mm512_abs_ps(a.v)); }
static inline VM cmp_ge(VF a, VF b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_GE_OQ); }
static inline VM cmp_gt(VF a, VF b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_GT_OQ); }
static inline VM cmp_lt(VF a, VF b) { return _mm512_cmp_ps_mask(a.v, b.v, _CMP_LT_OQ); }
static inline VM mand(VM a, VM b) { return (VM)(a & b); }
static inline VM mor(VM a, VM b) { return (VM)(a | b); }
static inline VM mandnot(VM a, VM b) { return (VM)(a & ~b); }   /* a and not b */
static inline uint32_t mbits(VM m) { return (uint32_t)m; }
static inline VF blend(VM m, VF a, VF b) { return VF(_mm512_mask_blend_ps(m, a.v, b.v)); }   /* m ? b : a */
static inline float hsum(VF a) { return _mm512_reduce_add_ps(a.v); }
static inline float hmax(VF a) { return _mm512_reduce_max_ps(a.v); }
static inline void mask_store(float *p, VM m, VF a) { _mm512_mask_storeu_ps(p, m, a.v); }
static inline int popcnt32(uint32_t x) { return _mm_popcnt_u32(x); }

#elif SHARP_ISA_LEVEL == 1
/* ---------------------------------------------------------------- AVX2 (no FMA used) */
struct VF {
    static constexpr int N = 8;
    __m256 v;
    VF() = default;
    explicit VF(__m256 x) : v(x) {}
    static VF set1(float a) { return VF(_mm256_set1_ps(a)); }
    static VF zero() { return VF(_mm256_setzero_ps()); }
    static VF load(const float *p) { return VF(_mm256_loadu_ps(p)); }
    static VF load_u8(const uint8_t *p) {
        return VF(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p))));
    }
    void store(float *p) const { _mm256_storeu_ps(p, v); }
    static __m256i nmask(int n) {
        static const int32_t t[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
        return _mm256_loadu_si256((const __m256i *)(t + 8 - n));
    }
    static VF loadn(const float *p, int n) { return VF(_mm256_maskload_ps(p, nmask(n))); }
    void storen(float *p, int n) const { _mm256_maskstore_ps(p, nmask(n), v); }
    static VF loadn_u8(const uint8_t *p, int n) {
        uint8_t t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        memcpy(t, p, (size_t)n);
        return load_u8(t);
    }
};
typedef __m256 VM;
static inline VF operator+(VF a, VF b) { return VF(_mm256_add_ps(a.v, b.v)); }
static inline VF operator-(VF a, VF b) { return VF(_mm256_sub_ps(a.v, b.v)); }
static inline VF operator*(VF a, VF b) { return VF(_mm256_mul_ps(a.v, b.v)); }
static inline VF operator/(VF a, VF b) { return VF(_mm256_div_ps(a.v, b.v)); }
static inline VF vmax(VF a, VF b) { return VF(_mm256_max_ps(a.v, b.v)); }
static inline VF vmin(VF a, VF b) { return VF(_mm256_min_ps(a.v, b.v)); }
static inline VF vsqrt(VF a) { return VF(_mm256_sqrt_ps(a.v)); }
static inline VF vabs(VF a) { return VF(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)); }
static inline VM cmp_ge(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ); }
static inline VM cmp_gt(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ); }
static inline VM cmp_lt(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ); }
static inline VM mand(VM a, VM b) { return _mm256_and_ps(a, b); }
static inline VM mor(VM a, VM b) { return _mm256_or_ps(a, b); }
static inline VM mandnot(VM a, VM b) { return _mm256_andnot_ps(b, a); }
static inline uint32_t mbits(VM m) { return (uint32_t)_mm256_movemask_ps(m); }
static inline VF blend(VM m, VF a, VF b) { return VF(_mm256_blendv_ps(a.v, b.v, m)); }
static inline float hsum(VF a) {
    __m128 lo = _mm256_castps256_ps128(a.v), hi = _mm256_extractf128_ps(a.v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
static inline float hmax(VF a) {
    __m128 lo = _mm256_castps256_ps128(a.v), hi = _mm256_extractf128_ps(a.v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
static inline void mask_store(float *p, VM m, VF a) { _mm256_maskstore_ps(p, _mm256_castps_si256(m), a.v); }
static inline int popcnt32(uint32_t x) { return _mm_popcnt_u32(x); }

#else
/* ---------------------------------------------------------------- portable scalar */
struct VF {
    static constexpr int N = 1;
    float v;
    VF() = default;
    explicit VF(float x) : v(x) {}
    static VF set1(float a) { return VF(a); }
    static VF zero() { return VF(0.0f); }
    static VF load(const float *p) { return VF(*p); }
    static VF load_u8(const uint8_t *p) { return VF((float)*p); }
    void store(float *p) const { *p = v; }
    static VF loadn(const float *p, int) { return VF(*p); }
    void storen(float *p, int) const { *p = v; }
    static VF loadn_u8(const uint8_t *p, int) { return VF((float)*p); }
};
typedef bool VM;
static inline VF operator+(VF a, VF b) { return VF(a.v + b.v); }
static inline VF operator-(VF a, VF b) { return VF(a.v - b.v); }
static inline VF operator*(VF a, VF b) { return VF(a.v * b.v); }
static inline VF operator/(VF a, VF b) { return VF(a.v / b.v); }
static inline VF vmax(VF a, VF b) { return VF(b.v > a.v ? b.v : a.v); }
static inline VF vmin(VF a, VF b) { return VF(b.v < a.v ? b.v : a.v); }
static inline VF vsqrt(VF a) { return VF(std::sqrt(a.v)); }
static inline VF vabs(VF a) { return VF(std::fabs(a.v)); }
static inline VM cmp_ge(VF a, VF b) { return a.v >= b.v; }
static inline VM cmp_gt(VF a, VF b) { return a.v > b.v; }
static inline VM cmp_lt(VF a, VF b) { return a.v < b.v; }
static inline VM mand(VM a, VM b) { return a && b; }
static inline VM mor(VM a, VM b) { return a || b; }
static inline VM mandnot(VM a, VM b) { return a && !b; }
static inline uint32_t mbits(VM m) { return m ? 1u : 0u; }
static inline VF blend(VM m, VF a, VF b) { return m ? b : a; }
static inline float hsum(VF a) { return a.v; }
static inline float hmax(VF a) { return a.v; }
static inline void mask_store(float *p, VM m, VF a) { if (m) *p = a.v; }
static inline int popcnt32(uint32_t x) { int c = 0; while (x) { c += (int)(x & 1u); x >>= 1; } return c; }
#endif

} // namespace sharp
