/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Minimal float SIMD abstraction for the sharpness kernels.
 *
 * Each ISA translation unit (kernels_scalar.cpp, kernels_avx2.cpp, kernels_avx512.cpp) defines
 * SHARP_ISA_LEVEL before including this header, and the header selects a vector type of width
 * VF::N: 1 (scalar), 8 (AVX2) or 16 (AVX-512). The kernels are written once against this type
 * (kernels_impl.inl), so every path performs the same per-lane operations in the same order. The
 * paths are not required to be bit-identical: horizontal reductions differ in summation order; the
 * tests check agreement within a tolerance. No unit contracts a * b + c into an FMA (-ffp-contract=off
 * after SHARP_AVX512_OPTS, src/fpcontract.h; tests/check_isa_symbols.py checks the binary).
 * SHARP_AVX512_YMM=1 builds the AVX-512 unit with the 256-bit type (AVX-512VL compress), for measuring
 * 512- against 256-bit vectors on double-pumped cores (Zen 4 / Zen 5 mobile).
 * SHARP_ISA_LEVEL 3 is NEON (AArch64, 4 lanes); only the image-map unit (vecops_neon.cpp) uses it so far.
 * SHARP_ISA_LEVEL 4 is WebAssembly SIMD128 (4 lanes): the measurement kernels of an Emscripten build with -msimd128
 * (kernels_wasm128*.cpp, SHARP_HAVE_WASM128), which then run in place of the scalar ones.
 * The image-map kernels (vecops_impl.inl) have no horizontal reduction and are bit-identical on every level.
 */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cfloat>

#ifndef SHARP_ISA_LEVEL
#define SHARP_ISA_LEVEL 0
#endif

#if SHARP_ISA_LEVEL == 1 || SHARP_ISA_LEVEL == 2
#include <immintrin.h>
#elif SHARP_ISA_LEVEL == 3
#include <arm_neon.h>
#elif SHARP_ISA_LEVEL == 4
#include <wasm_simd128.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

/* Everything here lives in the ISA's namespace (sharp::SHARP_ISA_NS, set by kernels_<isa>.cpp): VF and the
 * other types have a different definition per ISA level, and inline member functions of one name would
 * otherwise be one symbol, so a build that does not inline them (sanitizers, -O0) could call the wrong one. */
#ifndef SHARP_ISA_NS
#error "SHARP_ISA_NS must be defined before including simd.h"
#endif
namespace sharp {
namespace SHARP_ISA_NS {

/* index of the lowest set bit (x != 0) */
static inline int ctz32(uint32_t x)
{
#if defined(_MSC_VER)
    unsigned long i;
    _BitScanForward(&i, x);
    return (int)i;
#else
    return __builtin_ctz(x);
#endif
}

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
    static VF load_u8(const uint8_t *p)
    { return VF(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p)))); }
    void store(float *p) const { _mm512_storeu_ps(p, v); }
    static VF loadn(const float *p, int n) { return VF(_mm512_maskz_loadu_ps((__mmask16)((1u << n) - 1u), p)); }
    void storen(float *p, int n) const { _mm512_mask_storeu_ps(p, (__mmask16)((1u << n) - 1u), v); }
    static VF loadn_u8(const uint8_t *p, int n)
    { return VF(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8((__mmask16)((1u << n) - 1u), p)))); }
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
static inline VF vneg(VF a) { return VF(_mm512_xor_ps(a.v, _mm512_set1_ps(-0.0f))); }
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
/* lanes p[0], p[0], p[1], p[1], ..., p[7], p[7] (reads 8 floats) */
static inline VF dup_half(const float *p)
{
    const __m512i ix = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    return VF(_mm512_permutexvar_ps(ix, _mm512_castps256_ps512(_mm256_loadu_ps(p))));
}
static inline VM lanes_lt(int m) { return (VM)((1u << m) - 1u); }
/* append the lanes of k and v selected by m to dk / dv (each may receive N values); returns the count */
static inline int compress2(float *dk, float *dv, VM m, VF k, VF v)
{
    _mm512_storeu_ps(dk, _mm512_maskz_compress_ps(m, k.v));
    _mm512_storeu_ps(dv, _mm512_maskz_compress_ps(m, v.v));
    return _mm_popcnt_u32((uint32_t)m);
}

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
    static VF load_u8(const uint8_t *p)
    { return VF(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p)))); }
    void store(float *p) const { _mm256_storeu_ps(p, v); }
    static __m256i nmask(int n)
    {
        static const int32_t t[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
        return _mm256_loadu_si256((const __m256i *)(t + 8 - n));
    }
    static VF loadn(const float *p, int n) { return VF(_mm256_maskload_ps(p, nmask(n))); }
    void storen(float *p, int n) const { _mm256_maskstore_ps(p, nmask(n), v); }
    static VF loadn_u8(const uint8_t *p, int n)
    {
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
static inline VF vneg(VF a) { return VF(_mm256_xor_ps(a.v, _mm256_set1_ps(-0.0f))); }
static inline VM cmp_ge(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ); }
static inline VM cmp_gt(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ); }
static inline VM cmp_lt(VF a, VF b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ); }
static inline VM mand(VM a, VM b) { return _mm256_and_ps(a, b); }
static inline VM mor(VM a, VM b) { return _mm256_or_ps(a, b); }
static inline VM mandnot(VM a, VM b) { return _mm256_andnot_ps(b, a); }
static inline uint32_t mbits(VM m) { return (uint32_t)_mm256_movemask_ps(m); }
static inline VF blend(VM m, VF a, VF b) { return VF(_mm256_blendv_ps(a.v, b.v, m)); }
static inline float hsum(VF a)
{
    __m128 lo = _mm256_castps256_ps128(a.v), hi = _mm256_extractf128_ps(a.v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
static inline float hmax(VF a)
{
    __m128 lo = _mm256_castps256_ps128(a.v), hi = _mm256_extractf128_ps(a.v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
static inline void mask_store(float *p, VM m, VF a) { _mm256_maskstore_ps(p, _mm256_castps_si256(m), a.v); }
static inline int popcnt32(uint32_t x) { return _mm_popcnt_u32(x); }
/* lanes p[0], p[0], p[1], p[1], p[2], p[2], p[3], p[3] (reads 4 floats) */
static inline VF dup_half(const float *p)
{
    return VF(
        _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)));
}
static inline VM lanes_lt(int m) { return _mm256_castsi256_ps(VF::nmask(m)); }
static inline int compress2(float *dk, float *dv, VM m, VF k, VF v)
{
#if defined(__AVX512VL__)
    const __mmask8 b = (__mmask8)_mm256_movemask_ps(m);
    _mm256_storeu_ps(dk, _mm256_maskz_compress_ps(b, k.v));
    _mm256_storeu_ps(dv, _mm256_maskz_compress_ps(b, v.v));
    return _mm_popcnt_u32(b);
#endif
    alignas(32) float tk[8], tv[8];
    _mm256_store_ps(tk, k.v);
    _mm256_store_ps(tv, v.v);
    uint32_t bits = (uint32_t)_mm256_movemask_ps(m);
    int c = 0;
    while (bits) {
        int b = ctz32(bits);
        bits &= bits - 1u;
        dk[c] = tk[b];
        dv[c] = tv[b];
        c++;
    }
    return c;
}

#elif SHARP_ISA_LEVEL == 3
/* ---------------------------------------------------------------- NEON (AArch64 baseline). Comparisons are
 * ordered (false on NaN) as in C++; vmax / vmin keep the scalar path's operand choice (b > a ? b : a), and
 * vsqrt / vdiv are the IEEE operations, so element-wise results match the scalar path bit for bit. */
struct VF {
    static constexpr int N = 4;
    float32x4_t v;
    VF() = default;
    explicit VF(float32x4_t x) : v(x) {}
    static VF set1(float a) { return VF(vdupq_n_f32(a)); }
    static VF zero() { return VF(vdupq_n_f32(0.0f)); }
    static VF load(const float *p) { return VF(vld1q_f32(p)); }
    static VF load_u8(const uint8_t *p)
    {
        uint8_t t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        memcpy(t, p, 4);
        return VF(vcvtq_f32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vld1_u8(t))))));
    }
    void store(float *p) const { vst1q_f32(p, v); }
    static VF loadn(const float *p, int n)
    {
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        memcpy(t, p, sizeof(float) * (size_t)n);
        return load(t);
    }
    void storen(float *p, int n) const
    {
        float t[4];
        vst1q_f32(t, v);
        memcpy(p, t, sizeof(float) * (size_t)n);
    }
    static VF loadn_u8(const uint8_t *p, int n)
    {
        uint8_t t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        memcpy(t, p, (size_t)n);
        return load_u8(t);
    }
};
typedef uint32x4_t VM;
static inline VF operator+(VF a, VF b) { return VF(vaddq_f32(a.v, b.v)); }
static inline VF operator-(VF a, VF b) { return VF(vsubq_f32(a.v, b.v)); }
static inline VF operator*(VF a, VF b) { return VF(vmulq_f32(a.v, b.v)); }
static inline VF operator/(VF a, VF b) { return VF(vdivq_f32(a.v, b.v)); }
static inline VF vmax(VF a, VF b) { return VF(vbslq_f32(vcgtq_f32(b.v, a.v), b.v, a.v)); }
static inline VF vmin(VF a, VF b) { return VF(vbslq_f32(vcltq_f32(b.v, a.v), b.v, a.v)); }
static inline VF vsqrt(VF a) { return VF(vsqrtq_f32(a.v)); }
static inline VF vabs(VF a) { return VF(vabsq_f32(a.v)); }
static inline VF vneg(VF a) { return VF(vnegq_f32(a.v)); }
static inline VM cmp_ge(VF a, VF b) { return vcgeq_f32(a.v, b.v); }
static inline VM cmp_gt(VF a, VF b) { return vcgtq_f32(a.v, b.v); }
static inline VM cmp_lt(VF a, VF b) { return vcltq_f32(a.v, b.v); }
static inline VM mand(VM a, VM b) { return vandq_u32(a, b); }
static inline VM mor(VM a, VM b) { return vorrq_u32(a, b); }
static inline VM mandnot(VM a, VM b) { return vbicq_u32(a, b); }   /* a and not b */
static inline uint32_t mbits(VM m)
{
    static const int32_t sh[4] = {0, 1, 2, 3};
    return vaddvq_u32(vshlq_u32(vshrq_n_u32(m, 31), vld1q_s32(sh)));
}
static inline VF blend(VM m, VF a, VF b) { return VF(vbslq_f32(m, b.v, a.v)); }   /* m ? b : a */
static inline float hsum(VF a) { return vaddvq_f32(a.v); }
static inline float hmax(VF a) { return vmaxvq_f32(a.v); }
static inline void mask_store(float *p, VM m, VF a)
{
    float t[4];
    vst1q_f32(t, a.v);
    const uint32_t b = mbits(m);
    for (int i = 0; i < 4; i++)
        if (b >> i & 1u) p[i] = t[i];
}
static inline int popcnt32(uint32_t x)
{
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)((((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u) >> 24);
}
/* lanes p[0], p[0], p[1], p[1] (reads 2 floats) */
static inline VF dup_half(const float *p)
{
    const float32x2_t h = vld1_f32(p);
    return VF(vzip1q_f32(vcombine_f32(h, h), vcombine_f32(h, h)));
}
static inline VM lanes_lt(int m)
{
    static const uint32_t ix[4] = {0, 1, 2, 3};
    return vcltq_u32(vld1q_u32(ix), vdupq_n_u32((uint32_t)(m < 0 ? 0 : m)));
}
static inline int compress2(float *dk, float *dv, VM m, VF k, VF v)
{
    float tk[4], tv[4];
    vst1q_f32(tk, k.v);
    vst1q_f32(tv, v.v);
    uint32_t bits = mbits(m);
    int c = 0;
    while (bits) {
        int b = ctz32(bits);
        bits &= bits - 1u;
        dk[c] = tk[b];
        dv[c] = tv[b];
        c++;
    }
    return c;
}

#elif SHARP_ISA_LEVEL == 4
/* ---------------------------------------------------------------- WebAssembly SIMD128 (4 lanes; NEON as the template).
 * Comparisons are ordered (false on NaN) as in C++; pmax / pmin are (a < b ? b : a) and (b < a ? b : a), the scalar
 * path's operand choice; sqrt and div are the IEEE operations; there is no FMA. Element-wise results match the scalar
 * path bit for bit; hsum and hmax reduce in their own order, as the other vector paths do. */
struct VF {
    static constexpr int N = 4;
    v128_t v;
    VF() = default;
    explicit VF(v128_t x) : v(x) {}
    static VF set1(float a) { return VF(wasm_f32x4_splat(a)); }
    static VF zero() { return VF(wasm_f32x4_splat(0.0f)); }
    static VF load(const float *p) { return VF(wasm_v128_load(p)); }
    static VF load_u8(const uint8_t *p)
    {
        return VF(wasm_f32x4_convert_u32x4(
            wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(p)))));
    }
    void store(float *p) const { wasm_v128_store(p, v); }
    static VF loadn(const float *p, int n)
    {
        float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        memcpy(t, p, sizeof(float) * (size_t)n);
        return load(t);
    }
    void storen(float *p, int n) const
    {
        float t[4];
        wasm_v128_store(t, v);
        memcpy(p, t, sizeof(float) * (size_t)n);
    }
    static VF loadn_u8(const uint8_t *p, int n)
    {
        uint8_t t[4] = {0, 0, 0, 0};
        memcpy(t, p, (size_t)n);
        return load_u8(t);
    }
};
typedef v128_t VM;
static inline VF operator+(VF a, VF b) { return VF(wasm_f32x4_add(a.v, b.v)); }
static inline VF operator-(VF a, VF b) { return VF(wasm_f32x4_sub(a.v, b.v)); }
static inline VF operator*(VF a, VF b) { return VF(wasm_f32x4_mul(a.v, b.v)); }
static inline VF operator/(VF a, VF b) { return VF(wasm_f32x4_div(a.v, b.v)); }
static inline VF vmax(VF a, VF b) { return VF(wasm_f32x4_pmax(a.v, b.v)); }
static inline VF vmin(VF a, VF b) { return VF(wasm_f32x4_pmin(a.v, b.v)); }
static inline VF vsqrt(VF a) { return VF(wasm_f32x4_sqrt(a.v)); }
static inline VF vabs(VF a) { return VF(wasm_f32x4_abs(a.v)); }
static inline VF vneg(VF a) { return VF(wasm_f32x4_neg(a.v)); }
static inline VM cmp_ge(VF a, VF b) { return wasm_f32x4_ge(a.v, b.v); }
static inline VM cmp_gt(VF a, VF b) { return wasm_f32x4_gt(a.v, b.v); }
static inline VM cmp_lt(VF a, VF b) { return wasm_f32x4_lt(a.v, b.v); }
static inline VM mand(VM a, VM b) { return wasm_v128_and(a, b); }
static inline VM mor(VM a, VM b) { return wasm_v128_or(a, b); }
static inline VM mandnot(VM a, VM b) { return wasm_v128_andnot(a, b); }   /* a and not b */
static inline uint32_t mbits(VM m) { return (uint32_t)wasm_i32x4_bitmask(m); }
static inline VF blend(VM m, VF a, VF b) { return VF(wasm_v128_bitselect(b.v, a.v, m)); }   /* m ? b : a */
static inline float hsum(VF a)
{
    const v128_t s = wasm_f32x4_add(a.v, wasm_i32x4_shuffle(a.v, a.v, 2, 3, 2, 3));
    return wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1);
}
static inline float hmax(VF a)
{
    const v128_t s = wasm_f32x4_pmax(a.v, wasm_i32x4_shuffle(a.v, a.v, 2, 3, 2, 3));
    const float x = wasm_f32x4_extract_lane(s, 0), y = wasm_f32x4_extract_lane(s, 1);
    return y > x ? y : x;
}
static inline void mask_store(float *p, VM m, VF a)
{
    float t[4];
    wasm_v128_store(t, a.v);
    const uint32_t b = mbits(m);
    for (int i = 0; i < 4; i++)
        if (b >> i & 1u) p[i] = t[i];
}
static inline int popcnt32(uint32_t x) { return __builtin_popcount(x); }
/* lanes p[0], p[0], p[1], p[1] (reads 2 floats) */
static inline VF dup_half(const float *p)
{
    const v128_t h = wasm_v128_load64_zero(p);
    return VF(wasm_i32x4_shuffle(h, h, 0, 0, 1, 1));
}
static inline VM lanes_lt(int m)
{ return wasm_u32x4_lt(wasm_u32x4_make(0, 1, 2, 3), wasm_u32x4_splat((uint32_t)(m < 0 ? 0 : m))); }
static inline int compress2(float *dk, float *dv, VM m, VF k, VF v)
{
    float tk[4], tv[4];
    wasm_v128_store(tk, k.v);
    wasm_v128_store(tv, v.v);
    uint32_t bits = mbits(m);
    int c = 0;
    while (bits) {
        int b = ctz32(bits);
        bits &= bits - 1u;
        dk[c] = tk[b];
        dv[c] = tv[b];
        c++;
    }
    return c;
}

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
static inline VF vneg(VF a) { return VF(-a.v); }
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
static inline void mask_store(float *p, VM m, VF a)
{
    if (m) *p = a.v;
}
static inline int popcnt32(uint32_t x)
{
    int c = 0;
    while (x) {
        c += (int)(x & 1u);
        x >>= 1;
    }
    return c;
}
static inline VF dup_half(const float *p) { return VF(*p); }   /* unused with N == 1 */
static inline VM lanes_lt(int m) { return m > 0; }
static inline int compress2(float *dk, float *dv, VM m, VF k, VF v)
{
    dk[0] = k.v;
    dv[0] = v.v;
    return m ? 1 : 0;
}
#endif

} // namespace SHARP_ISA_NS
} // namespace sharp
