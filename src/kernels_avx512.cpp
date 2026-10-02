/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the kernels (see kernels_impl.inl, simd.h). */
#if SHARP_AVX512_YMM
#define SHARP_ISA_LEVEL 1     /* experiment: 256-bit vectors on the AVX-512 unit */
#else
#define SHARP_ISA_LEVEL 2
#endif
#define SHARP_ISA_NS isa_avx512
#include "kernels_impl.inl"
#if !SHARP_KERNEL_DEBUG && !SHARP_KERNEL_MASK
namespace sharp {
namespace isa_avx512 {
const KernelTable *table()
{
    static const KernelTable t = {&measure_crop, &u8_to_f32, &measure_dbg, &measure_mask, &measure_mask_dbg};
    return &t;
}
} // namespace isa_avx512
} // namespace sharp
#endif
