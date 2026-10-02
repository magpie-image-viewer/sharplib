/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx2 instantiation of the kernels (see kernels_impl.inl, simd.h). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#include "kernels_impl.inl"
#if !SHARP_KERNEL_DEBUG && !SHARP_KERNEL_MASK
namespace sharp {
namespace isa_avx2 {
const KernelTable *table()
{
    static const KernelTable t = {&measure_crop, &u8_to_f32, &measure_dbg, &measure_mask, &measure_mask_dbg};
    return &t;
}
} // namespace isa_avx2
} // namespace sharp
#endif
