/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the kernels (see kernels_impl.inl, simd.h). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#include "kernels_impl.inl"
#if !SHARP_KERNEL_DEBUG && !SHARP_KERNEL_MASK
namespace sharp {
namespace isa_scalar {
const KernelTable *table()
{
    static const KernelTable t = {&measure_crop, &u8_to_f32, &measure_dbg, &measure_mask, &measure_mask_dbg};
    return &t;
}
} // namespace isa_scalar
} // namespace sharp
#endif
