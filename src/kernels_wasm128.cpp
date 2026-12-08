/* SPDX-License-Identifier: GPL-3.0-or-later */
/* WebAssembly SIMD128 instantiation of the kernels (see kernels_impl.inl, simd.h): an Emscripten build with -msimd128
 * runs these in place of the scalar kernels (api_measure.cpp table_for). */
#define SHARP_ISA_LEVEL 4
#define SHARP_ISA_NS isa_wasm128
#include "kernels_impl.inl"
#if !SHARP_KERNEL_DEBUG && !SHARP_KERNEL_MASK
namespace sharp {
namespace isa_wasm128 {
const KernelTable *table()
{
    static const KernelTable t = {&measure_crop, &u8_to_f32, &measure_dbg, &measure_mask, &measure_mask_dbg};
    return &t;
}
} // namespace isa_wasm128
} // namespace sharp
#endif
