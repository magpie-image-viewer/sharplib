/* avx2 instantiation of the kernels (see kernels_impl.inl, simd.h). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#include "kernels_impl.inl"
namespace sharp { namespace isa_avx2 {
const KernelTable *table()
{
    static const KernelTable t = { &measure_crop, &u8_to_f32 };
    return &t;
}
}}
