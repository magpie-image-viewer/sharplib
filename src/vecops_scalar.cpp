/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the image-map vector kernels (see vecops.h, vecops_impl.inl), and the run-time
 * selection of the table, which follows the measurement kernels' path (sharp_get_isa()). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#include "vecops_impl.inl"
#include "sharp.h"

namespace sharp {

const VecOps &vecops_for(int isa)
{
#if defined(SHARP_HAVE_X86)
    if (isa == SHARP_ISA_AVX512) return isa_avx512::vecops_table();
    if (isa == SHARP_ISA_AVX2) return isa_avx2::vecops_table();
#endif
#if defined(SHARP_HAVE_NEON)
    if (isa == SHARP_ISA_NEON) return isa_neon::vecops_table();
#endif
    return isa_scalar::vecops_table();
}

const VecOps &vecops()
{
    int32_t isa = 0;
    sharp_get_isa(&isa);
    return vecops_for(isa);
}

} // namespace sharp
