/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the Point Runner kernel (see ptrack_ops.h, ptrack_ops_impl.inl), and the run-time
 * selection of the table, which follows the measurement kernels' path (sharp_get_isa()). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#include "ptrack_ops_impl.inl"
#include "sharp.h"

namespace sharp {

const PtrackOps &ptrack_ops_for(int isa)
{
#if defined(SHARP_HAVE_X86)
    if (isa == SHARP_ISA_AVX512) return isa_avx512::ptrack_ops_table();
    if (isa == SHARP_ISA_AVX2) return isa_avx2::ptrack_ops_table();
#endif
    return isa_scalar::ptrack_ops_table();
}

const PtrackOps &ptrack_ops()
{
    int32_t isa = 0;
    sharp_get_isa(&isa);
    return ptrack_ops_for(isa);
}

} // namespace sharp
