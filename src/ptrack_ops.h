/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Per-ISA kernel of the Point Runner (src/ptrack_core.cpp): the raw cross-correlation of a template with every
 * window of a region, in exact integer arithmetic, compiled once per ISA from ptrack_ops_impl.inl
 * (ptrack_ops_scalar.cpp, ptrack_ops_avx2.cpp, ptrack_ops_avx512.cpp) and selected at run time with the
 * measurement kernels' path (sharp_get_isa()). Every path gives the same integers. Raw pointers only: the ISA
 * units instantiate no standard-library templates (see vecops.h). */
#pragma once
#include <cstddef>
#include <cstdint>

namespace sharp {

struct PtrackOps {
    /* out[dy * ostride + dx] = sum over ty, tx < s of reg[(dy + ty) * rstride + dx + tx] * t[ty * s + tx], for dy <
     * ny and dx < nx. The values are grey levels 0..255 held as int16; s <= 160 keeps every sum inside int32.
     * nx is a multiple of 8 and s a multiple of 32; reg must be readable up to row ny + s - 2, column nx + s - 2. */
    void (*xcorr)(const int16_t *reg, ptrdiff_t rstride, const int16_t *t, int s, int ny, int nx, int32_t *out,
                  ptrdiff_t ostride);
};

const PtrackOps &ptrack_ops();
const PtrackOps &ptrack_ops_for(int isa);

namespace isa_scalar {
const PtrackOps &ptrack_ops_table();
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
const PtrackOps &ptrack_ops_table();
}
namespace isa_avx512 {
const PtrackOps &ptrack_ops_table();
}
#endif

} // namespace sharp
