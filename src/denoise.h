/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW denoiser (experimental): types shared by denoise.cpp and the per-ISA filter (denoise_impl.inl). */
#pragma once
#include "sharp.h"
#include <cstddef>
#include <cstdint>

namespace sharp {

struct DnJob {
    const uint16_t *win;
    ptrdiff_t stride;        /* elements */
    int H, W;                /* even, >= 64 */
    int red_row, red_col;
    double black[4], gain[4], ob_var[4];   /* R, G1, G2, B */
    double a;                /* a(ISO) */
    sharp_dn_params par;
    int threads;             /* >= 1 */
    float *out;
    ptrdiff_t out_stride;
};

struct DnResult {
    int tiles_x = 0, tiles_y = 0;
    double kappa = 0, kappa_used = 0;
    double ring_p[16], ring_c[16], ring_c12[16], ring_w[16];
    double stats_ms = 0, filter_ms = 0;
};

typedef void (*dn_fn)(const DnJob &job, DnResult &res);

namespace isa_scalar {
void raw_denoise(const DnJob &job, DnResult &res);
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
void raw_denoise(const DnJob &job, DnResult &res);
}
namespace isa_avx512 {
void raw_denoise(const DnJob &job, DnResult &res);
}
#endif

} // namespace sharp
