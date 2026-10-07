/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Gated Cross (Spike S2): internal types shared by rawcross.cpp and per-ISA kernels. */
#pragma once
#include "sharp/rawcross.h"
#include <cstddef>
#include <cstdint>

namespace sharp {

struct RawCrossJob {
    const uint16_t *win;
    ptrdiff_t stride;
    int H, W;
    int pr[4], pc[4];
    double black[4];
    double mean[4];
    const ic_box *zone;
    const uint8_t *mask;
    ptrdiff_t stride_mask;
    float *scratch;
};

struct RawCrossSums {
    double s_ref = 0.0;
    double s_b2 = 0.0;
    double n_ref = 0.0;
    double n_b2 = 0.0;
    double w2 = 0.0;
    double w4 = 0.0;
    double sum_w4_mask = 0.0;
    int mask_px = 0;
    int fallback = 1;
    double fft_ms = 0.0;
};

static inline size_t rawcross_scratch_floats(int H, int W)
{
    const size_t H_s = (size_t)H;
    const size_t W_s = (size_t)W;
    const size_t W_r2c = W_s / 2 + 1;
    const size_t real_plane = H_s * W_s;
    const size_t complex_plane = 2 * H_s * W_r2c;
    return 5 * real_plane + 4 * complex_plane + H_s + W_s;
}

typedef void (*raw_cross_kernel_fn)(const RawCrossJob &job, RawCrossSums &out);

namespace isa_scalar {
void raw_cross_kernel(const RawCrossJob &job, RawCrossSums &out);
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
void raw_cross_kernel(const RawCrossJob &job, RawCrossSums &out);
}
namespace isa_avx512 {
void raw_cross_kernel(const RawCrossJob &job, RawCrossSums &out);
}
#endif

} // namespace sharp
