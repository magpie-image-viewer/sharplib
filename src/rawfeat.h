/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW luminance features: types shared by rawfeat.cpp and the per-ISA spectrum kernels (rawfeat_impl.inl). */
#pragma once
#include <cstddef>
#include <cstdint>

namespace sharp {

/* One window's transform job. H and W are even (>= 8); the four planes are H/2 x W/2. */
struct RawJob {
    const uint16_t *win;
    ptrdiff_t stride;        /* elements */
    int H, W;
    int red_row, red_col;    /* position of red in the top-left 2 x 2 */
    double black[4];         /* R, G1, G2, B */
    int threads;             /* plane transforms run on up to this many threads (1..4) */
    float *buf;              /* raw_buf_floats(H, W) floats of scratch */
};

/* Band sums of the cross-spectrum and what the noise model needs. */
struct RawSums {
    double s_ref = 0, s_b2 = 0;    /* sum of Re[(G1 + G2) conj(R + B)] over each band (full spectrum) */
    double n_ref = 0, n_b2 = 0;    /* cells of the full spectrum in each band */
    double mean[4] = {0, 0, 0, 0}; /* plane means above black, R, G1, G2, B */
    double w2 = 0;                 /* sum of the squared 2-D window */
    double fft_ms = 0;
};

/* scratch of a job: four H/2 x (W/2 / 2 + 1) complex planes, each transformed in place, plus 1D windows and phases */
static inline size_t raw_plane_ld(int W) { return 2 * ((size_t)(W / 2) / 2 + 1); }   /* floats per row */
static inline size_t raw_buf_floats(int H, int W)
{
    const size_t H2 = (size_t)(H / 2);
    const size_t ld = raw_plane_ld(W);
    const size_t ncol = (size_t)(W / 4 + 2);
    return 4 * H2 * ld + (size_t)H + (size_t)W + 2 * ncol + 64;
}

typedef void (*raw_spectrum_fn)(const RawJob &job, RawSums &out);

namespace isa_scalar {
void raw_spectrum(const RawJob &job, RawSums &out);
}
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 {
void raw_spectrum(const RawJob &job, RawSums &out);
}
namespace isa_avx512 {
void raw_spectrum(const RawJob &job, RawSums &out);
}
#endif

} // namespace sharp
