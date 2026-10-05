/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Phase-correlation helpers shared by Block Vectors (motion.cpp) and Point Trails (klt_core.cpp). */
#pragma once
#include <cstddef>
#include <complex>
#include <cstdint>
#include <vector>

#include <imgcore/pool.hpp>

namespace sharp_motion {

struct Peak {
    int dx, dy;
};

/* a sub-pixel peak of a phase-correlation surface: the shift dx, dy of the content from A to B, in px, and its z-score */
struct SubPeak {
    float dx, dy, z;
};

/* the spectrum of a frame prepared for phase correlation (mean removed, Hann window, r2c transform) */
struct Spectrum {
    int w = 0, h = 0;
    std::vector<std::complex<float>> F; // h x (w / 2 + 1)
};

/* w2 x h2 floats: the 2 x 2 mean of a uint8 grey image (row stride `stride` bytes, may be negative) */
std::vector<float> reduce2(const uint8_t *a, ptrdiff_t stride, int w2, int h2);

/* the k strongest separated peaks (13 x 13 px apart) of the phase correlation of A and B (w x h floats,
 * Hann window): the shift dx, dy of the content from A to B, in px, best first */
std::vector<Peak> pc_peaks(const std::vector<float> &A, const std::vector<float> &B, int w, int h, int k);

/* the spectrum of A (w x h floats). pool (optional): the windowing and the transform run on its workers (the result
 * is the same); total (optional): the exact sum of A when the caller knows it, which saves the sequential sum */
Spectrum pc_spectrum(const std::vector<float> &A, int w, int h, ic::Pool *pool = nullptr,
                     const double *total = nullptr);

/* the phase-correlation surface (h x w floats) of two spectra of one size; the cross spectrum is divided by
 * |cross| + eps_abs + eps_rel x max |cross| */
std::vector<float> pc_surface(const Spectrum &A, const Spectrum &B, float eps_abs, float eps_rel,
                              ic::Pool *pool = nullptr);

/* the k strongest separated peaks of a surface from pc_surface, sub-pixel, best first (fewer when the surface is
 * exhausted) */
std::vector<SubPeak> pc_peaks_sub(const std::vector<float> &c, int w, int h, int k);

} // namespace sharp_motion
