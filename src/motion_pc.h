/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Phase-correlation helpers shared by Block Vectors (motion.cpp) and Point Trails (klt.cpp). */
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sharp_motion {

struct Peak {
    int dx, dy;
};

/* w2 x h2 floats: the 2 x 2 mean of a uint8 grey image (row stride `stride` bytes, may be negative) */
std::vector<float> reduce2(const uint8_t *a, ptrdiff_t stride, int w2, int h2);

/* the k strongest separated peaks (13 x 13 px apart) of the phase correlation of A and B (w x h floats,
 * Hann window): the shift dx, dy of the content from A to B, in px, best first */
std::vector<Peak> pc_peaks(const std::vector<float> &A, const std::vector<float> &B, int w, int h, int k);

} // namespace sharp_motion
