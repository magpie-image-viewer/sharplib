/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared declarations of the luma crop decoder modules (jpeg_luma_core.cpp, api_jpeg_luma.cpp). */
#pragma once
#include "internal.h"
#include <cstddef>
#include <cstdint>

namespace sharp {

static inline uint16_t be16(const uint8_t *p) { return (uint16_t)((p[0] << 8) | p[1]); }

/* the decoder, instantiated for T = float and T = uint8_t in jpeg_luma_core.cpp */
template <typename T>
int luma_crop(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, T *out, ptrdiff_t os);

} // namespace sharp
