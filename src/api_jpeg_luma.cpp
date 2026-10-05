/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The luma crop decoder entry points (jpeg_luma_size, jpeg_luma_crop, jpeg_luma_crop_u8); the decoder is in jpeg_luma_core.cpp. */
#include "jpeg_luma_internal.h"

namespace sharp {

int jpeg_luma_size(const uint8_t *j, size_t size, int *W, int *H)
{
    size_t i = 2;
    if (size < 4 || j[0] != 0xFF || j[1] != 0xD8) return -1;
    while (i + 4 <= size) {
        if (j[i] != 0xFF) return -1;
        const int m = j[i + 1];
        if (m == 0xFF) {
            i++;
            continue;
        }
        const size_t L = be16(j + i + 2);
        if (m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC) {
            if (i + 9 > size) return -1;
            *H = be16(j + i + 5);
            *W = be16(j + i + 7);
            return 0;
        }
        i += 2 + L;
    }
    return -1;
}

/* Decode the luma of [x0, x1) x [y0, y1) into out (float, row stride x1 - x0). 0 = ok; negative =
 * unsupported stream or error before any output (the caller falls back to turbojpeg). */
int jpeg_luma_crop(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, float *out)
{ return luma_crop<float>(j, size, x0, y0, x1, y1, out, (ptrdiff_t)x1 - x0); }

/* The same pixels as uint8 (row stride os >= x1 - x0 bytes): the turbojpeg TJPF_GRAY crop, exactly. */
int jpeg_luma_crop_u8(const uint8_t *j, size_t size, int x0, int y0, int x1, int y1, uint8_t *out, ptrdiff_t os)
{
    if (os < (ptrdiff_t)x1 - x0) return -6;
    return luma_crop<uint8_t>(j, size, x0, y0, x1, y1, out, os);
}

} // namespace sharp
