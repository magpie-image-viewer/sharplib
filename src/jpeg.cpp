/* SPDX-License-Identifier: GPL-3.0-or-later */
/* JPEG front end (turbojpeg 3). */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "internal.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(SHARP_WITH_TURBOJPEG)
namespace sharp {

TJ &tj()
{
    static thread_local TJ t;
    if (!t.h) t.h = tj3Init(TJINIT_DECOMPRESS);
    return t;
}

/* SHARP_JPEG=turbo forces the turbojpeg decode (for comparisons); default: the luma crop decoder
 * (jpeg_luma_core.cpp) with turbojpeg as the fallback for streams it does not support */
bool use_fast_jpeg()
{
    static const bool v = [] {
        const char *e = getenv("SHARP_JPEG");
        return !(e && !strcmp(e, "turbo"));
    }();
    return v;
}

int jpeg_measure(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out)
{
    if (use_fast_jpeg()) {
        int W, H;
        if (jpeg_luma_size((const uint8_t *)jpeg, size, &W, &H) == 0) {
            int b[4], R[4];
            if (!region(W, H, box, b, R)) return SHARP_E_SMALL;
            auto t0 = std::chrono::steady_clock::now();
            TLS &t = tls();
            const int cw = R[2] - R[0], ch = R[3] - R[1];
            if (t.Y.size() < (size_t)cw * ch) t.Y.resize((size_t)cw * ch);
            if (jpeg_luma_crop((const uint8_t *)jpeg, size, R[0], R[1], R[2], R[3], t.Y.data()) == 0) {
                g_stage_ms[9] +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
                memcpy(&out->box, b, sizeof(int) * 4);
                return measure_crop_f32(cw, ch, bx, iso, out);
            }
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    TJ &t = tj();
    if (!t.h) return SHARP_E_JPEG;
    if (tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return SHARP_E_JPEG;
    int W = tj3Get(t.h, TJPARAM_JPEGWIDTH), H = tj3Get(t.h, TJPARAM_JPEGHEIGHT), ss = tj3Get(t.h, TJPARAM_SUBSAMP);
    int b[4], R[4];
    if (!region(W, H, box, b, R)) return SHARP_E_SMALL;
    /* A known subsampling: decode only the crop, its left edge moved down to an iMCU boundary. An unusual
     * one (TJSAMP_UNKNOWN = -1, or any value outside tjMCUWidth): turbojpeg cannot crop such a stream, so
     * decode the whole image and measure the crop inside it. */
    const bool crop = ss >= 0 && ss < TJ_NUMSAMP;
    int ax = 0;
    tjregion cr;
    if (crop) {
        const int mcuw = tjMCUWidth[ss];
        ax = R[0] - R[0] % mcuw;
        cr.x = ax;
        cr.y = R[1];
        cr.w = R[2] - ax;
        cr.h = R[3] - R[1];
    } else {
        cr.x = 0;
        cr.y = 0;
        cr.w = W;
        cr.h = H;
    }
    tjscalingfactor one = {1, 1};
    tj3SetScalingFactor(t.h, one);
    if (crop && tj3SetCroppingRegion(t.h, cr) < 0) return SHARP_E_JPEG;
    size_t need = (size_t)cr.w * cr.h;
    if (t.buf.size() < need) t.buf.resize(need);
    int rc = tj3Decompress8(t.h, (const unsigned char *)jpeg, size, t.buf.data(), cr.w, TJPF_GRAY);
    tjregion none = {0, 0, 0, 0};
    tj3SetCroppingRegion(t.h, none);
    if (rc < 0) {
        /* warnings (extraneous bytes, premature end) still give a usable image */
        if (tj3GetErrorCode(t.h) == TJERR_FATAL) return SHARP_E_JPEG;
    }
    g_stage_ms[9] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    memcpy(&out->box, b, sizeof(int) * 4);
    const uint8_t *src = t.buf.data() + (crop ? 0 : (size_t)R[1] * cr.w) + (R[0] - ax);
    return measure_crop_u8(src, cr.w, R[2] - R[0], R[3] - R[1], bx, iso, out);
}

/* The cropped, DCT-scaled decode of sharp_jpeg_decode. The scaled region is the cover of the box in the scaled image,
 * [x0 / scale, ceil(x1 / scale)). turbojpeg crops in scaled pixels with the left edge on a scaled iMCU boundary, so
 * the decode starts at the boundary at or left of x0 and the extra columns are cut off afterwards. */
int jpeg_decode(const void *jpeg, size_t size, const int *box, int scale, int channels, uint8_t *out, ptrdiff_t stride,
                int ow, int oh)
{
    TJ &t = tj();
    if (!t.h || tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return SHARP_E_JPEG;
    const int W = tj3Get(t.h, TJPARAM_JPEGWIDTH), H = tj3Get(t.h, TJPARAM_JPEGHEIGHT);
    const int ss = tj3Get(t.h, TJPARAM_SUBSAMP);
    const int sw = (W + scale - 1) / scale, sh = (H + scale - 1) / scale;
    int x0 = 0, y0 = 0, x1 = sw, y1 = sh;
    if (box) {
        if (box[0] < 0 || box[1] < 0 || box[2] <= box[0] || box[3] <= box[1] || box[2] > W || box[3] > H)
            return SHARP_E_ARG;
        x0 = box[0] / scale;
        y0 = box[1] / scale;
        x1 = (box[2] + scale - 1) / scale;
        y1 = (box[3] + scale - 1) / scale;
    }
    ic::require(ow == x1 - x0 && oh == y1 - y0, "the output image must be as large as the scaled region");
    ic::require(stride <= INT_MAX, "the output stride is too large");
    const bool whole = x0 == 0 && y0 == 0 && x1 == sw && y1 == sh;
    /* a small grey crop at full size: the luma crop decoder, the same pixels, which parses the rows above the crop
     * faster; a stream it does not support falls through to turbojpeg */
    if (box && channels == 1 && scale == 1 && use_fast_jpeg() && 4 * (int64_t)(x1 - x0) * (y1 - y0) <= (int64_t)W * H &&
        jpeg_luma_crop_u8((const uint8_t *)jpeg, size, x0, y0, x1, y1, out, stride) == 0)
        return SHARP_OK;
    const tjscalingfactor sf = {1, scale};
    if (tj3SetScalingFactor(t.h, sf) < 0) {
        const tjscalingfactor one = {1, 1};
        tj3SetScalingFactor(t.h, one);
        return SHARP_E_JPEG;
    }
    /* a stream of unknown subsampling cannot be cropped: decode the whole image, take the region out of it */
    const bool crop = !whole && ss >= 0 && ss < TJ_NUMSAMP;
    const bool full = !whole && !crop;
    int ax = 0;
    tjregion cr = {0, 0, 0, 0};
    if (crop) {
        const int mw = std::max(1, tjMCUWidth[ss] / scale);
        ax = x0 - x0 % mw;
        cr = {ax, y0, x1 - ax, y1 - y0};
        if (tj3SetCroppingRegion(t.h, cr) < 0) {
            /* the handle is per thread and shared with other users: leave it at no crop, 1:1 */
            const tjregion none = {0, 0, 0, 0};
            tj3SetCroppingRegion(t.h, none);
            const tjscalingfactor one = {1, 1};
            tj3SetScalingFactor(t.h, one);
            return SHARP_E_JPEG;
        }
    }
    const int dw = full ? sw : x1 - ax, dh = full ? sh : y1 - y0; /* the size turbojpeg writes */
    const bool direct = !full && ax == x0;
    uint8_t *dst = out;
    size_t pitch = (size_t)stride;
    if (!direct) {
        pitch = (size_t)dw * channels;
        if (t.buf.size() < pitch * dh) t.buf.resize(pitch * dh);
        dst = t.buf.data();
    }
    const int rc =
        tj3Decompress8(t.h, (const unsigned char *)jpeg, size, dst, (int)pitch, channels == 1 ? TJPF_GRAY : TJPF_RGB);
    const tjregion none = {0, 0, 0, 0};
    tj3SetCroppingRegion(t.h, none);
    const tjscalingfactor one = {1, 1};
    tj3SetScalingFactor(t.h, one);
    /* warnings (extraneous bytes, premature end) still give a usable image */
    if (rc < 0 && tj3GetErrorCode(t.h) == TJERR_FATAL) return SHARP_E_JPEG;
    if (!direct) {
        const uint8_t *src = dst + (size_t)((full ? y0 : 0) * (ptrdiff_t)pitch) + (size_t)(x0 - ax) * channels;
        for (int y = 0; y < oh; y++)
            memcpy(out + (ptrdiff_t)y * stride, src + (size_t)y * pitch, (size_t)ow * channels);
    }
    return SHARP_OK;
}
} // namespace sharp
#endif
