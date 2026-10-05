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
} // namespace sharp
#endif
