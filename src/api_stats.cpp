/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Order statistics of a grey image box (sharp_u8_percentiles). */
#include "api_util.h"
#include "sharp/measure.h"

#include <algorithm>
#include <cmath>

namespace {

/* the k-th smallest (0-based) of a 256-bin histogram */
inline int kth(const uint64_t *hist, uint64_t k)
{
    uint64_t acc = 0;
    for (int v = 0; v < 256; v++) {
        acc += hist[v];
        if (k < acc) return v;
    }
    return 255;
}

/* numpy's percentile (method 'linear', numpy 2.x) of n order statistics given as a histogram, q in percent: the virtual
 * index (n - 1) q / 100, then the lerp numpy uses (a + (b - a) g, or b - (b - a) (1 - g) from g = 0.5) in float64 */
inline double percentile_linear(const uint64_t *hist, uint64_t n, double q)
{
    const double vi = (double)(n - 1) * (q / 100.0);
    double fl = std::floor(vi);
    if (fl < 0) fl = 0;
    const uint64_t i = (uint64_t)fl;
    const uint64_t j = i + 1 < n ? i + 1 : i;
    const double g = vi - fl;
    const double a = (double)kth(hist, i), b = (double)kth(hist, j);
    const double d = b - a;
    return g >= 0.5 ? b - d * (1.0 - g) : a + d * g;
}

} // namespace

SHARP_API ic_status sharp_u8_percentiles(const ic_image *img, const ic_box *box, const double *q, int32_t n_q,
                                         double *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && q && out && n_q > 0 && n_q <= 16, "invalid argument");
        ic::require(img->pixel == IC_U8, "percentiles need a u8 image");
        auto v = sharp::view_of<const uint8_t>(img, IC_GREY);
        const int x0 = std::max(0, box->x0), y0 = std::max(0, box->y0);
        const int x1 = std::min((int)v.width, box->x1), y1 = std::min((int)v.height, box->y1);
        if (x1 <= x0 || y1 <= y0) {
            for (int32_t i = 0; i < n_q; i++) out[i] = NAN;
            return IC_OK;
        }
        uint64_t hist[256] = {0};
        for (int y = y0; y < y1; y++) {
            const uint8_t *p = v.data + (ptrdiff_t)y * v.stride;
            for (int x = x0; x < x1; x++) hist[p[x]]++;
        }
        const uint64_t n = (uint64_t)(x1 - x0) * (uint64_t)(y1 - y0);
        for (int32_t i = 0; i < n_q; i++) out[i] = percentile_linear(hist, n, q[i]);
        return IC_OK;
    });
}
