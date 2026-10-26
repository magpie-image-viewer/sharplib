/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The Scoring Tone (sharp_tone_m): a gain that puts the median of a linear luma window at a target, then the sRGB gamma,
 * rounded to u8. The median is exact (radix histogram of the float bits); the gamma is a 65536-segment table with linear
 * interpolation, so a grey differs from numpy's float32 power by at most one level on the few pixels that sit on a
 * rounding boundary. */
#include "api_util.h"
#include "sharp/measure.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr int TABLE = 65536;
float g_gamma[TABLE + 2]; /* 255 x the sRGB encoding of i / TABLE */
std::once_flag g_once;

void build_table()
{
    for (int i = 0; i <= TABLE + 1; i++) {
        const double v = std::min(1.0, (double)i / TABLE);
        const double g = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
        g_gamma[i] = (float)(255.0 * g);
    }
}

/* order-preserving key of a float (negatives below positives) */
inline uint32_t key_of(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float of_key(uint32_t k)
{
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/* the keys at 0-based ranks k and k + 1 (equal when k is the last rank) of the keys, in three radix passes (11, 11, 10
 * bits) */
void two_ranks(const std::vector<uint32_t> &keys, size_t k, uint32_t *a, uint32_t *b)
{
    static const int BITS[3] = {11, 11, 10};
    std::vector<uint32_t> h(2048);
    uint32_t prefix = 0;
    size_t below = 0;
    int shift = 32;
    for (int pass = 0; pass < 3; pass++) {
        const int bits = BITS[pass];
        const int up = shift;
        shift -= bits;
        std::fill(h.begin(), h.end(), 0u);
        const uint32_t mask = (1u << bits) - 1;
        if (pass == 0) {
            for (uint32_t key : keys) h[key >> shift]++;
        } else {
            for (uint32_t key : keys)
                if ((key >> up) == prefix) h[(key >> shift) & mask]++;
        }
        size_t acc = below;
        uint32_t d = 0;
        for (; d < mask; d++) {
            if (k < acc + h[d]) break;
            acc += h[d];
        }
        below = acc;
        prefix = (prefix << bits) | d;
        if (pass == 2) {
            *a = prefix;
            if (k + 1 < acc + h[d]) {
                *b = prefix;
                return;
            }
            uint32_t best = 0xffffffffu;
            bool found = false;
            for (uint32_t key : keys)
                if (key > prefix && (!found || key < best)) {
                    best = key;
                    found = true;
                }
            *b = found ? best : prefix;
            return;
        }
    }
}

/* numpy.median / numpy.percentile (linear) of float32 data: the two order statistics around the virtual index */
double order_stat(const std::vector<uint32_t> &keys, double q, bool median)
{
    const size_t n = keys.size();
    uint32_t ka, kb;
    if (median) {
        const size_t k = (n - 1) / 2;
        two_ranks(keys, k, &ka, &kb);
        const float a = of_key(ka), b = of_key(kb);
        return (n & 1) ? (double)a : (double)((a + b) * 0.5f);
    }
    const double vi = (double)(n - 1) * (q / 100.0);
    const size_t i = (size_t)std::floor(vi);
    two_ranks(keys, i, &ka, &kb);
    const double a = of_key(ka), b = of_key(kb), g = vi - std::floor(vi), d = b - a;
    return g >= 0.5 ? b - d * (1.0 - g) : a + d * g;
}

} // namespace

SHARP_API ic_status sharp_tone_m(const ic_image *y, double mid, int32_t cap, double top, double top_q, ic_image *out,
                                 double *gain_out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(y && out, "invalid argument");
        ic::require(y->pixel == IC_F32 && out->pixel == IC_U8, "tone_m needs a f32 window and a u8 output");
        auto v = sharp::view_of<const float>(y, IC_GREY);
        auto o = sharp::view_of<uint8_t>(out, IC_GREY);
        ic::require(o.width == v.width && o.height == v.height, "output size differs");
        const size_t n = (size_t)v.width * v.height;
        if (n < 2) return IC_E_SMALL;
        std::vector<uint32_t> keys(n);
        for (int r = 0; r < (int)v.height; r++) {
            const float *p = v.data + (ptrdiff_t)r * v.stride;
            uint32_t *k = keys.data() + (size_t)r * v.width;
            for (int c = 0; c < (int)v.width; c++) {
                if (p[c] != p[c]) return IC_E_FORMAT; /* NaN: the caller falls back to numpy */
                k[c] = key_of(p[c]);
            }
        }
        std::call_once(g_once, build_table);
        double gain = mid / std::max(order_stat(keys, 0, true), 1e-6);
        if (cap) gain = std::min(gain, top / std::max(order_stat(keys, top_q, false), 1e-6));
        const float gf = (float)gain;
        for (int r = 0; r < (int)v.height; r++) {
            const float *p = v.data + (ptrdiff_t)r * v.stride;
            uint8_t *q = o.data + (ptrdiff_t)r * o.stride;
            for (int c = 0; c < (int)v.width; c++) {
                float t = p[c] * gf;
                t = t < 0.f ? 0.f : (t > 1.f ? 1.f : t);
                const float s = t * (float)TABLE;
                const int i = (int)s;
                const float f = s - (float)i;
                const float g = g_gamma[i] + (g_gamma[i + 1] - g_gamma[i]) * f;
                q[c] = (uint8_t)std::min(255.f, std::max(0.f, std::nearbyint(g)));
            }
        }
        if (gain_out) *gain_out = gain;
        return IC_OK;
    });
}
