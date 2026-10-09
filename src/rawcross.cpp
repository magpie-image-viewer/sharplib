/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Gated Cross (Spike S2): noise-unbiased spatial-gated cross-spectral energy ratio (masked v1). */
#include "api_util.h"
#include "internal.h"
#include "rawcross_internal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>

namespace sharp {
namespace {

const double kPriorR = -1.5, kPriorVar = 0.25, kZFloor = 0.3;
const size_t kKeepFloats = (size_t)4 << 20; /* 16 MB of scratch */

bool table_ok(const sharp_raw_noise *t)
{
    if (!t || t->n < 1 || !t->iso || !t->a) return false;
    for (int i = 0; i < t->n; i++) {
        if (!std::isfinite(t->iso[i]) || !std::isfinite(t->a[i])) return false;
        if (i > 0 && !(t->iso[i] > t->iso[i - 1])) return false;
    }
    return true;
}

double interp(double x, const double *xp, const double *fp, int n)
{
    if (std::isnan(x)) return x;
    if (x <= xp[0]) return fp[0];
    if (x >= xp[n - 1]) return fp[n - 1];
    int i = (int)(std::upper_bound(xp, xp + n, x) - xp) - 1;
    if (x == xp[i]) return fp[i];
    const double slope = (fp[i + 1] - fp[i]) / (xp[i + 1] - xp[i]);
    return slope * (x - xp[i]) + fp[i];
}

double noise_a(double iso, const sharp_raw_noise *t) { return interp(iso, t->iso, t->a, t->n); }

void plane_offsets(int cfa, int r[4], int c[4])
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r[0] = rr;
    c[0] = rc;
    r[1] = rr;
    c[1] = 1 - rc;
    r[2] = 1 - rr;
    c[2] = rc;
    r[3] = 1 - rr;
    c[3] = 1 - rc;
}

bool finite4(const double *v)
{ return v && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]); }

raw_cross_kernel_fn cross_kernel_for_isa()
{
#if defined(SHARP_HAVE_X86)
    int32_t isa = 0;
    sharp_get_isa(&isa);
    if (isa == SHARP_ISA_AVX512) return &isa_avx512::raw_cross_kernel;
    if (isa == SHARP_ISA_AVX2) return &isa_avx2::raw_cross_kernel;
#endif
    return &isa_scalar::raw_cross_kernel;
}

struct RawCrossScratch {
    std::unique_ptr<float[]> p;
    size_t cap = 0;
    float *get(size_t n)
    {
        if (cap < n) {
            p.reset();
            cap = 0;
            p.reset(new float[n]);
            cap = n;
        }
        return p.get();
    }
    void trim()
    {
        if (cap > kKeepFloats) {
            p.reset();
            cap = 0;
        }
    }
};
thread_local RawCrossScratch t_cross_scratch;

void set_nan(sharp_raw_gated_cross *o)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    o->lum_r2post = o->lum_z2_log10 = o->z_b2 = o->z_ref = o->s_b2 = o->s_ref = o->r2 = nan;
    o->n_b2 = o->n_ref = nan;
    o->gamma = nan;
    o->mask_px = 0;
    o->fallback = 1;
    for (int i = 0; i < 4; i++) o->mean[i] = o->noise[i] = nan;
    o->a = o->w2 = o->w4 = nan;
    o->fft_ms = o->total_ms = 0.0;
    for (double &v : o->reserved) v = 0.0;
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_mosaic_gated_cross(const ic_image *win_img, int32_t cfa, const double black[4],
                                                            const double ob_var[4], double iso,
                                                            const sharp_raw_noise *noise, const ic_box *zone,
                                                            const uint8_t *mask, ptrdiff_t stride_mask,
                                                            sharp_raw_gated_cross *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && cfa >= 0 && cfa <= 3 && finite4(black) && finite4(ob_var) && std::isfinite(iso) &&
                        iso > 0 && table_ok(noise),
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const int width = wv.width, height = wv.height;

        const auto t0 = std::chrono::steady_clock::now();
        sharp_raw_gated_cross o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_RAWCROSS_VERSION;
        o.width = width & ~1;
        o.height = height & ~1;
        set_nan(&o);
        if (o.width < 8 || o.height < 8) {
            *out = o;
            return to_status(SHARP_E_SMALL);
        }

        const int H = o.height, W = o.width;
        const int H2 = H / 2, W2 = W / 2;
        int pr[4], pc[4];
        plane_offsets(cfa, pr, pc);

        // 1. Plane means above black
        double mean[4] = {0.0, 0.0, 0.0, 0.0};
        for (int p = 0; p < 4; p++) {
            double sum = 0.0;
            for (int r = 0; r < H2; r++) {
                const uint16_t *row = wv.data + (ptrdiff_t)(2 * r + pr[p]) * wv.stride + pc[p];
                for (int c = 0; c < W2; c++) { sum += (double)row[2 * c] - black[p]; }
            }
            mean[p] = sum / ((double)H2 * (double)W2);
        }

        // 2. Prepare job and invoke ISA-dispatched kernel
        const size_t needed_floats = rawcross_scratch_floats(H, W);
        float *scratch = t_cross_scratch.get(needed_floats);

        RawCrossJob job;
        job.win = wv.data;
        job.stride = wv.stride;
        job.H = H;
        job.W = W;
        for (int p = 0; p < 4; p++) {
            job.pr[p] = pr[p];
            job.pc[p] = pc[p];
            job.black[p] = black[p];
            job.mean[p] = mean[p];
        }
        job.zone = zone;
        job.mask = mask;
        job.stride_mask = stride_mask;
        job.scratch = scratch;

        // the ISA is resolved per call, so sharp_set_isa takes effect (the lookup is a few instructions)
        RawCrossSums sums;
        try {
            cross_kernel_for_isa()(job, sums);
        } catch (...) {
            t_cross_scratch.trim();
            throw;
        }
        t_cross_scratch.trim(); // a large window gives its memory back; a small one keeps the buffer for the next call

        // 3. Noise scaling and detection SNRs
        double gamma = sums.sum_w4_mask / std::max(sums.w4, 1e-9);
        gamma = std::max(gamma, 1e-6);

        const double a = noise_a(iso, noise);
        const double w24 = sums.w2 / 4.0;
        for (int p = 0; p < 4; p++) {
            o.mean[p] = mean[p];
            o.noise[p] = (a * std::max(mean[p], 0.0) + ob_var[p]) * w24;
        }
        const double vpb = (o.noise[1] + o.noise[2]) * (o.noise[0] + o.noise[3]);

        const double z_ref = sums.s_ref / std::sqrt(std::max(gamma * vpb * sums.n_ref, 1e-9));
        const double z_b2 = sums.s_b2 / std::sqrt(std::max(gamma * vpb * sums.n_b2, 1e-9));

        const double r2 = sums.s_ref > 0.0 ? std::log10(std::max(sums.s_b2, 1e-3 * std::fabs(sums.s_ref)) / sums.s_ref)
                                           : std::numeric_limits<double>::quiet_NaN();

        const double ln10 = std::log(10.0);
        const double z2f = std::max(z_b2, kZFloor);
        const double zrf = std::max(z_ref, kZFloor);
        const double v = (1.0 / (z2f * z2f) + 1.0 / (zrf * zrf)) / (ln10 * ln10);
        const double rhat = std::isfinite(r2) ? r2 : -3.0;
        const double lum_r2post = (rhat / v + kPriorR / kPriorVar) / (1.0 / v + 1.0 / kPriorVar);
        const double lum_z2_log10 = std::log10(z2f);

        o.s_ref = sums.s_ref;
        o.s_b2 = sums.s_b2;
        o.n_ref = sums.n_ref;
        o.n_b2 = sums.n_b2;
        o.z_ref = z_ref;
        o.z_b2 = z_b2;
        o.r2 = r2;
        o.lum_r2post = lum_r2post;
        o.lum_z2_log10 = lum_z2_log10;
        o.gamma = gamma;
        o.mask_px = sums.mask_px;
        o.fallback = sums.fallback;
        o.a = a;
        o.w2 = sums.w2;
        o.w4 = sums.w4;
        o.fft_ms = sums.fft_ms;
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        *out = o;
        return IC_OK;
    });
}
