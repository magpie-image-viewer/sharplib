/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW luminance features (sharp_raw_*): argument checks, the noise model, the optical-black variance and the
 * features from the band sums of the per-ISA spectrum kernel (rawfeat_impl.inl). */
#include "internal.h"
#include "rawfeat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace sharp {
namespace {

/* a(ISO), DN^2 per DN above black: fitted on the 854 labelled frames of the Magpie noisefree study from the
 * auto-minus-cross power of the green planes in 0.175-0.25 cycles per px (full precision, as the features
 * were built with; Magpie field/rawfeat.py NOISE_A) */
const double kIso[] = {400, 500, 800, 1600, 2000, 2500, 3200, 4000, 5000, 6400, 8000, 10000, 12800};
const double kA[] = {1.8752656274920678, 1.4940422914687657, 4.876748384538295, 6.9965342447296335,
                     9.064810625145892,  18.518557722656222, 14.484649245360378, 18.961551074159576,
                     17.77366227248678,  14.505441116139215, 22.186598050687394, 45.03604019502843,
                     49.04330407429533};
const int kNoiseN = (int)(sizeof(kIso) / sizeof(kIso[0]));

const double kPriorR = -1.5, kPriorVar = 0.25, kZFloor = 0.3;
const size_t kKeepDoubles = (size_t)2 << 20;   /* scratch kept per thread between calls: 16 MB */
const size_t kThreadMinPlane = 32768;           /* plane samples below which extra threads do not pay */

bool table_ok(const sharp_raw_noise *t)
{
    if (!t || t->n < 1 || !t->iso || !t->a) return false;
    for (int i = 0; i < t->n; i++) {
        if (!std::isfinite(t->iso[i]) || !std::isfinite(t->a[i])) return false;
        if (i > 0 && !(t->iso[i] > t->iso[i - 1])) return false;
    }
    return true;
}

/* numpy.interp: linear in ISO, the end values outside the table */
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

double noise_a(double iso, const sharp_raw_noise *t)
{
    if (t) return interp(iso, t->iso, t->a, t->n);
    return interp(iso, kIso, kA, kNoiseN);
}

/* plane offsets of R, G1, G2, B for a cfa code */
void plane_offsets(int cfa, int r[4], int c[4])
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r[0] = rr;     c[0] = rc;
    r[1] = rr;     c[1] = 1 - rc;
    r[2] = 1 - rr; c[2] = rc;
    r[3] = 1 - rr; c[3] = 1 - rc;
}

bool finite4(const double *v)
{
    return v && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]);
}

raw_spectrum_fn spectrum_for_isa()
{
#if defined(SHARP_HAVE_X86)
    const int isa = sharp_get_isa();
    if (isa == SHARP_ISA_AVX512) return &isa_avx512::raw_spectrum;
    if (isa == SHARP_ISA_AVX2) return &isa_avx2::raw_spectrum;
#endif
    return &isa_scalar::raw_spectrum;
}

/* per-thread scratch of the transforms (not zeroed: every cell read is written first) */
struct RawScratch {
    std::unique_ptr<double[]> p;
    size_t cap = 0;
    double *get(size_t n)
    {
        if (cap < n) {
            p.reset();
            cap = 0;
            p.reset(new double[n]);
            cap = n;
        }
        return p.get();
    }
    void trim()
    {
        if (cap > kKeepDoubles) {
            p.reset();
            cap = 0;
        }
    }
};
thread_local RawScratch t_raw;

void set_nan(sharp_rawfeat *o)
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    o->lum_r2post = o->lum_z2_log10 = o->z_b2 = o->z_ref = o->s_b2 = o->s_ref = o->r2 = nan;
    o->n_b2 = o->n_ref = nan;
    for (int i = 0; i < 4; i++) o->mean[i] = o->noise[i] = nan;
    o->a = o->w2 = nan;
    o->fft_ms = o->total_ms = 0;
    for (double &v : o->reserved) v = 0;
}

} // namespace
} // namespace sharp

using namespace sharp;

SHARP_API int sharp_rawfeat_version(void) { return SHARP_RAWFEAT_VERSION; }

SHARP_API int sharp_raw_noise_table(int cap, double *iso, double *a)
{
    if (cap < 0 || (cap > 0 && (!iso || !a))) return SHARP_E_ARG;
    for (int i = 0; i < cap && i < kNoiseN; i++) {
        iso[i] = kIso[i];
        a[i] = kA[i];
    }
    return kNoiseN;
}

SHARP_API double sharp_raw_noise_a(double iso, const sharp_raw_noise *table)
{
    if (table && !table_ok(table)) return std::numeric_limits<double>::quiet_NaN();
    return noise_a(iso, table);
}

SHARP_API int sharp_raw_ob_variance(const uint16_t *ob, int width, int height, ptrdiff_t stride, int cfa,
                                    double var[4])
{
    if (!image_ok(ob, width, height, stride, 1) || cfa < 0 || cfa > 3 || !var) return SHARP_E_ARG;
    if (width < 2 || height < 2) return SHARP_E_SMALL;
    return api_guard([&] {
        int pr[4], pc[4];
        plane_offsets(cfa, pr, pc);
        std::vector<double> colsum;
        for (int p = 0; p < 4; p++) {
            const int nr = (height - pr[p] + 1) / 2, nc = (width - pc[p] + 1) / 2;
            colsum.assign((size_t)nc, 0.0);
            for (int i = 0; i < nr; i++) {
                const uint16_t *row = ob + (ptrdiff_t)(2 * i + pr[p]) * stride + pc[p];
                for (int x = 0; x < nc; x++) colsum[(size_t)x] += row[2 * x];
            }
            for (double &s : colsum) s /= (double)nr;
            double ss = 0;
            for (int i = 0; i < nr; i++) {
                const uint16_t *row = ob + (ptrdiff_t)(2 * i + pr[p]) * stride + pc[p];
                for (int x = 0; x < nc; x++) {
                    const double d = (double)row[2 * x] - colsum[(size_t)x];
                    ss += d * d;
                }
            }
            var[p] = ss / ((double)nr * (double)nc);
        }
        return SHARP_OK;
    });
}

SHARP_API int sharp_raw_lum_features(const uint16_t *win, int width, int height, ptrdiff_t stride, int cfa,
                                     const double black[4], const double ob_var[4], double iso,
                                     const sharp_raw_noise *noise, int threads, sharp_rawfeat *out)
{
    if (!out || !image_ok(win, width, height, stride, 1) || cfa < 0 || cfa > 3 || !finite4(black) ||
        !finite4(ob_var) || !std::isfinite(iso) || !(iso > 0) || threads < 0 || (noise && !table_ok(noise)))
        return SHARP_E_ARG;
    return api_guard([&] {
        const auto t0 = std::chrono::steady_clock::now();
        sharp_rawfeat o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_RAWFEAT_VERSION;
        o.width = width & ~1;
        o.height = height & ~1;
        set_nan(&o);
        if (o.width < 8 || o.height < 8) {
            *out = o;
            return SHARP_E_SMALL;
        }

        RawJob job;
        job.win = win;
        job.stride = stride;
        job.H = o.height;
        job.W = o.width;
        job.red_row = (cfa >> 1) & 1;
        job.red_col = cfa & 1;
        for (int i = 0; i < 4; i++) job.black[i] = black[i];
        int nt = threads == 0 ? (int)std::min(4u, std::max(1u, std::thread::hardware_concurrency()))
                              : std::min(threads, 4);
        if ((size_t)(job.H / 2) * (size_t)(job.W / 2) < kThreadMinPlane) nt = 1;
        job.threads = nt;
        job.buf = t_raw.get(raw_buf_doubles(job.H, job.W));

        RawSums s;
        try {
            spectrum_for_isa()(job, s);
        } catch (...) {
            t_raw.trim();
            throw;
        }
        t_raw.trim();

        const double a = noise_a(iso, noise);
        const double w24 = s.w2 / 4.0;
        for (int p = 0; p < 4; p++) {
            o.mean[p] = s.mean[p];
            o.noise[p] = (a * std::max(s.mean[p], 0.0) + ob_var[p]) * w24;
        }
        const double vpb = (o.noise[1] + o.noise[2]) * (o.noise[0] + o.noise[3]);
        o.s_ref = s.s_ref;
        o.s_b2 = s.s_b2;
        o.n_ref = s.n_ref;
        o.n_b2 = s.n_b2;
        o.z_ref = s.s_ref / std::sqrt(std::max(vpb * s.n_ref, 1e-9));
        o.z_b2 = s.s_b2 / std::sqrt(std::max(vpb * s.n_b2, 1e-9));
        o.r2 = s.s_ref > 0 ? std::log10(std::max(s.s_b2, 1e-3 * std::fabs(s.s_ref)) / s.s_ref)
                           : std::numeric_limits<double>::quiet_NaN();
        const double ln10 = std::log(10.0);
        const double z2f = std::max(o.z_b2, kZFloor), zrf = std::max(o.z_ref, kZFloor);
        const double v = (1.0 / (z2f * z2f) + 1.0 / (zrf * zrf)) / (ln10 * ln10);
        const double rhat = std::isfinite(o.r2) ? o.r2 : -3.0;
        o.lum_r2post = (rhat / v + kPriorR / kPriorVar) / (1.0 / v + 1.0 / kPriorVar);
        o.lum_z2_log10 = std::log10(z2f);
        o.a = a;
        o.w2 = s.w2;
        o.fft_ms = s.fft_ms;
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *out = o;
        return SHARP_OK;
    });
}
