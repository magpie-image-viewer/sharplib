/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Gated Cross (Spike S2): noise-unbiased spatial-gated cross-spectral energy ratio (masked v1). */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "api_util.h"
#include "internal.h"
#include "sharp/rawcross.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

namespace sharp {
namespace {

const double kPi = 3.14159265358979323846;
const double kPriorR = -1.5, kPriorVar = 0.25, kZFloor = 0.3;
const int kMargin = 16;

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

        // 2. 2D separable Hann window
        std::vector<double> hy((size_t)H), hx((size_t)W);
        for (int i = 0; i < H; i++) { hy[(size_t)i] = 0.5 - 0.5 * std::cos(2.0 * kPi * (double)i / (double)(H - 1)); }
        for (int j = 0; j < W; j++) { hx[(size_t)j] = 0.5 - 0.5 * std::cos(2.0 * kPi * (double)j / (double)(W - 1)); }
        std::vector<double> win_2d((size_t)H * (size_t)W);
        double w2 = 0.0, w4 = 0.0;
        for (int i = 0; i < H; i++) {
            for (int j = 0; j < W; j++) {
                const double w_val = hy[(size_t)i] * hx[(size_t)j];
                win_2d[(size_t)i * (size_t)W + (size_t)j] = w_val;
                const double w2_val = w_val * w_val;
                w2 += w2_val;
                w4 += w2_val * w2_val;
            }
        }

        // 3. Populate zero-filled planes G and RB multiplied by Hann window
        std::vector<double> g_win((size_t)H * (size_t)W, 0.0);
        std::vector<double> rb_win((size_t)H * (size_t)W, 0.0);

        for (int p = 0; p < 4; p++) {
            const bool is_green = (p == 1 || p == 2);
            double *dst = is_green ? g_win.data() : rb_win.data();
            for (int r = 0; r < H2; r++) {
                const int y = 2 * r + pr[p];
                const uint16_t *row = wv.data + (ptrdiff_t)y * wv.stride + pc[p];
                for (int c = 0; c < W2; c++) {
                    const int x = 2 * c + pc[p];
                    const double val =
                        ((double)row[2 * c] - black[p] - mean[p]) * win_2d[(size_t)y * (size_t)W + (size_t)x];
                    dst[(size_t)y * (size_t)W + (size_t)x] = val;
                }
            }
        }

        // 4. 2 Forward RFFTs (G and RB)
        const int W_r2c = W / 2 + 1;
        const size_t spec_size = (size_t)H * (size_t)W_r2c;
        std::vector<std::complex<double>> Fg(spec_size);
        std::vector<std::complex<double>> Frb(spec_size);

        namespace pf = pocketfft;
        const pf::shape_t shape_real{(size_t)H, (size_t)W};
        const pf::stride_t str_real{(ptrdiff_t)(W * sizeof(double)), (ptrdiff_t)sizeof(double)};
        const pf::stride_t str_spec{(ptrdiff_t)(W_r2c * sizeof(std::complex<double>)),
                                    (ptrdiff_t)sizeof(std::complex<double>)};
        const pf::shape_t axes{0, 1};

        const auto t_fft_0 = std::chrono::steady_clock::now();
        pf::r2c<double>(shape_real, str_real, str_spec, axes, true, g_win.data(), Fg.data(), 1.0, 1);
        pf::r2c<double>(shape_real, str_real, str_spec, axes, true, rb_win.data(), Frb.data(), 1.0, 1);

        // 5. Bandpass filtering: exact v1 brickwall annuli within quincunx diamond
        std::vector<std::complex<double>> Fg_ref(spec_size, 0.0);
        std::vector<std::complex<double>> Frb_ref(spec_size, 0.0);
        std::vector<std::complex<double>> Fg_b2(spec_size, 0.0);
        std::vector<std::complex<double>> Frb_b2(spec_size, 0.0);

        double n_ref = 0.0, n_b2 = 0.0;
        for (int y = 0; y < H; y++) {
            const double fy = (y < (H + 1) / 2) ? (double)y / (double)H : (double)(y - H) / (double)H;
            for (int x = 0; x < W_r2c; x++) {
                const double fx = (double)x / (double)W;
                const double fr = std::hypot(fx, fy);
                const bool diamond = (std::abs(fx) + std::abs(fy) < 0.5);
                const double wt = (x == 0 || (W % 2 == 0 && x == W / 2)) ? 1.0 : 2.0;

                const size_t idx = (size_t)y * (size_t)W_r2c + (size_t)x;

                if (diamond && fr >= 0.05 && fr < 0.10) {
                    Fg_ref[idx] = Fg[idx];
                    Frb_ref[idx] = Frb[idx];
                    n_ref += wt;
                }
                if (diamond && fr >= 0.15 && fr < 0.25) {
                    Fg_b2[idx] = Fg[idx];
                    Frb_b2[idx] = Frb[idx];
                    n_b2 += wt;
                }
            }
        }

        // 6. 4 Inverse IRFFTs
        std::vector<double> g_ref((size_t)H * (size_t)W);
        std::vector<double> rb_ref((size_t)H * (size_t)W);
        std::vector<double> g_b2((size_t)H * (size_t)W);
        std::vector<double> rb_b2((size_t)H * (size_t)W);

        const double fct = 1.0 / (double)(H * W);
        pf::c2r<double>(shape_real, str_spec, str_real, axes, false, Fg_ref.data(), g_ref.data(), fct, 1);
        pf::c2r<double>(shape_real, str_spec, str_real, axes, false, Frb_ref.data(), rb_ref.data(), fct, 1);
        pf::c2r<double>(shape_real, str_spec, str_real, axes, false, Fg_b2.data(), g_b2.data(), fct, 1);
        pf::c2r<double>(shape_real, str_spec, str_real, axes, false, Frb_b2.data(), rb_b2.data(), fct, 1);
        const auto t_fft_1 = std::chrono::steady_clock::now();

        // 7. Zone and Mask evaluation with Fallback rule
        int z_x0 = kMargin, z_y0 = kMargin, z_x1 = W - kMargin, z_y1 = H - kMargin;
        if (zone) {
            z_x0 = std::max(0, zone->x0);
            z_y0 = std::max(0, zone->y0);
            z_x1 = std::min(W, zone->x1);
            z_y1 = std::min(H, zone->y1);
        }
        if (z_x1 <= z_x0 || z_y1 <= z_y0) {
            z_x0 = 0;
            z_y0 = 0;
            z_x1 = W;
            z_y1 = H;
        }

        const int zone_area = (z_x1 - z_x0) * (z_y1 - z_y0);
        int mask_support = 0;
        if (mask) {
            for (int y = z_y0; y < z_y1; y++) {
                const uint8_t *mrow = mask + (ptrdiff_t)y * stride_mask;
                for (int x = z_x0; x < z_x1; x++) {
                    if (mrow[x] != 0) { mask_support++; }
                }
            }
        }

        bool use_fallback = false;
        if (!mask || mask_support < 16 || (double)mask_support < 0.02 * (double)zone_area) { use_fallback = true; }

        double s_ref = 0.0, s_b2 = 0.0;
        double sum_w4_mask = 0.0;
        int eval_px = 0;
        const double hw = (double)(H * W);

        for (int y = z_y0; y < z_y1; y++) {
            const size_t row_idx = (size_t)y * (size_t)W;
            const uint8_t *mrow = mask ? (mask + (ptrdiff_t)y * stride_mask) : nullptr;
            for (int x = z_x0; x < z_x1; x++) {
                const bool keep = use_fallback ? true : (mrow && mrow[x] != 0);
                if (keep) {
                    eval_px++;
                    const size_t idx = row_idx + (size_t)x;
                    s_ref += hw * g_ref[idx] * rb_ref[idx];
                    s_b2 += hw * g_b2[idx] * rb_b2[idx];
                    const double w_val = win_2d[idx];
                    const double w2_val = w_val * w_val;
                    sum_w4_mask += w2_val * w2_val;
                }
            }
        }

        // 8. Noise scaling and detection SNRs
        double gamma = sum_w4_mask / std::max(w4, 1e-9);
        gamma = std::max(gamma, 1e-6);

        const double a = noise_a(iso, noise);
        const double w24 = w2 / 4.0;
        for (int p = 0; p < 4; p++) {
            o.mean[p] = mean[p];
            o.noise[p] = (a * std::max(mean[p], 0.0) + ob_var[p]) * w24;
        }
        const double vpb = (o.noise[1] + o.noise[2]) * (o.noise[0] + o.noise[3]);

        const double z_ref = s_ref / std::sqrt(std::max(gamma * vpb * n_ref, 1e-9));
        const double z_b2 = s_b2 / std::sqrt(std::max(gamma * vpb * n_b2, 1e-9));

        const double r2 = s_ref > 0.0 ? std::log10(std::max(s_b2, 1e-3 * std::fabs(s_ref)) / s_ref)
                                      : std::numeric_limits<double>::quiet_NaN();

        const double ln10 = std::log(10.0);
        const double z2f = std::max(z_b2, kZFloor);
        const double zrf = std::max(z_ref, kZFloor);
        const double v = (1.0 / (z2f * z2f) + 1.0 / (zrf * zrf)) / (ln10 * ln10);
        const double rhat = std::isfinite(r2) ? r2 : -3.0;
        const double lum_r2post = (rhat / v + kPriorR / kPriorVar) / (1.0 / v + 1.0 / kPriorVar);
        const double lum_z2_log10 = std::log10(z2f);

        o.s_ref = s_ref;
        o.s_b2 = s_b2;
        o.n_ref = n_ref;
        o.n_b2 = n_b2;
        o.z_ref = z_ref;
        o.z_b2 = z_b2;
        o.r2 = r2;
        o.lum_r2post = lum_r2post;
        o.lum_z2_log10 = lum_z2_log10;
        o.gamma = gamma;
        o.mask_px = eval_px;
        o.fallback = use_fallback ? 1 : 0;
        o.a = a;
        o.w2 = w2;
        o.w4 = w4;
        o.fft_ms = std::chrono::duration<double, std::milli>(t_fft_1 - t_fft_0).count();
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        *out = o;
        return IC_OK;
    });
}
