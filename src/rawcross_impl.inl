/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Gated Cross (Spike S2), compiled once per ISA. Included by rawcross_<isa>.cpp
 * with SHARP_ISA_LEVEL, SHARP_ISA_NS and POCKETFFT_NAMESPACE set. */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "simd.h"
#include "rawcross_internal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sharp {
namespace SHARP_ISA_NS {

namespace {

const double kPi = 3.14159265358979323846;
const int kMargin = 16;
/* the mask is used only when it carries at least this share of the window's noise weight (sum w^4 over the mask
 * and the zone, over sum w^4 over the window = gamma); below it the whole zone is evaluated. 0.02 is the old
 * 2 % pixel-share rule, now measured in the weight the sums use: a mask in the tails of the Hann window holds
 * pixels but almost no weight, and its sums are noise */
const double kGammaFloor = 0.02;

} // namespace

void raw_cross_kernel(const RawCrossJob &j, RawCrossSums &out)
{
    const int H = j.H, W = j.W;
    const size_t H_s = (size_t)H, W_s = (size_t)W;
    const size_t W_r2c = W_s / 2 + 1;
    const size_t real_plane = H_s * W_s;

    float *g_win = j.scratch;
    float *rb_win = g_win + real_plane;
    float *g_b2 = rb_win + real_plane;
    float *rb_b2 = g_b2 + real_plane;
    float *win_2d = rb_b2 + real_plane;

    std::complex<float> *Fg = reinterpret_cast<std::complex<float> *>(win_2d + real_plane);
    std::complex<float> *Frb = Fg + (H_s * W_r2c);
    std::complex<float> *F_tmp1 = Frb + (H_s * W_r2c);
    std::complex<float> *F_tmp2 = F_tmp1 + (H_s * W_r2c);

    float *hy = reinterpret_cast<float *>(F_tmp2 + (H_s * W_r2c));
    float *hx = hy + H_s;

    // 1. 1D separable Hann windows and Parseval w2, w4
    double sy2 = 0.0, sx2 = 0.0;
    double sy4 = 0.0, sx4 = 0.0;
    for (int i = 0; i < H; i++) {
        const double v = 0.5 - 0.5 * std::cos(2.0 * kPi * (double)i / (double)(H - 1));
        hy[i] = (float)v;
        const double v2 = v * v;
        sy2 += v2;
        sy4 += v2 * v2;
    }
    for (int i = 0; i < W; i++) {
        const double v = 0.5 - 0.5 * std::cos(2.0 * kPi * (double)i / (double)(W - 1));
        hx[i] = (float)v;
        const double v2 = v * v;
        sx2 += v2;
        sx4 += v2 * v2;
    }
    out.w2 = sy2 * sx2;
    out.w4 = sy4 * sx4;

    // Populate 2D separable Hann window
    for (int y = 0; y < H; y++) {
        const float y_val = hy[y];
        const VF vy = VF::set1(y_val);
        float *wrow = win_2d + (size_t)y * W_s;
        int x = 0;
        for (; x + VF::N <= W; x += VF::N) {
            VF vx = VF::load(hx + x);
            VF vw = vy * vx;
            vw.store(wrow + x);
        }
        for (; x < W; x++) { wrow[x] = y_val * hx[x]; }
    }

    // 2. Zero-fill g_win and rb_win, populate CFA planes
    std::memset(g_win, 0, real_plane * sizeof(float));
    std::memset(rb_win, 0, real_plane * sizeof(float));

    const int H2 = H / 2, W2 = W / 2;
    for (int p = 0; p < 4; p++) {
        const bool is_green = (p == 1 || p == 2);
        float *dst = is_green ? g_win : rb_win;
        const float b_m = (float)(j.black[p] + j.mean[p]);
        const int pr = j.pr[p], pc = j.pc[p];
        for (int r = 0; r < H2; r++) {
            const int y = 2 * r + pr;
            const uint16_t *in_row = j.win + (ptrdiff_t)y * j.stride + pc;
            const float *w_row = win_2d + (size_t)y * W_s;
            float *d_row = dst + (size_t)y * W_s + pc;
            for (int c = 0; c < W2; c++) { d_row[2 * c] = ((float)in_row[2 * c] - b_m) * w_row[2 * c + pc]; }
        }
    }

    // 3. 2 Forward RFFTs (G and RB)
    namespace pf = POCKETFFT_NAMESPACE;
    const pf::shape_t shape_real{(size_t)H, (size_t)W};
    const pf::stride_t str_real{(ptrdiff_t)(W * sizeof(float)), (ptrdiff_t)sizeof(float)};
    const pf::stride_t str_spec{(ptrdiff_t)(W_r2c * sizeof(std::complex<float>)),
                                (ptrdiff_t)sizeof(std::complex<float>)};
    const pf::shape_t axes{0, 1};

    const auto t_fft_0 = std::chrono::steady_clock::now();
    pf::r2c<float>(shape_real, str_real, str_spec, axes, true, g_win, Fg, 1.0f, 1);
    pf::r2c<float>(shape_real, str_real, str_spec, axes, true, rb_win, Frb, 1.0f, 1);

    // 4. Bandpass filtering & 4 Inverse IRFFTs
    auto filter_and_irfft = [&](double r_lo, double r_hi, float *g_out, float *rb_out, double &n_out) {
        const size_t spec_size = H_s * W_r2c;
        std::memset(reinterpret_cast<void *>(F_tmp1), 0, spec_size * sizeof(std::complex<float>));
        std::memset(reinterpret_cast<void *>(F_tmp2), 0, spec_size * sizeof(std::complex<float>));
        double n_cells = 0.0;
        const double r_lo_sq = r_lo * r_lo;
        const double r_hi_sq = r_hi * r_hi;

        for (int y = 0; y < H; y++) {
            const double fy = (y < (H + 1) / 2) ? (double)y / (double)H : (double)(y - H) / (double)H;
            const double afy = std::abs(fy);
            if (afy >= 0.5 || afy >= r_hi) continue;

            const int x_diam = (int)std::ceil((0.5 - afy) * (double)W - 1e-9);
            int x_lo = 0;
            if (r_lo > afy) { x_lo = (int)std::ceil(std::sqrt(r_lo_sq - afy * afy) * (double)W - 1e-9); }
            int x_hi = (int)std::ceil(std::sqrt(r_hi_sq - afy * afy) * (double)W - 1e-9);
            x_hi = std::min(x_hi, std::min(x_diam, (int)W_r2c));

            if (x_lo < x_hi) {
                const size_t row_idx = (size_t)y * W_r2c;
                const size_t count = (size_t)(x_hi - x_lo);
                std::memcpy(F_tmp1 + row_idx + (size_t)x_lo, Fg + row_idx + (size_t)x_lo,
                            count * sizeof(std::complex<float>));
                std::memcpy(F_tmp2 + row_idx + (size_t)x_lo, Frb + row_idx + (size_t)x_lo,
                            count * sizeof(std::complex<float>));
                n_cells += 2.0 * (double)count - (x_lo == 0 ? 1.0 : 0.0);
            }
        }
        n_out = n_cells;

        const float fct = 1.0f / (float)(H * W);
        pf::c2r<float>(shape_real, str_spec, str_real, axes, false, F_tmp1, g_out, fct, 1);
        pf::c2r<float>(shape_real, str_spec, str_real, axes, false, F_tmp2, rb_out, fct, 1);
    };

    float *g_ref = g_win;
    float *rb_ref = rb_win;
    filter_and_irfft(0.05, 0.10, g_ref, rb_ref, out.n_ref);
    filter_and_irfft(0.15, 0.25, g_b2, rb_b2, out.n_b2);
    const auto t_fft_1 = std::chrono::steady_clock::now();
    out.fft_ms = std::chrono::duration<double, std::milli>(t_fft_1 - t_fft_0).count();

    // 5. Zone and Fallback logic
    int z_x0 = kMargin, z_y0 = kMargin, z_x1 = W - kMargin, z_y1 = H - kMargin;
    if (j.zone) {
        z_x0 = std::max(0, j.zone->x0);
        z_y0 = std::max(0, j.zone->y0);
        z_x1 = std::min(W, j.zone->x1);
        z_y1 = std::min(H, j.zone->y1);
    }
    if (z_x1 <= z_x0 || z_y1 <= z_y0) {
        z_x0 = 0;
        z_y0 = 0;
        z_x1 = W;
        z_y1 = H;
    }

    int mask_support = 0;
    double mask_w4 = 0.0; // sum of w^4 over the mask pixels inside the zone
    if (j.mask) {
        for (int y = z_y0; y < z_y1; y++) {
            const uint8_t *mrow = j.mask + (ptrdiff_t)y * j.stride_mask;
            const float *w2d_row = win_2d + (size_t)y * W_s;
            for (int x = z_x0; x < z_x1; x++) {
                if (mrow[x] != 0) {
                    const double w2_val = (double)w2d_row[x] * (double)w2d_row[x];
                    mask_support++;
                    mask_w4 += w2_val * w2_val;
                }
            }
        }
    }

    // weighted coverage (gamma), not the pixel count: a mask in the window tails passes a count and holds no weight
    const bool use_fallback = !j.mask || mask_support < 16 || mask_w4 < kGammaFloor * out.w4;
    out.fallback = use_fallback ? 1 : 0;

    // 6. Vectorized spatial product & masked accumulation
    double s_ref = 0.0, s_b2 = 0.0;
    double sum_w4_mask = 0.0;
    int eval_px = 0;
    const double hw = (double)(H * W);

    for (int y = z_y0; y < z_y1; y++) {
        const size_t row_idx = (size_t)y * W_s;
        const uint8_t *mrow = j.mask ? (j.mask + (ptrdiff_t)y * j.stride_mask) : nullptr;
        const float *gr = g_ref + row_idx;
        const float *rbr = rb_ref + row_idx;
        const float *gb2 = g_b2 + row_idx;
        const float *rbb2 = rb_b2 + row_idx;
        const float *w2d = win_2d + row_idx;

        VF acc_ref = VF::zero();
        VF acc_b2 = VF::zero();
        VF acc_w4 = VF::zero();

        int x = z_x0;
        if (use_fallback) {
            for (; x + VF::N <= z_x1; x += VF::N) {
                VF v_gr = VF::load(gr + x);
                VF v_rbr = VF::load(rbr + x);
                VF v_gb2 = VF::load(gb2 + x);
                VF v_rbb2 = VF::load(rbb2 + x);
                VF v_w = VF::load(w2d + x);
                VF v_w2 = v_w * v_w;
                VF v_w4 = v_w2 * v_w2;

                acc_ref = acc_ref + (v_gr * v_rbr);
                acc_b2 = acc_b2 + (v_gb2 * v_rbb2);
                acc_w4 = acc_w4 + v_w4;
                eval_px += VF::N;
            }
        } else {
            for (; x + VF::N <= z_x1; x += VF::N) {
                VF m = VF::load_u8(mrow + x);
                VM mask = cmp_gt(m, VF::zero());
                int active = popcnt32(mbits(mask));
                if (active == 0) continue;

                VF v_gr = VF::load(gr + x);
                VF v_rbr = VF::load(rbr + x);
                VF v_gb2 = VF::load(gb2 + x);
                VF v_rbb2 = VF::load(rbb2 + x);
                VF v_w = VF::load(w2d + x);
                VF v_w2 = v_w * v_w;
                VF v_w4 = v_w2 * v_w2;

                VF p_ref = v_gr * v_rbr;
                VF p_b2 = v_gb2 * v_rbb2;

                acc_ref = acc_ref + blend(mask, VF::zero(), p_ref);
                acc_b2 = acc_b2 + blend(mask, VF::zero(), p_b2);
                acc_w4 = acc_w4 + blend(mask, VF::zero(), v_w4);
                eval_px += active;
            }
        }

        s_ref += hw * (double)hsum(acc_ref);
        s_b2 += hw * (double)hsum(acc_b2);
        sum_w4_mask += (double)hsum(acc_w4);

        for (; x < z_x1; x++) {
            const bool keep = use_fallback ? true : (mrow && mrow[x] != 0);
            if (keep) {
                eval_px++;
                s_ref += hw * (double)gr[x] * (double)rbr[x];
                s_b2 += hw * (double)gb2[x] * (double)rbb2[x];
                const double w_val = (double)w2d[x];
                const double w2_val = w_val * w_val;
                sum_w4_mask += w2_val * w2_val;
            }
        }
    }

    out.s_ref = s_ref;
    out.s_b2 = s_b2;
    out.sum_w4_mask = sum_w4_mask;
    out.mask_px = eval_px;
}

} // namespace SHARP_ISA_NS
} // namespace sharp
