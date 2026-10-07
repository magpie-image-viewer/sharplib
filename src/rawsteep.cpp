/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Split-Green Steepness: noise-unbiased edge steepness on RAW green planes G1 and G2. */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "api_util.h"
#include "internal.h"
#include "sharp/rawsteep.h"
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
const int kPad = 16;

inline int reflect_idx(int idx, int max_len)
{
    if (max_len <= 1) return 0;
    while (idx < 0 || idx >= max_len) {
        if (idx < 0) idx = -idx;
        else idx = 2 * max_len - 2 - idx;
    }
    return idx;
}

double sigma_from_rho(double rho2, double sf, double sc)
{
    if (!std::isfinite(rho2) || rho2 <= 1.0) return std::numeric_limits<double>::infinity();
    const double num = sc * sc - rho2 * sf * sf;
    const double den = rho2 - 1.0;
    const double s2 = num / den;
    return s2 > 0.0 ? std::sqrt(s2) : 0.0;
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_split_green_steepness(const uint16_t *g1, ptrdiff_t stride_g1,
                                                               const uint16_t *g2, ptrdiff_t stride_g2, int h2, int w2,
                                                               double dr, double dc, double sf, double sc,
                                                               const uint8_t *mask, ptrdiff_t stride_mask,
                                                               sharp_rawsteep *out)
{
    return ic::api_guard([&]() -> ic_status {
        if (!g1 || !g2 || !out) return IC_E_ARG;
        if (h2 < 4 || w2 < 4) return IC_E_SMALL;
        if (sf <= 0.0 || sc <= sf) return IC_E_ARG;

        const auto t0 = std::chrono::steady_clock::now();
        std::memset(out, 0, sizeof(*out));
        out->version = SHARP_RAWSTEEP_VERSION;
        out->rho = std::numeric_limits<double>::quiet_NaN();
        out->rho2 = std::numeric_limits<double>::quiet_NaN();
        out->sigma_eq = std::numeric_limits<double>::quiet_NaN();
        out->sigma_naive = std::numeric_limits<double>::quiet_NaN();

        const int Hp = h2 + 2 * kPad;
        const int Wp = w2 + 2 * kPad;
        const size_t n_padded = (size_t)Hp * (size_t)Wp;

        // Padded complex inputs
        std::vector<std::complex<double>> F_g1(n_padded);
        std::vector<std::complex<double>> F_g2(n_padded);

        for (int i = 0; i < Hp; i++) {
            const int r_src = reflect_idx(i - kPad, h2);
            const uint16_t *row_g1 = g1 + (ptrdiff_t)r_src * stride_g1;
            const uint16_t *row_g2 = g2 + (ptrdiff_t)r_src * stride_g2;
            std::complex<double> *p_g1 = &F_g1[(size_t)i * (size_t)Wp];
            std::complex<double> *p_g2 = &F_g2[(size_t)i * (size_t)Wp];
            for (int j = 0; j < Wp; j++) {
                const int c_src = reflect_idx(j - kPad, w2);
                p_g1[j] = std::complex<double>((double)row_g1[c_src], 0.0);
                p_g2[j] = std::complex<double>((double)row_g2[c_src], 0.0);
            }
        }

        namespace pf = pocketfft;
        const pf::shape_t shape{(size_t)Hp, (size_t)Wp};
        const pf::stride_t str{(ptrdiff_t)(Wp * sizeof(std::complex<double>)), (ptrdiff_t)sizeof(std::complex<double>)};
        const pf::shape_t axes{0, 1};

        // Forward 2D FFT on G1 and G2
        pf::c2c<double>(shape, str, str, axes, true, F_g1.data(), F_g1.data(), 1.0, 1);
        pf::c2c<double>(shape, str, str, axes, true, F_g2.data(), F_g2.data(), 1.0, 1);

        // Precompute frequency grids and phase shift on G2
        std::vector<double> ky((size_t)Hp);
        for (int i = 0; i < Hp; i++) {
            ky[(size_t)i] = (i < (Hp + 1) / 2) ? (double)i / (double)Hp : (double)(i - Hp) / (double)Hp;
        }
        std::vector<double> kx((size_t)Wp);
        for (int j = 0; j < Wp; j++) {
            kx[(size_t)j] = (j < (Wp + 1) / 2) ? (double)j / (double)Wp : (double)(j - Wp) / (double)Wp;
        }

        // Apply Fourier phase shift to G2 in-place: G2s = G2 * exp(2pi i (ky dr + kx dc))
        for (int i = 0; i < Hp; i++) {
            const double y_f = ky[(size_t)i];
            std::complex<double> *row_g2 = &F_g2[(size_t)i * (size_t)Wp];
            for (int j = 0; j < Wp; j++) {
                const double x_f = kx[(size_t)j];
                const double phase = 2.0 * kPi * (y_f * dr + x_f * dc);
                const std::complex<double> shift(std::cos(phase), std::sin(phase));
                row_g2[j] *= shift;
            }
        }

        // Buffers for gradients: g1_y, g1_x, g2_y, g2_x for both fine and coarse scales
        std::vector<double> g1_y_f((size_t)h2 * (size_t)w2), g1_x_f((size_t)h2 * (size_t)w2);
        std::vector<double> g2_y_f((size_t)h2 * (size_t)w2), g2_x_f((size_t)h2 * (size_t)w2);
        std::vector<double> g1_y_c((size_t)h2 * (size_t)w2), g1_x_c((size_t)h2 * (size_t)w2);
        std::vector<double> g2_y_c((size_t)h2 * (size_t)w2), g2_x_c((size_t)h2 * (size_t)w2);

        std::vector<std::complex<double>> tmp((size_t)Hp * (size_t)Wp);
        const double inv_n = 1.0 / (double)n_padded;

        auto compute_gradient = [&](const std::vector<std::complex<double>> &src, double s, bool is_y,
                                    std::vector<double> &out_grad) {
            const double s2 = s * s;
            for (int i = 0; i < Hp; i++) {
                const double y_f = ky[(size_t)i];
                const std::complex<double> *s_row = &src[(size_t)i * (size_t)Wp];
                std::complex<double> *d_row = &tmp[(size_t)i * (size_t)Wp];
                for (int j = 0; j < Wp; j++) {
                    const double x_f = kx[(size_t)j];
                    const double r2 = y_f * y_f + x_f * x_f;
                    const double G = std::exp(-2.0 * kPi * kPi * s2 * r2);
                    const double deriv = 2.0 * kPi * (is_y ? y_f : x_f);
                    // multiply by i * deriv * G: (re + i im) * (i deriv G) = -im*deriv*G + i(re*deriv*G)
                    const std::complex<double> v = s_row[j];
                    d_row[j] = std::complex<double>(-v.imag() * deriv * G, v.real() * deriv * G);
                }
            }
            // Inverse FFT (backward)
            pf::c2c<double>(shape, str, str, axes, false, tmp.data(), tmp.data(), inv_n, 1);
            // Crop out padding
            for (int i = 0; i < h2; i++) {
                const std::complex<double> *src_unpad = &tmp[(size_t)(i + kPad) * (size_t)Wp + kPad];
                double *dst_unpad = &out_grad[(size_t)i * (size_t)w2];
                for (int j = 0; j < w2; j++) { dst_unpad[j] = src_unpad[j].real(); }
            }
        };

        compute_gradient(F_g1, sf, true, g1_y_f);
        compute_gradient(F_g1, sf, false, g1_x_f);
        compute_gradient(F_g2, sf, true, g2_y_f);
        compute_gradient(F_g2, sf, false, g2_x_f);

        compute_gradient(F_g1, sc, true, g1_y_c);
        compute_gradient(F_g1, sc, false, g1_x_c);
        compute_gradient(F_g2, sc, true, g2_y_c);
        compute_gradient(F_g2, sc, false, g2_x_c);

        // Accumulate products over mask
        double sum_q_f = 0.0, sum_q_c = 0.0;
        double sum_q_naive_f = 0.0, sum_q_naive_c = 0.0;
        int n_pts = 0;

        for (int i = 0; i < h2; i++) {
            const uint8_t *m_row = mask ? (mask + (ptrdiff_t)i * stride_mask) : nullptr;
            const size_t offset = (size_t)i * (size_t)w2;
            for (int j = 0; j < w2; j++) {
                if (m_row && !m_row[j]) continue;
                const size_t idx = offset + (size_t)j;
                const double gy1_f = g1_y_f[idx], gx1_f = g1_x_f[idx];
                const double gy2_f = g2_y_f[idx], gx2_f = g2_x_f[idx];
                const double gy1_c = g1_y_c[idx], gx1_c = g1_x_c[idx];
                const double gy2_c = g2_y_c[idx], gx2_c = g2_x_c[idx];

                // Cross-gradient product
                const double qf = gy1_f * gy2_f + gx1_f * gx2_f;
                const double qc = gy1_c * gy2_c + gx1_c * gx2_c;
                sum_q_f += qf;
                sum_q_c += qc;

                // Naive gradient product
                const double ly_f = 0.5 * (gy1_f + gy2_f), lx_f = 0.5 * (gx1_f + gx2_f);
                const double ly_c = 0.5 * (gy1_c + gy2_c), lx_c = 0.5 * (gx1_c + gx2_c);
                sum_q_naive_f += ly_f * ly_f + lx_f * lx_f;
                sum_q_naive_c += ly_c * ly_c + lx_c * lx_c;

                n_pts++;
            }
        }

        out->n_points = n_pts;
        if (n_pts > 0) {
            out->q_f = sum_q_f / (double)n_pts;
            out->q_c = sum_q_c / (double)n_pts;
            out->q_naive_f = sum_q_naive_f / (double)n_pts;
            out->q_naive_c = sum_q_naive_c / (double)n_pts;

            if (out->q_c > 0.0) {
                out->rho2 = out->q_f / out->q_c;
                if (out->rho2 > 0.0) out->rho = std::sqrt(out->rho2);
                out->sigma_eq = 2.0 * sigma_from_rho(out->rho2, sf, sc); // sensor px
            }

            if (out->q_naive_c > 0.0) {
                const double rho2_naive = out->q_naive_f / out->q_naive_c;
                out->sigma_naive = 2.0 * sigma_from_rho(rho2_naive, sf, sc); // sensor px
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        out->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_raw_mosaic_split_green_steepness(const ic_image *win_img, int32_t cfa,
                                                                      const double black[4], double sf, double sc,
                                                                      const uint8_t *mask, ptrdiff_t stride_mask,
                                                                      sharp_rawsteep *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(win_img && out && cfa >= 0 && cfa <= 3, "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const int H = wv.height, W = wv.width;
        if (H < 8 || W < 8) return IC_E_SMALL;

        const int H2 = H / 2, W2 = W / 2;
        const int rr = (cfa >> 1) & 1, rc = cfa & 1;

        const int r_g1 = rr, c_g1 = 1 - rc;
        const int r_g2 = 1 - rr, c_g2 = rc;

        const double b_g1 = black ? black[1] : 0.0;
        const double b_g2 = black ? black[2] : 0.0;

        // Extract G1 and G2 planes with black subtraction
        std::vector<uint16_t> g1_plane((size_t)H2 * (size_t)W2);
        std::vector<uint16_t> g2_plane((size_t)H2 * (size_t)W2);

        const uint16_t *win_p = wv.data;
        const ptrdiff_t stride = wv.stride;

        for (int i = 0; i < H2; i++) {
            const uint16_t *row1 = win_p + (ptrdiff_t)(2 * i + r_g1) * stride + c_g1;
            const uint16_t *row2 = win_p + (ptrdiff_t)(2 * i + r_g2) * stride + c_g2;
            uint16_t *dst1 = &g1_plane[(size_t)i * (size_t)W2];
            uint16_t *dst2 = &g2_plane[(size_t)i * (size_t)W2];
            for (int j = 0; j < W2; j++) {
                const double v1 = (double)row1[2 * j] - b_g1;
                const double v2 = (double)row2[2 * j] - b_g2;
                dst1[j] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(v1)));
                dst2[j] = (uint16_t)std::min(65535.0, std::max(0.0, std::round(v2)));
            }
        }

        // Relative displacement of G2 from G1 in half-res plane units
        const double dr = (double)(r_g1 - r_g2) * 0.5;
        const double dc = (double)(c_g1 - c_g2) * 0.5;

        return sharp_raw_split_green_steepness(g1_plane.data(), W2, g2_plane.data(), W2, H2, W2, dr, dc, sf, sc, mask,
                                               stride_mask, out);
    });
}
