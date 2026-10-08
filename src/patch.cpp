/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: Generic Non-Neural Landmark/Patch Tracker with Texture Saliency & Drift Gating.
 * Implementation of sharp_patch_saliency and sharp_patch_step.
 */
#include "sharp/patch.h"
#include "api_util.h"
#include "internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

/* Fast zero-mean normalized cross-correlation between a pre-meaned template and candidate window. */
struct TplStats {
    int w = 0, h = 0;
    std::vector<float> data;
    double mean = 0.0;
    double var_sum = 0.0;
};

static bool init_template(const uint8_t *img, int img_w, int img_h, ptrdiff_t stride, int x0, int y0, int tw, int th,
                          TplStats &out)
{
    if (!img || tw <= 0 || th <= 0 || x0 < 0 || y0 < 0 || x0 + tw > img_w || y0 + th > img_h) { return false; }
    out.w = tw;
    out.h = th;
    out.data.resize((size_t)tw * th);

    double sum = 0.0;
    for (int y = 0; y < th; ++y) {
        const uint8_t *row = img + (ptrdiff_t)(y0 + y) * stride + x0;
        for (int x = 0; x < tw; ++x) { sum += (double)row[x]; }
    }
    const double N = (double)(tw * th);
    const double mean = sum / N;
    out.mean = mean;

    double var_sum = 0.0;
    for (int y = 0; y < th; ++y) {
        const uint8_t *row = img + (ptrdiff_t)(y0 + y) * stride + x0;
        float *out_row = out.data.data() + (size_t)y * tw;
        for (int x = 0; x < tw; ++x) {
            double diff = (double)row[x] - mean;
            out_row[x] = (float)diff;
            var_sum += diff * diff;
        }
    }
    out.var_sum = var_sum;
    return var_sum > 1e-4;
}

static float calc_ncc(const TplStats &tpl, const uint8_t *img, int img_w, int img_h, ptrdiff_t stride, int x0, int y0)
{
    const int tw = tpl.w;
    const int th = tpl.h;
    if (tpl.var_sum <= 1e-4) return -1.0f;

    double sum_i = 0.0;
    double sum_i2 = 0.0;
    double sum_ti = 0.0;

    for (int y = 0; y < th; ++y) {
        const float *t_row = tpl.data.data() + (size_t)y * tw;
        int iy = y0 + y;
        if (iy < 0) iy = 0;
        else if (iy >= img_h) iy = img_h - 1;

        const uint8_t *row = img + (ptrdiff_t)iy * stride;
        for (int x = 0; x < tw; ++x) {
            int ix = x0 + x;
            if (ix < 0) ix = 0;
            else if (ix >= img_w) ix = img_w - 1;

            double val = (double)row[ix];
            sum_i += val;
            sum_i2 += val * val;
            sum_ti += (double)t_row[x] * val;
        }
    }

    const double N = (double)(tw * th);
    const double mean_i = sum_i / N;
    const double var_i = sum_i2 - N * mean_i * mean_i;
    if (var_i <= 1e-4) return -1.0f;

    // sum_ti is sum(t * i) = sum((T - mean_T) * I) = sum((T - mean_T) * (I - mean_I))
    const double denom = std::sqrt(tpl.var_sum * var_i);
    if (denom <= 1e-6) return -1.0f;

    float score = (float)(sum_ti / denom);
    return std::clamp(score, -1.0f, 1.0f);
}

static void subpixel_peak(const std::vector<float> &grid, int gw, int gh, int peak_x, int peak_y, float &sub_x,
                          float &sub_y)
{
    sub_x = (float)peak_x;
    sub_y = (float)peak_y;

    if (peak_x > 0 && peak_x + 1 < gw) {
        float s0 = grid[(size_t)peak_y * gw + peak_x];
        float sm = grid[(size_t)peak_y * gw + (peak_x - 1)];
        float sp = grid[(size_t)peak_y * gw + (peak_x + 1)];
        float denom = 2.0f * (2.0f * s0 - sp - sm);
        if (denom > 1e-5f) {
            float dx = (sp - sm) / denom;
            sub_x += std::clamp(dx, -0.5f, 0.5f);
        }
    }

    if (peak_y > 0 && peak_y + 1 < gh) {
        float s0 = grid[(size_t)peak_y * gw + peak_x];
        float sm = grid[(size_t)(peak_y - 1) * gw + peak_x];
        float sp = grid[(size_t)(peak_y + 1) * gw + peak_x];
        float denom = 2.0f * (2.0f * s0 - sp - sm);
        if (denom > 1e-5f) {
            float dy = (sp - sm) / denom;
            sub_y += std::clamp(dy, -0.5f, 0.5f);
        }
    }
}

} // namespace

extern "C" {

SHARP_API ic_status sharp_patch_saliency(const ic_image *patch, sharp_patch_saliency_result *res)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(patch && res, "null argument");

        const auto v = sharp::view_of<const uint8_t>(patch, IC_GREY);
        const int W = v.width;
        const int H = v.height;
        ic::require(W >= 3 && H >= 3, "patch too small");

        // 1. Intensity mean and RMS contrast
        double sum = 0.0;
        double sum_sq = 0.0;
        const size_t total_px = (size_t)W * H;

        for (int y = 0; y < H; ++y) {
            const uint8_t *row = v.data + (ptrdiff_t)y * v.stride;
            for (int x = 0; x < W; ++x) {
                double val = (double)row[x];
                sum += val;
                sum_sq += val * val;
            }
        }

        const double mean = sum / (double)total_px;
        const double variance = std::max(0.0, (sum_sq / (double)total_px) - (mean * mean));
        const float rms_contrast = (float)std::sqrt(variance);

        // 2. Gradients and 2x2 structure tensor
        double sum_ix2 = 0.0;
        double sum_iy2 = 0.0;
        double sum_ixiy = 0.0;
        int grad_count = 0;

        for (int y = 1; y < H - 1; ++y) {
            const uint8_t *row = v.data + (ptrdiff_t)y * v.stride;
            const uint8_t *row_prev = v.data + (ptrdiff_t)(y - 1) * v.stride;
            const uint8_t *row_next = v.data + (ptrdiff_t)(y + 1) * v.stride;

            for (int x = 1; x < W - 1; ++x) {
                // Sobel 3x3 gradient
                float gx = (-1.0f * (float)row_prev[x - 1] + 1.0f * (float)row_prev[x + 1] + -2.0f * (float)row[x - 1] +
                            2.0f * (float)row[x + 1] + -1.0f * (float)row_next[x - 1] + 1.0f * (float)row_next[x + 1]) /
                           8.0f;

                float gy = (-1.0f * (float)row_prev[x - 1] - 2.0f * (float)row_prev[x] - 1.0f * (float)row_prev[x + 1] +
                            1.0f * (float)row_next[x - 1] + 2.0f * (float)row_next[x] + 1.0f * (float)row_next[x + 1]) /
                           8.0f;

                sum_ix2 += (double)(gx * gx);
                sum_iy2 += (double)(gy * gy);
                sum_ixiy += (double)(gx * gy);
                grad_count++;
            }
        }

        float lambda_min = 0.0f;
        float trace = 0.0f;

        if (grad_count > 0) {
            const double inv_n = 1.0 / (double)grad_count;
            const double jxx = sum_ix2 * inv_n;
            const double jyy = sum_iy2 * inv_n;
            const double jxy = sum_ixiy * inv_n;

            const double tr = jxx + jyy;
            const double det = std::max(0.0, jxx * jyy - jxy * jxy);
            const double disc = std::max(0.0, tr * tr - 4.0 * det);

            trace = (float)tr;
            lambda_min = (float)(0.5 * (tr - std::sqrt(disc)));
        }

        res->min_eigenvalue = lambda_min;
        res->trace = trace;
        res->rms_contrast = rms_contrast;
        res->is_trackable = (lambda_min >= 15.0f && rms_contrast >= 10.0f) ? 1 : 0;

        return IC_OK;
    });
}

SHARP_API ic_status sharp_patch_step(const ic_image *ref_patch, const ic_image *cur_crop, float search_radius,
                                     sharp_patch_step_result *res)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(ref_patch && cur_crop && res, "null argument");

        const auto ref_v = sharp::view_of<const uint8_t>(ref_patch, IC_GREY);
        const auto cur_v = sharp::view_of<const uint8_t>(cur_crop, IC_GREY);

        const int W_r = ref_v.width, H_r = ref_v.height;
        const int W_c = cur_v.width, H_c = cur_v.height;
        ic::require(W_r >= 8 && H_r >= 8 && W_c >= 8 && H_c >= 8, "crop too small");

        float R_req = std::max(1.0f, search_radius);

        int T_w = 0, T_h = 0;
        int ref_tx0 = 0, ref_ty0 = 0;
        int cur_cx0 = 0, cur_cy0 = 0;

        if (W_r == W_c && H_r == H_c) {
            // Both are matching search crops centered on landmark
            int margin = (int)std::ceil(R_req);
            margin = std::min(margin, std::min(W_r - 8, H_r - 8) / 2);
            margin = std::max(1, margin);

            T_w = W_r - 2 * margin;
            T_h = H_r - 2 * margin;
            ref_tx0 = margin;
            ref_ty0 = margin;
            cur_cx0 = margin;
            cur_cy0 = margin;
            R_req = (float)margin;
        } else if (W_r <= W_c && H_r <= H_c) {
            // ref_patch is template patch, cur_crop is larger search region
            T_w = W_r;
            T_h = H_r;
            ref_tx0 = 0;
            ref_ty0 = 0;
            cur_cx0 = (W_c - W_r) / 2;
            cur_cy0 = (H_c - H_r) / 2;
            int max_rx = std::min(cur_cx0, W_c - W_r - cur_cx0);
            int max_ry = std::min(cur_cy0, H_c - H_r - cur_cy0);
            R_req = std::min(R_req, (float)std::min(max_rx, max_ry));
            if (R_req < 1.0f) R_req = 1.0f;
        } else {
            return IC_E_ARG;
        }

        const int R_int = (int)std::ceil(R_req);
        const int grid_w = 2 * R_int + 1;
        const int grid_h = 2 * R_int + 1;
        const size_t grid_sz = (size_t)grid_w * grid_h;

        // 1. Prepare forward template
        TplStats fwd_tpl;
        if (!init_template(ref_v.data, W_r, H_r, ref_v.stride, ref_tx0, ref_ty0, T_w, T_h, fwd_tpl)) {
            res->dx = 0.0f;
            res->dy = 0.0f;
            res->ncc = -1.0f;
            res->psr = 0.0f;
            res->fb_error = 999.0f;
            res->is_valid = 0;
            return IC_OK;
        }

        // 2. Forward search in cur_crop
        std::vector<float> fwd_grid(grid_sz, -1.0f);
        float best_ncc = -2.0f;
        int best_u = 0, best_v = 0;

        for (int v = -R_int; v <= R_int; ++v) {
            int cy = cur_cy0 + v;
            for (int u = -R_int; u <= R_int; ++u) {
                int cx = cur_cx0 + u;
                float score = calc_ncc(fwd_tpl, cur_v.data, W_c, H_c, cur_v.stride, cx, cy);
                size_t g_idx = (size_t)(v + R_int) * grid_w + (u + R_int);
                fwd_grid[g_idx] = score;

                if (score > best_ncc) {
                    best_ncc = score;
                    best_u = u;
                    best_v = v;
                }
            }
        }

        // Forward subpixel peak
        float sub_u_f = (float)best_u;
        float sub_v_f = (float)best_v;
        subpixel_peak(fwd_grid, grid_w, grid_h, best_u + R_int, best_v + R_int, sub_u_f, sub_v_f);
        float dx_f = sub_u_f - (float)R_int;
        float dy_f = sub_v_f - (float)R_int;

        // Peak-to-sidelobe ratio (PSR)
        double side_sum = 0.0;
        double side_sq = 0.0;
        int side_count = 0;
        const int peak_gx = best_u + R_int;
        const int peak_gy = best_v + R_int;

        for (int gy = 0; gy < grid_h; ++gy) {
            for (int gx = 0; gx < grid_w; ++gx) {
                if (std::abs(gx - peak_gx) <= 2 && std::abs(gy - peak_gy) <= 2) {
                    continue; // Skip 5x5 peak mask
                }
                float val = fwd_grid[(size_t)gy * grid_w + gx];
                side_sum += (double)val;
                side_sq += (double)(val * val);
                side_count++;
            }
        }

        float psr = 0.0f;
        if (side_count >= 4) {
            double side_mean = side_sum / (double)side_count;
            double side_var = std::max(0.0, (side_sq / (double)side_count) - (side_mean * side_mean));
            double side_std = std::sqrt(side_var);
            psr = (float)(((double)best_ncc - side_mean) / (side_std + 1e-5));
        } else {
            psr = best_ncc > 0.5f ? 20.0f : 0.0f;
        }

        // 3. Backward search: extract candidate template from cur_crop at (dx_f, dy_f)
        int cand_cx = cur_cx0 + (int)std::lround(dx_f);
        int cand_cy = cur_cy0 + (int)std::lround(dy_f);

        TplStats bwd_tpl;
        if (!init_template(cur_v.data, W_c, H_c, cur_v.stride, cand_cx, cand_cy, T_w, T_h, bwd_tpl)) {
            res->dx = dx_f;
            res->dy = dy_f;
            res->ncc = best_ncc;
            res->psr = psr;
            res->fb_error = 999.0f;
            res->is_valid = 0;
            return IC_OK;
        }

        // Search in ref_patch around candidate position (cand_cx, cand_cy)
        std::vector<float> bwd_grid(grid_sz, -1.0f);
        float best_bwd_ncc = -2.0f;
        int best_bu = 0, best_bv = 0;

        for (int v = -R_int; v <= R_int; ++v) {
            int ry = cand_cy + v;
            for (int u = -R_int; u <= R_int; ++u) {
                int rx = cand_cx + u;
                float score = calc_ncc(bwd_tpl, ref_v.data, W_r, H_r, ref_v.stride, rx, ry);
                size_t g_idx = (size_t)(v + R_int) * grid_w + (u + R_int);
                bwd_grid[g_idx] = score;

                if (score > best_bwd_ncc) {
                    best_bwd_ncc = score;
                    best_bu = u;
                    best_bv = v;
                }
            }
        }

        // Backward subpixel peak
        float sub_u_b = (float)best_bu;
        float sub_v_b = (float)best_bv;
        subpixel_peak(bwd_grid, grid_w, grid_h, best_bu + R_int, best_bv + R_int, sub_u_b, sub_v_b);
        float dx_b = sub_u_b - (float)R_int;
        float dy_b = sub_v_b - (float)R_int;

        // Forward-backward consistency error
        float fb_error = std::hypot(dx_f + dx_b, dy_f + dy_b);

        res->dx = dx_f;
        res->dy = dy_f;
        res->ncc = best_ncc;
        res->psr = psr;
        res->fb_error = fb_error;
        res->is_valid = (fb_error <= 2.5f && best_ncc >= 0.40f) ? 1 : 0;

        return IC_OK;
    });
}

} // extern "C"
