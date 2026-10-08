/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: Bird Eye & Rigid Head Tracker (sharp_eye_detect, sharp_head_step). */
#include "sharp/eye.h"
#include "api_util.h"
#include "internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct FrstPeak {
    float x = 0.0f;
    float y = 0.0f;
    float score = 0.0f;
    float radius = 0.0f;
    float glint_x = 0.0f;
    float glint_y = 0.0f;
    int has_glint = 0;
    float contrast = 0.0f;
};

/* Fast Radial Symmetry Transform on a specified window [win_x0, win_x1] x [win_y0, win_y1].
 * When win_x0 < 0, the entire crop is used. */
static bool run_frst(const uint8_t *data, int W, int H, ptrdiff_t stride, float r_min, float r_max, int win_x0,
                     int win_y0, int win_x1, int win_y1, FrstPeak &out)
{
    if (!data || W < 3 || H < 3 || r_min <= 0.0f || r_max < r_min) return false;

    if (win_x0 < 0) {
        win_x0 = 1;
        win_y0 = 1;
        win_x1 = W - 2;
        win_y1 = H - 2;
    } else {
        win_x0 = std::max(1, win_x0);
        win_y0 = std::max(1, win_y0);
        win_x1 = std::min(W - 2, win_x1);
        win_y1 = std::min(H - 2, win_y1);
    }
    if (win_x0 > win_x1 || win_y0 > win_y1) return false;

    // Discrete radii: 1.0 px step for small eyes (r < 8.0) to capture tiny passerine/wagtail eyes
    std::vector<float> r_vals;
    for (float r = r_min; r <= r_max + 1e-4f;) {
        r_vals.push_back(r);
        r += (r < 8.0f ? 1.0f : 2.0f);
    }
    if (r_vals.empty()) r_vals.push_back(r_min);
    const int num_r = (int)r_vals.size();

    // The gradient region is win expanded by r_max + 1 to collect all pupil-boundary votes
    const int pad = (int)std::ceil(r_max) + 1;
    const int grad_x0 = std::max(1, win_x0 - pad);
    const int grad_y0 = std::max(1, win_y0 - pad);
    const int grad_x1 = std::min(W - 2, win_x1 + pad);
    const int grad_y1 = std::min(H - 2, win_y1 + pad);

    const int win_w = win_x1 - win_x0 + 1;
    const int win_h = win_y1 - win_y0 + 1;
    const size_t win_sz = (size_t)win_w * win_h;

    std::vector<float> acc(win_sz, 0.0f);
    std::vector<float> r_acc((size_t)num_r * win_sz, 0.0f);

    // Compute gradients and accumulate votes per radius
    for (int y = grad_y0; y <= grad_y1; ++y) {
        const uint8_t *row = data + (ptrdiff_t)y * stride;
        const uint8_t *row_prev = data + (ptrdiff_t)(y - 1) * stride;
        const uint8_t *row_next = data + (ptrdiff_t)(y + 1) * stride;

        for (int x = grad_x0; x <= grad_x1; ++x) {
            float gx = (float)(row[x + 1] - row[x - 1]) * 0.5f;
            float gy = (float)(row_next[x] - row_prev[x]) * 0.5f;
            float mag = std::sqrt(gx * gx + gy * gy);

            if (mag < 12.0f) continue;

            float ux = gx / mag;
            float uy = gy / mag;

            for (int ri = 0; ri < num_r; ++ri) {
                float r = r_vals[ri];
                // Dark pupil center: gradient points away from center, so step -r * u
                int cx = (int)std::lround((float)x - r * ux);
                int cy = (int)std::lround((float)y - r * uy);

                if (cx >= win_x0 && cx <= win_x1 && cy >= win_y0 && cy <= win_y1) {
                    int lx = cx - win_x0;
                    int ly = cy - win_y0;
                    size_t idx = (size_t)ly * win_w + lx;
                    r_acc[(size_t)ri * win_sz + idx] += mag;
                }
            }
        }
    }

    // Combine across radii using maximum to prevent multi-radius interference
    for (size_t idx = 0; idx < win_sz; ++idx) {
        float m = 0.0f;
        for (int ri = 0; ri < num_r; ++ri) {
            float val = r_acc[(size_t)ri * win_sz + idx];
            if (val > m) m = val;
        }
        acc[idx] = m;
    }

    // Find peak within window
    float best_score = 0.0f;
    int best_lx = -1, best_ly = -1;

    for (int ly = 0; ly < win_h; ++ly) {
        for (int lx = 0; lx < win_w; ++lx) {
            float s = acc[(size_t)ly * win_w + lx];
            if (s > best_score) {
                best_score = s;
                best_lx = lx;
                best_ly = ly;
            }
        }
    }

    if (best_score <= 0.0f || best_lx < 0 || best_ly < 0) {
        out.x = (float)(win_x0 + win_x1) * 0.5f;
        out.y = (float)(win_y0 + win_y1) * 0.5f;
        out.score = 0.0f;
        out.radius = (r_min + r_max) * 0.5f;
        out.has_glint = 0;
        out.contrast = 0.0f;
        return true;
    }

    // Best radius at peak
    size_t peak_idx = (size_t)best_ly * win_w + best_lx;
    int best_ri = 0;
    float max_r_score = -1.0f;
    for (int ri = 0; ri < num_r; ++ri) {
        float rs = r_acc[(size_t)ri * win_sz + peak_idx];
        if (rs > max_r_score) {
            max_r_score = rs;
            best_ri = ri;
        }
    }
    float pupil_radius = r_vals[best_ri];

    // Subpixel refinement on the best-radius accumulator slice
    const float *best_r_acc = &r_acc[(size_t)best_ri * win_sz];
    float sub_dx = 0.0f, sub_dy = 0.0f;
    if (best_lx > 0 && best_lx < win_w - 1) {
        float v_C = best_r_acc[best_ly * win_w + best_lx];
        float v_L = best_r_acc[best_ly * win_w + (best_lx - 1)];
        float v_R = best_r_acc[best_ly * win_w + (best_lx + 1)];
        float denom = 2.0f * (2.0f * v_C - v_L - v_R);
        if (denom > 1e-6f) {
            sub_dx = (v_R - v_L) / denom;
            sub_dx = std::max(-0.5f, std::min(0.5f, sub_dx));
        }
    }
    if (best_ly > 0 && best_ly < win_h - 1) {
        float v_C = best_r_acc[best_ly * win_w + best_lx];
        float v_U = best_r_acc[(best_ly - 1) * win_w + best_lx];
        float v_D = best_r_acc[(best_ly + 1) * win_w + best_lx];
        float denom = 2.0f * (2.0f * v_C - v_U - v_D);
        if (denom > 1e-6f) {
            sub_dy = (v_D - v_U) / denom;
            sub_dy = std::max(-0.5f, std::min(0.5f, sub_dy));
        }
    }

    const int px = win_x0 + best_lx;
    const int py = win_y0 + best_ly;
    out.x = (float)px + sub_dx;
    out.y = (float)py + sub_dy;
    out.score = best_score;
    out.radius = pupil_radius;

    // Catchlight search within radius r of peak
    int max_pixel = -1, min_pixel = 256;
    const int r_int = (int)std::ceil(pupil_radius);

    for (int y = std::max(0, py - r_int); y <= std::min(H - 1, py + r_int); ++y) {
        const uint8_t *row = data + (ptrdiff_t)y * stride;
        for (int x = std::max(0, px - r_int); x <= std::min(W - 1, px + r_int); ++x) {
            float dist_sq = (float)((x - px) * (x - px) + (y - py) * (y - py));
            if (dist_sq <= pupil_radius * pupil_radius) {
                int val = row[x];
                if (val > max_pixel) max_pixel = val;
                if (val < min_pixel) min_pixel = val;
            }
        }
    }

    if (max_pixel >= 200 && (max_pixel - min_pixel) >= 80) {
        float sum_w = 0.0f;
        float sum_wx = 0.0f;
        float sum_wy = 0.0f;
        const int thresh = std::max(200, max_pixel - 20);
        for (int y = std::max(0, py - r_int); y <= std::min(H - 1, py + r_int); ++y) {
            const uint8_t *row = data + (ptrdiff_t)y * stride;
            for (int x = std::max(0, px - r_int); x <= std::min(W - 1, px + r_int); ++x) {
                float dist_sq = (float)((x - px) * (x - px) + (y - py) * (y - py));
                if (dist_sq <= pupil_radius * pupil_radius) {
                    int val = row[x];
                    if (val >= thresh) {
                        float w = (float)val;
                        sum_w += w;
                        sum_wx += (float)x * w;
                        sum_wy += (float)y * w;
                    }
                }
            }
        }
        if (sum_w > 0.0f) {
            out.has_glint = 1;
            out.glint_x = sum_wx / sum_w;
            out.glint_y = sum_wy / sum_w;
        } else {
            out.has_glint = 0;
            out.glint_x = 0.0f;
            out.glint_y = 0.0f;
        }
    } else {
        out.has_glint = 0;
        out.glint_x = 0.0f;
        out.glint_y = 0.0f;
    }

    // Contrast: pupil minimum (inner 0.6 r) vs iris/surround maximum (0.8 r to 1.6 r)
    int p_min = 255;
    int s_max = 0;
    const int r_outer = (int)std::ceil(pupil_radius * 1.6f);
    const float inner_r2 = (pupil_radius * 0.6f) * (pupil_radius * 0.6f);
    const float ring_in2 = (pupil_radius * 0.8f) * (pupil_radius * 0.8f);
    const float ring_out2 = (pupil_radius * 1.6f) * (pupil_radius * 1.6f);

    for (int y = std::max(0, py - r_outer); y <= std::min(H - 1, py + r_outer); ++y) {
        const uint8_t *row = data + (ptrdiff_t)y * stride;
        for (int x = std::max(0, px - r_outer); x <= std::min(W - 1, px + r_outer); ++x) {
            float dist_sq = (float)((x - px) * (x - px) + (y - py) * (y - py));
            int val = row[x];
            if (dist_sq <= inner_r2) {
                // If glint detected, ignore saturated highlight pixels in pupil minimum
                if (!out.has_glint || val < 200) {
                    if (val < p_min) p_min = val;
                }
            } else if (dist_sq >= ring_in2 && dist_sq <= ring_out2) {
                if (val > s_max) s_max = val;
            }
        }
    }
    if (p_min > 255) p_min = min_pixel;
    out.contrast = std::max(0.0f, (float)(s_max - p_min));

    return true;
}

/* 4x4 linear system solver via Gaussian elimination with partial pivoting */
static bool solve4x4(const double A[4][4], const double b[4], double x[4])
{
    double M[4][5];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) M[r][c] = A[r][c];
        M[r][4] = b[r];
    }
    for (int i = 0; i < 4; ++i) {
        int max_r = i;
        double max_val = std::abs(M[i][i]);
        for (int r = i + 1; r < 4; ++r) {
            double val = std::abs(M[r][i]);
            if (val > max_val) {
                max_val = val;
                max_r = r;
            }
        }
        if (max_val < 1e-12) return false;
        if (max_r != i) {
            for (int c = i; c < 5; ++c) std::swap(M[i][c], M[max_r][c]);
        }
        double pivot = M[i][i];
        for (int c = i; c < 5; ++c) M[i][c] /= pivot;
        for (int r = 0; r < 4; ++r) {
            if (r != i) {
                double factor = M[r][i];
                for (int c = i; c < 5; ++c) M[r][c] -= factor * M[i][c];
            }
        }
    }
    for (int r = 0; r < 4; ++r) x[r] = M[r][4];
    return true;
}

/* Bilinear sample with spatial gradient */
static inline bool sample_bilinear(const uint8_t *img, int w, int h, ptrdiff_t stride, float x, float y, float &val,
                                   float &gx, float &gy)
{
    int x0 = (int)std::floor(x);
    int y0 = (int)std::floor(y);
    if (x0 < 0 || x0 + 1 >= w || y0 < 0 || y0 + 1 >= h) return false;

    float fx = x - (float)x0;
    float fy = y - (float)y0;

    const uint8_t *row0 = img + (ptrdiff_t)y0 * stride;
    const uint8_t *row1 = img + (ptrdiff_t)(y0 + 1) * stride;

    float p00 = row0[x0];
    float p10 = row0[x0 + 1];
    float p01 = row1[x0];
    float p11 = row1[x0 + 1];

    val = (1.0f - fx) * (1.0f - fy) * p00 + fx * (1.0f - fy) * p10 + (1.0f - fx) * fy * p01 + fx * fy * p11;

    gx = (1.0f - fy) * (p10 - p00) + fy * (p11 - p01);
    gy = (1.0f - fx) * (p01 - p00) + fx * (p11 - p10);
    return true;
}

} // namespace

extern "C" {

SHARP_API ic_status sharp_eye_detect(const ic_image *crop, float r_min, float r_max, sharp_eye_result *res)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(crop && res, "null argument");
        ic::require(r_min > 0.0f && r_max >= r_min, "invalid radius bounds");

        const auto v = sharp::view_of<const uint8_t>(crop, IC_GREY);
        ic::require(v.width >= 3 && v.height >= 3, "crop too small");

        FrstPeak peak;
        if (!run_frst(v.data, v.width, v.height, v.stride, r_min, r_max, -1, -1, -1, -1, peak)) {
            return IC_E_INTERNAL;
        }

        res->x = peak.x;
        res->y = peak.y;
        res->radius = peak.radius;
        res->score = peak.score;
        res->glint_x = peak.glint_x;
        res->glint_y = peak.glint_y;
        res->has_glint = peak.has_glint;
        res->contrast = peak.contrast;
        return IC_OK;
    });
}

SHARP_API ic_status sharp_head_step(const ic_image *ref_head, const ic_image *cur_crop, float ref_eye_x,
                                    float ref_eye_y, sharp_head_step_result *res)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(ref_head && cur_crop && res, "null argument");

        const auto ref_v = sharp::view_of<const uint8_t>(ref_head, IC_GREY);
        const auto cur_v = sharp::view_of<const uint8_t>(cur_crop, IC_GREY);

        const int W_T = ref_v.width, H_T = ref_v.height;
        const int W_I = cur_v.width, H_I = cur_v.height;
        ic::require(W_T >= 8 && H_T >= 8 && W_I >= 8 && H_I >= 8, "head patch too small");

        const float c_x_T = (float)W_T * 0.5f;
        const float c_y_T = (float)H_T * 0.5f;
        const float c_x_I = (float)W_I * 0.5f;
        const float c_y_I = (float)H_I * 0.5f;

        // 1. Lucas-Kanade 4-DOF Similarity Transform [dx, dy, dtheta, ds]
        double p[4] = {0.0, 0.0, 0.0, 0.0}; // dx, dy, dtheta, ds
        double sum_sq_err = 0.0;
        int valid_pixels = 0;

        const int max_iters = 5;
        for (int iter = 0; iter < max_iters; ++iter) {
            double H_mat[4][4] = {{0}};
            double g_vec[4] = {0};
            sum_sq_err = 0.0;
            valid_pixels = 0;

            const double cos_t = (1.0 + p[3]) * std::cos(p[2]);
            const double sin_t = (1.0 + p[3]) * std::sin(p[2]);

            for (int y = 1; y < H_T - 1; ++y) {
                const uint8_t *ref_row = ref_v.data + (ptrdiff_t)y * ref_v.stride;
                double dy_T = (double)y - c_y_T;

                for (int x = 1; x < W_T - 1; ++x) {
                    double dx_T = (double)x - c_x_T;

                    double x_prime = (double)c_x_I + p[0] + (cos_t * dx_T - sin_t * dy_T);
                    double y_prime = (double)c_y_I + p[1] + (sin_t * dx_T + cos_t * dy_T);

                    float I_val = 0.0f, I_gx = 0.0f, I_gy = 0.0f;
                    if (!sample_bilinear(cur_v.data, W_I, H_I, cur_v.stride, (float)x_prime, (float)y_prime, I_val,
                                         I_gx, I_gy)) {
                        continue;
                    }

                    double T_val = (double)ref_row[x];
                    double err = T_val - (double)I_val;
                    sum_sq_err += err * err;
                    valid_pixels++;

                    // Steepest descent images
                    double J[4];
                    J[0] = (double)I_gx;
                    J[1] = (double)I_gy;
                    J[2] = -(double)I_gx * dy_T + (double)I_gy * dx_T;
                    J[3] = (double)I_gx * dx_T + (double)I_gy * dy_T;

                    for (int r = 0; r < 4; ++r) {
                        g_vec[r] += J[r] * err;
                        for (int c = 0; c < 4; ++c) { H_mat[r][c] += J[r] * J[c]; }
                    }
                }
            }

            if (valid_pixels < (W_T * H_T) / 4) break;

            // Diagonal damping for stability
            for (int i = 0; i < 4; ++i) { H_mat[i][i] += 1e-3 * (H_mat[i][i] + 1.0); }

            double dp[4] = {0};
            if (!solve4x4(H_mat, g_vec, dp)) break;

            p[0] += dp[0];
            p[1] += dp[1];
            p[2] += dp[2];
            p[3] += dp[3];

            double dp_norm_sq = dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2] + dp[3] * dp[3];
            if (dp_norm_sq < 1e-6) break;
        }

        float lk_residual = valid_pixels > 0 ? (float)(std::sqrt(sum_sq_err / (double)valid_pixels) / 255.0) : 1.0f;

        // 2. Predict eye location
        const double cos_t = (1.0 + p[3]) * std::cos(p[2]);
        const double sin_t = (1.0 + p[3]) * std::sin(p[2]);
        const double eye_dx_T = (double)ref_eye_x - c_x_T;
        const double eye_dy_T = (double)ref_eye_y - c_y_T;

        float pred_eye_x = (float)((double)c_x_I + p[0] + (cos_t * eye_dx_T - sin_t * eye_dy_T));
        float pred_eye_y = (float)((double)c_y_I + p[1] + (sin_t * eye_dx_T + cos_t * eye_dy_T));

        // 3. Local FRST: measure prior score on ref_head around ref_eye
        int r_ref_x0 = (int)std::lround(ref_eye_x - 24.0f);
        int r_ref_y0 = (int)std::lround(ref_eye_y - 24.0f);
        int r_ref_x1 = (int)std::lround(ref_eye_x + 24.0f);
        int r_ref_y1 = (int)std::lround(ref_eye_y + 24.0f);

        FrstPeak prior_peak;
        run_frst(ref_v.data, W_T, H_T, ref_v.stride, 2.0f, 20.0f, r_ref_x0, r_ref_y0, r_ref_x1, r_ref_y1, prior_peak);
        float prior_score = prior_peak.score;

        // Local FRST: measure current peak on cur_crop around predicted eye
        int r_cur_x0 = (int)std::lround(pred_eye_x - 24.0f);
        int r_cur_y0 = (int)std::lround(pred_eye_y - 24.0f);
        int r_cur_x1 = (int)std::lround(pred_eye_x + 24.0f);
        int r_cur_y1 = (int)std::lround(pred_eye_y + 24.0f);

        FrstPeak cur_peak;
        run_frst(cur_v.data, W_I, H_I, cur_v.stride, 2.0f, 20.0f, r_cur_x0, r_cur_y0, r_cur_x1, r_cur_y1, cur_peak);

        res->dx = (float)p[0];
        res->dy = (float)p[1];
        res->dtheta = (float)p[2];
        res->dscale = (float)(1.0 + p[3]);
        res->lk_residual = lk_residual;
        res->eye_score = cur_peak.score;

        // Occluded if symmetry peak collapses AND drops below detection floor
        if (prior_score > 0.0f && (cur_peak.score < 0.15f * prior_score && cur_peak.score < 40.0f)) {
            res->is_occluded = 1;
            res->eye_x = pred_eye_x;
            res->eye_y = pred_eye_y;
        } else {
            res->is_occluded = 0;
            res->eye_x = cur_peak.x;
            res->eye_y = cur_peak.y;
        }

        return IC_OK;
    });
}

} // extern "C"
