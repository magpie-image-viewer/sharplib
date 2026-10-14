/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Heat Box maps: the per-tile parts of the AF Box Edges, RAW Detail and RAW Noise readings; see include/sharp/heatbox.h.
 * Edges and noise run the debug instantiation of the measurement kernel (the same arithmetic as the scored one, plus
 * recording) and read what it recorded. RAW Detail is a double-precision spatial decomposition of the lum_features
 * cross-spectrum sums (Parseval), written from the definition in rawfeat_impl.inl. One translation unit, no ISA paths
 * of its own. */
#include "api_util.h"
#include "internal.h"
#define POCKETFFT_NAMESPACE sharp_pocketfft_heatbox
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace sharp {
namespace {

namespace pf = POCKETFFT_NAMESPACE;
typedef std::complex<double> cd;

const double PI = 3.14159265358979323846;
const double PRIOR_R = -1.5, PRIOR_VAR = 0.25, Z_FLOOR = 0.3; /* as rawfeat.cpp: posterior of log10(S_B2 / S_REF) */

double ms_since(std::chrono::steady_clock::time_point t0)
{ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

/* the scored quantile of the measurement kernel (kernels_impl.inl quantile_sorted): sorts v, linear interpolation */
float quantile_sorted(std::vector<float> &v, double q)
{
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double pos = q * (double)(v.size() - 1);
    const size_t lo = (size_t)pos;
    const double f = pos - (double)lo;
    if (lo + 1 >= v.size()) return v[lo];
    return (float)((1.0 - f) * v[lo] + f * v[lo + 1]);
}

/* sharp_measure_debug's region, conversion and kernel call, with the capture kept by the caller. Fills *out (the scored
 * features) and dc, and R: the analysed region in image pixels. Returns a SHARP_E_* code (0 = ok). */
int run_capture(const ic_image *img, const ic_box *box, float iso, sharp_features *out, DebugCapture &dc, int R[4])
{
    const IBox ib(box);
    init_features(out);
    int b[4];
    const int isa = current_isa();
    const KernelTable *kt = table_for(isa);
    TLS &t = tls();
    if (img->pixel == IC_U8) {
        auto v = view_of<const uint8_t>(img, IC_GREY);
        if (!region(v.width, v.height, ib.v, b, R)) return SHARP_E_SMALL;
        const int W = R[2] - R[0], H = R[3] - R[1];
        if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
        kt->to_f32(v.data + (ptrdiff_t)R[1] * v.stride + R[0], v.stride, W, H, t.Y.data());
    } else {
        auto v = view_of<const float>(img, IC_GREY);
        if (!region(v.width, v.height, ib.v, b, R)) return SHARP_E_SMALL;
        if (!region_finite(v.data, v.stride, R)) return SHARP_E_ARG;
        const int W = R[2] - R[0], H = R[3] - R[1];
        if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
        for (int y = 0; y < H; y++)
            memcpy(t.Y.data() + (size_t)y * W, v.data + (ptrdiff_t)(R[1] + y) * v.stride + R[0],
                   sizeof(float) * (size_t)W);
    }
    const int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    const int W = R[2] - R[0], H = R[3] - R[1];
    out->box = ic_box{b[0], b[1], b[2], b[3]};
    out->crop_w = W;
    out->crop_h = H;
    kt->measure_dbg(t.Y.data(), W, H, bx, iso, params(), t.ws, *out, dc);
    return SHARP_OK;
}

/* numpy.hanning(M) in double */
void hanning(int M, std::vector<double> &w, double *s2)
{
    w.resize((size_t)M);
    double acc = 0;
    for (int i = 0; i < M; i++) {
        w[(size_t)i] = 0.5 + 0.5 * std::cos(PI * (double)(1 - M + 2 * i) / (double)(M - 1));
        acc += w[(size_t)i] * w[(size_t)i];
    }
    *s2 = acc;
}

bool finite4(const double *v)
{ return v && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]); }

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_heatbox_edge_map(const ic_image *img, const ic_box *box, float iso,
                                                      sharp_heatbox_edges *out, sharp_heatbox_edge_tile *tiles,
                                                      int32_t capacity)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out && capacity >= 0 && (tiles || capacity == 0),
                    "null argument or negative capacity");
        const auto t0 = std::chrono::steady_clock::now();
        std::memset(out, 0, sizeof *out);
        out->version = SHARP_HEATBOX_VERSION;
        sharp_features f;
        DebugCapture dc;
        int R[4];
        const int rc = run_capture(img, box, iso, &f, dc, R);
        if (rc != SHARP_OK) return to_status(rc);
        const Params &P = params();
        out->tile_px = P.tile;
        out->min_cand = P.min_cand;
        out->min_edge_px = P.min_edge_px;
        out->es_q50_scored = f.es_q50;
        out->es_q75_scored = f.es_q75;
        out->es_max_scored = f.es_max;
        out->n_tiles = (int32_t)dc.legacy.size();
        std::vector<float> tv, t2;
        const int32_t n = std::min<int32_t>(out->n_tiles, capacity);
        for (size_t i = 0; i < dc.legacy.size(); i++) {
            const DebugLegacyTile &s = dc.legacy[i];
            const bool q = std::isfinite(s.value);
            if (q) tv.push_back(s.value);
            if ((int32_t)i < n) {
                tiles[i] = sharp_heatbox_edge_tile{s.x0 + R[0], s.y0 + R[1], s.x1 + R[0], s.y1 + R[1],
                                                   s.ncand,     s.nsel,      q ? 1 : 0,   s.value};
            }
        }
        out->n_qualified = (int32_t)tv.size();
        out->es_q50 = out->es_q75 = out->es_max = NAN;
        if (!tv.empty()) {
            t2 = tv;
            out->es_q50 = quantile_sorted(t2, 0.5);
            out->es_q75 = quantile_sorted(t2, 0.75);
            out->es_max = *std::max_element(tv.begin(), tv.end());
        }
        out->total_ms = ms_since(t0);
        ic::require(capacity >= out->n_tiles, "tile buffer too small; n_tiles holds the capacity needed");
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_heatbox_noise_map(const ic_image *img, const ic_box *box, float iso,
                                                       sharp_heatbox_noise *out, sharp_heatbox_noise_block *blocks,
                                                       int32_t capacity)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out && capacity >= 0 && (blocks || capacity == 0),
                    "null argument or negative capacity");
        const auto t0 = std::chrono::steady_clock::now();
        std::memset(out, 0, sizeof *out);
        out->version = SHARP_HEATBOX_VERSION;
        out->range_thr = out->noise_sigma = out->noise_sigma_scored = NAN;
        sharp_features f;
        DebugCapture dc;
        int R[4];
        const int rc = run_capture(img, box, iso, &f, dc, R);
        if (rc != SHARP_OK) return to_status(rc);
        out->blocks_x = dc.blocks_x;
        out->blocks_y = dc.blocks_y;
        out->n_blocks = dc.blocks_x * dc.blocks_y;
        out->origin_x = R[0];
        out->origin_y = R[1];
        out->range_thr = dc.range_thr;
        out->noise_sigma_scored = f.noise_sigma;
        std::vector<float> sel;
        const int32_t n = std::min<int32_t>(out->n_blocks, capacity);
        for (int i = 0; i < out->n_blocks && (size_t)i < dc.block_sigma.size(); i++) {
            const bool used = dc.block_used[(size_t)i] != 0;
            if (used) sel.push_back(dc.block_sigma[(size_t)i]);
            if (i < n) {
                const int by = i / dc.blocks_x, bx = i % dc.blocks_x;
                blocks[i] = sharp_heatbox_noise_block{R[0] + bx * 16,
                                                      R[1] + by * 16,
                                                      used ? 1 : 0,
                                                      dc.block_ok[(size_t)i] ? 0 : 1,
                                                      dc.block_sigma[(size_t)i],
                                                      dc.block_range[(size_t)i],
                                                      dc.block_grey[(size_t)i]};
            }
        }
        out->n_used = (int32_t)sel.size();
        if (!sel.empty()) {
            const float s = quantile_sorted(sel, 0.5) / 0.62f;
            out->noise_sigma = s > 0.0f ? s : NAN;
        }
        out->total_ms = ms_since(t0);
        ic::require(capacity >= out->n_blocks, "block buffer too small; n_blocks holds the capacity needed");
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_heatbox_detail_map(const ic_image *win_img, int32_t cfa, const double black[4],
                                                        const double ob_var[4], double iso,
                                                        const sharp_raw_noise *noise, int32_t tile_px,
                                                        sharp_heatbox_detail *out, sharp_heatbox_detail_tile *tiles,
                                                        int32_t capacity)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(win_img && out && cfa >= 0 && cfa <= 3 && finite4(black) && finite4(ob_var) && std::isfinite(iso) &&
                        iso > 0 && noise && tile_px >= 8 && (tile_px & 1) == 0 && capacity >= 0 &&
                        (tiles || capacity == 0),
                    "invalid argument");
        const auto t0 = std::chrono::steady_clock::now();
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const int W = wv.width & ~1, H = wv.height & ~1;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::memset(out, 0, sizeof *out);
        out->version = SHARP_HEATBOX_VERSION;
        out->width = W;
        out->height = H;
        out->tile_px = tile_px;
        out->s_b2 = out->s_ref = out->n_b2 = out->n_ref = out->a = out->w2 = out->z_b2 = out->z_ref = nan;
        out->lum_r2post = out->lum_z2_log10 = nan;
        if (W < 8 || H < 8) return to_status(SHARP_E_SMALL);
        double a_iso = nan;
        {
            const ic_status rc = sharp_raw_noise_a(iso, noise, &a_iso);
            if (rc != IC_OK) return rc;
        }

        const int red_row = (cfa >> 1) & 1, red_col = cfa & 1;
        const size_t NN = (size_t)W * H;
        const int H2 = H / 2, W2 = W / 2;
        /* plane of a parity pair: 0 R, 1 G1 (red row), 2 G2 (red column), 3 B */
        auto plane_of = [&](int py, int px) {
            const bool ry = py == red_row, rx = px == red_col;
            return ry ? (rx ? 0 : 1) : (rx ? 2 : 3);
        };
        double mean_raw[4] = {0, 0, 0, 0};
        for (int y = 0; y < H; y++) {
            const uint16_t *row = wv.data + (ptrdiff_t)y * wv.stride;
            double acc[2] = {0, 0};
            for (int x = 0; x < W; x += 2) {
                acc[0] += row[x];
                acc[1] += row[x + 1];
            }
            mean_raw[plane_of(y & 1, 0)] += acc[0];
            mean_raw[plane_of(y & 1, 1)] += acc[1];
        }
        for (double &m : mean_raw) m /= (double)H2 * (double)W2;

        std::vector<double> hy, hx;
        double sy2 = 0, sx2 = 0;
        hanning(H, hy, &sy2);
        hanning(W, hx, &sx2);
        const double w2 = sy2 * sx2;

        /* a: windowed (G1 + G2); c: windowed (R + B); both mean-removed per plane and zero-filled */
        std::vector<double> a(NN, 0.0), c(NN, 0.0);
        for (int y = 0; y < H; y++) {
            const uint16_t *row = wv.data + (ptrdiff_t)y * wv.stride;
            for (int x = 0; x < W; x++) {
                const int p = plane_of(y & 1, x & 1);
                const double v = ((double)row[x] - mean_raw[p]) * (hy[(size_t)y] * hx[(size_t)x]);
                ((p == 1 || p == 2) ? a : c)[(size_t)y * W + x] = v;
            }
        }

        const int WC = W / 2 + 1;
        std::vector<cd> A((size_t)H * WC), C((size_t)H * WC);
        const pf::shape_t shape{(size_t)H, (size_t)W}, axes{0, 1};
        const pf::stride_t sr{(ptrdiff_t)((size_t)W * sizeof(double)), (ptrdiff_t)sizeof(double)},
            sc{(ptrdiff_t)((size_t)WC * sizeof(cd)), (ptrdiff_t)sizeof(cd)};
        pf::r2c<double>(shape, sr, sc, axes, true, a.data(), A.data(), 1.0, 1);
        pf::r2c<double>(shape, sr, sc, axes, true, c.data(), C.data(), 1.0, 1);

        /* band masks on the half spectrum, numpy fftfreq cells, hypot(fx, fy) in [lo, hi); Hermitian weights for the
         * cell counts (a cell with 0 < kx < W / 2 stands for itself and its mirror) */
        const double inv_h = 1.0 / (double)H, inv_w = 1.0 / (double)W;
        const double lo[2] = {0.05, 0.15}, hi[2] = {0.10, 0.25};
        const double Ntot = (double)NN;
        double ncell[2] = {0, 0};
        std::vector<cd> MA((size_t)H * WC), MC((size_t)H * WC);
        std::vector<double> am(NN), cm(NN);
        const int ntx = (W + tile_px - 1) / tile_px, nty = (H + tile_px - 1) / tile_px;
        out->n_tx = ntx;
        out->n_ty = nty;
        out->n_tiles = ntx * nty;
        const int32_t n_out = std::min<int32_t>(out->n_tiles, capacity);
        std::vector<sharp_heatbox_detail_tile> tl((size_t)out->n_tiles);
        for (int ty = 0; ty < nty; ty++)
            for (int tx = 0; tx < ntx; tx++) {
                sharp_heatbox_detail_tile &t = tl[(size_t)ty * ntx + tx];
                t.x0 = tx * tile_px;
                t.y0 = ty * tile_px;
                t.x1 = std::min(t.x0 + tile_px, W);
                t.y1 = std::min(t.y0 + tile_px, H);
                t.s_b2 = t.s_ref = 0.0;
                double e = 0;
                for (int y = t.y0; y < t.y1; y++)
                    for (int x = t.x0; x < t.x1; x++) {
                        const double w = hy[(size_t)y] * hx[(size_t)x];
                        e += w * w;
                    }
                t.w2_share = e / w2;
            }
        for (int band = 0; band < 2; band++) {
            std::fill(MA.begin(), MA.end(), cd(0, 0));
            std::fill(MC.begin(), MC.end(), cd(0, 0));
            double cnt = 0;
            for (int ky = 0; ky < H; ky++) {
                const double fy = (double)(ky < (H + 1) / 2 ? ky : ky - H) * inv_h;
                for (int kx = 0; kx < WC; kx++) {
                    const double f = std::hypot((double)kx * inv_w, fy);
                    if (!(f >= lo[band] && f < hi[band])) continue;
                    const size_t i = (size_t)ky * WC + kx;
                    MA[i] = A[i];
                    MC[i] = C[i];
                    const double wgt = (kx == 0 || 2 * kx == W) ? 1.0 : 2.0;
                    cnt += wgt;
                }
            }
            ncell[band] = cnt;
            const double scale = 1.0 / Ntot;
            pf::c2r<double>(shape, sc, sr, axes, false, MA.data(), am.data(), scale, 1);
            pf::c2r<double>(shape, sc, sr, axes, false, MC.data(), cm.data(), scale, 1);
            /* s(x) = N (a c_band + c a_band) / 2, summed per tile */
            for (int ty = 0; ty < nty; ty++)
                for (int tx = 0; tx < ntx; tx++) {
                    sharp_heatbox_detail_tile &t = tl[(size_t)ty * ntx + tx];
                    double s = 0;
                    for (int y = t.y0; y < t.y1; y++)
                        for (int x = t.x0; x < t.x1; x++) {
                            const size_t i = (size_t)y * W + x;
                            s += a[i] * cm[i] + c[i] * am[i];
                        }
                    (band == 0 ? t.s_ref : t.s_b2) = 0.5 * Ntot * s;
                }
        }
        double tb2 = 0, tref = 0;
        for (const auto &t : tl) {
            tb2 += t.s_b2;
            tref += t.s_ref;
        }
        for (int i = 0; i < n_out; i++) tiles[i] = tl[(size_t)i];

        const double w24 = w2 / 4.0;
        for (int p = 0; p < 4; p++) {
            out->mean[p] = mean_raw[p] - black[p];
            out->noise[p] = (a_iso * std::max(out->mean[p], 0.0) + ob_var[p]) * w24;
        }
        const double vpb = (out->noise[1] + out->noise[2]) * (out->noise[0] + out->noise[3]);
        out->s_b2 = tb2;
        out->s_ref = tref;
        out->n_b2 = ncell[1];
        out->n_ref = ncell[0];
        out->a = a_iso;
        out->w2 = w2;
        out->z_ref = tref / std::sqrt(std::max(vpb * ncell[0], 1e-9));
        out->z_b2 = tb2 / std::sqrt(std::max(vpb * ncell[1], 1e-9));
        const double r2 = tref > 0 ? std::log10(std::max(tb2, 1e-3 * std::fabs(tref)) / tref) : nan;
        const double ln10 = std::log(10.0);
        const double z2f = std::max(out->z_b2, Z_FLOOR), zrf = std::max(out->z_ref, Z_FLOOR);
        const double v = (1.0 / (z2f * z2f) + 1.0 / (zrf * zrf)) / (ln10 * ln10);
        const double rhat = std::isfinite(r2) ? r2 : -3.0;
        out->lum_r2post = (rhat / v + PRIOR_R / PRIOR_VAR) / (1.0 / v + 1.0 / PRIOR_VAR);
        out->lum_z2_log10 = std::log10(z2f);
        out->total_ms = ms_since(t0);
        ic::require(capacity >= out->n_tiles, "tile buffer too small; n_tiles holds the capacity needed");
        return IC_OK;
    });
}
