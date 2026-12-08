/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Public C ABI of the measure, model, ISA and CR3 / JPEG front ends. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "internal.h"
#include <imgcore/isa.hpp>
#include <imgcore/pool.hpp>

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

using namespace sharp;

namespace sharp {

/* ------------------------------------------------------------------ CPU detection */

/* detection is imgcore's (ic::best_isa, ic::isa_available); the SHARP_ISA_* constants equal ic::Isa's values */
static std::atomic<int> g_isa{-1};
static std::mutex g_mutex;

static int best_isa() { return (int)ic::best_isa(); }

/* a path this build and CPU can run: scalar always, the best path and the x86 paths below it */
static bool isa_ok(int isa) { return ic::isa_available((ic::Isa)isa); }

/* SHARP_ISA, or SHARP_SIMD when SHARP_ISA is unset: scalar|avx2|avx512|neon or 0..3 */
static int parse_isa_env()
{
    const char *e = getenv("SHARP_ISA");
    if (!e || !*e) e = getenv("SHARP_SIMD");
    if (!e || !*e) return -1;
    if (!strcmp(e, "scalar") || !strcmp(e, "0")) return SHARP_ISA_SCALAR;
    if (!strcmp(e, "avx2") || !strcmp(e, "1")) return SHARP_ISA_AVX2;
    if (!strcmp(e, "avx512") || !strcmp(e, "2")) return SHARP_ISA_AVX512;
    if (!strcmp(e, "neon") || !strcmp(e, "3")) return SHARP_ISA_NEON;
    return -1;
}

int current_isa()
{
    int v = g_isa.load(std::memory_order_acquire);
    if (v >= 0) return v;
    std::lock_guard<std::mutex> lk(g_mutex);
    v = g_isa.load();
    if (v >= 0) return v;
    int want = parse_isa_env();
    v = (want >= 0 && isa_ok(want)) ? want : best_isa();
    g_isa.store(v, std::memory_order_release);
    return v;
}

const KernelTable *table_for(int isa)
{
#if defined(SHARP_HAVE_X86)
    if (isa == SHARP_ISA_AVX512) return isa_avx512::table();
    if (isa == SHARP_ISA_AVX2) return isa_avx2::table();
#elif defined(SHARP_HAVE_WASM128)
    (void)isa; /* WebAssembly: one path, the SIMD128 kernels (an Emscripten build with -msimd128) */
    return isa_wasm128::table();
#else
    (void)isa; /* NEON uses the baseline kernel table; only vecops has NEON code */
#endif
    return isa_scalar::table();
}
} // namespace sharp


/* ================================================================== public API */

extern "C" {

SHARP_API int32_t sharp_abi_version(void) { return SHARP_ABI_VERSION; }

SHARP_API int32_t sharp_struct_size(int32_t id)
{
    switch (id) {
    case SHARP_STRUCT_FEATURES: return (int32_t)sizeof(sharp_features);
    case SHARP_STRUCT_DEBUG: return (int32_t)sizeof(sharp_debug);
    case SHARP_STRUCT_MASK_EX: return (int32_t)sizeof(sharp_subject_features_ex);
    case SHARP_STRUCT_DN_PARAMS: return (int32_t)sizeof(sharp_dn_params);
    case SHARP_STRUCT_MH_PARAMS: return (int32_t)sizeof(sharp_mh_params);
    case SHARP_STRUCT_KLT_PARAMS: return (int32_t)sizeof(sharp_klt_params);
    case SHARP_STRUCT_KLT_RESULT: return (int32_t)sizeof(sharp_klt_blob);
    case SHARP_STRUCT_PDIFF_PARAMS: return (int32_t)sizeof(sharp_pdiff_params);
    case SHARP_STRUCT_PDIFF_RESULT: return (int32_t)sizeof(sharp_pdiff_blob);
    case SHARP_STRUCT_RAW_EDGE_WIDTH: return (int32_t)sizeof(sharp_raw_edge_width);
    case SHARP_STRUCT_RAW_GATED_CROSS: return (int32_t)sizeof(sharp_raw_gated_cross);
    case SHARP_STRUCT_RAW_GREEN_DETAIL: return (int32_t)sizeof(sharp_raw_green_detail);
    case SHARP_STRUCT_RAW_BAND_LADDER: return (int32_t)sizeof(sharp_raw_band_ladder);
    case SHARP_STRUCT_HEATBOX_EDGES: return (int32_t)sizeof(sharp_heatbox_edges);
    case SHARP_STRUCT_HEATBOX_DETAIL: return (int32_t)sizeof(sharp_heatbox_detail);
    case SHARP_STRUCT_HEATBOX_NOISE: return (int32_t)sizeof(sharp_heatbox_noise);
    case SHARP_STRUCT_HEAT_EDGE: return (int32_t)sizeof(sharp_heat_edge);
    case SHARP_STRUCT_HEAT_GREEN: return (int32_t)sizeof(sharp_heat_green);
    case SHARP_STRUCT_RAW_CUTOFF: return (int32_t)sizeof(sharp_raw_cutoff_result);
    case SHARP_STRUCT_FUSION_INPUT: return (int32_t)sizeof(sharp_fusion_input);
    case SHARP_STRUCT_FUSION_RESULT: return (int32_t)sizeof(sharp_fusion_result);
    case SHARP_STRUCT_FUSION_USER: return (int32_t)sizeof(sharp_fusion_user);
    case SHARP_STRUCT_FUSION_BURST_CACHE: return (int32_t)sizeof(sharp_fusion_burst_cache);
    case SHARP_STRUCT_OB_PARAMS: return (int32_t)sizeof(sharp_ob_params);
    case SHARP_STRUCT_OB_MEASURE: return (int32_t)sizeof(sharp_ob_measure);
    case SHARP_STRUCT_EMPTY_TARGET2: return (int32_t)sizeof(sharp_empty_target2);
    case SHARP_STRUCT_MATCH_PART: return (int32_t)sizeof(sharp_match_part_result);
    case SHARP_STRUCT_DEFOCUS_PARAMS: return (int32_t)sizeof(sharp_defocus_params);
    case SHARP_STRUCT_CRAWL: return (int32_t)sizeof(sharp_crawl_res);
    case SHARP_STRUCT_MODEL: return (int32_t)sizeof(sharp_model);
    case SHARP_STRUCT_DEBUG_TILE: return (int32_t)sizeof(sharp_debug_tile);
    case SHARP_STRUCT_DEBUG_POINT: return (int32_t)sizeof(sharp_debug_point);
    case SHARP_STRUCT_SUBJECT_FEATURES: return (int32_t)sizeof(sharp_subject_features);
    case SHARP_STRUCT_MASK_TILE: return (int32_t)sizeof(sharp_mask_tile);
    case SHARP_STRUCT_SUBJECT: return (int32_t)sizeof(sharp_subject);
    case SHARP_STRUCT_BLOB: return (int32_t)sizeof(sharp_blob);
    case SHARP_STRUCT_RAW_NOISE: return (int32_t)sizeof(sharp_raw_noise);
    case SHARP_STRUCT_RAWFEAT: return (int32_t)sizeof(sharp_rawfeat);
    case SHARP_STRUCT_DN_INFO: return (int32_t)sizeof(sharp_dn_info);
    case SHARP_STRUCT_MH_INFO: return (int32_t)sizeof(sharp_mh_info);
    case SHARP_STRUCT_KLT_INFO: return (int32_t)sizeof(sharp_klt_info);
    case SHARP_STRUCT_KLT_STEP: return (int32_t)sizeof(sharp_klt_step);
    case SHARP_STRUCT_PDIFF_INFO: return (int32_t)sizeof(sharp_pdiff_info);
    case SHARP_STRUCT_PDIFF_FRAME: return (int32_t)sizeof(sharp_pdiff_frame);
    case SHARP_STRUCT_PDIFF_TARGET: return (int32_t)sizeof(sharp_pdiff_target);
    case SHARP_STRUCT_DEFOCUS_INFO: return (int32_t)sizeof(sharp_defocus_info);
    case SHARP_STRUCT_DEFOCUS_CUE: return (int32_t)sizeof(sharp_defocus_cue);
    case SHARP_STRUCT_PTRACK_PARAMS: return (int32_t)sizeof(sharp_ptrack_params);
    case SHARP_STRUCT_PTRACK_CAND: return (int32_t)sizeof(sharp_ptrack_cand);
    case SHARP_STRUCT_PTRACK_INPUT: return (int32_t)sizeof(sharp_ptrack_input);
    case SHARP_STRUCT_PTRACK_TIMES: return (int32_t)sizeof(sharp_ptrack_times);
    case SHARP_STRUCT_NOISE_FRAME: return (int32_t)sizeof(sharp_noise_frame);
    case SHARP_STRUCT_EYE_RESULT: return (int32_t)sizeof(sharp_eye_result);
    case SHARP_STRUCT_HEAD_STEP_RESULT: return (int32_t)sizeof(sharp_head_step_result);
    case SHARP_STRUCT_PATCH_SALIENCY_RESULT: return (int32_t)sizeof(sharp_patch_saliency_result);
    case SHARP_STRUCT_PATCH_STEP_RESULT: return (int32_t)sizeof(sharp_patch_step_result);
    default: return 0;
    }
}

SHARP_API const char *sharp_last_error(void) { return ic::last_error(); }

SHARP_API ic_status sharp_profile_ms(double *out16, int32_t reset)
{
    return ic::api_guard([&]() -> ic_status {
        for (int i = 0; i < 16; i++) {
            if (out16) out16[i] = g_stage_ms[i];
            if (reset) g_stage_ms[i] = 0;
        }
        return IC_OK;
    });
}

SHARP_API const char *sharp_isa_name(int32_t isa)
{
    switch (isa) {
    case SHARP_ISA_SCALAR: return "scalar";
    case SHARP_ISA_AVX2: return "avx2";
    case SHARP_ISA_AVX512: return "avx512";
    case SHARP_ISA_NEON: return "neon";
    default: return "?";
    }
}

SHARP_API ic_status sharp_isa_available(int32_t isa, int32_t *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out, "null argument");
        *out = isa_ok(isa) ? 1 : 0;
        return IC_OK;
    });
}

SHARP_API ic_status sharp_get_isa(int32_t *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out, "null argument");
        *out = current_isa();
        return IC_OK;
    });
}

SHARP_API ic_status sharp_set_isa(int32_t isa, int32_t *active)
{
    return ic::api_guard([&]() -> ic_status {
        std::lock_guard<std::mutex> lk(g_mutex);
        if (isa < 0) {
            g_isa.store(-1);
        } else {
            ic::require(isa_ok(isa), "this CPU or build cannot run that ISA path");
            g_isa.store(isa);
        }
        if (active) *active = g_isa.load() >= 0 ? g_isa.load() : best_isa();
        return IC_OK;
    });
}

SHARP_API ic_status sharp_model_default(sharp_model *m)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(m, "null argument");
        model_default(m);
        return IC_OK;
    });
}
SHARP_API ic_status sharp_model_legacy(sharp_model *m)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(m, "null argument");
        model_legacy(m);
        return IC_OK;
    });
}
SHARP_API ic_status sharp_model_get(sharp_model *m)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(m, "null argument");
        *m = model();
        return IC_OK;
    });
}
SHARP_API ic_status sharp_model_set(const sharp_model *m)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(m, "null argument");
        std::lock_guard<std::mutex> lk(g_model_mutex);
        g_model = *m;
        g_model_init = true;
        return IC_OK;
    });
}
SHARP_API ic_status sharp_classify(sharp_features *f, float iso)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(f, "null argument");
        classify(f, iso, model());
        return IC_OK;
    });
}

SHARP_API const char *sharp_level_name(int32_t level)
{
    static const char *names[] = {"nodata", "soft", "unsure", "likely", "sharp", "noedge", "wrongpart"};
    return level >= 0 && level < 7 ? names[level] : "?";
}

/* the measurement of a box of an 8-bit grey image; returns a core code */
static int measure_u8_core(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                           sharp_features *out, const Params *tp = nullptr)
{
    init_features(out);
    int b[4], R[4];
    if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
    int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    out->box = ic_box{b[0], b[1], b[2], b[3]};
    return measure_crop_u8(img + (ptrdiff_t)R[1] * stride + R[0], stride, R[2] - R[0], R[3] - R[1], bx, iso, out, tp);
}

/* the same for a float grey image; every value of the analysed crop must be finite */
static int measure_f32_core(const float *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                            sharp_features *out, const Params *tp = nullptr)
{
    const Params &P = tp ? *tp : params();
    init_features(out);
    int b[4], R[4];
    if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
    if (!region_finite(img, stride, R)) return SHARP_E_ARG;
    int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    out->box = ic_box{b[0], b[1], b[2], b[3]};
    auto t0 = std::chrono::steady_clock::now();
    const KernelTable *kt = table_for(current_isa());
    TLS &t = tls();
    const int W = R[2] - R[0], H = R[3] - R[1];
    size_t n = (size_t)W * H;
    if (t.Y.size() < n) t.Y.resize(n);
    for (int y = 0; y < H; y++)
        memcpy(t.Y.data() + (size_t)y * W, img + (ptrdiff_t)(R[1] + y) * stride + R[0], sizeof(float) * (size_t)W);
    out->crop_w = W;
    out->crop_h = H;
    kt->measure(t.Y.data(), W, H, bx, iso, P, t.ws, *out);
    texture_finish(t.ws.tex, P, out);
    classify(out, iso, model());
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

SHARP_API ic_status sharp_measure(const ic_image *img, const ic_box *box, float iso, sharp_features *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out, "null argument");
        const IBox b(box);
        if (img->pixel == IC_U8) {
            auto v = view_of<const uint8_t>(img, IC_GREY);
            return to_status(measure_u8_core(v.data, v.width, v.height, v.stride, b.v, iso, out));
        }
        auto v = view_of<const float>(img, IC_GREY);
        return to_status(measure_f32_core(v.data, v.width, v.height, v.stride, b.v, iso, out));
    });
}

/* the constants of sharp_measure with another tile size: the cell is tile / 4, and the candidate and top-10 % floors
 * keep their density per pixel ((tile / 160)^2 of the 160 px floors, rounded to the nearest integer) */
static Params tile_params(int32_t tile_px)
{
    Params P = params();
    const double a = (double)tile_px * tile_px / (160.0 * 160.0);
    P.tile = tile_px;
    P.min_cand = (int)std::lround(params().min_cand * a);
    P.min_edge_px = (int)std::lround(params().min_edge_px * a);
    return P;
}

SHARP_API ic_status sharp_measure_tile(const ic_image *img, const ic_box *box, float iso, int32_t tile_px,
                                       sharp_features *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out, "null argument");
        ic::require(tile_px >= 32 && tile_px <= 960 && tile_px % 4 == 0, "tile_px must be a multiple of 4 in 32..960");
        const IBox b(box);
        const Params P = tile_params(tile_px);
        if (img->pixel == IC_U8) {
            auto v = view_of<const uint8_t>(img, IC_GREY);
            return to_status(measure_u8_core(v.data, v.width, v.height, v.stride, b.v, iso, out, &P));
        }
        auto v = view_of<const float>(img, IC_GREY);
        return to_status(measure_f32_core(v.data, v.width, v.height, v.stride, b.v, iso, out, &P));
    });
}

SHARP_API ic_status sharp_measure_tiles_tp(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                           int32_t n_tiles, sharp_features *out, float *es_q75,
                                           const ic_image *range_floor, float taper_alpha, float taper_wmin)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out, "null argument");
        ic::require(std::isfinite(taper_alpha) && taper_alpha >= 0.0f && taper_alpha <= 1.0f,
                    "taper_alpha must be in 0..1");
        ic::require(taper_alpha == 0.0f || (std::isfinite(taper_wmin) && taper_wmin > 0.0f && taper_wmin <= 1.0f),
                    "taper_wmin must be in (0, 1]");
        ic::require(n_tiles >= 0 && n_tiles <= 8, "n_tiles must be 0..8");
        ic::require(n_tiles == 0 || (tiles && es_q75), "null argument");
        const float *fl = nullptr;
        ptrdiff_t fl_stride = 0;
        if (range_floor) {
            auto fv = view_of<const float>(range_floor, IC_GREY);
            ic::require(fv.width >= (img->width + 1) / 2 && fv.height >= (img->height + 1) / 2,
                        "range_floor must cover the half grid of img");
            for (int y = 0; y < fv.height; y++)
                for (int x = 0; x < fv.width; x++) {
                    const float v = fv.data[(ptrdiff_t)y * fv.stride + x];
                    ic::require(std::isfinite(v) && v >= 0.0f, "range_floor must be finite and >= 0");
                }
            fl = fv.data;
            fl_stride = fv.stride;
        }
        LegacyReq rq[8];
        for (int32_t i = 0; i < n_tiles; i++) {
            ic::require(tiles[i] >= 32 && tiles[i] <= 960 && tiles[i] % 4 == 0,
                        "tile_px must be a multiple of 4 in 32..960");
            const Params P = tile_params(tiles[i]);
            rq[i] = LegacyReq{tiles[i], P.min_cand,  P.min_edge_px,
                              NAN,      taper_alpha, taper_alpha > 0.0f ? taper_wmin : 1.0f};
        }
        const IBox b(box);
        Workspace &ws = tls().ws;
        ws.legacy = rq;
        ws.n_legacy = n_tiles;
        ws.legacy_floor = fl;
        ws.legacy_floor_stride = fl_stride;
        ws.legacy_ox = ws.legacy_oy = 0;
        if (fl) { /* the analysed crop's origin in image px (measure_*_core crops to it) */
            int bb[4], RR[4];
            if (region(img->width, img->height, b.v, bb, RR)) {
                ws.legacy_ox = RR[0];
                ws.legacy_oy = RR[1];
            }
        }
        int rc;
        try {
            if (img->pixel == IC_U8) {
                auto v = view_of<const uint8_t>(img, IC_GREY);
                rc = measure_u8_core(v.data, v.width, v.height, v.stride, b.v, iso, out);
            } else {
                auto v = view_of<const float>(img, IC_GREY);
                rc = measure_f32_core(v.data, v.width, v.height, v.stride, b.v, iso, out);
            }
        } catch (...) {
            ws.legacy = nullptr;
            ws.n_legacy = 0;
            ws.legacy_floor = nullptr;
            throw;
        }
        ws.legacy = nullptr;
        ws.n_legacy = 0;
        ws.legacy_floor = nullptr;
        for (int32_t i = 0; i < n_tiles; i++) es_q75[i] = rc == SHARP_OK ? rq[i].q75 : (float)NAN;
        return to_status(rc);
    });
}

SHARP_API ic_status sharp_measure_tiles_nf(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                           int32_t n_tiles, sharp_features *out, float *es_q75,
                                           const ic_image *range_floor)
{ return sharp_measure_tiles_tp(img, box, iso, tiles, n_tiles, out, es_q75, range_floor, 0.0f, 1.0f); }

SHARP_API ic_status sharp_measure_tiles(const ic_image *img, const ic_box *box, float iso, const int32_t *tiles,
                                        int32_t n_tiles, sharp_features *out, float *es_q75)
{ return sharp_measure_tiles_nf(img, box, iso, tiles, n_tiles, out, es_q75, nullptr); }

SHARP_API void sharp_free_debug(sharp_debug *dbg)
{
    if (dbg) debug_release(dbg);
}

/* sharp_measure with the debug kernel: the same region, conversion and measurement */
SHARP_API ic_status sharp_measure_debug(const ic_image *img, const ic_box *box, float iso, sharp_features *out,
                                        sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    const ic_status rc = ic::api_guard([&]() -> ic_status {
        ic::require(img && box && out && dbg, "null argument");
        const IBox ib(box);
        init_features(out);
        int b[4], R[4];
        if (img->pixel == IC_U8) {
            auto v = view_of<const uint8_t>(img, IC_GREY);
            if (!region(v.width, v.height, ib.v, b, R)) return to_status(SHARP_E_SMALL);
            int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
            out->box = ic_box{b[0], b[1], b[2], b[3]};
            const int W = R[2] - R[0], H = R[3] - R[1];
            TLS &t = tls();
            if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
            table_for(current_isa())->to_f32(v.data + (ptrdiff_t)R[1] * v.stride + R[0], v.stride, W, H, t.Y.data());
            return to_status(measure_crop_debug(W, H, R, bx, iso, out, dbg));
        }
        auto v = view_of<const float>(img, IC_GREY);
        if (!region(v.width, v.height, ib.v, b, R)) return to_status(SHARP_E_SMALL);
        if (!region_finite(v.data, v.stride, R)) return to_status(SHARP_E_ARG);
        int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
        out->box = ic_box{b[0], b[1], b[2], b[3]};
        const int W = R[2] - R[0], H = R[3] - R[1];
        TLS &t = tls();
        if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
        for (int y = 0; y < H; y++)
            memcpy(t.Y.data() + (size_t)y * W, v.data + (ptrdiff_t)(R[1] + y) * v.stride + R[0],
                   sizeof(float) * (size_t)W);
        return to_status(measure_crop_debug(W, H, R, bx, iso, out, dbg));
    });
    if (rc != IC_OK && dbg) debug_release(dbg);
    return rc;
}

/* the grey image of a mask call, checked; the mask is a tight width x height array of bytes */
static ic::ImageView<const uint8_t> mask_view(const ic_image *gray) { return view_of<const uint8_t>(gray, IC_GREY); }

SHARP_API ic_status sharp_measure_mask(const ic_image *gray, const uint8_t *mask, float iso,
                                       sharp_subject_features *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(gray && mask && out, "null argument");
        auto v = mask_view(gray);
        return to_status(measure_mask(v.data, v.width, v.height, v.stride, mask, iso, out, nullptr));
    });
}

SHARP_API ic_status sharp_mask_debug(const ic_image *gray, const uint8_t *mask, float iso, sharp_subject_features *out,
                                     sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    const ic_status rc = ic::api_guard([&]() -> ic_status {
        ic::require(gray && mask && out && dbg, "null argument");
        auto v = mask_view(gray);
        return to_status(measure_mask(v.data, v.width, v.height, v.stride, mask, iso, out, dbg));
    });
    if (rc != IC_OK && dbg) debug_release(dbg);
    return rc;
}

SHARP_API ic_status sharp_mask_ex(const ic_image *gray, const uint8_t *mask, const uint8_t *exclude, float iso,
                                  int32_t flags, sharp_subject_features *out, sharp_subject_features_ex *ex,
                                  sharp_mask_tile *tiles, int32_t tiles_cap, sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (ex) memset(ex, 0, sizeof *ex);
    const ic_status rc = ic::api_guard([&]() -> ic_status {
        ic::require(gray && mask && out && ex, "null argument");
        ic::require(tiles_cap >= 0 && (tiles_cap == 0 || tiles), "invalid tile buffer");
        auto v = mask_view(gray);
        ex->es_c50_all_raw = ex->es_n50_all_raw = ex->ob_q25_all_raw = NAN;
        return to_status(measure_mask(v.data, v.width, v.height, v.stride, mask, iso, out, dbg, exclude, flags, ex,
                                      tiles, tiles_cap));
    });
    if (rc != IC_OK && dbg) debug_release(dbg);
    return rc;
}

SHARP_API ic_status sharp_jpeg_size(const void *jpeg, size_t size, int32_t *width, int32_t *height)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(jpeg && width && height, "null argument");
#if defined(SHARP_WITH_TURBOJPEG)
        TJ &t = tj();
        if (!t.h || tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return to_status(SHARP_E_JPEG);
        *width = tj3Get(t.h, TJPARAM_JPEGWIDTH);
        *height = tj3Get(t.h, TJPARAM_JPEGHEIGHT);
        return IC_OK;
#else
        (void)size;
        return to_status(SHARP_E_JPEG);
#endif
    });
}

SHARP_API ic_status sharp_measure_jpeg(const void *jpeg, size_t size, const ic_box *box, float iso, sharp_features *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(jpeg && box && out && size >= 4, "null argument or a JPEG shorter than 4 bytes");
        init_features(out);
#if defined(SHARP_WITH_TURBOJPEG)
        const IBox b(box);
        return to_status(jpeg_measure(jpeg, size, b.v, iso, out));
#else
        return to_status(SHARP_E_JPEG);
#endif
    });
}

/* the luma crop decode of [x0, x1) x [y0, y1) into out (stride in bytes); a core code */
static int jpeg_luma_core(const void *jpeg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out, ptrdiff_t stride)
{
    const uint8_t *j = (const uint8_t *)jpeg;
#if defined(SHARP_WITH_TURBOJPEG)
    const bool fast = use_fast_jpeg();
#else
    const bool fast = true;
#endif
    if (fast) {
        int W, H;
        if (jpeg_luma_size(j, size, &W, &H) == 0 && (x1 > W || y1 > H)) return SHARP_E_ARG;
        if (jpeg_luma_crop_u8(j, size, x0, y0, x1, y1, out, stride) == 0) return SHARP_OK;
    }
#if defined(SHARP_WITH_TURBOJPEG)
    /* the stream is one the luma decoder does not support: turbojpeg's cropped grey decode, its left
     * edge moved down to an iMCU boundary (the whole image for an unusual subsampling) */
    TJ &t = tj();
    if (!t.h || tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return SHARP_E_JPEG;
    const int W = tj3Get(t.h, TJPARAM_JPEGWIDTH), H = tj3Get(t.h, TJPARAM_JPEGHEIGHT);
    const int ss = tj3Get(t.h, TJPARAM_SUBSAMP);
    if (x1 > W || y1 > H) return SHARP_E_ARG;
    const bool crop = ss >= 0 && ss < TJ_NUMSAMP;
    tjregion cr = {0, 0, W, H};
    if (crop) {
        const int ax = x0 - x0 % tjMCUWidth[ss];
        cr = {ax, y0, x1 - ax, y1 - y0};
    }
    tjscalingfactor one = {1, 1};
    tj3SetScalingFactor(t.h, one);
    if (crop && tj3SetCroppingRegion(t.h, cr) < 0) return SHARP_E_JPEG;
    const size_t need = (size_t)cr.w * cr.h;
    if (t.buf.size() < need) t.buf.resize(need);
    const int rc = tj3Decompress8(t.h, (const unsigned char *)jpeg, size, t.buf.data(), cr.w, TJPF_GRAY);
    tjregion none = {0, 0, 0, 0};
    tj3SetCroppingRegion(t.h, none);
    if (rc < 0 && tj3GetErrorCode(t.h) == TJERR_FATAL) return SHARP_E_JPEG;
    const uint8_t *src = t.buf.data() + (crop ? 0 : (size_t)y0 * cr.w) + (x0 - cr.x);
    for (int y = 0; y < y1 - y0; y++) memcpy(out + (ptrdiff_t)y * stride, src + (size_t)y * cr.w, (size_t)(x1 - x0));
    return SHARP_OK;
#else
    return SHARP_E_JPEG;
#endif
}

SHARP_API ic_status sharp_jpeg_luma(const void *jpeg, size_t size, const ic_box *region, const ic_image *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(jpeg && region && out && size >= 4, "null argument or a JPEG shorter than 4 bytes");
        ic::require(region->x0 >= 0 && region->y0 >= 0 && region->x1 > region->x0 && region->y1 > region->y0,
                    "empty or negative region");
        auto v = view_of<uint8_t>(out, IC_GREY);
        ic::require(v.width == region->x1 - region->x0 && v.height == region->y1 - region->y0,
                    "the output image must be as large as the region");
        ic::require(v.stride > 0, "the output stride must be positive");
        return to_status(jpeg_luma_core(jpeg, size, region->x0, region->y0, region->x1, region->y1, v.data, v.stride));
    });
}

SHARP_API ic_status sharp_jpeg_decode(const void *jpeg, size_t size, const ic_box *region, int32_t scale_denom,
                                      const ic_image *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(jpeg && out && size >= 4, "null argument or a JPEG shorter than 4 bytes");
        ic::require(scale_denom == 1 || scale_denom == 2 || scale_denom == 4 || scale_denom == 8,
                    "scale_denom must be 1, 2, 4 or 8");
        ic::require(out->layout == IC_GREY || out->layout == IC_RGB8, "the output layout must be IC_GREY or IC_RGB8");
        int box[4];
        if (region) {
            ic::require(region->x0 >= 0 && region->y0 >= 0 && region->x1 > region->x0 && region->y1 > region->y0,
                        "empty or negative region");
            box[0] = region->x0, box[1] = region->y0, box[2] = region->x1, box[3] = region->y1;
        }
#if defined(SHARP_WITH_TURBOJPEG)
        const bool rgb = out->layout == IC_RGB8;
        auto v = view_of<uint8_t>(out, rgb ? IC_RGB8 : IC_GREY);
        ic::require(v.stride > 0, "the output stride must be positive");
        return to_status(jpeg_decode(jpeg, size, region ? box : nullptr, scale_denom, rgb ? 3 : 1, v.data, v.stride,
                                     v.width, v.height));
#else
        return to_status(SHARP_E_JPEG);
#endif
    });
}

SHARP_API ic_status sharp_cr3_jpeg(const char *path, sharp_blob **out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(path && out, "null argument");
        *out = nullptr;
        std::vector<uint8_t> jpg;
        uint64_t off = 0, sz = 0;
        const int rc = cr3_read_jpeg(path, jpg, &off, &sz);
        if (rc != SHARP_OK) return to_status(rc);
        /* one allocation: the header, then the bytes */
        sharp_blob *b = (sharp_blob *)malloc(sizeof(sharp_blob) + jpg.size());
        if (!b) return to_status(SHARP_E_NOMEM);
        b->data = (const uint8_t *)(b + 1);
        b->size = jpg.size();
        b->offset = (int64_t)off;
        memcpy(b + 1, jpg.data(), jpg.size());
        *out = b;
        return IC_OK;
    });
}

SHARP_API void sharp_free_blob(sharp_blob *b) { free(b); }

/* the measurement of the embedded JPEG of a CR3 file; a core code */
static int measure_cr3_core(const char *path, const int box[4], float iso, sharp_features *out)
{
    init_features(out);
#if defined(SHARP_WITH_TURBOJPEG)
    static thread_local std::vector<uint8_t> jpg;
    auto t0 = std::chrono::steady_clock::now();
    int rc = cr3_read_jpeg(path, jpg, nullptr, nullptr);
    g_stage_ms[10] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != SHARP_OK) return rc;
    /* the grain dump's file tag, reset also when jpeg_measure throws */
    struct GrainTag {
        explicit GrainTag(const char *p) { g_grain_tag = p; }
        ~GrainTag() { g_grain_tag = nullptr; }
    } tag(path);
    return jpeg_measure(jpg.data(), jpg.size(), box, iso, out);
#else
    (void)path;
    (void)box;
    (void)iso;
    return SHARP_E_JPEG;
#endif
}

SHARP_API ic_status sharp_measure_cr3(const char *path, const ic_box *box, float iso, sharp_features *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(path && box && out, "null argument");
        const IBox b(box);
        return to_status(measure_cr3_core(path, b.v, iso, out));
    });
}

SHARP_API ic_status sharp_measure_cr3_batch(int32_t n, const char *const *paths, const ic_box *boxes, const float *isos,
                                            int32_t threads, sharp_features *out, ic_status *rc, int32_t *n_ok)
{
    return ic::api_guard([&]() -> ic_status {
        if (n_ok) *n_ok = 0;
        ic::require(n >= 0, "negative frame count");
        if (n == 0) return IC_OK;
        ic::require(paths && boxes && out, "null argument");
        std::atomic<int> ok{0};
        /* one frame per task; sharp_measure_cr3 is guarded and does not throw */
        ic::parallel_for(threads, n, [&](int i, int) {
            const ic_status r = sharp_measure_cr3(paths[i], boxes + i, isos ? isos[i] : 0.0f, out + i);
            if (rc) rc[i] = r;
            if (r == IC_OK) ok.fetch_add(1);
        });
        if (n_ok) *n_ok = ok.load();
        return IC_OK;
    });
}

} // extern "C"
