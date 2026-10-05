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
#else
    (void)isa; /* NEON uses the baseline kernel table; only vecops has NEON code */
#endif
    return isa_scalar::table();
}
} // namespace sharp


/* ================================================================== public API */

extern "C" {

SHARP_API int sharp_version(void) { return SHARP_VERSION; }

SHARP_API const char *sharp_last_error(void) { return ic::last_error(); }

/* TEMPORARY, removed with the last ABI 4 commit: bit n is set when domain n of tools/parity_cases.py DOMAINS has
 * its ABI 4 form, so the parity adapter can drive a library that is part way through the conversion. */
SHARP_API int32_t sharp_abi4_wip(void) { return 3; }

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
                           sharp_features *out)
{
    init_features(out);
    int b[4], R[4];
    if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
    int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    out->box = ic_box{b[0], b[1], b[2], b[3]};
    return measure_crop_u8(img + (ptrdiff_t)R[1] * stride + R[0], stride, R[2] - R[0], R[3] - R[1], bx, iso, out);
}

/* the same for a float grey image; every value of the analysed crop must be finite */
static int measure_f32_core(const float *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                            sharp_features *out)
{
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
    kt->measure(t.Y.data(), W, H, bx, iso, params(), t.ws, *out);
    texture_finish(t.ws.tex, iso, params(), out);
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

SHARP_API int sharp_debug_version(void) { return SHARP_DEBUG_VERSION; }

SHARP_API void sharp_debug_free(sharp_debug *dbg)
{
    if (dbg) debug_release(dbg);
}

/* sharp_measure_u8 / _f32 with the debug kernel: the same region, conversion and measurement */
SHARP_API int sharp_measure_debug_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4],
                                     float iso, sharp_features *out, sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (!image_ok(img, width, height, stride, 1) || !box || !out || !dbg) return SHARP_E_ARG;
    const int rc = api_guard([&] {
        init_features(out);
        int b[4], R[4];
        if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
        int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
        memcpy(&out->box, b, sizeof(int) * 4);
        const int W = R[2] - R[0], H = R[3] - R[1];
        TLS &t = tls();
        if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
        table_for(current_isa())->to_f32(img + (ptrdiff_t)R[1] * stride + R[0], stride, W, H, t.Y.data());
        return measure_crop_debug(W, H, R, bx, iso, out, dbg);
    });
    if (rc != SHARP_OK) debug_release(dbg);
    return rc;
}

SHARP_API int sharp_measure_debug_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4],
                                      float iso, sharp_features *out, sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (!image_ok(img, width, height, stride, 1) || !box || !out || !dbg) return SHARP_E_ARG;
    const int rc = api_guard([&] {
        init_features(out);
        int b[4], R[4];
        if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
        if (!region_finite(img, stride, R)) return SHARP_E_ARG;
        int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
        memcpy(&out->box, b, sizeof(int) * 4);
        const int W = R[2] - R[0], H = R[3] - R[1];
        TLS &t = tls();
        if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
        for (int y = 0; y < H; y++)
            memcpy(t.Y.data() + (size_t)y * W, img + (ptrdiff_t)(R[1] + y) * stride + R[0], sizeof(float) * (size_t)W);
        return measure_crop_debug(W, H, R, bx, iso, out, dbg);
    });
    if (rc != SHARP_OK) debug_release(dbg);
    return rc;
}

SHARP_API int sharp_measure_mask_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride, const uint8_t *mask,
                                    float iso, sharp_subject_features *out)
{
    if (!image_ok(gray, width, height, stride, 1) || !mask || !out) return SHARP_E_ARG;
    return api_guard([&] { return measure_mask(gray, width, height, stride, mask, iso, out, nullptr); });
}

SHARP_API int sharp_measure_mask_debug_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                          const uint8_t *mask, float iso, sharp_subject_features *out, sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (!image_ok(gray, width, height, stride, 1) || !mask || !out || !dbg) return SHARP_E_ARG;
    const int rc = api_guard([&] { return measure_mask(gray, width, height, stride, mask, iso, out, dbg); });
    if (rc != SHARP_OK) debug_release(dbg);
    return rc;
}

SHARP_API int sharp_measure_mask_ex_u8(const uint8_t *gray, int width, int height, ptrdiff_t stride,
                                       const uint8_t *mask, const uint8_t *exclude, float iso, int flags,
                                       sharp_subject_features *out, sharp_subject_features_ex *ex,
                                       sharp_mask_tile *tiles, int tiles_cap, sharp_debug *dbg)
{
    if (dbg) memset(dbg, 0, sizeof *dbg);
    if (ex) memset(ex, 0, sizeof *ex);
    if (!image_ok(gray, width, height, stride, 1) || !mask || !out || !ex || tiles_cap < 0 || (tiles_cap && !tiles))
        return SHARP_E_ARG;
    ex->es_c50_all_raw = ex->es_n50_all_raw = ex->ob_q25_all_raw = NAN;
    const int rc = api_guard([&] {
        return measure_mask(gray, width, height, stride, mask, iso, out, dbg, exclude, flags, ex, tiles, tiles_cap);
    });
    if (rc != SHARP_OK && dbg) debug_release(dbg);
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

SHARP_API int sharp_cr3_jpeg(const char *path, uint64_t *offset, uint64_t *size, void **buf)
{
    if (!path) return SHARP_E_ARG;
    return api_guard([&] {
        std::vector<uint8_t> jpg;
        uint64_t off = 0, sz = 0;
        int rc;
        if (buf) {
            rc = cr3_read_jpeg(path, jpg, &off, &sz);
            if (rc == SHARP_OK) {
                void *p = malloc(jpg.size());
                if (!p) return SHARP_E_NOMEM;
                memcpy(p, jpg.data(), jpg.size());
                *buf = p;
            }
        } else {
            FileCloser fp(fopen(path, "rb"));
            if (!fp.f) return SHARP_E_IO;
            rc = cr3_locate(fp.f, &off, &sz);
        }
        if (offset) *offset = off;
        if (size) *size = sz;
        return rc;
    });
}

SHARP_API void sharp_free(void *p) { free(p); }

SHARP_API int sharp_measure_cr3(const char *path, const int box[4], float iso, sharp_features *out)
{
    if (!path || !box || !out) return SHARP_E_ARG;
    init_features(out);
#if defined(SHARP_WITH_TURBOJPEG)
    static thread_local std::vector<uint8_t> jpg;
    return api_guard([&] {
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
    });
#else
    return SHARP_E_JPEG;
#endif
}

SHARP_API int sharp_measure_cr3_batch(int n, const char *const *paths, const int *boxes, const float *isos, int threads,
                                      sharp_features *out, int *rc)
{
    if (n <= 0 || !paths || !boxes || !out) return 0;
    std::atomic<int> ok{0};
    /* sharp_measure_cr3 is guarded and does not throw; one frame per task */
    ic::parallel_for(threads, n, [&](int i, int) {
        int r = sharp_measure_cr3(paths[i], boxes + 4 * i, isos ? isos[i] : 0.0f, out + i);
        if (rc) rc[i] = r;
        if (r == SHARP_OK) ok.fetch_add(1);
    });
    return ok.load();
}

} // extern "C"
