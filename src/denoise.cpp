/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW denoiser (sharp_raw_denoise_grey): argument checks and the per-ISA dispatch of the
 * filter (denoise_impl.inl). */
#include "api_util.h"
#include "internal.h"
#include "denoise.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <imgcore/pool.hpp>

namespace sharp {
namespace {

dn_fn dn_for_isa()
{
#if defined(SHARP_HAVE_X86)
    int32_t isa = 0;
    sharp_get_isa(&isa);
    if (isa == SHARP_ISA_AVX512) return &isa_avx512::raw_denoise;
    if (isa == SHARP_ISA_AVX2) return &isa_avx2::raw_denoise;
#endif
    return &isa_scalar::raw_denoise;
}

bool finite4(const double *v)
{ return v && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]); }

bool params_ok(const sharp_dn_params &p)
{
    return p.est >= 0 && p.est <= 3 && p.gain >= 0 && p.gain <= 4 && (p.mono == 0 || p.mono == 1) && p.smooth >= 0 &&
           p.smooth <= 4 && (p.calib == 0 || p.calib == 1) && (p.dc == 0 || p.dc == 1) && p.sectors >= 1 &&
           p.sectors <= 16 && std::isfinite(p.k_sig) && std::isfinite(p.nscale) && p.nscale >= 0 &&
           std::isfinite(p.taper) && p.taper > 0 && p.taper <= 0.5 && std::isfinite(p.wmin) && p.wmin >= 0 &&
           p.wmin <= 1;
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_dn_params_default(sharp_dn_params *p)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(p, "null argument");
        std::memset(p, 0, sizeof(*p));
        p->est = SHARP_DN_EST_GRB;
        p->gain = SHARP_DN_GAIN_MODEL;
        p->mono = 0;
        p->smooth = 1;
        p->calib = 1;
        p->dc = 0;
        p->sectors = 8;
        p->k_sig = 0.0;
        p->nscale = 1.0;
        p->taper = 0.06;
        p->wmin = 0.0;
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_raw_denoise_grey(const ic_image *win_img, int32_t cfa, const double black[4],
                                                      const double gain[4], const double ob_var[4], double iso,
                                                      const sharp_raw_noise *noise, const sharp_dn_params *par,
                                                      int32_t threads, const ic_image *out_img, sharp_dn_info *info)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(win_img && out_img, "null argument");
        sharp_dn_params p;
        if (par) p = *par;
        else sharp_dn_params_default(&p);
        ic::require(cfa >= 0 && cfa <= 3 && finite4(black) && finite4(gain) && finite4(ob_var) && std::isfinite(iso) &&
                        iso > 0 && params_ok(p),
                    "invalid argument");
        for (int k = 0; k < 4; k++) ic::require(gain[k] > 0, "gain must be positive");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        auto ov = view_of<float>(out_img, IC_GREY);
        ic::require(ov.width == wv.width && ov.height == wv.height, "the output image must be as large as the window");
        const uint16_t *win = wv.data;
        const int width = wv.width, height = wv.height;
        const ptrdiff_t stride = wv.stride;
        float *out = ov.data;
        const ptrdiff_t out_stride = ov.stride;
        double a = std::numeric_limits<double>::quiet_NaN();
        if (sharp_raw_noise_a(iso, noise, &a) != IC_OK || !std::isfinite(a)) return to_status(SHARP_E_ARG);
        const auto t0 = std::chrono::steady_clock::now();
        sharp_dn_info o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_DENOISE_VERSION;
        o.width = width & ~1;
        o.height = height & ~1;
        o.a = a;
        if (o.width < 64 || o.height < 64) {
            if (info) *info = o;
            return to_status(SHARP_E_SMALL);
        }
        DnJob j;
        j.win = win;
        j.stride = stride;
        j.W = o.width;
        j.H = o.height;
        j.red_row = (cfa >> 1) & 1;
        j.red_col = cfa & 1;
        for (int k = 0; k < 4; k++) {
            j.black[k] = black[k];
            j.gain[k] = gain[k];
            j.ob_var[k] = ob_var[k];
        }
        j.a = a;
        j.par = p;
        j.threads = ic::resolve_threads(threads, 64);
        j.out = out;
        j.out_stride = out_stride;
        /* the odd last row and column (if any) are not part of the analysed window */
        if (o.height < height)
            for (int x = 0; x < width; x++) out[(ptrdiff_t)(height - 1) * out_stride + x] = 0.0f;
        if (o.width < width)
            for (int y = 0; y < height; y++) out[(ptrdiff_t)y * out_stride + width - 1] = 0.0f;
        DnResult r;
        dn_for_isa()(j, r);
        o.tiles_x = r.tiles_x;
        o.tiles_y = r.tiles_y;
        o.threads = j.threads;
        o.kappa = r.kappa;
        o.kappa_used = r.kappa_used;
        for (int i = 0; i < 16; i++) {
            o.ring_p[i] = r.ring_p[i];
            o.ring_c[i] = r.ring_c[i];
            o.ring_c12[i] = r.ring_c12[i];
            o.ring_w[i] = r.ring_w[i];
        }
        o.stats_ms = r.stats_ms;
        o.filter_ms = r.filter_ms;
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (info) *info = o;
        return IC_OK;
    });
}
