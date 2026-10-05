/* SPDX-License-Identifier: GPL-3.0-or-later */
/* C exports of the KLT tracker (sharp_klt_*). The tracker is in klt_core.cpp. */
#include "klt_internal.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

/* ---- C ABI ----------------------------------------------------------------------------------------- */

extern "C" SHARP_API ic_status sharp_klt_params_default(sharp_klt_params *p)
{
    if (!p) {
        ic::set_error("null argument");
        return IC_E_ARG;
    }
    p->reduce = 2;
    p->cell = 32;
    p->win = 15;
    p->levels = 4;
    p->min_eig = 3.f;
    p->fb_max = 2.5f;
    p->res_max = 40.f;
    p->seeds = 3;
    p->try_all = 0;
    p->ransac = 150;
    p->tau0 = 1.2f;
    p->tau_rel = 0.03f;
    p->edge = 40;
    p->hwin = 2;
    p->min_steps = 1;
    p->vmin = 2.f;
    p->outfrac = 0.6f;
    p->link = 2.2f;
    p->link_dv = 0.35f;
    p->min_pts = 3;
    p->max_area = 0.45f;
    p->gap = 1;
    return IC_OK;
}

static bool klt_params_ok(const sharp_klt_params &p)
{
    return (p.reduce == 1 || p.reduce == 2 || p.reduce == 4) && p.cell >= 8 && p.cell <= 1024 && p.win >= 7 &&
           p.win <= MAXW && (p.win & 1) && p.levels >= 1 && p.levels <= 6 && std::isfinite(p.min_eig) &&
           p.min_eig >= 0 && std::isfinite(p.fb_max) && p.fb_max > 0 && std::isfinite(p.res_max) && p.res_max > 0 &&
           p.seeds >= 0 && p.seeds <= 3 && p.ransac >= 1 && p.ransac <= 5000 && std::isfinite(p.tau0) && p.tau0 > 0 &&
           std::isfinite(p.tau_rel) && p.tau_rel >= 0 && p.edge >= 0 && p.hwin >= 1 && p.hwin <= 16 &&
           p.min_steps >= 1 && std::isfinite(p.vmin) && p.vmin >= 0 && std::isfinite(p.outfrac) &&
           std::isfinite(p.link) && p.link > 0 && std::isfinite(p.link_dv) && p.link_dv >= 0 && p.min_pts >= 1 &&
           std::isfinite(p.max_area) && p.gap >= 0 && p.gap <= 16;
}

static int klt_open(int width, int height, const sharp_klt_params *params, sharp_klt **out)
{
    if (!out) return SHARP_E_ARG;
    *out = nullptr;
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536) return SHARP_E_ARG;
    sharp_klt_params par;
    sharp_klt_params_default(&par);
    if (params) par = *params;
    if (!klt_params_ok(par)) return SHARP_E_ARG;
    const int ww = width / par.reduce, wh = height / par.reduce;
    const int cw = std::max(4, par.cell / par.reduce);
    if (ww < 8 * cw || wh < 8 * cw) return SHARP_E_SMALL;
    try {
        std::unique_ptr<sharp_klt> k(new sharp_klt());
        k->P = par;
        k->W = width;
        k->H = height;
        k->ww = ww;
        k->wh = wh;
        k->pad = par.win / 2 + 3;
        k->cw = cw;
        k->gnx = (ww + cw - 1) / cw;
        k->gny = (wh + cw - 1) / cw;
        int pcl = 0;
        while ((ww >> pcl) > PC_MAX_W && pcl < par.levels - 1) pcl++;
        k->pcl = pcl;
        *out = k.release();
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int klt_push(sharp_klt *k, const uint8_t *frame, ptrdiff_t stride)
{
    if (!k || !frame || k->finished) return SHARP_E_ARG;
    const ptrdiff_t as = stride < 0 ? -stride : stride;
    if (stride == PTRDIFF_MIN || as < k->W || as > PTRDIFF_MAX / k->H) return SHARP_E_ARG;
    try {
        const auto t0 = Clock::now();
        k->cur ^= 1;
        build_pyr(k->pyr[k->cur], frame, stride, k->W, k->H, k->P.reduce, k->P.levels, k->pad);
        if (k->nframes == 0) {
            k->seed_cells(0);
        } else {
            if (k->pyr[0].n != k->pyr[1].n) return SHARP_E_INTERNAL;
            k->steps.emplace_back();
            std::memset(&k->steps.back(), 0, sizeof(sharp_klt_step));
            float ms_seeds = 0;
            k->step(k->nframes, ms_seeds);
            k->seed_cells(k->nframes);
            k->steps.back().ms = ms_since(t0);
        }
        k->nframes++;
        k->ms_track += ms_since(t0);
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int klt_finish(sharp_klt *k, sharp_klt_info *info)
{
    if (!k || !info || k->nframes < 2) return SHARP_E_ARG;
    try {
        if (!k->finished) {
            const auto t0 = Clock::now();
            k->blobs_run();
            k->ms_blobs = ms_since(t0);
            k->finished = true;
        }
        info->frames = k->nframes;
        info->tracks = (int)k->tr.size();
        info->blobs = (int)k->blobs.size();
        info->ms_track = k->ms_track;
        info->ms_blobs = k->ms_blobs;
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int klt_get(const sharp_klt *k, float *x, float *y, float *res, int32_t *blob, sharp_klt_step *steps,
                   sharp_klt_blob *blobs)
{
    if (!k || !k->finished) return SHARP_E_ARG;
    const int n = k->nframes;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (size_t t = 0; t < k->tr.size(); t++) {
        const Track &tk = k->tr[t];
        for (int f = 0; f < n; f++) {
            const int i = f - tk.f0;
            const bool has = i >= 0 && i < (int)tk.x.size();
            const size_t o = t * (size_t)n + f;
            if (x) x[o] = has ? k->to_in(tk.x[i]) : nan;
            if (y) y[o] = has ? k->to_in(tk.y[i]) : nan;
            if (res) res[o] = has ? tk.res[i] : nan;
            if (blob) blob[o] = k->lab[o];
        }
    }
    if (steps && !k->steps.empty()) std::memcpy(steps, k->steps.data(), sizeof(sharp_klt_step) * k->steps.size());
    if (blobs && !k->blobs.empty()) std::memcpy(blobs, k->blobs.data(), sizeof(sharp_klt_blob) * k->blobs.size());
    return SHARP_OK;
}

extern "C" SHARP_API void sharp_klt_close(sharp_klt *k) { delete k; }

extern "C" SHARP_API ic_status sharp_klt_open(int32_t width, int32_t height, const sharp_klt_params *params,
                                              sharp_klt **out)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(klt_open(width, height, params, out)); });
}

extern "C" SHARP_API ic_status sharp_klt_push(sharp_klt *k, const ic_image *frame)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(k && frame, "null argument");
        const auto v = sharp::view_of<uint8_t>(frame, IC_GREY);
        ic::require(v.width == k->W && v.height == k->H, "the frame differs in size from the tracker's");
        return sharp::to_status(klt_push(k, v.data, v.stride));
    });
}

extern "C" SHARP_API ic_status sharp_klt_finish(sharp_klt *k, sharp_klt_info *info)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(klt_finish(k, info)); });
}

extern "C" SHARP_API ic_status sharp_klt_get(const sharp_klt *k, float *x, float *y, float *res, int32_t *blob,
                                             sharp_klt_step *steps, sharp_klt_blob *blobs)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(klt_get(k, x, y, res, blob, steps, blobs)); });
}
