/* SPDX-License-Identifier: GPL-3.0-or-later */
/* C exports of Pan Diff Blobs (sharp_pdiff_*). The detector is in pdiff_core.cpp. */
#include "pdiff_internal.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

namespace {

bool params_ok(const sharp_pdiff_params &p)
{
    auto fin = [](float v) { return std::isfinite(v); };
    return (p.pan_reduce == 1 || p.pan_reduce == 2 || p.pan_reduce == 4) && p.hyps >= 1 &&
           p.hyps <= SHARP_PDIFF_MAX_HYP && fin(p.pan_min_z) && p.pan_min_z >= 0 && fin(p.eps) && p.eps > 0 &&
           fin(p.k_sig) && p.k_sig >= 0 && fin(p.r_floor) && p.r_floor >= 0 && p.cell >= 2 && p.cell <= 32 &&
           fin(p.cell_frac) && p.cell_frac > 0 && p.cell_frac <= 1 && p.min_cells >= 1 && fin(p.blob_gate) &&
           p.blob_gate >= 0 && p.blob_gap >= 0 && p.blob_gap <= 16 && fin(p.feat_gate) && p.feat_gate >= 0 &&
           fin(p.gate) && p.gate >= 0 && fin(p.gate_grow) && p.gate_grow >= 0 && (p.pick == 0 || p.pick == 1) &&
           fin(p.neigh) && p.neigh >= 0 && fin(p.str_frac) && p.str_frac >= 0 && fin(p.str_ema) && p.str_ema >= 0 &&
           p.str_ema <= 1 && p.lost_n >= 0 && p.lost_n <= 64 && fin(p.size_smooth) && p.size_smooth >= 0 &&
           p.size_smooth <= 1 && fin(p.size_lo) && p.size_lo > 0 && fin(p.size_hi) && p.size_hi >= p.size_lo &&
           fin(p.merge_max) && p.merge_max > 0 && fin(p.area_lo) && p.area_lo >= 0 && fin(p.area_hi) &&
           p.area_hi >= p.area_lo && fin(p.reacq_lo) && p.reacq_lo >= 0 && fin(p.reacq_hi) &&
           p.reacq_hi >= p.reacq_lo && fin(p.vel_smooth) && p.vel_smooth >= 0 && p.vel_smooth <= 1 &&
           p.keep_maps >= 0 && p.keep_maps <= 2 && p.map_div >= 1 && p.map_div <= 16 && (p.min3 == 0 || p.min3 == 1) &&
           fin(p.nmin) && p.nmin >= 0 && fin(p.size_cap) && p.size_cap >= 0 && fin(p.exit_x) && p.exit_x >= 0 &&
           fin(p.exit_tol) && p.exit_tol >= 0 && fin(p.exit_reacq) && p.exit_reacq >= 0;
}

} // namespace

extern "C" SHARP_API ic_status sharp_pdiff_params_default(sharp_pdiff_params *p)
{
    if (!p) {
        ic::set_error("null argument");
        return IC_E_ARG;
    }
    p->pan_reduce = 2;
    p->hyps = 1;
    p->pan_min_z = 0.f;
    p->eps = 8.f;
    p->k_sig = 8.f;
    p->r_floor = 0.6f;
    p->cell = 4;
    p->cell_frac = 0.3f;
    p->min_cells = 6;
    p->blob_gate = 0.5f;
    p->blob_gap = 2;
    p->feat_gate = 0.f;
    p->gate = 1.f;
    p->gate_grow = 0.5f;
    p->pick = 1;
    p->neigh = 0.3f;
    p->str_frac = 0.5f;
    p->str_ema = 0.3f;
    p->lost_n = 2;
    p->size_smooth = 0.5f;
    p->size_lo = 0.8f;
    p->size_hi = 1.25f;
    p->merge_max = 2.f;
    p->area_lo = 0.05f;
    p->area_hi = 9.f;
    p->reacq_lo = 0.3f;
    p->reacq_hi = 2.5f;
    p->vel_smooth = 0.5f;
    p->keep_maps = 0;
    p->map_div = 4;
    p->min3 = 1;
    p->nmin = 0.25f;
    p->size_cap = 3.f;
    p->exit_x = 0.65f;
    p->exit_tol = 0.0183f;
    p->exit_reacq = 1.f;
    return IC_OK;
}

static int pdiff_open(int width, int height, const sharp_pdiff_params *params, sharp_pdiff **out)
{
    if (!out) return SHARP_E_ARG;
    *out = nullptr;
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536) return SHARP_E_ARG;
    sharp_pdiff_params par;
    sharp_pdiff_params_default(&par);
    if (params) par = *params;
    if (!params_ok(par)) return SHARP_E_ARG;
    if (width < 64 || height < 64) return SHARP_E_SMALL;
    const int rw = width / par.pan_reduce, rh = height / par.pan_reduce;
    const int pw = rw >= 16 ? rw & ~15 : rw, ph = rh >= 16 ? rh & ~15 : rh;
    if (pw < 16 || ph < 16 || width / par.cell < 3 || height / par.cell < 3) return SHARP_E_SMALL;
    try {
        std::unique_ptr<sharp_pdiff> d(new sharp_pdiff());
        d->P = par;
        d->W = width;
        d->H = height;
        d->pw = pw;
        d->ph = ph;
        if (par.keep_maps >= 1) {
            d->map_w = (width + par.map_div - 1) / par.map_div;
            d->map_h = (height + par.map_div - 1) / par.map_div;
        }
        *out = d.release();
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int pdiff_threads(sharp_pdiff *d, int threads)
{
    if (!d || threads > 64 || d->nframes > 0 || d->finished) return SHARP_E_ARG;
    d->threads = threads < 0 ? 0 : threads;
    return SHARP_OK;
}

static int pdiff_push(sharp_pdiff *d, const uint8_t *grey, ptrdiff_t stride, const uint8_t *cb, const uint8_t *cr,
                      int cw, int ch, ptrdiff_t cstride)
{
    if (!d || !grey || d->finished) return SHARP_E_ARG;
    const ptrdiff_t as = stride < 0 ? -stride : stride;
    if (stride == PTRDIFF_MIN || as < d->W || as > PTRDIFF_MAX / d->H) return SHARP_E_ARG;
    Chroma cc;
    if (cb || cr) {
        if (!cb || !cr || cw <= 0 || ch <= 0 || cstride < cw) return SHARP_E_ARG;
        if (cstride > PTRDIFF_MAX / ch) return SHARP_E_ARG;
        cc.cb = cb;
        cc.cr = cr;
        cc.cw = cw;
        cc.ch = ch;
        cc.cs = cstride;
    }
    try {
        return d->push(grey, stride, cc);
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int pdiff_seed(sharp_pdiff *d, int frame, const float box[4])
{
    if (!d || !box || d->finished || frame < 0 || (int)d->seeds.size() >= SHARP_PDIFF_MAX_SEEDS) return SHARP_E_ARG;
    for (int i = 0; i < 4; i++)
        if (!std::isfinite(box[i])) return SHARP_E_ARG;
    if (!(box[2] > box[0]) || !(box[3] > box[1])) return SHARP_E_ARG;
    try {
        d->seeds.push_back({frame, {box[0], box[1], box[2], box[3]}});
    } catch (...) {
        return SHARP_E_NOMEM;
    }
    return SHARP_OK;
}

static int pdiff_seed_auto(sharp_pdiff *d, float box_out[4])
{
    if (!d || !box_out || d->finished || d->nframes < (d->P.min3 ? 4 : 3) ||
        (int)d->seeds.size() >= SHARP_PDIFF_MAX_SEEDS)
        return SHARP_E_ARG;
    const float tol = 0.015f * (float)d->W;
    const pdiffx::Cand *best = nullptr;
    float bs = 0;
    for (const pdiffx::Cand &x : d->cands[0]) {
        float cx = x.box.cx(), cy = x.box.cy();
        const float sx = std::max(x.box.w(), tol), sy = std::max(x.box.h(), tol);
        bool ok = true;
        for (int i = 1; i <= 2 && ok; i++) {
            cx += d->frames[i].pan_x;
            cy += d->frames[i].pan_y;
            bool any = false;
            for (const pdiffx::Cand &y : d->cands[i])
                if (std::fabs(y.box.cx() - cx) <= sx && std::fabs(y.box.cy() - cy) <= sy) any = true;
            ok = any;
        }
        const float sc = (float)x.area * x.mean_res;
        if (ok && sc > bs) {
            bs = sc;
            best = &x;
        }
    }
    if (!best) return SHARP_E_ARG;
    box_out[0] = best->box.x0;
    box_out[1] = best->box.y0;
    box_out[2] = best->box.x1;
    box_out[3] = best->box.y1;
    return pdiff_seed(d, 0, box_out);
}

static int pdiff_finish(sharp_pdiff *d, sharp_pdiff_info *info)
{
    if (!d || !info || d->nframes < 2) return SHARP_E_ARG;
    for (const auto &sd : d->seeds)
        if (sd.frame >= d->nframes) return SHARP_E_ARG;
    try {
        if (!d->finished) {
            const int rc = d->finish();
            if (rc != SHARP_OK) return rc;
        }
        info->frames = d->nframes;
        info->blobs = (int)d->blobs.size();
        info->targets = (int)d->seeds.size();
        info->map_w = d->map_w;
        info->map_h = d->map_h;
        info->ms_pan = d->ms_pan;
        info->ms_resid = d->ms_resid;
        info->ms_blobs = d->ms_blobs;
        info->ms_assoc = d->ms_assoc;
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

static int pdiff_get(const sharp_pdiff *d, sharp_pdiff_frame *frames, sharp_pdiff_blob *blobs,
                     sharp_pdiff_target *target)
{
    if (!d || !d->finished) return SHARP_E_ARG;
    if (frames && !d->frames.empty())
        std::memcpy(frames, d->frames.data(), sizeof(sharp_pdiff_frame) * d->frames.size());
    if (blobs && !d->blobs.empty()) std::memcpy(blobs, d->blobs.data(), sizeof(sharp_pdiff_blob) * d->blobs.size());
    if (target && !d->target.empty())
        std::memcpy(target, d->target.data(), sizeof(sharp_pdiff_target) * d->target.size());
    return SHARP_OK;
}

static int pdiff_map(const sharp_pdiff *d, int frame, uint8_t *out, ptrdiff_t stride)
{
    if (!d || !out || !d->finished || d->P.keep_maps < 1 || frame < 0 || frame >= d->nframes) return SHARP_E_ARG;
    if (stride == PTRDIFF_MIN || (stride < 0 ? -stride : stride) < d->map_w) return SHARP_E_ARG;
    for (int y = 0; y < d->map_h; y++)
        std::memcpy(out + (ptrdiff_t)y * stride, d->maps[frame].data() + (size_t)y * d->map_w, (size_t)d->map_w);
    return SHARP_OK;
}

static int pdiff_residual(const sharp_pdiff *d, int frame, float *out, ptrdiff_t stride)
{
    if (!d || !out || !d->finished || d->P.keep_maps < 2 || frame < 0 || frame >= d->nframes) return SHARP_E_ARG;
    if (stride == PTRDIFF_MIN || (stride < 0 ? -stride : stride) < d->W) return SHARP_E_ARG;
    for (int y = 0; y < d->H; y++)
        std::memcpy(out + (ptrdiff_t)y * stride, d->resid[frame].data() + (size_t)y * d->W, sizeof(float) * d->W);
    return SHARP_OK;
}

extern "C" SHARP_API void sharp_pdiff_close(sharp_pdiff *d) { delete d; }

extern "C" SHARP_API ic_status sharp_pdiff_open(int32_t width, int32_t height, const sharp_pdiff_params *params,
                                                sharp_pdiff **out)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_open(width, height, params, out)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_threads(sharp_pdiff *d, int32_t threads)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_threads(d, threads)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_push(sharp_pdiff *d, const ic_image *grey, const ic_image *cb,
                                                const ic_image *cr)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(d && grey, "null argument");
        const auto g = sharp::view_of<uint8_t>(grey, IC_GREY);
        ic::require(g.width == d->W && g.height == d->H, "the frame differs in size from the tracker's");
        ic::require((cb == nullptr) == (cr == nullptr), "give both chroma planes or neither");
        if (!cb) return sharp::to_status(pdiff_push(d, g.data, g.stride, nullptr, nullptr, 0, 0, 0));
        const auto b = sharp::view_of<uint8_t>(cb, IC_GREY);
        const auto r = sharp::view_of<uint8_t>(cr, IC_GREY);
        ic::require(b.width == r.width && b.height == r.height && b.stride == r.stride && b.stride > 0,
                    "the chroma planes must match and have a positive stride");
        return sharp::to_status(pdiff_push(d, g.data, g.stride, b.data, r.data, b.width, b.height, b.stride));
    });
}

extern "C" SHARP_API ic_status sharp_pdiff_seed(sharp_pdiff *d, int32_t frame, const float box[4])
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_seed(d, frame, box)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_seed_auto(sharp_pdiff *d, float box_out[4])
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_seed_auto(d, box_out)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_finish(sharp_pdiff *d, sharp_pdiff_info *info)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_finish(d, info)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_get(const sharp_pdiff *d, sharp_pdiff_frame *frames, sharp_pdiff_blob *blobs,
                                               sharp_pdiff_target *target)
{
    return ic::api_guard([&]() -> ic_status { return sharp::to_status(pdiff_get(d, frames, blobs, target)); });
}

extern "C" SHARP_API ic_status sharp_pdiff_map(const sharp_pdiff *d, int32_t frame, const ic_image *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(d && out, "null argument");
        const auto v = sharp::view_of<uint8_t>(out, IC_GREY);
        ic::require(v.width == d->map_w && v.height == d->map_h, "the output image must be map_w x map_h");
        return sharp::to_status(pdiff_map(d, frame, v.data, v.stride));
    });
}

extern "C" SHARP_API ic_status sharp_pdiff_residual(const sharp_pdiff *d, int32_t frame, const ic_image *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(d && out, "null argument");
        const auto v = sharp::view_of<float>(out, IC_GREY);
        ic::require(v.width == d->W && v.height == d->H, "the output image must be width x height");
        return sharp::to_status(pdiff_residual(d, frame, v.data, v.stride));
    });
}
