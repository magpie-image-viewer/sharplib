/* SPDX-License-Identifier: GPL-3.0-or-later */
// DEPRECATED (2026-10-06): no user since Magpie removed its Point Tracker; kept as a research record. See
// include/sharp/ptrack.h.
/* C exports of the Point Runner (sharp_ptrack_*). The runner is in ptrack_core.cpp. */
#include "ptrack_internal.h"
#include <cmath>
#include <cstring>
#include <new>

extern "C" SHARP_API ic_status sharp_ptrack_params_default(sharp_ptrack_params *p)
{
    if (!p) {
        ic::set_error("null argument");
        return IC_E_ARG;
    }
    std::memset(p, 0, sizeof(*p));
    p->mode = SHARP_PTRACK_MODE_LF;
    p->patch = 128;
    p->search = 32;
    p->klt_rad = 0.04;
    p->min_tracks = 3;
    p->hist_w = 4.0;
    p->hist_n = 3;
    p->h3_affine = 0;
    p->seed_near = 8;
    p->seed_min = 0.6;
    p->seed_gap = 0.1;
    p->prior = SHARP_PTRACK_PRIOR_CH3;
    p->gap = 10;
    p->lam = 0.05;
    p->agree = 3.0;
    p->tau = 0.5;
    p->tries = 3;
    p->rho0 = 1.0;
    p->rho1 = 0.25;
    p->chain_tol = 0.25;
    p->ncc_t = 64;
    p->ncc_r = 32;
    p->pan_src = SHARP_PTRACK_PAN_INPUT;
    p->klt_min_inl = 10;
    p->threads = 1;
    return IC_OK;
}

static bool params_ok(const sharp_ptrack_params &p)
{
    auto fin = [](double v) { return std::isfinite(v); };
    return p.mode >= 0 && p.mode <= 2 && p.patch >= 32 && p.patch <= 160 && p.patch % 32 == 0 && p.search >= 1 &&
           p.search <= 128 && fin(p.klt_rad) && p.klt_rad > 0 && p.min_tracks >= 1 && fin(p.hist_w) && p.hist_w >= 0 &&
           p.hist_n >= 1 && (p.h3_affine == 0 || p.h3_affine == 1) && p.seed_near >= 0 && fin(p.seed_min) &&
           fin(p.seed_gap) && p.prior >= 0 && p.prior <= 2 && p.gap >= 1 && fin(p.lam) && fin(p.agree) && fin(p.tau) &&
           p.tries >= 1 && fin(p.rho0) && fin(p.rho1) && fin(p.chain_tol) && p.ncc_t >= 32 && p.ncc_t <= 160 &&
           p.ncc_t % 32 == 0 && p.ncc_r >= 0 && p.ncc_r <= 128 &&
           (p.pan_src == SHARP_PTRACK_PAN_INPUT || p.pan_src == SHARP_PTRACK_PAN_KLT) && p.klt_min_inl >= 0;
}

/* the inverse of the affine a (x' = a0 x + a1 y + a2, y' = a3 x + a4 y + a5) into b; identity when singular */
static void affine_inv(const double *a, double *b)
{
    const double det = a[0] * a[4] - a[1] * a[3];
    if (!(std::fabs(det) > 1e-12)) {
        b[0] = b[4] = 1.0;
        b[1] = b[2] = b[3] = b[5] = 0.0;
        return;
    }
    b[0] = a[4] / det;
    b[1] = -a[1] / det;
    b[3] = -a[3] / det;
    b[4] = a[0] / det;
    b[2] = -(b[0] * a[2] + b[1] * a[5]);
    b[5] = -(b[3] * a[2] + b[4] * a[5]);
}

extern "C" SHARP_API void sharp_ptrack_close(sharp_ptrack *h) { delete h; }

extern "C" SHARP_API ic_status sharp_ptrack_open(const ic_image *const *g4, const ic_image *const *g2, int32_t n,
                                                 double full_w, const double *pan, const double *aff,
                                                 const sharp_ptrack_params *params, sharp_ptrack **out,
                                                 sharp_ptrack_times *times)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out != nullptr, "null argument");
        *out = nullptr;
        ic::require(g4 && g2 && n >= 2 && n <= 100000, "need g4 and g2 of at least 2 frames");
        ic::require(std::isfinite(full_w) && full_w > 0, "full_w must be positive");
        sharp_ptrack_params par;
        sharp_ptrack_params_default(&par);
        if (params) par = *params;
        ic::require(params_ok(par), "invalid parameters");
        ic::require(par.pan_src == SHARP_PTRACK_PAN_KLT || pan, "pan is needed with pan_src INPUT");
        ic::require(par.pan_src == SHARP_PTRACK_PAN_KLT || !par.h3_affine || aff, "aff is needed with h3_affine");
        std::unique_ptr<sharp_ptrack> h(new sharp_ptrack());
        h->P = par;
        h->n = n;
        h->W = full_w;
        h->g2.resize(n);
        for (int k = 0; k < n; k++) {
            ic::require(g4[k] && g2[k], "null frame");
            const auto v4 = sharp::view_of<uint8_t>(g4[k], IC_GREY);
            const auto v2 = sharp::view_of<uint8_t>(g2[k], IC_GREY);
            if (k == 0) {
                h->g4w = v4.width;
                h->g4h = v4.height;
                h->g2w = v2.width;
                h->g2h = v2.height;
            }
            ic::require(v4.width == h->g4w && v4.height == h->g4h && v2.width == h->g2w && v2.height == h->g2h,
                        "the frames differ in size");
            h->g2[k].data = v2.data;
            h->g2[k].stride = v2.stride;
        }
        ic::require(h->g2w >= par.patch + 2 * par.search && h->g2h >= par.patch + 2 * par.search, "g2 too small");
        h->s2 = full_w / h->g2w;
        h->s4 = full_w / h->g4w;
        if (par.pan_src == SHARP_PTRACK_PAN_INPUT) {
            h->pan.assign(pan, pan + (size_t)n * 2);
            h->A.assign((size_t)n * 6, 0.0);
            for (int k = 0; k < n; k++) h->A[(size_t)k * 6] = h->A[(size_t)k * 6 + 4] = 1.0;
            if (aff) std::memcpy(h->A.data(), aff, sizeof(double) * 6 * (size_t)(n - 1));
        }
        const int nt = ic::resolve_threads(par.threads, 8);
        if (nt > 1) h->pool.reset(new ic::Pool(nt));
        const auto t0 = ptrack::Clock::now();
        const int rc = h->open_klt(g4);
        if (rc != SHARP_OK) return sharp::to_status(rc);
        h->Ai.assign((size_t)n * 6, 0.0);
        for (int k = 0; k < n; k++) affine_inv(&h->A[(size_t)k * 6], &h->Ai[(size_t)k * 6]);
        h->ops = &sharp::ptrack_ops();
        std::memset(&h->tm, 0, sizeof(h->tm));
        h->tm.klt = ptrack::ms_since(t0);
        h->tm.klt_tracks = h->ntracks;
        if (times) *times = h->tm;
        *out = h.release();
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_ptrack_run(sharp_ptrack *h, const sharp_ptrack_input *in, double *out_xy,
                                                uint8_t *out_flags, sharp_ptrack_times *times)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(h && in && out_xy, "null argument");
        ic::require(in->k0 >= 0 && in->m >= 2 && in->k0 + in->m <= h->n, "k0 and m outside the burst");
        ic::require(std::isfinite(in->x0) && std::isfinite(in->y0), "seed point is not finite");
        if (h->P.mode == SHARP_PTRACK_MODE_LF) {
            ic::require(in->cand_off != nullptr && (in->cand || in->cand_off[in->m] == 0), "LF needs candidates");
            ic::require(in->cand_off[0] == 0, "cand_off[0] must be 0");
            for (int j = 0; j < in->m; j++) ic::require(in->cand_off[j + 1] >= in->cand_off[j], "cand_off decreases");
        }
        const double klt = h->tm.klt;
        const int tracks = h->tm.klt_tracks;
        std::memset(&h->tm, 0, sizeof(h->tm));
        h->tm.klt = klt;
        h->tm.klt_tracks = tracks;
        const int rc = h->run(in, out_xy, out_flags);
        if (times) *times = h->tm;
        return sharp::to_status(rc);
    });
}
