/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The shared subject driver subject_run: the seeded, hybrid and Defocus Cue paths are parameters of it. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "subject_internal.h"
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <memory>
#ifdef SHARP_SUBJ_TUNE
#include <cstdio>
#include <cstdlib>
#include <string>
#endif

namespace sharp {

#ifdef SHARP_SUBJ_TUNE
/* tuning hook: SHARP_SUBJ="name=value,..." overrides Prm fields */
static void tune(Prm &P)
{
    const char *s = std::getenv("SHARP_SUBJ");
    if (!s) return;
    struct Item {
        const char *k;
        float *f;
        int *i;
    };
    const Item T[] = {
#define F(x) {#x, &P.x, nullptr}
#define I(x) {#x, nullptr, &P.x}
        I(grid),       I(kfg),       I(kbg),        I(iters),   F(gamma),   F(ring),    F(core),     F(seed_core),
        I(kseed),      F(prior),     F(prior_r0),   F(var_min), F(hole),    F(lscale),  F(conf_min), F(ring_excl),
        F(gamma_r),    F(uw_r),      I(fb),         F(fb_obj),  F(fb_zone), F(fb_sal),  F(nov_t),    F(nov_g),
        F(tex_w),      F(tex_a),     F(app),        F(app_min), F(app_big), F(app_len), F(app_gap),  I(app_bord),
        F(stuff_abox), F(stuff_sep), F(stuff_uniq), F(bs_disc), F(bs_sat),  F(join_u),  F(join_bs),  F(join_w),
        F(sd_core),    F(sd_dil),    F(sd_join_u),  F(sd_near), F(sd_occ),  F(sd_thin), F(sd_cwp),   F(sd_fbcov),
        F(hx_in),      F(hx_cov),    F(hx_thin),
#undef F
#undef I
    };
    while (*s) {
        const char *e = std::strchr(s, '=');
        if (!e) break;
        std::string k(s, e - s);
        char *end = nullptr;
        double v = std::strtod(e + 1, &end);
        for (const Item &t : T)
            if (k == t.k) {
                if (t.f) *t.f = (float)v;
                else *t.i = (int)v;
            }
        s = end;
        while (*s == ',' || *s == ' ') s++;
    }
}
#endif

static inline float srgb_lin(float v)
{
    v *= 1.0f / 255.0f;
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}
static inline float lab_f(float t) { return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f; }
/* linear RGB -> Lab (D65) */
static inline void lin_lab(float r, float g, float b, float lscale, float *o)
{
    float x = (0.4124f * r + 0.3576f * g + 0.1805f * b) / 0.95047f;
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float z = (0.0193f * r + 0.1192f * g + 0.9505f * b) / 1.08883f;
    float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
    o[0] = (116.0f * fy - 16.0f) * lscale;
    o[1] = 500.0f * (fx - fy);
    o[2] = 200.0f * (fy - fz);
}

/* feat (tuning builds only, may be NULL): NFEAT diagnostic values of the chosen segmentation */
/* largest image (pixels) the finder accepts: 2^28, so 8 x pixels fits an int */
static const int64_t SUBJ_MAX_PIXELS = (int64_t)1 << 28;
/* fewest background (ring) cells the finder builds its background model from; fewer give conf 0 */
enum { RING_MIN = 16 };
int subject_run(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4], const uint8_t *seed,
                const uint8_t *cam, sharp_subject *out, uint8_t *mask, float *feat, int *how, const DfxIn *dfx)
{
    if (how) *how = 0;
    if (!rgb || !box || !out || width <= 0 || height <= 0 || stride < 3 * (ptrdiff_t)width) return SHARP_E_ARG;
    /* pixel counts and max-flow node / arc indices are int (out->area, the band cut's up to 8 arcs per pixel) */
    if ((uint64_t)width * (uint64_t)height > (uint64_t)SUBJ_MAX_PIXELS) return SHARP_E_ARG;
    auto t0 = std::chrono::steady_clock::now();
    *out = sharp_subject{};
    if (mask) std::memset(mask, 0, (size_t)width * height);
    Prm P;
#ifdef SHARP_SUBJ_TUNE
    tune(P);
#endif
    if (dfx && dfx->map) {
        P.dfx_w = dfx->w;
        P.dfx_a = dfx->a;
        P.dfx_pw = dfx->pw;
    }
    int bx0 = sharp::clampi(std::min(box[0], box[2]), 0, width),
        bx1 = sharp::clampi(std::max(box[0], box[2]), 0, width);
    int by0 = sharp::clampi(std::min(box[1], box[3]), 0, height),
        by1 = sharp::clampi(std::max(box[1], box[3]), 0, height);
    auto finish = [&](int rc) {
        out->ms = (float)(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return rc;
    };
    if (bx1 - bx0 < 2 || by1 - by0 < 2 || width < 8 || height < 8) return finish(SHARP_OK);

    Ctx C;
    C.P = &P;
    /* ---- 1. low-res Lab grid ---- */
    const int f = std::max(1, (int)std::lround((double)std::max(width, height) / P.grid));
    const int w = (width + f - 1) / f, h = (height + f - 1) / f, n = w * h;
    C.w = w;
    C.h = h;
    C.n = n;
    float lin[256];
    for (int v = 0; v < 256; v++) lin[v] = srgb_lin((float)v);
    std::vector<float> &lab = C.lab;
    lab.resize(3 * (size_t)n);
    {
        std::vector<float> acc(3 * (size_t)w);
        std::vector<int> cnt(w);
        for (int gy = 0; gy < h; gy++) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0);
            int y1 = std::min(height, (gy + 1) * f);
            for (int y = gy * f; y < y1; y++) {
                const uint8_t *r = rgb + (ptrdiff_t)y * stride;
                for (int x = 0; x < width; x++) {
                    int gx = x / f;
                    acc[3 * gx] += lin[r[3 * x]];
                    acc[3 * gx + 1] += lin[r[3 * x + 1]];
                    acc[3 * gx + 2] += lin[r[3 * x + 2]];
                    cnt[gx]++;
                }
            }
            for (int gx = 0; gx < w; gx++) {
                float ic = 1.0f / (float)cnt[gx];
                lin_lab(acc[3 * gx] * ic, acc[3 * gx + 1] * ic, acc[3 * gx + 2] * ic, P.lscale,
                        &lab[3 * ((size_t)gy * w + gx)]);
            }
        }
    }
    /* texture: log(1 + mean |Laplacian| of the luma) per low-res cell, 3x3 smoothed, binned between its 1st and
     * 99th percentiles */
    if (P.tex_w > 0) {
        std::vector<float> acc(n, 0.0f), cnt(n, 0.0f);
        std::vector<float> Y((size_t)width * 3);
        auto luma = [&](int y, float *o) {
            const uint8_t *r = rgb + (ptrdiff_t)y * stride;
            for (int x = 0; x < width; x++) o[x] = 0.299f * r[3 * x] + 0.587f * r[3 * x + 1] + 0.114f * r[3 * x + 2];
        };
        float *y0 = &Y[0], *y1 = &Y[width], *y2 = &Y[2 * (size_t)width];
        luma(0, y1);
        luma(std::min(1, height - 1), y2);
        for (int y = 0; y < height; y++) {
            std::swap(y0, y1);
            std::swap(y1, y2); /* y0 = row y-1, y1 = row y */
            if (y + 1 < height) luma(y + 1, y2);
            if (y == 0 || y + 1 >= height) continue;
            float *a = &acc[(size_t)(y / f) * w], *c = &cnt[(size_t)(y / f) * w];
            for (int x = 1; x + 1 < width; x++) {
                float l = std::fabs(4.0f * y1[x] - y1[x - 1] - y1[x + 1] - y0[x] - y2[x]);
                a[x / f] += l;
                c[x / f] += 1.0f;
            }
        }
        std::vector<float> t(n), t2(n);
        for (int i = 0; i < n; i++) t[i] = std::log1p(cnt[i] > 0 ? acc[i] / cnt[i] : 0.0f);
        for (int gy = 0; gy < h; gy++)
            for (int gx = 0; gx < w; gx++) {
                float s = 0.0f;
                int k = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = gx + dx, yy = gy + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        s += t[(size_t)yy * w + xx];
                        k++;
                    }
                t2[(size_t)gy * w + gx] = s / k;
            }
        std::vector<float> v(t2);
        std::nth_element(v.begin(), v.begin() + n / 100, v.end());
        float lo = v[n / 100];
        std::nth_element(v.begin(), v.begin() + (n - 1 - n / 100), v.end());
        float hi = std::max(lo + 1e-3f, v[n - 1 - n / 100]);
        C.tb.resize(n);
        for (int i = 0; i < n; i++)
            C.tb[i] = (uint8_t)sharp::clampi((int)((t2[i] - lo) / (hi - lo) * TBINS), 0, TBINS - 1);
        DUMP("tex", t2.data(), w, h, 255.0f / (hi - lo), -lo * 255.0f / (hi - lo));
    }
    /* defocus: mean log sigma of the Defocus Map cells inside each low-res cell */
    if (dfx && dfx->map && (P.dfx_w > 0 || P.dfx_pw > 0)) {
        const int dw = dfx->dw, dh = dfx->dh;
        std::vector<double> acc(n, 0.0);
        std::vector<int> cnt(n, 0);
        for (int y = 0; y < dh; y++) {
            const int py = (int)std::floor(dfx->oy + ((double)y + 0.5) * dfx->syn / dfx->syd);
            if (py < 0 || py >= height) continue;
            for (int x = 0; x < dw; x++) {
                const float v = dfx->map[(size_t)y * dw + x];
                if (!(v > 0) || !std::isfinite(v)) continue;
                const int px = (int)std::floor(dfx->ox + ((double)x + 0.5) * dfx->sxn / dfx->sxd);
                if (px < 0 || px >= width) continue;
                const int i = std::min(h - 1, py / f) * w + std::min(w - 1, px / f);
                acc[i] += std::log(v);
                cnt[i]++;
            }
        }
        C.dl.assign(n, NAN);
        C.db.assign(n, (uint8_t)(TBINS - 1));
        const float lo = std::log(dfx->lo), hi = std::log(dfx->hi);
        for (int i = 0; i < n; i++)
            if (cnt[i]) {
                C.dl[i] = (float)(acc[i] / cnt[i]);
                C.db[i] = (uint8_t)sharp::clampi((int)((C.dl[i] - lo) / (hi - lo) * (TBINS - 1)), 0, TBINS - 2);
            }
        if (dfx->flat > 0) {
            /* local contrast of an unmeasured cell: standard deviation of L over the 5 x 5 cells around it */
            C.dflat.assign(n, 0);
            const int r = 2;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const int i = y * w + x;
                    if (C.db[i] != TBINS - 1) continue;
                    double s1 = 0, s2 = 0;
                    int c = 0;
                    for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); yy++)
                        for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); xx++) {
                            const double L = C.lab[3 * ((size_t)yy * w + xx)];
                            s1 += L;
                            s2 += L * L;
                            c++;
                        }
                    const double m = s1 / c, v = std::max(0.0, s2 / c - m * m);
                    C.dflat[i] = std::sqrt(v) < dfx->flat;
                }
        }
        /* cells whose centre lies outside the map's rectangle carry no defocus evidence either */
        const double mx0 = dfx->ox, my0 = dfx->oy, mx1 = dfx->ox + dw * dfx->sxn / dfx->sxd,
                     my1 = dfx->oy + dh * dfx->syn / dfx->syd;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const double cx = (x + 0.5) * f, cy = (y + 0.5) * f;
                if (cx >= mx0 && cx < mx1 && cy >= my0 && cy < my1) continue;
                if (C.dflat.empty()) C.dflat.assign(n, 0);
                C.dflat[(size_t)y * w + x] = 1;
            }
    }
    /* box on the low-res grid */
    const float fb0 = (float)bx0 / f, fb1 = (float)bx1 / f, fc0 = (float)by0 / f, fc1 = (float)by1 / f;
    const float bcx = 0.5f * (fb0 + fb1), bcy = 0.5f * (fc0 + fc1);
    const float bhw = std::max(0.5f, 0.5f * (fb1 - fb0)), bhh = std::max(0.5f, 0.5f * (fc1 - fc0));
    C.inbox.assign(n, 0);
    C.seedzone.assign(n, 0);
    C.cw.assign(n, 0.0f);
    C.ringw.assign(n, 0.0f);
    /* seeded call: sD = the dilated seed on the low-res grid (fallback zone, hybrid mask) */
    std::vector<uint8_t> sD;
    int seed_dmax = 0; /* the seed's largest inner distance (chamfer units, 3 per cell) */
    if (!seed) cam = nullptr;
    if (seed) {
        /* seed cells: at least half of the cell's pixels are seed pixels; core: the deep part of the seed;
         * background: every cell farther than the dilation from the seed */
        std::vector<int> cnt(n, 0), tot(n, 0);
        for (int y = 0; y < height; y++) {
            const uint8_t *r = seed + (ptrdiff_t)y * width;
            int *c = &cnt[(size_t)(y / f) * w], *t = &tot[(size_t)(y / f) * w];
            for (int x = 0; x < width; x++) {
                c[x / f] += r[x] != 0;
                t[x / f]++;
            }
        }
        std::vector<uint8_t> S(n), notS(n);
        int ns = 0;
        for (int i = 0; i < n; i++) {
            S[i] = 2 * cnt[i] >= tot[i] && cnt[i] > 0;
            notS[i] = !S[i];
            ns += S[i];
        }
        if (ns < 4) return finish(SHARP_OK);
        std::vector<int> din, dout;
        chamfer(S.data(), w, h, false, din);
        chamfer(notS.data(), w, h, false, dout);
        int dmax = 0;
        for (int i = 0; i < n; i++) dmax = std::max(dmax, din[i]);
        seed_dmax = dmax;
        const int dcore = std::max(3, (int)std::lround(P.sd_core * dmax));
        int ncore = 0;
        for (int i = 0; i < n; i++) ncore += S[i] && din[i] >= dcore;
        const bool core_all = ncore < 4;
        int ddil = 3 * std::max(2, (int)std::lround(P.sd_dil * std::sqrt((double)ns)));
        /* a seed that fills nearly the whole region (a close, large subject) leaves fewer than RING_MIN cells
         * outside that dilation: shrink it, one cell at a time, down to none (every non-seed cell, dout >= 3
         * there). Only a seed that leaves fewer than RING_MIN cells outside itself still gives conf 0. */
        for (;;) {
            int nout = 0;
            for (int i = 0; i < n && nout < RING_MIN; i++) nout += dout[i] > ddil;
            if (nout >= RING_MIN || ddil <= 0) break;
            ddil = std::max(0, ddil - 3);
        }
        /* hybrid call: the camera rule applies when the camera finder found the seed's subject (at least
         * hx_in of the camera mask's cells in the seed, at least hx_cov of the seed core's weight covered, on
         * this grid with a cell = camera when at least half its pixels are). Otherwise (the camera mask empty,
         * mostly outside the seed, or a small part of it) the call is exactly the seeded call. Measured and
         * rejected (Magpie subject_mode/hybrid_x, 520 unrated set frames): the seed core AND the camera mask as the
         * colour seed (the literal seed intersection) loses subject parts of other colours that the camera
         * finder missed (7 of 53 frames with a clean detector mask and an under-segmented camera mask lose over
         * 10 % of the mask; 17 of 53 when those parts also give no first-model weight) and, on R52_6465, lets the
         * leaves inside the detector's mask into the result; subtracting a camera mask that lies mostly outside
         * the seed changed 1 unrated frame, wrongly (a sky mask spilling into the bird). */
        if (cam) {
            std::vector<int> cc(n, 0);
            for (int y = 0; y < height; y++) {
                const uint8_t *r = cam + (ptrdiff_t)y * width;
                int *c = &cc[(size_t)(y / f) * w];
                for (int x = 0; x < width; x++) c[x / f] += r[x] != 0;
            }
            int nc = 0, ncs = 0;
            double wk = 0.0, wkc = 0.0;
            for (int i = 0; i < n; i++) {
                const bool ci = 2 * cc[i] >= tot[i] && cc[i] > 0;
                nc += ci;
                ncs += ci && S[i];
                if (S[i] && (core_all || din[i] >= dcore)) {
                    double cw = P.sd_cwp > 0 ? std::pow((double)din[i] / dmax, (double)P.sd_cwp) : 1.0;
                    wk += cw;
                    if (ci) wkc += cw;
                }
            }
            const double in = nc ? (double)ncs / nc : 0.0, cov = wk > 0 ? wkc / wk : 0.0;
            if (!(nc >= 4 && in >= P.hx_in && cov >= P.hx_cov)) cam = nullptr;
#ifdef SHARP_SUBJ_TUNE
            if (std::getenv("SHARP_SUBJ_V"))
                std::fprintf(stderr, "hybrid: camera cells %d, in seed %.3f, core covered %.3f -> %s\n", nc, in, cov,
                             cam ? "camera rule" : "seed as is");
#endif
        }
        sD.assign(n, 0);
        for (int i = 0; i < n; i++) {
            bool core = S[i] && (core_all || din[i] >= dcore);
            C.inbox[i] = S[i];
            C.seedzone[i] = core;
            C.cw[i] = core ? (P.sd_cwp > 0 ? std::pow((float)din[i] / (float)dmax, P.sd_cwp) : 1.0f) : 0.0f;
            sD[i] = S[i] || dout[i] <= ddil;
            if (!sD[i]) {
                C.ringw[i] = 1.0f;
                C.nring++;
            }
        }
    } else {
        const float chw = std::max(0.5f, bhw * P.core), chh = std::max(0.5f, bhh * P.core);
        const float shw = std::max(0.5f, bhw * P.seed_core), shh = std::max(0.5f, bhh * P.seed_core);
        const int rw = std::max(2, (int)std::lround(P.ring * std::min(w, h)));
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                float px = x + 0.5f, py = y + 0.5f;
                C.inbox[i] = px >= fb0 && px < fb1 && py >= fc0 && py < fc1;
                float dx = (px - bcx) / chw, dy = (py - bcy) / chh;
                if (std::fabs(dx) <= 1.0f && std::fabs(dy) <= 1.0f) C.cw[i] = std::exp(-(dx * dx + dy * dy));
                C.seedzone[i] = std::fabs(px - bcx) <= shw && std::fabs(py - bcy) <= shh;
                bool ring = x < rw || y < rw || x >= w - rw || y >= h - rw;
                if (ring && !C.inbox[i]) {
                    C.ringw[i] = 1.0f;
                    C.nring++;
                }
            }
    }
    if (C.nring < RING_MIN) return finish(SHARP_OK);

    /* ---- 2. ring background model, box-core colour clusters ---- */
    std::vector<int> lbl;
    init_gmm(C.bg0, lab.data(), C.ringw.data(), n, P.kbg, P.var_min, lbl);
    if (C.bg0.k == 0) return finish(SHARP_OK);
    C.lbg0.resize(n);
    for (int i = 0; i < n; i++) C.lbg0[i] = C.bg0.logp(&lab[3 * (size_t)i]);
    {
        std::vector<float> v;
        for (int i = 0; i < n; i++)
            if (C.ringw[i] > 0) v.push_back(-C.lbg0[i]);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        C.ring_med = v[v.size() / 2];
    }
    C.cl.assign(n, -1);
    C.nc = split_clusters(lab.data(), C.cw.data(), n, P.kseed, C.cl.data(), P.var_min);
    double W[8] = {0}, U[8] = {0}, Wt = 0.0;
    for (int i = 0; i < n; i++)
        if (C.cl[i] >= 0) {
            W[C.cl[i]] += C.cw[i];
            Wt += C.cw[i];
        }

    /* ---- 3. pairwise weights (8-way, contrast-sensitive) and the distance prior ---- */
    C.pw.assign(4 * (size_t)n, 0.0f);
    {
        double sd = 0.0;
        long cnt = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int d = 0; d < 4; d++) {
                    int xx = x + DX[d], yy = y + DY[d];
                    if (xx < 0 || xx >= w || yy >= h) continue;
                    const float *a = &lab[3 * ((size_t)y * w + x)], *b = &lab[3 * ((size_t)yy * w + xx)];
                    float e =
                        (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
                    C.pw[4 * ((size_t)y * w + x) + d] = e;
                    sd += e;
                    cnt++;
                }
        double beta = cnt && sd > 0 ? 0.5 / (sd / cnt) : 0.0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int d = 0; d < 4; d++) {
                    int xx = x + DX[d], yy = y + DY[d];
                    size_t k = 4 * ((size_t)y * w + x) + d;
                    if (xx < 0 || xx >= w || yy >= h) {
                        C.pw[k] = 0.0f;
                        continue;
                    }
                    C.pw[k] = P.gamma * (float)std::exp(-beta * C.pw[k]) * (d >= 2 ? 0.70710678f : 1.0f);
                    if (P.dfx_pw > 0 && !C.dl.empty()) {
                        const float a = C.dl[(size_t)y * w + x], b = C.dl[(size_t)yy * w + xx];
                        if (std::isfinite(a) && std::isfinite(b)) C.pw[k] *= std::exp(-P.dfx_pw * (a - b) * (a - b));
                    }
                }
    }
    C.prior.resize(n);
    {
        float r0 = P.prior_r0 * std::sqrt(bhw * bhw + bhh * bhh);
        float far = 0.0f;
        for (int c = 0; c < 4; c++) {
            float cx = (c & 1) ? (float)w : 0.0f, cy = (c & 2) ? (float)h : 0.0f;
            far = std::max(far, std::hypot(cx - bcx, cy - bcy));
        }
        float den = std::max(1.0f, far - r0);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float d = std::hypot(x + 0.5f - bcx, y + 0.5f - bcy) - r0;
                C.prior[(size_t)y * w + x] = d > 0 ? P.prior * d / den : 0.0f;
            }
    }

    /* ---- 4. GrabCut from the seed colour: the box-core cluster with the best core share x unlikeness to the
     * ring background (so an occluder crossing the box edge or sky around a small bird is not the seed) ---- */
    /* border share of each core cluster: ring pixels within Mahalanobis^2 9 of its colour */
    double BS[8] = {0};
    GMM g1s[8]; /* each core cluster's colour as a one-component model */
    bool occ[8] = {false};
    std::vector<uint8_t> occpix; /* seeded call: seed cells of an occluder (a colour region crossing the seed edge) */
    {
        Acc a[8];
        for (int c = 0; c < C.nc; c++) a[c].clear();
        for (int i = 0; i < n; i++)
            if (C.cl[i] >= 0) a[C.cl[i]].add(&lab[3 * (size_t)i], C.cw[i]);
        std::vector<uint8_t> mc, cross;
        std::vector<int> comp, stk;
        if (seed) occpix.assign(n, 0);
        for (int c = 0; c < C.nc; c++) {
            if (a[c].w <= 0) continue;
            GMM &g1 = g1s[c];
            g1.k = 1;
            set_comp(g1.g[0], a[c], a[c].w, P.var_min);
            g1.g[0].c = 0.0f;
            int k = 0;
            for (int i = 0; i < n; i++)
                if (C.ringw[i] > 0 && -2.0f * g1.lcomp(0, &lab[3 * (size_t)i]) <= 9.0f) k++;
            BS[c] = (double)k / C.nring;
            if (!seed) continue;
            /* occluder: the seed cells of this colour that are 8-connected, through cells of the same colour,
             * to cells of it outside the dilated seed (a branch running on out of the subject). The colour is
             * an occluder colour when such cells are at least sd_occ of its seed cells. */
            mc.assign(n, 0);
            for (int i = 0; i < n; i++) mc[i] = -2.0f * g1.lcomp(0, &lab[3 * (size_t)i]) <= 9.0f;
            comp.assign(n, -1);
            cross.clear();
            int nin = 0, nocc = 0;
            for (int s0 = 0; s0 < n; s0++) {
                if (!mc[s0] || comp[s0] >= 0) continue;
                const int L = (int)cross.size();
                bool out = false;
                comp[s0] = L;
                stk.push_back(s0);
                while (!stk.empty()) {
                    int q = stk.back();
                    stk.pop_back();
                    if (C.ringw[q] > 0) out = true;
                    int qx = q % w, qy = q / w;
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = qx + dx, yy = qy + dy;
                            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                            int r = yy * w + xx;
                            if (mc[r] && comp[r] < 0) {
                                comp[r] = L;
                                stk.push_back(r);
                            }
                        }
                }
                cross.push_back(out ? 1 : 0);
            }
            /* only thin crossing parts are occluders: the component's largest inner distance inside the seed is
             * at most sd_thin of the seed's (a subject part that runs on out of the seed is thick) */
            {
                std::vector<uint8_t> in(n);
                for (int i = 0; i < n; i++) in[i] = C.inbox[i] && mc[i];
                std::vector<int> din;
                chamfer(in.data(), w, h, false, din);
                std::vector<int> thick(cross.size(), 0);
                for (int i = 0; i < n; i++)
                    if (in[i]) thick[comp[i]] = std::max(thick[comp[i]], din[i]);
                for (size_t L = 0; L < cross.size(); L++)
                    if (cross[L] && thick[L] > P.sd_thin * seed_dmax) cross[L] = 0;
            }
            for (int i = 0; i < n; i++)
                if (C.inbox[i] && mc[i]) {
                    nin++;
                    if (cross[comp[i]]) nocc++;
                }
            occ[c] = nin > 0 && nocc >= P.sd_occ * nin;
            if (occ[c])
                for (int i = 0; i < n; i++)
                    if (C.inbox[i] && mc[i] && cross[comp[i]]) occpix[i] = 1;
        }
    }
    /* seeded call: occluder cells join the background sample (with a weight that gives them at least 1 / kbg
     * of it, so the background model has a component for them) and the ring background model is refitted,
     * so the cut removes the occluder from the seed */
    if (seed) {
        int added = 0;
        for (int i = 0; i < n; i++) added += occpix[i] && C.ringw[i] <= 0;
        if (added > 0) {
            const float wo = std::max(1.0f, (float)C.nring / ((float)P.kbg * added));
            for (int i = 0; i < n; i++)
                if (occpix[i] && C.ringw[i] <= 0) C.ringw[i] = wo;
            C.nring += added;
            GMM b0;
            init_gmm(b0, lab.data(), C.ringw.data(), n, P.kbg, P.var_min, lbl);
            if (b0.k > 0) {
                C.bg0 = b0;
                for (int i = 0; i < n; i++) C.lbg0[i] = C.bg0.logp(&lab[3 * (size_t)i]);
                std::vector<float> v;
                for (int i = 0; i < n; i++)
                    if (C.ringw[i] > 0) v.push_back(-C.lbg0[i]);
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                C.ring_med = v[v.size() / 2];
            }
            /* the border shares count the background sample, which now holds the occluder cells */
            for (int c = 0; c < C.nc; c++) {
                if (g1s[c].k == 0) continue;
                int k = 0;
                for (int i = 0; i < n; i++)
                    if (C.ringw[i] > 0 && -2.0f * g1s[c].lcomp(0, &lab[3 * (size_t)i]) <= 9.0f) k++;
                BS[c] = (double)k / C.nring;
            }
        }
    }
    /* unlikeness of each core cluster to the ring background, under the final background model (after the
     * seeded call's occluder refit, which the seed choice and the segmentation both use) */
    for (int i = 0; i < n; i++)
        if (C.cl[i] >= 0) U[C.cl[i]] += C.cw[i] * (-C.lbg0[i] - C.ring_med);
    int cbest = -1;
    double pbest = 0.0;
    bool any_ok = false;
    for (int c = 0; c < C.nc; c++) any_ok |= W[c] > 0 && !occ[c];
    for (int c = 0; c < C.nc; c++)
        if (W[c] > 0 && (!any_ok || !occ[c])) {
            double unlike = std::min(1.0, std::max(0.1, U[c] / W[c] / 4.0));
            double pre = W[c] / Wt * unlike * (1.0 - P.bs_disc * std::min(1.0, BS[c] / P.bs_sat));
            if (cbest < 0 || pre > pbest) {
                cbest = c;
                pbest = pre;
            }
        }
#ifdef SHARP_SUBJ_TUNE
    if (std::getenv("SHARP_SUBJ_V"))
        for (int c = 0; c < C.nc; c++)
            std::fprintf(stderr, "cl %d W %.3f U %.2f BS %.3f%s%s\n", c, W[c] / Wt, W[c] > 0 ? U[c] / W[c] : 0.0, BS[c],
                         c == cbest ? " best" : "", occ[c] ? " occluder" : "");
    {
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = C.cl[i] < 0 ? 0.f : 60.f + 60.f * C.cl[i];
        DUMP("cl", v.data(), w, h, 1.0f, 0.0f);
    }
#endif
    Seg best;
    bool found = false;
    int used_fb = 0;
    Cut cut;
    if (cbest >= 0) {
        bool join[8] = {false};
        join[cbest] = true;
        const float ju = seed ? P.sd_join_u : P.join_u;
        if (ju > 0)
            for (int c = 0; c < C.nc; c++)
                if (W[c] > 0 && !occ[c] && U[c] / W[c] >= ju && BS[c] <= P.join_bs && W[c] / Wt >= P.join_w)
                    join[c] = true;
        std::vector<uint8_t> hard(n);
        std::vector<float> sw(n);
        std::vector<int> sl(n, 0);
        for (int i = 0; i < n; i++) {
            bool j = C.cl[i] >= 0 && join[C.cl[i]];
            hard[i] = j && C.seedzone[i];
            sw[i] = j ? C.cw[i] : 0.0f;
            sl[i] = j ? C.cl[i] : 0;
        }
        found = segment(C, hard, sw, sl, best, cut);
    }
    /* ---- fallback: the box sits on background (sky beside a flying bird, the box next to the subject):
     * seed from the most salient blob near the box, salient = badly explained by the ring background ---- */
    if (P.fb && (!found || best.obj < P.fb_obj)) {
        const float zx = bhw * P.fb_zone + 1.0f, zy = bhh * P.fb_zone + 1.0f;
        const float diag = std::sqrt(bhw * bhw + bhh * bhh);
        std::vector<uint8_t> cand(n, 0);
        std::vector<int> comp(n, -1), stk;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                bool zone = seed ? sD[i] != 0 : std::fabs(x + 0.5f - bcx) <= zx && std::fabs(y + 0.5f - bcy) <= zy;
                cand[i] = zone && C.ringw[i] <= 0 && -C.lbg0[i] - C.ring_med > P.fb_sal;
            }
        int ncomp = 0, bestc = -1;
        double bests = 0.0;
        for (int s0 = 0; s0 < n; s0++) {
            if (!cand[s0] || comp[s0] >= 0) continue;
            double sc = 0.0;
            int cnt = 0;
            comp[s0] = ncomp;
            stk.push_back(s0);
            while (!stk.empty()) {
                int p = stk.back();
                stk.pop_back();
                int px = p % w, py = p / w;
                float ddx = std::max(0.0f, std::fabs(px + 0.5f - bcx) - bhw),
                      ddy = std::max(0.0f, std::fabs(py + 0.5f - bcy) - bhh);
                sc += std::min(20.0f, -C.lbg0[p] - C.ring_med) * std::exp(-std::hypot(ddx, ddy) / diag);
                cnt++;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = px + dx, yy = py + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        int q = yy * w + xx;
                        if (cand[q] && comp[q] < 0) {
                            comp[q] = ncomp;
                            stk.push_back(q);
                        }
                    }
            }
            if (cnt >= 3 && sc > bests) {
                bests = sc;
                bestc = ncomp;
            }
            ncomp++;
        }
        if (bestc >= 0) {
            std::vector<uint8_t> hard(n);
            std::vector<float> sw(n);
            for (int i = 0; i < n; i++) {
                hard[i] = comp[i] == bestc;
                sw[i] = hard[i] ? 1.0f : 0.0f;
            }
            Seg S;
            std::vector<int> sl(n, 0);
            /* seeded call: the fallback competes by objectness x how much of the seed core it covers (a
             * salient occluder at the seed's edge does not replace a weak but central subject) */
            auto score = [&](const Seg &g) {
                if (!seed) return (double)g.obj;
                double a = 0.0, t = 0.0;
                for (int i = 0; i < n; i++) {
                    t += C.cw[i];
                    if (g.keep[i]) a += C.cw[i];
                }
                return g.obj * std::min(1.0, t > 0 ? P.sd_fbcov * a / t : 0.0);
            };
            bool ok = segment(C, hard, sw, sl, S, cut);
#ifdef SHARP_SUBJ_TUNE
            if (std::getenv("SHARP_SUBJ_V"))
                std::fprintf(stderr, "fallback obj %.3f score %.3f vs first obj %.3f score %.3f\n", ok ? S.obj : -1.f,
                             ok ? score(S) : -1.0, found ? best.obj : -1.f, found ? score(best) : -1.0);
#endif
            if (ok && (!found || score(S) > score(best))) {
                best = std::move(S);
                found = true;
                used_fb = 1;
            }
        }
    }
    if (!found) return finish(SHARP_OK);
    shape_feats(C, best);
    if (feat) {
        float *q = feat;
        q[0] = best.obj;
        q[1] = best.sep;
        q[2] = best.fill;
        q[3] = best.fbord;
        q[4] = best.ring_seed;
        q[5] = cbest >= 0 ? (float)BS[cbest] : -1.f;
        q[6] = cbest >= 0 && W[cbest] > 0 ? (float)(U[cbest] / W[cbest]) : -1.f;
        q[7] = cbest >= 0 ? (float)(W[cbest] / Wt) : -1.f;
        q[8] = (float)used_fb;
        q[9] = best.abox;
        q[10] = best.cov;
        q[11] = best.compact;
        q[12] = best.uniq;
        q[13] = best.thick;
        q[14] = best.texd;
        q[15] = best.ringfg;
        q[16] = (float)best.area / n;
        q[17] = best.adrop;
    }
    float conf = best.obj;
    if (conf < P.conf_min) return finish(SHARP_OK);
    /* stuff rule: a mask that is a speck next to the AF box, or one whose colours are weakly separated from
     * the surroundings and common outside the mask (foliage, bark, grass), is no subject: conf 0 */
    if (best.abox < P.stuff_abox || (best.sep < P.stuff_sep && best.uniq > P.stuff_uniq)) return finish(SHARP_OK);
    const std::vector<uint8_t> &keep = best.keep;

    /* ---- 5. back to the region grid ---- */
    /* low-res cells whose 3x3 neighbourhood is mixed hold the boundary; elsewhere the label is copied */
    std::vector<uint8_t> mixc(n, 0);
    for (int gy = 0; gy < h; gy++)
        for (int gx = 0; gx < w; gx++) {
            int v0 = keep[(size_t)gy * w + gx];
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = sharp::clampi(gx + dx, 0, w - 1), yy = sharp::clampi(gy + dy, 0, h - 1);
                    if (keep[(size_t)yy * w + xx] != v0) mixc[(size_t)gy * w + gx] = 1;
                }
        }
    const size_t N = (size_t)width * height;
    std::vector<uint8_t> M(N);
    std::vector<int> bid(N, -1);
    int nb = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            size_t c = (size_t)(y / f) * w + x / f;
            M[(size_t)y * width + x] = keep[c];
            if (mixc[c]) bid[(size_t)y * width + x] = nb++;
        }
    auto pix_lab = [&](int x, int y, float *z) {
        const uint8_t *r = rgb + (ptrdiff_t)y * stride + 3 * x;
        lin_lab(lin[r[0]], lin[r[1]], lin[r[2]], P.lscale, z);
    };
    if (nb > 0) {
        /* second cut on the band pixels at the region grid: the final colour models as unaries, 8-way
         * contrast pairwise terms; pixels outside the band are fixed and enter as terminal costs */
        std::vector<float> zb(3 * (size_t)nb);
        std::vector<int> bx(nb), by(nb);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                int b = bid[(size_t)y * width + x];
                if (b < 0) continue;
                bx[b] = x;
                by[b] = y;
                pix_lab(x, y, &zb[3 * (size_t)b]);
            }
        static const int NX8[8] = {1, 0, 1, -1, -1, 0, -1, 1}, NY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        auto dist2 = [](const float *a, const float *b) {
            return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
        };
        double sd = 0.0;
        long cnt = 0;
        for (int b = 0; b < nb; b++)
            for (int d = 0; d < 4; d++) {
                int xx = bx[b] + NX8[d], yy = by[b] + NY8[d];
                if (xx < 0 || xx >= width || yy >= height) continue;
                int q = bid[(size_t)yy * width + xx];
                if (q < 0) continue;
                sd += dist2(&zb[3 * (size_t)b], &zb[3 * (size_t)q]);
                cnt++;
            }
        const double beta = cnt && sd > 0 ? 0.5 / (sd / cnt) : 0.0;
        const float SCALE = 64.0f;
        MaxFlow g(nb, 4 * nb);
        for (int b = 0; b < nb; b++) {
            const float *z = &zb[3 * (size_t)b];
            float dfg = -best.fg.logp(z) * P.uw_r, dbg = -best.bg.logp(z) * P.uw_r;
            float m = std::min(dfg, dbg);
            float cs = std::min(1e5f, dbg - m), ck = std::min(1e5f, dfg - m);
            for (int d = 0; d < 8; d++) {
                int xx = bx[b] + NX8[d], yy = by[b] + NY8[d];
                if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
                size_t pq = (size_t)yy * width + xx;
                int q = bid[pq];
                if (q >= 0 && d >= 4) continue; /* band pairs: once, from the forward side */
                float zq[3];
                const float *zp = zq;
                if (q >= 0) zp = &zb[3 * (size_t)q];
                else pix_lab(xx, yy, zq);
                float wgt =
                    P.gamma_r * (float)std::exp(-beta * dist2(z, zp)) * ((NX8[d] && NY8[d]) ? 0.70710678f : 1.0f);
                if (q >= 0) {
                    MaxFlow::cap_t c = (MaxFlow::cap_t)std::lround(wgt * SCALE);
                    if (c > 0) g.add_edge(b, q, c, c);
                } else if (M[pq]) {
                    cs += wgt;
                } else {
                    ck += wgt;
                }
            }
            g.add_tweights(b, (MaxFlow::cap_t)std::lround(cs * SCALE), (MaxFlow::cap_t)std::lround(ck * SCALE));
        }
        g.run();
        for (int b = 0; b < nb; b++) M[(size_t)by[b] * width + bx[b]] = (uint8_t)g.is_source(b);
    }
    if (seed) hybrid_mask(seed, cam, P.hx_thin, width, height, P.sd_near, M);
    int ax0 = width, ay0 = height, ax1 = 0, ay1 = 0, area = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            uint8_t v = M[(size_t)y * width + x];
            if (mask) mask[(size_t)y * width + x] = v ? 255 : 0;
            if (!v) continue;
            area++;
            if (x < ax0) ax0 = x;
            if (x + 1 > ax1) ax1 = x + 1;
            if (y < ay0) ay0 = y;
            if (y + 1 > ay1) ay1 = y + 1;
        }
    if (area == 0) {
        if (mask) std::memset(mask, 0, (size_t)width * height);
        return finish(SHARP_OK);
    }
    out->box[0] = ax0;
    out->box[1] = ay0;
    out->box[2] = ax1;
    out->box[3] = ay1;
    out->area = area;
    out->conf = conf;
    if (how) *how = cam ? 1 : 0;
    return finish(SHARP_OK);
}

} // namespace sharp
