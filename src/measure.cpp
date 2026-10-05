/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Texture measure, region logic and the debug variants ("what the library sees"). */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "internal.h"
#include "tex_prior.h"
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

namespace sharp {
thread_local double g_stage_ms[16] = {0};

float *Workspace::buf(int i, size_t n)
{
    if ((int)bufs.size() <= i) bufs.resize((size_t)i + 1);
    if (bufs[(size_t)i].size() < n) bufs[(size_t)i].resize(n);
    return bufs[(size_t)i].data();
}

uint64_t *Workspace::words(int i, size_t nwords)
{
    if ((int)raw.size() <= i) raw.resize((size_t)i + 1);
    if (raw[(size_t)i].size() < nwords) raw[(size_t)i].resize(nwords);
    return raw[(size_t)i].data();
}
} // namespace sharp

namespace sharp {

/* ------------------------------------------------------------------ texture measure */

/* SHARP_TEX=0 disables the noedge fallback to p_tex (the fields are still filled) */
static bool tex_fallback()
{
    static const bool on = [] {
        const char *e = std::getenv("SHARP_TEX");
        return !(e && e[0] == '0');
    }();
    return on;
}

/* prior grain variance of band b (0 = b2, 1 = b3, 2 = b0) at this ISO for every grey level 0..255:
 * log-linear in ISO between the table ISOs (clamped at the ends), linear in grey between the
 * 16-level bin centres 8 + 16 i (clamped) */
static void tex_prior_row(float iso, int b, double out[256])
{
    double row[16];
    const double x = std::log2(std::max(iso, 1.0f));
    const double L0 = std::log2((double)TX_PRIOR_ISO[0]), Ln = std::log2((double)TX_PRIOR_ISO[TX_PRIOR_N - 1]);
    if (x <= L0)
        for (int i = 0; i < 16; i++) row[i] = TX_PRIOR[0][b][i];
    else if (x >= Ln)
        for (int i = 0; i < 16; i++) row[i] = TX_PRIOR[TX_PRIOR_N - 1][b][i];
    else {
        int j = 0;
        while (j + 1 < TX_PRIOR_N - 1 && std::log2((double)TX_PRIOR_ISO[j + 1]) < x) j++;
        const double La = std::log2((double)TX_PRIOR_ISO[j]), Lb = std::log2((double)TX_PRIOR_ISO[j + 1]);
        const double t = (x - La) / (Lb - La);
        for (int i = 0; i < 16; i++)
            row[i] =
                std::exp((1.0 - t) * std::log((double)TX_PRIOR[j][b][i]) + t * std::log((double)TX_PRIOR[j + 1][b][i]));
    }
    for (int g = 0; g < 256; g++) {
        const double u = (g - 8.0) / 16.0;
        if (u <= 0.0) out[g] = row[0];
        else if (u >= 15.0) out[g] = row[15];
        else {
            const int i = (int)u;
            const double f = u - i;
            out[g] = (1.0 - f) * row[i] + f * row[i + 1];
        }
    }
}

/* the ISO-dependent part of the texture measure, in scalar code from the kernel's ISO-free sums, so
 * that every ISA path gives the same result */
void texture_finish(const TexRaw &r, float iso, const Params &P, sharp_features *f, double *G_out)
{
    f->tx = NAN;
    f->tx_ok = 0;
    f->tx_s = NAN;
    f->p_tex = NAN;
    if (G_out) G_out[0] = G_out[1] = G_out[2] = NAN;
    if (!r.valid || r.nhist == 0) return;
    const bool have_p = iso > 0.0f;
    const double cf = have_p ? P.tx_c : 1.0;
    const float kk[3] = {r.k2, r.k3, r.k0};
    double G[3];
    for (int b = 0; b < 3; b++) {
        double pr[256];
        if (have_p) tex_prior_row(iso, b, pr);
        const bool have_f = std::isfinite(kk[b]);
        if (!have_p && !have_f) {
            G[b] = INFINITY;
            continue;
        }
        double acc = 0.0;
        for (int g = 0; g < 256; g++) {
            if (!r.hist[g]) continue;
            double v = INFINITY;
            if (have_f) v = cf * kk[b] * P.nlf2[g];
            if (have_p) v = std::min(v, pr[g]);
            acc += v * r.hist[g];
        }
        G[b] = acc / r.nhist;
    }
    const double G2 = G[0], G3 = G[1], G0 = G[2];
    if (G_out)
        for (int b = 0; b < 3; b++) G_out[b] = G[b];
    const double s = std::isfinite(G0) && G0 > 0.0 ? std::min(std::max(r.E0 / G0, 1.0), (double)P.tx_smax) : 1.0;
    const double T2 = r.E2 - (1.0 + P.tx_m) * s * G2, T3 = r.E3 - (1.0 + P.tx_m) * s * G3;
    f->tx_s = (float)s;
    if (!(std::isfinite(T3) && T3 > 0.0 && T3 >= P.tx_v * s * G3)) return;
    f->tx_ok = 1;
    const double tx = std::max(T2, 0.0) / T3;
    f->tx = (float)tx;
    f->p_tex = tx > 0.0 ? (float)(1.0 / (1.0 + std::pow(P.tx_t0 / tx, (double)P.tx_slope))) : 0.0f;
}

void classify(sharp_features *f, float iso, const sharp_model &m)
{
    f->p_sharp = NAN;
    f->level = SHARP_LEVEL_NODATA;
    const bool contrast = m.kind == SHARP_MODEL_CONTRAST, robust = contrast || m.kind == SHARP_MODEL_NOISE_ROBUST;
    const float es = contrast ? f->es_c50
                     : robust ? f->es_n50
                              : f->es_q75,
                hf = robust ? f->hf_n : f->hf_snr, hp = robust ? f->hp_n : f->hp_snr;
    const float es2 = contrast ? f->es_n50 : NAN;
    const int tiles = contrast ? f->tiles_c : robust ? f->tiles_n : f->tiles;
    if (tiles == 0 && std::isfinite(hf)) {
        f->level = SHARP_LEVEL_NOEDGE;
        /* texture fallback: no edge tile qualified, but the box holds texture above the grain */
        if (robust && f->tx_ok && std::isfinite(f->p_tex) && tex_fallback()) {
            const float p = f->p_tex;
            f->p_sharp = p;
            f->level = p >= m.t_sharp    ? SHARP_LEVEL_SHARP
                       : p >= m.t_likely ? SHARP_LEVEL_LIKELY
                       : p >= m.t_unsure ? SHARP_LEVEL_UNSURE
                                         : SHARP_LEVEL_SOFT;
        }
        return;
    }
    if (!std::isfinite(es) || (m.b_hf != 0.0f && !std::isfinite(hf)) || (m.b_es2 != 0.0f && !std::isfinite(es2)))
        return;
    float z = m.b0 + m.b_es * es;
    if (m.b_es2 != 0.0f) z += m.b_es2 * es2;
    if (m.b_hf != 0.0f) z += m.b_hf * hf;
    if (m.b_hp != 0.0f && std::isfinite(hp)) z += m.b_hp * hp;
    if (m.b_ob != 0.0f) z += std::isfinite(f->ob_q25) ? m.b_ob * f->ob_q25 : m.ob_missing;
    if (m.b_iso != 0.0f && iso > 0.0f) z += m.b_iso * (float)std::log2(iso / 1600.0);
    float p = 1.0f / (1.0f + std::exp(-z));
    f->p_sharp = p;
    int b = p >= m.t_sharp    ? SHARP_LEVEL_SHARP
            : p >= m.t_likely ? SHARP_LEVEL_LIKELY
            : p >= m.t_unsure ? SHARP_LEVEL_UNSURE
                              : SHARP_LEVEL_SOFT;
    if ((b == SHARP_LEVEL_SHARP || b == SHARP_LEVEL_LIKELY) && f->ob_n >= m.ob_min_n && std::isfinite(f->ob_med) &&
        f->ob_med >= m.ob_soft)
        b = SHARP_LEVEL_WRONGPART;
    f->level = b;
}

/* ------------------------------------------------------------------ region */

/* clip / cap the box, then the crop region (box + margin) inside width x height.
 * Returns false when the box is too small. */
bool region(int width, int height, const int box[4], int b[4], int R[4])
{
    double x0 = box[0], y0 = box[1], x1 = box[2], y1 = box[3];
    double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1);
    x0 = std::max(x0, cx - MAX_BOX / 2.0);
    x1 = std::min(x1, cx + MAX_BOX / 2.0);
    y0 = std::max(y0, cy - MAX_BOX / 2.0);
    y1 = std::min(y1, cy + MAX_BOX / 2.0);
    b[0] = clampi((int)std::lround(x0), 0, width);
    b[2] = clampi((int)std::lround(x1), 0, width);
    b[1] = clampi((int)std::lround(y0), 0, height);
    b[3] = clampi((int)std::lround(y1), 0, height);
    if (b[2] - b[0] < MIN_BOX || b[3] - b[1] < MIN_BOX) return false;
    R[0] = std::max(0, b[0] - MARGIN) & ~1;
    R[1] = std::max(0, b[1] - MARGIN) & ~1;
    R[2] = std::min(width, b[2] + MARGIN);
    R[3] = std::min(height, b[3] + MARGIN);
    return true;
}

/* true when every value of the crop region R of a float image is finite (no NaN, no +-inf).
 * Integer test on the exponent bits, so it holds under any floating-point compiler mode. */
bool region_finite(const float *img, ptrdiff_t stride, const int R[4])
{
    const int W = R[2] - R[0];
    uint32_t bad = 0;
    for (int y = R[1]; y < R[3]; y++) {
        const float *row = img + (ptrdiff_t)y * stride + R[0];
        for (int x = 0; x < W; x++) {
            uint32_t u;
            memcpy(&u, row + x, sizeof u);
            bad |= (uint32_t)((u & 0x7f800000u) == 0x7f800000u);
        }
        if (bad) return false;
    }
    return true;
}


TLS &tls()
{
    static thread_local TLS t;
    return t;
}

int measure_crop_u8(const uint8_t *crop, ptrdiff_t stride, int W, int H, const int bx[4], float iso,
                    sharp_features *out)
{
    auto t0 = std::chrono::steady_clock::now();
    const KernelTable *kt = table_for(current_isa());
    TLS &t = tls();
    size_t n = (size_t)W * H;
    if (t.Y.size() < n) t.Y.resize(n);
    kt->to_f32(crop, stride, W, H, t.Y.data());
    out->crop_w = W;
    out->crop_h = H;
    kt->measure(t.Y.data(), W, H, bx, iso, params(), t.ws, *out);
    texture_finish(t.ws.tex, iso, params(), out);
    classify(out, iso, model());
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

/* measure the float crop already in tls().Y (W x H, row stride W) */
int measure_crop_f32(int W, int H, const int bx[4], float iso, sharp_features *out)
{
    auto t0 = std::chrono::steady_clock::now();
    const KernelTable *kt = table_for(current_isa());
    TLS &t = tls();
    out->crop_w = W;
    out->crop_h = H;
    kt->measure(t.Y.data(), W, H, bx, iso, params(), t.ws, *out);
    texture_finish(t.ws.tex, iso, params(), out);
    classify(out, iso, model());
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

void init_features(sharp_features *f)
{
    memset(f, 0, sizeof *f);
    f->version = SHARP_ABI_VERSION;
    f->noise_sigma = f->es_q50 = f->es_q75 = f->es_max = NAN;
    f->hf_snr = f->hp_snr = f->band_energy = f->hp_energy = NAN;
    f->noise_ref = f->es_n50 = f->es_n75 = f->hf_n = f->hp_n = f->es_c50 = f->es_c75 = NAN;
    f->ob_med = f->ob_q25 = f->ob_q75 = NAN;
    f->p_sharp = NAN;
    f->level = SHARP_LEVEL_NODATA;
    f->tx = f->tx_s = f->p_tex = NAN;
    f->tx_ok = 0;
}

/* ------------------------------------------------------------------ debug ("what the library sees") */

template <class T> static T *dup_vec(const std::vector<T> &v, bool &ok)
{
    if (v.empty()) return nullptr;
    T *p = (T *)malloc(sizeof(T) * v.size());
    if (!p) {
        ok = false;
        return nullptr;
    }
    memcpy(p, v.data(), sizeof(T) * v.size());
    return p;
}

/* the logit terms of classify() for features f (the same float operations in the same order, so z and
 * p = 1 / (1 + exp(-z)) are classify's) */
static void debug_terms(sharp_debug *d, const sharp_features &f, float iso, const sharp_model &m)
{
    const bool contrast = m.kind == SHARP_MODEL_CONTRAST, robust = contrast || m.kind == SHARP_MODEL_NOISE_ROBUST;
    const float es = contrast ? f.es_c50
                     : robust ? f.es_n50
                              : f.es_q75,
                hf = robust ? f.hf_n : f.hf_snr, hp = robust ? f.hp_n : f.hp_snr;
    const float es2 = contrast ? f.es_n50 : NAN;
    d->model = m;
    d->iso = iso;
    d->es = es;
    d->es2 = es2;
    d->hf = hf;
    d->hp = hp;
    d->t_b0 = d->t_es = d->t_es2 = d->t_hf = d->t_hp = d->t_ob = d->t_iso = 0.0f;
    d->ob_imputed = 0;
    d->z = NAN;
    const int tiles = contrast ? f.tiles_c : robust ? f.tiles_n : f.tiles;
    /* no p_sharp, or p_sharp from the texture fallback (no edge tile: p_sharp = p_tex, no logit terms) */
    d->tex_fallback = std::isfinite(f.p_sharp) && tiles == 0 && std::isfinite(hf) ? 1 : 0;
    if (!std::isfinite(f.p_sharp) || d->tex_fallback) {
        d->t_b0 = d->t_es = d->t_es2 = d->t_hf = d->t_hp = d->t_ob = d->t_iso = NAN;
        return;
    }
    d->t_b0 = m.b0;
    d->t_es = m.b_es * es;
    float z = d->t_b0 + d->t_es;
    if (m.b_es2 != 0.0f) {
        d->t_es2 = m.b_es2 * es2;
        z += d->t_es2;
    }
    if (m.b_hf != 0.0f) {
        d->t_hf = m.b_hf * hf;
        z += d->t_hf;
    }
    if (m.b_hp != 0.0f && std::isfinite(hp)) {
        d->t_hp = m.b_hp * hp;
        z += d->t_hp;
    }
    if (m.b_ob != 0.0f) {
        if (std::isfinite(f.ob_q25)) d->t_ob = m.b_ob * f.ob_q25;
        else {
            d->t_ob = m.ob_missing;
            d->ob_imputed = 1;
        }
        z += d->t_ob;
    }
    if (m.b_iso != 0.0f && iso > 0.0f) {
        d->t_iso = m.b_iso * (float)std::log2(iso / 1600.0);
        z += d->t_iso;
    }
    d->z = z;
}

/* measure the float crop t.Y (W x H) with the debug kernel and fill *d; R: the region in image pixels */
/* With band and mc (the mask call): the mask debug kernel on the half-res band map, recording into *mc too */
int measure_crop_debug(int W, int H, const int R[4], const int bx[4], float iso, sharp_features *out, sharp_debug *d,
                       const uint8_t *band, MaskCapture *mc)
{
    auto t0 = std::chrono::steady_clock::now();
    const int isa = current_isa();
    const KernelTable *kt = table_for(isa);
    TLS &t = tls();
    out->crop_w = W;
    out->crop_h = H;
    DebugCapture dc;
    if (mc) kt->measure_mask_dbg(t.Y.data(), W, H, bx, iso, params(), t.ws, *out, band, *mc, dc);
    else kt->measure_dbg(t.Y.data(), W, H, bx, iso, params(), t.ws, *out, dc);
    double tex_g[3];
    texture_finish(t.ws.tex, iso, params(), out, tex_g);
    const sharp_model m = model();
    classify(out, iso, m);
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    bool ok = true;
    d->version = SHARP_DEBUG_VERSION;
    d->isa = isa;
    d->x0 = R[0];
    d->y0 = R[1];
    d->w = W;
    d->h = H;
    d->box = ic_box{bx[0], bx[1], bx[2], bx[3]};
    d->crop = (float *)malloc(sizeof(float) * (size_t)W * H);
    if (d->crop) memcpy(d->crop, t.Y.data(), sizeof(float) * (size_t)W * H);
    else ok = false;
    d->noise_ref = out->noise_ref;
    d->noise_sigma = out->noise_sigma;
    for (int k = 0; k < 5; k++) {
        d->grain_energy[k] = dc.nop[k];
        d->grain_measured[k] = dc.nop_measured[k];
        d->grain_limit[k] = dc.nop_limit[k];
    }
    {
        const TexRaw &tr = t.ws.tex;
        const bool tv = tr.valid && tr.nhist > 0;
        d->tex_energy[0] = tv ? (float)tr.E2 : NAN;
        d->tex_energy[1] = tv ? (float)tr.E3 : NAN;
        d->tex_energy[2] = tv ? (float)tr.E0 : NAN;
        for (int b = 0; b < 3; b++) d->tex_grain[b] = (float)tex_g[b];
    }
    d->block = 16;
    d->blocks_x = dc.blocks_x;
    d->blocks_y = dc.blocks_y;
    d->block_sigma = dup_vec(dc.block_sigma, ok);
    d->block_range = dup_vec(dc.block_range, ok);
    d->block_grey = dup_vec(dc.block_grey, ok);
    d->block_used = dup_vec(dc.block_used, ok);
    d->block_range_thr = dc.range_thr;
    d->grain_w = W / 2;
    d->grain_h = H / 2;
    d->grain_sigma = dup_vec(dc.grain, ok);
    d->tile = params().tile;
    d->cell = dc.cell;
    d->n_off = dc.n_off;
    for (int i = 0; i < 8; i++) {   /* version 1 fields: the diagonal grids 0 .. n_off - 1 */
        const bool diag = i < dc.n_off;
        d->offsets[i] = diag ? dc.offsets[i] : 0;
        d->es_c50_off[i] = diag ? dc.es_c50_off[i] : NAN;
        d->es_n50_off[i] = diag ? dc.es_n50_off[i] : NAN;
        d->tiles_c_off[i] = diag ? dc.tiles_c_off[i] : 0;
        d->tiles_n_off[i] = diag ? dc.tiles_n_off[i] : 0;
    }
    d->n_grid = dc.n_grid;
    for (int i = 0; i < SHARP_DEBUG_MAX_GRIDS; i++) {
        const bool used = i < dc.n_grid;
        d->grid_x[i] = used ? dc.offsets[i] : 0;
        d->grid_y[i] = used ? dc.offsets_y[i] : 0;
        d->grid_es_c50[i] = used ? dc.es_c50_off[i] : NAN;
        d->grid_es_n50[i] = used ? dc.es_n50_off[i] : NAN;
        d->grid_tiles_c[i] = used ? dc.tiles_c_off[i] : 0;
        d->grid_tiles_n[i] = used ? dc.tiles_n_off[i] : 0;
    }
    d->n_tiles = (int)dc.tiles.size();
    if (!dc.tiles.empty()) {
        d->tiles = (sharp_debug_tile *)malloc(sizeof(sharp_debug_tile) * dc.tiles.size());
        if (!d->tiles) ok = false;
        else
            for (size_t i = 0; i < dc.tiles.size(); i++) {
                const DebugTile &s = dc.tiles[i];
                d->tiles[i] = {s.off, s.x0, s.y0, s.x1, s.y1, s.cand_c, s.cand_n, s.es_c, s.es_n};
            }
    }
    d->edge_c = dup_vec(dc.edge_c, ok);
    d->edge_n = dup_vec(dc.edge_n, ok);
    d->n_points = (int)dc.points.size();
    if (!dc.points.empty()) {
        d->points = (sharp_debug_point *)malloc(sizeof(sharp_debug_point) * dc.points.size());
        if (!d->points) ok = false;
        else
            for (size_t i = 0; i < dc.points.size(); i++) {
                const DebugPoint &s = dc.points[i];
                d->points[i] = {s.x, s.y, s.sigma, s.weight, s.ratio, s.amp, s.pass};
            }
    }
    d->ob_amin = dc.ob_amin;
    d->ob_rstep = dc.ob_rstep;
    debug_terms(d, *out, iso, m);
    d->features = *out;
    return ok ? SHARP_OK : SHARP_E_NOMEM;
}

void debug_release(sharp_debug *d)
{
    free(d->crop);
    free(d->block_sigma);
    free(d->block_range);
    free(d->block_grey);
    free(d->block_used);
    free(d->grain_sigma);
    free(d->tiles);
    free(d->edge_c);
    free(d->edge_n);
    free(d->points);
    memset(d, 0, sizeof *d);
}
} // namespace sharp
