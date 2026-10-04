/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Public C ABI: ISA dispatch, region logic, decision model, JPEG / CR3 front ends. */
#define SHARP_BUILD 1
#include "sharp.h"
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
#include <thread>
#include <vector>

#if defined(SHARP_HAVE_X86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(SHARP_WITH_TURBOJPEG)
#include <turbojpeg.h>
#endif

using namespace sharp;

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

namespace {

/* ------------------------------------------------------------------ CPU detection */

#if defined(SHARP_HAVE_X86)
static void cpuid(int leaf, int sub, unsigned r[4])
{
#if defined(_MSC_VER)
    int t[4];
    __cpuidex(t, leaf, sub);
    for (int i = 0; i < 4; i++) r[i] = (unsigned)t[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

static uint64_t xgetbv0()
{
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned eax, edx;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#endif
}
#endif

static int detect_best()
{
#if defined(SHARP_HAVE_X86)
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) return SHARP_ISA_SCALAR;
    cpuid(1, 0, r);
    bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(osxsave && avx)) return SHARP_ISA_SCALAR;
    uint64_t xcr0 = xgetbv0();
    if ((xcr0 & 6) != 6) return SHARP_ISA_SCALAR;      /* XMM + YMM state */
    cpuid(7, 0, r);
    bool avx2 = (r[1] >> 5) & 1;
    bool f = (r[1] >> 16) & 1, dq = (r[1] >> 17) & 1, bw = (r[1] >> 30) & 1, vl = (r[1] >> 31) & 1;
    if (!avx2) return SHARP_ISA_SCALAR;
    if (f && dq && bw && vl && (xcr0 & 0xe0) == 0xe0)   /* opmask + ZMM state */
        return SHARP_ISA_AVX512;
    return SHARP_ISA_AVX2;
#elif defined(SHARP_HAVE_NEON)
    return SHARP_ISA_NEON;   /* part of the AArch64 baseline */
#else
    return SHARP_ISA_SCALAR;
#endif
}

static std::atomic<int> g_isa{-1};
static std::mutex g_mutex;

/* the best path the CPU supports, detected once (a function-local static: its initialisation is
 * thread-safe, so concurrent first calls neither race nor detect twice) */
static int best_isa()
{
    static const int best = detect_best();
    return best;
}

/* a path this build and CPU can run: scalar always, the best path and the x86 paths below it */
static bool isa_ok(int isa)
{
    if (isa == SHARP_ISA_SCALAR) return true;
    const int best = best_isa();
    if (isa == best) return true;
    return best <= SHARP_ISA_AVX512 && isa >= SHARP_ISA_SCALAR && isa < best;
}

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

static int current_isa()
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

static const KernelTable *table_for(int isa)
{
#if defined(SHARP_HAVE_X86)
    if (isa == SHARP_ISA_AVX512) return isa_avx512::table();
    if (isa == SHARP_ISA_AVX2) return isa_avx2::table();
#else
    (void)isa; /* NEON uses the baseline kernel table; only vecops has NEON code */
#endif
    return isa_scalar::table();
}

/* ------------------------------------------------------------------ model */

static const Params &params()
{
    static const Params p;
    return p;
}

static sharp_model g_model;
static bool g_model_init = false;
static std::mutex g_model_mutex;

static void model_legacy(sharp_model *m)
{
    /* The Magpie fa4 box logistic (field/focus_abs.py: B0 -6.2068, B_TILE 19.9578, B_HF 0.6478,
     * B_ISO 0.2835) expressed in this library's features.  es_q75 reproduces fa_tile75
     * (r 0.998).  hf_snr is a different band-pass statistic; on the 837 testsel frames the
     * affine map fa_hf ~ 1.5 * hf_snr + 0.75 gives the closest band agreement with fa4
     * (tools/fa4_swap.py), so b_hf = 0.6478 * 1.5 and b0 = -6.2068 + 0.6478 * 0.75.
     * ob_n counts half-resolution outline samples, about 0.45 x fa4's count, so fa4's
     * OB_MIN_N 50 becomes 22 (agreement 1.000 on the same frames).  See README, "Accuracy". */
    m->b0 = -5.72095f;
    m->b_es = 19.9578f;
    m->b_hf = 0.9717f;
    m->b_hp = 0.0f;
    m->b_ob = 0.0f;
    m->b_iso = 0.2835f;
    m->ob_missing = 0.0f;
    m->t_sharp = 0.80f;
    m->t_likely = 0.50f;
    m->t_unsure = 0.20f;
    m->ob_soft = 3.0f;
    m->ob_min_n = 22;
    m->kind = SHARP_MODEL_LEGACY;
    m->b_es2 = 0.0f;
}

static void model_default(sharp_model *m)
{
    /* Contrast model, no ISO term: logistic regression (ridge 1e-2 on standardised features, as
     * tools/evaluate.py) of the user's pass/fail ratings on es_c50, es_n50 and ob_q25 over the 245
     * rated frames (of 249) of the 837-frame testsel manifest that have all three. The fit weighs
     * es_c50 and es_n50 almost exactly oppositely, i.e. it reads their difference: the steepness of
     * the edges that are coherent at the fine scale (feather detail) beyond that of the edges
     * coherent at the coarse scale (outlines). Both are noise-corrected, so no ISO term is needed.
     * Both are averaged over 16 tile grids (every pair of x and y offsets), so the fit does not depend
     * on one grid placement.
     * The specification was chosen after trying about 14 on the same 249 labels, so its gain over the
     * legacy model is not proven. Refitted on the features with the grain cap (hiso-grain merge; the
     * cap changes 14 of the rated frames): LOBO accuracy 0.755 [0.705, 0.808], 10-fold x 20 0.750, OOF
     * AUC 0.796 (before the cap: 0.743 / 0.740 / 0.794, coefficients b0 -1.06678, b_es 103.02996,
     * b_es2 -105.25757, b_ob -0.77780, ob_missing -0.92021). The texture fallback does not change the
     * edge features, so it does not enter the fit. Refitted on the 16 independent-offset grids
     * (hiso-cover): LOBO accuracy 0.775 [0.728, 0.824], 10-fold x 20 0.770, OOF AUC 0.810. With
     * SHARP_TILES=legacy (the 4 diagonal grids) the grain-cap coefficients above are used, so that
     * setting reproduces the previous release. README, "Accuracy"; refit with
     * tools/hiso/fit_model.py --cols es_c50,es_n50,ob_q25. */
    model_legacy(m);
    const char *tiles = getenv("SHARP_TILES");
    if (tiles && (!strcmp(tiles, "legacy") || !strcmp(tiles, "0"))) {
        m->b0 = -0.90882f;
        m->b_es = 100.68669f;
        m->b_es2 = -103.24812f;
        m->b_ob = -0.83117f;
        m->ob_missing = -0.98336f;
    } else {
        m->b0 = -0.76648f;
        m->b_es = 122.11794f;
        m->b_es2 = -127.61960f;
        m->b_ob = -0.81939f;
        m->ob_missing = -0.96942f;   /* b_ob x median ob_q25: the ob term imputed when ob is not measured */
    }
    m->b_hf = 0.0f;
    m->b_hp = 0.0f;
    m->b_iso = 0.0f;
    m->kind = SHARP_MODEL_CONTRAST;
}

/* a copy of the current model, taken under the lock: a reference would be read after the lock is
 * released, racing with sharp_model_set */
static sharp_model model()
{
    std::lock_guard<std::mutex> lk(g_model_mutex);
    if (!g_model_init) {
        model_default(&g_model);
        g_model_init = true;
    }
    return g_model;
}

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
static void texture_finish(const TexRaw &r, float iso, const Params &P, sharp_features *f, double *G_out = nullptr)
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

static void classify(sharp_features *f, float iso, const sharp_model &m)
{
    f->p_sharp = NAN;
    f->band = SHARP_BAND_NODATA;
    const bool contrast = m.kind == SHARP_MODEL_CONTRAST, robust = contrast || m.kind == SHARP_MODEL_NOISE_ROBUST;
    const float es = contrast ? f->es_c50
                     : robust ? f->es_n50
                              : f->es_q75,
                hf = robust ? f->hf_n : f->hf_snr, hp = robust ? f->hp_n : f->hp_snr;
    const float es2 = contrast ? f->es_n50 : NAN;
    const int tiles = contrast ? f->tiles_c : robust ? f->tiles_n : f->tiles;
    if (tiles == 0 && std::isfinite(hf)) {
        f->band = SHARP_BAND_NOEDGE;
        /* texture fallback: no edge tile qualified, but the box holds texture above the grain */
        if (robust && f->tx_ok && std::isfinite(f->p_tex) && tex_fallback()) {
            const float p = f->p_tex;
            f->p_sharp = p;
            f->band = p >= m.t_sharp    ? SHARP_BAND_SHARP
                      : p >= m.t_likely ? SHARP_BAND_LIKELY
                      : p >= m.t_unsure ? SHARP_BAND_UNSURE
                                        : SHARP_BAND_SOFT;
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
    int b = p >= m.t_sharp    ? SHARP_BAND_SHARP
            : p >= m.t_likely ? SHARP_BAND_LIKELY
            : p >= m.t_unsure ? SHARP_BAND_UNSURE
                              : SHARP_BAND_SOFT;
    if ((b == SHARP_BAND_SHARP || b == SHARP_BAND_LIKELY) && f->ob_n >= m.ob_min_n && std::isfinite(f->ob_med) &&
        f->ob_med >= m.ob_soft)
        b = SHARP_BAND_WRONGPART;
    f->band = b;
}

/* ------------------------------------------------------------------ region */

const int MARGIN = 32, MAX_BOX = 1200, MIN_BOX = 32;

/* clip / cap the box, then the crop region (box + margin) inside width x height.
 * Returns false when the box is too small. */
static bool region(int width, int height, const int box[4], int b[4], int R[4])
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
static bool region_finite(const float *img, ptrdiff_t stride, const int R[4])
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

struct TLS {
    Workspace ws;
    std::vector<float> Y;
};

static TLS &tls()
{
    static thread_local TLS t;
    return t;
}

static int measure_crop_u8(const uint8_t *crop, ptrdiff_t stride, int W, int H, const int bx[4], float iso,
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
static int measure_crop_f32(int W, int H, const int bx[4], float iso, sharp_features *out)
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

static void init_features(sharp_features *f)
{
    memset(f, 0, sizeof *f);
    f->version = SHARP_VERSION;
    f->noise_sigma = f->es_q50 = f->es_q75 = f->es_max = NAN;
    f->hf_snr = f->hp_snr = f->band_energy = f->hp_energy = NAN;
    f->noise_ref = f->es_n50 = f->es_n75 = f->hf_n = f->hp_n = f->es_c50 = f->es_c75 = NAN;
    f->ob_med = f->ob_q25 = f->ob_q75 = NAN;
    f->p_sharp = NAN;
    f->band = SHARP_BAND_NODATA;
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
static int measure_crop_debug(int W, int H, const int R[4], const int bx[4], float iso, sharp_features *out,
                              sharp_debug *d, const uint8_t *band = nullptr, MaskCapture *mc = nullptr)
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
    memcpy(d->box, bx, sizeof(int) * 4);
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

static void debug_release(sharp_debug *d)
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

/* ------------------------------------------------------------------ CR3 (ISO-BMFF) */

static uint32_t be32(const uint8_t *p)
{ return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3]; }
static uint64_t be64(const uint8_t *p) { return ((uint64_t)be32(p) << 32) | be32(p + 4); }

struct Box {
    uint64_t start, end;
};   /* payload range */

/* The header before mdat is < 1 MB on every CR3 body seen; a box walk that reaches past this is a damaged
 * file, not a reason to allocate gigabytes. The full-size JPEG is < 64 MB on every body. A CR3 has fewer
 * than 20 boxes on any level; CR3_MAX_BOXES bounds each walk on a crafted file. */
static const uint64_t CR3_MAX_HEAD = 64ull << 20, CR3_MAX_JPEG = 256ull << 20;
static const int CR3_MAX_BOXES = 4096;

/* The ISO-BMFF box header at h[a], for a box that must end by `limit` (the end of the enclosing box, or of the
 * file at the top level). Size field 0: the box runs to limit; 1: a 64-bit largesize follows the type. Returns
 * false when the header does not fit in the buffer or before limit, or when the size is smaller than the
 * header or reaches past limit (so a + size never wraps and every step of a walk advances by >= 8 bytes). */
static bool box_header(const std::vector<uint8_t> &h, uint64_t a, uint64_t limit, uint64_t &size, uint64_t &hl)
{
    const uint64_t n = std::min<uint64_t>(limit, h.size());
    if (a > n || n - a < 8) return false;
    size = be32(&h[a]);
    hl = 8;
    if (size == 1) {
        if (n - a < 16) return false;
        size = be64(&h[a + 8]);
        hl = 16;
    } else if (size == 0) {
        size = limit - a;
    }
    return size >= hl && size <= limit - a;
}

/* the first child box `name` of the payload [a, b) (b <= h.size()); false when absent or a box is damaged */
static bool find_child(const std::vector<uint8_t> &h, uint64_t a, uint64_t b, const char *name, Box &out)
{
    for (int k = 0; k < CR3_MAX_BOXES && a < b; k++) {
        uint64_t size, hl;
        if (!box_header(h, a, b, size, hl)) return false;
        if (!memcmp(&h[a + 4], name, 4)) {
            out.start = a + hl;
            out.end = a + size;
            return true;
        }
        a += size;
    }
    return false;
}

static bool contains(const std::vector<uint8_t> &h, const Box &b, const char *tag)
{
    for (uint64_t i = b.start; i + 4 <= b.end; i++)
        if (!memcmp(&h[i], tag, 4)) return true;
    return false;
}

/* size of the open file (UINT64_MAX when unknown); leaves the position at the start */
static uint64_t file_size(FILE *fp)
{
#if defined(_WIN32)
    const long long n = _fseeki64(fp, 0, SEEK_END) == 0 ? _ftelli64(fp) : -1;
#else
    const long long n = fseeko(fp, 0, SEEK_END) == 0 ? (long long)ftello(fp) : -1;
#endif
    rewind(fp);
    return n < 0 ? UINT64_MAX : (uint64_t)n;
}

static int cr3_locate(FILE *fp, uint64_t *off, uint64_t *sz)
{
    const uint64_t fsize = file_size(fp);
    std::vector<uint8_t> h(512 * 1024);
    size_t got = fread(h.data(), 1, h.size(), fp);
    h.resize(got);
    /* top-level walk up to mdat. Every box before mdat must lie inside the file; mdat may reach past its end
     * (a truncated copy whose JPEG, at the start of mdat, is still complete). */
    uint64_t pos = 0, moov_at = 0, moov_hl = 0, moov_size = 0;
    bool have_moov = false, have_mdat = false;
    for (int k = 0; k < CR3_MAX_BOXES && pos <= CR3_MAX_HEAD; k++) {
        if (pos + 16 > h.size()) {
            size_t old = h.size();
            h.resize(pos + 64 * 1024);
            size_t more = fread(h.data() + old, 1, h.size() - old, fp);
            h.resize(old + more);
        }
        const bool mdat = pos + 8 <= h.size() && !memcmp(&h[pos + 4], "mdat", 4);
        uint64_t size, hl;
        if (!box_header(h, pos, mdat ? UINT64_MAX : fsize, size, hl)) break;
        if (mdat) {
            have_mdat = true;
            break;
        }
        if (!memcmp(&h[pos + 4], "moov", 4)) {
            moov_at = pos;
            moov_hl = hl;
            moov_size = size;
            have_moov = true;
        }
        pos += size;
    }
    if (!have_moov || !have_mdat) return SHARP_E_FORMAT;
    /* the walk read past moov, so h holds all of it unless the walk stopped early */
    if (moov_at + moov_size > h.size()) return SHARP_E_FORMAT;
    const Box moov{moov_at + moov_hl, moov_at + moov_size};
    Box trak, mdia, minf, stbl, stsd, stsz, stco;
    if (!find_child(h, moov.start, moov.end, "trak", trak)) return SHARP_E_FORMAT;
    if (!find_child(h, trak.start, trak.end, "mdia", mdia)) return SHARP_E_FORMAT;
    if (!find_child(h, mdia.start, mdia.end, "minf", minf)) return SHARP_E_FORMAT;
    if (!find_child(h, minf.start, minf.end, "stbl", stbl)) return SHARP_E_FORMAT;
    /* the sample entry of the first track: 'CRAW' with a 'JPEG' child, or with 'hvcC' in an HDR PQ CR3 */
    if (!find_child(h, stbl.start, stbl.end, "stsd", stsd)) return SHARP_E_FORMAT;
    if (contains(h, stsd, "hvcC") || contains(h, stsd, "HEVC")) return SHARP_E_HEVC;
    if (!find_child(h, stbl.start, stbl.end, "stsz", stsz)) return SHARP_E_FORMAT;
    /* stsz: version/flags (4), sample_size (4), count (4), [sizes] */
    if (stsz.start + 12 > stsz.end) return SHARP_E_FORMAT;
    uint64_t sample = be32(&h[stsz.start + 4]);
    if (sample == 0) {
        if (stsz.start + 16 > stsz.end) return SHARP_E_FORMAT;
        sample = be32(&h[stsz.start + 12]);
    }
    uint64_t offset;
    if (find_child(h, stbl.start, stbl.end, "co64", stco)) {
        if (stco.start + 16 > stco.end) return SHARP_E_FORMAT;
        offset = be64(&h[stco.start + 8]);
    } else if (find_child(h, stbl.start, stbl.end, "stco", stco)) {
        if (stco.start + 12 > stco.end) return SHARP_E_FORMAT;
        offset = be32(&h[stco.start + 8]);
    } else return SHARP_E_FORMAT;
    if (sample < 4 || sample > CR3_MAX_JPEG) return SHARP_E_FORMAT;
    *off = offset;
    *sz = sample;
    return SHARP_OK;
}

/* closes a FILE when the scope ends, also when a std::bad_alloc unwinds through it */
struct FileCloser {
    FILE *f;
    explicit FileCloser(FILE *fp) : f(fp) {}
    ~FileCloser()
    {
        if (f) fclose(f);
    }
    FileCloser(const FileCloser &) = delete;
    FileCloser &operator=(const FileCloser &) = delete;
};

static int cr3_read_jpeg(const char *path, std::vector<uint8_t> &jpg, uint64_t *off_out, uint64_t *sz_out)
{
    FileCloser file(fopen(path, "rb"));
    FILE *fp = file.f;
    if (!fp) return SHARP_E_IO;
    uint64_t off, sz;
    int rc = cr3_locate(fp, &off, &sz);
    if (rc == SHARP_OK) {
        if (off_out) *off_out = off;
        if (sz_out) *sz_out = sz;
#if defined(_WIN32)
        if (_fseeki64(fp, (long long)off, SEEK_SET) != 0) rc = SHARP_E_IO;
#else
        if (fseeko(fp, (off_t)off, SEEK_SET) != 0) rc = SHARP_E_IO;
#endif
        if (rc == SHARP_OK) {
            jpg.resize((size_t)sz);
            if (fread(jpg.data(), 1, (size_t)sz, fp) != (size_t)sz) rc = SHARP_E_IO;
            else if (jpg[0] != 0xff || jpg[1] != 0xd8) rc = SHARP_E_FORMAT;
        }
    }
    return rc;
}

/* ------------------------------------------------------------------ JPEG (turbojpeg 3) */

#if defined(SHARP_WITH_TURBOJPEG)
struct TJ {
    tjhandle h = nullptr;
    std::vector<uint8_t> buf;
    ~TJ()
    {
        if (h) tj3Destroy(h);
    }
};
static TJ &tj()
{
    static thread_local TJ t;
    if (!t.h) t.h = tj3Init(TJINIT_DECOMPRESS);
    return t;
}

/* SHARP_JPEG=turbo forces the turbojpeg decode (for comparisons); default: the luma crop decoder
 * (jpeg_luma.cpp) with turbojpeg as the fallback for streams it does not support */
static bool use_fast_jpeg()
{
    static const bool v = [] {
        const char *e = getenv("SHARP_JPEG");
        return !(e && !strcmp(e, "turbo"));
    }();
    return v;
}

static int jpeg_measure(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out)
{
    if (use_fast_jpeg()) {
        int W, H;
        if (jpeg_luma_size((const uint8_t *)jpeg, size, &W, &H) == 0) {
            int b[4], R[4];
            if (!region(W, H, box, b, R)) return SHARP_E_SMALL;
            auto t0 = std::chrono::steady_clock::now();
            TLS &t = tls();
            const int cw = R[2] - R[0], ch = R[3] - R[1];
            if (t.Y.size() < (size_t)cw * ch) t.Y.resize((size_t)cw * ch);
            if (jpeg_luma_crop((const uint8_t *)jpeg, size, R[0], R[1], R[2], R[3], t.Y.data()) == 0) {
                g_stage_ms[9] +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
                memcpy(out->box, b, sizeof(int) * 4);
                return measure_crop_f32(cw, ch, bx, iso, out);
            }
        }
    }
    auto t0 = std::chrono::steady_clock::now();
    TJ &t = tj();
    if (!t.h) return SHARP_E_JPEG;
    if (tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return SHARP_E_JPEG;
    int W = tj3Get(t.h, TJPARAM_JPEGWIDTH), H = tj3Get(t.h, TJPARAM_JPEGHEIGHT), ss = tj3Get(t.h, TJPARAM_SUBSAMP);
    int b[4], R[4];
    if (!region(W, H, box, b, R)) return SHARP_E_SMALL;
    /* A known subsampling: decode only the crop, its left edge moved down to an iMCU boundary. An unusual
     * one (TJSAMP_UNKNOWN = -1, or any value outside tjMCUWidth): turbojpeg cannot crop such a stream, so
     * decode the whole image and measure the crop inside it. */
    const bool crop = ss >= 0 && ss < TJ_NUMSAMP;
    int ax = 0;
    tjregion cr;
    if (crop) {
        const int mcuw = tjMCUWidth[ss];
        ax = R[0] - R[0] % mcuw;
        cr.x = ax;
        cr.y = R[1];
        cr.w = R[2] - ax;
        cr.h = R[3] - R[1];
    } else {
        cr.x = 0;
        cr.y = 0;
        cr.w = W;
        cr.h = H;
    }
    tjscalingfactor one = {1, 1};
    tj3SetScalingFactor(t.h, one);
    if (crop && tj3SetCroppingRegion(t.h, cr) < 0) return SHARP_E_JPEG;
    size_t need = (size_t)cr.w * cr.h;
    if (t.buf.size() < need) t.buf.resize(need);
    int rc = tj3Decompress8(t.h, (const unsigned char *)jpeg, size, t.buf.data(), cr.w, TJPF_GRAY);
    tjregion none = {0, 0, 0, 0};
    tj3SetCroppingRegion(t.h, none);
    if (rc < 0) {
        /* warnings (extraneous bytes, premature end) still give a usable image */
        if (tj3GetErrorCode(t.h) == TJERR_FATAL) return SHARP_E_JPEG;
    }
    g_stage_ms[9] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
    memcpy(out->box, b, sizeof(int) * 4);
    const uint8_t *src = t.buf.data() + (crop ? 0 : (size_t)R[1] * cr.w) + (R[0] - ax);
    return measure_crop_u8(src, cr.w, R[2] - R[0], R[3] - R[1], bx, iso, out);
}
#endif

/* ------------------------------------------------------------------ mask-aware features (Subject mode) */

static float median_of(std::vector<float> &v)
{
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const size_t k = v.size();
    return k % 2 ? v[k / 2] : 0.5f * (v[k / 2 - 1] + v[k / 2]);
}

/* the value at which the cumulative weight reaches q of the total (the kernel's weighted_quantile) */
static float weighted_q(std::vector<std::pair<float, float>> &sw, double q)
{
    if (sw.empty()) return NAN;
    std::sort(sw.begin(), sw.end(),
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0, acc = 0.0;
    for (auto &p : sw) tot += p.second;
    for (auto &p : sw) {
        acc += p.second;
        if (acc / tot >= q) return p.first;
    }
    return sw.back().first;
}

/* The mask call's geometry: bx = the band's bounding box in crop pixels, R = the crop region in image
 * pixels (even origin), band = the (W/2) x (H/2) half-res band map of the crop. A half-res sample is in
 * the band when a mask pixel lies within 8 px (square) of one of its 2 x 2 pixels, that is when one of
 * the 9 x 9 half-res blocks around it holds a mask pixel. Returns false when the band's bounding box is
 * under MIN_BOX a side. */
static bool mask_region(const uint8_t *mask, int width, int height, int dil, int R[4], int bx[4],
                        std::vector<uint8_t> &band)
{
    int mx0 = width, my0 = height, mx1 = 0, my1 = 0;
    double cnt = 0.0;
    for (int y = 0; y < height; y++) {
        const uint8_t *row = mask + (size_t)y * width;
        int a = 0;
        /* skip empty 8-byte words quickly */
        while (a + 8 <= width) {
            uint64_t v;
            memcpy(&v, row + a, 8);
            if (v) break;
            a += 8;
        }
        while (a < width && !row[a]) a++;
        if (a >= width) continue;
        int b = width - 1;
        while (b > a && !row[b]) b--;
        mx0 = std::min(mx0, a);
        mx1 = std::max(mx1, b + 1);
        my0 = std::min(my0, y);
        my1 = y + 1;
        long rc = 0;
        for (int x = a; x <= b; x++)
            if (row[x]) rc++;
        cnt += (double)rc;
    }
    if (cnt == 0.0) return false;
    /* the band's bounding box: the whole mask, dilated, clipped to the image (no size cap) */
    const double b0 = mx0 - dil, b1 = my0 - dil, b2 = mx1 + dil, b3 = my1 + dil;
    int b[4];
    b[0] = clampi((int)std::lround(b0), 0, width);
    b[2] = clampi((int)std::lround(b2), 0, width);
    b[1] = clampi((int)std::lround(b1), 0, height);
    b[3] = clampi((int)std::lround(b3), 0, height);
    if (b[2] - b[0] < MIN_BOX || b[3] - b[1] < MIN_BOX) return false;
    R[0] = std::max(0, b[0] - MARGIN) & ~1;
    R[1] = std::max(0, b[1] - MARGIN) & ~1;
    R[2] = std::min(width, b[2] + MARGIN);
    R[3] = std::min(height, b[3] + MARGIN);
    bx[0] = b[0] - R[0];
    bx[1] = b[1] - R[1];
    bx[2] = b[2] - R[0];
    bx[3] = b[3] - R[1];
    /* block-any map over the crop's half-res samples extended by rb blocks on each side, clipped to the image */
    const int W = R[2] - R[0], H = R[3] - R[1], w = W / 2, h = H / 2;
    const int rb = (dil + 1) / 2;
    const int ew = w + 2 * rb, eh = h + 2 * rb;
    std::vector<uint8_t> any((size_t)ew * eh, 0), rowd((size_t)ew * eh, 0);
    for (int ey = 0; ey < eh; ey++) {
        const int py = R[1] + 2 * (ey - rb);
        for (int dy = 0; dy < 2; dy++) {
            const int yy = py + dy;
            if (yy < 0 || yy >= height) continue;
            const uint8_t *row = mask + (size_t)yy * width;
            uint8_t *ar = any.data() + (size_t)ey * ew;
            for (int ex = 0; ex < ew; ex++) {
                const int xx = R[0] + 2 * (ex - rb);
                if ((xx >= 0 && xx < width && row[xx]) || (xx + 1 >= 0 && xx + 1 < width && row[xx + 1])) ar[ex] = 1;
            }
        }
    }
    /* separable (2 rb + 1)-block dilation: running counts along rows, then along columns */
    const int k = 2 * rb + 1;
    for (int ey = 0; ey < eh; ey++) {
        const uint8_t *a = any.data() + (size_t)ey * ew;
        uint8_t *o = rowd.data() + (size_t)ey * ew;
        int run = 0;
        for (int ex = 0; ex < ew + rb; ex++) {
            if (ex < ew) run += a[ex];
            if (ex - k >= 0) run -= a[ex - k];
            if (ex - rb >= 0) o[ex - rb] = run > 0;
        }
    }
    band.assign((size_t)w * h, 0);
    for (int x = 0; x < w; x++) {
        const int ex = x + rb;
        int run = 0;
        for (int ey = 0; ey < h + 2 * rb; ey++) {
            run += rowd[(size_t)ey * ew + ex];
            if (ey - k >= 0) run -= rowd[(size_t)(ey - k) * ew + ex];
            if (ey - 2 * rb >= 0) band[(size_t)(ey - 2 * rb) * w + x] = run > 0;
        }
    }
    return true;
}

static void init_subject_features(sharp_subject_features *o)
{
    memset(o, 0, sizeof *o);
    o->es_c50_best = o->es_n50_best = o->ob_q25_best = NAN;
    o->es_c50_all = o->es_n50_all = o->ob_q25_all = NAN;
    for (int i = 0; i < 4; i++) o->zone[i] = -1;
}

/* the subject features from the kernel's box features f on the band and its capture mc; R: crop origin.
 * keep (one per mc.tiles, or NULL = all) and pkeep (one per mc.points, or NULL = all): the tiles and
 * outline points left after occluder rejection; with them the *_all features are recomputed from the
 * capture (the kernel's own box features use every tile and point). */
static void mask_features(const Features &f, const MaskCapture &mc, const Params &P, const int R[4],
                          sharp_subject_features *o, const std::vector<uint8_t> *keep = nullptr,
                          const std::vector<uint8_t> *pkeep = nullptr)
{
    auto kept = [&](size_t i) { return !keep || (*keep)[i]; };
    auto pkept = [&](size_t i) { return !pkeep || (*pkeep)[i]; };
    o->tiles_total = mc.tiles_cov_max;
    if (!keep && !pkeep) {
        o->es_c50_all = f.es_c50;
        o->es_n50_all = f.es_n50;
        o->ob_q25_all = f.ob_q25;
        o->tiles_q = f.tiles_c;
    } else {
        double sc = 0.0, sn = 0.0;
        int kc = 0, kn = 0, tq = 0;
        std::vector<float> vc, vn;
        for (int g = 0; g < mc.n_grid; g++) {
            vc.clear();
            vn.clear();
            for (size_t i = 0; i < mc.tiles.size(); i++) {
                const MaskTile &t = mc.tiles[i];
                if (t.grid != g || !kept(i)) continue;
                if (std::isfinite(t.es_c)) vc.push_back(t.es_c);
                if (std::isfinite(t.es_n)) vn.push_back(t.es_n);
            }
            tq = std::max(tq, (int)vc.size());
            if (!vc.empty()) {
                sc += median_of(vc);
                kc++;
            }
            if (!vn.empty()) {
                sn += median_of(vn);
                kn++;
            }
        }
        o->es_c50_all = kc ? (float)(sc / kc) : NAN;
        o->es_n50_all = kn ? (float)(sn / kn) : NAN;
        o->tiles_q = tq;
        std::vector<std::pair<float, float>> sw;
        int cand = 0;
        for (size_t i = 0; i < mc.points.size(); i++) {
            if (!pkept(i)) continue;
            cand++;
            if (mc.points[i].pass) sw.emplace_back(mc.points[i].sigma, mc.points[i].weight);
        }
        o->ob_q25_all = cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n ? weighted_q(sw, 0.25) : NAN;
    }
    const int Z = std::max(1, P.mask_zone);
    double sc = 0.0, sn = 0.0;
    int kc = 0, kn = 0;
    float best = -INFINITY;
    int zr[4] = {-1, -1, -1, -1};
    std::vector<float> vc, vn;
    for (int g = 0; g < mc.n_grid; g++) {
        /* this grid's tiles on their lattice */
        int nx = 0, ny = 0;
        for (const MaskTile &t : mc.tiles)
            if (t.grid == g) {
                nx = std::max(nx, t.ix + 1);
                ny = std::max(ny, t.iy + 1);
            }
        if (!nx) continue;
        std::vector<int> at((size_t)nx * ny, -1);
        for (size_t i = 0; i < mc.tiles.size(); i++)
            if (mc.tiles[i].grid == g) at[(size_t)mc.tiles[i].iy * nx + mc.tiles[i].ix] = (int)i;
        const int zx = std::min(Z, nx), zy = std::min(Z, ny), need = (zx * zy + 1) / 2;
        float gbest = -INFINITY, gbest_n = NAN;
        int gz[4] = {0, 0, 0, 0};
        for (int ay = 0; ay + zy <= ny; ay++)
            for (int ax = 0; ax + zx <= nx; ax++) {
                vc.clear();
                vn.clear();
                int r[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
                for (int yy = ay; yy < ay + zy; yy++)
                    for (int xx = ax; xx < ax + zx; xx++) {
                        const int i = at[(size_t)yy * nx + xx];
                        if (i < 0 || !kept((size_t)i)) continue;
                        const MaskTile &t = mc.tiles[(size_t)i];
                        if (std::isfinite(t.es_c)) vc.push_back(t.es_c);
                        if (std::isfinite(t.es_n)) vn.push_back(t.es_n);
                        r[0] = std::min(r[0], t.x0);
                        r[1] = std::min(r[1], t.y0);
                        r[2] = std::max(r[2], t.x1);
                        r[3] = std::max(r[3], t.y1);
                    }
                if ((int)vc.size() < need) continue;
                const float v = median_of(vc);
                if (v > gbest) {
                    gbest = v;
                    gbest_n = median_of(vn);
                    memcpy(gz, r, sizeof gz);
                }
            }
        if (!(gbest > -INFINITY)) continue;
        sc += gbest;
        kc++;
        if (std::isfinite(gbest_n)) {
            sn += gbest_n;
            kn++;
        }
        if (gbest > best) {
            best = gbest;
            memcpy(zr, gz, sizeof zr);
        }
    }
    if (kc) o->es_c50_best = (float)(sc / kc);
    if (kn) o->es_n50_best = (float)(sn / kn);
    if (zr[0] >= 0) {
        std::vector<std::pair<float, float>> sw;
        int cand = 0;
        for (size_t i = 0; i < mc.points.size(); i++) {
            const MaskPoint &p = mc.points[i];
            if (p.x < zr[0] || p.x >= zr[2] || p.y < zr[1] || p.y >= zr[3] || !pkept(i)) continue;
            cand++;
            if (p.pass) sw.emplace_back(p.sigma, p.weight);
        }
        if (cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n) o->ob_q25_best = weighted_q(sw, 0.25);
        o->zone[0] = zr[0] + R[0];
        o->zone[1] = zr[1] + R[1];
        o->zone[2] = zr[2] + R[0];
        o->zone[3] = zr[3] + R[1];
    }
}

/* half-res block-any map (w x h) of a full-res width x height mask over the crop R: a sample is set when
 * one of its 2 x 2 pixels is */
static void half_any(const uint8_t *mask, int width, int height, const int R[4], int w, int h,
                     std::vector<uint8_t> &out)
{
    out.assign((size_t)w * h, 0);
    for (int y = 0; y < h; y++)
        for (int dy = 0; dy < 2; dy++) {
            const int yy = R[1] + 2 * y + dy;
            if (yy >= height) continue;
            const uint8_t *row = mask + (size_t)yy * width;
            uint8_t *o = out.data() + (size_t)y * w;
            for (int x = 0; x < w; x++) {
                const int xx = R[0] + 2 * x;
                if ((xx < width && row[xx]) || (xx + 1 < width && row[xx + 1])) o[x] = 1;
            }
        }
}

/* occluder rejection on the capture: per tile the flagged share of its strongest candidates (frac) and
 * whether it is rejected, per point whether it is kept; returns the qualifying tiles rejected (summed
 * over the grids) */
static int occluder_reject(const float *Y, int W, int H, const uint8_t *mask, const uint8_t *exclude, int width,
                           int height, const int R[4], const std::vector<uint8_t> &band, const MaskCapture &mc,
                           const Params &P, bool keep_all, std::vector<float> &frac, std::vector<uint8_t> &keep,
                           std::vector<uint8_t> &pkeep)
{
    OccMaps m;
    occluder_maps(Y, W, H, P, m);
    const int w = m.w, h = m.h;
    std::vector<uint8_t> hm, hx, flag;
    half_any(mask, width, height, R, w, h, hm);
    if (exclude) half_any(exclude, width, height, R, w, h, hx);
    occluder_flags(m, hm.data(), exclude ? hx.data() : nullptr, band.data(), (P.mask_band + 1) / 2, P, flag);
    frac.assign(mc.tiles.size(), NAN);
    keep.assign(mc.tiles.size(), 1);
    std::vector<float> buf;
    /* integral images of the candidates (gated band samples) and of the flagged candidates: a tile without
     * candidates has frac NaN, one without flagged candidates frac 0, without the quantile */
    const size_t iw = (size_t)w + 1;
    std::vector<int> ic(iw * (h + 1), 0), ifl(iw * (h + 1), 0);
    for (int y = 0; y < h; y++) {
        int rc = 0, rf = 0;
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            const int c = band[i] && m.gate[i];
            rc += c;
            rf += c && flag[i];
            ic[(y + 1) * iw + x + 1] = ic[y * iw + x + 1] + rc;
            ifl[(y + 1) * iw + x + 1] = ifl[y * iw + x + 1] + rf;
        }
    }
    auto box_sum = [&](const std::vector<int> &I, int xa, int ya, int xb, int yb) {
        return I[yb * iw + xb] - I[ya * iw + xb] - I[yb * iw + xa] + I[ya * iw + xa];
    };
    int nrej = 0, nkeep_q = 0;
    for (size_t i = 0; i < mc.tiles.size(); i++) {
        const MaskTile &t = mc.tiles[i];
        const int ya = std::max(0, t.y0 / 2), yb = std::min(h, (t.y1 + 1) / 2);
        const int xa = std::max(0, t.x0 / 2), xb = std::min(w, (t.x1 + 1) / 2);
        if (xa >= xb || ya >= yb || box_sum(ic, xa, ya, xb, yb) == 0) frac[i] = NAN;
        else if (box_sum(ifl, xa, ya, xb, yb) == 0) frac[i] = 0.0f;
        else frac[i] = occluder_tile_frac(m, band.data(), flag, t.x0, t.y0, t.x1, t.y1, buf);
        const bool q = std::isfinite(t.es_c);
        if (frac[i] >= P.occ_frac) {
            keep[i] = 0;
            nrej += q;
        } else {
            nkeep_q += q;
        }
    }
    /* outline points on or next to a flagged sample */
    std::vector<uint8_t> fd((size_t)w * h);
    dilate_map(flag.data(), w, h, 1, fd.data());
    pkeep.assign(mc.points.size(), 1);
    for (size_t i = 0; i < mc.points.size(); i++) {
        const int x = clampi((int)(mc.points[i].x / 2), 0, w - 1), y = clampi((int)(mc.points[i].y / 2), 0, h - 1);
        if (w > 0 && h > 0 && fd[(size_t)y * w + x]) pkeep[i] = 0;
    }
    if (keep_all && !nkeep_q && nrej) std::fill(keep.begin(), keep.end(), (uint8_t)1);
    return nrej;
}

/* sharp_measure_mask_u8 / _debug_u8 / _ex_u8: dbg NULL = the plain mask kernel; exclude, flags, ex, tiles:
 * the _ex call's additions (NULL / 0 = the plain call, bit for bit) */
static int measure_mask(const uint8_t *img, int width, int height, ptrdiff_t stride, const uint8_t *mask, float iso,
                        sharp_subject_features *out, sharp_debug *dbg, const uint8_t *exclude = nullptr, int flags = 0,
                        sharp_subject_features_ex *ex = nullptr, sharp_mask_tile *tiles = nullptr, int tiles_cap = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    init_subject_features(out);
    const Params &P = params();
    int R[4], bx[4];
    std::vector<uint8_t> band;
    if (!mask_region(mask, width, height, P.mask_band, R, bx, band)) return SHARP_E_SMALL;
    const int W = R[2] - R[0], H = R[3] - R[1];
    const KernelTable *kt = table_for(current_isa());
    TLS &t = tls();
    if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
    kt->to_f32(img + (ptrdiff_t)R[1] * stride + R[0], stride, W, H, t.Y.data());
    sharp_features f;
    init_features(&f);
    for (int i = 0; i < 4; i++) f.box[i] = bx[i] + R[i & 1];
    MaskCapture mc;
    if (dbg) {
        const int rc = measure_crop_debug(W, H, R, bx, iso, &f, dbg, band.data(), &mc);
        if (rc != SHARP_OK) return rc;
    } else {
        f.crop_w = W;
        f.crop_h = H;
        kt->measure_mask(t.Y.data(), W, H, bx, iso, P, t.ws, f, band.data(), mc);
    }
    if (!ex) {
        mask_features(f, mc, P, R, out);
        out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return SHARP_OK;
    }
    /* the _ex call: the features without rejection first, then (SHARP_MASK_REJECT) with it */
    sharp_subject_features raw;
    init_subject_features(&raw);
    mask_features(f, mc, P, R, &raw);
    ex->es_c50_all_raw = raw.es_c50_all;
    ex->es_n50_all_raw = raw.es_n50_all;
    ex->ob_q25_all_raw = raw.ob_q25_all;
    ex->tiles_q_raw = raw.tiles_q;
    std::vector<float> frac;
    std::vector<uint8_t> keep, pkeep;
    if (flags & SHARP_MASK_REJECT) {
        auto tr = std::chrono::steady_clock::now();
        ex->tiles_rejected = occluder_reject(t.Y.data(), W, H, mask, exclude, width, height, R, band, mc, P,
                                             (flags & SHARP_MASK_KEEP_ALL) != 0, frac, keep, pkeep);
        mask_features(f, mc, P, R, out, &keep, &pkeep);
        ex->reject_ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    } else {
        *out = raw;
    }
    int nq = 0;
    for (const MaskTile &m : mc.tiles) nq += std::isfinite(m.es_c);
    ex->tiles_measured = nq;
    ex->n_tiles = (int)mc.tiles.size();
    for (size_t i = 0; i < mc.tiles.size() && (int)i < tiles_cap && tiles; i++) {
        const MaskTile &m = mc.tiles[i];
        sharp_mask_tile &o = tiles[i];
        o.grid = m.grid;
        o.box[0] = m.x0 + R[0];
        o.box[1] = m.y0 + R[1];
        o.box[2] = m.x1 + R[0];
        o.box[3] = m.y1 + R[1];
        o.es_c = m.es_c;
        o.es_n = m.es_n;
        o.cover = m.cover;
        o.occ_frac = frac.empty() ? NAN : frac[i];
        o.rejected = keep.empty() ? 0 : !keep[i];
    }
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

} // namespace

/* ================================================================== public API */

extern "C" {

SHARP_API int sharp_version(void) { return SHARP_VERSION; }

SHARP_API void sharp_profile_ms(double *out16, int reset)
{
    for (int i = 0; i < 16; i++) {
        if (out16) out16[i] = g_stage_ms[i];
        if (reset) g_stage_ms[i] = 0;
    }
}

SHARP_API const char *sharp_isa_name(int isa)
{
    switch (isa) {
    case SHARP_ISA_SCALAR: return "scalar";
    case SHARP_ISA_AVX2: return "avx2";
    case SHARP_ISA_AVX512: return "avx512";
    case SHARP_ISA_NEON: return "neon";
    default: return "?";
    }
}

SHARP_API int sharp_isa_available(int isa) { return isa_ok(isa) ? 1 : 0; }
SHARP_API int sharp_get_isa(void)
{
    return api_guard([] { return current_isa(); });
}

SHARP_API int sharp_set_isa(int isa)
{
    return api_guard([&] {
        std::lock_guard<std::mutex> lk(g_mutex);
        if (isa < 0) {
            g_isa.store(-1);
        } else {
            if (!isa_ok(isa)) return SHARP_E_ARG;
            g_isa.store(isa);
        }
        return g_isa.load() >= 0 ? g_isa.load() : best_isa();
    });
}

SHARP_API void sharp_model_default(sharp_model *m)
{
    if (m) model_default(m);
}
SHARP_API void sharp_model_legacy(sharp_model *m)
{
    if (m) model_legacy(m);
}
SHARP_API void sharp_model_get(sharp_model *m)
{
    if (m)
        (void)api_guard([&] {
            *m = model();
            return SHARP_OK;
        });
}
SHARP_API void sharp_model_set(const sharp_model *m)
{
    if (!m) return;
    (void)api_guard([&] {
        std::lock_guard<std::mutex> lk(g_model_mutex);
        g_model = *m;
        g_model_init = true;
        return SHARP_OK;
    });
}
SHARP_API void sharp_classify(sharp_features *f, float iso)
{
    if (f)
        (void)api_guard([&] {
            classify(f, iso, model());
            return SHARP_OK;
        });
}

SHARP_API const char *sharp_band_name(int band)
{
    static const char *names[] = {"nodata", "soft", "unsure", "likely", "sharp", "noedge", "wrongpart"};
    return band >= 0 && band < 7 ? names[band] : "?";
}

SHARP_API int sharp_measure_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                               sharp_features *out)
{
    if (!image_ok(img, width, height, stride, 1) || !box || !out) return SHARP_E_ARG;
    return api_guard([&] {
        init_features(out);
        int b[4], R[4];
        if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
        int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
        memcpy(out->box, b, sizeof(int) * 4);
        return measure_crop_u8(img + (ptrdiff_t)R[1] * stride + R[0], stride, R[2] - R[0], R[3] - R[1], bx, iso, out);
    });
}

SHARP_API int sharp_measure_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4], float iso,
                                sharp_features *out)
{
    if (!image_ok(img, width, height, stride, 1) || !box || !out) return SHARP_E_ARG;
    return api_guard([&] {
        init_features(out);
        int b[4], R[4];
        if (!region(width, height, box, b, R)) return SHARP_E_SMALL;
        if (!region_finite(img, stride, R)) return SHARP_E_ARG;
        int bx[4] = {b[0] - R[0], b[1] - R[1], b[2] - R[0], b[3] - R[1]};
        memcpy(out->box, b, sizeof(int) * 4);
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
        memcpy(out->box, b, sizeof(int) * 4);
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
        memcpy(out->box, b, sizeof(int) * 4);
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

SHARP_API int sharp_jpeg_size(const void *jpeg, size_t size, int *width, int *height)
{
    if (!jpeg || !width || !height) return SHARP_E_ARG;
#if defined(SHARP_WITH_TURBOJPEG)
    return api_guard([&] {
        TJ &t = tj();
        if (!t.h || tj3DecompressHeader(t.h, (const unsigned char *)jpeg, size) < 0) return SHARP_E_JPEG;
        *width = tj3Get(t.h, TJPARAM_JPEGWIDTH);
        *height = tj3Get(t.h, TJPARAM_JPEGHEIGHT);
        return SHARP_OK;
    });
#else
    (void)jpeg;
    (void)size;
    (void)width;
    (void)height;
    return SHARP_E_JPEG;
#endif
}

SHARP_API int sharp_measure_jpeg(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out)
{
    if (!jpeg || !box || !out || size < 4) return SHARP_E_ARG;
    init_features(out);
#if defined(SHARP_WITH_TURBOJPEG)
    return api_guard([&] { return jpeg_measure(jpeg, size, box, iso, out); });
#else
    return SHARP_E_JPEG;
#endif
}

SHARP_API int sharp_jpeg_luma_u8(const void *jpeg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out,
                                 ptrdiff_t stride)
{
    if (!jpeg || !out || size < 4 || x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || stride < (ptrdiff_t)x1 - x0)
        return SHARP_E_ARG;
    return api_guard([&] {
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
        for (int y = 0; y < y1 - y0; y++)
            memcpy(out + (ptrdiff_t)y * stride, src + (size_t)y * cr.w, (size_t)(x1 - x0));
        return SHARP_OK;
#else
        return SHARP_E_JPEG;
#endif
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
    if (threads <= 0) threads = (int)std::thread::hardware_concurrency();
    if (threads < 1) threads = 1;
    if (threads > n) threads = n;
    std::atomic<int> next{0}, ok{0};
    auto work = [&]() {
        for (;;) {
            int i = next.fetch_add(1);
            if (i >= n) break;
            int r = sharp_measure_cr3(paths[i], boxes + 4 * i, isos ? isos[i] : 0.0f, out + i);
            if (rc) rc[i] = r;
            if (r == SHARP_OK) ok.fetch_add(1);
        }
    };
    /* work() does not throw (sharp_measure_cr3 is guarded). Starting a thread can (std::system_error at a
     * thread limit), and a joinable std::thread destroyed during unwinding calls std::terminate: reserve
     * first, so that emplace_back cannot reallocate, and stop starting threads at the first failure. The
     * threads already started and this one then share all frames. */
    std::vector<std::thread> pool;
    try {
        pool.reserve((size_t)threads - 1);
    } catch (...) {
        threads = 1;
    }
    for (int t = 1; t < threads; t++) {
        try {
            pool.emplace_back(work);
        } catch (...) {
            break;
        }
    }
    work();
    for (auto &t : pool) t.join();
    return ok.load();
}

} // extern "C"
