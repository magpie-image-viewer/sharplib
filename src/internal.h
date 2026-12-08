/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Internal types shared by the dispatcher and the per-ISA kernels. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstdio>
#include <mutex>
#include "sharp.h"
#include "api_util.h"
#if defined(SHARP_WITH_TURBOJPEG)
#include <turbojpeg.h>
#endif

namespace sharp {

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
/* clampi((int)x, lo, hi) without the undefined float-to-int conversion of NaN or of a value out of
 * int range: NaN gives lo; for any other x the result equals clampi((int)x, lo, hi). */
static inline int clampf_i(float x, int lo, int hi) { return x >= (float)lo ? (x < (float)hi ? (int)x : hi) : lo; }
/* histogram bin of a value x >= 0: min((int)x, hi), and hi for NaN or +inf (never out of range) */
static inline int bin_top(float x, int hi) { return x < (float)hi ? (int)x : hi; }

/* C ABI argument check of an image: p non-NULL, width and height > 0, and a row stride (in elements) whose
 * magnitude covers a row of width * elems_per_px elements (negative = bottom-up rows, p at the top row) and
 * is small enough that y * stride cannot overflow for any row y < height */
static inline bool image_ok(const void *p, int width, int height, ptrdiff_t stride, ptrdiff_t elems_per_px)
{
    if (!p || width <= 0 || height <= 0 || stride == PTRDIFF_MIN) return false;
    const ptrdiff_t a = stride < 0 ? -stride : stride;
    return a >= (ptrdiff_t)width * elems_per_px && a <= PTRDIFF_MAX / height;
}

/* C ABI boundary: runs f() and turns any C++ exception into a return code, so that none reaches a C caller
 * (unwinding through an extern "C" frame is undefined; MSVC /EHsc assumes such functions never throw).
 * Table-based exception handling costs nothing on the path that does not throw. */
template <class F> static inline int api_guard(F &&f) noexcept
{
    try {
        return f();
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

/* normalised Gaussian taps, radius r = ceil(3 sigma) (as focus_abs._gkernel) */
struct GKernel {
    float sigma = 0.0f;
    int r = 0;
    float k[64] = {0};
    void init(double s)
    {
        sigma = (float)s;
        r = (int)std::ceil(3.0 * s);
        if (r < 1) r = 1;
        if (r > 31) r = 31;
        double sum = 0.0, t[64];
        for (int i = -r; i <= r; i++) {
            t[i + r] = std::exp(-0.5 * (i / s) * (i / s));
            sum += t[i + r];
        }
        for (int i = 0; i <= 2 * r; i++) k[i] = (float)(t[i] / sum);
    }
    /* sum of k^2 (1-D), and the inner product with another kernel on a common support */
    double energy() const
    {
        double e = 0;
        for (int i = 0; i <= 2 * r; i++) e += (double)k[i] * k[i];
        return e;
    }
    double dot(const GKernel &o) const
    {
        double e = 0;
        for (int i = -r; i <= r; i++) {
            if (i < -o.r || i > o.r) continue;
            e += (double)k[i + r] * o.k[i + o.r];
        }
        return e;
    }
};

/* the tunable constants of the measurement, with the Gaussian kernels prepared */
struct Params {
    int range_kb = 11;         /* local-range window on the half-res grid (~21 full-res px) */
    int tile = 160;            /* steepness tile size */
    int n_off = 4;             /* es_n / es_c: tile-grid offsets averaged (0, 1/4, 1/2, 3/4 tile on both axes) */
    float coh = 0.7f;          /* structure-tensor coherence floor for edge pixels */
    float floor = 40.0f;       /* local-range floor (grey levels) */
    int min_cand = 400;        /* candidate pixels a tile needs */
    int min_edge_px = 40;      /* top-10 % pixels a tile needs */
    /* es_n / es_c grids: 1 = every pair of x and y offsets (n_off^2 grids); 0 = the version-2 layout, x offset
     * = y offset (n_off grids), selected with the environment variable SHARP_TILES=legacy (or 0) */
    int tile_indep = 1;
    float ob_sf = 2.0f, ob_sc = 4.0f, ob_coh = 0.5f, ob_amin = 50.0f, ob_rstep = 2.1f;
    int ob_min_cand = 50, ob_min_n = 20;
    GKernel g05, g1, g2;             /* full res: hf band (G0.5 - G1), noise residual (Y - G1), fine scale (G2) */
    GKernel gt_half, gc_half,
        gct_half;   /* half res: steepness tensor (~1.5 full), coarse image (~4 full), coarse tensor (~3 full) */
    double dog_norm = 1.0, hp_norm = 1.0;   /* white-noise gain of the DoG and high-pass filters */
    /* noise level function of the embedded JPEG: relative noise variance by grey level (1 at the
     * mid-tones), measured on the flat blocks of R5 II ISO 6400 - 12800 frames */
    float nlf2[256];
    GKernel gs_half;                 /* half res: pre-smoothing of the binned image for the local range */
    /* es_c gate: share of the expected grain energy removed from the structure tensor's trace. 0.8
     * (not the first-order 1.0) because the noisy tensor's anisotropy term is itself inflated by the
     * grain; chosen label-free on the ISO ladder, where it zeroes the bias of es_c (README). */
    float coh_nc = 0.8f;
    float hf_n_floor = 0.05f;        /* floor of the noise-subtracted band energies (hf_n, hp_n), grey levels^2 */
    /* texture measure tx (README, "Texture measure"); constants chosen on the real2 F/O series and the
     * synthetic ladder, not on the ratings */
    GKernel gh1_half;                /* half res sigma 1 (b3 = G1(Yb) - G2(Yb), ~ G2 - G4 of Y) */
    float tx_m = 0.10f;              /* margin on the grain energy (grain-level error) */
    float tx_v = 0.25f;              /* validity: coarse texture energy >= tx_v x its grain energy */
    float tx_c = 1.25f; /* the frame's own grain estimate reads pure grain 10-25 % low (block selection) */
    float tx_smax = 2.0f; /* grain self-check: grain scaled by clamp(E_b0 / G_b0, 1, tx_smax) */
    float tx_t0 = 0.22f, tx_slope = 4.0f; /* p_tex = sigmoid(tx_slope ln(tx / tx_t0)) */
    /* mask-aware features (sharp_measure_mask_*): a tile is measured when at least mask_cover of it lies in
     * the band (the mask dilated by mask_band px); the sharpest zone is a mask_zone x mask_zone block of
     * tiles. Environment overrides SHARP_MASK_ZONE (1-4) and SHARP_MASK_COVER (0-1) for tuning runs. */
    int mask_zone = 3; /* chosen on unrated frames, Magpie subject_mode.py select */
    float mask_cover = 0.5f;
    int mask_band = 8;
    /* occluder rejection (occluder.cpp, sharp_measure_mask_ex_u8 with SHARP_MASK_REJECT): seeds are gated
     * ring samples with S >= occ_seed, flagged are gated band samples with S >= occ_low within occ_rho px
     * (full res) of a seed; the ring is occ_ring px (full res) wide beyond the band. The flags then grow
     * along the occluder's edge line (occ_flood, occ_gap, occ_dang). A tile is rejected when at least
     * occ_frac of its strongest candidates are flagged. Chosen on unrated frames and synthetic occluders
     * (Magpie .scratch cxeval/cxan, docs/viewer/FOCUS-MODEL.md). Environment overrides SHARP_OCC_SEED,
     * SHARP_OCC_LOW, SHARP_OCC_RHO, SHARP_OCC_FRAC, SHARP_OCC_XSEED, SHARP_OCC_FLOOD, SHARP_OCC_GAP and
     * SHARP_OCC_DANG for tuning runs. */
    float occ_seed = 0.32f, occ_low = 0.30f, occ_frac = 0.25f;
    int occ_rho = 24, occ_ring = 32;
    int occ_xseed = 0; /* 1: excluded mask pixels seed too */
    int occ_flood = 300, occ_gap = 16; /* growth of the flags: at most occ_flood half-res samples from the
                                         * first flags, bridging gaps (low-contrast stretches) of occ_gap
                                         * samples; 0: no growth */
    float occ_dang = 20.0f; /* > 0: the growth follows a line: only along the edge of the flag it
                                         * grows from (at most 1 sample off it) and only to samples whose edge
                                         * orientation is within occ_dang degrees; 0: isotropic growth
                                         * (Chebyshev radius occ_gap per step) */
    Params()
    {
        static const float nlf_sigma[16] = {0.567f, 0.681f, 0.846f, 0.975f, 1.051f, 1.048f, 0.992f, 0.918f,
                                            0.817f, 0.801f, 0.795f, 0.793f, 0.576f, 0.446f, 0.338f, 0.231f};
        for (int v = 0; v < 256; v++) {
            double t = (v - 8.0) / 16.0;
            int i = (int)std::floor(t);
            double f = t - i, s;
            if (i < 0) s = nlf_sigma[0];
            else if (i >= 15) s = nlf_sigma[15];
            else s = (1.0 - f) * nlf_sigma[i] + f * nlf_sigma[i + 1];
            nlf2[v] = (float)(s * s);
        }
        gs_half.init(0.75);
        g05.init(0.5);
        g1.init(1.0);
        g2.init(2.0);
        gt_half.init(0.75);
        gc_half.init(2.0);
        gct_half.init(1.5);
        gh1_half.init(1.0);
        /* ||a (x) a - b (x) b||^2 = (a.a)^2 + (b.b)^2 - 2 (a.b)^2 */
        double a2 = g05.energy(), b2 = g1.energy(), ab = g05.dot(g1);
        dog_norm = a2 * a2 + b2 * b2 - 2.0 * ab * ab;
        /* ||delta - a (x) a||^2 = 1 - 2 a[0]^2 + (a.a)^2 */
        double a0 = g1.k[g1.r];
        hp_norm = 1.0 - 2.0 * a0 * a0 + b2 * b2;
        if (const char *e = getenv("SHARP_TILES"))
            if (!strcmp(e, "legacy") || !strcmp(e, "0")) tile_indep = 0;
        if (const char *e = getenv("SHARP_MASK_ZONE")) {
            int v = atoi(e);
            if (v >= 1 && v <= 4) mask_zone = v;
        }
        if (const char *e = getenv("SHARP_MASK_COVER")) {
            double v = atof(e);
            if (v >= 0.0 && v <= 1.0) mask_cover = (float)v;
        }
        if (const char *e = getenv("SHARP_OCC_SEED")) occ_seed = (float)atof(e);
        if (const char *e = getenv("SHARP_OCC_LOW")) occ_low = (float)atof(e);
        if (const char *e = getenv("SHARP_OCC_RHO")) occ_rho = std::max(0, atoi(e));
        if (const char *e = getenv("SHARP_OCC_FRAC")) occ_frac = (float)atof(e);
        if (const char *e = getenv("SHARP_OCC_XSEED")) occ_xseed = atoi(e) != 0;
        if (const char *e = getenv("SHARP_OCC_FLOOD")) occ_flood = std::max(0, atoi(e));
        if (const char *e = getenv("SHARP_OCC_GAP")) occ_gap = std::max(1, atoi(e));
        if (const char *e = getenv("SHARP_OCC_DANG")) occ_dang = (float)atof(e);
    }
};

/* grain energy of the linear operators the noise-robust features use (see kernels_impl.inl):
 * high pass Y - G1, band pass G0.5 - G1, central-difference gradients of Y, G2 and G0.5 */
enum { NOP_HP = 0, NOP_DOG, NOP_GY, NOP_G2, NOP_G05, NOP_COUNT };

/* Clipped pixels: grey >= CLIP_HI (JPEG 254 - 255, blown highlights) or <= CLIP_LO (0 - 1, crushed
 * shadows). The tone curve and the 8-bit range cut the grain there, so such pixels carry little or none
 * of it; the 1-level allowance takes in the rounding of the luma conversion next to a clipped channel.
 * A block with more than CLIP_MAX_PX of its 256 pixels clipped (1/16: its residual variance is then at
 * most about 6 % low, its sigma 3 %) is left out of the flat-block selection of the noise and grain
 * estimates, before the range threshold is taken, so a blown sky neither wins the flattest quarter
 * (its zero variance gave noise_sigma NaN) nor moves the threshold. */
constexpr float CLIP_HI = 253.5f, CLIP_LO = 1.5f;
constexpr int CLIP_MAX_PX = 16;

/* per-16-px-block statistics of a crop: mean local range, mean grey, whether the block may feed the
 * noise and grain estimates (ok: at most CLIP_MAX_PX clipped pixels), and each operator's energy
 * divided by nlf2 at the block's grey (NaN where the block was not measured) */
struct GrainBlocks {
    int nb_x = 0, nb_y = 0;
    std::vector<float> range, mean, e[NOP_COUNT];
    std::vector<uint8_t> ok;
    float measured[NOP_COUNT], limit[NOP_COUNT]; /* grain_estimate: the medians; the cap (always NaN: no cap) */
    std::vector<float> scratch;
};

/* intermediate values of the texture measure, filled by the kernel and finished by texture_finish() in
 * measure.cpp, so the last part is the same scalar code on every path */
struct TexRaw {
    bool valid = false;
    double E2 = 0, E3 = 0, E0 = 0; /* box mean energies of b2 (G1 - G2), b3 (half res G1 - G2 of Yb), b0 (Y - G0.5) */
    float k2 = NAN, k3 = NAN, k0 = NAN; /* the frame's grain estimate of each band, NLF-normalised (flat blocks) */
    uint32_t hist[256]; /* rounded Yb (half res) over the box */
    uint32_t nhist = 0;
};

/* per-thread scratch buffers, grown on demand. buf and words are defined out of line in sharp.cpp, a
 * baseline unit: an inline member function that the ISA units call would be emitted by each of them, and
 * the linker would keep one of those copies (see tests/check_isa_symbols.py). */
/* an extra tile size for the legacy es_q75 (kernels_impl.inl, legacy_es_q75): the tile constants in, the value out */
struct LegacyReq {
    int tile, min_cand, min_edge_px;
    float q75;
    /* Border Taper (sharp_measure_tiles_tp): alpha > 0 multiplies each candidate's selection key |grad Y| by the separable
     * Tukey weight of its place in the box, w(u) = w_min + (1 - w_min) * tukey_alpha(u), u = (px + 0.5) / box side; 0 = off */
    float taper_alpha = 0.0f, taper_wmin = 1.0f;
};

struct Workspace {
    GrainBlocks grain;
    LegacyReq *legacy = nullptr; /* n_legacy requests the next measurement fills; owned by the caller */
    int n_legacy = 0;
    const float *legacy_floor = nullptr; /* half-grid range floor map of the image for the legacy requests, or none */
    ptrdiff_t legacy_floor_stride = 0; /* its row stride in floats */
    int legacy_ox = 0, legacy_oy = 0; /* image px of the analysed crop's (0, 0) */
    TexRaw tex;
    std::vector<std::vector<float>> bufs;
    std::vector<std::vector<uint64_t>> raw;
    float *buf(int i, size_t n);
    uint64_t *words(int i, size_t nwords);
    /* scratch of n trivially copyable T (uninitialised in the sense that it keeps old contents) */
    template <class T> T *tbuf(int i, size_t n) { return reinterpret_cast<T *>(words(i, (n * sizeof(T) + 7) / 8)); }
};

typedef sharp_features Features;

/* stage timing for SHARP_PROFILE (sharp_profile_ms): cumulative ms per stage, this thread */
extern thread_local double g_stage_ms[16];
struct Stopwatch {
    std::chrono::steady_clock::time_point t;
    Stopwatch() : t(std::chrono::steady_clock::now()) {}
    void mark(int i)
    {
        auto n = std::chrono::steady_clock::now();
        g_stage_ms[i] += std::chrono::duration<double, std::milli>(n - t).count();
        t = n;
    }
};

/* What the measurement looked at (sharp_measure_debug_*). Filled only by the debug instantiation of the
 * kernel (measure_dbg), which runs the same arithmetic as measure and additionally records the
 * intermediate values; the normal instantiation does not contain the recording code. Coordinates are in
 * crop pixels (the W x H analysed region). */
#define SHARP_MAX_GRIDS SHARP_DEBUG_MAX_GRIDS /* n_off^2 with n_off <= 4 */
struct DebugTile {
    int off, x0, y0, x1, y1, cand_c, cand_n;
    float es_c, es_n;
};
/* one tile of the 16 grids that feed es_q50 / es_q75 / es_max (crop pixels, clipped to the box): the gated
 * candidates, the strongest-10 % count, and the tile median (NaN when the tile did not qualify) */
struct DebugLegacyTile {
    int x0, y0, x1, y1, ncand, nsel;
    float value;
};
struct DebugPoint {
    float x, y, sigma, weight, ratio, amp;
    int pass;
};
struct DebugCapture {
    /* noise: the 16 px blocks, their high-pass sigma, mean local range and grey; used = in the flattest quarter */
    int blocks_x = 0, blocks_y = 0;
    float range_thr = NAN;
    std::vector<float> block_sigma, block_range, block_grey;
    std::vector<uint8_t> block_used, block_ok; /* block_ok: not clipped (counts toward the range threshold) */
    float nop[5] = {NAN, NAN, NAN, NAN, NAN}; /* grain energies per operator at relative variance 1 (as used) */
    float nop_measured[5] = {NAN, NAN, NAN, NAN, NAN}; /* the flat-block medians before the grain cap */
    float nop_limit[5] = {NAN, NAN, NAN, NAN, NAN}; /* the cap per operator (NaN: not capped) */
    std::vector<float> grain; /* (W/2) x (H/2): expected high-pass grain sigma */
    /* steepness: every tile at every grid offset; per-offset medians; per-pixel candidate / selection maps */
    int cell = 0, n_off = 0, n_grid = 0; /* n_off: offsets per axis; n_grid: grids (offset pairs) averaged */
    int offsets[SHARP_MAX_GRIDS] = {0}, offsets_y[SHARP_MAX_GRIDS] = {0}; /* x / y offset of each grid, px */
    float es_c50_off[SHARP_MAX_GRIDS], es_n50_off[SHARP_MAX_GRIDS];
    int tiles_c_off[SHARP_MAX_GRIDS] = {0}, tiles_n_off[SHARP_MAX_GRIDS] = {0};
    std::vector<DebugTile> tiles;
    std::vector<DebugLegacyTile> legacy; /* the tiles of the legacy es_q* (all 16 grids): every tile of those grids */
    std::vector<uint8_t> edge_c, edge_n; /* W x H: 0, 1 candidate, 1 + k selected at k offsets */
    /* outline blur: every NMS candidate point with its blur estimate */
    std::vector<DebugPoint> points;
    float ob_amin = NAN, ob_rstep = NAN;
    DebugCapture()
    {
        for (int i = 0; i < SHARP_MAX_GRIDS; i++) es_c50_off[i] = es_n50_off[i] = NAN;
    }
};

/* What the mask kernel (measure_mask, sharp_measure_mask_*) records for the zone search in sharp.cpp:
 * every tile that met the band coverage at every grid (ix, iy: its position in the grid's tile lattice;
 * rectangle in crop pixels; es_c / es_n NaN when it did not qualify), and every outline candidate point
 * (crop pixels; pass = accepted into the outline blur). */
struct MaskTile {
    int grid, ix, iy, x0, y0, x1, y1;
    float cover, es_c, es_n;
};
struct MaskPoint {
    float x, y, sigma, weight;
    int pass;
};
struct MaskCapture {
    std::vector<MaskTile> tiles;
    std::vector<MaskPoint> points;
    int n_grid = 0;
    int tiles_cov_max = 0; /* the most tiles meeting the coverage at any grid */
};

/* occluder.cpp: occluder rejection maps of the mask-aware features (half resolution of the crop) */
struct OccMaps {
    int w = 0, h = 0;
    std::vector<float> S, key; /* steepness over local range; candidate order |grad G0.75(Yb)| */
    std::vector<uint8_t> gate; /* local range >= floor and coherence >= coh */
    std::vector<float> theta; /* gradient orientation of the structure tensor, radians in [-pi/2, pi/2) */
};
void dilate_map(const uint8_t *m, int w, int h, int r, uint8_t *out);
void occluder_maps(const float *Y, int W, int H, const Params &P, OccMaps &m);
void occluder_flags(const OccMaps &m, const uint8_t *hm, const uint8_t *hx, const uint8_t *band, int band_r,
                    const Params &P, std::vector<uint8_t> &flag);
float occluder_tile_frac(const OccMaps &m, const uint8_t *band, const std::vector<uint8_t> &flag, int x0, int y0,
                         int x1, int y1, std::vector<float> &buf);

/* grain.cpp: the per-frame grain energies Nop from the block statistics: median over the blocks with
 * ok set and range <= thr. No cap: the library holds no table of any camera. Also sets b.measured (the
 * medians) and b.limit (always NaN, kept for the layout of the debug struct). */
void grain_estimate(GrainBlocks &b, float thr, int W, int H, const int box[4], float Nop[NOP_COUNT]);
extern thread_local const char *g_grain_tag; /* experiment dump: file being measured */
bool grain_all_blocks(); /* experiment: measure every block's energies, not only the flattest quarter */

typedef void (*measure_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,
                           Features &f);
typedef void (*measure_dbg_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P,
                               Workspace &ws, Features &f, DebugCapture &dc);
typedef void (*u8_to_f32_fn)(const uint8_t *src, ptrdiff_t stride, int W, int H, float *dst);
/* band: (W/2) x (H/2) half-res map, nonzero = inside the dilated mask */
typedef void (*measure_mask_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P,
                                Workspace &ws, Features &f, const uint8_t *band, MaskCapture &mc);
typedef void (*measure_mask_dbg_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P,
                                    Workspace &ws, Features &f, const uint8_t *band, MaskCapture &mc, DebugCapture &dc);

struct KernelTable {
    measure_fn measure;
    u8_to_f32_fn to_f32;
    measure_dbg_fn measure_dbg;
    measure_mask_fn measure_mask;
    measure_mask_dbg_fn measure_mask_dbg;
};

/* luma crop decoder for baseline JPEGs (jpeg_luma_core.cpp, api_jpeg_luma.cpp); negative = unsupported, use turbojpeg */
int jpeg_luma_size(const uint8_t *jpg, size_t size, int *W, int *H);
int jpeg_luma_crop(const uint8_t *jpg, size_t size, int x0, int y0, int x1, int y1, float *out);
int jpeg_luma_crop_u8(const uint8_t *jpg, size_t size, int x0, int y0, int x1, int y1, uint8_t *out, ptrdiff_t os);

/* table(): kernels_<isa>.cpp; measure_dbg: kernels_<isa>_dbg.cpp; measure_mask: kernels_<isa>_mask.cpp;
 * measure_mask_dbg: kernels_<isa>_mask_dbg.cpp */
#define SHARP_DECLARE_ISA(ns)                                                                                          \
    namespace ns {                                                                                                     \
    const KernelTable *table();                                                                                        \
    void measure_dbg(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,        \
                     Features &f, DebugCapture &dc);                                                                   \
    void measure_mask(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,       \
                      Features &f, const uint8_t *band, MaskCapture &mc);                                              \
    void measure_mask_dbg(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,   \
                          Features &f, const uint8_t *band, MaskCapture &mc, DebugCapture &dc);                        \
    }
SHARP_DECLARE_ISA(isa_scalar)
#if defined(SHARP_HAVE_X86)
SHARP_DECLARE_ISA(isa_avx2)
SHARP_DECLARE_ISA(isa_avx512)
#endif
#if defined(SHARP_HAVE_WASM128)
SHARP_DECLARE_ISA(isa_wasm128)
#endif

/* the subject finder with the Defocus Cue (src/subject_dfx.cpp; sharp_subject_dfx_rgb without the exception guard) */
int subject_dfx(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4], const uint8_t *seed,
                const sharp_defocus_cue *cue, sharp_subject *out, uint8_t *mask, int *how);

/* ------------------------------------------------------------------ shared by the measure modules
 * (formerly file-local in sharp.cpp: api_measure.cpp, model.cpp, measure.cpp, measure_mask.cpp, cr3.cpp, jpeg.cpp) */

/* the crop margin and the box limits of the measure (measure.cpp, measure_mask.cpp) */
const int MARGIN = 32, MAX_BOX = 1200, MIN_BOX = 32;

/* the ISA in use and its kernel table (api_measure.cpp) */
int current_isa();
const KernelTable *table_for(int isa);

/* the decision model and the parameters (model.cpp) */
const Params &params();
extern sharp_model g_model;
extern bool g_model_init;
extern std::mutex g_model_mutex;
void model_legacy(sharp_model *m);
void model_default(sharp_model *m);
sharp_model model();

/* texture measure, region and debug variants (measure.cpp) */
void texture_finish(const TexRaw &r, const Params &P, sharp_features *f, double *G_out = nullptr);
void classify(sharp_features *f, float iso, const sharp_model &m);
bool region(int width, int height, const int box[4], int b[4], int R[4]);
bool region_finite(const float *img, ptrdiff_t stride, const int R[4]);
struct TLS {
    Workspace ws;
    std::vector<float> Y;
};
TLS &tls();
/* tp: the constants to measure with (default: params()); only sharp_measure_tile passes another tile size */
int measure_crop_u8(const uint8_t *crop, ptrdiff_t stride, int W, int H, const int bx[4], float iso,
                    sharp_features *out, const Params *tp = nullptr);
int measure_crop_f32(int W, int H, const int bx[4], float iso, sharp_features *out);
void init_features(sharp_features *f);
int measure_crop_debug(int W, int H, const int R[4], const int bx[4], float iso, sharp_features *out, sharp_debug *d,
                       const uint8_t *band = nullptr, MaskCapture *mc = nullptr);
void debug_release(sharp_debug *d);

/* mask-aware features (measure_mask.cpp) */
int measure_mask(const uint8_t *img, int width, int height, ptrdiff_t stride, const uint8_t *mask, float iso,
                 sharp_subject_features *out, sharp_debug *dbg, const uint8_t *exclude = nullptr, int flags = 0,
                 sharp_subject_features_ex *ex = nullptr, sharp_mask_tile *tiles = nullptr, int tiles_cap = 0);

/* CR3 (cr3.cpp) */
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
int cr3_locate(FILE *fp, uint64_t *off, uint64_t *sz);
int cr3_read_jpeg(const char *path, std::vector<uint8_t> &jpg, uint64_t *off_out, uint64_t *sz_out);

#if defined(SHARP_WITH_TURBOJPEG)
/* JPEG (jpeg.cpp) */
struct TJ {
    tjhandle h = nullptr;
    std::vector<uint8_t> buf;
    ~TJ()
    {
        if (h) tj3Destroy(h);
    }
};
TJ &tj();
bool use_fast_jpeg();
int jpeg_measure(const void *jpeg, size_t size, const int box[4], float iso, sharp_features *out);
/* sharp_jpeg_decode's core: box = full-resolution region (nullptr = whole image), scale 1, 2, 4 or 8, channels 1
 * (grey) or 3 (RGB), out = ow x oh pixels at row stride `stride` bytes (> 0). Throws ic::error(IC_E_ARG) for a region
 * outside the image or an output of the wrong size; a core code otherwise. */
int jpeg_decode(const void *jpeg, size_t size, const int *box, int scale, int channels, uint8_t *out, ptrdiff_t stride,
                int ow, int oh);
#endif

} // namespace sharp
