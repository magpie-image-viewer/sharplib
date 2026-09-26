/* Internal types shared by the dispatcher and the per-ISA kernels. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include "sharp.h"

namespace sharp {

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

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
        for (int i = 0; i <= 2 * r; i++)
            k[i] = (float)(t[i] / sum);
    }
    /* sum of k^2 (1-D), and the inner product with another kernel on a common support */
    double energy() const { double e = 0; for (int i = 0; i <= 2 * r; i++) e += (double)k[i] * k[i]; return e; }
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
    /* es_n / es_c tile layout (evaluation switch SHARP_TILES="layout,tile_min,q50,cand_scale"):
     * layout 0: legacy (edge pieces up to half a tile dropped, x and y offsets equal);
     *        1: anchored (a dropped edge piece is replaced by a whole tile flush with that box edge);
     *        2: anchored, x and y offsets independent (n_off^2 grids);
     * tile_min > 0: the tile shrinks to about half the box's short side, in whole cells, not below tile_min;
     * q50: tile quantile reported as es_n50 / es_c50 (0.5, the median); cand_scale: min_cand / min_edge_px scale with tile area */
    int layout = 0, tile_min = 0, cand_scale = 0;
    float q50 = 0.5f;
    float ob_sf = 2.0f, ob_sc = 4.0f, ob_coh = 0.5f, ob_amin = 50.0f, ob_rstep = 2.1f;
    int ob_min_cand = 50, ob_min_n = 20;
    GKernel g05, g1, g2;             /* full res: hf band (G0.5 - G1), noise residual (Y - G1), fine scale (G2) */
    GKernel gt_half, gc_half, gct_half;   /* half res: steepness tensor (~1.5 full), coarse image (~4 full), coarse tensor (~3 full) */
    double dog_norm = 1.0, hp_norm = 1.0;   /* white-noise gain of the DoG and high-pass filters */
    /* noise level function of the embedded JPEG: relative noise variance by grey level (1 at the
     * mid-tones), measured on the flat blocks of R5 II ISO 6400 - 12800 frames */
    float nlf2[256];
    GKernel gs_half;                 /* half res: pre-smoothing of the binned image for the local range */
    /* es_c gate: share of the expected grain energy removed from the structure tensor's trace. 0.8
     * (not the first-order 1.0) because the noisy tensor's anisotropy term is itself inflated by the
     * grain; chosen label-free on the ISO ladder, where it zeroes the bias of es_c (README). */
    float coh_nc = 0.8f;
    /* grain cap (grain.cpp): measured grain energy <= grain_cap x the R5 II's NR-off grain at the frame's
     * ISO, for the operators in grain_cap_ops (bit NOP_i; all but the G2 gradient) */
    float grain_cap = 4.0f;
    int grain_cap_ops = 0x17;
    float hf_n_floor = 0.05f;        /* floor of the noise-subtracted band energies (hf_n, hp_n), grey levels^2 */
    /* texture measure tx (README, "Texture measure"); constants chosen on the real2 F/O series and the
     * synthetic ladder, not on the ratings */
    GKernel gh1_half;                /* half res sigma 1 (b3 = G1(Yb) - G2(Yb), ~ G2 - G4 of Y) */
    float tx_m = 0.10f;              /* margin on the grain energy (grain-level error) */
    float tx_v = 0.25f;              /* validity: coarse texture energy >= tx_v x its grain energy */
    float tx_c = 1.25f;              /* the frame's own grain estimate reads pure grain 10-25 % low (block selection) */
    float tx_smax = 2.0f;            /* grain self-check: grain scaled by clamp(E_b0 / G_b0, 1, tx_smax) */
    float tx_t0 = 0.22f, tx_slope = 4.0f;   /* p_tex = sigmoid(tx_slope ln(tx / tx_t0)) */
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
        g05.init(0.5); g1.init(1.0); g2.init(2.0);
        gt_half.init(0.75); gc_half.init(2.0); gct_half.init(1.5);
        gh1_half.init(1.0);
        /* ||a (x) a - b (x) b||^2 = (a.a)^2 + (b.b)^2 - 2 (a.b)^2 */
        double a2 = g05.energy(), b2 = g1.energy(), ab = g05.dot(g1);
        dog_norm = a2 * a2 + b2 * b2 - 2.0 * ab * ab;
        /* ||delta - a (x) a||^2 = 1 - 2 a[0]^2 + (a.a)^2 */
        double a0 = g1.k[g1.r];
        hp_norm = 1.0 - 2.0 * a0 * a0 + b2 * b2;
        if (const char *e = getenv("SHARP_TILES")) {
            float v[4] = {(float)layout, (float)tile_min, q50, (float)cand_scale};
            int i = 0;
            for (const char *s = e; *s && i < 4; i++) {
                char *end = nullptr;
                const double x = strtod(s, &end);
                if (end != s) v[i] = (float)x;
                s = end;
                while (*s && *s != ',') s++;
                if (*s == ',') s++;
            }
            layout = (int)v[0]; tile_min = (int)v[1]; q50 = v[2]; cand_scale = (int)v[3];
        }
    }
};

/* grain energy of the linear operators the noise-robust features use (see kernels_impl.inl):
 * high pass Y - G1, band pass G0.5 - G1, central-difference gradients of Y, G2 and G0.5 */
enum { NOP_HP = 0, NOP_DOG, NOP_GY, NOP_G2, NOP_G05, NOP_COUNT };

/* per-16-px-block statistics of a crop: mean local range, mean grey, and each operator's energy
 * divided by nlf2 at the block's grey (NaN where the block was not measured) */
struct GrainBlocks {
    int nb_x = 0, nb_y = 0;
    std::vector<float> range, mean, e[NOP_COUNT];
    float measured[NOP_COUNT], limit[NOP_COUNT];   /* grain_estimate: medians before the cap; the cap (NaN: none) */
};

/* ISO-free intermediate values of the texture measure, filled by the kernel and finished (with the
 * ISO's grain prior) by texture_finish() in sharp.cpp, so the ISO-dependent part is the same scalar
 * code on every path */
struct TexRaw {
    bool valid = false;
    double E2 = 0, E3 = 0, E0 = 0;   /* box mean energies of b2 (G1 - G2), b3 (half res G1 - G2 of Yb), b0 (Y - G0.5) */
    float k2 = NAN, k3 = NAN, k0 = NAN;   /* the frame's grain estimate of each band, NLF-normalised (flat blocks) */
    uint32_t hist[256];              /* rounded Yb (half res) over the box */
    uint32_t nhist = 0;
};

/* per-thread scratch buffers, grown on demand */
struct Workspace {
    GrainBlocks grain;
    TexRaw tex;
    std::vector<std::vector<float>> bufs;
    std::vector<std::vector<uint64_t>> raw;
    float *buf(int i, size_t n)
    {
        if ((int)bufs.size() <= i)
            bufs.resize((size_t)i + 1);
        if (bufs[(size_t)i].size() < n)
            bufs[(size_t)i].resize(n);
        return bufs[(size_t)i].data();
    }
    /* scratch of n trivially copyable T (uninitialised in the sense that it keeps old contents) */
    template <class T> T *tbuf(int i, size_t n)
    {
        if ((int)raw.size() <= i)
            raw.resize((size_t)i + 1);
        const size_t words = (n * sizeof(T) + 7) / 8;
        if (raw[(size_t)i].size() < words)
            raw[(size_t)i].resize(words);
        return reinterpret_cast<T *>(raw[(size_t)i].data());
    }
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
#define SHARP_DBG_MAX_GRIDS 16
struct DebugTile { int off, x0, y0, x1, y1, cand_c, cand_n; float es_c, es_n; };
struct DebugPoint { float x, y, sigma, weight, ratio, amp; int pass; };
struct DebugCapture {
    /* noise: the 16 px blocks, their high-pass sigma, mean local range and grey; used = in the flattest quarter */
    int blocks_x = 0, blocks_y = 0;
    float range_thr = NAN;
    std::vector<float> block_sigma, block_range, block_grey;
    std::vector<uint8_t> block_used;
    float nop[5] = {NAN, NAN, NAN, NAN, NAN};    /* grain energies per operator at relative variance 1 (as used) */
    float nop_measured[5] = {NAN, NAN, NAN, NAN, NAN};   /* the flat-block medians before the grain cap */
    float nop_limit[5] = {NAN, NAN, NAN, NAN, NAN};      /* the cap per operator (NaN: not capped) */
    std::vector<float> grain;                     /* (W/2) x (H/2): expected high-pass grain sigma */
    /* steepness: every tile at every grid offset; per-offset medians; per-pixel candidate / selection maps */
    int cell = 0, n_off = 0, tile = 0;             /* n_off: grids (offset pairs) averaged; tile: es_n / es_c tile px */
    int offsets[SHARP_DBG_MAX_GRIDS] = {0}, offsets_y[SHARP_DBG_MAX_GRIDS] = {0};   /* x / y offset of each grid, px */
    float es_c50_off[SHARP_DBG_MAX_GRIDS], es_n50_off[SHARP_DBG_MAX_GRIDS];
    int tiles_c_off[SHARP_DBG_MAX_GRIDS] = {0}, tiles_n_off[SHARP_DBG_MAX_GRIDS] = {0};
    std::vector<DebugTile> tiles;
    std::vector<uint8_t> edge_c, edge_n;          /* W x H: 0, 1 candidate, 1 + k selected at k offsets */
    /* outline blur: every NMS candidate point with its blur estimate */
    std::vector<DebugPoint> points;
    float ob_amin = NAN, ob_rstep = NAN;
    DebugCapture() { for (int i = 0; i < SHARP_DBG_MAX_GRIDS; i++) es_c50_off[i] = es_n50_off[i] = NAN; }
};

/* grain.cpp: the per-frame grain energies Nop from the block statistics: median over the blocks with
 * range <= thr, capped by P.grain_cap x the camera's NR-off grain at iso (iso <= 0: unknown, no cap).
 * Also sets b.measured (the medians before the cap) and b.limit (the cap, NaN where none applies). */
void grain_estimate(GrainBlocks &b, float thr, float iso, const Params &P, int W, int H, const int box[4],
                    float Nop[NOP_COUNT]);
extern thread_local const char *g_grain_tag;   /* experiment dump: file being measured */
bool grain_all_blocks();   /* experiment: measure every block's energies, not only the flattest quarter */

typedef void (*measure_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws, Features &f);
typedef void (*measure_dbg_fn)(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws,
                               Features &f, DebugCapture &dc);
typedef void (*u8_to_f32_fn)(const uint8_t *src, ptrdiff_t stride, int W, int H, float *dst);

struct KernelTable {
    measure_fn measure;
    u8_to_f32_fn to_f32;
    measure_dbg_fn measure_dbg;
};

/* luma crop decoder for baseline JPEGs (jpeg_luma.cpp); negative = unsupported, use turbojpeg */
int jpeg_luma_size(const uint8_t *jpg, size_t size, int *W, int *H);
int jpeg_luma_crop(const uint8_t *jpg, size_t size, int x0, int y0, int x1, int y1, float *out);

/* table(): kernels_<isa>.cpp; measure_dbg: kernels_<isa>_dbg.cpp */
#define SHARP_DECLARE_ISA(ns) namespace ns { const KernelTable *table(); \
    void measure_dbg(const float *Y, int W, int H, const int box[4], float iso, const Params &P, Workspace &ws, Features &f, \
                     DebugCapture &dc); }
SHARP_DECLARE_ISA(isa_scalar)
#if defined(SHARP_HAVE_X86)
SHARP_DECLARE_ISA(isa_avx2)
SHARP_DECLARE_ISA(isa_avx512)
#endif

} // namespace sharp
