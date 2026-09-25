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
    float coh = 0.7f;          /* structure-tensor coherence floor for edge pixels */
    float floor = 40.0f;       /* local-range floor (grey levels) */
    int min_cand = 400;        /* candidate pixels a tile needs */
    int min_edge_px = 40;      /* top-10 % pixels a tile needs */
    float ob_sf = 2.0f, ob_sc = 4.0f, ob_coh = 0.5f, ob_amin = 50.0f, ob_rstep = 2.1f;
    int ob_min_cand = 50, ob_min_n = 20;
    GKernel g05, g1, g2;             /* full res: hf band (G0.5 - G1), noise residual (Y - G1), fine scale (G2) */
    GKernel gt_half, gc_half, gct_half;   /* half res: steepness tensor (~1.5 full), coarse image (~4 full), coarse tensor (~3 full) */
    double dog_norm = 1.0, hp_norm = 1.0;   /* white-noise gain of the DoG and high-pass filters */
    Params()
    {
        g05.init(0.5); g1.init(1.0); g2.init(2.0);
        gt_half.init(0.75); gc_half.init(2.0); gct_half.init(1.5);
        /* ||a (x) a - b (x) b||^2 = (a.a)^2 + (b.b)^2 - 2 (a.b)^2 */
        double a2 = g05.energy(), b2 = g1.energy(), ab = g05.dot(g1);
        dog_norm = a2 * a2 + b2 * b2 - 2.0 * ab * ab;
        /* ||delta - a (x) a||^2 = 1 - 2 a[0]^2 + (a.a)^2 */
        double a0 = g1.k[g1.r];
        hp_norm = 1.0 - 2.0 * a0 * a0 + b2 * b2;
    }
};

/* per-thread scratch buffers, grown on demand */
struct Workspace {
    std::vector<std::vector<float>> bufs;
    float *buf(int i, size_t n)
    {
        if ((int)bufs.size() <= i)
            bufs.resize((size_t)i + 1);
        if (bufs[(size_t)i].size() < n)
            bufs[(size_t)i].resize(n);
        return bufs[(size_t)i].data();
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

typedef void (*measure_fn)(const float *Y, int W, int H, const int box[4], const Params &P, Workspace &ws, Features &f);
typedef void (*u8_to_f32_fn)(const uint8_t *src, ptrdiff_t stride, int W, int H, float *dst);

struct KernelTable {
    measure_fn measure;
    u8_to_f32_fn to_f32;
};

namespace isa_scalar { const KernelTable *table(); }
#if defined(SHARP_HAVE_X86)
namespace isa_avx2 { const KernelTable *table(); }
namespace isa_avx512 { const KernelTable *table(); }
#endif

} // namespace sharp
