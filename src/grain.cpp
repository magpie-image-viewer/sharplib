/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Per-frame grain energies of the noise-robust features' operators (see kernels_impl.inl).
 *
 * Measurement: each operator's energy in the flattest quarter of the 16 px blocks (by mean local
 * range) that are not clipped (internal.h, CLIP_MAX_PX), NLF-normalised per block, median over those
 * blocks. When the box holds sharp fine texture
 * everywhere (woven fabric, print, plaster) there is no flat block and the measurement reads the
 * texture: on the second real ISO ladder it returned 3 - 6 grey levels at ISO 50 where the grain is
 * 0.4, and the features then subtracted real detail.
 *
 * Cap: each measured energy is limited to grain_cap x the camera's own grain at that ISO with High ISO
 * NR off (table below, NLF-normalised, R5 II embedded JPEG, Fine Detail / Sharpness 4). In-camera noise
 * reduction only lowers the grain, so NR-on frames keep their own lower measurement: the cap is an upper
 * bound, not an ISO lookup. grain_cap = 4 (twice the grain sigma) changes 28 of the 837 full-set frames
 * (8 bursts, ISO 400 - 4000, textured boxes). The G2-gradient energy is not capped: its flat-block value
 * is dominated by residual scene structure, not grain, even on flat scenes, so no clean prior exists
 * for it. Unknown ISO (iso <= 0) or grain_cap 0: no cap.
 *
 * Environment (evaluation only): SHARP_GRAIN_CAP=k[,mask] overrides the cap factor and the operators it
 * applies to (bit i = NOP_i); SHARP_GRAIN_DUMP=file appends every block's statistics, one line per block
 * (tools/grain/dumpload.py reads it).
 */
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace sharp {

thread_local const char *g_grain_tag = nullptr;

namespace {

/* R5 II grain energy (grey levels^2 at the mid-tones) per operator and ISO, NR off: median over the flat
 * series of both real ISO ladders (tools/grain/build_prior.py), running maximum over ISO. */
const int PRIOR_N = 11;
const float PRIOR_ISO[PRIOR_N] = {50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200};
const float PRIOR_E[NOP_COUNT][PRIOR_N] = {
    /* HP  */ {0.18309f, 0.18309f, 0.32235f, 1.1839f, 1.2302f, 1.9984f, 3.36f, 7.8879f, 13.087f, 16.843f, 44.154f},
    /* DOG */
    {0.073535f, 0.073535f, 0.13273f, 0.48563f, 0.52502f, 0.87617f, 1.4551f, 3.4333f, 5.5345f, 7.3704f, 18.59f},
    /* GY  */ {0.43458f, 0.43458f, 0.83081f, 2.8114f, 3.2042f, 5.1365f, 8.3272f, 18.637f, 29.669f, 41.361f, 102.77f},
    /* G2  */
    {0.043772f, 0.043772f, 0.044027f, 0.080239f, 0.091403f, 0.12465f, 0.18042f, 0.2999f, 0.50107f, 0.99099f, 2.4874f},
    /* G05 */ {0.31495f, 0.31495f, 0.552f, 1.8387f, 2.0747f, 3.3369f, 5.2104f, 11.373f, 18.077f, 25.87f, 63.036f},
};

struct Env {
    bool cap_set = false;
    float cap = 0.0f;
    int mask = -1;
    const char *dump = nullptr;
};

const Env &env()
{
    static const Env e = [] {
        Env e;
        const char *s = getenv("SHARP_GRAIN_CAP");
        if (s && *s) {
            double k = 0.0;
            int m = -1;
            const int n = sscanf(s, "%lf,%d", &k, &m);
            if (n >= 1) {
                e.cap_set = true;
                e.cap = (float)k;
                e.mask = n >= 2 ? m : -1;
            }
        }
        e.dump = getenv("SHARP_GRAIN_DUMP");
        if (e.dump && !*e.dump) e.dump = nullptr;
        return e;
    }();
    return e;
}

/* prior energy of operator k at iso: log-log interpolation, clamped to the table's ends */
float prior_at(int k, float iso)
{
    if (iso <= PRIOR_ISO[0]) return PRIOR_E[k][0];
    if (iso >= PRIOR_ISO[PRIOR_N - 1]) return PRIOR_E[k][PRIOR_N - 1];
    int j = 1;
    while (PRIOR_ISO[j] < iso) j++;
    const double t = std::log((double)iso / PRIOR_ISO[j - 1]) / std::log((double)PRIOR_ISO[j] / PRIOR_ISO[j - 1]);
    return (float)std::exp((1.0 - t) * std::log((double)PRIOR_E[k][j - 1]) + t * std::log((double)PRIOR_E[k][j]));
}

float median_of(std::vector<float> &v)
{
    std::sort(v.begin(), v.end());
    const double pos = 0.5 * (double)(v.size() - 1);
    const size_t lo = (size_t)pos;
    const double f = pos - (double)lo;
    if (lo + 1 >= v.size()) return v[lo];
    return (float)((1.0 - f) * v[lo] + f * v[lo + 1]);
}

std::mutex g_dump_mu;

} // namespace

bool grain_all_blocks() { return env().dump != nullptr; }

void grain_estimate(GrainBlocks &b, float thr, float iso, const Params &P, int W, int H, const int box[4],
                    float Nop[NOP_COUNT])
{
    const Env &e = env();
    const float cap = e.cap_set ? e.cap : P.grain_cap;
    const int mask = e.cap_set && e.mask >= 0 ? e.mask : P.grain_cap_ops;
    const size_t nbk = b.range.size();
    std::vector<float> v;
    v.reserve(nbk);
    for (int k = 0; k < NOP_COUNT; k++) {
        v.clear();
        for (size_t i = 0; i < nbk; i++)
            if (b.ok[i] && b.range[i] <= thr && std::isfinite(b.e[k][i])) v.push_back(b.e[k][i]);
        float x = v.empty() ? NAN : std::max(median_of(v), 0.0f);
        b.measured[k] = x;
        b.limit[k] = NAN;
        if (cap > 0.0f && iso > 0.0f && (mask >> k & 1) && std::isfinite(x)) {
            b.limit[k] = cap * prior_at(k, iso);
            x = std::min(x, b.limit[k]);
        }
        Nop[k] = x;
    }
    if (e.dump) {
        std::lock_guard<std::mutex> lk(g_dump_mu);
        FILE *fp = fopen(e.dump, "a");
        if (fp) {
            const char *tag = g_grain_tag ? g_grain_tag : "";
            for (size_t i = 0; i < nbk; i++)
                fprintf(fp, "%s,%g,%d,%d,%d,%d,%d,%d,%d,%g,%g,%g,%g,%g,%g,%g\n", tag, iso, W, H, box[0], box[1], box[2],
                        box[3], (int)i, b.range[i], b.mean[i], b.e[0][i], b.e[1][i], b.e[2][i], b.e[3][i], b.e[4][i]);
            fclose(fp);
        }
    }
}

} // namespace sharp
