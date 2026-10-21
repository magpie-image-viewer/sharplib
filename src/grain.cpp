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
 * No cap. Earlier builds limited each energy to 4 x the R5 Mark II's own grain at the frame's ISO (a table
 * of that body with High ISO NR off). The table fitted that body only and capped real grain of noisier
 * cameras and of settings that its ISO axis did not describe, so it is removed; a box of fine texture
 * with no flat block then reads texture as grain (see above). The G2-gradient energy is dominated by
 * residual scene structure, not grain, even on flat scenes. In debug dumps the limit is NaN.
 *
 * Environment (evaluation only): SHARP_GRAIN_DUMP=file appends every block's statistics, one line per
 * block (tools/grain/dumpload.py reads it).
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

const char *dump_file()
{
    static const char *d = [] {
        const char *s = getenv("SHARP_GRAIN_DUMP");
        return s && *s ? s : nullptr;
    }();
    return d;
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

bool grain_all_blocks() { return dump_file() != nullptr; }

void grain_estimate(GrainBlocks &b, float thr, int W, int H, const int box[4], float Nop[NOP_COUNT])
{
    const size_t nbk = b.range.size();
    std::vector<float> &v = b.scratch;
    if (v.capacity() < nbk) v.reserve(nbk);
    for (int k = 0; k < NOP_COUNT; k++) {
        v.clear();
        for (size_t i = 0; i < nbk; i++)
            if (b.ok[i] && b.range[i] <= thr && std::isfinite(b.e[k][i])) v.push_back(b.e[k][i]);
        float x = v.empty() ? NAN : std::max(median_of(v), 0.0f);
        b.measured[k] = x;
        b.limit[k] = NAN;
        Nop[k] = x;
    }
    if (const char *dump = dump_file()) {
        std::lock_guard<std::mutex> lk(g_dump_mu);
        FILE *fp = fopen(dump, "a");
        if (fp) {
            const char *tag = g_grain_tag ? g_grain_tag : "";
            for (size_t i = 0; i < nbk; i++)
                fprintf(fp, "%s,%g,%d,%d,%d,%d,%d,%d,%d,%g,%g,%g,%g,%g,%g,%g\n", tag, 0.0, W, H, box[0], box[1], box[2],
                        box[3], (int)i, b.range[i], b.mean[i], b.e[0][i], b.e[1][i], b.e[2][i], b.e[3][i], b.e[4][i]);
            fclose(fp);
        }
    }
}

} // namespace sharp
