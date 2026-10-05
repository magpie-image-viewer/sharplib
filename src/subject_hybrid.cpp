/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Hybrid mask of the seeded and hybrid subject calls. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "subject_internal.h"
#include <algorithm>

namespace sharp {

/* hybrid mask on the region grid: M = (seed AND M) plus the pixels of M inside the seed's bounding box and
 * within `near` x its long side of the seed that are 8-connected to (seed AND M) (thin parts a detector
 * trimmed). With a camera mask (the AF-box finder's mask on the same grid; subject_run passes it only when
 * the camera rule applies), the 8-connected parts of (seed AND M AND NOT camera) whose largest inner distance
 * is at most `thin` x that of (seed AND M) are removed first: a blade or leaf strip across the subject that
 * the camera finder cut off. A thicker part is a subject part the camera finder missed (a pale belly under a
 * dark back) and stays. Removed pixels are not added back as thin parts either. */
void hybrid_mask(const uint8_t *seed, const uint8_t *cam, float thin, int width, int height, float near,
                 std::vector<uint8_t> &M)
{
    const size_t n = (size_t)width * height;
    int sx0 = width, sy0 = height, sx1 = 0, sy1 = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if (seed[(size_t)y * width + x]) {
                sx0 = std::min(sx0, x);
                sy0 = std::min(sy0, y);
                sx1 = std::max(sx1, x + 1);
                sy1 = std::max(sy1, y + 1);
            }
    if (sx1 <= sx0) {
        std::fill(M.begin(), M.end(), 0);
        return;
    }
    std::vector<uint8_t> drop; /* pixels that may not be in the result */
    if (cam) {
        /* on the seed's bounding box (seed AND M lies inside it; outside counts as 0) */
        const int bw = sx1 - sx0, bh = sy1 - sy0;
        const size_t bn = (size_t)bw * bh;
        std::vector<uint8_t> r(bn), sm(bn);
        size_t nr = 0;
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                const size_t i = (size_t)(y + sy0) * width + x + sx0;
                const size_t j = (size_t)y * bw + x;
                sm[j] = seed[i] && M[i];
                r[j] = sm[j] && !cam[i];
                nr += r[j];
            }
        if (nr > 0) {
            std::vector<int> ds, dr;
            std::vector<uint8_t> seen(bn, 0);
            std::vector<size_t> stk, part;
            chamfer(sm.data(), bw, bh, true, ds);
            chamfer(r.data(), bw, bh, true, dr);
            int smax = 0;
            for (size_t j = 0; j < bn; j++) smax = std::max(smax, ds[j]);
            const float lim = thin * (float)smax;
            drop.assign(n, 0);
            for (size_t s0 = 0; s0 < bn; s0++) {
                if (!r[s0] || seen[s0]) continue;
                int dmax = 0;
                part.clear();
                seen[s0] = 1;
                stk.push_back(s0);
                while (!stk.empty()) {
                    const size_t q = stk.back();
                    stk.pop_back();
                    part.push_back(q);
                    dmax = std::max(dmax, dr[q]);
                    const int qx = (int)(q % (size_t)bw), qy = (int)(q / (size_t)bw);
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = qx + dx, yy = qy + dy;
                            if (xx < 0 || yy < 0 || xx >= bw || yy >= bh) continue;
                            const size_t q2 = (size_t)yy * bw + xx;
                            if (r[q2] && !seen[q2]) {
                                seen[q2] = 1;
                                stk.push_back(q2);
                            }
                        }
                }
                if ((float)dmax <= lim)
                    for (size_t q : part) drop[(q / (size_t)bw + sy0) * (size_t)width + q % (size_t)bw + sx0] = 1;
            }
        }
    }
    const int rad = std::max(2, (int)std::lround(near * std::max(sx1 - sx0, sy1 - sy0)));
    std::vector<uint8_t> notseed(n);
    for (size_t i = 0; i < n; i++) notseed[i] = seed[i] == 0;
    std::vector<int> d;
    chamfer(notseed.data(), width, height, false, d); /* distance (x3) to the seed */
    std::vector<uint8_t> src(n), pass(n);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            const size_t i = (size_t)y * width + x;
            const bool ok = M[i] && (drop.empty() || !drop[i]);
            src[i] = ok && seed[i];
            pass[i] = ok && x >= sx0 && x < sx1 && y >= sy0 && y < sy1 && d[i] <= 3 * rad;
        }
    std::vector<int> gd;
    geo_steps(src, pass, width, height, gd);
    for (size_t i = 0; i < n; i++) M[i] = (uint8_t)(src[i] || (pass[i] && gd[i] >= 0));
}

} // namespace sharp
