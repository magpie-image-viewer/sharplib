/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared declarations of the KLT modules (klt_core.cpp, api_klt.cpp): the tracker state and the types of its members. */
#pragma once
#include "sharp.h"
#include "api_util.h"
#include <chrono>
#include <cstdint>
#include <vector>

namespace ic {
class Pool;
}

namespace kltcore {

constexpr int MAXW = 31;
constexpr int PC_MAX_W = 512; // phase correlation runs on a level no wider than this

using Clock = std::chrono::steady_clock;
inline float ms_since(Clock::time_point t)
{ return (float)std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Level {
    int w = 0, h = 0, pad = 0, stride = 0;
    std::vector<float> I, Gx, Gy; // (h + 2 pad) x stride, border replicated
    const float *at(const std::vector<float> &v, int x, int y) const
    { return v.data() + (size_t)(y + pad) * stride + pad + x; }
    float *at(std::vector<float> &v, int x, int y) { return v.data() + (size_t)(y + pad) * stride + pad + x; }
};

struct Pyr {
    std::vector<Level> lv;
    int n = 0;
};

struct Track {
    int f0 = 0;
    std::vector<float> x, y, res; // one entry per frame from f0 (working px)
    std::vector<float> rx, ry; // one entry per step from f0 (working px): residual against the background
    std::vector<uint8_t> inl; // per step: 1 background inlier, 0 outlier, 2 no model in that step
};

void build_pyr(Pyr &P, const uint8_t *in, ptrdiff_t stride, int W, int H, int reduce, int levels, int pad);

} // namespace kltcore

using kltcore::build_pyr;
using kltcore::Clock;
using kltcore::Level;
using kltcore::MAXW;
using kltcore::ms_since;
using kltcore::PC_MAX_W;
using kltcore::Pyr;
using kltcore::Track;

struct sharp_klt {
    sharp_klt_params P;
    int W = 0, H = 0, ww = 0, wh = 0, pad = 0, cw = 0, gnx = 0, gny = 0, pcl = 0;
    Pyr pyr[2];
    int cur = 0;
    int nframes = 0;
    std::vector<Track> tr;
    std::vector<int> live;
    std::vector<sharp_klt_step> steps;
    std::vector<sharp_klt_blob> blobs;
    std::vector<int32_t> lab; // tracks x frames after finish
    bool finished = false;
    float ms_track = 0, ms_blobs = 0;
    ic::Pool *pool = nullptr; // optional workers of the track loop (not owned; the Point Runner sets it)

    float to_in(float v) const { return (float)P.reduce * v + 0.5f * (float)(P.reduce - 1); }
    void seed_cells(int frame);
    int step(int frame, float &ms_seeds);
    void blobs_run();
};
