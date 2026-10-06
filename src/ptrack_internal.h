/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared declarations of the Point Runner modules (ptrack_core.cpp, api_ptrack.cpp): the handle and its stages. */
#pragma once
#include "sharp.h"
#include "api_util.h"
#include "ptrack_ops.h"
#include <imgcore/pool.hpp>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace ptrack {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t)
{ return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/* one grey frame as the runner reads it (a view of the caller's image) */
struct Grey {
    const uint8_t *data = nullptr;
    ptrdiff_t stride = 0;
};

/* an NCC template: s x s grey levels as int16 with its sums (the mean-free form is never stored) */
struct Tmpl {
    std::vector<int16_t> v;
    int s = 0;
    double sum = 0, sumsq = 0;
    bool ok = false;
};

/* one carry from a start frame: the points so far (index i = frame j0 + dirn i of the run) and the state the next
 * step needs */
struct Carry {
    int kind = 0; // 0 H3, 1 M2
    int j0 = 0, dirn = 1, nmax = 0; // nmax: last index the run allows
    std::vector<double> xy; // 2 per point computed so far
    std::vector<double> hist; // H3: the moves against the pan, 2 per step
    Tmpl seed; // H3: the seed patch
    double fx = 0, fy = 0; // H3: the seed point's offset from the seed patch centre, 1/2 px
};

/* scratch of the NCC maps (one per handle; the threads write disjoint rows) */
struct Work {
    std::vector<int16_t> reg; // region, rows x rstride
    std::vector<int64_t> ii, sq; // integral images (rows + 1) x (cols + 1)
    std::vector<int32_t> raw; // raw cross-correlation, m x mstride
    std::vector<double> map0, map1; // the maps, m x m
    Tmpl t; // the update template of an H3 step
};

} // namespace ptrack

struct sharp_ptrack {
    sharp_ptrack_params P;
    int n = 0;
    double W = 0; // full width
    int g2w = 0, g2h = 0, g4w = 0, g4h = 0;
    double s2 = 0, s4 = 0; // full px per 1/2 and 1/4 grey px
    std::vector<ptrack::Grey> g2;
    std::vector<double> pan; // n x 2, pan[k]: step k - 1 -> k
    std::vector<double> A, Ai; // n x 6: affine of the step k -> k + 1 and its inverse (k + 1 -> k)
    /* KLT tracks, frame-major: the tracks alive at frame k are fid[foff[k] .. foff[k + 1]), their points fx, fy (full
     * px); each track's points from its first frame are at tx, ty[toff[t] ..), tf0 its first frame, tlen its length */
    std::vector<int32_t> foff, fid, tf0, tlen;
    std::vector<size_t> toff;
    std::vector<double> fx, fy, tx, ty;
    int ntracks = 0;
    const sharp::PtrackOps *ops = nullptr;
    std::unique_ptr<ic::Pool> pool;
    ptrack::Work wk;
    // the run in progress
    const sharp_ptrack_input *in = nullptr;
    std::map<std::tuple<int, int, long long, long long, int>, std::unique_ptr<ptrack::Carry>> memo;
    ptrack::Tmpl rtmpl; // the refine template (seed frame)
    std::vector<int32_t> corder; // per frame: candidate indices by score, best first (stable)
    std::vector<double> rxy; // per candidate: refined point
    std::vector<uint8_t> rdone;
    sharp_ptrack_times tm;

    int open_klt(const ic_image *const *g4);
    void pan_step(int k, int dirn, const double *p, double *q) const;
    int near(int k, int k1, double px, double py, double rad, std::vector<double> &d) const;
    void m2_step(int k, int dirn, const double *p, double *out, int *ntr) const;
    void h3_step(ptrack::Carry &c, int k, int dirn, const double *p, double *out);
    void maps(int s, int R, const ptrack::Tmpl *const *T, int nt, double *const *out);
    const double *carry_at(int kind, int j, const double *p, int dirn, int idx);
    void refine(int j, int ci, double *out);
    bool disagree(int a, const double *pa, int b, const double *pb);
    int run(const sharp_ptrack_input *in, double *out_xy, uint8_t *out_flags);
};
