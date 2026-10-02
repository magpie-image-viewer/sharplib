/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Point Trails and Motion Blobs: a multi-frame KLT point tracker with a background fit per step and a grouping
 * of the points that move against the background (sharp_klt_*).
 *
 * The caller pushes the grey frames of a burst one by one. Per frame:
 *   - the frame is reduced by `reduce` (box mean) and made into a pyramid of `levels` levels (2 x 2 mean), each
 *     level with a replicated border and Scharr gradient images;
 *   - Shi-Tomasi corners (minimum eigenvalue of the structure tensor summed over 5 x 5 px) are taken one per
 *     bucket of `cell` px, in the buckets no live track occupies, so the points cover the frame and not only the
 *     high-texture spots;
 *   - every live track is followed to the new frame by inverse compositional Lucas-Kanade on the pyramid (a
 *     window of `win` px, the window mean removed so a change of exposure does not bias it), then checked by
 *     tracking the new position back (forward-backward error) and by the window residual.
 * Big pans: a plain pyramid reaches about win/2 x 2^(levels-1) px, far less than the shift of a fast pan (about
 * 1100 full-size px between frames of a burst). This is our own design: every step is seeded with the global
 * shift hypotheses, the strongest phase-correlation peaks of the pair (the same helper Block Vectors uses) and the
 * zero shift (a subject the photographer holds still while the background moves). A point is tried from each
 * seed, either in order until one passes (default) or from all of them keeping the lowest residual (try_all).
 *
 * Background: a RANSAC affine fit of the points tracked in the step (samples of three points, an inlier lies
 * within tau0 + tau_rel x the median displacement of the fit, three least-squares refits on the inliers). The
 * residual of a point is its displacement minus the model's.
 *
 * Blobs (sharp_klt_finish): the residual of a point at frame f is its mean over the steps f - hwin .. f + hwin - 1
 * (the burst is processed offline, so the window looks forward too). A point is moving when it is outside the
 * inlier distance in `outfrac` of those steps and its mean residual is at least vmin; points within `edge` of a
 * frame edge (content entering the frame) are left out. Moving points join when they are close and their
 * residual velocities agree (single-link components); a component with `min_pts` points and a box smaller than
 * `max_area` of the frame is a blob. A subject held still by the pan has the residual minus the background
 * motion and comes out as a blob like any other. Ids follow the blobs from frame to frame: by the tracks two
 * blobs share, else by the overlap of the earlier box moved by its own velocity; an id may skip `gap` frames.
 *
 * Scalar single-thread C++17 at the baseline ISA, deterministic: no thread or random state outside the handle. */
#include "motion_pc.h"
#include "sharp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <vector>

namespace {

constexpr int MAXW = 31;
constexpr float LK_MIN = 1.0f; // least minimum eigenvalue per window px of a Lucas-Kanade step (grey^2 per px^2)
constexpr float LK_EPS = 0.03f; // an iteration that moves less than this (level px) has converged
constexpr int LK_ITERS = 10;
constexpr int PC_MAX_W = 512; // phase correlation runs on a level no wider than this
constexpr int BACK_LEVELS = 2; // the backward track starts at level 1 (it begins near the answer)

using Clock = std::chrono::steady_clock;
static float ms_since(Clock::time_point t)
{ return (float)std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

/* ---- pyramid ------------------------------------------------------------------------------------------ */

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

void pad_fill(Level &L, std::vector<float> &v)
{
    for (int y = 0; y < L.h; y++) {
        float *r = L.at(v, 0, y);
        for (int i = 1; i <= L.pad; i++) {
            r[-i] = r[0];
            r[L.w - 1 + i] = r[L.w - 1];
        }
    }
    const float *top = L.at(v, -L.pad, 0), *bot = L.at(v, -L.pad, L.h - 1);
    for (int i = 1; i <= L.pad; i++) {
        std::memcpy(L.at(v, -L.pad, -i), top, sizeof(float) * L.stride);
        std::memcpy(L.at(v, -L.pad, L.h - 1 + i), bot, sizeof(float) * L.stride);
    }
}

void make_level(Level &L, int w, int h, int pad)
{
    L.w = w;
    L.h = h;
    L.pad = pad;
    L.stride = w + 2 * pad;
    const size_t n = (size_t)L.stride * (h + 2 * pad);
    L.I.assign(n, 0.f);
    L.Gx.assign(n, 0.f);
    L.Gy.assign(n, 0.f);
}

/* Scharr gradient (slope units: grey levels per px) of the interior from the padded image */
void gradients(Level &L)
{
    for (int y = 0; y < L.h; y++) {
        const float *a = L.at(L.I, 0, y - 1), *b = L.at(L.I, 0, y), *c = L.at(L.I, 0, y + 1);
        float *gx = L.at(L.Gx, 0, y), *gy = L.at(L.Gy, 0, y);
        for (int x = 0; x < L.w; x++) {
            gx[x] = (3.f * (a[x + 1] - a[x - 1]) + 10.f * (b[x + 1] - b[x - 1]) + 3.f * (c[x + 1] - c[x - 1])) *
                    (1.f / 32.f);
            gy[x] = (3.f * (c[x - 1] - a[x - 1]) + 10.f * (c[x] - a[x]) + 3.f * (c[x + 1] - a[x + 1])) * (1.f / 32.f);
        }
    }
    pad_fill(L, L.Gx);
    pad_fill(L, L.Gy);
}

void build_pyr(Pyr &P, const uint8_t *in, ptrdiff_t stride, int W, int H, int reduce, int levels, int pad)
{
    P.lv.resize(levels);
    int w = W / reduce, h = H / reduce;
    make_level(P.lv[0], w, h, pad);
    {
        Level &L = P.lv[0];
        const float k = 1.f / (float)(reduce * reduce);
        for (int y = 0; y < h; y++) {
            float *d = L.at(L.I, 0, y);
            for (int x = 0; x < w; x++) {
                int s = 0;
                for (int j = 0; j < reduce; j++) {
                    const uint8_t *r = in + (ptrdiff_t)(y * reduce + j) * stride + x * reduce;
                    for (int i = 0; i < reduce; i++) s += r[i];
                }
                d[x] = (float)s * k;
            }
        }
        pad_fill(L, L.I);
        gradients(L);
    }
    P.n = 1;
    for (int l = 1; l < levels; l++) {
        const Level &p = P.lv[l - 1];
        w = p.w / 2;
        h = p.h / 2;
        if (w < 2 * pad || h < 2 * pad) break;
        Level &L = P.lv[l];
        make_level(L, w, h, pad);
        for (int y = 0; y < h; y++) {
            const float *r0 = p.at(p.I, 0, 2 * y), *r1 = p.at(p.I, 0, 2 * y + 1);
            float *d = L.at(L.I, 0, y);
            for (int x = 0; x < w; x++) d[x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
        }
        pad_fill(L, L.I);
        gradients(L);
        P.n = l + 1;
    }
}

/* ---- Lucas-Kanade --------------------------------------------------------------------------------------- */

/* one level: the template window of A at the integer centre (cx, cy) against B at (cx + ux, cy + uy); inverse
 * compositional, the window means removed (a free offset in the model). ux, uy are refined in place. rms receives
 * the root mean square of the mean-free difference at the last sample. Returns false when the window leaves the
 * padded level, the template has no texture or the step diverges. */
bool lk_level(const Level &A, const Level &B, int cx, int cy, float &ux, float &uy, int win, int iters, float *rms)
{
    const int half = win / 2, n = win * win;
    if (cx - half < -A.pad || cx + half >= A.w + A.pad || cy - half < -A.pad || cy + half >= A.h + A.pad) return false;
    float T[MAXW * MAXW], GX[MAXW * MAXW], GY[MAXW * MAXW];
    float sgx = 0, sgy = 0, sxx = 0, sxy = 0, syy = 0;
    for (int j = 0; j < win; j++) {
        const float *t = A.at(A.I, cx - half, cy - half + j), *gx = A.at(A.Gx, cx - half, cy - half + j),
                    *gy = A.at(A.Gy, cx - half, cy - half + j);
        for (int i = 0; i < win; i++) {
            const int k = j * win + i;
            T[k] = t[i];
            GX[k] = gx[i];
            GY[k] = gy[i];
            sgx += gx[i];
            sgy += gy[i];
            sxx += gx[i] * gx[i];
            sxy += gx[i] * gy[i];
            syy += gy[i] * gy[i];
        }
    }
    const float fn = (float)n;
    const float hxx = sxx - sgx * sgx / fn, hxy = sxy - sgx * sgy / fn, hyy = syy - sgy * sgy / fn;
    const float det = hxx * hyy - hxy * hxy, tr = hxx + hyy;
    const float lmin = 0.5f * tr - std::sqrt(std::max(0.f, 0.25f * tr * tr - det));
    if (!(lmin / fn >= LK_MIN) || !(det > 0.f)) return false;
    const float idet = 1.f / det;
    float last = 0.f;
    for (int it = 0; it < iters; it++) {
        const float xs = (float)cx + ux - (float)half, ys = (float)cy + uy - (float)half;
        if (!(std::fabs(xs) < 1e6f) || !(std::fabs(ys) < 1e6f)) return false;
        const float fx0 = std::floor(xs), fy0 = std::floor(ys);
        const int x0 = (int)fx0, y0 = (int)fy0;
        if (x0 < -B.pad || x0 + win > B.w + B.pad - 1 || y0 < -B.pad || y0 + win > B.h + B.pad - 1) return false;
        const float wx = xs - fx0, wy = ys - fy0;
        const float w00 = (1.f - wx) * (1.f - wy), w01 = wx * (1.f - wy), w10 = (1.f - wx) * wy, w11 = wx * wy;
        float se = 0, see = 0, sbx = 0, sby = 0;
        for (int j = 0; j < win; j++) {
            const float *p0 = B.at(B.I, x0, y0 + j), *p1 = B.at(B.I, x0, y0 + j + 1);
            float e[MAXW];
            for (int i = 0; i < win; i++)
                e[i] = T[j * win + i] - (w00 * p0[i] + w01 * p0[i + 1] + w10 * p1[i] + w11 * p1[i + 1]);
            for (int i = 0; i < win; i++) {
                const int k = j * win + i;
                se += e[i];
                see += e[i] * e[i];
                sbx += GX[k] * e[i];
                sby += GY[k] * e[i];
            }
        }
        last = std::sqrt(std::max(0.f, see / fn - (se / fn) * (se / fn)));
        const float bx = sbx - sgx * se / fn, by = sby - sgy * se / fn;
        float dx = (hyy * bx - hxy * by) * idet, dy = (hxx * by - hxy * bx) * idet;
        const float lim = 0.75f * (float)win, m = std::sqrt(dx * dx + dy * dy);
        if (!(m == m)) return false;
        if (m > lim) {
            dx *= lim / m;
            dy *= lim / m;
        }
        ux += dx;
        uy += dy;
        if (dx * dx + dy * dy < LK_EPS * LK_EPS) break;
    }
    if (rms) *rms = last;
    return true;
}

/* the point (px, py) of frame A (working px) followed into frame B: pyramid levels top .. 0, started from the
 * seed shift (sx, sy). Returns false when it fails; q receives the new position, rms the residual of level 0 */
bool track_pyr(const Pyr &A, const Pyr &B, float px, float py, float sx, float sy, int top, int win, float &qx,
               float &qy, float &rms)
{
    float ux = 0, uy = 0;
    int pcx = 0, pcy = 0;
    for (int l = top; l >= 0; l--) {
        const float s = 1.f / (float)(1 << l);
        const float plx = px * s, ply = py * s;
        const int cx = (int)std::lround(plx), cy = (int)std::lround(ply);
        if (l == top) {
            ux = plx + sx * s - (float)cx;
            uy = ply + sy * s - (float)cy;
        } else {
            ux = 2.f * ((float)pcx + ux) - (float)cx;
            uy = 2.f * ((float)pcy + uy) - (float)cy;
        }
        if (!lk_level(A.lv[l], B.lv[l], cx, cy, ux, uy, win, LK_ITERS, l == 0 ? &rms : nullptr)) return false;
        pcx = cx;
        pcy = cy;
    }
    qx = (float)pcx + ux;
    qy = (float)pcy + uy;
    return true;
}

/* ---- background fit -------------------------------------------------------------------------------------- */

struct Aff {
    double a = 1, b = 0, tx = 0, c = 0, d = 1, ty = 0;
    void apply(double x, double y, double &ox, double &oy) const
    {
        ox = a * x + b * y + tx;
        oy = c * x + d * y + ty;
    }
};

bool solve3(double M[3][3], double r1[3], double r2[3], double o1[3], double o2[3])
{
    const double det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) -
                       M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
                       M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
    if (!(std::fabs(det) > 1e-9)) return false;
    auto cramer = [&](const double *r, double *o) {
        for (int c = 0; c < 3; c++) {
            double A[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) A[i][j] = (j == c) ? r[i] : M[i][j];
            o[c] =
                (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                 A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) /
                det;
        }
    };
    cramer(r1, o1);
    cramer(r2, o2);
    return true;
}

/* affine least squares from the points idx (coordinates relative to (ox, oy) for conditioning) */
bool fit_aff(const std::vector<float> &px, const std::vector<float> &py, const std::vector<float> &qx,
             const std::vector<float> &qy, const std::vector<int> &idx, double ox, double oy, Aff &m)
{
    double M[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}, r1[3] = {0, 0, 0}, r2[3] = {0, 0, 0};
    for (int i : idx) {
        const double x = px[i] - ox, y = py[i] - oy, u = qx[i] - ox, v = qy[i] - oy, f[3] = {x, y, 1.0};
        for (int a = 0; a < 3; a++) {
            for (int b = 0; b < 3; b++) M[a][b] += f[a] * f[b];
            r1[a] += f[a] * u;
            r2[a] += f[a] * v;
        }
    }
    double o1[3], o2[3];
    if (!solve3(M, r1, r2, o1, o2)) return false;
    // x' - ox = o1 . (x - ox, y - oy, 1)  ->  x' = o1[0] x + o1[1] y + (o1[2] + ox - o1[0] ox - o1[1] oy)
    m.a = o1[0];
    m.b = o1[1];
    m.tx = o1[2] + ox - o1[0] * ox - o1[1] * oy;
    m.c = o2[0];
    m.d = o2[1];
    m.ty = o2[2] + oy - o2[0] * ox - o2[1] * oy;
    return true;
}

bool aff_sane(const Aff &m)
{
    const double det = m.a * m.d - m.b * m.c;
    return det > 0.6 && det < 1.6 && std::fabs(m.a - 1) < 0.4 && std::fabs(m.d - 1) < 0.4 && std::fabs(m.b) < 0.4 &&
           std::fabs(m.c) < 0.4;
}

/* ---- the tracker --------------------------------------------------------------------------------------- */

struct Track {
    int f0 = 0;
    std::vector<float> x, y, res; // one entry per frame from f0 (working px)
    std::vector<float> rx, ry; // one entry per step from f0 (working px): residual against the background
    std::vector<uint8_t> inl; // per step: 1 background inlier, 0 outlier, 2 no model in that step
};

struct Cand { // a moving point of one frame
    int t;
    float x, y, vx, vy; // working px
    int comp;
};

struct Pool { // a blob of an earlier frame, for the id matching
    int id, last, age;
    std::vector<int> tracks;
    float x0, y0, x1, y1, ax, ay;
};

} // namespace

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

    float to_in(float v) const { return (float)P.reduce * v + 0.5f * (float)(P.reduce - 1); }
    void seed_cells(int frame);
    int step(int frame, float &ms_seeds);
    void blobs_run();
};

namespace {

/* the largest size <= n of the form 2^a 3^b 5^c 7^d (a quick size for the FFT) */
int good_size(int n)
{
    for (int m = n; m > 1; m--) {
        int r = m;
        for (int p : {2, 3, 5, 7})
            while (r % p == 0) r /= p;
        if (r == 1) return m;
    }
    return 1;
}

} // namespace

/* the best corner of every bucket that has no live track near it */
void sharp_klt::seed_cells(int frame)
{
    const Level &L0 = pyr[cur].lv[0];
    std::vector<std::vector<int>> occ((size_t)gnx * gny);
    for (int t : live) {
        const Track &k = tr[t];
        const int cx = std::min(gnx - 1, std::max(0, (int)(k.x.back() / (float)cw))),
                  cy = std::min(gny - 1, std::max(0, (int)(k.y.back() / (float)cw)));
        occ[(size_t)cy * gnx + cx].push_back(t);
    }
    const int border = P.win / 2 + 2;
    const int r = 2;
    std::vector<float> axx, axy, ayy;
    for (int cy = 0; cy < gny; cy++)
        for (int cx = 0; cx < gnx; cx++) {
            const int x0 = std::max(cx * cw, border), x1 = std::min((cx + 1) * cw, L0.w - border);
            const int y0 = std::max(cy * cw, border), y1 = std::min((cy + 1) * cw, L0.h - border);
            if (x1 - x0 < 3 || y1 - y0 < 3) continue;
            const int rw = x1 - x0 + 2 * r, rh = y1 - y0 + 2 * r;
            axx.resize((size_t)rw * rh);
            axy.resize((size_t)rw * rh);
            ayy.resize((size_t)rw * rh);
            for (int j = 0; j < rh; j++) {
                const float *gx = L0.at(L0.Gx, x0 - r, y0 - r + j), *gy = L0.at(L0.Gy, x0 - r, y0 - r + j);
                for (int i = 0; i < rw; i++) {
                    axx[(size_t)j * rw + i] = gx[i] * gx[i];
                    axy[(size_t)j * rw + i] = gx[i] * gy[i];
                    ayy[(size_t)j * rw + i] = gy[i] * gy[i];
                }
            }
            float best = -1.f;
            int bx = 0, by = 0;
            for (int y = y0; y < y1; y += 2)
                for (int x = x0; x < x1; x += 2) {
                    float a = 0, b = 0, c = 0;
                    for (int j = -r; j <= r; j++) {
                        const size_t o = (size_t)(y - y0 + r + j) * rw + (x - x0 + r);
                        for (int i = -r; i <= r; i++) {
                            a += axx[o + i];
                            b += axy[o + i];
                            c += ayy[o + i];
                        }
                    }
                    const float k = 1.f / (float)((2 * r + 1) * (2 * r + 1));
                    a *= k;
                    b *= k;
                    c *= k;
                    const float lam = 0.5f * (a + c - std::sqrt((a - c) * (a - c) + 4.f * b * b));
                    if (lam > best) {
                        best = lam;
                        bx = x;
                        by = y;
                    }
                }
            if (!(best >= P.min_eig)) continue;
            // not on top of a track of a neighbouring bucket
            bool clash = false;
            const float md = 0.4f * (float)cw;
            for (int ny = std::max(0, cy - 1); ny <= std::min(gny - 1, cy + 1) && !clash; ny++)
                for (int nx = std::max(0, cx - 1); nx <= std::min(gnx - 1, cx + 1); nx++) {
                    for (int t : occ[(size_t)ny * gnx + nx]) {
                        const float dx = tr[t].x.back() - (float)bx, dy = tr[t].y.back() - (float)by;
                        if (dx * dx + dy * dy < md * md) {
                            clash = true;
                            break;
                        }
                    }
                    if (clash) break;
                }
            if (clash) continue;
            Track k;
            k.f0 = frame;
            k.x.push_back((float)bx);
            k.y.push_back((float)by);
            k.res.push_back(0.f);
            tr.push_back(std::move(k));
            live.push_back((int)tr.size() - 1);
            occ[(size_t)cy * gnx + cx].push_back((int)tr.size() - 1);
        }
}

/* the step from the previous frame (pyr[cur ^ 1]) to the new one (pyr[cur]), `frame` the new frame's index */
int sharp_klt::step(int frame, float &ms_seeds)
{
    const Pyr &A = pyr[cur ^ 1], &B = pyr[cur];
    const int L = A.n, win = P.win;
    const auto t0 = Clock::now();
    // seeds: phase-correlation peaks of the pair (on a level no wider than PC_MAX_W), then the zero shift
    std::vector<std::pair<float, float>> seeds;
    sharp_klt_step &st = steps[(size_t)frame - 1];
    const int scale_pc = 1 << pcl;
    if (P.seeds > 0) {
        const Level &a = A.lv[pcl], &b = B.lv[pcl];
        const int gw = good_size(a.w), gh = good_size(a.h);
        std::vector<float> va((size_t)gw * gh), vb((size_t)gw * gh);
        for (int y = 0; y < gh; y++) {
            std::memcpy(&va[(size_t)y * gw], a.at(a.I, 0, y), sizeof(float) * gw);
            std::memcpy(&vb[(size_t)y * gw], b.at(b.I, 0, y), sizeof(float) * gw);
        }
        const std::vector<sharp_motion::Peak> pk = sharp_motion::pc_peaks(va, vb, gw, gh, P.seeds);
        const float tol = (float)scale_pc + 0.5f;
        auto add = [&](float sx, float sy) {
            for (const auto &s : seeds)
                if (std::fabs(s.first - sx) <= tol && std::fabs(s.second - sy) <= tol) return;
            seeds.push_back({sx, sy});
        };
        if (!pk.empty()) add((float)pk[0].dx * scale_pc, (float)pk[0].dy * scale_pc);
        add(0.f, 0.f);
        for (size_t i = 1; i < pk.size(); i++) add((float)pk[i].dx * scale_pc, (float)pk[i].dy * scale_pc);
    } else seeds.push_back({0.f, 0.f});
    if ((int)seeds.size() > SHARP_KLT_MAX_SEEDS) seeds.resize(SHARP_KLT_MAX_SEEDS);
    st.nseed = (int)seeds.size();
    for (int i = 0; i < SHARP_KLT_MAX_SEEDS; i++) {
        st.seed_x[i] = i < st.nseed ? to_in(seeds[i].first) - to_in(0.f) : 0.f;
        st.seed_y[i] = i < st.nseed ? to_in(seeds[i].second) - to_in(0.f) : 0.f;
    }
    ms_seeds = ms_since(t0);

    // tracking
    struct Ok {
        int t;
        float px, py, qx, qy, rms;
    };
    std::vector<Ok> good;
    good.reserve(live.size());
    const int bl = std::min(BACK_LEVELS, L) - 1;
    const Level &B0 = B.lv[0];
    const float lim = (float)(win / 2 + 1);
    auto inside = [&](float x, float y) {
        return x >= lim && y >= lim && x <= (float)B0.w - 1.f - lim && y <= (float)B0.h - 1.f - lim;
    };
    for (int t : live) {
        const Track &k = tr[t];
        const float px = k.x.back(), py = k.y.back();
        bool have = false;
        Ok best{t, px, py, 0, 0, 1e30f};
        for (size_t si = 0; si < seeds.size(); si++) {
            float qx, qy, rms = 0;
            if (!track_pyr(A, B, px, py, seeds[si].first, seeds[si].second, L - 1, win, qx, qy, rms)) continue;
            if (!(rms <= P.res_max) || !inside(qx, qy)) continue;
            if (!P.try_all) {
                float bx, by, r2;
                if (!track_pyr(B, A, qx, qy, px - qx, py - qy, bl, win, bx, by, r2)) continue;
                if (std::hypot(bx - px, by - py) > P.fb_max) continue;
                best = Ok{t, px, py, qx, qy, rms};
                have = true;
                break;
            }
            if (rms < best.rms) {
                best = Ok{t, px, py, qx, qy, rms};
                have = true;
            }
        }
        if (have && P.try_all) {
            float bx, by, r2;
            have = track_pyr(B, A, best.qx, best.qy, px - best.qx, py - best.qy, bl, win, bx, by, r2) &&
                   std::hypot(bx - px, by - py) <= P.fb_max;
        }
        if (have) good.push_back(best);
    }

    // background: RANSAC affine over the tracked points
    const int n = (int)good.size();
    std::vector<float> px(n), py(n), qx(n), qy(n);
    for (int i = 0; i < n; i++) {
        px[i] = good[i].px;
        py[i] = good[i].py;
        qx[i] = good[i].qx;
        qy[i] = good[i].qy;
    }
    Aff m;
    bool ok = false;
    float tau = P.tau0;
    std::vector<uint8_t> inl(n, 0);
    st.npts = n;
    if (n >= 8) {
        std::vector<float> dm(n);
        for (int i = 0; i < n; i++) dm[i] = std::hypot(qx[i] - px[i], qy[i] - py[i]);
        std::nth_element(dm.begin(), dm.begin() + n / 2, dm.end());
        tau = P.tau0 + P.tau_rel * dm[n / 2];
        const double ox = 0.5 * (double)B0.w, oy = 0.5 * (double)B0.h;
        uint32_t rng = 2463534242u + 7919u * (uint32_t)frame;
        auto rnd = [&]() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return rng;
        };
        int bestn = -1;
        Aff bm;
        const double min_area = 4.0 * (double)cw * (double)cw;
        for (int it = 0; it < P.ransac; it++) {
            int s[3] = {(int)(rnd() % (uint32_t)n), (int)(rnd() % (uint32_t)n), (int)(rnd() % (uint32_t)n)};
            if (s[0] == s[1] || s[0] == s[2] || s[1] == s[2]) continue;
            const double cr = (double)(px[s[1]] - px[s[0]]) * (py[s[2]] - py[s[0]]) -
                              (double)(px[s[2]] - px[s[0]]) * (py[s[1]] - py[s[0]]);
            if (std::fabs(cr) < min_area) continue;
            Aff c;
            if (!fit_aff(px, py, qx, qy, std::vector<int>(s, s + 3), ox, oy, c) || !aff_sane(c)) continue;
            int cnt = 0;
            for (int i = 0; i < n; i++) {
                double ex, ey;
                c.apply(px[i], py[i], ex, ey);
                cnt += std::hypot(qx[i] - ex, qy[i] - ey) < tau;
            }
            if (cnt > bestn) {
                bestn = cnt;
                bm = c;
            }
        }
        if (bestn >= 8) {
            Aff c = bm;
            std::vector<int> in;
            for (int pass = 0; pass < 3; pass++) {
                in.clear();
                for (int i = 0; i < n; i++) {
                    double ex, ey;
                    c.apply(px[i], py[i], ex, ey);
                    if (std::hypot(qx[i] - ex, qy[i] - ey) < tau) in.push_back(i);
                }
                if (in.size() < 8) break;
                Aff c2;
                if (!fit_aff(px, py, qx, qy, in, ox, oy, c2) || !aff_sane(c2)) break;
                c = c2;
            }
            in.clear();
            for (int i = 0; i < n; i++) {
                double ex, ey;
                c.apply(px[i], py[i], ex, ey);
                if (std::hypot(qx[i] - ex, qy[i] - ey) < tau) in.push_back(i);
            }
            if (in.size() >= 8) {
                m = c;
                ok = true;
                for (int i : in) inl[i] = 1;
            }
        }
    }
    st.ok = ok ? 1 : 0;
    st.ninl = 0;
    for (int i = 0; i < n; i++) st.ninl += inl[i];
    // the model in input px: x_in = r x + c0
    {
        const double r = P.reduce, c0 = 0.5 * (P.reduce - 1);
        double mx[3][2] = {{c0, c0}, {c0 + 100.0, c0}, {c0, c0 + 100.0}};
        double o[3][2];
        for (int i = 0; i < 3; i++) {
            const double xw = (mx[i][0] - c0) / r, yw = (mx[i][1] - c0) / r;
            double ex, ey;
            m.apply(xw, yw, ex, ey);
            o[i][0] = r * ex + c0;
            o[i][1] = r * ey + c0;
        }
        const double a = (o[1][0] - o[0][0]) / 100.0, c = (o[1][1] - o[0][1]) / 100.0, b = (o[2][0] - o[0][0]) / 100.0,
                     d = (o[2][1] - o[0][1]) / 100.0;
        // o0 = A (c0, c0) + t
        st.a[0] = (float)a;
        st.a[1] = (float)b;
        st.a[2] = (float)(o[0][0] - a * c0 - b * c0);
        st.a[3] = (float)c;
        st.a[4] = (float)d;
        st.a[5] = (float)(o[0][1] - c * c0 - d * c0);
        const double cx = 0.5 * W, cy = 0.5 * H;
        st.bgx = (float)(st.a[0] * cx + st.a[1] * cy + st.a[2] - cx);
        st.bgy = (float)(st.a[3] * cx + st.a[4] * cy + st.a[5] - cy);
    }
    // store: positions, residuals; the tracks that failed end
    std::vector<uint8_t> moved(tr.size(), 0);
    std::vector<int> nlive;
    nlive.reserve(live.size());
    for (int i = 0; i < n; i++) {
        Track &k = tr[good[i].t];
        double ex = 0, ey = 0;
        if (ok) m.apply(px[i], py[i], ex, ey);
        k.x.push_back(qx[i]);
        k.y.push_back(qy[i]);
        k.res.push_back(good[i].rms);
        k.rx.push_back(ok ? (float)(qx[i] - ex) : 0.f);
        k.ry.push_back(ok ? (float)(qy[i] - ey) : 0.f);
        // a point the background carries out of the frame (or to its edge band) has no true match there: no evidence
        const double em = (double)P.edge / (double)P.reduce;
        const bool leaves = ok && (ex < em || ey < em || ex > (double)ww - em || ey > (double)wh - em);
        k.inl.push_back(!ok || leaves ? (uint8_t)2 : (uint8_t)(inl[i] ? 1 : 0));
        moved[good[i].t] = 1;
    }
    for (int t : live)
        if (moved[t]) nlive.push_back(t);
    live.swap(nlive);
    // two live tracks on the same spot are one: the younger one ends
    {
        std::vector<std::vector<int>> occ((size_t)gnx * gny);
        std::vector<int> keep;
        keep.reserve(live.size());
        for (int t : live) {
            const Track &k = tr[t];
            const int cx = std::min(gnx - 1, std::max(0, (int)(k.x.back() / (float)cw))),
                      cy = std::min(gny - 1, std::max(0, (int)(k.y.back() / (float)cw)));
            bool dup = false; // within 2 px of an older live track of the bucket (the older came first in live)
            for (int o : occ[(size_t)cy * gnx + cx]) {
                const float dx = tr[o].x.back() - k.x.back(), dy = tr[o].y.back() - k.y.back();
                dup = dup || dx * dx + dy * dy < 4.f;
            }
            if (dup) continue;
            occ[(size_t)cy * gnx + cx].push_back(t);
            keep.push_back(t);
        }
        live.swap(keep);
    }
    st.ms = 0; // set by the caller (includes the pyramid)
    return SHARP_OK;
}

namespace {

struct Comp {
    std::vector<int> pts; // indices into the candidates
};

int find(std::vector<int> &p, int i)
{
    while (p[i] != i) {
        p[i] = p[p[i]];
        i = p[i];
    }
    return i;
}

} // namespace

void sharp_klt::blobs_run()
{
    const int n = nframes, R = P.reduce;
    const int ntr = (int)tr.size();
    lab.assign((size_t)ntr * n, -1);
    const float vmin_w = P.vmin / (float)R, link_w = P.link * (float)cw, pad_w = 0.5f * (float)cw;
    const float edge_w = (float)P.edge / (float)R;
    const float dv_abs_w = 2.f / (float)R;
    std::vector<Pool> pool;
    std::vector<int> pool_of(ntr, -1); // blob (pool entry) of a track in the previous frame
    int next_id = 1;
    std::vector<int> last_blob_of_track(ntr, -1);
    for (int f = 0; f < n; f++) {
        // moving points of the frame
        std::vector<Cand> cs;
        for (int t = 0; t < ntr; t++) {
            const Track &k = tr[t];
            const int i = f - k.f0, len = (int)k.x.size();
            if (i < 0 || i >= len) continue;
            lab[(size_t)t * n + f] = 0;
            const int s0 = std::max(f - P.hwin, k.f0), s1 = std::min(f + P.hwin - 1, k.f0 + len - 2);
            int cnt = 0, out = 0;
            float sx = 0, sy = 0;
            for (int s = s0; s <= s1; s++) {
                const int j = s - k.f0;
                if (k.inl[j] == 2) continue;
                cnt++;
                out += k.inl[j] == 0;
                sx += k.rx[j];
                sy += k.ry[j];
            }
            if (cnt < P.min_steps) continue;
            sx /= (float)cnt;
            sy /= (float)cnt;
            if ((float)out < P.outfrac * (float)cnt) continue;
            if (std::hypot(sx, sy) < vmin_w) continue;
            const float x = k.x[i], y = k.y[i];
            bool edge = x < edge_w || y < edge_w || x > (float)ww - edge_w || y > (float)wh - edge_w;
            if (i + 1 < len) { // the next position too
                const float x2 = k.x[i + 1], y2 = k.y[i + 1];
                edge = edge || x2 < edge_w || y2 < edge_w || x2 > (float)ww - edge_w || y2 > (float)wh - edge_w;
            }
            lab[(size_t)t * n + f] = -2;
            if (edge) continue;
            cs.push_back({t, x, y, sx, sy, -1});
        }
        // single-link grouping
        const int m = (int)cs.size();
        std::vector<int> par(m);
        std::iota(par.begin(), par.end(), 0);
        for (int a = 0; a < m; a++)
            for (int b = a + 1; b < m; b++) {
                const float dx = cs[a].x - cs[b].x, dy = cs[a].y - cs[b].y;
                if (dx * dx + dy * dy > link_w * link_w) continue;
                const float sa = std::hypot(cs[a].vx, cs[a].vy), sb = std::hypot(cs[b].vx, cs[b].vy);
                const float lim = std::max(dv_abs_w, P.link_dv * std::max(sa, sb));
                if (std::hypot(cs[a].vx - cs[b].vx, cs[a].vy - cs[b].vy) > lim) continue;
                const int ra = find(par, a), rb = find(par, b);
                if (ra != rb) par[ra] = rb;
            }
        std::vector<std::vector<int>> groups;
        {
            std::vector<int> gi(m, -1);
            for (int a = 0; a < m; a++) {
                const int r = find(par, a);
                if (gi[r] < 0) {
                    gi[r] = (int)groups.size();
                    groups.emplace_back();
                }
                groups[gi[r]].push_back(a);
            }
        }
        // the blobs of the frame
        struct Bl {
            std::vector<int> pts;
            float x0, y0, x1, y1, vx, vy;
        };
        std::vector<Bl> bl;
        for (auto &g : groups) {
            if ((int)g.size() < P.min_pts) continue;
            Bl b;
            b.x0 = b.y0 = 1e30f;
            b.x1 = b.y1 = -1e30f;
            b.vx = b.vy = 0;
            for (int a : g) {
                b.x0 = std::min(b.x0, cs[a].x);
                b.y0 = std::min(b.y0, cs[a].y);
                b.x1 = std::max(b.x1, cs[a].x);
                b.y1 = std::max(b.y1, cs[a].y);
                b.vx += cs[a].vx;
                b.vy += cs[a].vy;
                b.pts.push_back(cs[a].t);
            }
            b.vx /= (float)g.size();
            b.vy /= (float)g.size();
            b.x0 = std::max(0.f, b.x0 - pad_w);
            b.y0 = std::max(0.f, b.y0 - pad_w);
            b.x1 = std::min((float)ww, b.x1 + pad_w);
            b.y1 = std::min((float)wh, b.y1 + pad_w);
            if ((b.x1 - b.x0) * (b.y1 - b.y0) > P.max_area * (float)ww * (float)wh) continue;
            std::sort(b.pts.begin(), b.pts.end());
            bl.push_back(std::move(b));
        }
        std::sort(bl.begin(), bl.end(), [](const Bl &a, const Bl &b) { return a.pts.size() > b.pts.size(); });
        // background displacement of the step nearest the frame, at a blob centre (working px)
        const sharp_klt_step &sp = steps[(size_t)std::min(f, n - 2)];
        auto bg_at = [&](float cxw, float cyw, float &dx, float &dy) {
            if (!sp.ok) {
                dx = dy = 0;
                return;
            }
            const float xi = to_in(cxw), yi = to_in(cyw);
            dx = (sp.a[0] * xi + sp.a[1] * yi + sp.a[2] - xi) / (float)R;
            dy = (sp.a[3] * xi + sp.a[4] * yi + sp.a[5] - yi) / (float)R;
        };
        // ids: shared tracks, else the overlap of the earlier box carried along by its velocity
        std::vector<int> id(bl.size(), 0), age(bl.size(), 1);
        {
            struct Pr {
                float score;
                int b, p;
            };
            std::vector<Pr> prs;
            std::vector<int> pidx(ntr, -1);
            for (size_t b = 0; b < bl.size(); b++)
                for (int t : bl[b].pts) pidx[t] = (int)b;
            for (size_t p = 0; p < pool.size(); p++) {
                if (pool[p].last < f - 1 - P.gap) continue;
                std::vector<int> shared(bl.size(), 0);
                for (int t : pool[p].tracks)
                    if (pidx[t] >= 0) shared[pidx[t]]++;
                const float adv = (float)(f - pool[p].last);
                const float bx0 = pool[p].x0 + pool[p].ax * adv, by0 = pool[p].y0 + pool[p].ay * adv,
                            bx1 = pool[p].x1 + pool[p].ax * adv, by1 = pool[p].y1 + pool[p].ay * adv;
                for (size_t b = 0; b < bl.size(); b++) {
                    const float ix = std::max(0.f, std::min(bx1, bl[b].x1) - std::max(bx0, bl[b].x0)),
                                iy = std::max(0.f, std::min(by1, bl[b].y1) - std::max(by0, bl[b].y0));
                    const float inter = ix * iy,
                                uni = (bx1 - bx0) * (by1 - by0) + (bl[b].x1 - bl[b].x0) * (bl[b].y1 - bl[b].y0) - inter;
                    const float iou = uni > 0 ? inter / uni : 0.f;
                    const int need =
                        std::max(1, (int)std::ceil(0.2 * (double)std::min(pool[p].tracks.size(), bl[b].pts.size())));
                    if (shared[b] >= need || iou >= 0.3f) prs.push_back({(float)shared[b] + iou, (int)b, (int)p});
                }
            }
            std::sort(prs.begin(), prs.end(), [](const Pr &a, const Pr &b) { return a.score > b.score; });
            std::vector<uint8_t> pu(pool.size(), 0);
            for (const Pr &q : prs) {
                if (id[q.b] || pu[q.p]) continue;
                id[q.b] = pool[q.p].id;
                age[q.b] = pool[q.p].age + 1;
                pu[q.p] = 1;
            }
            for (size_t b = 0; b < bl.size(); b++)
                if (!id[b]) id[b] = next_id++;
        }
        // records, labels and the new pool
        std::vector<Pool> np;
        for (size_t b = 0; b < bl.size(); b++) {
            sharp_klt_blob r;
            std::memset(&r, 0, sizeof r);
            r.frame = f;
            r.id = id[b];
            r.x0 = to_in(bl[b].x0) - 0.5f * (float)(R - 1);
            r.y0 = to_in(bl[b].y0) - 0.5f * (float)(R - 1);
            r.x1 = to_in(bl[b].x1) - 0.5f * (float)(R - 1);
            r.y1 = to_in(bl[b].y1) - 0.5f * (float)(R - 1);
            r.npts = (int)bl[b].pts.size();
            r.vx = bl[b].vx * (float)R;
            r.vy = bl[b].vy * (float)R;
            float dx, dy;
            bg_at(0.5f * (bl[b].x0 + bl[b].x1), 0.5f * (bl[b].y0 + bl[b].y1), dx, dy);
            r.ax = (bl[b].vx + dx) * (float)R;
            r.ay = (bl[b].vy + dy) * (float)R;
            r.age = age[b];
            r.held = std::hypot(r.ax, r.ay) < 0.35f * std::hypot(r.vx, r.vy) ? 1 : 0;
            blobs.push_back(r);
            for (int t : bl[b].pts) lab[(size_t)t * n + f] = id[b];
            Pool p;
            p.id = id[b];
            p.last = f;
            p.age = age[b];
            p.tracks = bl[b].pts;
            p.x0 = bl[b].x0;
            p.y0 = bl[b].y0;
            p.x1 = bl[b].x1;
            p.y1 = bl[b].y1;
            p.ax = bl[b].vx + dx; // working px per step
            p.ay = bl[b].vy + dy;
            np.push_back(std::move(p));
        }
        for (Pool &p : pool) {
            bool used = false;
            for (const Pool &q : np) used = used || q.id == p.id;
            if (!used && p.last >= f - P.gap) np.push_back(std::move(p));
        }
        pool.swap(np);
    }
    // life, and the order frame then id
    int maxid = next_id;
    std::vector<int> life((size_t)maxid + 1, 0);
    for (const auto &b : blobs) life[b.id]++;
    for (auto &b : blobs) b.life = life[b.id];
    std::stable_sort(blobs.begin(), blobs.end(), [](const sharp_klt_blob &a, const sharp_klt_blob &b) {
        return a.frame != b.frame ? a.frame < b.frame : a.id < b.id;
    });
}

/* ---- C ABI ----------------------------------------------------------------------------------------- */

extern "C" SHARP_API int sharp_klt_version(void) { return SHARP_KLT_VERSION; }

extern "C" SHARP_API void sharp_klt_params_default(sharp_klt_params *p)
{
    if (!p) return;
    p->reduce = 2;
    p->cell = 32;
    p->win = 15;
    p->levels = 4;
    p->min_eig = 3.f;
    p->fb_max = 2.5f;
    p->res_max = 40.f;
    p->seeds = 3;
    p->try_all = 0;
    p->ransac = 150;
    p->tau0 = 1.2f;
    p->tau_rel = 0.03f;
    p->edge = 40;
    p->hwin = 2;
    p->min_steps = 1;
    p->vmin = 2.f;
    p->outfrac = 0.6f;
    p->link = 2.2f;
    p->link_dv = 0.35f;
    p->min_pts = 3;
    p->max_area = 0.45f;
    p->gap = 1;
}

static bool klt_params_ok(const sharp_klt_params &p)
{
    return (p.reduce == 1 || p.reduce == 2 || p.reduce == 4) && p.cell >= 8 && p.cell <= 1024 && p.win >= 7 &&
           p.win <= MAXW && (p.win & 1) && p.levels >= 1 && p.levels <= 6 && std::isfinite(p.min_eig) &&
           p.min_eig >= 0 && std::isfinite(p.fb_max) && p.fb_max > 0 && std::isfinite(p.res_max) && p.res_max > 0 &&
           p.seeds >= 0 && p.seeds <= 3 && p.ransac >= 1 && p.ransac <= 5000 && std::isfinite(p.tau0) && p.tau0 > 0 &&
           std::isfinite(p.tau_rel) && p.tau_rel >= 0 && p.edge >= 0 && p.hwin >= 1 && p.hwin <= 16 &&
           p.min_steps >= 1 && std::isfinite(p.vmin) && p.vmin >= 0 && std::isfinite(p.outfrac) &&
           std::isfinite(p.link) && p.link > 0 && std::isfinite(p.link_dv) && p.link_dv >= 0 && p.min_pts >= 1 &&
           std::isfinite(p.max_area) && p.gap >= 0 && p.gap <= 16;
}

extern "C" SHARP_API int sharp_klt_open(int width, int height, const sharp_klt_params *params, sharp_klt **out)
{
    if (!out) return SHARP_E_ARG;
    *out = nullptr;
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536) return SHARP_E_ARG;
    sharp_klt_params par;
    sharp_klt_params_default(&par);
    if (params) par = *params;
    if (!klt_params_ok(par)) return SHARP_E_ARG;
    const int ww = width / par.reduce, wh = height / par.reduce;
    const int cw = std::max(4, par.cell / par.reduce);
    if (ww < 8 * cw || wh < 8 * cw) return SHARP_E_SMALL;
    try {
        std::unique_ptr<sharp_klt> k(new sharp_klt());
        k->P = par;
        k->W = width;
        k->H = height;
        k->ww = ww;
        k->wh = wh;
        k->pad = par.win / 2 + 3;
        k->cw = cw;
        k->gnx = (ww + cw - 1) / cw;
        k->gny = (wh + cw - 1) / cw;
        int pcl = 0;
        while ((ww >> pcl) > PC_MAX_W && pcl < par.levels - 1) pcl++;
        k->pcl = pcl;
        *out = k.release();
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_klt_push(sharp_klt *k, const uint8_t *frame, ptrdiff_t stride)
{
    if (!k || !frame || k->finished) return SHARP_E_ARG;
    const ptrdiff_t as = stride < 0 ? -stride : stride;
    if (stride == PTRDIFF_MIN || as < k->W || as > PTRDIFF_MAX / k->H) return SHARP_E_ARG;
    try {
        const auto t0 = Clock::now();
        k->cur ^= 1;
        build_pyr(k->pyr[k->cur], frame, stride, k->W, k->H, k->P.reduce, k->P.levels, k->pad);
        if (k->nframes == 0) {
            k->seed_cells(0);
        } else {
            if (k->pyr[0].n != k->pyr[1].n) return SHARP_E_INTERNAL;
            k->steps.emplace_back();
            std::memset(&k->steps.back(), 0, sizeof(sharp_klt_step));
            float ms_seeds = 0;
            k->step(k->nframes, ms_seeds);
            k->seed_cells(k->nframes);
            k->steps.back().ms = ms_since(t0);
        }
        k->nframes++;
        k->ms_track += ms_since(t0);
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_klt_finish(sharp_klt *k, sharp_klt_info *info)
{
    if (!k || !info || k->nframes < 2) return SHARP_E_ARG;
    try {
        if (!k->finished) {
            const auto t0 = Clock::now();
            k->blobs_run();
            k->ms_blobs = ms_since(t0);
            k->finished = true;
        }
        info->frames = k->nframes;
        info->tracks = (int)k->tr.size();
        info->blobs = (int)k->blobs.size();
        info->ms_track = k->ms_track;
        info->ms_blobs = k->ms_blobs;
        return SHARP_OK;
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}

extern "C" SHARP_API int sharp_klt_get(const sharp_klt *k, float *x, float *y, float *res, int32_t *blob,
                                       sharp_klt_step *steps, sharp_klt_blob *blobs)
{
    if (!k || !k->finished) return SHARP_E_ARG;
    const int n = k->nframes;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (size_t t = 0; t < k->tr.size(); t++) {
        const Track &tk = k->tr[t];
        for (int f = 0; f < n; f++) {
            const int i = f - tk.f0;
            const bool has = i >= 0 && i < (int)tk.x.size();
            const size_t o = t * (size_t)n + f;
            if (x) x[o] = has ? k->to_in(tk.x[i]) : nan;
            if (y) y[o] = has ? k->to_in(tk.y[i]) : nan;
            if (res) res[o] = has ? tk.res[i] : nan;
            if (blob) blob[o] = k->lab[o];
        }
    }
    if (steps && !k->steps.empty()) std::memcpy(steps, k->steps.data(), sizeof(sharp_klt_step) * k->steps.size());
    if (blobs && !k->blobs.empty()) std::memcpy(blobs, k->blobs.data(), sizeof(sharp_klt_blob) * k->blobs.size());
    return SHARP_OK;
}

extern "C" SHARP_API void sharp_klt_close(sharp_klt *k) { delete k; }
