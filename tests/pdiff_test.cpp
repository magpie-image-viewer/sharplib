/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of Pan Diff Blobs (src/pdiff_core.cpp: sharp_pdiff_*): a synthetic burst whose background is panned by a whole
 * number of pixels per frame and which carries a square patch held at one place in the image (the subject the
 * photographer follows). Checks: the pan is recovered; the held patch is the one blob of every frame, with one id;
 * a seed on it gives a target track that stays on it (state ok); a patch that disappears gives held then lost
 * states and comes back as reacquired; a burst with no patch gives no blob; the default parameters are the
 * documented ones; hostile arguments return an error. Version 2 switches, each on and off: min3 (the ghost of a patch
 * that vanishes), nmin (a small neighbour patch joins the track or not), size_cap (a row of patches grows the box or
 * not) and exit_x (a patch that leaves the frame ends its track). Prints the time per frame at 2048 x 1366 (no assertion).
 * Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

static int fails = 0;
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fails++;                                                                                                   \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        }                                                                                                              \
    } while (0)

static uint32_t rng = 5u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

/* a smooth random world with noise, 0..255 */
static std::vector<uint8_t> world(int w, int h)
{
    std::vector<uint8_t> im((size_t)w * h);
    double fx[8], fy[8], ph[8];
    for (int i = 0; i < 8; i++) {
        fx[i] = 0.03 + (urand() % 1000) * 4e-4;
        fy[i] = 0.03 + (urand() % 1000) * 4e-4;
        ph[i] = (urand() % 628) * 0.01;
    }
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            double v = 0;
            for (int i = 0; i < 8; i++) v += std::sin(fx[i] * x + fy[i] * y + ph[i]) * std::cos(fy[i] * x - fx[i] * y);
            v = 128 + 18 * v + (int)(urand() % 17) - 8;
            im[(size_t)y * w + x] = (uint8_t)std::fmin(255.0, std::fmax(0.0, v));
        }
    return im;
}

static const int SX = 24, SY = 8; // pan per frame, px (the background moves by (-SX, -SY) in the image)

/* frame f: the background window at (SX f, SY f); a patch of side ps with its own texture at (px, py), present when
 * show(f) */
static std::vector<uint8_t> frame(const std::vector<uint8_t> &wd, int ww, int w, int h, int f, int px, int py, int ps,
                                  const std::vector<uint8_t> &pt, bool show)
{
    std::vector<uint8_t> im((size_t)w * h);
    for (int y = 0; y < h; y++) memcpy(&im[(size_t)y * w], &wd[(size_t)(y + SY * f) * ww + SX * f], w);
    if (show)
        for (int y = 0; y < ps; y++)
            for (int x = 0; x < ps; x++) im[(size_t)(py + y) * w + px + x] = pt[(size_t)y * ps + x];
    return im;
}

static int run(const std::vector<std::vector<uint8_t>> &fr, int w, int h, const sharp_pdiff_params &p, int seed_frame,
               const float *seed, std::vector<sharp_pdiff_frame> &F, std::vector<sharp_pdiff_blob> &B,
               std::vector<sharp_pdiff_target> &T, sharp_pdiff_info &info)
{
    sharp_pdiff *d = nullptr;
    int rc = sharp_pdiff_open(w, h, &p, &d);
    if (rc) return rc;
    for (auto &f : fr) {
        rc = t_pdiff_push(d, f.data(), w, h, w, nullptr, nullptr, 0, 0, 0);
        if (rc) {
            sharp_pdiff_close(d);
            return rc;
        }
    }
    if (seed) sharp_pdiff_seed(d, seed_frame, seed);
    rc = sharp_pdiff_finish(d, &info);
    if (!rc) {
        F.resize(info.frames);
        B.resize(info.blobs);
        T.resize((size_t)info.targets * info.frames);
        rc = sharp_pdiff_get(d, F.data(), B.data(), T.empty() ? nullptr : T.data());
    }
    sharp_pdiff_close(d);
    return rc;
}

int main()
{
    const int w = 320, h = 240, ww = w + SX * 8, wh = h + SY * 8, NF = 7;
    const std::vector<uint8_t> wd = world(ww, wh);
    const int ps = 48, px = 130, py = 90;
    std::vector<uint8_t> pt = world(ps, ps);
    for (auto &v : pt) v = (uint8_t)(255 - v);

    sharp_pdiff_params p, q;
    sharp_pdiff_params_default(&p);
    CHECK(p.pan_reduce == 2 && p.hyps == 1 && p.eps == 8.f && p.k_sig == 8.f && p.r_floor == 0.6f && p.cell == 4 &&
              p.min_cells == 6 && p.lost_n == 2 && p.pick == 1 && p.str_frac == 0.5f && p.gate == 1.f &&
              p.keep_maps == 0,
          "defaults");
    CHECK(p.min3 == 1 && p.nmin == 0.25f && p.size_cap == 3.f && p.exit_x == 0.65f && p.exit_tol == 0.0183f &&
              p.exit_reacq == 1.f,
          "defaults v2");

    // the held patch is a strong zero-shift peak of its own, so this burst needs the pan hypotheses
    p.hyps = 3;

    // held patch
    std::vector<std::vector<uint8_t>> fr;
    for (int f = 0; f < NF; f++) fr.push_back(frame(wd, ww, w, h, f, px, py, ps, pt, true));
    std::vector<sharp_pdiff_frame> F;
    std::vector<sharp_pdiff_blob> B;
    std::vector<sharp_pdiff_target> T;
    sharp_pdiff_info info;
    const float seed[4] = {(float)px, (float)py, (float)(px + ps), (float)(py + ps)};
    int rc = run(fr, w, h, p, 2, seed, F, B, T, info);
    CHECK(rc == 0, "run rc %d", rc);
    if (rc == 0) {
        CHECK(info.frames == NF, "frames");
        for (int f = 1; f < NF; f++) {
            // image pan of the background content from frame f-1 to f is (-SX, -SY); the warp moves the previous
            // frame by that, so the reported pan is the shift of the content
            CHECK(std::fabs(F[f].pan_x + SX) < 0.4f && std::fabs(F[f].pan_y + SY) < 0.4f, "pan %d: %.3f %.3f", f,
                  F[f].pan_x, F[f].pan_y);
            if (getenv("PDIFF_DEBUG")) {
                printf("frame %d z %.1f:", f, F[f].pan_z);
                for (int j = 0; j < F[f].nhyp; j++)
                    printf(" (%.2f %.2f r %.3f)", F[f].hyp_x[j], F[f].hyp_y[j], F[f].hyp_res[j]);
                printf("\n");
            }
            CHECK(F[f].nhyp >= 1 && F[f].nhyp <= 3 && F[f].hyp >= 0 && F[f].hyp < F[f].nhyp, "hyp");
        }
        if (getenv("PDIFF_DEBUG")) {
            for (int f = 1; f < NF; f++)
                printf("frame %d level %.2f med %.3f mad %.3f nblobs %d\n", f, F[f].level, F[f].med, F[f].mad,
                       F[f].nblobs);
            for (const auto &b : B)
                printf("blob f%d id%d [%.0f %.0f %.0f %.0f] area %d res %.2f\n", b.frame, b.id, b.x0, b.y0, b.x1, b.y1,
                       b.area, b.mean_res);
            for (const auto &t : T)
                printf("target f%d state %d id %d [%.0f %.0f %.0f %.0f] n %d\n", t.frame, t.state, t.id, t.x0, t.y0,
                       t.x1, t.y1, t.nmerge);
        }
        int id0 = -1, nb = 0;
        for (const auto &b : B) {
            if (b.frame == 0) continue;
            nb++;
            const bool on = b.cx > px && b.cx < px + ps && b.cy > py && b.cy < py + ps;
            CHECK(on, "blob off the patch: frame %d (%.0f, %.0f)", b.frame, b.cx, b.cy);
            if (id0 < 0) id0 = b.id;
            CHECK(b.id == id0, "id changed: frame %d id %d vs %d", b.frame, b.id, id0);
        }
        CHECK(nb >= NF - 1, "blob count %d", nb);
        for (int f = 0; f < NF; f++) {
            CHECK(T[f].state == SHARP_PDIFF_OK, "target state %d at %d", T[f].state, f);
            if (f > 0 && T[f].state == SHARP_PDIFF_OK)
                CHECK(std::fabs(0.5f * (T[f].x0 + T[f].x1) - (px + ps / 2)) < 30 &&
                          std::fabs(0.5f * (T[f].y0 + T[f].y1) - (py + ps / 2)) < 30,
                      "target centre %d", f);
        }
    }

    // maps and residuals
    q = p;
    q.keep_maps = 2;
    {
        sharp_pdiff *d = nullptr;
        CHECK(sharp_pdiff_open(w, h, &q, &d) == 0, "open maps");
        for (auto &f : fr) t_pdiff_push(d, f.data(), w, h, w, nullptr, nullptr, 0, 0, 0);
        sharp_pdiff_info in2;
        CHECK(sharp_pdiff_finish(d, &in2) == 0, "finish maps");
        std::vector<uint8_t> m((size_t)in2.map_w * in2.map_h);
        CHECK(t_pdiff_map(d, 3, m.data(), in2.map_w, in2.map_h, in2.map_w) == 0, "map");
        double inside = 0, outside = 0;
        int ni = 0, no = 0;
        for (int y = 0; y < in2.map_h; y++)
            for (int x = 0; x < in2.map_w; x++) {
                const int X = x * q.map_div, Y = y * q.map_div;
                if (X >= px && X < px + ps && Y >= py && Y < py + ps) inside += m[(size_t)y * in2.map_w + x], ni++;
                else if (Y > h - 60) outside += m[(size_t)y * in2.map_w + x], no++;
            }
        inside /= ni;
        outside /= no;
        CHECK(inside > 5 * outside + 10, "map inside %.1f outside %.1f", inside, outside);
        std::vector<float> r((size_t)w * h);
        CHECK(t_pdiff_residual(d, 3, r.data(), w, h, w) == 0, "residual");
        CHECK(t_pdiff_map(d, NF, m.data(), in2.map_w, in2.map_h, in2.map_w) != 0, "map frame range");
        CHECK(t_pdiff_map(d, 0, m.data(), in2.map_w, in2.map_h, 1) != 0, "map stride");
        sharp_pdiff_close(d);
    }

    // no patch: no blob
    {
        std::vector<std::vector<uint8_t>> f2;
        for (int f = 0; f < NF; f++) f2.push_back(frame(wd, ww, w, h, f, px, py, ps, pt, false));
        rc = run(f2, w, h, p, 0, nullptr, F, B, T, info);
        CHECK(rc == 0 && info.blobs == 0, "empty burst: rc %d blobs %d", rc, info.blobs);
    }

    // the patch vanishes for frames 3..5 (lost_n = 1 so it is lost): held, lost, then reacquired
    {
        std::vector<std::vector<uint8_t>> f3;
        for (int f = 0; f < NF; f++) f3.push_back(frame(wd, ww, w, h, f, px, py, ps, pt, !(f >= 3 && f <= 5)));
        q = p;
        q.lost_n = 1;
        rc = run(f3, w, h, q, 0, seed, F, B, T, info);
        CHECK(rc == 0, "gap run %d", rc);
        if (rc == 0) {
            CHECK(T[2].state == SHARP_PDIFF_OK, "gap pre");
            // min3: the ghost of the vanished patch in frame 3 is gone (it is not in frame 4), so frame 3 is held and
            // frames 4 and 5 are lost with lost_n = 1
            CHECK(T[3].state == SHARP_PDIFF_HELD, "gap held %d", T[3].state);
            CHECK(T[4].state == SHARP_PDIFF_LOST && T[4].x1 == 0.f, "gap lost %d", T[4].state);
            CHECK(T[5].state == SHARP_PDIFF_LOST, "gap lost 5 %d", T[5].state);
            CHECK(T[6].state == SHARP_PDIFF_REACQ && T[6].id == 2, "reacquired %d id %d", T[6].state, T[6].id);
            int n3 = 0;
            for (const auto &b : B) n3 += b.frame == 3;
            CHECK(n3 == 0, "min3: %d blobs in frame 3", n3);
        }
        // min3 off: frame 3 shows the ghost, frame 4 nothing (held), frame 5 nothing (lost)
        q.min3 = 0;
        rc = run(f3, w, h, q, 0, seed, F, B, T, info);
        CHECK(rc == 0, "gap run, min3 off %d", rc);
        if (rc == 0) {
            int n3 = 0;
            for (const auto &b : B) n3 += b.frame == 3;
            CHECK(n3 >= 1, "min3 off: ghost expected in frame 3, %d blobs", n3);
            CHECK(T[4].state == SHARP_PDIFF_HELD, "gap held (min3 off) %d", T[4].state);
            CHECK(T[5].state == SHARP_PDIFF_LOST && T[5].x1 == 0.f, "gap lost (min3 off) %d", T[5].state);
            CHECK(T[6].state == SHARP_PDIFF_REACQ && T[6].id == 2, "reacquired (min3 off) %d id %d", T[6].state,
                  T[6].id);
        }
    }

    // nmin: a small patch next to the held one (area 1/9, so a ninth of the mass) joins the box only with nmin = 0
    {
        std::vector<uint8_t> pt3 = world(16, 16);
        std::vector<std::vector<uint8_t>> f5;
        for (int f = 0; f < NF; f++) {
            f5.push_back(frame(wd, ww, w, h, f, px, py, ps, pt, true));
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++) f5.back()[(size_t)(py + 10 + y) * w + px + ps + 56 + x] = pt3[y * 16 + x];
        }
        int nj[2]; // frames 1..5 in which the box reaches the small patch
        for (int k = 0; k < 2; k++) {
            q = p;
            q.nmin = k ? 0.5f : 0.f;
            q.neigh = 1.5f;
            q.gate = 3.f;
            q.size_cap = 0.f;
            q.size_hi = 4.f;
            q.merge_max = 6.f;
            rc = run(f5, w, h, q, 0, seed, F, B, T, info);
            CHECK(rc == 0, "nmin run %d", rc);
            nj[k] = 0;
            for (int f = 1; f < NF - 1 && rc == 0; f++) nj[k] += T[f].x1 > px + ps + 30;
            if (getenv("PDIFF_DEBUG"))
                for (const auto &b : B)
                    printf("nmin blob f%d id%d [%.0f %.0f %.0f %.0f] area %d res %.2f\n", b.frame, b.id, b.x0, b.y0,
                           b.x1, b.y1, b.area, b.mean_res);
            if (getenv("PDIFF_DEBUG"))
                for (int f = 0; f < NF; f++)
                    printf("nmin %d f%d state %d [%.0f %.0f %.0f %.0f]\n", k, f, T[f].state, T[f].x0, T[f].y0, T[f].x1,
                           T[f].y1);
        }
        CHECK(nj[0] == NF - 2, "nmin 0: the small patch joins in %d of %d frames", nj[0], NF - 2);
        CHECK(nj[1] == 0, "nmin 0.5: the small patch joins in %d frames", nj[1]);
    }

    // size_cap: a row of three patches of the seed's size (a still background, new patch textures in every frame), merged by a
    // wide neighbour gate: capped at 3 x the seed
    {
        const int s = 20, gap = 30, x0 = 100, y0 = 110;
        std::vector<std::vector<uint8_t>> f6;
        for (int f = 0; f < NF; f++) {
            // a still background (no pan) with new textures in the patches in every frame
            f6.push_back(frame(wd, ww, w, h, 0, px, py, 0, pt, false));
            for (int k = 0; k < 3; k++) {
                std::vector<uint8_t> pk = world(s, s);
                for (int y = 0; y < s; y++)
                    for (int x = 0; x < s; x++)
                        f6.back()[(size_t)(y0 + y) * w + x0 + k * (s + gap) + x] = pk[y * s + x];
            }
        }
        const float sd[4] = {(float)(x0 + (s + gap)), (float)y0, (float)(x0 + (s + gap) + s), (float)(y0 + s)};
        float wd2[2];
        for (int k = 0; k < 2; k++) {
            q = p;
            q.nmin = 0.f;
            q.neigh = 6.f;
            q.gate = 8.f;
            q.area_hi = 30.f;
            q.size_hi = 8.f;
            q.merge_max = 8.f;
            q.size_smooth = 0.f;
            q.size_cap = k ? 3.f : 0.f;
            rc = run(f6, w, h, q, 0, sd, F, B, T, info);
            CHECK(rc == 0, "cap run %d", rc);
            wd2[k] = rc == 0 ? T[NF - 1].x1 - T[NF - 1].x0 : 0.f;
            if (getenv("PDIFF_DEBUG") && k == 0)
                for (const auto &b : B)
                    printf("cap blob f%d id%d [%.0f %.0f %.0f %.0f] area %d res %.2f\n", b.frame, b.id, b.x0, b.y0,
                           b.x1, b.y1, b.area, b.mean_res);
            if (getenv("PDIFF_DEBUG"))
                for (int f = 0; f < NF; f++)
                    printf("cap %d f%d state %d [%.0f %.0f %.0f %.0f]\n", k, f, T[f].state, T[f].x0, T[f].y0, T[f].x1,
                           T[f].y1);
        }
        CHECK(wd2[0] > 3 * s + 4, "cap off: the box grows beyond 3 x seed, %.0f", wd2[0]);
        CHECK(wd2[1] > 0 && wd2[1] <= 3 * s + 1, "cap on: the box stays within 3 x seed, %.0f", wd2[1]);
    }

    // exit_x: a patch that moves out through the right edge ends its track while it is still partly visible
    {
        const int ps2 = 48, y0 = 90;
        std::vector<std::vector<uint8_t>> f7;
        for (int f = 0; f < NF; f++) {
            f7.push_back(frame(wd, ww, w, h, f, px, py, 0, pt, false));
            const int x0 = 150 + 36 * f; // 150, 186, 222, 258, 294, 330, 366
            for (int y = 0; y < ps2; y++)
                for (int x = 0; x < ps2; x++)
                    if (x0 + x < w) f7.back()[(size_t)(y0 + y) * w + x0 + x] = pt[(size_t)y * ps + x];
        }
        const float sd[4] = {150.f, (float)y0, 150.f + ps2, (float)(y0 + ps2)};
        int st[2][NF];
        for (int k = 0; k < 2; k++) {
            q = p;
            q.exit_x = k ? 0.65f : 0.f;
            q.exit_reacq = k ? 1.f : 0.f;
            rc = run(f7, w, h, q, 0, sd, F, B, T, info);
            CHECK(rc == 0, "exit run %d", rc);
            for (int f = 0; f < NF; f++) st[k][f] = rc == 0 ? T[f].state : -1;
            if (getenv("PDIFF_DEBUG"))
                for (int f = 0; f < NF; f++)
                    printf("exit %d f%d state %d [%.0f %.0f %.0f %.0f]\n", k, f, T[f].state, T[f].x0, T[f].y0, T[f].x1,
                           T[f].y1);
        }
        // frame 5: the patch has left (330 > 320) and moves outward: the rule ends the track there, the switch off
        // keeps it a frame longer
        CHECK(st[1][4] == SHARP_PDIFF_OK, "exit on: frame 4 state %d", st[1][4]);
        CHECK(st[1][5] == SHARP_PDIFF_LOST, "exit on: frame 5 state %d", st[1][5]);
        CHECK(st[0][5] != SHARP_PDIFF_LOST, "exit off: frame 5 state %d", st[0][5]);
        for (int f = 5; f < NF; f++) CHECK(st[1][f] == SHARP_PDIFF_LOST, "exit on: frame %d state %d", f, st[1][f]);
    }

    // two held patches far apart: two seeds, two tracks that keep their own patch
    {
        std::vector<uint8_t> pt2 = world(ps, ps);
        const int qx = 40, qy = 150;
        std::vector<std::vector<uint8_t>> f4;
        for (int f = 0; f < NF; f++) {
            f4.push_back(frame(wd, ww, w, h, f, px, py, ps, pt, true));
            for (int y = 0; y < ps; y++)
                for (int x = 0; x < ps; x++) f4.back()[(size_t)(qy + y) * w + qx + x] = pt2[(size_t)y * ps + x];
        }
        sharp_pdiff *d2 = nullptr;
        sharp_pdiff_open(w, h, &p, &d2);
        for (auto &f : f4) t_pdiff_push(d2, f.data(), w, h, w, nullptr, nullptr, 0, 0, 0);
        float sb[4];
        CHECK(sharp_pdiff_seed_auto(d2, sb) == 0, "seed_auto");
        // seed_auto takes the stronger patch; the second seed is the other one
        const bool auto_is_a = std::fabs(sb[0] - px) < std::fabs(sb[0] - qx);
        const int ox = auto_is_a ? qx : px, oy = auto_is_a ? qy : py;
        const float s2[4] = {(float)ox, (float)oy, (float)(ox + ps), (float)(oy + ps)};
        CHECK(sharp_pdiff_seed(d2, 0, s2) == 0, "seed 2");
        sharp_pdiff_info i2;
        CHECK(sharp_pdiff_finish(d2, &i2) == 0 && i2.targets == 2, "finish multi");
        std::vector<sharp_pdiff_target> t2((size_t)i2.targets * i2.frames);
        sharp_pdiff_get(d2, nullptr, nullptr, t2.data());
        if (getenv("PDIFF_DEBUG")) {
            std::vector<sharp_pdiff_blob> b2(i2.blobs);
            sharp_pdiff_get(d2, nullptr, b2.data(), nullptr);
            for (const auto &b : b2)
                printf("multi blob f%d id%d [%.0f %.0f %.0f %.0f] area %d res %.2f\n", b.frame, b.id, b.x0, b.y0, b.x1,
                       b.y1, b.area, b.mean_res);
        }
        if (getenv("PDIFF_DEBUG"))
            for (const auto &t : t2)
                printf("multi target %d f%d state %d [%.0f %.0f %.0f %.0f]\n", t.track, t.frame, t.state, t.x0, t.y0,
                       t.x1, t.y1);
        for (int k = 0; k < 2; k++) {
            const float ex = k == 0 ? sb[0] : (float)ox, ey = k == 0 ? sb[1] : (float)oy;
            for (int f = 1; f < NF; f++) {
                const sharp_pdiff_target &t = t2[(size_t)k * NF + f];
                CHECK(t.track == k && t.frame == f, "target index");
                CHECK(t.state == SHARP_PDIFF_OK, "multi %d state %d at %d", k, t.state, f);
                CHECK(std::fabs(t.x0 - ex) < 60 && std::fabs(t.y0 - ey) < 60,
                      "multi %d at %d: (%.0f %.0f) vs (%.0f %.0f)", k, f, t.x0, t.y0, ex, ey);
            }
        }
        sharp_pdiff_close(d2);
    }

    // hostile arguments
    sharp_pdiff *d = nullptr;
    CHECK(sharp_pdiff_open(0, 100, &p, &d) == IC_E_ARG, "w 0");
    CHECK(sharp_pdiff_open(100, 100, &p, nullptr) == IC_E_ARG, "out null");
    CHECK(sharp_pdiff_open(32, 32, &p, &d) == IC_E_SMALL, "small");
    q = p;
    q.pan_reduce = 3;
    CHECK(sharp_pdiff_open(w, h, &q, &d) == IC_E_ARG, "pan_reduce 3");
    q = p;
    q.hyps = 0;
    CHECK(sharp_pdiff_open(w, h, &q, &d) == IC_E_ARG, "hyps 0");
    q = p;
    q.eps = std::nanf("");
    CHECK(sharp_pdiff_open(w, h, &q, &d) == IC_E_ARG, "eps nan");
    CHECK(sharp_pdiff_open(w, h, nullptr, &d) == 0 && d, "null params = defaults");
    CHECK(t_pdiff_push(d, nullptr, w, h, w, nullptr, nullptr, 0, 0, 0) == IC_E_ARG, "grey null");
    CHECK(t_pdiff_push(d, fr[0].data(), w, h, w - 1, nullptr, nullptr, 0, 0, 0) == IC_E_ARG, "stride");
    CHECK(t_pdiff_push(d, fr[0].data(), w, h, w, fr[0].data(), nullptr, 8, 8, 8) == IC_E_ARG, "one chroma plane");
    sharp_pdiff_info in3;
    CHECK(sharp_pdiff_finish(d, &in3) == IC_E_ARG, "finish with 0 frames");
    CHECK(t_pdiff_push(d, fr[0].data(), w, h, w, nullptr, nullptr, 0, 0, 0) == 0, "push 0");
    CHECK(sharp_pdiff_finish(d, &in3) == IC_E_ARG, "finish with 1 frame");
    CHECK(t_pdiff_push(d, fr[1].data(), w, h, w, nullptr, nullptr, 0, 0, 0) == 0, "push 1");
    const float bad[4] = {5, 5, 4, 9};
    CHECK(sharp_pdiff_seed(d, 0, bad) == IC_E_ARG, "seed box");
    CHECK(sharp_pdiff_seed(d, 0, seed) == 0, "seed");
    CHECK(sharp_pdiff_get(d, nullptr, nullptr, nullptr) == IC_E_ARG, "get before finish");
    CHECK(sharp_pdiff_finish(d, &in3) == 0, "finish 2 frames");
    CHECK(t_pdiff_push(d, fr[2].data(), w, h, w, nullptr, nullptr, 0, 0, 0) == IC_E_ARG, "push after finish");
    sharp_pdiff_close(d);
    sharp_pdiff_close(nullptr);
    sharp_pdiff_params_default(nullptr);

    // chroma: the patch has its own mean Cb / Cr
    {
        std::vector<uint8_t> cb((size_t)(w / 2) * (h / 2), 100), cr((size_t)(w / 2) * (h / 2), 150);
        for (int y = py / 2; y < (py + ps) / 2; y++)
            for (int x = px / 2; x < (px + ps) / 2; x++) {
                cb[(size_t)y * (w / 2) + x] = 200;
                cr[(size_t)y * (w / 2) + x] = 60;
            }
        sharp_pdiff_open(w, h, &p, &d);
        for (auto &f : fr) t_pdiff_push(d, f.data(), w, h, w, cb.data(), cr.data(), w / 2, h / 2, w / 2);
        sharp_pdiff_finish(d, &info);
        B.resize(info.blobs);
        sharp_pdiff_get(d, nullptr, B.data(), nullptr);
        bool any = false;
        for (const auto &b : B)
            if (b.has_feat) {
                any = true;
                CHECK(b.feat[0] > 130 && b.feat[1] < 135, "feat %.0f %.0f", b.feat[0], b.feat[1]);
            }
        CHECK(any, "no features");
        sharp_pdiff_close(d);
    }

    // thread counts: threads 1 and 4 (and the auto default) give the same bytes, with maps and residuals kept
    {
        sharp_pdiff_params tp = p;
        tp.keep_maps = 2;
        std::vector<std::vector<unsigned char>> dumps;
        const int counts[3] = {1, 4, -1}; // -1: never call sharp_pdiff_threads (auto)
        for (int k = 0; k < 3; k++) {
            sharp_pdiff *dt = nullptr;
            CHECK(sharp_pdiff_open(w, h, &tp, &dt) == 0, "open threads");
            if (counts[k] >= 0) CHECK(sharp_pdiff_threads(dt, counts[k]) == IC_OK, "threads %d", counts[k]);
            for (auto &f : fr) t_pdiff_push(dt, f.data(), w, h, w, nullptr, nullptr, 0, 0, 0);
            sharp_pdiff_seed(dt, 2, seed);
            sharp_pdiff_info it;
            CHECK(sharp_pdiff_finish(dt, &it) == 0, "finish threads");
            std::vector<sharp_pdiff_frame> TF(it.frames);
            std::vector<sharp_pdiff_blob> TB(it.blobs);
            std::vector<sharp_pdiff_target> TT((size_t)it.targets * it.frames);
            CHECK(sharp_pdiff_get(dt, TF.data(), TB.data(), TT.empty() ? nullptr : TT.data()) == 0, "get threads");
            std::vector<unsigned char> bytes;
            auto add_bytes = [&](const void *a, size_t n) {
                bytes.insert(bytes.end(), (const unsigned char *)a, (const unsigned char *)a + n);
            };
            add_bytes(TF.data(), TF.size() * sizeof(TF[0]));
            add_bytes(TB.data(), TB.size() * sizeof(TB[0]));
            add_bytes(TT.data(), TT.size() * sizeof(TT[0]));
            std::vector<float> r((size_t)w * h);
            std::vector<unsigned char> m((size_t)it.map_w * it.map_h);
            for (int f = 0; f < it.frames; f++) {
                CHECK(t_pdiff_residual(dt, f, r.data(), w, h, w) == 0, "residual threads");
                CHECK(t_pdiff_map(dt, f, m.data(), it.map_w, it.map_h, it.map_w) == 0, "map threads");
                add_bytes(r.data(), r.size() * sizeof(float));
                add_bytes(m.data(), m.size());
            }
            sharp_pdiff_close(dt);
            dumps.push_back(bytes);
        }
        CHECK(!dumps[0].empty() && dumps[0] == dumps[1], "threads 1 and 4 differ");
        CHECK(dumps[0] == dumps[2], "threads 1 and auto differ");
        sharp_pdiff *de = nullptr;
        sharp_pdiff_open(w, h, &p, &de);
        CHECK(sharp_pdiff_threads(de, -1) == IC_OK, "threads -1 = auto");
        CHECK(sharp_pdiff_threads(de, 65) == IC_E_ARG, "threads 65");
        CHECK(sharp_pdiff_threads(nullptr, 1) == IC_E_ARG, "threads null");
        sharp_pdiff_close(de);
    }

    // sessions are independent: a session that other work on its thread interleaves with (a second session, a larger
    // frame, a Block Vectors call that uses the same phase-correlation scratch, a push from another thread) gives the
    // frames it gives alone, bit for bit
    {
        const std::vector<std::vector<uint8_t>> &a = fr;
        const int w2 = 400, h2 = 300, ww2 = w2 + SX * 8, wh2 = h2 + SY * 8; // a larger second burst
        const std::vector<uint8_t> wd2 = world(ww2, wh2);
        std::vector<std::vector<uint8_t>> b;
        for (int f = 0; f < NF; f++) b.push_back(frame(wd2, ww2, w2, h2, f, 150, 100, 48, pt, true));
        std::vector<uint8_t> mh_a((size_t)256 * 256), mh_b((size_t)256 * 256);
        for (size_t i = 0; i < mh_a.size(); i++) mh_a[i] = (uint8_t)urand(), mh_b[i] = (uint8_t)urand();

        auto frames_of = [&](sharp_pdiff *d) {
            sharp_pdiff_info in;
            std::vector<sharp_pdiff_frame> out;
            if (sharp_pdiff_finish(d, &in) == IC_OK) {
                out.resize(in.frames);
                sharp_pdiff_get(d, out.data(), nullptr, nullptr);
            }
            sharp_pdiff_close(d);
            return out;
        };
        auto same = [](const std::vector<sharp_pdiff_frame> &x, const std::vector<sharp_pdiff_frame> &y) {
            return !x.empty() && x.size() == y.size() && !memcmp(x.data(), y.data(), x.size() * sizeof x[0]);
        };
        auto open = [&](int w_, int h_) {
            sharp_pdiff *d = nullptr;
            sharp_pdiff_open(w_, h_, &p, &d);
            sharp_pdiff_threads(d, 1);
            return d;
        };
        auto alone = [&](const std::vector<std::vector<uint8_t>> &v, int w_, int h_) {
            sharp_pdiff *d = open(w_, h_);
            for (auto &f : v) t_pdiff_push(d, f.data(), w_, h_, w_, nullptr, nullptr, 0, 0, 0);
            return frames_of(d);
        };
        const auto ref_a = alone(a, w, h), ref_b = alone(b, w2, h2);
        CHECK(!ref_a.empty() && !ref_b.empty(), "solo sessions ran");

        sharp_pdiff *x = open(w, h), *y = open(w2, h2); // two sessions, one thread, the second larger
        sharp_mh_params mp;
        sharp_mh_params_default(&mp);
        sharp_mh_info mi;
        memset(&mi, 0, sizeof mi);
        t_motion_mh(mh_a.data(), mh_b.data(), 256, 256, 256, &mp, nullptr, nullptr, nullptr, nullptr, &mi);
        std::vector<float> mvx((size_t)mi.nx * mi.ny), mvy(mvx.size()), mnc(mvx.size());
        std::vector<int8_t> mhy(mvx.size());
        for (int f = 0; f < NF; f++) {
            t_pdiff_push(x, a[f].data(), w, h, w, nullptr, nullptr, 0, 0, 0);
            t_pdiff_push(y, b[f].data(), w2, h2, w2, nullptr, nullptr, 0, 0, 0);
            t_motion_mh(mh_a.data(), mh_b.data(), 256, 256, 256, &mp, mvx.data(), mvy.data(), mnc.data(), mhy.data(),
                        &mi); // runs pc_peaks on this thread's scratch
        }
        CHECK(same(frames_of(x), ref_a), "interleaved session X (same thread) differs from alone");
        CHECK(same(frames_of(y), ref_b), "interleaved session Y (larger frames) differs from alone");

        sharp_pdiff *z = open(w, h); // one session, each push on a new thread, other work on this thread in between
        for (int f = 0; f < NF; f++) {
            std::thread([&] { t_pdiff_push(z, a[f].data(), w, h, w, nullptr, nullptr, 0, 0, 0); }).join();
            alone(b, w2, h2);
        }
        CHECK(same(frames_of(z), ref_a), "session pushed from several threads differs from alone");
    }

    // time at 2048 x 1366
    {
        const int W = 2048, H = 1366, N = 6, WW = W + SX * 8, WH = H + SY * 8;
        const std::vector<uint8_t> big = world(WW, WH);
        std::vector<uint8_t> ptb = world(256, 256);
        std::vector<std::vector<uint8_t>> bf;
        for (int f = 0; f < N; f++) bf.push_back(frame(big, WW, W, H, f, 900, 500, 256, ptb, true));
        sharp_pdiff *dd = nullptr;
        if (sharp_pdiff_open(W, H, &p, &dd) == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            for (auto &f : bf) t_pdiff_push(dd, f.data(), W, H, W, nullptr, nullptr, 0, 0, 0);
            sharp_pdiff_info in4;
            sharp_pdiff_finish(dd, &in4);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            printf("2048x1366: %.1f ms per frame (pan %.1f resid %.1f blobs %.1f assoc %.1f ms total)\n", ms / N,
                   in4.ms_pan, in4.ms_resid, in4.ms_blobs, in4.ms_assoc);
            sharp_pdiff_close(dd);
        }
    }

    if (fails) {
        printf("%d failures\n", fails);
        return 1;
    }
    printf("pdiff_test OK\n");
    return 0;
}
