/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of Block Vectors (src/motion.cpp: sharp_motion_mh): a synthetic burst pair with a known background
 * shift and a held subject (a patch that does not move) gives the known shift as the dominant hypothesis,
 * the zero hypothesis on the patch blocks, and the background shift in the background blocks; a flipped view
 * (negative stride) gives the same result; the default parameters are the documented ones; hostile arguments
 * return an error and never read out of bounds. Prints the time per pair at 2048 x 1366 (no assertion).
 * Run it under -fsanitize=address,undefined as well. */
#include "abi_compat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

static uint32_t rng = 11u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

/* a smooth random scene with noise (sinusoids with several frequencies), 0..255 */
static std::vector<uint8_t> scene(int w, int h)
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

/* the pair: the scene seen through two windows, B's window moved by (-sx, -sy) so that content moves by
 * (+sx, +sy) from A to B; a square patch of side `ps` at (px, py) is copied from A into B, a subject held
 * still by the pan */
struct Pair {
    int w, h;
    std::vector<uint8_t> a, b;
};
static Pair make_pair(int w, int h, int sx, int sy, int px, int py, int ps)
{
    const int margin = 64, W = w + 2 * margin, H = h + 2 * margin;
    std::vector<uint8_t> sc = scene(W, H);
    Pair p;
    p.w = w;
    p.h = h;
    p.a.resize((size_t)w * h);
    p.b.resize((size_t)w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            p.a[(size_t)y * w + x] = sc[(size_t)(y + margin) * W + x + margin];
            p.b[(size_t)y * w + x] = sc[(size_t)(y + margin - sy) * W + x + margin - sx];
        }
    if (ps > 0)
        for (int y = py; y < py + ps; y++)
            for (int x = px; x < px + ps; x++) p.b[(size_t)y * w + x] = p.a[(size_t)y * w + x];
    return p;
}

int main()
{
    CHECK(sharp_motion_version() == SHARP_MOTION_VERSION, "version %d", sharp_motion_version());
    sharp_mh_params d;
    std::memset(&d, 0, sizeof d);
    sharp_mh_params_default(&d);
    CHECK(d.block == 24 && d.step == 12 && d.hyps == 3 && d.jitter == 1 && d.ncc_min == 0.5f && d.margin == 0.15f,
          "defaults");

    /* ---- a known background shift and a held subject ---- */
    const int W = 1024, H = 684, SX = 24, SY = -10, PX = 400, PY = 300, PS = 160;
    Pair p = make_pair(W, H, SX, SY, PX, PY, PS);
    sharp_mh_info info;
    std::memset(&info, 0, sizeof info);
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, nullptr, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_OK,
          "grid query");
    const int nx = info.nx, ny = info.ny;
    CHECK(nx == (W / 2 - 24) / 12 + 1 && ny == (H / 2 - 24) / 12 + 1, "grid %d x %d", nx, ny);
    CHECK(info.grid_step == 24.f && info.block == 48 && info.grid_x0 == 24.f, "grid geometry");
    std::vector<float> vx((size_t)nx * ny), vy(vx.size()), ncc(vx.size());
    std::vector<int8_t> hyp(vx.size());
    int rc =
        sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, nullptr, vx.data(), vy.data(), ncc.data(), hyp.data(), &info);
    CHECK(rc == SHARP_OK, "rc %d", rc);
    CHECK(info.nx == nx && info.ny == ny, "grid changed");
    CHECK(info.dom >= 0 && info.dom < info.nh, "dom %d of %d", info.dom, info.nh);
    CHECK(info.hyp_dx[info.dom] == SX && info.hyp_dy[info.dom] == SY, "dominant hypothesis (%d, %d), want (%d, %d)",
          info.hyp_dx[info.dom], info.hyp_dy[info.dom], SX, SY);
    int zero = -1;
    for (int i = 0; i < info.nh; i++)
        if (info.hyp_dx[i] == 0 && info.hyp_dy[i] == 0) zero = i;
    CHECK(zero >= 0, "the zero hypothesis is missing");
    int bg_ok = 0, bg_n = 0, fg_ok = 0, fg_n = 0;
    for (int by = 0; by < ny; by++)
        for (int bx = 0; bx < nx; bx++) {
            const size_t i = (size_t)by * nx + bx;
            const float cx = info.grid_x0 + bx * info.grid_step, cy = info.grid_y0 + by * info.grid_step;
            const float half = info.block / 2.f;
            const bool inside = cx - half >= PX && cx + half <= PX + PS && cy - half >= PY && cy + half <= PY + PS;
            const bool outside =
                cx + half < PX - 8 || cx - half > PX + PS + 8 || cy + half < PY - 8 || cy - half > PY + PS + 8;
            /* blocks that leave the frame under the background shift are not testable: skip them */
            const bool leaves = cx - half + SX < 0 || cx + half + SX > W || cy - half + SY < 0 || cy + half + SY > H;
            if (inside) {
                fg_n++;
                if (hyp[i] == zero && hyp[i] != info.dom && vx[i] == 0.f && vy[i] == 0.f && ncc[i] > 0.9f) fg_ok++;
            } else if (outside && !leaves) {
                bg_n++;
                if (hyp[i] == info.dom && vx[i] == (float)SX && vy[i] == (float)SY && ncc[i] > 0.9f) bg_ok++;
            }
        }
    CHECK(fg_n >= 4 && fg_ok == fg_n, "subject blocks held at zero: %d of %d", fg_ok, fg_n);
    CHECK(bg_n >= 100 && bg_ok >= bg_n * 98 / 100, "background blocks at the known shift: %d of %d", bg_ok, bg_n);
    CHECK(info.fg >= fg_n && info.fg <= fg_n + 40, "foreground blocks %d (patch blocks %d)", info.fg, fg_n);
    printf("background (%d, %d) found; %d of %d background blocks, %d of %d subject blocks, grid %d x %d, %.1f ms\n",
           info.hyp_dx[info.dom], info.hyp_dy[info.dom], bg_ok, bg_n, fg_ok, fg_n, nx, ny, info.ms);

    /* ---- determinism and a flipped view (negative stride) ---- */
    std::vector<float> vx2(vx.size()), vy2(vx.size());
    std::vector<int8_t> hyp2(vx.size());
    sharp_mh_info info2;
    rc =
        sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, nullptr, vx2.data(), vy2.data(), nullptr, hyp2.data(), &info2);
    CHECK(rc == SHARP_OK && vx2 == vx && vy2 == vy && hyp2 == hyp, "a second run differs");
    std::vector<uint8_t> fa((size_t)W * H), fb((size_t)W * H);
    for (int y = 0; y < H; y++) {
        std::memcpy(&fa[(size_t)(H - 1 - y) * W], &p.a[(size_t)y * W], W);
        std::memcpy(&fb[(size_t)(H - 1 - y) * W], &p.b[(size_t)y * W], W);
    }
    rc = sharp_motion_mh(fa.data() + (size_t)(H - 1) * W, fb.data() + (size_t)(H - 1) * W, W, H, -W, nullptr,
                         vx2.data(), vy2.data(), nullptr, hyp2.data(), &info2);
    CHECK(rc == SHARP_OK && vx2 == vx && vy2 == vy && hyp2 == hyp, "negative stride differs (rc %d)", rc);
    /* a row stride wider than the image */
    std::vector<uint8_t> wa((size_t)(W + 17) * H), wb((size_t)(W + 17) * H);
    for (int y = 0; y < H; y++) {
        std::memcpy(&wa[(size_t)y * (W + 17)], &p.a[(size_t)y * W], W);
        std::memcpy(&wb[(size_t)y * (W + 17)], &p.b[(size_t)y * W], W);
    }
    rc = sharp_motion_mh(wa.data(), wb.data(), W, H, W + 17, nullptr, vx2.data(), vy2.data(), nullptr, nullptr, &info2);
    CHECK(rc == SHARP_OK && vx2 == vx && vy2 == vy, "wide stride differs (rc %d)", rc);

    /* ---- no subject, an odd frame size: the shift is still found ---- */
    Pair q = make_pair(641, 483, -18, 14, 0, 0, 0);
    sharp_mh_info qi;
    rc = sharp_motion_mh(q.a.data(), q.b.data(), 641, 483, 641, nullptr, nullptr, nullptr, nullptr, nullptr, &qi);
    CHECK(rc == SHARP_OK, "odd size grid query");
    std::vector<float> qx((size_t)qi.nx * qi.ny), qy(qx.size());
    rc = sharp_motion_mh(q.a.data(), q.b.data(), 641, 483, 641, nullptr, qx.data(), qy.data(), nullptr, nullptr, &qi);
    CHECK(rc == SHARP_OK && qi.hyp_dx[qi.dom] == -18 && qi.hyp_dy[qi.dom] == 14, "odd size: (%d, %d)",
          qi.hyp_dx[qi.dom], qi.hyp_dy[qi.dom]);

    /* ---- hostile arguments ---- */
    std::vector<float> o(4096);
    std::vector<uint8_t> small(40 * 40, 100);
    CHECK(sharp_motion_mh(nullptr, p.b.data(), W, H, W, nullptr, o.data(), o.data(), nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "null a");
    CHECK(sharp_motion_mh(p.a.data(), nullptr, W, H, W, nullptr, o.data(), o.data(), nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "null b");
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) ==
              SHARP_E_ARG,
          "null info");
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), 0, H, W, nullptr, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "zero width");
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W - 1, nullptr, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "stride below the width");
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, nullptr, o.data(), nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "vx without vy");
    CHECK(sharp_motion_mh(small.data(), small.data(), 40, 40, 40, nullptr, o.data(), o.data(), nullptr, nullptr,
                          &info) == SHARP_E_SMALL,
          "frame smaller than two blocks");
    sharp_mh_params bad = d;
    bad.block = 3;
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, &bad, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "block 3");
    bad = d;
    bad.step = 0;
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, &bad, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "step 0");
    bad = d;
    bad.hyps = SHARP_MH_MAX_HYP;
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, &bad, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "too many hypotheses");
    bad = d;
    bad.ncc_min = NAN;
    CHECK(sharp_motion_mh(p.a.data(), p.b.data(), W, H, W, &bad, nullptr, nullptr, nullptr, nullptr, &info) ==
              SHARP_E_ARG,
          "NaN ncc_min");
    /* flat frames: nothing testable, no crash */
    std::vector<uint8_t> flat((size_t)256 * 256, 77);
    sharp_mh_info fi;
    std::vector<float> fx(400), fy(400);
    std::vector<int8_t> fh(400);
    rc = sharp_motion_mh(flat.data(), flat.data(), 256, 256, 256, nullptr, nullptr, nullptr, nullptr, nullptr, &fi);
    CHECK(rc == SHARP_OK && (size_t)fi.nx * fi.ny <= 400, "flat grid");
    rc = sharp_motion_mh(flat.data(), flat.data(), 256, 256, 256, nullptr, fx.data(), fy.data(), nullptr, fh.data(),
                         &fi);
    bool all_bad = rc == SHARP_OK;
    for (int i = 0; i < fi.nx * fi.ny; i++) all_bad = all_bad && fh[i] == -1;
    CHECK(all_bad && fi.ok == 0 && fi.fg == 0, "flat frames are not testable");

    /* ---- time per pair at the spike's resolution (2048 x 1366) ---- */
    Pair big = make_pair(2048, 1366, 20, -8, 800, 600, 320);
    sharp_mh_info bi;
    sharp_motion_mh(big.a.data(), big.b.data(), 2048, 1366, 2048, nullptr, nullptr, nullptr, nullptr, nullptr, &bi);
    std::vector<float> bx((size_t)bi.nx * bi.ny), by(bx.size());
    std::vector<double> ts;
    for (int r = 0; r < 7; r++) {
        auto t0 = std::chrono::steady_clock::now();
        rc = sharp_motion_mh(big.a.data(), big.b.data(), 2048, 1366, 2048, nullptr, bx.data(), by.data(), nullptr,
                             nullptr, &bi);
        ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        CHECK(rc == SHARP_OK, "big rc %d", rc);
    }
    std::sort(ts.begin(), ts.end());
    CHECK(bi.hyp_dx[bi.dom] == 20 && bi.hyp_dy[bi.dom] == -8, "big: (%d, %d)", bi.hyp_dx[bi.dom], bi.hyp_dy[bi.dom]);
    printf("2048 x 1366 pair: median %.1f ms, min %.1f ms (7 runs), grid %d x %d\n", ts[3], ts[0], bi.nx, bi.ny);

    if (fails) {
        printf("%d check(s) failed\n", fails);
        return 1;
    }
    printf("motion_test: ok\n");
    return 0;
}
