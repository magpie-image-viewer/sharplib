/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of Point Trails and Motion Blobs (src/klt_core.cpp: sharp_klt_*): a synthetic burst panned by a large shift per
 * frame gives the shift as the background step and no blob; the same burst with a patch held still by the pan gives a
 * blob on the patch in every frame with one id (held = 1); a still background with a patch that moves gives a blob
 * moving with the patch and a zero background; the default parameters are the documented ones; hostile arguments
 * return an error and never read out of bounds. Prints the time per frame at 2048 x 1366 (no assertion).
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


static const int NF = 6;

/* a burst: world texture seen through a window panned by (sx, sy) per frame; a square patch of side ps with its own texture
 * kept at (px, py) (held) or moved by (mx, my) per frame (ps = 0: none) */
static std::vector<std::vector<uint8_t>> burst(int w, int h, int sx, int sy, int ps, int px, int py, int mx, int my)
{
    const int margin = 64;
    const int W = w + 2 * margin + NF * (std::abs(sx) + 1), H = h + 2 * margin + NF * (std::abs(sy) + 1);
    std::vector<uint8_t> world = scene(W, H);
    std::vector<uint8_t> sub = scene(ps > 0 ? ps : 8, ps > 0 ? ps : 8);
    std::vector<std::vector<uint8_t>> fr(NF);
    for (int f = 0; f < NF; f++) {
        fr[f].resize((size_t)w * h);
        // content moves by (+sx, +sy) between frames: the window moves by (-sx, -sy)
        const int wx = margin + (NF - 1 - f) * std::abs(sx) * (sx >= 0 ? 1 : 0) + f * std::abs(sx) * (sx < 0 ? 1 : 0);
        const int wy = margin + (NF - 1 - f) * std::abs(sy) * (sy >= 0 ? 1 : 0) + f * std::abs(sy) * (sy < 0 ? 1 : 0);
        for (int y = 0; y < h; y++) std::memcpy(&fr[f][(size_t)y * w], &world[(size_t)(y + wy) * W + wx], w);
        if (ps > 0) {
            const int qx = px + f * mx, qy = py + f * my;
            for (int y = 0; y < ps; y++)
                for (int x = 0; x < ps; x++)
                    if (qx + x >= 0 && qx + x < w && qy + y >= 0 && qy + y < h)
                        fr[f][(size_t)(qy + y) * w + qx + x] = sub[(size_t)y * ps + x];
        }
    }
    return fr;
}

struct Out {
    int rc = 0;
    sharp_klt_info info{};
    std::vector<sharp_klt_step> st;
    std::vector<sharp_klt_blob> bl;
    std::vector<int32_t> lab;
};
static Out run(const std::vector<std::vector<uint8_t>> &fr, int w, int h, const sharp_klt_params *p,
               double *ms = nullptr)
{
    Out o;
    sharp_klt *k = nullptr;
    o.rc = sharp_klt_open(w, h, p, &k);
    if (o.rc) return o;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto &f : fr) {
        o.rc = sharp_klt_push(k, f.data(), w);
        if (o.rc) break;
    }
    if (!o.rc) o.rc = sharp_klt_finish(k, &o.info);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!o.rc) {
        std::vector<float> x((size_t)o.info.tracks * o.info.frames), y(x.size()), r(x.size());
        o.lab.resize(x.size());
        o.st.resize(o.info.frames - 1);
        o.bl.resize(o.info.blobs);
        o.rc = sharp_klt_get(k, x.data(), y.data(), r.data(), o.lab.data(), o.st.data(), o.bl.data());
    }
    sharp_klt_close(k);
    return o;
}

int main()
{
    sharp_klt_params dp;
    sharp_klt_params_default(&dp);
    CHECK(sharp_klt_version() == SHARP_KLT_VERSION, "version");
    CHECK(dp.reduce == 2 && dp.cell == 32 && dp.win == 15 && dp.levels == 4 && dp.seeds == 3 && dp.hwin == 2 &&
              dp.min_pts == 3,
          "defaults");

    // The defaults are loose, tuned on real camera bursts where subjects are small and deform. The synthetic
    // bursts are noise-like and exact, so a loose residual limit would accept wrong matches there; the tests use
    // strict values instead.
    sharp_klt_params sp = dp;
    sp.cell = 48;
    sp.min_eig = 30.f;
    sp.fb_max = 1.f;
    sp.res_max = 14.f;
    sp.min_steps = 2;
    sp.vmin = 3.f;
    sp.min_pts = 4;

    const int w = 1024, h = 768;
    // 1. a large pan, nothing else: the background step is the pan, no blob
    {
        const int sx = 300, sy = -40;
        Out o = run(burst(w, h, sx, sy, 0, 0, 0, 0, 0), w, h, &sp);
        CHECK(o.rc == 0, "pan rc %d", o.rc);
        if (!o.rc) {
            int good = 0;
            for (const auto &s : o.st) good += s.ok && std::fabs(s.bgx - sx) < 1.5f && std::fabs(s.bgy - sy) < 1.5f;
            printf("pan: %d of %d steps recovered, %d blobs\n", good, NF - 1, o.info.blobs);
            CHECK(good == NF - 1, "pan: %d of %d steps recovered (%d, %d)", good, NF - 1, sx, sy);
            CHECK(o.info.blobs == 0, "pan: %d blob records, expected none", o.info.blobs);
        }
    }
    // 2. the same pan with a patch held still: a blob on the patch in every frame, one id, held
    {
        const int sx = 300, sy = -40, px = 400, py = 300, ps = 192;
        Out o = run(burst(w, h, sx, sy, ps, px, py, 0, 0), w, h, &sp);
        CHECK(o.rc == 0, "held rc %d", o.rc);
        if (!o.rc) {
            int hit = 0, id = -1, same = 1, held = 0, wrong = 0;
            for (const auto &b : o.bl) {
                const float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1);
                if (std::fabs(cx - (px + ps / 2)) < ps && std::fabs(cy - (py + ps / 2)) < ps && b.x0 < px + ps &&
                    b.x1 > px && b.y0 < py + ps && b.y1 > py) {
                    hit++;
                    if (id < 0) id = b.id;
                    same &= b.id == id;
                    held += b.held;
                } else wrong++;
            }
            printf("held patch: %d blob frames on the patch, id %d, %d off\n", hit, id, wrong);
            CHECK(hit >= NF - 1, "held: blob on the patch in %d of %d frames", hit, NF);
            CHECK(same, "held: the id changed");
            CHECK(held >= hit - 1, "held: %d of %d blobs flagged held", held, hit);
            CHECK(wrong == 0, "held: %d blobs off the patch", wrong);
        }
    }
    // 3. still background, a patch that moves: a blob with the patch's velocity, background step zero
    {
        const int px = 300, py = 300, ps = 160, mx = 28, my = 6;
        Out o = run(burst(w, h, 0, 0, ps, px, py, mx, my), w, h, &sp);
        CHECK(o.rc == 0, "moving rc %d", o.rc);
        if (!o.rc) {
            int hit = 0, wrong = 0;
            for (const auto &s : o.st)
                CHECK(s.ok && std::fabs(s.bgx) < 1.f && std::fabs(s.bgy) < 1.f, "still: step (%.2f, %.2f)", s.bgx,
                      s.bgy);
            for (const auto &b : o.bl) {
                const float qx = px + b.frame * mx, qy = py + b.frame * my;
                const float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1);
                if (std::fabs(cx - (qx + ps / 2)) < ps && std::fabs(cy - (qy + ps / 2)) < ps) {
                    hit++;
                    CHECK(!b.held, "moving: flagged held");
                    CHECK(std::fabs(b.vx - mx) < 6.f && std::fabs(b.vy - my) < 6.f, "moving: v (%.1f, %.1f)", b.vx,
                          b.vy);
                } else wrong++;
            }
            printf("moving patch: %d blob frames on the patch, %d off\n", hit, wrong);
            CHECK(hit >= NF - 2, "moving: blob on the patch in %d of %d frames", hit, NF);
            CHECK(wrong == 0, "moving: %d blobs off the patch", wrong);
        }
    }
    // 4. hostile arguments
    {
        sharp_klt *k = nullptr;
        CHECK(sharp_klt_open(0, 100, nullptr, &k) == SHARP_E_ARG, "open w 0");
        CHECK(sharp_klt_open(100, 100, nullptr, nullptr) == SHARP_E_ARG, "open null out");
        CHECK(sharp_klt_open(100, 100, nullptr, &k) == SHARP_E_SMALL && !k, "open small");
        sharp_klt_params bad = dp;
        bad.win = 14;
        CHECK(sharp_klt_open(w, h, &bad, &k) == SHARP_E_ARG, "even window");
        bad = dp;
        bad.reduce = 3;
        CHECK(sharp_klt_open(w, h, &bad, &k) == SHARP_E_ARG, "reduce 3");
        bad = dp;
        bad.fb_max = NAN;
        CHECK(sharp_klt_open(w, h, &bad, &k) == SHARP_E_ARG, "nan");
        CHECK(sharp_klt_open(w, h, &dp, &k) == 0 && k, "open");
        std::vector<uint8_t> fr((size_t)w * h, 100);
        CHECK(sharp_klt_push(k, nullptr, w) == SHARP_E_ARG, "push null");
        CHECK(sharp_klt_push(k, fr.data(), w - 1) == SHARP_E_ARG, "push short stride");
        sharp_klt_info in;
        CHECK(sharp_klt_finish(k, &in) == SHARP_E_ARG, "finish with no frame");
        CHECK(sharp_klt_get(k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == SHARP_E_ARG,
              "get before finish");
        CHECK(sharp_klt_push(k, fr.data(), w) == 0 && sharp_klt_push(k, fr.data(), w) == 0, "flat frames");
        CHECK(sharp_klt_finish(k, &in) == 0 && in.frames == 2 && in.blobs == 0, "flat finish");
        CHECK(sharp_klt_push(k, fr.data(), w) == SHARP_E_ARG, "push after finish");
        sharp_klt_close(k);
        sharp_klt_close(nullptr);
    }
    // 5. time per frame at 2048 x 1366 (no assertion)
    {
        const int W = 2048, H = 1366;
        double ms = 0;
        Out o = run(burst(W, H, 700, 0, 0, 0, 0, 0, 0), W, H, nullptr, &ms);
        CHECK(o.rc == 0, "big rc %d", o.rc);
        printf("2048 x 1366 pan 700 px: %.1f ms per frame (%d frames, %d tracks)\n", ms / NF, NF, o.info.tracks);
    }
    if (fails) {
        printf("%d failures\n", fails);
        return 1;
    }
    printf("klt_test OK\n");
    return 0;
}
