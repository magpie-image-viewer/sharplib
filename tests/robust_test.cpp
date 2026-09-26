/* Robustness tests of the C ABI: thread safety of the model and ISA state, hostile inputs.
 *
 *   robust_test threads   concurrent first calls (ISA detection), measurements racing sharp_model_set
 *
 * Each section is its own ctest entry; run the "threads" one under ThreadSanitizer to check the races. */
#include "sharp.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static std::atomic<int> fails{0};
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint32_t lcg(uint32_t &s) { s = s * 1664525u + 1013904223u; return s >> 8; }

/* a small textured test image: blobs and stripes plus noise */
static std::vector<uint8_t> scene(int W, int H, uint32_t seed)
{
    std::vector<uint8_t> a((size_t)W * H);
    uint32_t s = seed;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int v = 90 + ((x / 9 + y / 13) % 4 == 0 ? 110 : 0) + ((x - W / 2) * (x - W / 2) + (y - H / 2) * (y - H / 2) < 60 * 60 ? 40 : 0);
            v += (int)(lcg(s) % 9) - 4;
            a[(size_t)y * W + x] = (uint8_t)std::min(255, std::max(0, v));
        }
    return a;
}

static bool same_model(const sharp_model &a, const sharp_model &b) { return !memcmp(&a, &b, sizeof a); }

/* ---------------------------------------------------------------- threads */
static void test_threads()
{
    /* first calls from many threads at once: the ISA detection must run once, without a data race */
    {
        std::atomic<int> go{0};
        std::vector<std::thread> th;
        std::vector<int> got(8, -2);
        for (int i = 0; i < 8; i++)
            th.emplace_back([&, i] {
                while (!go.load()) std::this_thread::yield();
                got[i] = sharp_isa_available(SHARP_ISA_AVX2) * 10 + sharp_get_isa();
            });
        go.store(1);
        for (auto &t : th) t.join();
        for (int i = 1; i < 8; i++) CHECK(got[i] == got[0], "thread %d saw isa state %d, thread 0 %d", i, got[i], got[0]);
    }
    /* measurements and sharp_model_get racing sharp_model_set: every result must come from one whole model */
    {
        const int W = 400, H = 360;
        const auto img = scene(W, H, 7u);
        const int box[4] = {40, 40, 360, 320};
        sharp_model def, leg;
        sharp_model_default(&def);
        sharp_model_legacy(&leg);
        sharp_features ref;
        CHECK(sharp_measure_u8(img.data(), W, H, W, box, 1600.0f, &ref) == SHARP_OK, "reference measure");
        sharp_features fd = ref, fl = ref;
        sharp_model_set(&def);
        sharp_classify(&fd, 1600.0f);
        sharp_model_set(&leg);
        sharp_classify(&fl, 1600.0f);
        sharp_model_set(&def);
        std::atomic<int> stop{0};
        std::thread setter([&] {
            for (int k = 0; !stop.load(); k++) sharp_model_set((k & 1) ? &leg : &def);
        });
        std::vector<std::thread> th;
        for (int t = 0; t < 4; t++)
            th.emplace_back([&] {
                for (int k = 0; k < 12; k++) {
                    sharp_features f;
                    CHECK(sharp_measure_u8(img.data(), W, H, W, box, 1600.0f, &f) == SHARP_OK, "measure in thread");
                    const bool ok = (f.p_sharp == fd.p_sharp && f.band == fd.band) || (f.p_sharp == fl.p_sharp && f.band == fl.band);
                    CHECK(ok, "p_sharp %g band %d is neither model's (%g / %g)", f.p_sharp, f.band, fd.p_sharp, fl.p_sharp);
                    for (int j = 0; j < 50; j++) {
                        sharp_model m;
                        sharp_model_get(&m);
                        CHECK(same_model(m, def) || same_model(m, leg), "torn model read");
                    }
                }
            });
        for (auto &t : th) t.join();
        stop.store(1);
        setter.join();
        sharp_model_set(&def);
    }
}

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "all";
    const bool all = !strcmp(what, "all");
    if (all || !strcmp(what, "threads")) test_threads();
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails.load());
    return fails ? 1 : 0;
}
