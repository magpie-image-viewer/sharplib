/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The luma crop decoder (src/jpeg_luma_core.cpp, float and 8-bit outputs) against turbojpeg: identical pixels for crops anywhere in
 * synthetic JPEGs of several subsamplings, qualities and restart settings, including images large
 * enough for the multi-chain parse of the rows above the crop, and for 1 to 4 chains. Also checks
 * that truncated or corrupted streams return an error or decode without crashing. */
#include "internal.h"
#include <turbojpeg.h>
#include <cstdio>
#include <cstdlib>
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

static uint32_t rng = 1u;
static uint32_t urand()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

/* textured colour image: gradients, blobs and noise, so the entropy-coded data is dense */
static std::vector<uint8_t> image(int W, int H)
{
    std::vector<uint8_t> a((size_t)W * H * 3);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint8_t *p = &a[((size_t)y * W + x) * 3];
            const int t = ((x / 13 + y / 17) % 3 == 0) ? 60 : 0;
            p[0] = (uint8_t)((x * 255 / W + t + (urand() % 40)) & 255);
            p[1] = (uint8_t)((y * 255 / H + (urand() % 30)) & 255);
            p[2] = (uint8_t)(((x + y) & 255) ^ (urand() % 20));
        }
    return a;
}

static std::vector<uint8_t> encode(const std::vector<uint8_t> &img, int W, int H, int subsamp, int quality,
                                   int restart_rows, bool gray)
{
    tjhandle h = tj3Init(TJINIT_COMPRESS);
    tj3Set(h, TJPARAM_SUBSAMP, gray ? TJSAMP_GRAY : subsamp);
    tj3Set(h, TJPARAM_QUALITY, quality);
    tj3Set(h, TJPARAM_RESTARTROWS, restart_rows);
    unsigned char *buf = nullptr;
    size_t size = 0;
    std::vector<uint8_t> out;
    if (tj3Compress8(h, img.data(), W, 0, H, TJPF_RGB, &buf, &size) == 0) out.assign(buf, buf + size);
    tj3Free(buf);
    tj3Destroy(h);
    return out;
}

static std::vector<uint8_t> turbo_gray(const std::vector<uint8_t> &j, int W, int H)
{
    tjhandle h = tj3Init(TJINIT_DECOMPRESS);
    std::vector<uint8_t> g((size_t)W * H);
    if (tj3DecompressHeader(h, j.data(), j.size()) < 0 ||
        tj3Decompress8(h, j.data(), j.size(), g.data(), W, TJPF_GRAY) < 0)
        g.clear();
    tj3Destroy(h);
    return g;
}

/* the luma decode of [x0, x1) x [y0, y1) equals turbojpeg's; returns the number of differing pixels */
static long crop_diff(const std::vector<uint8_t> &j, const std::vector<uint8_t> &ref, int W, int x0, int y0, int x1,
                      int y1, int *rc)
{
    std::vector<float> out((size_t)(x1 - x0) * (y1 - y0), -1.0f);
    *rc = sharp::jpeg_luma_crop(j.data(), j.size(), x0, y0, x1, y1, out.data());
    if (*rc) return -1;
    long n = 0;
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++)
            n += out[(size_t)(y - y0) * (x1 - x0) + (x - x0)] != (float)ref[(size_t)y * W + x];
    return n;
}

/* the same for the 8-bit decode into rows of a wider buffer: identical pixels, and the padding at the
 * end of each row is left alone */
static long crop_diff_u8(const std::vector<uint8_t> &j, const std::vector<uint8_t> &ref, int W, int x0, int y0, int x1,
                         int y1, int *rc)
{
    const ptrdiff_t os = (ptrdiff_t)(x1 - x0) + 13;
    std::vector<uint8_t> out((size_t)os * (y1 - y0), 0xA5);
    *rc = sharp::jpeg_luma_crop_u8(j.data(), j.size(), x0, y0, x1, y1, out.data(), os);
    if (*rc) return -1;
    long n = 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *o = &out[(size_t)(y - y0) * os];
        for (int x = x0; x < x1; x++) n += o[x - x0] != ref[(size_t)y * W + x];
        for (ptrdiff_t x = x1 - x0; x < os; x++) n += o[x] != 0xA5;
    }
    return n;
}

int main()
{
    struct Case {
        int W, H, subsamp, quality, restart;
        bool gray;
    } cases[] = {
        {640, 480, TJSAMP_422, 92, 0, false},   {641, 479, TJSAMP_420, 75, 0, false},
        {320, 240, TJSAMP_444, 98, 0, false},   {333, 211, TJSAMP_422, 90, 0, true},
        {640, 480, TJSAMP_422, 92, 3, false},   {500, 300, TJSAMP_420, 85, 1, false},
        {3072, 2048, TJSAMP_422, 95, 0, false}, /* large: exercises the multi-chain parse */
        {2048, 1536, TJSAMP_444, 90, 0, false},
    };
    for (const Case &c : cases) {
        rng = 99u + (uint32_t)c.W;
        const std::vector<uint8_t> img = image(c.W, c.H);
        const std::vector<uint8_t> j = encode(img, c.W, c.H, c.subsamp, c.quality, c.restart, c.gray);
        CHECK(!j.empty(), "encode %dx%d", c.W, c.H);
        if (j.empty()) continue;
        const std::vector<uint8_t> ref = turbo_gray(j, c.W, c.H);
        CHECK(!ref.empty(), "turbojpeg decode %dx%d", c.W, c.H);
        if (ref.empty()) continue;
        int W = 0, H = 0;
        CHECK(sharp::jpeg_luma_size(j.data(), j.size(), &W, &H) == 0 && W == c.W && H == c.H, "size %dx%d", c.W, c.H);
        const int crops[][4] = {
            {0, 0, c.W, c.H},
            {1, 1, 9, 9},
            {c.W / 3, c.H / 2, c.W / 3 + 97, c.H / 2 + 61},
            {c.W - 50, c.H - 40, c.W, c.H},
            {5, c.H - 17, c.W - 3, c.H - 1},
            {c.W / 2, c.H * 3 / 4, c.W / 2 + 200, c.H * 3 / 4 + 100},
        };
        for (const auto &bc : crops) {
            const int b[4] = {bc[0], bc[1], bc[2] < c.W ? bc[2] : c.W, bc[3] < c.H ? bc[3] : c.H};
            int rc;
            const long n = crop_diff(j, ref, c.W, b[0], b[1], b[2], b[3], &rc);
            CHECK(rc == 0 && n == 0, "%dx%d samp %d q %d rst %d gray %d crop %d,%d,%d,%d: rc %d, %ld px differ", c.W,
                  c.H, c.subsamp, c.quality, c.restart, (int)c.gray, b[0], b[1], b[2], b[3], rc, n);
            const long n8 = crop_diff_u8(j, ref, c.W, b[0], b[1], b[2], b[3], &rc);
            CHECK(rc == 0 && n8 == 0, "u8 %dx%d samp %d crop %d,%d,%d,%d: rc %d, %ld px differ", c.W, c.H, c.subsamp,
                  b[0], b[1], b[2], b[3], rc, n8);
        }
        {
            uint8_t px[4];
            CHECK(sharp::jpeg_luma_crop_u8(j.data(), j.size(), 0, 0, 4, 1, px, 3) != 0, "u8 short stride accepted");
        }
        /* truncated and corrupted streams: an error code or some output, never a crash */
        std::vector<uint8_t> t(j.begin(), j.begin() + (long)j.size() * 2 / 3);
        std::vector<float> out((size_t)c.W * c.H);
        sharp::jpeg_luma_crop(t.data(), t.size(), 0, 0, c.W, c.H, out.data());
        std::vector<uint8_t> k = j;
        for (size_t i = k.size() / 3; i < k.size() - 2; i += 97) k[i] ^= (uint8_t)(1 + urand() % 255);
        sharp::jpeg_luma_crop(k.data(), k.size(), 0, c.H / 2, c.W, c.H, out.data());
    }
    printf("%s\n", fails ? "jpeg_test: FAILED" : "jpeg_test: all passed");
    return fails ? 1 : 0;
}
