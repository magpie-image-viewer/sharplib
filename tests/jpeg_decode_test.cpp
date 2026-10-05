/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp_jpeg_decode against turbojpeg used directly: identical pixels for grey and RGB output, scales 1, 2, 4 and 8,
 * whole images and regions anywhere (off the iMCU grid, touching every edge), JPEGs of several subsamplings, and
 * a padded output stride whose padding stays untouched. Also the argument checks (scale, layout, output size, region,
 * null) and truncated or corrupted streams (an error or a decode, no crash). */
#include <sharp.h>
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

/* textured colour image, so the entropy-coded data is dense and the chroma varies */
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
                                   int restart_rows)
{
    tjhandle h = tj3Init(TJINIT_COMPRESS);
    tj3Set(h, TJPARAM_SUBSAMP, subsamp);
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

/* turbojpeg's own cropped, scaled decode of the scaled region [x0, x1) x [y0, y1) (the left edge moved down to a
 * scaled iMCU boundary, the extra columns cut off); empty on a failure */
static std::vector<uint8_t> reference(const std::vector<uint8_t> &j, int scale, int x0, int y0, int x1, int y1,
                                      bool rgb)
{
    std::vector<uint8_t> out;
    tjhandle h = tj3Init(TJINIT_DECOMPRESS);
    if (tj3DecompressHeader(h, j.data(), j.size()) < 0) return out;
    const int W = tj3Get(h, TJPARAM_JPEGWIDTH), H = tj3Get(h, TJPARAM_JPEGHEIGHT), ss = tj3Get(h, TJPARAM_SUBSAMP);
    const int sw = (W + scale - 1) / scale, sh = (H + scale - 1) / scale;
    const tjscalingfactor sf = {1, scale};
    tj3SetScalingFactor(h, sf);
    int mw = tjMCUWidth[ss] / scale;
    if (mw < 1) mw = 1;
    const int ax = x0 - x0 % mw;
    const bool crop = !(ax == 0 && y0 == 0 && x1 == sw && y1 == sh);
    if (crop) {
        const tjregion r = {ax, y0, x1 - ax, y1 - y0};
        if (tj3SetCroppingRegion(h, r) < 0) return out;
    }
    const int ch = rgb ? 3 : 1, dw = x1 - ax;
    std::vector<uint8_t> buf((size_t)dw * (y1 - y0) * ch);
    if (tj3Decompress8(h, j.data(), j.size(), buf.data(), dw * ch, rgb ? TJPF_RGB : TJPF_GRAY) < 0) return out;
    tj3Destroy(h);
    out.resize((size_t)(x1 - x0) * (y1 - y0) * ch);
    for (int y = 0; y < y1 - y0; y++)
        memcpy(&out[(size_t)y * (x1 - x0) * ch], &buf[((size_t)y * dw + (x0 - ax)) * ch], (size_t)(x1 - x0) * ch);
    return out;
}

/* the export into a padded output; returns the status, `px` the decoded pixels without padding */
static ic_status run(const std::vector<uint8_t> &j, const ic_box *box, int scale, bool rgb, int ow, int oh,
                     std::vector<uint8_t> &px, bool *pad_ok)
{
    const int ch = rgb ? 3 : 1, pad = 11;
    const size_t stride = (size_t)ow * ch + pad;
    std::vector<uint8_t> buf(stride * oh, 0xA5);
    ic_image im = {buf.data(), ow, oh, (ptrdiff_t)stride, IC_U8, rgb ? IC_RGB8 : IC_GREY};
    const ic_status st = sharp_jpeg_decode(j.data(), j.size(), box, scale, &im);
    px.assign((size_t)ow * oh * ch, 0);
    *pad_ok = true;
    for (int y = 0; y < oh; y++) {
        memcpy(&px[(size_t)y * ow * ch], &buf[y * stride], (size_t)ow * ch);
        for (size_t x = (size_t)ow * ch; x < stride; x++) *pad_ok = *pad_ok && buf[y * stride + x] == 0xA5;
    }
    return st;
}

int main()
{
    struct Case {
        int W, H, subsamp, quality, restart;
    } cases[] = {
        {640, 480, TJSAMP_422, 92, 0},  {641, 479, TJSAMP_420, 75, 0}, {320, 240, TJSAMP_444, 98, 0},
        {333, 211, TJSAMP_GRAY, 90, 0}, {500, 300, TJSAMP_440, 85, 2}, {457, 301, TJSAMP_411, 80, 0},
        {1024, 768, TJSAMP_422, 90, 1},
    };
    long ncmp = 0;
    for (const Case &c : cases) {
        rng = 7u + (uint32_t)c.W;
        const std::vector<uint8_t> j = encode(image(c.W, c.H), c.W, c.H, c.subsamp, c.quality, c.restart);
        CHECK(!j.empty(), "encode %dx%d", c.W, c.H);
        if (j.empty()) continue;
        for (int scale : {1, 2, 4, 8}) {
            const int sw = (c.W + scale - 1) / scale, sh = (c.H + scale - 1) / scale;
            /* full-resolution regions: whole image, interior off the grid, every edge, a one-pixel one */
            const int regions[][4] = {
                {0, 0, c.W, c.H},
                {0, 0, 33, 17},
                {c.W - 41, c.H - 29, c.W, c.H},
                {c.W / 3 + 1, c.H / 4 + 3, c.W / 3 + 130, c.H / 4 + 90},
                {c.W / 2, 0, c.W / 2 + 77, c.H},
                {0, c.H / 2, c.W, c.H / 2 + 20},
                {7, 5, 8, 6},
                {c.W - 1, c.H - 1, c.W, c.H},
            };
            for (const auto &r : regions)
                for (bool rgb : {false, true}) {
                    const int x0 = r[0] / scale, y0 = r[1] / scale, x1 = (r[2] + scale - 1) / scale,
                              y1 = (r[3] + scale - 1) / scale;
                    const ic_box box = {r[0], r[1], r[2], r[3]};
                    const std::vector<uint8_t> ref = reference(j, scale, x0, y0, x1, y1, rgb);
                    std::vector<uint8_t> px;
                    bool pad_ok;
                    const ic_status st = run(j, &box, scale, rgb, x1 - x0, y1 - y0, px, &pad_ok);
                    CHECK(st == IC_OK && !ref.empty() && px == ref && pad_ok,
                          "%dx%d ss %d 1/%d %s region %d,%d,%d,%d: status %d, identical %d, padding %d", c.W, c.H,
                          c.subsamp, scale, rgb ? "rgb" : "grey", r[0], r[1], r[2], r[3], (int)st, px == ref,
                          (int)pad_ok);
                    ncmp++;
                }
            /* NULL region = the whole image */
            for (bool rgb : {false, true}) {
                const std::vector<uint8_t> ref = reference(j, scale, 0, 0, sw, sh, rgb);
                std::vector<uint8_t> px;
                bool pad_ok;
                const ic_status st = run(j, nullptr, scale, rgb, sw, sh, px, &pad_ok);
                CHECK(st == IC_OK && px == ref && pad_ok, "%dx%d 1/%d %s whole: status %d", c.W, c.H, scale,
                      rgb ? "rgb" : "grey", (int)st);
                ncmp++;
            }
        }
    }
    printf("%ld decodes compared\n", ncmp);

    /* argument checks */
    rng = 5u;
    const std::vector<uint8_t> j = encode(image(160, 96), 160, 96, TJSAMP_420, 90, 0);
    std::vector<uint8_t> px(160 * 96 * 3);
    ic_image g = {px.data(), 160, 96, 160, IC_U8, IC_GREY};
    ic_image rgb = {px.data(), 160, 96, 480, IC_U8, IC_RGB8};
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, &g) == IC_OK, "grey whole");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, &rgb) == IC_OK, "rgb whole");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 3, &g) == IC_E_ARG, "scale 3");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 0, &g) == IC_E_ARG, "scale 0");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 2, &g) == IC_E_ARG, "output size not the scaled size");
    CHECK(sharp_jpeg_decode(nullptr, j.size(), nullptr, 1, &g) == IC_E_ARG, "null jpeg");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, nullptr) == IC_E_ARG, "null out");
    CHECK(sharp_jpeg_decode(j.data(), 2, nullptr, 1, &g) == IC_E_ARG, "tiny size");
    ic_image bad = g;
    bad.layout = IC_CFA_RGGB;
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, &bad) == IC_E_ARG, "layout");
    bad = g;
    bad.pixel = IC_F32;
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, &bad) == IC_E_ARG, "pixel type");
    bad = g;
    bad.stride = -160;
    CHECK(sharp_jpeg_decode(j.data(), j.size(), nullptr, 1, &bad) == IC_E_ARG, "negative stride");
    const ic_box out_of = {100, 0, 161, 8}, empty = {10, 10, 10, 20}, neg = {-1, 0, 8, 8};
    ic_image s8 = {px.data(), 61, 8, 61, IC_U8, IC_GREY};
    CHECK(sharp_jpeg_decode(j.data(), j.size(), &out_of, 1, &s8) == IC_E_ARG, "region outside the image");
    ic_image s0 = {px.data(), 8, 8, 8, IC_U8, IC_GREY};
    CHECK(sharp_jpeg_decode(j.data(), j.size(), &empty, 1, &s0) == IC_E_ARG, "empty region");
    CHECK(sharp_jpeg_decode(j.data(), j.size(), &neg, 1, &s0) == IC_E_ARG, "negative region");
    const ic_box ok = {8, 8, 24, 24};
    CHECK(sharp_jpeg_decode(j.data(), j.size(), &ok, 1, &s0) == IC_E_ARG, "region 16 wide into an 8 wide output");

    /* truncated and corrupted streams: no crash, an error or a decode */
    for (size_t cut : {j.size() / 2, j.size() / 4, (size_t)30, (size_t)4}) {
        ic_status st = sharp_jpeg_decode(j.data(), cut, nullptr, 1, &g);
        CHECK(st == IC_OK || st == IC_E_DECODE, "truncated at %zu: status %d", cut, (int)st);
    }
    std::vector<uint8_t> k = j;
    for (size_t i = 200; i < k.size(); i += 97) k[i] ^= 0x5A;
    ic_status st = sharp_jpeg_decode(k.data(), k.size(), nullptr, 1, &g);
    CHECK(st == IC_OK || st == IC_E_DECODE, "corrupted: status %d", (int)st);
    const uint8_t junk[64] = {0};
    CHECK(sharp_jpeg_decode(junk, sizeof junk, nullptr, 1, &g) == IC_E_DECODE, "not a JPEG");

    if (fails) {
        printf("%d failures\n", fails);
        return 1;
    }
    printf("OK\n");
    return 0;
}
