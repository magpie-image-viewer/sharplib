/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Robustness tests of the C ABI: thread safety of the model and ISA state, hostile inputs.
 *
 *   robust_test threads   concurrent first calls (ISA detection), measurements racing sharp_model_set
 *   robust_test jpeg      a JPEG with an unusual chroma subsampling (TJSAMP_UNKNOWN); ctest runs it with
 *                         SHARP_JPEG=turbo as well, which forces the turbojpeg decode
 *   robust_test cr3       the ISO-BMFF box walk on crafted and randomly damaged CR3 containers: every call
 *                         must return (ctest has a timeout) with a clean code, and valid variants must parse
 *   robust_test nan       float input with NaN / inf pixels: rejected with SHARP_E_ARG inside the analysed region,
 *                         ignored outside it; huge finite values (keys overflow to inf) must not index out of range
 *   robust_test api       the argument checks of every entry point (NULL pointers, sizes, row strides) and
 *                         negative (bottom-up) row strides
 *   robust_test nomem     no C++ exception crosses the C ABI (Linux only; each case runs in a forked child):
 *                         an address-space limit makes the allocations fail (SHARP_E_NOMEM, no abort, no
 *                         leaked FILE), a process limit makes thread creation in sharp_measure_cr3_batch
 *                         fail (the calling thread measures all frames, no std::terminate). The allocation
 *                         case is skipped under AddressSanitizer and ThreadSanitizer (their shadow memory
 *                         does not fit an address-space limit).
 *
 * Each section is its own ctest entry; run the "threads" one under ThreadSanitizer to check the races. */
#include "abi_compat.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include "data/jpeg_unknown_samp.h"
#if defined(__linux__)
#include <dirent.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define ROBUST_SANITIZED 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define ROBUST_SANITIZED 1
#endif
#endif

static std::atomic<int> fails{0};
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            fails++;                                                                                                   \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                                \
            printf(__VA_ARGS__);                                                                                       \
            printf("\n");                                                                                              \
        }                                                                                                              \
    } while (0)

static uint32_t lcg(uint32_t &s)
{
    s = s * 1664525u + 1013904223u;
    return s >> 8;
}

/* a small textured test image: blobs and stripes plus noise */
static std::vector<uint8_t> scene(int W, int H, uint32_t seed)
{
    std::vector<uint8_t> a((size_t)W * H);
    uint32_t s = seed;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int v = 90 + ((x / 9 + y / 13) % 4 == 0 ? 110 : 0) +
                    ((x - W / 2) * (x - W / 2) + (y - H / 2) * (y - H / 2) < 60 * 60 ? 40 : 0);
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
                got[i] = t_isa_available(SHARP_ISA_AVX2) * 10 + t_get_isa();
            });
        go.store(1);
        for (auto &t : th) t.join();
        for (int i = 1; i < 8; i++)
            CHECK(got[i] == got[0], "thread %d saw isa state %d, thread 0 %d", i, got[i], got[0]);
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
        CHECK(t_measure_u8(img.data(), W, H, W, box, 1600.0f, &ref) == SHARP_OK, "reference measure");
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
                    CHECK(t_measure_u8(img.data(), W, H, W, box, 1600.0f, &f) == SHARP_OK, "measure in thread");
                    const bool ok = (f.p_sharp == fd.p_sharp && f.level == fd.level) ||
                                    (f.p_sharp == fl.p_sharp && f.level == fl.level);
                    CHECK(ok, "p_sharp %g band %d is neither model's (%g / %g)", f.p_sharp, f.level, fd.p_sharp,
                          fl.p_sharp);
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

/* ---------------------------------------------------------------- jpeg */
static void test_jpeg()
{
    int32_t w = 0, h = 0;
    ic_status rc = sharp_jpeg_size(jpeg_unknown_samp, jpeg_unknown_samp_len, &w, &h);
    if (rc == IC_E_DECODE) {
        printf("  built without turbojpeg, skipped\n");
        return;
    }
    CHECK(rc == IC_OK && w == 160 && h == 160, "jpeg size rc %d %dx%d", rc, w, h);
    /* boxes at several x positions: with a known subsampling the crop starts at an iMCU boundary left of x0 */
    for (int x0 : {0, 8, 37, 70}) {
        const int box[4] = {x0, 30, x0 + 80, 130};
        sharp_features f;
        rc = t_measure_jpeg(jpeg_unknown_samp, jpeg_unknown_samp_len, box, 1600.0f, &f);
        CHECK(rc == IC_OK, "unknown subsampling, box x0 %d: rc %d", x0, rc);
        if (rc == IC_OK)
            CHECK(f.box.x0 == x0 && f.box.x1 == x0 + 80 && f.crop_h == 160 && std::isfinite(f.noise_ref),
                  "unknown subsampling, box x0 %d: box %d..%d crop %dx%d noise_ref %g", x0, f.box.x0, f.box.x1,
                  f.crop_w, f.crop_h, f.noise_ref);
    }
    /* the grey crop decode (the turbojpeg fallback for this stream): every crop equals the same pixels
     * of the whole-image decode, the row padding of a wider stride is untouched, out-of-image fails */
    std::vector<uint8_t> full(160 * 160);
    rc = t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 0, 0, 160, 160, full.data(), 160);
    CHECK(rc == IC_OK, "luma u8 full: rc %d", rc);
    const int crops[][4] = {{0, 0, 1, 1}, {37, 21, 117, 140}, {8, 159, 160, 160}, {151, 3, 160, 99}};
    for (const auto &c : crops) {
        const int cw = c[2] - c[0], ch = c[3] - c[1], os = cw + 5;
        std::vector<uint8_t> o((size_t)os * ch, 0x5A);
        rc = t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, c[0], c[1], c[2], c[3], o.data(), os);
        long n = 0;
        for (int y = 0; y < ch; y++)
            for (int x = 0; x < os; x++)
                n += o[(size_t)y * os + x] != (x < cw ? full[(size_t)(c[1] + y) * 160 + c[0] + x] : 0x5A);
        CHECK(rc == IC_OK && n == 0, "luma u8 crop %d,%d,%d,%d: rc %d, %ld px differ", c[0], c[1], c[2], c[3], rc, n);
    }
    rc = t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 100, 0, 161, 10, full.data(), 160);
    CHECK(rc == IC_E_ARG, "luma u8 outside the image: rc %d", rc);
}

/* ---------------------------------------------------------------- cr3 */
typedef std::vector<uint8_t> Bytes;
static void put32(Bytes &v, uint32_t x)
{
    for (int i = 3; i >= 0; i--) v.push_back((uint8_t)(x >> (8 * i)));
}
static void put64(Bytes &v, uint64_t x)
{
    put32(v, (uint32_t)(x >> 32));
    put32(v, (uint32_t)x);
}
static Bytes bx(const char *type, const Bytes &payload)
{
    Bytes v;
    put32(v, (uint32_t)(8 + payload.size()));
    v.insert(v.end(), type, type + 4);
    v.insert(v.end(), payload.begin(), payload.end());
    return v;
}
/* the same box with a 64-bit largesize (size field 1) */
static Bytes bx64(const char *type, const Bytes &payload, uint64_t size = 0)
{
    Bytes v;
    put32(v, 1);
    v.insert(v.end(), type, type + 4);
    put64(v, size ? size : 16 + payload.size());
    v.insert(v.end(), payload.begin(), payload.end());
    return v;
}
static Bytes cat(std::initializer_list<Bytes> parts)
{
    Bytes v;
    for (auto &p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}
static void set32(Bytes &v, size_t at, uint32_t x)
{
    for (int i = 0; i < 4; i++) v[at + i] = (uint8_t)(x >> (8 * (3 - i)));
}
static size_t find_type(const Bytes &v, const char *type)
{
    for (size_t i = 4; i + 4 <= v.size(); i++)
        if (!memcmp(&v[i], type, 4)) return i - 4;   /* offset of the box header */
    return (size_t)-1;
}

struct Cr3Opt {
    bool co64 = false;       /* co64 instead of stco */
    bool mdat64 = false;     /* mdat with a largesize */
    bool mdat0 = false;      /* mdat with size 0 (to the end of the file) */
    bool trak0 = false;      /* trak with size 0 (to the end of moov; it is moov's last child) */
    int free_boxes = 0;      /* 'free' boxes before moov */
};
/* ftyp, [free...], moov/trak/mdia/minf/stbl (CRAW sample entry with a JPEG child, stsz, stco / co64), mdat */
static Bytes cr3_file(const Bytes &sample, const Cr3Opt &o = Cr3Opt())
{
    Bytes entry(78, 0);
    auto stsd = bx("stsd", cat({{0, 0, 0, 0, 0, 0, 0, 1}, bx("CRAW", cat({entry, bx("JPEG", {0, 0, 0, 0})}))}));
    Bytes stsz_p;
    put32(stsz_p, 0);
    put32(stsz_p, (uint32_t)sample.size());
    put32(stsz_p, 1);
    Bytes frees;
    for (int i = 0; i < o.free_boxes; i++) {
        auto f = bx("free", {});
        frees.insert(frees.end(), f.begin(), f.end());
    }
    auto build = [&](uint64_t off) {
        Bytes co_p;
        put32(co_p, 0);
        put32(co_p, 1);
        if (o.co64) put64(co_p, off);
        else put32(co_p, (uint32_t)off);
        auto stbl = bx("stbl", cat({stsd, bx("stsz", stsz_p), bx(o.co64 ? "co64" : "stco", co_p)}));
        auto trak = bx("trak", bx("mdia", bx("minf", stbl)));
        if (o.trak0) set32(trak, 0, 0);
        return cat({bx("ftyp", {'c', 'r', 'x', ' ', 0, 0, 0, 1}), frees, bx("moov", trak)});
    };
    const size_t mdat_hl = o.mdat64 ? 16 : 8;
    const uint64_t off = build(0).size() + mdat_hl;
    Bytes mdat = o.mdat64 ? bx64("mdat", sample) : bx("mdat", sample);
    if (o.mdat0) set32(mdat, 0, 0);
    return cat({build(off), mdat});
}
static bool write_file(const char *path, const Bytes &v)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = fwrite(v.data(), 1, v.size(), fp) == v.size();
    return fclose(fp) == 0 && ok;
}
static bool be_one(const Bytes &v, size_t at)
{ return v[at] == 0 && v[at + 1] == 0 && v[at + 2] == 0 && v[at + 3] == 1; }
static bool clean_rc(int rc)
{ return rc == IC_OK || rc == IC_E_FORMAT || rc == IC_E_IO || rc == IC_E_DECODE || rc == IC_E_SMALL; }

static void test_cr3()
{
    const char *path = "robust_test_tmp.cr3";
    const Bytes jpg = {0xff, 0xd8, 0xff, 0xd9, 1, 2, 3, 4, 5, 6, 7, 8};
    auto locate = [&](const Bytes &file, uint64_t *off, uint64_t *sz) -> ic_status {
        if (!write_file(path, file)) {
            CHECK(false, "write %s", path);
            return IC_E_IO;
        }
        sharp_blob *b = nullptr;
        const ic_status r = sharp_cr3_jpeg(path, &b);
        if (b) {
            *off = (uint64_t)b->offset;
            *sz = b->size;
        }
        sharp_free_blob(b);
        return r;
    };
    uint64_t off = 0, sz = 0;
    int rc;
    /* valid variants: stco, co64, mdat largesize, mdat size 0, trak size 0 (to the end of moov), a few free boxes */
    {
        const char *names[] = {"plain", "co64", "mdat64", "mdat0", "trak0", "free boxes"};
        for (int v = 0; v < 6; v++) {
            Cr3Opt o;
            if (v == 1) o.co64 = true;
            if (v == 2) o.mdat64 = true;
            if (v == 3) o.mdat0 = true;
            if (v == 4) o.trak0 = true;
            if (v == 5) o.free_boxes = 5;
            const Bytes f = cr3_file(jpg, o);
            rc = locate(f, &off, &sz);
            CHECK(rc == SHARP_OK && sz == jpg.size() && off + sz == f.size(), "valid %s: rc %d off %llu sz %llu",
                  names[v], rc, (unsigned long long)off, (unsigned long long)sz);
            sharp_blob *buf = nullptr;
            rc = sharp_cr3_jpeg(path, &buf);
            CHECK(rc == SHARP_OK && buf && buf->size == jpg.size() && !memcmp(buf->data, jpg.data(), jpg.size()),
                  "valid %s read: rc %d", names[v], rc);
            sharp_free_blob(buf);
        }
    }
    /* crafted damage: each must end the walk with IC_E_FORMAT (the old walk looped forever on the wraps) */
    {
        const Bytes good = cr3_file(jpg);
        const size_t moov = find_type(good, "moov"), trak = find_type(good, "trak"), stbl = find_type(good, "stbl");
        struct Case {
            const char *name;
            Bytes file;
        };
        std::vector<Case> cases;
        auto patched = [&](size_t at, uint32_t v) {
            Bytes f = good;
            set32(f, at, v);
            return f;
        };
        cases.push_back({"ftyp size 0 (runs to the end of the file)", patched(0, 0)});
        cases.push_back({"ftyp size 4 (< header)", patched(0, 4)});
        cases.push_back({"ftyp size past the end of the file", patched(0, 0x7fffffff)});
        cases.push_back({"moov size 7", patched(moov, 7)});
        cases.push_back({"moov size past the end of the file", patched(moov, (uint32_t)good.size())});
        cases.push_back({"trak past the end of moov", patched(trak, (uint32_t)(good.size() - trak))});
        cases.push_back({"trak size 3", patched(trak, 3)});
        cases.push_back({"stbl size 0 (valid: minf's last child, it runs to the end of minf)", patched(stbl, 0)});
        /* 64-bit largesize smaller than its 16-byte header, and one that wraps the position around 2^64 */
        const Bytes ftyp = bx("ftyp", {'c', 'r', 'x', ' '});
        cases.push_back({"largesize 8", cat({ftyp, bx64("uuid", {}, 8), good})});
        cases.push_back({"largesize wrapping to position 0", cat({ftyp, bx64("uuid", {}, 0 - (uint64_t)ftyp.size())})});
        cases.push_back({"largesize wrapping to its own header", cat({ftyp, bx64("uuid", {}, 0ull)})});
        cases.push_back({"largesize 2^60", cat({ftyp, bx64("uuid", {}, 1ull << 60), good})});
        { /* a child largesize inside moov that wraps back to the start of moov's payload */
            Bytes inner = bx64("uuid", {}, 0 - (uint64_t)0);
            Bytes f = cat({ftyp, bx("moov", cat({inner, bx("trak", {})})), bx("mdat", jpg)});
            set32(f, ftyp.size() + 8 + 8, 0xffffffffu);
            set32(f, ftyp.size() + 8 + 12, 0xfffffff8u); /* largesize 2^64 - 8 */
            cases.push_back({"child largesize wrapping", f});
        }
        { /* 100000 empty boxes before moov: bounded by the per-level box limit */
            Cr3Opt o;
            o.free_boxes = 100000;
            cases.push_back({"100000 free boxes", cr3_file(jpg, o)});
        }
        for (auto &c : cases) {
            rc = locate(c.file, &off, &sz);
            const bool valid = !strncmp(c.name, "stbl size 0", 11);
            CHECK(rc == (valid ? IC_OK : IC_E_FORMAT), "%s: rc %d", c.name, rc);
        }
    }
    /* random damage: 4000 files, each with 1-4 bytes of the header or a box size field changed, or truncated */
    {
        const Bytes good = cr3_file(jpg, Cr3Opt{true, false, false, false, 2});
        const size_t head = good.size() - jpg.size();
        std::vector<size_t> hdrs; /* offsets of the box size fields */
        for (const char *t :
             {"ftyp", "free", "moov", "trak", "mdia", "minf", "stbl", "stsd", "CRAW", "JPEG", "stsz", "co64", "mdat"})
            hdrs.push_back(find_type(good, t));
        const uint32_t special[] = {0, 1, 2, 7, 8, 15, 16, 0x7fffffffu, 0xffffffffu, 0xfffffff0u};
        uint32_t s = 2024u;
        int n_ok = 0, n_fmt = 0;
        for (int it = 0; it < 4000; it++) {
            Bytes f = good;
            const int kind = (int)(lcg(s) % 3);
            if (kind == 0) {
                for (int k = 1 + (int)(lcg(s) % 4); k > 0; k--) f[lcg(s) % head] = (uint8_t)lcg(s);
            } else if (kind == 1) {
                const size_t at = hdrs[lcg(s) % hdrs.size()];
                set32(f, at, (lcg(s) & 1) ? special[lcg(s) % 10] : (uint32_t)lcg(s) * 257u);
                if (be_one(f, at) && lcg(s) % 2) { /* size 1: make the following 8 bytes a hostile largesize */
                    for (int i = 0; i < 8; i++) f[at + 8 + i] = (uint8_t)((lcg(s) & 1) ? 0xff : lcg(s));
                }
            } else {
                f.resize(lcg(s) % f.size());
            }
            sharp_blob *buf = nullptr;
            rc = locate(f, &off, &sz);
            CHECK(clean_rc(rc), "random %d: locate rc %d", it, rc);
            rc = sharp_cr3_jpeg(path, &buf);
            CHECK(clean_rc(rc), "random %d: read rc %d", it, rc);
            if (rc == SHARP_OK) {
                CHECK(buf && (uint64_t)buf->offset + buf->size <= f.size(), "random %d: jpeg outside the file", it);
                n_ok++;
            } else {
                CHECK(!buf, "random %d: buffer on error", it);
                n_fmt++;
            }
            sharp_free_blob(buf);
            if (it % 8 == 0) { /* the measuring front end too */
                const ic_box box = {0, 0, 64, 64};
                sharp_features ft;
                rc = sharp_measure_cr3(path, &box, 0.0f, &ft);
                CHECK(clean_rc(rc), "random %d: measure rc %d", it, rc);
            }
        }
        printf("  random damage: %d parsed, %d rejected\n", n_ok, n_fmt);
    }
    remove(path);
}

/* ---------------------------------------------------------------- nan */
static bool same_features(sharp_features a, sharp_features b)
{
    a.ms = b.ms = 0.0f;
    return !memcmp(&a, &b, sizeof a);
}

static void test_nan()
{
    const int W = 400, H = 400;
    const std::vector<uint8_t> g = scene(W, H, 7u);
    std::vector<float> clean((size_t)W * H);
    for (size_t i = 0; i < clean.size(); i++) clean[i] = (float)g[i];
    const int box[4] = {100, 100, 300, 300}; /* analysed region: box + 32 px margin = [68, 332) */
    const float bad[] = {NAN, INFINITY, -INFINITY};
    const char *bad_name[] = {"NaN", "+inf", "-inf"};
    const int inside[][2] = {{200, 200}, {68, 68}, {331, 331}, {150, 331}};
    for (int isa = SHARP_ISA_SCALAR; isa <= SHARP_ISA_AVX512; isa++) {
        if (!t_isa_available(isa)) continue;
        CHECK(t_set_isa(isa) == isa, "set isa %d", isa);
        const char *in = sharp_isa_name(isa);
        sharp_features ref;
        int rc = t_measure_f32(clean.data(), W, H, W, box, 1600.0f, &ref);
        CHECK(rc == SHARP_OK, "%s: clean image rc %d", in, rc);
        /* a non-finite pixel inside the analysed region (box or margin): rejected by both entry points */
        for (int b = 0; b < 3; b++)
            for (auto &p : inside) {
                std::vector<float> img = clean;
                img[(size_t)p[1] * W + p[0]] = bad[b];
                sharp_features f;
                rc = t_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
                CHECK(rc == SHARP_E_ARG, "%s: %s at (%d, %d): rc %d", in, bad_name[b], p[0], p[1], rc);
                sharp_debug d;
                memset(&d, 0x5a, sizeof d);
                rc = sharp_measure_debug_f32(img.data(), W, H, W, box, 1600.0f, &f, &d);
                CHECK(rc == SHARP_E_ARG, "%s: debug, %s at (%d, %d): rc %d", in, bad_name[b], p[0], p[1], rc);
                const sharp_debug z{};
                CHECK(!memcmp(&d, &z, sizeof d), "%s: debug struct not zeroed on rejection", in);
                sharp_debug_free(&d);
            }
        /* non-finite pixels outside the analysed region: never read, the result equals the clean one */
        {
            std::vector<float> img = clean;
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    if (x < 60 || x >= 340 || y < 60 || y >= 340) img[(size_t)y * W + x] = bad[(x + y) % 3];
            sharp_features f;
            rc = t_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK && same_features(f, ref),
                  "%s: non-finite outside the region changed the result (rc %d)", in, rc);
            /* the same with a row stride longer than the width, the extra columns non-finite */
            const int S = W + 13;
            std::vector<float> wide((size_t)S * H, NAN);
            for (int y = 0; y < H; y++) memcpy(&wide[(size_t)y * S], &clean[(size_t)y * W], sizeof(float) * W);
            rc = t_measure_f32(wide.data(), W, H, S, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK && same_features(f, ref), "%s: non-finite stride padding changed the result (rc %d)",
                  in, rc);
        }
        /* huge finite values: the measurement keys overflow to inf (and inf * 0 = NaN in the histogram
         * binning); the call must return a clean code without reading or writing out of range */
        const float huge[] = {1e18f, 1e30f, 3.0e38f};
        for (float hv : huge) {
            std::vector<float> img = clean;
            for (int y = 150; y < 250; y++)
                for (int x = 150; x < 250; x++)
                    if ((x / 7 + y / 11) % 2) img[(size_t)y * W + x] = hv;
            sharp_features f;
            rc = t_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: huge %g: rc %d", in, hv, rc);
            sharp_debug d;
            rc = sharp_measure_debug_f32(img.data(), W, H, W, box, 1600.0f, &f, &d);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: debug, huge %g: rc %d", in, hv, rc);
            sharp_debug_free(&d);
            for (auto &v : img) v *= hv / 255.0f; /* the whole image scaled up */
            rc = t_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: scaled %g: rc %d", in, hv, rc);
        }
    }
    t_set_isa(-1);
}

/* ---------------------------------------------------------------- api (argument checks at the C ABI) */
/* the bad-image cases every image entry point must reject with SHARP_E_ARG: img NULL, width or height <= 0, and
 * row strides under one row (row elements per row, elem bytes per element; negative strides point at the last
 * memory row so that no case reads outside the buffer when checked), or so large that y * stride overflows */
template <class F>
static void bad_images(const char *name, const void *img, int W, int H, ptrdiff_t row, size_t elem, bool negative_ok,
                       F call)
{
    const void *last = (const char *)img + (size_t)(H - 1) * (size_t)row * elem;
    const ptrdiff_t big = PTRDIFF_MAX / H + 1;
    struct Case {
        const void *p;
        int w, h;
        ptrdiff_t s;
        const char *what;
    };
    std::vector<Case> cases = {
        {nullptr, W, H, row, "img NULL"},
        {img, 0, H, row, "width 0"},
        {img, -1, H, row, "width -1"},
        {img, W, 0, row, "height 0"},
        {img, W, -1, row, "height -1"},
        {img, W, H, 0, "stride 0"},
        {img, W, H, row - 1, "stride row - 1"},
        {last, W, H, -(row - 1), "stride -(row - 1)"},
        {img, W, H, big, "stride PTRDIFF_MAX / height + 1"},
        {last, W, H, -big, "stride -(PTRDIFF_MAX / height + 1)"},
        {last, W, H, PTRDIFF_MIN, "stride PTRDIFF_MIN"},
    };
    if (!negative_ok) cases.push_back({last, W, H, -row, "negative stride"});
    for (const Case &c : cases) {
        const int rc = call(c.p, c.w, c.h, c.s);
        CHECK(rc == SHARP_E_ARG, "%s, %s: rc %d, expected SHARP_E_ARG", name, c.what, rc);
    }
}
#define EXPECT_ARG(call)                                                                                               \
    do {                                                                                                               \
        const int rc_ = (call);                                                                                        \
        CHECK(rc_ == SHARP_E_ARG, "%s: rc %d, expected SHARP_E_ARG", #call, rc_);                                      \
    } while (0)

template <class T> static bool same_bits(T a, T b) /* bit identity of two result structs, the timings aside */
{
    a.ms = b.ms = 0;
    return !memcmp(&a, &b, sizeof a);
}

static void test_api()
{
    const int W = 400, H = 360;
    const auto img = scene(W, H, 11u);
    std::vector<float> imgf(img.begin(), img.end());
    std::vector<uint8_t> rgb((size_t)W * H * 3), mask((size_t)W * H, 0);
    for (size_t i = 0; i < img.size(); i++) {
        rgb[3 * i] = img[i];
        rgb[3 * i + 1] = (uint8_t)(255 - img[i]);
        rgb[3 * i + 2] = (uint8_t)(img[i] / 2);
    }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            mask[(size_t)y * W + x] = (x - W / 2) * (x - W / 2) + (y - H / 2) * (y - H / 2) < 100 * 100 ? 255 : 0;
    const int box[4] = {40, 40, 360, 320};
    const float iso = 1600.0f;
    sharp_features f;
    sharp_debug dbg;
    sharp_subject_features sf;
    sharp_subject_features_ex ex;
    sharp_mask_tile tiles[4];
    sharp_subject subj;

    /* the image entry points */
    bad_images("sharp_measure_u8", img.data(), W, H, W, 1, true, [&](const void *p, int w, int h, ptrdiff_t s) {
        return t_measure_u8((const uint8_t *)p, w, h, s, box, iso, &f);
    });
    bad_images("sharp_measure_f32", imgf.data(), W, H, W, sizeof(float), true,
               [&](const void *p, int w, int h, ptrdiff_t s) {
                   return t_measure_f32((const float *)p, w, h, s, box, iso, &f);
               });
    bad_images("sharp_measure_debug_u8", img.data(), W, H, W, 1, true, [&](const void *p, int w, int h, ptrdiff_t s) {
        return sharp_measure_debug_u8((const uint8_t *)p, w, h, s, box, iso, &f, &dbg);
    });
    bad_images("sharp_measure_debug_f32", imgf.data(), W, H, W, sizeof(float), true,
               [&](const void *p, int w, int h, ptrdiff_t s) {
                   return sharp_measure_debug_f32((const float *)p, w, h, s, box, iso, &f, &dbg);
               });
    bad_images("sharp_measure_mask_u8", img.data(), W, H, W, 1, true, [&](const void *p, int w, int h, ptrdiff_t s) {
        return sharp_measure_mask_u8((const uint8_t *)p, w, h, s, mask.data(), iso, &sf);
    });
    bad_images("sharp_measure_mask_debug_u8", img.data(), W, H, W, 1, true,
               [&](const void *p, int w, int h, ptrdiff_t s) {
                   return sharp_measure_mask_debug_u8((const uint8_t *)p, w, h, s, mask.data(), iso, &sf, &dbg);
               });
    bad_images("sharp_measure_mask_ex_u8", img.data(), W, H, W, 1, true, [&](const void *p, int w, int h, ptrdiff_t s) {
        return sharp_measure_mask_ex_u8((const uint8_t *)p, w, h, s, mask.data(), nullptr, iso, SHARP_MASK_REJECT, &sf,
                                        &ex, tiles, 4, &dbg);
    });
    bad_images("sharp_subject_rgb", rgb.data(), W, H, 3 * W, 1, false, [&](const void *p, int w, int h, ptrdiff_t s) {
        return sharp_subject_rgb((const uint8_t *)p, w, h, s, box, &subj, nullptr);
    });
    bad_images("sharp_subject_rgb_seeded", rgb.data(), W, H, 3 * W, 1, false,
               [&](const void *p, int w, int h, ptrdiff_t s) {
                   return sharp_subject_rgb_seeded((const uint8_t *)p, w, h, s, box, mask.data(), &subj, nullptr);
               });
    bad_images("sharp_subject_rgb_hybrid", rgb.data(), W, H, 3 * W, 1, false,
               [&](const void *p, int w, int h, ptrdiff_t s) {
                   return sharp_subject_rgb_hybrid((const uint8_t *)p, w, h, s, box, mask.data(), nullptr, &subj,
                                                   nullptr, nullptr);
               });

    /* the other required pointers */
    EXPECT_ARG(t_measure_u8(img.data(), W, H, W, nullptr, iso, &f));
    EXPECT_ARG(t_measure_u8(img.data(), W, H, W, box, iso, nullptr));
    EXPECT_ARG(t_measure_f32(imgf.data(), W, H, W, nullptr, iso, &f));
    EXPECT_ARG(t_measure_f32(imgf.data(), W, H, W, box, iso, nullptr));
    EXPECT_ARG(sharp_measure_debug_u8(img.data(), W, H, W, nullptr, iso, &f, &dbg));
    EXPECT_ARG(sharp_measure_debug_u8(img.data(), W, H, W, box, iso, nullptr, &dbg));
    EXPECT_ARG(sharp_measure_debug_u8(img.data(), W, H, W, box, iso, &f, nullptr));
    EXPECT_ARG(sharp_measure_debug_f32(imgf.data(), W, H, W, box, iso, &f, nullptr));
    EXPECT_ARG(sharp_measure_mask_u8(img.data(), W, H, W, nullptr, iso, &sf));
    EXPECT_ARG(sharp_measure_mask_u8(img.data(), W, H, W, mask.data(), iso, nullptr));
    EXPECT_ARG(sharp_measure_mask_debug_u8(img.data(), W, H, W, mask.data(), iso, &sf, nullptr));
    EXPECT_ARG(
        sharp_measure_mask_ex_u8(img.data(), W, H, W, mask.data(), nullptr, iso, 0, &sf, nullptr, nullptr, 0, nullptr));
    EXPECT_ARG(
        sharp_measure_mask_ex_u8(img.data(), W, H, W, mask.data(), nullptr, iso, 0, &sf, &ex, nullptr, -1, nullptr));
    EXPECT_ARG(
        sharp_measure_mask_ex_u8(img.data(), W, H, W, mask.data(), nullptr, iso, 0, &sf, &ex, nullptr, 4, nullptr));
    EXPECT_ARG(sharp_subject_rgb(rgb.data(), W, H, 3 * W, nullptr, &subj, nullptr));
    EXPECT_ARG(sharp_subject_rgb(rgb.data(), W, H, 3 * W, box, nullptr, nullptr));
    EXPECT_ARG(sharp_subject_rgb_hybrid(rgb.data(), W, H, 3 * W, box, nullptr, nullptr, nullptr, nullptr, nullptr));
    EXPECT_ARG(t_measure_jpeg(nullptr, 100, box, iso, &f));
    EXPECT_ARG(t_measure_jpeg(jpeg_unknown_samp, jpeg_unknown_samp_len, nullptr, iso, &f));
    EXPECT_ARG(t_measure_jpeg(jpeg_unknown_samp, jpeg_unknown_samp_len, box, iso, nullptr));
    int jw = 0, jh = 0;
    EXPECT_ARG(sharp_jpeg_size(nullptr, jpeg_unknown_samp_len, &jw, &jh));
    EXPECT_ARG(sharp_jpeg_size(jpeg_unknown_samp, jpeg_unknown_samp_len, nullptr, &jh));
    EXPECT_ARG(sharp_jpeg_size(jpeg_unknown_samp, jpeg_unknown_samp_len, &jw, nullptr));
    EXPECT_ARG(sharp_jpeg_size(jpeg_unknown_samp, jpeg_unknown_samp_len, nullptr, nullptr));
    {
        uint8_t px[64];
        EXPECT_ARG(t_jpeg_luma(nullptr, jpeg_unknown_samp_len, 0, 0, 8, 8, px, 8));
        EXPECT_ARG(t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 0, 0, 8, 8, nullptr, 8));
        EXPECT_ARG(t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 0, 0, 8, 8, px, 7));
        EXPECT_ARG(t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, -1, 0, 7, 8, px, 8));
        EXPECT_ARG(t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 4, 0, 4, 8, px, 8));
        EXPECT_ARG(t_jpeg_luma(jpeg_unknown_samp, jpeg_unknown_samp_len, 0, 8, 8, 8, px, 8));
    }
    const ic_box ibox = t_box(box);
    EXPECT_ARG(sharp_measure_cr3(nullptr, &ibox, iso, &f));
    EXPECT_ARG(sharp_measure_cr3("x.cr3", nullptr, iso, &f));
    EXPECT_ARG(sharp_measure_cr3("x.cr3", &ibox, iso, nullptr));
    {
        sharp_blob *blob = nullptr;
        EXPECT_ARG(sharp_cr3_jpeg(nullptr, &blob));
        EXPECT_ARG(sharp_cr3_jpeg("x.cr3", nullptr));
    }
    {
        const char *paths[1] = {"x.cr3"};
        ic_status rcs[1] = {7};
        int32_t ok = 99;
        EXPECT_ARG(sharp_measure_cr3_batch(1, nullptr, &ibox, nullptr, 1, &f, rcs, &ok));
        CHECK(ok == 0, "batch paths NULL: n_ok %d", ok);
        EXPECT_ARG(sharp_measure_cr3_batch(1, paths, nullptr, nullptr, 1, &f, rcs, &ok));
        EXPECT_ARG(sharp_measure_cr3_batch(1, paths, &ibox, nullptr, 1, nullptr, rcs, &ok));
        EXPECT_ARG(sharp_measure_cr3_batch(-1, paths, &ibox, nullptr, 1, &f, rcs, &ok));
        ok = 99;
        CHECK(sharp_measure_cr3_batch(0, paths, &ibox, nullptr, 1, &f, rcs, &ok) == IC_OK && ok == 0 && rcs[0] == 7,
              "batch n 0");
    }
    /* the void functions do nothing with a NULL pointer */
    {
        sharp_model before, after;
        sharp_model_get(&before);
        sharp_model_default(nullptr);
        sharp_model_legacy(nullptr);
        sharp_model_get(nullptr);
        sharp_model_set(nullptr);
        sharp_classify(nullptr, iso);
        sharp_model_get(&after);
        CHECK(same_model(before, after), "sharp_model_set(NULL) changed the model");
    }

    /* negative strides are bottom-up rows: the same image stored upside down, read with img at its top row and a
     * negative stride, gives the same results bit for bit (also with padded rows) */
    for (const int pad : {0, 24}) {
        const int S = W + pad;
        std::vector<uint8_t> up((size_t)S * H, 7), down((size_t)S * H, 7);
        std::vector<float> upf((size_t)S * H, 7.0f), downf((size_t)S * H, 7.0f);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                up[(size_t)y * S + x] = down[(size_t)(H - 1 - y) * S + x] = img[(size_t)y * W + x];
                upf[(size_t)y * S + x] = downf[(size_t)(H - 1 - y) * S + x] = imgf[(size_t)y * W + x];
            }
        const uint8_t *top = down.data() + (size_t)(H - 1) * S;
        const float *topf = downf.data() + (size_t)(H - 1) * S;
        sharp_features a, b;
        int ra = t_measure_u8(up.data(), W, H, S, box, iso, &a), rb = t_measure_u8(top, W, H, -S, box, iso, &b);
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(a, b), "u8 pad %d, stride -%d: rc %d %d, p_sharp %g %g",
              pad, S, ra, rb, a.p_sharp, b.p_sharp);
        ra = t_measure_f32(upf.data(), W, H, S, box, iso, &a);
        rb = t_measure_f32(topf, W, H, -S, box, iso, &b);
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(a, b), "f32 pad %d, stride -%d: rc %d %d", pad, S, ra, rb);
        ra = sharp_measure_debug_u8(up.data(), W, H, S, box, iso, &a, &dbg);
        sharp_debug_free(&dbg);
        rb = sharp_measure_debug_u8(top, W, H, -S, box, iso, &b, &dbg);
        sharp_debug_free(&dbg);
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(a, b), "debug u8 pad %d, stride -%d: rc %d %d", pad, S, ra,
              rb);
        ra = sharp_measure_debug_f32(upf.data(), W, H, S, box, iso, &a, &dbg);
        sharp_debug_free(&dbg);
        rb = sharp_measure_debug_f32(topf, W, H, -S, box, iso, &b, &dbg);
        sharp_debug_free(&dbg);
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(a, b), "debug f32 pad %d, stride -%d: rc %d %d", pad, S, ra,
              rb);
        sharp_subject_features ma, mb;
        ra = sharp_measure_mask_u8(up.data(), W, H, S, mask.data(), iso, &ma);
        rb = sharp_measure_mask_u8(top, W, H, -S, mask.data(), iso, &mb);
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(ma, mb), "mask pad %d, stride -%d: rc %d %d", pad, S, ra,
              rb);
        sharp_subject_features_ex ea, eb;
        ra = sharp_measure_mask_ex_u8(up.data(), W, H, S, mask.data(), nullptr, iso, SHARP_MASK_REJECT, &ma, &ea,
                                      nullptr, 0, nullptr);
        rb = sharp_measure_mask_ex_u8(top, W, H, -S, mask.data(), nullptr, iso, SHARP_MASK_REJECT, &mb, &eb, nullptr, 0,
                                      nullptr);
        ea.reject_ms = eb.reject_ms = 0;
        CHECK(ra == SHARP_OK && rb == SHARP_OK && same_bits(ma, mb) && !memcmp(&ea, &eb, sizeof ea),
              "mask ex pad %d, stride -%d: rc %d %d", pad, S, ra, rb);
    }
}

/* ---------------------------------------------------------------- nomem */
#if defined(__linux__)
/* runs body() in a forked child, so that its resource limit cannot reach the other tests; the child exits
 * with its failure count (77: the limit had no effect, skipped). A signal (std::terminate aborts) fails. */
template <class F> static void in_child(const char *what, F body)
{
    fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) {
        CHECK(false, "%s: fork failed", what);
        return;
    }
    if (pid == 0) {
        const int before = fails.load();
        const int r = body();
        fflush(stdout);
        _exit(r == 77 ? 77 : std::min(fails.load() - before, 76));
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) {
        CHECK(false, "%s: waitpid failed", what);
        return;
    }
    if (WIFSIGNALED(st))
        CHECK(false, "%s: the child died from signal %d (an exception crossed the C ABI?)", what, WTERMSIG(st));
    else if (WEXITSTATUS(st) == 77) printf("  %s: the resource limit had no effect here, skipped\n", what);
    else if (WEXITSTATUS(st)) {
        fails += WEXITSTATUS(st);
        printf("  %s: %d failures in the child\n", what, WEXITSTATUS(st));
    }
}

[[maybe_unused]] static long vm_size_bytes()
{
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof line, fp))
        if (!strncmp(line, "VmSize:", 7)) {
            kb = strtol(line + 7, nullptr, 10);
            break;
        }
    fclose(fp);
    return kb < 0 ? -1 : kb * 1024;
}

[[maybe_unused]] static int open_fds()
{
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (readdir(d)) n++;
    closedir(d);
    return n;
}

[[maybe_unused]] static bool zero_debug(const sharp_debug &d)
{
    static const sharp_debug z = {};
    return !memcmp(&d, &z, sizeof d);
}

static void test_nomem()
{
    [[maybe_unused]] const int W = 1600, H = 1600;
    const int box[4] = {200, 200, 1400, 1400}; /* a 1264 x 1264 region: 6.4 MB of float work buffers */
    [[maybe_unused]] const float iso = 1600.0f;

#if !defined(ROBUST_SANITIZED)
    in_child("allocation failure", [&]() {
        const std::vector<uint8_t> img = scene(W, H, 11);
        std::vector<float> imgf(img.begin(), img.end());
        std::vector<uint8_t> mask((size_t)W * H, 0);
        for (int y = 300; y < 1300; y++) memset(&mask[(size_t)y * W + 300], 1, 1000);
        const char *path = "robust_test_nomem.cr3";
        Bytes sample(8u << 20, 0x55); /* a JPEG-looking 8 MB sample: the read buffer is resized to it */
        sample[0] = 0xff;
        sample[1] = 0xd8;
        if (!write_file(path, cr3_file(sample))) {
            CHECK(false, "write %s", path);
            return 0;
        }
        {
            sharp_blob *b = nullptr;
            CHECK(sharp_cr3_jpeg(path, &b) == IC_OK && b && b->size == sample.size(), "nomem cr3 fixture");
            sharp_free_blob(b);
        }
        (void)t_get_isa();
        sharp_model m;
        sharp_model_get(&m);
        printf("  address-space limit: VmSize + 1 MB\n");
        fflush(stdout);
        const int fds = open_fds();
        const long vm = vm_size_bytes();
        if (vm <= 0) {
            printf("  no VmSize, skipped\n");
            remove(path);
            return 77;
        }
        struct rlimit old_lim, lim;
        getrlimit(RLIMIT_AS, &old_lim);
        lim = old_lim;
        lim.rlim_cur = (rlim_t)vm + (1u << 20);
        if (setrlimit(RLIMIT_AS, &lim) != 0) {
            remove(path);
            return 77;
        }
        void *volatile probe = malloc(8u << 20); /* volatile: the compiler may not drop the malloc/free pair */
        if (probe) {
            free(probe);
            setrlimit(RLIMIT_AS, &old_lim);
            remove(path);
            return 77;
        }

        sharp_features f;
        int rc = t_measure_u8(img.data(), W, H, W, box, iso, &f);
        CHECK(rc == SHARP_E_NOMEM, "nomem u8: rc %d", rc);
        rc = t_measure_f32(imgf.data(), W, H, W, box, iso, &f);
        CHECK(rc == SHARP_E_NOMEM, "nomem f32: rc %d", rc);
        sharp_debug dbg;
        rc = sharp_measure_debug_u8(img.data(), W, H, W, box, iso, &f, &dbg);
        CHECK(rc == SHARP_E_NOMEM && zero_debug(dbg), "nomem debug u8: rc %d (debug buffers must be released)", rc);
        rc = sharp_measure_debug_f32(imgf.data(), W, H, W, box, iso, &f, &dbg);
        CHECK(rc == SHARP_E_NOMEM && zero_debug(dbg), "nomem debug f32: rc %d (debug buffers must be released)", rc);
        sharp_subject_features sf;
        rc = sharp_measure_mask_u8(img.data(), W, H, W, mask.data(), iso, &sf);
        CHECK(rc == SHARP_E_NOMEM, "nomem mask: rc %d", rc);
        rc = sharp_measure_mask_debug_u8(img.data(), W, H, W, mask.data(), iso, &sf, &dbg);
        CHECK(rc == SHARP_E_NOMEM && zero_debug(dbg), "nomem mask debug: rc %d (debug buffers must be released)", rc);
        sharp_blob *buf = nullptr;
        const ic_box ibox = t_box(box);
        rc = sharp_cr3_jpeg(path, &buf);
        CHECK(rc == SHARP_E_NOMEM && !buf, "nomem cr3_jpeg: rc %d", rc);
        rc = sharp_measure_cr3(path, &ibox, iso, &f);
        CHECK(rc == SHARP_E_NOMEM || rc == IC_E_DECODE, "nomem measure_cr3: rc %d", rc);
        CHECK(open_fds() == fds, "nomem: %d open file descriptors after the failed CR3 reads, %d before", open_fds(),
              fds);
        sharp_cr3_jpeg(path, &buf); /* a second round: the failed calls must not leave state behind */
        ic_status brc = IC_OK;
        int32_t ok = -1;
        sharp_measure_cr3_batch(1, &path, &ibox, &iso, 1, &f, &brc, &ok);
        CHECK(ok == 0 && brc == SHARP_E_NOMEM, "nomem batch: %d frames measured, rc %d", ok, brc);

        /* the limit lifted, the same calls work again */
        setrlimit(RLIMIT_AS, &old_lim);
        rc = t_measure_u8(img.data(), W, H, W, box, iso, &f);
        CHECK(rc == SHARP_OK, "u8 after the limit: rc %d", rc);
        rc = sharp_measure_debug_f32(imgf.data(), W, H, W, box, iso, &f, &dbg);
        CHECK(rc == SHARP_OK, "debug f32 after the limit: rc %d", rc);
        if (rc == SHARP_OK) sharp_debug_free(&dbg);
        rc = sharp_cr3_jpeg(path, &buf);
        CHECK(rc == SHARP_OK && buf, "cr3_jpeg after the limit: rc %d", rc);
        sharp_free_blob(buf);
        remove(path);
        return 0;
    });
#else
    printf("  allocation failure: skipped under a sanitizer\n");
#endif

    in_child("thread creation failure", [&]() {
        if (geteuid() == 0) {
            printf("  root ignores RLIMIT_NPROC\n");
            return 77;
        }
        (void)t_get_isa();
        struct rlimit lim = {1, 1};
        if (setrlimit(RLIMIT_NPROC, &lim) != 0) return 77;
        bool started = false;
        try {
            std::thread([] {}).join();
            started = true;
        } catch (...) {}
        if (started) return 77;
        const int n = 64;
        std::vector<const char *> paths(n, "robust_test_no_such_file.cr3");
        std::vector<ic_box> boxes((size_t)n, t_box(box));
        std::vector<sharp_features> out(n);
        std::vector<ic_status> rcs(n, 12345);
        int32_t ok = -1;
        sharp_measure_cr3_batch(n, paths.data(), boxes.data(), nullptr, 8, out.data(), rcs.data(), &ok);
        CHECK(ok == 0, "batch without threads: %d frames measured", ok);
        int io = 0;
        for (int r : rcs) io += r == IC_E_IO;
        CHECK(io == n, "batch without threads: %d of %d frames returned IC_E_IO", io, n);
        return 0;
    });
}
#else
static void test_nomem() { printf("  nomem: Linux only, skipped\n"); }
#endif

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "all";
    const bool all = !strcmp(what, "all");
    if (all || !strcmp(what, "threads")) test_threads();
    if (all || !strcmp(what, "jpeg")) test_jpeg();
    if (all || !strcmp(what, "cr3")) test_cr3();
    if (all || !strcmp(what, "nan")) test_nan();
    if (all || !strcmp(what, "api")) test_api();
    if (all || !strcmp(what, "nomem")) test_nomem();
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails.load());
    return fails ? 1 : 0;
}
