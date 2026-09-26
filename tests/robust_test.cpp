/* Robustness tests of the C ABI: thread safety of the model and ISA state, hostile inputs.
 *
 *   robust_test threads   concurrent first calls (ISA detection), measurements racing sharp_model_set
 *   robust_test jpeg      a JPEG with an unusual chroma subsampling (TJSAMP_UNKNOWN); ctest runs it with
 *                         SHARP_JPEG=turbo as well, which forces the turbojpeg decode
 *   robust_test cr3       the ISO-BMFF box walk on crafted and randomly damaged CR3 containers: every call
 *                         must return (ctest has a timeout) with a clean code, and valid variants must parse
 *   robust_test nan       float input with NaN / inf pixels: rejected with SHARP_E_ARG inside the analysed region,
 *                         ignored outside it; huge finite values (keys overflow to inf) must not index out of range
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
#include "data/jpeg_unknown_samp.h"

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

/* ---------------------------------------------------------------- jpeg */
static void test_jpeg()
{
    int w = 0, h = 0;
    int rc = sharp_jpeg_size(jpeg_unknown_samp, jpeg_unknown_samp_len, &w, &h);
    if (rc == SHARP_E_JPEG) { printf("  built without turbojpeg, skipped\n"); return; }
    CHECK(rc == SHARP_OK && w == 160 && h == 160, "jpeg size rc %d %dx%d", rc, w, h);
    /* boxes at several x positions: with a known subsampling the crop starts at an iMCU boundary left of x0 */
    for (int x0 : {0, 8, 37, 70}) {
        const int box[4] = {x0, 30, x0 + 80, 130};
        sharp_features f;
        rc = sharp_measure_jpeg(jpeg_unknown_samp, jpeg_unknown_samp_len, box, 1600.0f, &f);
        CHECK(rc == SHARP_OK, "unknown subsampling, box x0 %d: rc %d", x0, rc);
        if (rc == SHARP_OK)
            CHECK(f.box[0] == x0 && f.box[2] == x0 + 80 && f.crop_h == 160 && std::isfinite(f.noise_ref),
                  "unknown subsampling, box x0 %d: box %d..%d crop %dx%d noise_ref %g", x0, f.box[0], f.box[2], f.crop_w, f.crop_h, f.noise_ref);
    }
}

/* ---------------------------------------------------------------- cr3 */
typedef std::vector<uint8_t> Bytes;
static void put32(Bytes &v, uint32_t x) { for (int i = 3; i >= 0; i--) v.push_back((uint8_t)(x >> (8 * i))); }
static void put64(Bytes &v, uint64_t x) { put32(v, (uint32_t)(x >> 32)); put32(v, (uint32_t)x); }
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
static void set32(Bytes &v, size_t at, uint32_t x) { for (int i = 0; i < 4; i++) v[at + i] = (uint8_t)(x >> (8 * (3 - i))); }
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
    Bytes stsz_p; put32(stsz_p, 0); put32(stsz_p, (uint32_t)sample.size()); put32(stsz_p, 1);
    Bytes frees;
    for (int i = 0; i < o.free_boxes; i++) { auto f = bx("free", {}); frees.insert(frees.end(), f.begin(), f.end()); }
    auto build = [&](uint64_t off) {
        Bytes co_p; put32(co_p, 0); put32(co_p, 1);
        if (o.co64) put64(co_p, off); else put32(co_p, (uint32_t)off);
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
static bool be_one(const Bytes &v, size_t at) { return v[at] == 0 && v[at + 1] == 0 && v[at + 2] == 0 && v[at + 3] == 1; }
static bool clean_rc(int rc)
{
    return rc == SHARP_OK || rc == SHARP_E_FORMAT || rc == SHARP_E_IO || rc == SHARP_E_HEVC || rc == SHARP_E_JPEG || rc == SHARP_E_SMALL;
}

static void test_cr3()
{
    const char *path = "robust_test_tmp.cr3";
    const Bytes jpg = {0xff, 0xd8, 0xff, 0xd9, 1, 2, 3, 4, 5, 6, 7, 8};
    auto locate = [&](const Bytes &file, uint64_t *off, uint64_t *sz) {
        if (!write_file(path, file)) { CHECK(false, "write %s", path); return SHARP_E_IO; }
        return sharp_cr3_jpeg(path, off, sz, nullptr);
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
            CHECK(rc == SHARP_OK && sz == jpg.size() && off + sz == f.size(), "valid %s: rc %d off %llu sz %llu", names[v], rc,
                  (unsigned long long)off, (unsigned long long)sz);
            void *buf = nullptr;
            rc = sharp_cr3_jpeg(path, &off, &sz, &buf);
            CHECK(rc == SHARP_OK && buf && !memcmp(buf, jpg.data(), jpg.size()), "valid %s read: rc %d", names[v], rc);
            sharp_free(buf);
        }
    }
    /* crafted damage: each must end the walk with SHARP_E_FORMAT (the old walk looped forever on the wraps) */
    {
        const Bytes good = cr3_file(jpg);
        const size_t moov = find_type(good, "moov"), trak = find_type(good, "trak"), stbl = find_type(good, "stbl");
        struct Case { const char *name; Bytes file; };
        std::vector<Case> cases;
        auto patched = [&](size_t at, uint32_t v) { Bytes f = good; set32(f, at, v); return f; };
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
        {   /* a child largesize inside moov that wraps back to the start of moov's payload */
            Bytes inner = bx64("uuid", {}, 0 - (uint64_t)0);
            Bytes f = cat({ftyp, bx("moov", cat({inner, bx("trak", {})})), bx("mdat", jpg)});
            set32(f, ftyp.size() + 8 + 8, 0xffffffffu); set32(f, ftyp.size() + 8 + 12, 0xfffffff8u);   /* largesize 2^64 - 8 */
            cases.push_back({"child largesize wrapping", f});
        }
        {   /* 100000 empty boxes before moov: bounded by the per-level box limit */
            Cr3Opt o;
            o.free_boxes = 100000;
            cases.push_back({"100000 free boxes", cr3_file(jpg, o)});
        }
        for (auto &c : cases) {
            rc = locate(c.file, &off, &sz);
            const bool valid = !strncmp(c.name, "stbl size 0", 11);
            CHECK(rc == (valid ? SHARP_OK : SHARP_E_FORMAT), "%s: rc %d", c.name, rc);
        }
    }
    /* random damage: 4000 files, each with 1-4 bytes of the header or a box size field changed, or truncated */
    {
        const Bytes good = cr3_file(jpg, Cr3Opt{true, false, false, false, 2});
        const size_t head = good.size() - jpg.size();
        std::vector<size_t> hdrs;   /* offsets of the box size fields */
        for (const char *t : {"ftyp", "free", "moov", "trak", "mdia", "minf", "stbl", "stsd", "CRAW", "JPEG", "stsz", "co64", "mdat"})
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
                if (be_one(f, at) && lcg(s) % 2) {   /* size 1: make the following 8 bytes a hostile largesize */
                    for (int i = 0; i < 8; i++) f[at + 8 + i] = (uint8_t)((lcg(s) & 1) ? 0xff : lcg(s));
                }
            } else {
                f.resize(lcg(s) % f.size());
            }
            void *buf = nullptr;
            rc = locate(f, &off, &sz);
            CHECK(clean_rc(rc), "random %d: locate rc %d", it, rc);
            rc = sharp_cr3_jpeg(path, &off, &sz, &buf);
            CHECK(clean_rc(rc), "random %d: read rc %d", it, rc);
            if (rc == SHARP_OK) { CHECK(buf && off + sz <= f.size(), "random %d: jpeg outside the file", it); n_ok++; }
            else { CHECK(!buf, "random %d: buffer on error", it); n_fmt++; }
            sharp_free(buf);
            if (it % 8 == 0) {   /* the measuring front end too */
                const int box[4] = {0, 0, 64, 64};
                sharp_features ft;
                rc = sharp_measure_cr3(path, box, 0.0f, &ft);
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
    const int box[4] = {100, 100, 300, 300};   /* analysed region: box + 32 px margin = [68, 332) */
    const float bad[] = {NAN, INFINITY, -INFINITY};
    const char *bad_name[] = {"NaN", "+inf", "-inf"};
    const int inside[][2] = {{200, 200}, {68, 68}, {331, 331}, {150, 331}};
    for (int isa = SHARP_ISA_SCALAR; isa <= SHARP_ISA_AVX512; isa++) {
        if (!sharp_isa_available(isa)) continue;
        CHECK(sharp_set_isa(isa) == isa, "set isa %d", isa);
        const char *in = sharp_isa_name(isa);
        sharp_features ref;
        int rc = sharp_measure_f32(clean.data(), W, H, W, box, 1600.0f, &ref);
        CHECK(rc == SHARP_OK, "%s: clean image rc %d", in, rc);
        /* a non-finite pixel inside the analysed region (box or margin): rejected by both entry points */
        for (int b = 0; b < 3; b++)
            for (auto &p : inside) {
                std::vector<float> img = clean;
                img[(size_t)p[1] * W + p[0]] = bad[b];
                sharp_features f;
                rc = sharp_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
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
            rc = sharp_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK && same_features(f, ref), "%s: non-finite outside the region changed the result (rc %d)", in, rc);
            /* the same with a row stride longer than the width, the extra columns non-finite */
            const int S = W + 13;
            std::vector<float> wide((size_t)S * H, NAN);
            for (int y = 0; y < H; y++) memcpy(&wide[(size_t)y * S], &clean[(size_t)y * W], sizeof(float) * W);
            rc = sharp_measure_f32(wide.data(), W, H, S, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK && same_features(f, ref), "%s: non-finite stride padding changed the result (rc %d)", in, rc);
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
            rc = sharp_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: huge %g: rc %d", in, hv, rc);
            sharp_debug d;
            rc = sharp_measure_debug_f32(img.data(), W, H, W, box, 1600.0f, &f, &d);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: debug, huge %g: rc %d", in, hv, rc);
            sharp_debug_free(&d);
            for (auto &v : img) v *= hv / 255.0f;   /* the whole image scaled up */
            rc = sharp_measure_f32(img.data(), W, H, W, box, 1600.0f, &f);
            CHECK(rc == SHARP_OK || rc == SHARP_E_ARG, "%s: scaled %g: rc %d", in, hv, rc);
        }
    }
    sharp_set_isa(-1);
}

int main(int argc, char **argv)
{
    const char *what = argc > 1 ? argv[1] : "all";
    const bool all = !strcmp(what, "all");
    if (all || !strcmp(what, "threads")) test_threads();
    if (all || !strcmp(what, "jpeg")) test_jpeg();
    if (all || !strcmp(what, "cr3")) test_cr3();
    if (all || !strcmp(what, "nan")) test_nan();
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails.load());
    return fails ? 1 : 0;
}
