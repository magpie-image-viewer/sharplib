/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests: SIMD paths against the scalar path (agreement within a tolerance), noise robustness of the
 * version-2 features and the default model under added low-pass grain, blur-series monotonicity on a
 * synthetic textured image, model kinds, small-box and API checks. */
#include "abi_compat.h"
#include <cmath>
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

static uint32_t rng = 12345u;
static float frand()
{
    rng = rng * 1664525u + 1013904223u;
    return (float)(rng >> 8) / 16777216.0f;
}
static float gauss()
{
    float u = frand() + 1e-7f, v = frand();
    return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v);
}

/* synthetic scene: blobs, a few step edges and stripes, blurred by sigma, plus noise */
static std::vector<uint8_t> scene(int W, int H, double sigma, float noise)
{
    std::vector<float> a((size_t)W * H, 90.0f);
    rng = 777u;
    for (int k = 0; k < 40; k++) {
        float cx = frand() * W, cy = frand() * H, r = 8 + frand() * 40, v = 30 + frand() * 190;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r) a[(size_t)y * W + x] = v;
    }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            if (((x / 7) + (y / 11)) % 5 == 0 && x > W / 2) a[(size_t)y * W + x] = 200.0f;
    /* separable Gaussian blur */
    if (sigma > 0) {
        int r = (int)std::ceil(3 * sigma);
        std::vector<float> k(2 * r + 1);
        double s = 0;
        for (int i = -r; i <= r; i++) {
            k[i + r] = (float)std::exp(-0.5 * i * i / (sigma * sigma));
            s += k[i + r];
        }
        for (auto &v : k) v = (float)(v / s);
        std::vector<float> t(a.size());
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0;
                for (int i = -r; i <= r; i++) {
                    int xx = std::min(std::max(x + i, 0), W - 1);
                    acc += k[i + r] * a[(size_t)y * W + xx];
                }
                t[(size_t)y * W + x] = acc;
            }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0;
                for (int i = -r; i <= r; i++) {
                    int yy = std::min(std::max(y + i, 0), H - 1);
                    acc += k[i + r] * t[(size_t)yy * W + x];
                }
                a[(size_t)y * W + x] = acc;
            }
    }
    std::vector<uint8_t> out(a.size());
    rng = 4242u;
    for (size_t i = 0; i < a.size(); i++) {
        float v = a[i] + noise * gauss();
        out[i] = (uint8_t)std::min(255.0f, std::max(0.0f, v + 0.5f));
    }
    return out;
}

/* add low-pass grain of standard deviation sd: white noise blurred by a 3x3 binomial kernel (the
 * embedded JPEG's grain is low-pass after demosaic, in-camera NR and quantisation), rescaled */
static std::vector<uint8_t> add_grain(const std::vector<uint8_t> &img, int W, int H, float sd, uint32_t seed)
{
    std::vector<float> n((size_t)W * H), t((size_t)W * H);
    rng = seed;
    for (auto &v : n) v = gauss();
    const float k[3] = {0.25f, 0.5f, 0.25f};
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float a = 0;
            for (int i = -1; i <= 1; i++) a += k[i + 1] * n[(size_t)y * W + std::min(std::max(x + i, 0), W - 1)];
            t[(size_t)y * W + x] = a;
        }
    std::vector<uint8_t> out(img.size());
    const float gain = sd / 0.6124f;   /* sd of the 2-D binomial-filtered unit white noise: 0.375 -> sqrt 0.6124 */
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float a = 0;
            for (int i = -1; i <= 1; i++) a += k[i + 1] * t[(size_t)std::min(std::max(y + i, 0), H - 1) * W + x];
            float v = img[(size_t)y * W + x] + gain * a;
            out[(size_t)y * W + x] = (uint8_t)std::min(255.0f, std::max(0.0f, v + 0.5f));
        }
    return out;
}

/* noise-robustness limits: es_n50 relative change, hf_n change (log units), p_sharp change */
/* texture without strong edges: grey 120 plus band-limited noise (white noise blurred by G(1), sd
 * `amp`), with flat 32 px squares on a 96 px grid (for the frame's grain estimate); then defocus
 * blur `sigma` and low-pass grain `grain` (add_grain) */
static std::vector<float> gblur_img(const std::vector<float> &a, int W, int H, double sigma)
{
    int r = (int)std::ceil(3 * sigma);
    std::vector<float> k(2 * r + 1), t(a.size()), o(a.size());
    double s = 0;
    for (int i = -r; i <= r; i++) {
        k[i + r] = (float)std::exp(-0.5 * i * i / (sigma * sigma));
        s += k[i + r];
    }
    for (auto &v : k) v = (float)(v / s);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float acc = 0;
            for (int i = -r; i <= r; i++) acc += k[i + r] * a[(size_t)y * W + std::min(std::max(x + i, 0), W - 1)];
            t[(size_t)y * W + x] = acc;
        }
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float acc = 0;
            for (int i = -r; i <= r; i++) acc += k[i + r] * t[(size_t)std::min(std::max(y + i, 0), H - 1) * W + x];
            o[(size_t)y * W + x] = acc;
        }
    return o;
}
static std::vector<uint8_t> add_grain(const std::vector<uint8_t> &img, int W, int H, float sd, uint32_t seed);
static std::vector<uint8_t> tex_scene(int W, int H, float amp, double sigma, float grain)
{
    std::vector<float> n((size_t)W * H);
    rng = 99u;
    for (auto &v : n) v = gauss();
    n = gblur_img(n, W, H, 1.0);
    double s2 = 0;
    for (float v : n) s2 += (double)v * v;
    const float g = amp / (float)std::sqrt(s2 / n.size());
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const bool flat = (x % 96) < 32 && (y % 96) < 32;
            n[(size_t)y * W + x] = 120.0f + (flat ? 0.0f : g * n[(size_t)y * W + x]);
        }
    if (sigma > 0) n = gblur_img(n, W, H, sigma);
    std::vector<uint8_t> out(n.size());
    for (size_t i = 0; i < n.size(); i++) out[i] = (uint8_t)std::min(255.0f, std::max(0.0f, n[i] + 0.5f));
    return grain > 0 ? add_grain(out, W, H, grain, 31337u) : out;
}

static const float RB_ES = 0.05f, RB_HF = 0.35f, RB_P = 0.10f;
/* limit on the change of the default model's contrast es_c50 - es_n50: 0.006, about a third of its
 * spread over real frames (sd 0.019), i.e. under 0.7 logit units at the default model's weight */
static const float RB_CON = 0.006f;

static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }
static bool close(float a, float b, float tol)
{ return (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b)); }

/* --- synthetic CR3 containers (ISO-BMFF boxes) for the CR3 front end ---------------------- */
static void put32(std::vector<uint8_t> &v, uint32_t x)
{
    for (int i = 3; i >= 0; i--) v.push_back((uint8_t)(x >> (8 * i)));
}
static std::vector<uint8_t> bx(const char *type, const std::vector<uint8_t> &payload)
{
    std::vector<uint8_t> v;
    put32(v, (uint32_t)(8 + payload.size()));
    v.insert(v.end(), type, type + 4);
    v.insert(v.end(), payload.begin(), payload.end());
    return v;
}
static std::vector<uint8_t> cat(std::initializer_list<std::vector<uint8_t>> parts)
{
    std::vector<uint8_t> v;
    for (auto &p : parts) v.insert(v.end(), p.begin(), p.end());
    return v;
}
/* ftyp crx, moov/trak/mdia/minf/stbl with a CRAW sample entry holding `codec` ("JPEG" or "hvcC"), stsz and
 * stco pointing at `sample` in mdat; with_stbl = false leaves out stbl */
static std::vector<uint8_t> cr3_file(const char *codec, const std::vector<uint8_t> &sample, bool with_stbl = true)
{
    std::vector<uint8_t> entry(78, 0);
    auto stsd = bx("stsd", cat({{0, 0, 0, 0, 0, 0, 0, 1}, bx("CRAW", cat({entry, bx(codec, {0, 0, 0, 0})}))}));
    std::vector<uint8_t> stsz_p;
    put32(stsz_p, 0);
    put32(stsz_p, (uint32_t)sample.size());
    put32(stsz_p, 1);
    auto ftyp = bx("ftyp", {'c', 'r', 'x', ' ', 0, 0, 0, 1});
    auto build = [&](uint32_t off) {
        std::vector<uint8_t> stco_p;
        put32(stco_p, 0);
        put32(stco_p, 1);
        put32(stco_p, off);
        auto stbl = bx("stbl", cat({stsd, bx("stsz", stsz_p), bx("stco", stco_p)}));
        auto minf = bx("minf", with_stbl ? stbl : std::vector<uint8_t>{});
        return cat({ftyp, bx("moov", bx("trak", bx("mdia", minf)))});
    };
    uint32_t off = (uint32_t)(build(0).size() + 8);
    return cat({build(off), bx("mdat", sample)});
}
static bool write_file(const char *path, const std::vector<uint8_t> &v)
{
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = fwrite(v.data(), 1, v.size(), fp) == v.size();
    return fclose(fp) == 0 && ok;
}

int main()
{
    printf("sharp %d, best isa %s\n", (int)sharp_abi_version(), sharp_isa_name(t_get_isa()));
    const int W = 700, H = 520;
    int box[4] = {60, 40, 640, 480};

    /* --- ABI version and structure sizes --- */
    CHECK(sharp_abi_version() == SHARP_ABI_VERSION && SHARP_ABI_VERSION == 4, "abi version");
    CHECK(sharp_struct_size(SHARP_STRUCT_FEATURES) == (int32_t)sizeof(sharp_features), "features size");
    CHECK(sharp_struct_size(SHARP_STRUCT_DEBUG) == (int32_t)sizeof(sharp_debug), "debug size");
    CHECK(sharp_struct_size(SHARP_STRUCT_MODEL) == (int32_t)sizeof(sharp_model), "model size");
    CHECK(sharp_struct_size(SHARP_STRUCT_CRAWL) == (int32_t)sizeof(sharp_crawl_res), "crawl size");
    CHECK(sharp_struct_size(0) == 0 && sharp_struct_size(1000) == 0, "unknown struct id");

    /* --- ISA agreement (within a tolerance: reductions differ in order, the AVX-512 unit may use FMA) --- */
    sharp_model mdef;
    sharp_model_default(&mdef);
    for (float noise : {0.0f, 3.0f, 12.0f}) {
        auto img = scene(W, H, 1.2, noise);
        sharp_features ref;
        t_set_isa(SHARP_ISA_SCALAR);
        CHECK(t_measure_u8(img.data(), W, H, W, box, 3200.0f, &ref) == 0, "scalar measure");
        for (int isa = SHARP_ISA_AVX2; isa <= SHARP_ISA_AVX512; isa++) {
            if (!t_isa_available(isa)) {
                printf("  %s: not available on this CPU, skipped\n", sharp_isa_name(isa));
                continue;
            }
            CHECK(t_set_isa(isa) == isa, "set isa %d", isa);
            sharp_features f;
            CHECK(t_measure_u8(img.data(), W, H, W, box, 3200.0f, &f) == 0, "%s measure", sharp_isa_name(isa));
            const char *nm = sharp_isa_name(isa);
            CHECK(close(f.noise_sigma, ref.noise_sigma, 1e-3f) && close(f.noise_ref, ref.noise_ref, 1e-3f),
                  "%s noise %g/%g vs %g/%g", nm, f.noise_sigma, f.noise_ref, ref.noise_sigma, ref.noise_ref);
            CHECK(close(f.es_q75, ref.es_q75, 0.01f) && close(f.es_q50, ref.es_q50, 0.01f) &&
                      close(f.es_max, ref.es_max, 0.01f),
                  "%s es %g/%g/%g vs %g/%g/%g", nm, f.es_q50, f.es_q75, f.es_max, ref.es_q50, ref.es_q75, ref.es_max);
            CHECK(close(f.es_n50, ref.es_n50, 0.01f) && close(f.es_n75, ref.es_n75, 0.01f), "%s es_n %g/%g vs %g/%g",
                  nm, f.es_n50, f.es_n75, ref.es_n50, ref.es_n75);
            CHECK(close(f.es_c50, ref.es_c50, 0.01f) && close(f.es_c75, ref.es_c75, 0.01f), "%s es_c %g/%g vs %g/%g",
                  nm, f.es_c50, f.es_c75, ref.es_c50, ref.es_c75);
            CHECK(std::abs(f.tiles - ref.tiles) <= 1 && std::abs(f.tiles_n - ref.tiles_n) <= 1 &&
                      std::abs(f.tiles_c - ref.tiles_c) <= 1,
                  "%s tiles %d/%d/%d vs %d/%d/%d", nm, f.tiles, f.tiles_n, f.tiles_c, ref.tiles, ref.tiles_n,
                  ref.tiles_c);
            CHECK(close(f.ob_med, ref.ob_med, 0.02f) && close(f.ob_q25, ref.ob_q25, 0.02f) &&
                      std::abs(f.ob_n - ref.ob_n) <= 2,
                  "%s ob %g/%g n %d vs %g/%g n %d", nm, f.ob_med, f.ob_q25, f.ob_n, ref.ob_med, ref.ob_q25, ref.ob_n);
            CHECK(close(f.hf_snr, ref.hf_snr, 1e-3f) && close(f.hp_snr, ref.hp_snr, 1e-3f) &&
                      close(f.hf_n, ref.hf_n, 1e-3f) && close(f.hp_n, ref.hp_n, 1e-3f),
                  "%s hf %g/%g/%g/%g vs %g/%g/%g/%g", nm, f.hf_snr, f.hp_snr, f.hf_n, f.hp_n, ref.hf_snr, ref.hp_snr,
                  ref.hf_n, ref.hp_n);
            CHECK(f.tx_ok == ref.tx_ok && close(f.tx, ref.tx, 1e-3f) && close(f.tx_s, ref.tx_s, 1e-3f),
                  "%s tx %g ok %d s %g vs %g ok %d s %g", nm, f.tx, f.tx_ok, f.tx_s, ref.tx, ref.tx_ok, ref.tx_s);
            /* the band may differ only when p_sharp sits at a threshold */
            bool near_t = false;
            for (float t : {mdef.t_sharp, mdef.t_likely, mdef.t_unsure}) near_t |= std::fabs(ref.p_sharp - t) < 0.02f;
            CHECK(close(f.p_sharp, ref.p_sharp, 0.01f) && (f.level == ref.level || near_t), "%s p %g band %d vs %g %d",
                  nm, f.p_sharp, f.level, ref.p_sharp, ref.level);
            printf("  noise %4.1f %-7s es_q75 %.4f es_n50 %.4f hf %.4f hf_n %.4f ob %.3f (n %d) sn %.3f p %.3f %s  "
                   "%.2f ms\n",
                   noise, nm, f.es_q75, f.es_n50, f.hf_snr, f.hf_n, f.ob_med, f.ob_n, f.noise_sigma, f.p_sharp,
                   sharp_level_name(f.level), f.ms);
        }
        t_set_isa(-1);
    }

    /* --- noise robustness: low-pass grain added to a sharp and a soft scene ---------------------
     * The version-2 features must stay close to their values at the base grain (hf_n much closer than
     * hf_snr, which falls by 1-2.6 log units here); the default model's p_sharp must barely move.
     * The synthetic grain is signal-independent while the NLF template is not, so hf_n still drifts a
     * little on the soft scene; the realistic check is the ISO ladder (README). */
    for (double s : {1.0, 2.0}) {
        auto base = add_grain(scene(W, H, s, 0.0f), W, H, 1.5f, 99u);
        sharp_features f0;
        CHECK(t_measure_u8(base.data(), W, H, W, box, 800.0f, &f0) == 0, "grain base");
        printf("  grain, sigma %.1f: base es_q50 %.4f es_n50 %.4f es_c50 %.4f hf_snr %.3f hf_n %.3f p %.3f\n", s,
               f0.es_q50, f0.es_n50, f0.es_c50, f0.hf_snr, f0.hf_n, f0.p_sharp);
        for (float sd : {3.0f, 5.0f, 7.0f}) {
            auto img = add_grain(scene(W, H, s, 0.0f), W, H, std::sqrt(1.5f * 1.5f + sd * sd), 99u);
            sharp_features f;
            CHECK(t_measure_u8(img.data(), W, H, W, box, 800.0f, &f) == 0, "grain %g", sd);
            const float d_esq = f.es_q50 - f0.es_q50, d_esn = f.es_n50 - f0.es_n50, d_esc = f.es_c50 - f0.es_c50;
            const float d_con = (f.es_c50 - f.es_n50) - (f0.es_c50 - f0.es_n50);
            printf("    sd %.0f: d es_c50 %+.4f contrast es_c50 - es_n50 %+.4f\n", sd, d_esc, d_con);
            CHECK(std::fabs(d_esc) < RB_ES * std::fabs(f0.es_c50), "es_c50 moved %g at grain %g, sigma %g", d_esc, sd,
                  s);
            CHECK(std::fabs(d_con) < RB_CON, "contrast moved %g at grain %g, sigma %g", d_con, sd, s);
            const float d_hfs = f.hf_snr - f0.hf_snr, d_hfn = f.hf_n - f0.hf_n;
            printf("    sd %.0f: d es_q50 %+.4f es_n50 %+.4f  d hf_snr %+.3f hf_n %+.3f  p %.3f (d %+.3f) %s\n", sd,
                   d_esq, d_esn, d_hfs, d_hfn, f.p_sharp, f.p_sharp - f0.p_sharp, sharp_level_name(f.level));
            CHECK(std::fabs(d_esn) < RB_ES * std::fabs(f0.es_n50), "es_n50 moved %g (es_q50 %g) at grain %g, sigma %g",
                  d_esn, d_esq, sd, s);
            CHECK(std::fabs(d_hfn) < RB_HF && std::fabs(d_hfn) < std::fabs(d_hfs),
                  "hf_n moved %g (hf_snr %g) at grain %g, sigma %g", d_hfn, d_hfs, sd, s);
            CHECK(std::fabs(f.p_sharp - f0.p_sharp) < RB_P, "p_sharp moved %g at grain %g, sigma %g",
                  f.p_sharp - f0.p_sharp, sd, s);
        }
    }

    /* --- box placement: es_n / es_c average the 160 px tile grid over 4 offsets (40 px apart), so
     * moving the box by part of a tile barely changes them; tiles_n / tiles_c stay close as well --- */
    {
        auto img = scene(W, H, 1.2, 3.0f);
        int b0[4] = {60, 40, 540, 480};
        sharp_features f0;
        CHECK(t_measure_u8(img.data(), W, H, W, b0, 3200.0f, &f0) == 0, "placement base");
        printf("  box placement: base es_c50 %.5f es_n50 %.5f tiles_c %d\n", f0.es_c50, f0.es_n50, f0.tiles_c);
        for (int dx : {20, 40, 60, 100}) {
            int b1[4] = {b0[0] + dx, b0[1], b0[2] + dx, b0[3]};
            sharp_features f;
            CHECK(t_measure_u8(img.data(), W, H, W, b1, 3200.0f, &f) == 0, "placement %d", dx);
            const float rc = (f.es_c50 - f0.es_c50) / f0.es_c50, rn = (f.es_n50 - f0.es_n50) / f0.es_n50;
            printf("    dx %3d: rel d es_c50 %+.4f es_n50 %+.4f tiles_c %d p %.3f (d %+.3f)\n", dx, rc, rn, f.tiles_c,
                   f.p_sharp, f.p_sharp - f0.p_sharp);
            if (dx <= 40) {   /* larger shifts also change the content inside the box */
                CHECK(std::fabs(rc) < 0.03f && std::fabs(rn) < 0.05f, "placement dx %d: es_c50 %+g es_n50 %+g relative",
                      dx, rc, rn);
                CHECK(std::abs(f.tiles_c - f0.tiles_c) <= 1, "placement dx %d: tiles_c %d vs %d", dx, f.tiles_c,
                      f0.tiles_c);
            }
        }
    }

    /* --- model kinds -------------------------------------------------------------------- */
    {
        auto img = scene(W, H, 1.0, 2.0f);
        sharp_features f;
        sharp_model m, leg;
        t_measure_u8(img.data(), W, H, W, box, 3200.0f, &f);
        sharp_model_get(&m);
        CHECK(m.kind == SHARP_MODEL_CONTRAST && m.b_iso == 0.0f, "default model kind %d b_iso %g", m.kind, m.b_iso);
        sharp_model_legacy(&leg);
        CHECK(leg.kind == SHARP_MODEL_LEGACY, "legacy model kind %d", leg.kind);
        const float p_def = f.p_sharp;
        {   /* the default (contrast) kind: z = b0 + b_es es_c50 + b_es2 es_n50 + ob term, no ISO term */
            const float zc = m.b0 + m.b_es * f.es_c50 + m.b_es2 * f.es_n50 +
                             (std::isfinite(f.ob_q25) ? m.b_ob * f.ob_q25 : m.ob_missing);
            CHECK(close(p_def, 1.0f / (1.0f + std::exp(-zc)), 1e-4f), "contrast classify p %g vs %g", p_def,
                  1.0f / (1.0f + std::exp(-zc)));
            CHECK(m.b_es > 0.0f && m.b_es2 < 0.0f, "contrast weights b_es %g b_es2 %g", m.b_es, m.b_es2);
            sharp_features g = f;
            sharp_classify(&g, 25600.0f);
            CHECK(close(g.p_sharp, p_def, 1e-6f), "default p depends on ISO: %g vs %g", g.p_sharp, p_def);
        }
        sharp_model_set(&leg);
        sharp_classify(&f, 3200.0f);
        const float es = f.es_q75, hf = f.hf_snr, hp = f.hp_snr;
        const float z = leg.b0 + leg.b_es * es + leg.b_hf * hf + leg.b_hp * hp +
                        leg.b_iso * std::log2(3200.0f / 1600.0f) +
                        (std::isfinite(f.ob_q25) ? leg.b_ob * f.ob_q25 : leg.ob_missing);
        CHECK(close(f.p_sharp, 1.0f / (1.0f + std::exp(-z)), 1e-4f), "legacy classify p %g vs %g", f.p_sharp,
              1.0f / (1.0f + std::exp(-z)));
        sharp_model_set(&m);
        sharp_classify(&f, 3200.0f);
        CHECK(close(f.p_sharp, p_def, 1e-6f), "default classify p %g vs %g", f.p_sharp, p_def);
    }

    /* --- blur series: steepness falls, outline blur rises, hf falls ------------------ */
    for (float noise : {0.0f, 8.0f}) {
        float prev_es = 1e9f, prev_ob = -1.0f, prev_hf = 1e9f;
        printf("  blur series, noise %.0f:", noise);
        for (double s : {0.6, 1.0, 1.5, 2.0, 3.0, 4.0}) {
            auto img = scene(W, H, s, noise);
            sharp_features f;
            CHECK(t_measure_u8(img.data(), W, H, W, box, 1600.0f, &f) == 0, "blur %g", s);
            printf(" [s=%.1f es %.3f ob %.2f hf %.2f sn %.2f]", s, f.es_q75, f.ob_med, f.hf_snr, f.noise_sigma);
            CHECK(std::isnan(f.es_q75) || f.es_q75 < prev_es, "es_q75 not decreasing at sigma %g (%g >= %g)", s,
                  f.es_q75, prev_es);
            CHECK(std::isnan(f.ob_med) || f.ob_med > prev_ob, "ob_med not increasing at sigma %g (%g <= %g)", s,
                  f.ob_med, prev_ob);
            if (noise > 0) {
                CHECK(f.hf_snr < prev_hf, "hf_snr not decreasing at sigma %g", s);
                /* the divisor 0.62 is calibrated on camera JPEGs, whose grain is not white: on white
                 * noise the sigma-1 residual keeps 0.87 of the sigma, so the estimate reads 1.41x */
                CHECK(std::fabs(f.noise_sigma - 1.41f * noise) < 0.25f * noise, "noise sigma %g for true %g",
                      f.noise_sigma, noise);
            } else CHECK(std::isnan(f.hf_snr) && std::isnan(f.noise_sigma), "noise-free image: sn / hf must be NaN");
            if (s <= 3.0) CHECK(std::isfinite(f.es_q75), "es_q75 NaN at sigma %g", s);
            if (std::isfinite(f.es_q75)) prev_es = f.es_q75;
            if (!std::isnan(f.ob_med)) prev_ob = f.ob_med;
            prev_hf = f.hf_snr;
        }
        printf("\n");
    }

    /* --- clipped highlights and crushed shadows: a blown sky (255) or a crushed shadow (0) is perfectly
     * flat and has no grain, so its blocks would win the flattest-quarter selection and pull the noise
     * estimate to zero (NaN once they fill the quarter). They must neither be selected nor move the
     * range threshold: the noise estimates match the ones of the clean region of the same scene
     * measured alone, and the ISA paths agree on the clipped image --- */
    {
        const float noise = 4.0f;
        auto img = scene(W, H, 1.2, noise);
        printf("  clipped areas:");
        /* The left `frac` of the columns is blown and the bottom eighth of the other columns crushed to 0.
         * level 255: the sky is exactly 255 (zero sigma); frac 0.45: the clipped blocks outnumber the
         * flattest quarter (the old estimate was NaN).
         * level 252: a bright area whose grain is cut at 255 (about a third of its pixels at 254 - 255): low
         * but nonzero sigma, the case of a partly blown sky (the old noise sigma was 20 % low, and the old
         * grain energy, divided by the small noise level function near white, 3.6 times too high) */
        struct {
            double frac;
            int level;
        } cases[] = {{0.45, 255}, {0.45, 252}};
        for (const auto &cs : cases) {
            const double frac = cs.frac;
            auto cl = img;
            const int xb = (int)(frac * W), yc = H - H / 8;
            rng = 99u;
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    uint8_t &v = cl[(size_t)y * W + x];
                    if (x < xb)
                        v = cs.level == 255
                                ? 255
                                : (uint8_t)std::min(255.0f, std::max(0.0f, cs.level + noise * gauss() + 0.5f));
                    else if (y >= yc) v = 0;
                }
            sharp_features f;
            CHECK(t_measure_u8(cl.data(), W, H, W, box, 0.0f, &f) == 0, "clip %g", frac);
            /* the clean-region reference: the unclipped image cut to the blocks of the analysed region
             * (box + 32 px, 16 px blocks from its corner) that hold no clipped pixel, measured whole */
            const int rx = box[0] - 32, ry = box[1] - 32, rx1 = rx + (box[2] - box[0] + 64) / 16 * 16;
            const int cx0 = rx + (xb - rx + 15) / 16 * 16, cy1 = ry + (yc - ry) / 16 * 16;
            const int cw = rx1 - cx0, ch = cy1 - ry;
            int cbox[4] = {32, 32, cw - 32, ch - 32};
            sharp_features fc;
            CHECK(t_measure_u8(&img[(size_t)ry * W + cx0], cw, ch, W, cbox, 0.0f, &fc) == 0, "clean region %g", frac);
            printf(" [blown %.2f at %d: sn %.3f ref %.3f, clean region sn %.3f ref %.3f]", frac, cs.level,
                   f.noise_sigma, f.noise_ref, fc.noise_sigma, fc.noise_ref);
            CHECK(std::isfinite(f.noise_sigma) && std::fabs(f.noise_sigma - fc.noise_sigma) < 0.05f * fc.noise_sigma,
                  "blown %g at %d: noise sigma %g, clean region %g", frac, cs.level, f.noise_sigma, fc.noise_sigma);
            CHECK(std::isfinite(f.noise_ref) && std::fabs(f.noise_ref - fc.noise_ref) < 0.05f * fc.noise_ref,
                  "blown %g at %d: noise ref %g, clean region %g", frac, cs.level, f.noise_ref, fc.noise_ref);
            t_set_isa(SHARP_ISA_SCALAR);
            sharp_features r0;
            t_measure_u8(cl.data(), W, H, W, box, 800.0f, &r0);
            for (int isa = SHARP_ISA_AVX2; isa <= SHARP_ISA_AVX512; isa++) {
                if (!t_isa_available(isa)) continue;
                t_set_isa(isa);
                sharp_features r1;
                t_measure_u8(cl.data(), W, H, W, box, 800.0f, &r1);
                CHECK(close(r1.noise_sigma, r0.noise_sigma, 1e-3f) && close(r1.noise_ref, r0.noise_ref, 1e-3f),
                      "blown %g, %s: noise %g ref %g vs scalar %g %g", frac, sharp_isa_name(isa), r1.noise_sigma,
                      r1.noise_ref, r0.noise_sigma, r0.noise_ref);
            }
            t_set_isa(-1);
        }
        printf("\n");
        /* every block clipped: no estimate, as before */
        std::vector<uint8_t> white((size_t)W * H, 255);
        for (size_t i = 0; i < white.size(); i += 97)
            white[i] = 200;   /* some range, still over 1/16 clipped per block */
        sharp_features fw;
        CHECK(t_measure_u8(white.data(), W, H, W, box, 800.0f, &fw) == 0, "white");
        CHECK(std::isnan(fw.noise_sigma) && std::isnan(fw.noise_ref), "all clipped: noise %g ref %g", fw.noise_sigma,
              fw.noise_ref);
    }

    /* --- API edge cases ---------------------------------------------------------------- */
    {
        auto img = scene(W, H, 1.0, 2.0f);
        sharp_features f;
        int small[4] = {10, 10, 30, 30};
        CHECK(t_measure_u8(img.data(), W, H, W, small, 0, &f) == IC_E_SMALL, "small box");
        int outside[4] = {-100, -100, 200, 200};
        CHECK(t_measure_u8(img.data(), W, H, W, outside, 0, &f) == 0 && f.box.x0 == 0 && f.box.y0 == 0, "clipped box");
        int huge[4] = {-5000 + W / 2, -5000 + H / 2, 5000 + W / 2, 5000 + H / 2};
        CHECK(t_measure_u8(img.data(), W, H, W, huge, 0, &f) == 0 && f.box.x1 == W && f.box.y1 == H, "huge box");
        /* stride: the same image embedded in a wider buffer gives the same features */
        std::vector<uint8_t> wide((size_t)(W + 37) * H, 0);
        for (int y = 0; y < H; y++) memcpy(&wide[(size_t)y * (W + 37)], &img[(size_t)y * W], W);
        sharp_features a, b;
        t_measure_u8(img.data(), W, H, W, box, 800, &a);
        t_measure_u8(wide.data(), W, H, W + 37, box, 800, &b);
        CHECK(same(a.es_q75, b.es_q75) && same(a.hf_snr, b.hf_snr) && same(a.ob_med, b.ob_med), "stride");
        CHECK(t_set_isa(99) == IC_E_ARG, "bad isa");
        t_set_isa(-1);
        /* flat image: no edges */
        std::vector<uint8_t> flat((size_t)W * H, 128);
        int rc = t_measure_u8(flat.data(), W, H, W, box, 800, &f);
        CHECK(rc == 0 && f.tiles == 0, "flat image tiles %d", f.tiles);
    }
    /* --- texture measure: a box of fine texture without strong edges. No edge tile qualifies, so
     * the edge features give 'noedge'; tx separates the sharp texture from the defocused one, the
     * noedge fallback bands them, grain does not raise tx on the defocused texture, and the ISA paths
     * agree --- */
    {
        sharp_features f0, f1;
        auto sharp_img = tex_scene(W, H, 5.0f, 0.0, 0.0f), soft_img = tex_scene(W, H, 5.0f, 3.0, 0.0f);
        t_measure_u8(sharp_img.data(), W, H, W, box, 0.0f, &f0);
        t_measure_u8(soft_img.data(), W, H, W, box, 0.0f, &f1);
        printf("  texture: sharp tx %.3f ok %d s %.2f p %.3f %s (tiles_c %d); defocused tx %.3f ok %d s %.2f p %.3f %s "
               "(tiles_c %d)\n",
               f0.tx, f0.tx_ok, f0.tx_s, f0.p_tex, sharp_level_name(f0.level), f0.tiles_c, f1.tx, f1.tx_ok, f1.tx_s,
               f1.p_tex, sharp_level_name(f1.level), f1.tiles_c);
        CHECK(f0.tiles_c == 0 && f1.tiles_c == 0, "texture scene has edge tiles %d/%d", f0.tiles_c, f1.tiles_c);
        CHECK(f0.tx_ok && f0.tx > 0.5f && f0.p_tex > 0.8f, "sharp texture tx %g ok %d", f0.tx, f0.tx_ok);
        CHECK(f1.tx_ok && f1.tx < 0.15f && f1.p_tex < 0.2f, "defocused texture tx %g ok %d", f1.tx, f1.tx_ok);
        CHECK(f0.level == SHARP_LEVEL_SHARP && f0.p_sharp == f0.p_tex, "sharp texture band %s",
              sharp_level_name(f0.level));
        CHECK(f1.level == SHARP_LEVEL_SOFT, "defocused texture band %s", sharp_level_name(f1.level));
        for (float gsd : {1.5f, 3.0f}) {
            auto sg = tex_scene(W, H, 5.0f, 0.0, gsd), dg = tex_scene(W, H, 5.0f, 3.0, gsd);
            sharp_features a, b;
            t_measure_u8(sg.data(), W, H, W, box, 0.0f, &a);
            t_measure_u8(dg.data(), W, H, W, box, 0.0f, &b);
            printf("    grain sd %.1f: sharp tx %.3f ok %d s %.2f; defocused tx %.3f ok %d s %.2f\n", gsd, a.tx,
                   a.tx_ok, a.tx_s, b.tx, b.tx_ok, b.tx_s);
            CHECK(a.tx_ok && a.tx > 0.3f, "grain %g: sharp texture tx %g ok %d", gsd, a.tx, a.tx_ok);
            CHECK(!b.tx_ok || b.tx <= f1.tx + 0.05f, "grain %g: defocused texture tx %g rose from %g", gsd, b.tx,
                  f1.tx);
        }
        /* with an ISO the prior caps the grain; the sharp texture stays valid and high */
        sharp_features fi;
        t_measure_u8(sharp_img.data(), W, H, W, box, 3200.0f, &fi);
        CHECK(fi.tx_ok && fi.tx > 0.5f, "sharp texture at ISO 3200 tx %g ok %d", fi.tx, fi.tx_ok);
        t_set_isa(SHARP_ISA_SCALAR);
        sharp_features r0;
        t_measure_u8(sharp_img.data(), W, H, W, box, 1600.0f, &r0);
        for (int isa = SHARP_ISA_AVX2; isa <= SHARP_ISA_AVX512; isa++) {
            if (!t_isa_available(isa)) continue;
            t_set_isa(isa);
            sharp_features r1;
            t_measure_u8(sharp_img.data(), W, H, W, box, 1600.0f, &r1);
            CHECK(r1.tx_ok == r0.tx_ok && close(r1.tx, r0.tx, 1e-3f) && r1.level == r0.level,
                  "%s texture tx %g band %d vs scalar %g %d", sharp_isa_name(isa), r1.tx, r1.level, r0.tx, r0.level);
        }
        t_set_isa(-1);
        /* flat box: no texture, tx_ok 0 */
        std::vector<uint8_t> flat((size_t)W * H, 128);
        sharp_features ff;
        t_measure_u8(flat.data(), W, H, W, box, 800.0f, &ff);
        CHECK(!ff.tx_ok && std::isnan(ff.tx) && ff.level != SHARP_LEVEL_SHARP, "flat box tx %g ok %d", ff.tx, ff.tx_ok);
    }
    /* --- CR3 front end: clean error codes on layouts other than a CRAW/JPEG first track --- */
    {
        const char *path = "sharp_test_synthetic.cr3";
        std::vector<uint8_t> jpg = {0xff, 0xd8, 0xff, 0xd9, 1, 2, 3, 4};
        sharp_blob *buf = nullptr;
        CHECK(write_file(path, cr3_file("JPEG", jpg)), "write %s", path);
        int rc = sharp_cr3_jpeg(path, &buf);
        CHECK(rc == IC_OK && buf && buf->size == jpg.size() && !memcmp(buf->data, jpg.data(), jpg.size()) &&
                  buf->offset > 0,
              "cr3 jpeg rc %d", rc);
        sharp_free_blob(buf);
        buf = nullptr;
        CHECK(write_file(path, cr3_file("hvcC", jpg)), "write %s", path);
        CHECK((rc = sharp_cr3_jpeg(path, &buf)) == IC_E_DECODE && !buf, "hdr pq read rc %d", rc);
        const int b4[4] = {0, 0, 64, 64};
        const ic_box ib4 = t_box(b4);
        sharp_features f;
        CHECK((rc = sharp_measure_cr3(path, &ib4, 0, &f)) == IC_E_DECODE, "hdr pq measure rc %d", rc);
        CHECK(write_file(path, cr3_file("JPEG", jpg, false)), "write %s", path);
        CHECK((rc = sharp_cr3_jpeg(path, &buf)) == IC_E_FORMAT && !buf, "no stbl rc %d", rc);
        std::vector<uint8_t> not_jpeg = {1, 2, 3, 4, 5, 6};
        CHECK(write_file(path, cr3_file("JPEG", not_jpeg)), "write %s", path);
        CHECK((rc = sharp_cr3_jpeg(path, &buf)) == IC_E_FORMAT && !buf, "not a jpeg rc %d", rc);
        /* a damaged top-level box: 64-bit size of 2^60 must end the walk, not allocate */
        auto bad = cat({bx("ftyp", {'c', 'r', 'x', ' '}), {0, 0, 0, 1, 'u', 'u', 'i', 'd', 0x10, 0, 0, 0, 0, 0, 0, 0}});
        CHECK(write_file(path, bad), "write %s", path);
        CHECK((rc = sharp_cr3_jpeg(path, &buf)) == IC_E_FORMAT && !buf, "damaged box rc %d", rc);
        CHECK((rc = sharp_cr3_jpeg("no/such/file.cr3", &buf)) == IC_E_IO && !buf, "missing file rc %d", rc);
        remove(path);
    }
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails);
    return fails ? 1 : 0;
}
