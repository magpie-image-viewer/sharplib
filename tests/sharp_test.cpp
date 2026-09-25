/* Tests: SIMD paths against the scalar path (element-wise features bit-exact, reductions within
 * tolerance), blur-series monotonicity on a synthetic textured image, small-box and API checks. */
#include "sharp.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint32_t rng = 12345u;
static float frand() { rng = rng * 1664525u + 1013904223u; return (float)(rng >> 8) / 16777216.0f; }
static float gauss() { float u = frand() + 1e-7f, v = frand(); return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v); }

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
        for (int i = -r; i <= r; i++) { k[i + r] = (float)std::exp(-0.5 * i * i / (sigma * sigma)); s += k[i + r]; }
        for (auto &v : k) v = (float)(v / s);
        std::vector<float> t(a.size());
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0;
                for (int i = -r; i <= r; i++) { int xx = std::min(std::max(x + i, 0), W - 1); acc += k[i + r] * a[(size_t)y * W + xx]; }
                t[(size_t)y * W + x] = acc;
            }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float acc = 0;
                for (int i = -r; i <= r; i++) { int yy = std::min(std::max(y + i, 0), H - 1); acc += k[i + r] * t[(size_t)yy * W + x]; }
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

static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }
static bool close(float a, float b, float tol) { return (std::isnan(a) && std::isnan(b)) || std::fabs(a - b) <= tol * std::max(1.0f, std::fabs(b)); }

int main()
{
    printf("sharp %d, best isa %s\n", sharp_version(), sharp_isa_name(sharp_get_isa()));
    const int W = 700, H = 520;
    int box[4] = {60, 40, 640, 480};

    /* --- ISA equivalence ------------------------------------------------------------- */
    for (float noise : {0.0f, 3.0f, 12.0f}) {
        auto img = scene(W, H, 1.2, noise);
        sharp_features ref;
        sharp_set_isa(SHARP_ISA_SCALAR);
        CHECK(sharp_measure_u8(img.data(), W, H, W, box, 3200.0f, &ref) == 0, "scalar measure");
        for (int isa = SHARP_ISA_AVX2; isa <= SHARP_ISA_AVX512; isa++) {
            if (!sharp_isa_available(isa)) { printf("  %s: not available on this CPU, skipped\n", sharp_isa_name(isa)); continue; }
            CHECK(sharp_set_isa(isa) == isa, "set isa %d", isa);
            sharp_features f;
            CHECK(sharp_measure_u8(img.data(), W, H, W, box, 3200.0f, &f) == 0, "%s measure", sharp_isa_name(isa));
            /* element-wise pipelines: identical selections and quantiles */
            CHECK(same(f.noise_sigma, ref.noise_sigma), "%s noise_sigma %g vs %g", sharp_isa_name(isa), f.noise_sigma, ref.noise_sigma);
            CHECK(same(f.es_q75, ref.es_q75) && same(f.es_q50, ref.es_q50) && same(f.es_max, ref.es_max),
                  "%s es %g/%g/%g vs %g/%g/%g", sharp_isa_name(isa), f.es_q50, f.es_q75, f.es_max, ref.es_q50, ref.es_q75, ref.es_max);
            CHECK(f.tiles == ref.tiles && f.edge_px == ref.edge_px, "%s tiles %d/%d vs %d/%d", sharp_isa_name(isa), f.tiles, f.edge_px, ref.tiles, ref.edge_px);
            CHECK(same(f.ob_med, ref.ob_med) && same(f.ob_q25, ref.ob_q25) && f.ob_n == ref.ob_n && f.ob_cand == ref.ob_cand,
                  "%s ob %g/%g n %d/%d vs %g/%g n %d/%d", sharp_isa_name(isa), f.ob_med, f.ob_q25, f.ob_n, f.ob_cand, ref.ob_med, ref.ob_q25, ref.ob_n, ref.ob_cand);
            /* reductions: summation order differs with the vector width */
            CHECK(close(f.hf_snr, ref.hf_snr, 1e-5f) && close(f.hp_snr, ref.hp_snr, 1e-5f),
                  "%s hf %g/%g vs %g/%g", sharp_isa_name(isa), f.hf_snr, f.hp_snr, ref.hf_snr, ref.hp_snr);
            CHECK(close(f.p_sharp, ref.p_sharp, 1e-5f) && f.band == ref.band, "%s p %g band %d vs %g %d", sharp_isa_name(isa), f.p_sharp, f.band, ref.p_sharp, ref.band);
            printf("  noise %4.1f %-7s es_q75 %.4f hf %.4f ob %.3f (n %d) sn %.3f p %.3f %s  %.2f ms\n", noise, sharp_isa_name(isa),
                   f.es_q75, f.hf_snr, f.ob_med, f.ob_n, f.noise_sigma, f.p_sharp, sharp_band_name(f.band), f.ms);
        }
        sharp_set_isa(-1);
    }

    /* --- blur series: steepness falls, outline blur rises, hf falls ------------------ */
    for (float noise : {0.0f, 8.0f}) {
        float prev_es = 1e9f, prev_ob = -1.0f, prev_hf = 1e9f;
        printf("  blur series, noise %.0f:", noise);
        for (double s : {0.6, 1.0, 1.5, 2.0, 3.0, 4.0}) {
            auto img = scene(W, H, s, noise);
            sharp_features f;
            CHECK(sharp_measure_u8(img.data(), W, H, W, box, 1600.0f, &f) == 0, "blur %g", s);
            printf(" [s=%.1f es %.3f ob %.2f hf %.2f sn %.2f]", s, f.es_q75, f.ob_med, f.hf_snr, f.noise_sigma);
            CHECK(std::isnan(f.es_q75) || f.es_q75 < prev_es, "es_q75 not decreasing at sigma %g (%g >= %g)", s, f.es_q75, prev_es);
            CHECK(std::isnan(f.ob_med) || f.ob_med > prev_ob, "ob_med not increasing at sigma %g (%g <= %g)", s, f.ob_med, prev_ob);
            if (noise > 0) {
                CHECK(f.hf_snr < prev_hf, "hf_snr not decreasing at sigma %g", s);
                /* the divisor 0.62 is calibrated on camera JPEGs, whose grain is not white: on white
                 * noise the sigma-1 residual keeps 0.87 of the sigma, so the estimate reads 1.41x */
                CHECK(std::fabs(f.noise_sigma - 1.41f * noise) < 0.25f * noise, "noise sigma %g for true %g", f.noise_sigma, noise);
            } else
                CHECK(std::isnan(f.hf_snr) && std::isnan(f.noise_sigma), "noise-free image: sn / hf must be NaN");
            if (s <= 3.0) CHECK(std::isfinite(f.es_q75), "es_q75 NaN at sigma %g", s);
            if (std::isfinite(f.es_q75)) prev_es = f.es_q75;
            if (!std::isnan(f.ob_med)) prev_ob = f.ob_med;
            prev_hf = f.hf_snr;
        }
        printf("\n");
    }

    /* --- API edge cases ---------------------------------------------------------------- */
    {
        auto img = scene(W, H, 1.0, 2.0f);
        sharp_features f;
        int small[4] = {10, 10, 30, 30};
        CHECK(sharp_measure_u8(img.data(), W, H, W, small, 0, &f) == SHARP_E_SMALL, "small box");
        int outside[4] = {-100, -100, 200, 200};
        CHECK(sharp_measure_u8(img.data(), W, H, W, outside, 0, &f) == 0 && f.box[0] == 0 && f.box[1] == 0, "clipped box");
        int huge[4] = {-5000 + W / 2, -5000 + H / 2, 5000 + W / 2, 5000 + H / 2};
        CHECK(sharp_measure_u8(img.data(), W, H, W, huge, 0, &f) == 0 && f.box[2] == W && f.box[3] == H, "huge box");
        /* stride: the same image embedded in a wider buffer gives the same features */
        std::vector<uint8_t> wide((size_t)(W + 37) * H, 0);
        for (int y = 0; y < H; y++) memcpy(&wide[(size_t)y * (W + 37)], &img[(size_t)y * W], W);
        sharp_features a, b;
        sharp_measure_u8(img.data(), W, H, W, box, 800, &a);
        sharp_measure_u8(wide.data(), W, H, W + 37, box, 800, &b);
        CHECK(same(a.es_q75, b.es_q75) && same(a.hf_snr, b.hf_snr) && same(a.ob_med, b.ob_med), "stride");
        CHECK(sharp_set_isa(99) == SHARP_E_ARG, "bad isa");
        sharp_set_isa(-1);
        /* flat image: no edges */
        std::vector<uint8_t> flat((size_t)W * H, 128);
        int rc = sharp_measure_u8(flat.data(), W, H, W, box, 800, &f);
        CHECK(rc == 0 && f.tiles == 0, "flat image tiles %d", f.tiles);
    }
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails);
    return fails ? 1 : 0;
}
