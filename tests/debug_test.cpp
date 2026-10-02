/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Tests of the debug API (sharp_measure_debug_u8 / _f32, "what the library sees"):
 *   - on every available ISA path, the debug call's features equal the normal call's bit for bit
 *     (all fields except the wall time `ms`), for u8 and f32 input, on synthetic scenes (several noise
 *     levels, landscape and portrait, boxes clipped at the image edge and capped at 1200 px) and, when
 *     SHARP_TEST_MANIFEST names a manifest CSV (path, af_box columns, as sharp_cli reads) and the test is
 *     built with turbojpeg, on real frames from it;
 *   - the debug buffers explain the features: es_c50 / es_n50 are the means of the per-grid medians, the
 *     medians are those of the listed tiles, the selected-pixel counts in the edge maps equal the top-10 %
 *     counts of the qualifying tiles, noise_sigma is the median sigma of the used blocks / 0.62, ob_n /
 *     ob_cand / ob_q25 / ob_med come from the listed points, and p = 1 / (1 + exp(-z));
 *   - error returns leave no buffers, and sharp_debug_free releases everything (run under ASan to check).
 */
#include "sharp.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#if defined(SHARP_TEST_TURBOJPEG)
#include <turbojpeg.h>
#endif

static int fails = 0, checks = 0;
static bool verbose = false;   /* one line per case: shows the checks are not vacuous */
#define CHECK(cond, ...)                                                                                               \
    do {                                                                                                               \
        checks++;                                                                                                      \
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

/* blobs, stripes and step edges, box-blurred twice, plus Gaussian noise */
static std::vector<uint8_t> scene(int W, int H, float noise, uint32_t seed)
{
    std::vector<float> a((size_t)W * H, 90.0f), t(a.size());
    rng = seed;
    for (int k = 0; k < 60; k++) {
        float cx = frand() * W, cy = frand() * H, r = 6 + frand() * 45, v = 20 + frand() * 200;
        for (int y = std::max(0, (int)(cy - r)); y < std::min(H, (int)(cy + r) + 1); y++)
            for (int x = std::max(0, (int)(cx - r)); x < std::min(W, (int)(cx + r) + 1); x++)
                if ((x - cx) * (x - cx) + (y - cy) * (y - cy) < r * r) a[(size_t)y * W + x] = v;
    }
    for (int y = 0; y < H; y++)
        for (int x = W / 2; x < W; x++)
            if (((x / 5) + (y / 9)) % 4 == 0) a[(size_t)y * W + x] = 210.0f;
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float s = 0;
                for (int i = -1; i <= 1; i++) s += a[(size_t)y * W + std::min(std::max(x + i, 0), W - 1)];
                t[(size_t)y * W + x] = s / 3;
            }
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float s = 0;
                for (int i = -1; i <= 1; i++) s += t[(size_t)std::min(std::max(y + i, 0), H - 1) * W + x];
                a[(size_t)y * W + x] = s / 3;
            }
    }
    std::vector<uint8_t> out(a.size());
    for (size_t i = 0; i < a.size(); i++)
        out[i] = (uint8_t)std::min(255.0f, std::max(0.0f, a[i] + noise * gauss() + 0.5f));
    return out;
}

/* the library's statistics helpers (src/kernels_impl.inl), for the consistency checks */
static float quantile_sorted(std::vector<float> v, double q)
{
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    double pos = q * (double)(v.size() - 1);
    size_t lo = (size_t)pos;
    double f = pos - (double)lo;
    if (lo + 1 >= v.size()) return v[lo];
    return (float)((1.0 - f) * v[lo] + f * v[lo + 1]);
}
static float weighted_quantile(std::vector<std::pair<float, float>> sw, double q)
{
    if (sw.empty()) return NAN;
    std::sort(sw.begin(), sw.end(),
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0, acc = 0.0;
    for (auto &p : sw) tot += p.second;
    for (auto &p : sw) {
        acc += p.second;
        if (acc / tot >= q) return p.first;
    }
    return sw.back().first;
}

static bool same_bits(const sharp_features &a, const sharp_features &b)
{
    sharp_features x = a, y = b;
    x.ms = y.ms = 0.0f;
    return memcmp(&x, &y, sizeof x) == 0;
}
static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || a == b; }

/* what the debug buffers must say about the features */
static void check_debug(const char *what, const sharp_features &f, const sharp_debug &d, int width, int height)
{
    CHECK(d.version == SHARP_DEBUG_VERSION && d.isa == sharp_get_isa(), "%s: version %d isa %d", what, d.version,
          d.isa);
    CHECK(same_bits(d.features, f), "%s: dbg.features differ from *out", what);
    CHECK(d.w == f.crop_w && d.h == f.crop_h && d.x0 >= 0 && d.y0 >= 0 && d.x0 % 2 == 0 && d.y0 % 2 == 0 &&
              d.x0 + d.w <= width && d.y0 + d.h <= height,
          "%s: region %d,%d %dx%d", what, d.x0, d.y0, d.w, d.h);
    CHECK(d.box[0] + d.x0 == f.box[0] && d.box[1] + d.y0 == f.box[1] && d.box[2] + d.x0 == f.box[2] &&
              d.box[3] + d.y0 == f.box[3],
          "%s: crop box vs image box", what);
    CHECK(d.crop != nullptr && d.edge_c != nullptr && d.edge_n != nullptr, "%s: buffers missing", what);
    CHECK(same(d.noise_ref, f.noise_ref) && same(d.noise_sigma, f.noise_sigma), "%s: noise copy", what);
    /* noise: noise_sigma = median sigma of the used blocks / 0.62; noise_ref = sqrt(grain energy of the high pass) */
    {
        std::vector<float> used;
        for (int i = 0; i < d.blocks_x * d.blocks_y; i++)
            if (d.block_used[i]) {
                used.push_back(d.block_sigma[i]);
                CHECK(d.block_range[i] <= d.block_range_thr, "%s: used block above thr", what);
            }
        if (!used.empty()) {
            const float s = quantile_sorted(used, 0.5) / 0.62f;
            CHECK(same(s > 0.0f ? s : NAN, f.noise_sigma), "%s: noise_sigma %g vs blocks %g", what, f.noise_sigma, s);
        }
        CHECK(d.blocks_x == d.w / 16 && d.blocks_y == d.h / 16 && d.grain_w == d.w / 2 && d.grain_h == d.h / 2,
              "%s: block grid", what);
        if (std::isfinite(f.noise_ref))
            CHECK(same(std::sqrt(d.grain_energy[0]), f.noise_ref), "%s: noise_ref vs grain energy", what);
        /* grain cap: the energy used is the measured one, limited by the cap where one applies */
        for (int k = 0; k < 5; k++) {
            const float e = std::isfinite(d.grain_limit[k]) && std::isfinite(d.grain_measured[k])
                                ? std::min(d.grain_measured[k], d.grain_limit[k])
                                : d.grain_measured[k];
            CHECK(same(e, d.grain_energy[k]), "%s: grain energy %d: %g vs min(%g, %g)", what, k, d.grain_energy[k],
                  d.grain_measured[k], d.grain_limit[k]);
        }
        CHECK(std::isnan(d.grain_limit[3]), "%s: the G2 gradient is capped", what);
        if (verbose && d.iso > 0.0f)
            printf("    %-40s grain HP %.4g measured %.4g limit %.4g\n", what, d.grain_energy[0], d.grain_measured[0],
                   d.grain_limit[0]);
    }
    /* steepness: per-grid medians of the tiles, their mean, the tile counts, the selected pixels; the version-1
     * per-offset fields repeat the diagonal grids 0 .. n_off - 1 */
    {
        double sc = 0.0, sn = 0.0;
        int kc = 0, kn = 0, tc_max = 0, tn_max = 0;
        long need_c = 0, need_n = 0;
        CHECK(d.n_grid >= d.n_off && d.n_grid <= SHARP_DEBUG_MAX_GRIDS, "%s: n_grid %d n_off %d", what, d.n_grid,
              d.n_off);
        for (int o = 0; o < d.n_grid && o < SHARP_DEBUG_MAX_GRIDS; o++) {
            std::vector<float> vc, vn;
            for (int i = 0; i < d.n_tiles; i++) {
                const sharp_debug_tile &t = d.tiles[i];
                if (t.offset != o) continue;
                CHECK(t.x0 >= d.box[0] && t.x1 <= d.box[2] && t.y0 >= d.box[1] && t.y1 <= d.box[3] && t.x1 > t.x0 &&
                          t.y1 > t.y0,
                      "%s: tile outside the box", what);
                if (std::isfinite(t.es_c)) {
                    vc.push_back(t.es_c);
                    const long c = t.cand_c;
                    need_c += c - (long)(0.9 * (double)(c - 1));
                }
                if (std::isfinite(t.es_n)) {
                    vn.push_back(t.es_n);
                    const long c = t.cand_n;
                    need_n += c - (long)(0.9 * (double)(c - 1));
                }
            }
            CHECK((int)vc.size() == d.grid_tiles_c[o] && (int)vn.size() == d.grid_tiles_n[o], "%s: grid %d tile counts",
                  what, o);
            CHECK(same(quantile_sorted(vc, 0.5), d.grid_es_c50[o]) && same(quantile_sorted(vn, 0.5), d.grid_es_n50[o]),
                  "%s: grid %d medians %g/%g vs %g/%g", what, o, quantile_sorted(vc, 0.5), quantile_sorted(vn, 0.5),
                  d.grid_es_c50[o], d.grid_es_n50[o]);
            if (o < d.n_off)
                CHECK(d.grid_x[o] == d.offsets[o] && d.grid_y[o] == d.offsets[o] &&
                          same(d.grid_es_c50[o], d.es_c50_off[o]) && same(d.grid_es_n50[o], d.es_n50_off[o]) &&
                          d.grid_tiles_c[o] == d.tiles_c_off[o] && d.grid_tiles_n[o] == d.tiles_n_off[o],
                      "%s: diagonal grid %d vs the per-offset fields", what, o);
            if (!vc.empty()) {
                sc += d.grid_es_c50[o];
                kc++;
            }
            if (!vn.empty()) {
                sn += d.grid_es_n50[o];
                kn++;
            }
            tc_max = std::max(tc_max, d.grid_tiles_c[o]);
            tn_max = std::max(tn_max, d.grid_tiles_n[o]);
        }
        CHECK(same(kc ? (float)(sc / kc) : NAN, f.es_c50) && same(kn ? (float)(sn / kn) : NAN, f.es_n50),
              "%s: es_c50/es_n50 %g/%g vs offsets %g/%g", what, f.es_c50, f.es_n50, kc ? sc / kc : NAN,
              kn ? sn / kn : NAN);
        CHECK(tc_max == f.tiles_c && tn_max == f.tiles_n, "%s: tiles_c/n", what);
        long sel_c = 0, sel_n = 0, bad = 0;
        for (size_t i = 0; i < (size_t)d.w * d.h; i++) {
            if (d.edge_c[i]) sel_c += d.edge_c[i] - 1;
            if (d.edge_n[i]) sel_n += d.edge_n[i] - 1;
            bad += d.edge_c[i] > 1 + d.n_grid || d.edge_n[i] > 1 + d.n_grid;
        }
        CHECK(bad == 0, "%s: %ld edge map values above 1 + n_grid", what, bad);
        CHECK(sel_c == need_c && sel_n == need_n, "%s: selected pixels %ld/%ld vs tile top-10 %% %ld/%ld", what, sel_c,
              sel_n, need_c, need_n);
        if (verbose)
            printf("    %-40s tiles %d (c %d n %d), selected c %ld n %ld, points %d pass %d, blocks used %zu, p %.3f\n",
                   what, d.n_tiles, f.tiles_c, f.tiles_n, sel_c, sel_n, d.n_points, f.ob_n,
                   std::count(d.block_used, d.block_used + d.blocks_x * d.blocks_y, (uint8_t)1), f.p_sharp);
    }
    /* outline points */
    {
        std::vector<std::pair<float, float>> sw;
        for (int i = 0; i < d.n_points; i++) {
            const sharp_debug_point &p = d.points[i];
            CHECK(p.x >= d.box[0] - 1 && p.x <= d.box[2] + 2 && p.y >= d.box[1] - 1 && p.y <= d.box[3] + 2,
                  "%s: point outside the box", what);
            if (p.pass) sw.emplace_back(p.sigma, p.weight);
        }
        CHECK(d.n_points == f.ob_cand && (int)sw.size() == f.ob_n, "%s: points %d/%zu vs ob_cand %d ob_n %d", what,
              d.n_points, sw.size(), f.ob_cand, f.ob_n);
        if (std::isfinite(f.ob_q25))
            CHECK(same(weighted_quantile(sw, 0.25), f.ob_q25) && same(weighted_quantile(sw, 0.5), f.ob_med),
                  "%s: ob quantiles", what);
    }
    /* texture: tx from the band energies and grains (float copies of double values: close, not bit-equal) */
    if (f.tx_ok) {
        const double m = 1.1 * f.tx_s;
        const double T2 = d.tex_energy[0] - m * d.tex_grain[0], T3 = d.tex_energy[1] - m * d.tex_grain[1];
        const double tx = std::max(T2, 0.0) / T3;
        CHECK(T3 > 0.0 && std::fabs(tx - f.tx) <= 1e-3 * std::max(1.0, std::fabs(tx)), "%s: tx %g vs energies %g", what,
              f.tx, tx);
    } else CHECK(std::isnan(f.tx), "%s: tx without tx_ok", what);
    /* decision */
    const int tiles_m = d.model.kind == SHARP_MODEL_CONTRAST       ? f.tiles_c
                        : d.model.kind == SHARP_MODEL_NOISE_ROBUST ? f.tiles_n
                                                                   : f.tiles;
    CHECK(d.tex_fallback == (std::isfinite(f.p_sharp) && tiles_m == 0 ? 1 : 0), "%s: tex_fallback %d", what,
          d.tex_fallback);
    if (d.tex_fallback) {
        CHECK(f.p_sharp == f.p_tex && f.tx_ok && std::isnan(d.z), "%s: texture fallback p %g p_tex %g z %g", what,
              f.p_sharp, f.p_tex, d.z);
    } else if (std::isfinite(f.p_sharp)) {
        const float p = 1.0f / (1.0f + std::exp(-d.z));
        CHECK(p == f.p_sharp, "%s: p %.9g vs 1/(1+exp(-z)) %.9g", what, f.p_sharp, p);
        float z = d.t_b0 + d.t_es;
        if (d.model.b_es2 != 0.0f) z += d.t_es2;
        if (d.model.b_hf != 0.0f) z += d.t_hf;
        if (d.model.b_hp != 0.0f) z += d.t_hp;
        if (d.model.b_ob != 0.0f) z += d.t_ob;
        if (d.model.b_iso != 0.0f) z += d.t_iso;
        CHECK(z == d.z, "%s: sum of terms %.9g vs z %.9g", what, z, d.z);
        CHECK(d.ob_imputed == (std::isfinite(f.ob_q25) ? 0 : 1), "%s: ob_imputed", what);
    } else CHECK(std::isnan(d.z), "%s: z without p", what);
}

/* normal vs debug, u8 and f32, on the current ISA path */
static void compare(const char *what, const uint8_t *img, int W, int H, const int box[4], float iso)
{
    char name[256];
    snprintf(name, sizeof name, "%s [%s]", what, sharp_isa_name(sharp_get_isa()));
    sharp_features a, b;
    sharp_debug d;
    const int ra = sharp_measure_u8(img, W, H, W, box, iso, &a);
    const int rb = sharp_measure_debug_u8(img, W, H, W, box, iso, &b, &d);
    CHECK(ra == rb, "%s: rc %d vs %d", name, ra, rb);
    if (ra == SHARP_OK && rb == SHARP_OK) {
        CHECK(same_bits(a, b),
              "%s: u8 features differ (es_c50 %.9g/%.9g es_n50 %.9g/%.9g ob_q25 %.9g/%.9g p %.9g/%.9g)", name, a.es_c50,
              b.es_c50, a.es_n50, b.es_n50, a.ob_q25, b.ob_q25, a.p_sharp, b.p_sharp);
        check_debug(name, b, d, W, H);
        /* the crop the library analysed is the input's region */
        bool crop_ok = true;
        for (int y = 0; y < d.h && crop_ok; y++)
            for (int x = 0; x < d.w; x++)
                if (d.crop[(size_t)y * d.w + x] != (float)img[(size_t)(d.y0 + y) * W + d.x0 + x]) {
                    crop_ok = false;
                    break;
                }
        CHECK(crop_ok, "%s: crop is not the input region", name);
    }
    sharp_debug_free(&d);
    CHECK(d.crop == nullptr && d.tiles == nullptr && d.points == nullptr, "%s: free left pointers", name);
    std::vector<float> fl((size_t)W * H);
    for (size_t i = 0; i < fl.size(); i++) fl[i] = img[i];
    const int fa = sharp_measure_f32(fl.data(), W, H, W, box, iso, &a);
    const int fb = sharp_measure_debug_f32(fl.data(), W, H, W, box, iso, &b, &d);
    CHECK(fa == fb, "%s: f32 rc %d vs %d", name, fa, fb);
    if (fa == SHARP_OK && fb == SHARP_OK) {
        CHECK(same_bits(a, b), "%s: f32 features differ", name);
        check_debug(name, b, d, W, H);
    }
    sharp_debug_free(&d);
}

static std::vector<std::string> csv_split(const std::string &line)
{
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (char c : line) {
        if (c == '"') q = !q;
        else if (c == ',' && !q) {
            out.push_back(cur);
            cur.clear();
        } else if (c != '\r') cur += c;
    }
    out.push_back(cur);
    return out;
}

int main()
{
    printf("sharp %d, debug API %d, best isa %s\n", sharp_version(), sharp_debug_version(),
           sharp_isa_name(sharp_get_isa()));
    struct Case {
        const char *name;
        int W, H, box[4];
        float noise, iso;
    };
    const Case cases[] = {
        {"landscape clean", 700, 520, {60, 40, 640, 480}, 0.0f, 800.0f},
        {"landscape noisy", 700, 520, {60, 40, 640, 480}, 3.0f, 3200.0f},
        {"landscape grainy", 700, 520, {60, 40, 640, 480}, 12.0f, 12800.0f},
        {"grainy at ISO 400 (grain cap)", 700, 520, {60, 40, 640, 480}, 12.0f, 400.0f},
        {"portrait", 460, 760, {31, 57, 433, 701}, 4.0f, 6400.0f},
        {"odd box at the edge", 640, 480, {-37, 101, 333, 480}, 2.0f, 1600.0f},
        {"small box", 400, 300, {150, 100, 233, 181}, 2.0f, 400.0f},
        {"capped box", 1500, 1400, {-50, -50, 1600, 1500}, 5.0f, 3200.0f},
    };
    const int isas[] = {SHARP_ISA_SCALAR, SHARP_ISA_AVX2, SHARP_ISA_AVX512};
    for (int isa : isas) {
        if (!sharp_isa_available(isa)) {
            printf("  %s: not available on this CPU, skipped\n", sharp_isa_name(isa));
            continue;
        }
        sharp_set_isa(isa);
        verbose = isa == SHARP_ISA_SCALAR;
        for (const Case &c : cases) {
            auto img = scene(c.W, c.H, c.noise, 777u + (uint32_t)c.W);
            compare(c.name, img.data(), c.W, c.H, c.box, c.iso);
        }
        { /* fine texture without strong edges (band-limited noise, flat squares for the grain estimate):
             * no edge tile, the texture fallback sets p_sharp */
            const int W = 520, H = 440;
            std::vector<float> nz((size_t)W * H), tz(nz.size());
            rng = 4242u;
            for (auto &v : nz) v = gauss();
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    float s = 0;
                    for (int i = -2; i <= 2; i++) s += nz[(size_t)y * W + std::min(std::max(x + i, 0), W - 1)];
                    tz[(size_t)y * W + x] = s / 5;
                }
            std::vector<uint8_t> tex((size_t)W * H);
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    float s = 0;
                    for (int i = -2; i <= 2; i++) s += tz[(size_t)std::min(std::max(y + i, 0), H - 1) * W + x];
                    const bool flat = (x % 96) < 32 && (y % 96) < 32;
                    tex[(size_t)y * W + x] =
                        (uint8_t)std::min(255.0f, std::max(0.0f, 120.0f + (flat ? 0.0f : 12.0f * s / 5) + 0.5f));
                }
            int box[4] = {40, 40, 480, 400};
            compare("texture, no edges", tex.data(), W, H, box, 1600.0f);
            compare("texture, no edges, no iso", tex.data(), W, H, box, 0.0f);
        }
        { /* flat image: noedge, no tiles, no points */
            std::vector<uint8_t> flat((size_t)500 * 400, 128);
            int box[4] = {40, 40, 460, 360};
            compare("flat", flat.data(), 500, 400, box, 800.0f);
        }
        verbose = false;
        printf("  %s: synthetic cases done\n", sharp_isa_name(isa));
    }
    sharp_set_isa(-1);

    /* errors leave nothing to free */
    {
        auto img = scene(300, 200, 2.0f, 5u);
        sharp_features f;
        sharp_debug d;
        memset(&d, 0x5a, sizeof d);
        int small[4] = {10, 10, 30, 30};
        CHECK(sharp_measure_debug_u8(img.data(), 300, 200, 300, small, 0, &f, &d) == SHARP_E_SMALL, "small box rc");
        CHECK(d.crop == nullptr && d.tiles == nullptr && d.edge_c == nullptr && d.n_tiles == 0, "small box: buffers");
        sharp_debug_free(&d);
        CHECK(sharp_measure_debug_u8(nullptr, 300, 200, 300, small, 0, &f, &d) == SHARP_E_ARG, "null image rc");
        int box[4] = {20, 20, 280, 180};
        CHECK(sharp_measure_debug_u8(img.data(), 300, 200, 300, box, 0, &f, nullptr) == SHARP_E_ARG, "null dbg rc");
        sharp_debug_free(nullptr);
        for (int i = 0; i < 20; i++) { /* repeated use: every call's buffers released (ASan / leak check) */
            CHECK(sharp_measure_debug_u8(img.data(), 300, 200, 300, box, 800, &f, &d) == SHARP_OK, "repeat %d", i);
            sharp_debug_free(&d);
        }
    }

    /* real frames */
    const char *man = getenv("SHARP_TEST_MANIFEST");
#if defined(SHARP_TEST_TURBOJPEG)
    if (man && *man) {
        std::ifstream in(man);
        std::string line;
        std::getline(in, line);
        auto hdr = csv_split(line);
        int ip = -1, ib = -1, ii = -1;
        for (int i = 0; i < (int)hdr.size(); i++) {
            if (hdr[i] == "path") ip = i;
            if (hdr[i] == "af_box") ib = i;
            if (hdr[i] == "iso") ii = i;
        }
        const int every = getenv("SHARP_TEST_EVERY") ? atoi(getenv("SHARP_TEST_EVERY")) : 120;
        int row = 0, done = 0;
        tjhandle tj = tj3Init(TJINIT_DECOMPRESS);
        while (ip >= 0 && ib >= 0 && std::getline(in, line)) {
            if (row++ % every) continue;
            auto c = csv_split(line);
            if ((int)c.size() <= std::max(ip, ib)) continue;
            int box[4];
            if (sscanf(c[ib].c_str(), "%d,%d,%d,%d", &box[0], &box[1], &box[2], &box[3]) != 4) continue;
            const float iso = ii >= 0 ? (float)atof(c[ii].c_str()) : 0.0f;
            void *jb = nullptr;
            uint64_t off, sz;
            if (sharp_cr3_jpeg(c[ip].c_str(), &off, &sz, &jb) != SHARP_OK) {
                printf("  skip %s (unreadable)\n", c[ip].c_str());
                continue;
            }
            std::vector<uint8_t> img;
            int W = 0, H = 0;
            if (tj3DecompressHeader(tj, (const unsigned char *)jb, sz) == 0) {
                W = tj3Get(tj, TJPARAM_JPEGWIDTH);
                H = tj3Get(tj, TJPARAM_JPEGHEIGHT);
                img.resize((size_t)W * H);
                if (tj3Decompress8(tj, (const unsigned char *)jb, sz, img.data(), W, TJPF_GRAY) < 0 &&
                    tj3GetErrorCode(tj) == TJERR_FATAL)
                    W = 0;
            }
            sharp_free(jb);
            if (!W) {
                printf("  skip %s (decode)\n", c[ip].c_str());
                continue;
            }
            const char *nm = strrchr(c[ip].c_str(), '/');
            for (int isa : isas) {
                if (!sharp_isa_available(isa)) continue;
                sharp_set_isa(isa);
                compare(nm ? nm + 1 : c[ip].c_str(), img.data(), W, H, box, iso);
            }
            done++;
        }
        tj3Destroy(tj);
        sharp_set_isa(-1);
        printf("  real frames: %d from %s (every %d-th row)\n", done, man, every);
        CHECK(done > 0, "no real frame measured from %s", man);
    } else printf("  real frames: SHARP_TEST_MANIFEST not set, skipped\n");
#else
    (void)man;
    printf("  real frames: built without turbojpeg, skipped\n");
#endif
    printf("%d checks, ", checks);
    printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails);
    return fails ? 1 : 0;
}
