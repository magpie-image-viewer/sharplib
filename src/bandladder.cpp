/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Band Ladder zone features: the five octave energies of the two green planes of a RAW Bayer window and the zone signal
 * level. The same definitions and constants as Magpie's field/bandladder.py zone_features (the numpy reference); see
 * include/sharp/bandladder.h. Double precision, the same operators (real FFTs, Fourier shift, circular Gaussian
 * filtering by FFT, cumulative-sum box mean), so the readings agree with the reference to rounding. One translation
 * unit, no ISA paths: the work is the FFTs. */
#include "api_util.h"
#include "internal.h"
#define POCKETFFT_NAMESPACE sharp_pocketfft_bandladder
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace sharp {
namespace {

namespace pf = POCKETFFT_NAMESPACE;
typedef std::complex<double> cd;

const double PI = 3.14159265358979323846;
const int NSIG = 6; /* Gaussian levels */
const int NOCT = 5; /* octaves */
const double SIGMAS[NSIG] = {0.5, 1.0, 2.0, 4.0, 8.0, 16.0}; /* plane px */
const int MARGIN_PL = 64; /* plane px of margin around the zone */
const int ZONE_PL = 144; /* plane px of the zone side */
const int WIN_PL = ZONE_PL + 2 * MARGIN_PL; /* plane px of the window side (272) */
const int WC = WIN_PL / 2 + 1; /* columns of the half spectrum */
const int MLOC = 5; /* side of the local-mean box, plane px */

/* numpy's fftfreq(n)[k] (k times 1 / n, the way numpy forms it) */
inline double freq(int k, int n) { return (double)(k < (n + 1) / 2 ? k : k - n) * (1.0 / (double)n); }

/* the real frequency response (bin f, fft length WIN_PL) of the normalised Gaussian taps of radius ceil(4 sigma)
 * placed with their centre at index 0: tap[0] + 2 sum_j tap[j] cos(2 pi f j / n), the real part of numpy's fft of the
 * zero-padded kernel (the kernel is symmetric, so the imaginary part is 0).
 * Original uncached routine preserved and guarded for fallback / dynamic language targeting. */
[[maybe_unused]] void response_uncached(double sigma, std::vector<double> &out)
{
    const int r = (int)std::ceil(4 * sigma);
    std::vector<double> k((size_t)r + 1);
    double sum = 0.0;
    for (int x = 0; x <= r; x++) {
        k[(size_t)x] = std::exp(-(double)(x * x) / (2.0 * sigma * sigma));
        sum += (x == 0 ? 1.0 : 2.0) * k[(size_t)x];
    }
    for (auto &v : k) v /= sum;
    out.assign((size_t)WIN_PL, 0.0);
    for (int f = 0; f < WIN_PL; f++) {
        double t = k[0];
        for (int j = 1; j <= r; j++) t += 2.0 * k[(size_t)j] * std::cos(2.0 * PI * (double)((f * j) % WIN_PL) / WIN_PL);
        out[(size_t)f] = t;
    }
}

/* Static precomputed frequency responses and 2-D spectrum weights for the standard 6 sigmas on WIN_PL (272).
 * Thread-safe one-time initialization via C++11 static local variable (magic statics). */
struct BandLadderTables {
    std::array<std::array<double, WIN_PL>, NSIG> resp;
    std::array<std::array<double, WIN_PL * WC>, NSIG> weights;

    BandLadderTables()
    {
        std::vector<double> buf;
        for (int i = 0; i < NSIG; i++) {
            response_uncached(SIGMAS[i], buf);
            for (int f = 0; f < WIN_PL; f++) { resp[i][f] = buf[(size_t)f]; }
            for (int k0 = 0; k0 < WIN_PL; k0++) {
                const double r0 = buf[(size_t)k0];
                for (int k1 = 0; k1 < WC; k1++) { weights[i][(size_t)k0 * WC + k1] = r0 * buf[(size_t)k1]; }
            }
        }
    }
};

static const BandLadderTables &get_band_ladder_tables()
{
    static const BandLadderTables tables;
    return tables;
}

[[maybe_unused]] void response(double sigma, std::vector<double> &out)
{
#if defined(SHARP_BANDLADDER_FALLBACK)
    response_uncached(sigma, out);
#else
    for (int i = 0; i < NSIG; i++) {
        if (sigma == SIGMAS[i]) {
            const auto &tbl = get_band_ladder_tables().resp[i];
            out.assign(tbl.begin(), tbl.end());
            return;
        }
    }
    response_uncached(sigma, out);
#endif
}

/* plane offsets of G1 and G2 for a cfa code (as rawfeat.cpp and field/rawfeat_cpp.py plane_offsets) */
void green_offsets(int cfa, int &r1, int &c1, int &r2, int &c2)
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r1 = rr;
    c1 = 1 - rc;
    r2 = 1 - rr;
    c2 = rc;
}

/* Real 2-D plane (WIN_PL^2, dense) -> half spectrum (WIN_PL x WC), and back (scaled by 1 / WIN_PL^2) */
struct Fft2 {
    pf::shape_t shape{(size_t)WIN_PL, (size_t)WIN_PL}, axes{0, 1};
    pf::stride_t sr{(ptrdiff_t)(WIN_PL * sizeof(double)), (ptrdiff_t)sizeof(double)},
        sc{(ptrdiff_t)(WC * sizeof(cd)), (ptrdiff_t)sizeof(cd)};
    void fwd(const double *in, cd *out) const { pf::r2c<double>(shape, sr, sc, axes, true, in, out, 1.0, 1); }
    void inv(const cd *in, double *out) const
    { pf::c2r<double>(shape, sc, sr, axes, false, in, out, 1.0 / ((double)WIN_PL * (double)WIN_PL), 1); }
};

/* Reusable thread-local scratch buffers for bandladder calculations to eliminate per-call heap churn */
struct BandLadderScratch {
    std::vector<double> g1, g2, s, full, half, c, rm, cm;
    std::vector<cd> f1, f2, tmp;
    std::vector<double> lv;

    BandLadderScratch()
    {
        const size_t NN = (size_t)WIN_PL * WIN_PL;
        const size_t F_SZ = (size_t)WIN_PL * WC;
        const size_t ZZ = (size_t)ZONE_PL * ZONE_PL;
        const int P = ZONE_PL + 1;

        g1.resize(NN);
        g2.resize(NN);
        s.resize(NN);
        full.resize(NN);
        rm.resize((size_t)WIN_PL);
        cm.resize((size_t)WIN_PL);
        f1.resize(F_SZ);
        f2.resize(F_SZ);
        tmp.resize(F_SZ);
        lv.resize((size_t)NSIG * ZZ);
        half.resize(ZZ);
        c.resize((size_t)P * P);
    }
};

static thread_local BandLadderScratch tl_bl_scratch;

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_mosaic_band_ladder(const ic_image *win_img, int32_t cfa, const double black[4],
                                                            sharp_raw_band_ladder *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && black && cfa >= 0 && cfa <= 3 && std::isfinite(black[0]) &&
                        std::isfinite(black[1]) && std::isfinite(black[2]) && std::isfinite(black[3]),
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const auto t0 = std::chrono::steady_clock::now();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        sharp_raw_band_ladder o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_BANDLADDER_VERSION;
        o.state = SHARP_BL_TOO_SMALL;
        for (int k = 0; k < NOCT; k++) o.E[k] = nan;
        o.mloc = o.m = nan;
        auto finish = [&]() {
            o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            *out = o;
            return IC_OK;
        };
        const int N = WIN_PL;
        if (wv.height < 2 * N || wv.width < 2 * N) return finish();

        int r1, c1, r2, c2;
        green_offsets(cfa, r1, c1, r2, c2);
        const size_t NN = (size_t)N * N;
        BandLadderScratch &sc_bl = tl_bl_scratch;
        double *g1 = sc_bl.g1.data();
        double *g2 = sc_bl.g2.data();
        for (int i = 0; i < N; i++) {
            const uint16_t *p1 = wv.data + (ptrdiff_t)(2 * i + r1) * wv.stride + c1;
            const uint16_t *p2 = wv.data + (ptrdiff_t)(2 * i + r2) * wv.stride + c2;
            for (int j = 0; j < N; j++) {
                g1[(size_t)i * N + j] = (double)p1[2 * (ptrdiff_t)j] - black[1];
                g2[(size_t)i * N + j] = (double)p2[2 * (ptrdiff_t)j] - black[2];
            }
        }

        /* S = G1 + G2 shifted by the Fourier shift (rows: d0, columns: d1) */
        const double d0 = (r2 - r1) / 2.0, d1 = (c2 - c1) / 2.0;
        Fft2 fft;
        cd *f1 = sc_bl.f1.data();
        cd *f2 = sc_bl.f2.data();
        fft.fwd(g1, f1);
        fft.fwd(g2, f2);
        for (int k0 = 0; k0 < N; k0++) {
            const double u0 = freq(k0, N);
            for (int k1 = 0; k1 < WC; k1++) {
                const double u1 = (double)k1 * (1.0 / (double)N); /* rfftfreq: +0.5 at the Nyquist column */
                const double th = -2.0 * PI * (u0 * d0 + u1 * d1);
                const double pr = std::cos(th), pi = std::sin(th);
                const cd &b = f2[(size_t)k0 * WC + k1];
                cd &a = f1[(size_t)k0 * WC + k1];
                a = cd(a.real() + (b.real() * pr - b.imag() * pi), a.imag() + (b.real() * pi + b.imag() * pr));
            }
        }
        double *s = sc_bl.s.data();
        fft.inv(f1, s);

        /* remove the row and column means, keep twice the overall mean */
        {
            double *rm = sc_bl.rm.data();
            double *cm = sc_bl.cm.data();
            std::fill(sc_bl.rm.begin(), sc_bl.rm.end(), 0.0);
            std::fill(sc_bl.cm.begin(), sc_bl.cm.end(), 0.0);
            double tot = 0.0;
            for (int i = 0; i < N; i++) {
                double t = 0.0;
                for (int j = 0; j < N; j++) {
                    const double v = s[(size_t)i * N + j];
                    t += v;
                    cm[(size_t)j] += v;
                }
                rm[(size_t)i] = t / N;
                tot += t;
            }
            const double mu = tot / (double)NN;
            for (int j = 0; j < N; j++) cm[(size_t)j] /= N;
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++) {
                    double &v = s[(size_t)i * N + j];
                    v = v - rm[(size_t)i] - cm[(size_t)j] + 2.0 * mu;
                }
        }

        /* six Gaussian levels, cut to the zone */
        fft.fwd(s, f1);
        const size_t ZZ = (size_t)ZONE_PL * ZONE_PL;
        double *lv = sc_bl.lv.data();
        double *full = sc_bl.full.data();
        cd *tmp = sc_bl.tmp.data();
#if defined(SHARP_BANDLADDER_FALLBACK)
        std::vector<double> resp;
        for (int i = 0; i < NSIG; i++) {
            response(SIGMAS[i], resp);
            for (int k0 = 0; k0 < N; k0++)
                for (int k1 = 0; k1 < WC; k1++) {
                    const double w = resp[(size_t)k0] * resp[(size_t)k1];
                    const cd &a = f1[(size_t)k0 * WC + k1];
                    tmp[(size_t)k0 * WC + k1] = cd(a.real() * w, a.imag() * w);
                }
            fft.inv(tmp, full);
            for (int y = 0; y < ZONE_PL; y++)
                std::memcpy(&lv[(size_t)i * ZZ + (size_t)y * ZONE_PL], &full[(size_t)(MARGIN_PL + y) * N + MARGIN_PL],
                            (size_t)ZONE_PL * sizeof(double));
        }
#else
        const auto &tables = get_band_ladder_tables();
        const size_t total_bins = (size_t)N * WC;
        for (int i = 0; i < NSIG; i++) {
            const double *w = tables.weights[i].data();
            const cd *src = f1;
            cd *dst = tmp;
            for (size_t k = 0; k < total_bins; k++) {
                const double wk = w[k];
                dst[k] = cd(src[k].real() * wk, src[k].imag() * wk);
            }
            fft.inv(tmp, full);
            for (int y = 0; y < ZONE_PL; y++)
                std::memcpy(&lv[(size_t)i * ZZ + (size_t)y * ZONE_PL], &full[(size_t)(MARGIN_PL + y) * N + MARGIN_PL],
                            (size_t)ZONE_PL * sizeof(double));
        }
#endif
        for (int k = 0; k < NOCT; k++) {
            double t = 0.0;
            const double *a = &lv[(size_t)k * ZZ], *b = &lv[(size_t)(k + 1) * ZZ];
            for (size_t q = 0; q < ZZ; q++) {
                const double d = a[q] - b[q];
                t += d * d;
            }
            o.E[k] = t / (double)ZZ;
        }

        /* signal level of the zone: m = mean(S) / 2; mloc = mean of max(box mean of S / 2, 0), the box mean by
         * cumulative sums as numpy (cumsum over rows, then columns, of the zero-padded array) */
        double *half = sc_bl.half.data();
        double sz = 0.0;
        for (int y = 0; y < ZONE_PL; y++)
            for (int x = 0; x < ZONE_PL; x++) {
                const double v = s[(size_t)(MARGIN_PL + y) * N + MARGIN_PL + x];
                sz += v;
                half[(size_t)y * ZONE_PL + x] = v / 2.0;
            }
        o.m = sz / (double)ZZ / 2.0;
        const int P = ZONE_PL + 1;
        double *c = sc_bl.c.data();
        std::fill(sc_bl.c.begin(), sc_bl.c.end(), 0.0);
        for (int y = 1; y < P; y++)
            for (int x = 1; x < P; x++) c[(size_t)y * P + x] = half[(size_t)(y - 1) * ZONE_PL + (x - 1)];
        for (int y = 1; y < P; y++)
            for (int x = 0; x < P; x++) c[(size_t)y * P + x] += c[(size_t)(y - 1) * P + x];
        for (int y = 0; y < P; y++)
            for (int x = 1; x < P; x++) c[(size_t)y * P + x] += c[(size_t)y * P + x - 1];
        const int V = ZONE_PL - MLOC + 1;
        double ml = 0.0;
        for (int y = 0; y < V; y++)
            for (int x = 0; x < V; x++) {
                const double b = (c[(size_t)(y + MLOC) * P + x + MLOC] - c[(size_t)y * P + x + MLOC] -
                                  c[(size_t)(y + MLOC) * P + x] + c[(size_t)y * P + x]) /
                                 (double)(MLOC * MLOC);
                ml += b > 0.0 ? b : 0.0;
            }
        o.mloc = ml / ((double)V * V);
        o.state = SHARP_BL_OK;
        return finish();
    });
}
