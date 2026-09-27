/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW denoiser (experimental), compiled once per ISA. Included by denoise_<isa>.cpp with SHARP_ISA_NS and
 * POCKETFFT_NAMESPACE set (see rawfeat_impl.inl for why each unit has its own pocketfft namespace).
 *
 * Reference: the r52 denoise spike's numpy prototype (dn.py, wiener()). Two passes over the 64 x 64 tiles
 * (hop 32, sqrt periodic Hann window):
 *   1. statistics: per tile the plane means, the noise model N and the pooled P, C, C12 per bin;
 *      then kappa, the optional box average over neighbouring tiles and the gain per bin;
 *   2. filter: per tile FFT(g) times the expanded gain, inverse FFT, synthesis window, tile mean, overlap-add.
 * Tile rows of one parity do not overlap in the output, so pass 2 runs the even rows, then the odd rows,
 * each spread over the threads. Everything in double precision; the output is float.
 * Only the kx >= 0 half of each spectrum is kept (real input); a cell with 0 < kx < 32 stands for itself
 * and its Hermitian partner, which falls in the same bin (ring and angle modulo 180 degrees). */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "denoise.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <exception>
#include <thread>
#include <vector>

namespace sharp { namespace SHARP_ISA_NS {

namespace {

const double kPi = 3.14159265358979323846;
const int T = 64, HOP = 32, KX = T / 2 + 1, NR = 16;
const int NC = T * KX;   /* half-spectrum cells */

typedef std::complex<double> cd;

/* spectral geometry of one tile, for `ns` sectors and taper width `taper` */
struct Geo {
    int ns = 0, nb = 0;
    std::vector<int> bin;          /* per half cell: pooling bin, -1 outside the diamond */
    std::vector<double> wt;        /* per half cell: 1 (kx 0 or 32) or 2 */
    std::vector<double> cnt;       /* per bin: full-spectrum cells, at least 1 */
    std::vector<int> e0, e1;       /* per half cell: the two bins of the radial interpolation */
    std::vector<double> w0, w1;    /* their weights, times the diamond taper */
    std::vector<int> ring_of;      /* per bin */
    double win[T * T];             /* sqrt periodic Hann, outer product */
    int plane[T * T];              /* R 0, G1 1, G2 2, B 3 */
    double wsum[4];                /* sum of win^2 per plane */
};

double fftfreq(int k) { return (double)(k < T / 2 ? k : k - T) / (double)T; }

void make_geo(Geo &g, int ns, double taper, int red_row, int red_col)
{
    g.ns = ns;
    g.nb = NR * ns;
    g.bin.assign(NC, -1);
    g.wt.assign(NC, 0.0);
    g.cnt.assign((size_t)g.nb, 0.0);
    g.e0.assign(NC, 0);
    g.e1.assign(NC, 0);
    g.w0.assign(NC, 0.0);
    g.w1.assign(NC, 0.0);
    g.ring_of.assign((size_t)g.nb, 0);
    for (int b = 0; b < g.nb; b++) g.ring_of[(size_t)b] = b / ns;
    for (int ky = 0; ky < T; ky++)
        for (int kx = 0; kx < KX; kx++) {
            const int c = ky * KX + kx;
            const double fy = fftfreq(ky), fx = fftfreq(kx);
            const double r = std::hypot(fx, fy);
            double ang = std::atan2(fy, fx);
            if (ang < 0) ang += kPi;
            if (ang >= kPi) ang -= kPi;
            const int sec = std::min((int)(ang / kPi * ns), ns - 1);
            const double dia = std::fabs(fx) + std::fabs(fy);
            double D = std::min(1.0, std::max(0.0, (0.5 - dia) / taper));
            D = 0.5 - 0.5 * std::cos(kPi * D);
            const double rp = r / 0.5 * NR;
            const int ring = std::min((int)rp, NR - 1);
            const double w = (kx == 0 || kx == T / 2) ? 1.0 : 2.0;
            g.wt[(size_t)c] = w;
            if (dia < 0.5) {
                g.bin[(size_t)c] = ring * ns + sec;
                g.cnt[(size_t)(ring * ns + sec)] += w;
            }
            const double cc = std::min((double)(NR - 1), std::max(0.0, rp - 0.5));
            const int r0 = (int)std::floor(cc), r1 = std::min(r0 + 1, NR - 1);
            const double t = cc - r0;
            g.e0[(size_t)c] = r0 * ns + sec;
            g.e1[(size_t)c] = r1 * ns + sec;
            g.w0[(size_t)c] = (1 - t) * D;
            g.w1[(size_t)c] = t * D;
        }
    for (double &v : g.cnt) v = std::max(v, 1.0);
    double h[T];
    for (int i = 0; i < T; i++) h[i] = std::sqrt(0.5 - 0.5 * std::cos(2 * kPi * i / T));
    for (int k = 0; k < 4; k++) g.wsum[k] = 0;
    for (int y = 0; y < T; y++)
        for (int x = 0; x < T; x++) {
            const double w = h[y] * h[x];
            g.win[y * T + x] = w;
            const int rr = (y & 1) == red_row, rc = (x & 1) == red_col;
            const int p = (rr && rc) ? 0 : rr ? 1 : rc ? 2 : 3;
            g.plane[y * T + x] = p;
            g.wsum[p] += w * w;
        }
}

namespace pf = POCKETFFT_NAMESPACE;

void fwd(const double *in, cd *out)
{
    static const pf::shape_t shape{(size_t)T, (size_t)T};
    static const pf::stride_t si{(ptrdiff_t)(T * sizeof(double)), (ptrdiff_t)sizeof(double)};
    static const pf::stride_t so{(ptrdiff_t)(KX * sizeof(cd)), (ptrdiff_t)sizeof(cd)};
    pf::r2c<double>(shape, si, so, pf::shape_t{0, 1}, true, in, out, 1.0, 1);
}

void inv(const cd *in, double *out)
{
    static const pf::shape_t shape{(size_t)T, (size_t)T};
    static const pf::stride_t si{(ptrdiff_t)(KX * sizeof(cd)), (ptrdiff_t)sizeof(cd)};
    static const pf::stride_t so{(ptrdiff_t)(T * sizeof(double)), (ptrdiff_t)sizeof(double)};
    pf::c2r<double>(shape, si, so, pf::shape_t{0, 1}, false, in, out, 1.0 / (double)(T * T), 1);
}

/* the tile at (ty, tx): grey values into t, the plane means into mc */
void load_tile(const DnJob &j, const Geo &g, int ty, int tx, double *t, double mc[4])
{
    double s[4] = {0, 0, 0, 0};
    for (int y = 0; y < T; y++) {
        const uint16_t *row = j.win + (ptrdiff_t)(ty * HOP + y) * j.stride + tx * HOP;
        for (int x = 0; x < T; x++) {
            const int p = g.plane[y * T + x];
            const double v = std::max((double)row[x] - j.black[p], 0.0) * j.gain[p];
            t[y * T + x] = v;
            s[p] += v;
        }
    }
    for (int k = 0; k < 4; k++) mc[k] = s[k] / (double)(T * T / 4);
}

/* per-tile record of pass 1: P, C, C12 per bin, then N_model and the four plane means */
inline size_t rec_len(int nb) { return 3 * (size_t)nb + 5; }

template <class F> void run_threads(int n, F &&f)
{
    std::vector<std::exception_ptr> err((size_t)n);
    auto work = [&](int slot) {
        try {
            f();
        } catch (...) {
            err[(size_t)slot] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < n; t++) {
        try {
            pool.emplace_back(work, t);
        } catch (...) {
            break;
        }
    }
    work(0);
    for (auto &th : pool) th.join();
    for (auto &e : err)
        if (e) std::rethrow_exception(e);
}

double median(std::vector<double> &v)
{
    if (v.empty()) return std::nan("");
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)m, v.end());
    double hi = v[m];
    if (v.size() % 2) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + (ptrdiff_t)m);
    return 0.5 * (lo + hi);
}

} // namespace

void raw_denoise(const DnJob &j, DnResult &res)
{
    const auto t0 = std::chrono::steady_clock::now();
    const sharp_dn_params &par = j.par;
    Geo g;
    make_geo(g, par.sectors, par.taper, j.red_row, j.red_col);
    const int nb = g.nb;
    const int ny = (j.H - T) / HOP + 1, nx = (j.W - T) / HOP + 1;
    const size_t nt = (size_t)ny * (size_t)nx, rl = rec_len(nb);
    res.tiles_x = nx;
    res.tiles_y = ny;
    const int nthr = std::max(1, std::min(j.threads, (int)std::min(nt, (size_t)64)));

    /* ---------------- pass 1: statistics */
    std::vector<double> rec(nt * rl);
    {
        std::atomic<size_t> next{0};
        run_threads(nthr, [&] {
            std::vector<double> t(T * T), a1(T * T), a2(T * T), a3(T * T);
            std::vector<cd> F1(NC), F2(NC), F3(NC);
            std::vector<double> P((size_t)nb), C((size_t)nb), C12((size_t)nb);
            for (size_t i; (i = next.fetch_add(1)) < nt;) {
                const int ty = (int)(i / (size_t)nx), tx = (int)(i % (size_t)nx);
                double mc[4];
                load_tile(j, g, ty, tx, t.data(), mc);
                for (int q = 0; q < T * T; q++) {
                    const int p = g.plane[q];
                    const double d = (t[(size_t)q] - mc[p]) * g.win[q];
                    a1[(size_t)q] = p == 1 ? d : 0.0;
                    a2[(size_t)q] = p == 2 ? d : 0.0;
                    a3[(size_t)q] = (p == 0 || p == 3) ? d : 0.0;
                }
                fwd(a1.data(), F1.data());
                fwd(a2.data(), F2.data());
                fwd(a3.data(), F3.data());
                std::fill(P.begin(), P.end(), 0.0);
                std::fill(C.begin(), C.end(), 0.0);
                std::fill(C12.begin(), C12.end(), 0.0);
                for (int c = 0; c < NC; c++) {
                    const int b = g.bin[(size_t)c];
                    if (b < 0) continue;
                    const double w = g.wt[(size_t)c];
                    const cd f1 = F1[(size_t)c], f2 = F2[(size_t)c], f3 = F3[(size_t)c];
                    const cd fg = f1 + f2, f = fg + f3;
                    P[(size_t)b] += w * (f.real() * f.real() + f.imag() * f.imag());
                    C[(size_t)b] += w * (fg.real() * f3.real() + fg.imag() * f3.imag());
                    C12[(size_t)b] += w * (f1.real() * f2.real() + f1.imag() * f2.imag());
                }
                double *r = rec.data() + i * rl;
                for (int b = 0; b < nb; b++) {
                    const double n = g.cnt[(size_t)b];
                    r[b] = P[(size_t)b] / n;
                    r[nb + b] = 4.0 * C[(size_t)b] / n;
                    r[2 * nb + b] = 16.0 * C12[(size_t)b] / n;
                }
                double Nm = 0;
                for (int k = 0; k < 4; k++)
                    Nm += g.wsum[k] * (j.gain[k] * j.a * std::max(mc[k], 0.0) + j.gain[k] * j.gain[k] * j.ob_var[k]);
                r[3 * nb] = Nm;
                for (int k = 0; k < 4; k++) r[3 * nb + 1 + k] = mc[k];
            }
        });
    }

    /* kappa: median over tiles of sum (P - C) cnt / (N sum cnt), rings 3-10 */
    {
        std::vector<double> kv;
        kv.reserve(nt);
        for (size_t i = 0; i < nt; i++) {
            const double *r = rec.data() + i * rl;
            if (!(r[3 * nb] > 0)) continue;
            double num = 0, den = 0;
            for (int b = 0; b < nb; b++) {
                const int ring = g.ring_of[(size_t)b];
                if (ring < 3 || ring > 10) continue;
                num += (r[b] - r[nb + b]) * g.cnt[(size_t)b];
                den += g.cnt[(size_t)b];
            }
            kv.push_back(num / (den * r[3 * nb]));
        }
        res.kappa = median(kv);
    }
    const double kap = (par.calib && std::isfinite(res.kappa) && res.kappa > 0 ? res.kappa : 1.0) * par.nscale;
    res.kappa_used = kap;

    /* ring medians of P / N, C / N, C12 / N (unsmoothed, N = model) */
    {
        std::vector<double> v;
        for (int ring = 0; ring < NR; ring++)
            for (int q = 0; q < 3; q++) {
                v.clear();
                for (size_t i = 0; i < nt; i++) {
                    const double *r = rec.data() + i * rl;
                    const double n = r[3 * nb];
                    if (!(n > 0)) continue;
                    for (int s = 0; s < g.ns; s++) v.push_back(r[q * nb + ring * g.ns + s] / n);
                }
                double *dst = q == 0 ? res.ring_p : q == 1 ? res.ring_c : res.ring_c12;
                dst[ring] = median(v);
            }
    }

    /* box average of the statistics over (2 smooth + 1)^2 neighbouring tiles (P, C, C12, N) */
    const int sm = par.smooth;
    std::vector<double> sst;
    const double *st = rec.data();
    size_t sl = rl;
    if (sm > 0) {
        sl = 3 * (size_t)nb + 1;
        sst.assign(nt * sl, 0.0);
        /* separable: rows, then columns */
        std::vector<double> tmp(nt * sl, 0.0);
        for (int ty = 0; ty < ny; ty++)
            for (int tx = 0; tx < nx; tx++) {
                double *o = tmp.data() + ((size_t)ty * nx + tx) * sl;
                const int a = std::max(0, tx - sm), b = std::min(nx - 1, tx + sm);
                for (int u = a; u <= b; u++) {
                    const double *r = rec.data() + ((size_t)ty * nx + u) * rl;
                    for (size_t k = 0; k < sl; k++) o[k] += r[k];
                }
                const double inv_n = 1.0 / (double)(b - a + 1);
                for (size_t k = 0; k < sl; k++) o[k] *= inv_n;
            }
        for (int ty = 0; ty < ny; ty++)
            for (int tx = 0; tx < nx; tx++) {
                double *o = sst.data() + ((size_t)ty * nx + tx) * sl;
                const int a = std::max(0, ty - sm), b = std::min(ny - 1, ty + sm);
                for (int u = a; u <= b; u++) {
                    const double *r = tmp.data() + ((size_t)u * nx + tx) * sl;
                    for (size_t k = 0; k < sl; k++) o[k] += r[k];
                }
                const double inv_n = 1.0 / (double)(b - a + 1);
                for (size_t k = 0; k < sl; k++) o[k] *= inv_n;
            }
        st = sst.data();
    }

    /* gain per tile and bin */
    std::vector<double> Wb(nt * (size_t)nb);
    {
        std::vector<double> S((size_t)nb);
        for (size_t i = 0; i < nt; i++) {
            const double *r = st + i * sl;
            const double *P = r, *C = r + nb, *C12 = r + 2 * nb;
            const double N = r[3 * nb] * kap;
            double *w = Wb.data() + i * (size_t)nb;
            if (par.gain == SHARP_DN_GAIN_ONE || par.gain == SHARP_DN_GAIN_ID) {
                for (int b = 0; b < nb; b++) w[b] = 1.0;
                continue;
            }
            for (int b = 0; b < nb; b++) {
                double s;
                switch (par.est) {
                case SHARP_DN_EST_G1G2: s = C12[b]; break;
                case SHARP_DN_EST_MAX: s = std::max(C[b], C12[b]); break;
                case SHARP_DN_EST_PSUB: s = P[b] - N; break;
                default: s = C[b]; break;
                }
                if (par.k_sig != 0)
                    s -= par.k_sig * N * std::sqrt(2.0 / std::max(g.cnt[(size_t)b] / 2.0, 1.0));
                S[(size_t)b] = std::max(s, 0.0);
            }
            if (par.mono)
                for (int s = 0; s < g.ns; s++)
                    for (int ring = 1; ring < NR; ring++) {
                        const size_t b = (size_t)(ring * g.ns + s);
                        S[b] = std::min(S[b], S[b - (size_t)g.ns]);
                    }
            for (int b = 0; b < nb; b++) {
                const double s = S[(size_t)b];
                double v;
                switch (par.gain) {
                case SHARP_DN_GAIN_EMP: v = s / std::max(std::max(P[b], s), 1e-12); break;
                case SHARP_DN_GAIN_MIX: v = s / std::max(std::max(P[b], s + N), 1e-12); break;
                default: v = s / (s + N + 1e-12); break;
                }
                w[b] = std::max(v, par.wmin);
            }
        }
        std::vector<double> v;
        for (int ring = 0; ring < NR; ring++) {
            v.clear();
            for (size_t i = 0; i < nt; i++)
                for (int s = 0; s < g.ns; s++) v.push_back(Wb[i * (size_t)nb + (size_t)(ring * g.ns + s)]);
            res.ring_w[ring] = median(v);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    res.stats_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    /* ---------------- pass 2: filter and overlap-add */
    for (int y = 0; y < j.H; y++) {
        float *o = j.out + (ptrdiff_t)y * j.out_stride;
        for (int x = 0; x < j.W; x++) o[x] = 0.0f;
    }
    for (int parity = 0; parity < 2; parity++) {
        std::atomic<int> next{0};
        const int nrows = (ny - parity + 1) / 2;
        run_threads(std::max(1, std::min(nthr, nrows)), [&] {
            std::vector<double> t(T * T), d(T * T);
            std::vector<cd> F(NC);
            for (int k; (k = next.fetch_add(1)) < nrows;) {
                const int ty = parity + 2 * k;
                for (int tx = 0; tx < nx; tx++) {
                    const size_t i = (size_t)ty * nx + tx;
                    const double *r = rec.data() + i * rl;
                    const double *mc = r + 3 * nb + 1;
                    double m4[4];
                    load_tile(j, g, ty, tx, t.data(), m4);
                    for (int q = 0; q < T * T; q++)
                        d[(size_t)q] = (t[(size_t)q] - mc[g.plane[q]]) * g.win[q];
                    fwd(d.data(), F.data());
                    const double *w = Wb.data() + i * (size_t)nb;
                    const cd f0 = F[0];
                    if (par.gain != SHARP_DN_GAIN_ID)
                        for (int c = 0; c < NC; c++)
                            F[(size_t)c] *= w[g.e0[(size_t)c]] * g.w0[(size_t)c] + w[g.e1[(size_t)c]] * g.w1[(size_t)c];
                    F[0] = f0;   /* DC kept (dn.py: Wc[0, 0] = 1) */
                    inv(F.data(), d.data());
                    const double meanL = 0.25 * (mc[0] + mc[1] + mc[2] + mc[3]);
                    for (int y = 0; y < T; y++) {
                        float *o = j.out + (ptrdiff_t)(ty * HOP + y) * j.out_stride + tx * HOP;
                        for (int x = 0; x < T; x++) {
                            const int q = y * T + x;
                            const double wq = g.win[q];
                            const double m = par.dc ? mc[g.plane[q]] : meanL;
                            o[x] += (float)(d[(size_t)q] * wq + wq * wq * m);
                        }
                    }
                }
            }
        });
    }
    res.filter_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
}

}} // namespace sharp::SHARP_ISA_NS
