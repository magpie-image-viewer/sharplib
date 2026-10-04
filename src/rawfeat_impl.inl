/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Spectrum kernel of the RAW luminance features, compiled once per ISA. Included by rawfeat_<isa>.cpp
 * with SHARP_ISA_NS and POCKETFFT_NAMESPACE set (a pocketfft namespace of its own per unit, so the
 * templates compiled for one ISA are never merged with another unit's).
 *
 * What it computes is the reference definition (Magpie field/rawfeat.py): each CFA plane, black-subtracted
 * and mean-removed, zero-filled on the full-resolution H x W grid, times the 2-D Hann window, 2-D DFT;
 * X(f) = Re[(G1 + G2) conj(R + B)] summed over the bands REF (0.05 <= |f| < 0.10) and B2 (0.15 <= |f| < 0.25),
 * |f| = hypot(fx, fy) in cycles per sensor px with numpy's fftfreq grids.
 *
 * How: a plane that lives on the sub-lattice (2i + r, 2j + c) has the full-grid DFT
 *     Z(ky, kx) = exp(-2 pi i (ky r / H + kx c / W)) Q(ky mod H/2, kx mod W/2),
 * Q = the (H/2) x (W/2) DFT of its windowed samples. Every frequency the bands use has |fx|, |fy| < 0.25,
 * i.e. lies in the half-resolution fundamental band, so each full-grid cell maps to exactly one Q cell
 * (no alias copies). A phase common to all planes cancels in the cross-spectrum, so only the offsets
 * relative to red matter. The spectrum is Hermitian (real input), so the kx >= 0 half is summed with
 * weight 2 off the kx = 0 column. Everything in double precision.
 */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "rawfeat.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <exception>
#include <thread>
#include <vector>

namespace sharp {
namespace SHARP_ISA_NS {

namespace {

const double kPi = 3.14159265358979323846;

/* numpy.hanning(M): 0.5 + 0.5 cos(pi n / (M - 1)), n = 1 - M, 3 - M, ..., M - 1 */
void hanning(int M, double *w)
{
    for (int i = 0; i < M; i++) w[i] = 0.5 + 0.5 * std::cos(kPi * (double)(1 - M + 2 * i) / (double)(M - 1));
}

/* plane p (0 R, 1 G1, 2 G2, 3 B): mean, then windowed samples into its slab of job.buf, then the in-place
 * 2-D real-to-complex transform (row stride ld doubles for the input, the same bytes for the output) */
void plane_transform(const RawJob &j, int p, const double *hy, const double *hx, double *mean_out)
{
    const int r = (p == 0 || p == 1) ? j.red_row : 1 - j.red_row;
    const int c = (p == 0 || p == 2) ? j.red_col : 1 - j.red_col;
    const int H2 = j.H / 2, W2 = j.W / 2;
    const size_t ld = raw_plane_ld(j.W);
    double *q = j.buf + (size_t)p * (size_t)H2 * ld;

    uint64_t sum = 0;
    for (int i = 0; i < H2; i++) {
        const uint16_t *row = j.win + (ptrdiff_t)(2 * i + r) * j.stride + c;
        uint64_t s = 0;
        for (int x = 0; x < W2; x++) s += row[2 * x];
        sum += s;
    }
    const double m_raw = (double)sum / ((double)H2 * (double)W2);
    *mean_out = m_raw - j.black[p];

    std::vector<double> hxc((size_t)W2);
    for (int x = 0; x < W2; x++) hxc[(size_t)x] = hx[2 * x + c];
    for (int i = 0; i < H2; i++) {
        const uint16_t *row = j.win + (ptrdiff_t)(2 * i + r) * j.stride + c;
        const double wy = hy[2 * i + r];
        double *o = q + (size_t)i * ld;
        for (int x = 0; x < W2; x++) o[x] = ((double)row[2 * x] - m_raw) * (wy * hxc[(size_t)x]);
    }

    namespace pf = POCKETFFT_NAMESPACE;
    const pf::shape_t shape{(size_t)H2, (size_t)W2};
    const pf::stride_t st{(ptrdiff_t)(ld * sizeof(double)), (ptrdiff_t)sizeof(double)};
    const pf::stride_t so{(ptrdiff_t)(ld * sizeof(double)), (ptrdiff_t)sizeof(std::complex<double>)};
    pf::r2c<double>(shape, st, so, pf::shape_t{0, 1}, true, q, reinterpret_cast<std::complex<double> *>(q), 1.0, 1);
}

/* smallest kx in [0, kmax] with hypot(kx / W, fy) >= t (hypot is monotone in kx; kmax always qualifies) */
int first_ge(double t, double fy, double inv_w, int kmax)
{
    int lo = 0, hi = kmax;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (std::hypot((double)mid * inv_w, fy) >= t) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

} // namespace

void raw_spectrum(const RawJob &j, RawSums &out)
{
    const int H = j.H, W = j.W, H2 = H / 2;
    const size_t ld = raw_plane_ld(W), plane = (size_t)H2 * ld;

    std::vector<double> hy((size_t)H), hx((size_t)W);
    hanning(H, hy.data());
    hanning(W, hx.data());
    double sy2 = 0, sx2 = 0;
    for (int i = 0; i < H; i++) sy2 += hy[(size_t)i] * hy[(size_t)i];
    for (int i = 0; i < W; i++) sx2 += hx[(size_t)i] * hx[(size_t)i];
    out.w2 = sy2 * sx2;

    /* the four plane transforms, on up to j.threads threads (the calling thread is one of them) */
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<int> next{0};
    std::exception_ptr err[4];
    auto work = [&](int slot) {
        try {
            for (int p; (p = next.fetch_add(1)) < 4;) plane_transform(j, p, hy.data(), hx.data(), &out.mean[p]);
        } catch (...) {
            err[slot] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < j.threads && t < 4; t++) {
        try {
            pool.emplace_back(work, t);
        } catch (...) {
            break;   /* no more threads: the ones running (and this one) do the rest */
        }
    }
    work(0);
    for (auto &th : pool) th.join();
    for (auto &e : err)
        if (e) std::rethrow_exception(e);
    out.fft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const double *QR = j.buf, *QG1 = j.buf + plane, *QG2 = j.buf + 2 * plane, *QB = j.buf + 3 * plane;
    const double inv_h = 1.0 / (double)H, inv_w = 1.0 / (double)W;   /* numpy fftfreq: k * (1 / n) */
    const int kx_top = W / 2;                                        /* hypot >= 0.5 there: never in a band */
    const int kx_lim = (W / 2) / 2;                                  /* last Q column (W2 / 2) */

    /* per-column phase exp(-2 pi i kx / W), for the columns the bands can reach (fx < 0.25) */
    const int ncol = std::min(kx_lim, W / 4 + 1) + 1;
    std::vector<double> exr((size_t)ncol), exi((size_t)ncol);
    for (int k = 0; k < ncol; k++) {
        const double a = -2.0 * kPi * (double)k / (double)W;
        exr[(size_t)k] = std::cos(a);
        exi[(size_t)k] = j.red_col ? -std::sin(a) : std::sin(a);   /* G1 sits right of red, or left */
    }

    double s_ref = 0, s_b2 = 0, n_ref = 0, n_b2 = 0;
    const int kyr = H / 4 + 1;
    for (int k = -kyr; k <= kyr; k++) {
        if (k <= -H / 2 || k >= H / 2) continue;
        const double fy = (double)k * inv_h;
        if (!(std::fabs(fy) < 0.25)) continue;
        const int row = ((k % H2) + H2) % H2;
        const double a = -2.0 * kPi * (double)k / (double)H;
        const double syr = std::cos(a), syi = j.red_row ? -std::sin(a) : std::sin(a);   /* G2 below red, or above */
        const size_t base = (size_t)row * ld;

        const int e[4] = {first_ge(0.05, fy, inv_w, kx_top), first_ge(0.1, fy, inv_w, kx_top),
                          first_ge(0.15, fy, inv_w, kx_top), first_ge(0.25, fy, inv_w, kx_top)};
        for (int band = 0; band < 2; band++) {
            const int lo = e[2 * band], hi = std::min(e[2 * band + 1], kx_lim + 1);
            if (lo >= hi) continue;
            double acc = 0;
            for (int kx = lo; kx < hi; kx++) {
                const size_t o = base + 2 * (size_t)kx;
                const double sxr = exr[(size_t)kx], sxi = exi[(size_t)kx];
                const double g1r = QG1[o], g1i = QG1[o + 1], g2r = QG2[o], g2i = QG2[o + 1];
                const double rr = QR[o], ri = QR[o + 1], br = QB[o], bi = QB[o + 1];
                /* A = G1 sx + G2 sy, C = R + B sx sy, X = Re[A conj(C)] */
                const double ar = (g1r * sxr - g1i * sxi) + (g2r * syr - g2i * syi);
                const double ai = (g1r * sxi + g1i * sxr) + (g2r * syi + g2i * syr);
                const double pr = sxr * syr - sxi * syi, pi = sxr * syi + sxi * syr;
                const double cr = rr + (br * pr - bi * pi);
                const double ci = ri + (br * pi + bi * pr);
                const double x = ar * cr + ai * ci;
                acc += kx == 0 ? x : 2.0 * x;
            }
            const double n = 2.0 * (double)(hi - lo) - (lo == 0 ? 1.0 : 0.0);
            if (band == 0) {
                s_ref += acc;
                n_ref += n;
            } else {
                s_b2 += acc;
                n_b2 += n;
            }
        }
    }
    out.s_ref = s_ref;
    out.s_b2 = s_b2;
    out.n_ref = n_ref;
    out.n_b2 = n_b2;
}

} // namespace SHARP_ISA_NS
} // namespace sharp
