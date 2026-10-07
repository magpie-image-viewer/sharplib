/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Spectrum kernel of the RAW luminance features, compiled once per ISA. Included by rawfeat_<isa>.cpp
 * with SHARP_ISA_LEVEL, SHARP_ISA_NS and POCKETFFT_NAMESPACE set (a pocketfft namespace of its own per unit, so the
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
 * weight 2 off the kx = 0 column. Single-precision float PocketFFT transform and thread-local scratch arena.
 */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "simd.h"
#include "rawfeat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <imgcore/pool.hpp>

namespace sharp {
namespace SHARP_ISA_NS {

namespace {

const double kPi = 3.14159265358979323846;

#if SHARP_ISA_LEVEL == 2
alignas(64) const int32_t kIdxRe[16] = {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30};
alignas(64) const int32_t kIdxIm[16] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};
#endif

/* Load VF::N complex numbers (2 * VF::N floats) into deinterleaved real and imaginary vectors */
#if SHARP_ISA_LEVEL == 2
static inline void load_complex(const float *p, VF &re, VF &im)
{
    const __m512 v0 = _mm512_loadu_ps(p);
    const __m512 v1 = _mm512_loadu_ps(p + 16);
    const __m512i idx_re = _mm512_load_si512((const __m512i *)kIdxRe);
    const __m512i idx_im = _mm512_load_si512((const __m512i *)kIdxIm);
    re = VF(_mm512_permutex2var_ps(v0, idx_re, v1));
    im = VF(_mm512_permutex2var_ps(v0, idx_im, v1));
}
#elif SHARP_ISA_LEVEL == 1
static inline void load_complex(const float *p, VF &re, VF &im)
{
    const __m256 v0 = _mm256_loadu_ps(p);
    const __m256 v1 = _mm256_loadu_ps(p + 8);
    const __m256 t_re = _mm256_shuffle_ps(v0, v1, 0x88);
    const __m256 t_im = _mm256_shuffle_ps(v0, v1, 0xDD);
    re = VF(_mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(t_re), 0xD8)));
    im = VF(_mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(t_im), 0xD8)));
}
#else
static inline void load_complex(const float *p, VF &re, VF &im)
{
    re = VF(p[0]);
    im = VF(p[1]);
}
#endif

/* numpy.hanning(M): 0.5 + 0.5 cos(pi n / (M - 1)), n = 1 - M, 3 - M, ..., M - 1 */
void hanning(int M, float *w, double *s2_out)
{
    double s2 = 0.0;
    for (int i = 0; i < M; i++) {
        const double v = 0.5 + 0.5 * std::cos(kPi * (double)(1 - M + 2 * i) / (double)(M - 1));
        w[i] = (float)v;
        const double vf = (double)w[i];
        s2 += vf * vf;
    }
    *s2_out = s2;
}

/* plane p (0 R, 1 G1, 2 G2, 3 B): mean, then windowed samples into its slab of job.buf, then the in-place
 * 2-D real-to-complex transform (row stride ld floats for the input, the same bytes for the output) */
void plane_transform(const RawJob &j, int p, const float *hy, const float *hx, double *mean_out)
{
    const int r = (p == 0 || p == 1) ? j.red_row : 1 - j.red_row;
    const int c = (p == 0 || p == 2) ? j.red_col : 1 - j.red_col;
    const int H2 = j.H / 2, W2 = j.W / 2;
    const size_t ld = raw_plane_ld(j.W);
    float *q = j.buf + (size_t)p * (size_t)H2 * ld;

    uint64_t sum = 0;
    for (int i = 0; i < H2; i++) {
        const uint16_t *row = j.win + (ptrdiff_t)(2 * i + r) * j.stride + c;
        uint64_t s = 0;
        for (int x = 0; x < W2; x++) s += row[2 * x];
        sum += s;
    }
    const double m_raw_d = (double)sum / ((double)H2 * (double)W2);
    *mean_out = m_raw_d - j.black[p];
    const float m_raw = (float)m_raw_d;

    for (int i = 0; i < H2; i++) {
        const uint16_t *row = j.win + (ptrdiff_t)(2 * i + r) * j.stride + c;
        const float wy = hy[2 * i + r];
        float *o = q + (size_t)i * ld;
        for (int x = 0; x < W2; x++) { o[x] = ((float)row[2 * x] - m_raw) * (wy * hx[2 * x + c]); }
    }

    namespace pf = POCKETFFT_NAMESPACE;
    const pf::shape_t shape{(size_t)H2, (size_t)W2};
    const pf::stride_t st{(ptrdiff_t)(ld * sizeof(float)), (ptrdiff_t)sizeof(float)};
    const pf::stride_t so{(ptrdiff_t)(ld * sizeof(float)), (ptrdiff_t)sizeof(std::complex<float>)};
    pf::r2c<float>(shape, st, so, pf::shape_t{0, 1}, true, q, reinterpret_cast<std::complex<float> *>(q), 1.0f, 1);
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

    float *QR = j.buf;
    float *QG1 = j.buf + plane;
    float *QG2 = j.buf + 2 * plane;
    float *QB = j.buf + 3 * plane;

    float *hy = j.buf + 4 * plane;
    float *hx = hy + H;

    const int kx_top = W / 2;                                        /* hypot >= 0.5 there: never in a band */
    const int kx_lim = (W / 2) / 2;                                  /* last Q column (W2 / 2) */
    const int ncol = std::min(kx_lim, W / 4 + 1) + 1;
    float *exr = hx + W;
    float *exi = exr + ncol + 32;

    double sy2 = 0, sx2 = 0;
    hanning(H, hy, &sy2);
    hanning(W, hx, &sx2);
    out.w2 = sy2 * sx2;

    /* the four plane transforms, on up to j.threads threads (the calling thread is one of them) */
    const auto t0 = std::chrono::steady_clock::now();
    ic::parallel_for(j.threads, 4, [&](int p, int) { plane_transform(j, p, hy, hx, &out.mean[p]); });
    out.fft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const double inv_h = 1.0 / (double)H, inv_w = 1.0 / (double)W;   /* numpy fftfreq: k * (1 / n) */

    /* per-column phase exp(-2 pi i kx / W), for the columns the bands can reach (fx < 0.25) */
    for (int k = 0; k < ncol; k++) {
        const double a = -2.0 * kPi * (double)k / (double)W;
        exr[k] = (float)std::cos(a);
        exi[k] = (float)(j.red_col ? -std::sin(a) : std::sin(a));   /* G1 sits right of red, or left */
    }
    for (int k = ncol; k < ncol + 32; k++) {
        exr[k] = 0.0f;
        exi[k] = 0.0f;
    }

    double s_ref = 0, s_b2 = 0, n_ref = 0, n_b2 = 0;
    const int kyr = H / 4 + 1;
    for (int k = -kyr; k <= kyr; k++) {
        if (k <= -H / 2 || k >= H / 2) continue;
        const double fy = (double)k * inv_h;
        if (!(std::fabs(fy) < 0.25)) continue;
        const int row = ((k % H2) + H2) % H2;
        const double a = -2.0 * kPi * (double)k / (double)H;
        const float syr_f = (float)std::cos(a);
        const float syi_f = (float)(j.red_row ? -std::sin(a) : std::sin(a));   /* G2 below red, or above */
        const VF syr_v = VF::set1(syr_f);
        const VF syi_v = VF::set1(syi_f);
        const size_t base = (size_t)row * ld;

        auto compute_scalar_x = [&](int kx_idx) -> double {
            const size_t o = base + 2 * (size_t)kx_idx;
            const float sxr = exr[kx_idx], sxi = exi[kx_idx];
            const float g1r = QG1[o], g1i = QG1[o + 1], g2r = QG2[o], g2i = QG2[o + 1];
            const float rr = QR[o], ri = QR[o + 1], br = QB[o], bi = QB[o + 1];
            const float ar = (g1r * sxr - g1i * sxi) + (g2r * syr_f - g2i * syi_f);
            const float ai = (g1r * sxi + g1i * sxr) + (g2r * syi_f + g2i * syr_f);
            const float pr = sxr * syr_f - sxi * syi_f, pi = sxr * syi_f + sxi * syr_f;
            const float cr = rr + (br * pr - bi * pi);
            const float ci = ri + (br * pi + bi * pr);
            return (double)(ar * cr + ai * ci);
        };

        const int e[4] = {first_ge(0.05, fy, inv_w, kx_top), first_ge(0.1, fy, inv_w, kx_top),
                          first_ge(0.15, fy, inv_w, kx_top), first_ge(0.25, fy, inv_w, kx_top)};
        for (int band = 0; band < 2; band++) {
            const int orig_lo = e[2 * band], hi = std::min(e[2 * band + 1], kx_lim + 1);
            if (orig_lo >= hi) continue;
            double acc = 0;
            int kx = orig_lo;
            if (kx == 0 && hi > 0) {
                acc += compute_scalar_x(0);
                kx = 1;
            }

            VF vec_acc = VF::zero();
            for (; kx + VF::N <= hi; kx += VF::N) {
                const size_t o = base + 2 * (size_t)kx;
                const VF sxr = VF::load(exr + kx);
                const VF sxi = VF::load(exi + kx);
                VF g1r, g1i, g2r, g2i, rr, ri, br, bi;
                load_complex(QG1 + o, g1r, g1i);
                load_complex(QG2 + o, g2r, g2i);
                load_complex(QR + o, rr, ri);
                load_complex(QB + o, br, bi);

                const VF ar = (g1r * sxr - g1i * sxi) + (g2r * syr_v - g2i * syi_v);
                const VF ai = (g1r * sxi + g1i * sxr) + (g2r * syi_v + g2i * syr_v);
                const VF pr = sxr * syr_v - sxi * syi_v;
                const VF pi = sxr * syi_v + sxi * syr_v;
                const VF cr = rr + (br * pr - bi * pi);
                const VF ci = ri + (br * pi + bi * pr);
                const VF x = ar * cr + ai * ci;
                vec_acc = vec_acc + x;
            }

            double tail_acc = 0;
            for (; kx < hi; kx++) { tail_acc += compute_scalar_x(kx); }

            acc += 2.0 * ((double)hsum(vec_acc) + tail_acc);
            const double n = 2.0 * (double)(hi - orig_lo) - (orig_lo == 0 ? 1.0 : 0.0);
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
