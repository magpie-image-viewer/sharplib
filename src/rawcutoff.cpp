/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Spectral Cutoff: the highest frequency at which the two green planes of a RAW window still share signal. See
 * include/sharp/rawcutoff.h. Window, detrend and mask weighting are those of Magpie's field/emptytarget.py; the
 * half-plane radial reading is eagle's numpy prototype (cutoff-lib.py cross_spectrum + radial, cgd-eval.py
 * cut_interp). The two planes go through one complex FFT (G1 + i G2) and are separated by the Hermitian symmetry. The
 * frequency grid and the bin index use the numpy arithmetic (i * (1 / n), hypot, / 2, (f / 0.25) * 40, truncate) so
 * the bin edges fall where numpy puts them. Plain double loops (no FMA contraction, see CMakeLists.txt). */
#define POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_CACHE_SIZE 16
#define POCKETFFT_NAMESPACE sharp_pocketfft_cutoff
#include "fpcontract.h"
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include "api_util.h"
#include "internal.h"
#include "sharp/rawcutoff.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace sharp {
namespace {

const int MIN_PLANE = 32; /* smallest plane side (field/emptytarget.py MIN_PLANE) */
const double TUKEY_ALPHA = 0.25; /* taper share of the analysis window */
const int MASK_BLUR = 4; /* box of the mask weight, plane px */
const double FMAX = 0.25; /* cycles per sensor px: top of the radial bins (the green Nyquist) */
const int K0 = 2; /* first bin of the run: the lowest two sit inside the detrend and window footprint */
const double ZMIN = 3.0; /* a bin passes when z >= this */
const double PI = 3.14159265358979323846;

void plane_offsets(int cfa, int r[4], int c[4])
{
    const int rr = (cfa >> 1) & 1, rc = cfa & 1;
    r[0] = rr;
    c[0] = rc;
    r[1] = rr;
    c[1] = 1 - rc;
    r[2] = 1 - rr;
    c[2] = rc;
    r[3] = 1 - rr;
    c[3] = 1 - rc;
}

/* per-thread scratch buffers to eliminate heap allocations in rawcutoff */
struct CutoffScratch {
    std::vector<double> wgt, ty, tx, m, blur, box_blur_t, G1, G2, fy, fx, rs, cs;
    std::vector<std::complex<double>> Z;

    void ensure(size_t N, int H, int W)
    {
        if (wgt.size() < N) {
            wgt.resize(N);
            m.resize(N);
            blur.resize(N);
            box_blur_t.resize(N);
            G1.resize(N);
            G2.resize(N);
            Z.resize(N);
        }
        if (ty.size() < (size_t)H) {
            ty.resize((size_t)H);
            fy.resize((size_t)H);
            rs.resize((size_t)H);
        }
        if (tx.size() < (size_t)W) {
            tx.resize((size_t)W);
            fx.resize((size_t)W);
            cs.resize((size_t)W);
        }
    }
};
thread_local CutoffScratch t_cs;

/* 1-D Tukey window of n samples (field/emptytarget.py _tukey) */
void tukey(int n, double alpha, double *w)
{
    const double t = alpha / 2.0, den = (double)std::max(n - 1, 1);
    for (int i = 0; i < n; i++) {
        const double x = (double)i / den;
        if (x < t) w[i] = 0.5 * (1.0 - std::cos(PI * x / t));
        else if (x > 1.0 - t) w[i] = 0.5 * (1.0 - std::cos(PI * (1.0 - x) / t));
        else w[i] = 1.0;
    }
}

/* mean of the 0/1 image m over a k x k box, edges clamped (field/emptytarget.py _box_blur: k // 2 before, the rest after) */
void box_blur(const double *m, int H, int W, int k, double *out, double *t)
{
    const int a = k / 2, b = k - k / 2 - 1;
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            double s = 0.0;
            for (int d = -a; d <= b; d++) s += m[(size_t)i * W + (size_t)std::min(std::max(j + d, 0), W - 1)];
            t[(size_t)i * W + j] = s;
        }
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            double s = 0.0;
            for (int d = -a; d <= b; d++) s += t[(size_t)std::min(std::max(i + d, 0), H - 1) * W + j];
            out[(size_t)i * W + j] = s / (double)(k * k);
        }
}

/* P minus its least-squares plane (closed form, centred coordinates; field/emptytarget.py _detrend) */
void detrend(double *P, int H, int W, double *rs, double *cs)
{
    std::memset(rs, 0, sizeof(double) * (size_t)H);
    std::memset(cs, 0, sizeof(double) * (size_t)W);
    double mean = 0.0;
    for (int i = 0; i < H; i++)
        for (int j = 0; j < W; j++) {
            const double v = P[(size_t)i * W + j];
            rs[i] += v;
            cs[j] += v;
            mean += v;
        }
    mean /= (double)H * W;
    double yy = 0.0, xx = 0.0, sy = 0.0, sx = 0.0;
    for (int i = 0; i < H; i++) {
        const double y = i - (H - 1) / 2.0;
        yy += y * y;
        sy += rs[i] * y;
    }
    for (int j = 0; j < W; j++) {
        const double x = j - (W - 1) / 2.0;
        xx += x * x;
        sx += cs[j] * x;
    }
    const double cy = H > 1 ? sy / ((double)W * yy) : 0.0, cx = W > 1 ? sx / ((double)H * xx) : 0.0;
    for (int i = 0; i < H; i++) {
        const double y = i - (H - 1) / 2.0;
        for (int j = 0; j < W; j++) P[(size_t)i * W + j] -= mean + cy * y + cx * (j - (W - 1) / 2.0);
    }
}

/* P minus its w-weighted least-squares plane (field/emptytarget.py _detrend_w); a singular system leaves the weighted mean */
void detrend_w(double *P, const double *w, int H, int W)
{
    double A[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    for (int i = 0; i < H; i++) {
        const double y = i - (H - 1) / 2.0;
        for (int j = 0; j < W; j++) {
            const double x = j - (W - 1) / 2.0, q = w[(size_t)i * W + j], v = P[(size_t)i * W + j];
            A[0][0] += q;
            A[0][1] += q * y;
            A[0][2] += q * x;
            A[1][1] += q * y * y;
            A[1][2] += q * y * x;
            A[2][2] += q * x * x;
            A[0][3] += q * v;
            A[1][3] += q * v * y;
            A[2][3] += q * v * x;
        }
    }
    A[1][0] = A[0][1];
    A[2][0] = A[0][2];
    A[2][1] = A[1][2];
    double c[3] = {A[0][3] / std::max(A[0][0], 1e-12), 0.0, 0.0};
    double M[3][4];
    std::memcpy(M, A, sizeof(M));
    bool ok = true;
    for (int p = 0; p < 3 && ok; p++) {
        int piv = p;
        for (int r = p + 1; r < 3; r++)
            if (std::fabs(M[r][p]) > std::fabs(M[piv][p])) piv = r;
        if (M[piv][p] == 0.0) {
            ok = false;
            break;
        }
        if (piv != p)
            for (int k = 0; k < 4; k++) std::swap(M[p][k], M[piv][k]);
        for (int r = p + 1; r < 3; r++) {
            const double f = M[r][p] / M[p][p];
            for (int k = p; k < 4; k++) M[r][k] -= f * M[p][k];
        }
    }
    if (ok) {
        for (int p = 2; p >= 0; p--) {
            double s = M[p][3];
            for (int k = p + 1; k < 3; k++) s -= M[p][k] * c[k];
            c[p] = s / M[p][p];
        }
    }
    for (int i = 0; i < H; i++) {
        const double y = i - (H - 1) / 2.0;
        for (int j = 0; j < W; j++) P[(size_t)i * W + j] -= c[0] + c[1] * y + c[2] * (j - (W - 1) / 2.0);
    }
}

/* numpy fftfreq(n)[i] */
inline double fftfreq(int i, int n) { return (i < (n + 1) / 2 ? (double)i : (double)(i - n)) * (1.0 / (double)n); }

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_raw_cutoff(const ic_image *win_img, int32_t cfa, const double black[4], double a,
                                                double b, const uint8_t *mask, ptrdiff_t stride_mask,
                                                sharp_raw_cutoff_result *out)
{
    (void)a;
    (void)b; /* z needs no noise model; kept in the signature for a later one */
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && black && cfa >= 0 && cfa <= 3 && std::isfinite(black[1]) &&
                        std::isfinite(black[2]) && (!mask || stride_mask > 0),
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const auto t0 = std::chrono::steady_clock::now();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        sharp_raw_cutoff_result o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_RAWCUTOFF_VERSION;
        o.bins = SHARP_CUT_BINS;
        o.state = SHARP_CUT_TOO_SMALL;
        o.cut_i = o.cut_run = o.z_max = o.z_low = nan;
        for (int k = 0; k < SHARP_CUT_BINS; k++) o.z[k] = o.S[k] = o.V[k] = nan;
        auto finish = [&]() {
            o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            *out = o;
            return IC_OK;
        };
        const int H = (wv.height & ~1) / 2, W = (wv.width & ~1) / 2;
        if (H < MIN_PLANE || W < MIN_PLANE) return finish();
        const size_t N = (size_t)H * W;
        t_cs.ensure(N, H, W);

        double *const wgt = t_cs.wgt.data();
        double *const ty = t_cs.ty.data();
        double *const tx = t_cs.tx.data();
        tukey(H, TUKEY_ALPHA, ty);
        tukey(W, TUKEY_ALPHA, tx);
        for (int i = 0; i < H; i++)
            for (int j = 0; j < W; j++) wgt[(size_t)i * W + j] = ty[i] * tx[j];

        if (mask) {
            double *const m = t_cs.m.data();
            double *const blur = t_cs.blur.data();
            double *const box_t = t_cs.box_blur_t.data();
            int64_t cover = 0;
            for (int i = 0; i < H; i++)
                for (int j = 0; j < W; j++) {
                    const bool on = mask[(ptrdiff_t)i * stride_mask + j] != 0;
                    m[(size_t)i * W + j] = on ? 1.0 : 0.0;
                    cover += on;
                }
            if (cover < (int64_t)MIN_PLANE * MIN_PLANE) return finish();
            box_blur(m, H, W, MASK_BLUR, blur, box_t);
            for (size_t k = 0; k < N; k++) wgt[k] *= blur[k];
        }

        int pr[4], pc[4];
        plane_offsets(cfa, pr, pc);
        double *const G1 = t_cs.G1.data();
        double *const G2 = t_cs.G2.data();
        for (int i = 0; i < H; i++) {
            const uint16_t *r1 = wv.data + (ptrdiff_t)(2 * i + pr[1]) * wv.stride + pc[1];
            const uint16_t *r2 = wv.data + (ptrdiff_t)(2 * i + pr[2]) * wv.stride + pc[2];
            for (int j = 0; j < W; j++) {
                G1[(size_t)i * W + j] = (double)r1[2 * (ptrdiff_t)j] - black[1];
                G2[(size_t)i * W + j] = (double)r2[2 * (ptrdiff_t)j] - black[2];
            }
        }
        const double dy = (pr[2] - pr[1]) / 2.0, dx = (pc[2] - pc[1]) / 2.0; /* G2 against G1, plane px */
        if (mask) {
            detrend_w(G1, wgt, H, W);
            detrend_w(G2, wgt, H, W);
        } else {
            detrend(G1, H, W, t_cs.rs.data(), t_cs.cs.data());
            detrend(G2, H, W, t_cs.rs.data(), t_cs.cs.data());
        }

        /* Z = d1 w + i d2 w; one FFT, then F1 = (Z[k] + conj Z[-k]) / 2, F2 = (Z[k] - conj Z[-k]) / 2i */
        std::complex<double> *const Z = t_cs.Z.data();
        for (size_t k = 0; k < N; k++) Z[k] = std::complex<double>(G1[k] * wgt[k], G2[k] * wgt[k]);
        namespace pf = sharp_pocketfft_cutoff;
        const pf::shape_t shape{(size_t)H, (size_t)W};
        const pf::stride_t str{(ptrdiff_t)(W * sizeof(std::complex<double>)), (ptrdiff_t)sizeof(std::complex<double>)};
        const pf::shape_t axes{0, 1};
        pf::c2c<double>(shape, str, str, axes, true, Z, Z, 1.0, 1);

        double *const fy = t_cs.fy.data();
        double *const fx = t_cs.fx.data();
        for (int i = 0; i < H; i++) fy[i] = fftfreq(i, H);
        for (int j = 0; j < W; j++) fx[j] = fftfreq(j, W);
        const int NB = SHARP_CUT_BINS;
        double S[SHARP_CUT_BINS], V[SHARP_CUT_BINS];
        int32_t cnt[SHARP_CUT_BINS];
        for (int k = 0; k < NB; k++) S[k] = V[k] = 0.0, cnt[k] = 0;
        for (int i = 0; i < H; i++) {
            if (fy[(size_t)i] == 0.0) continue;
            const int im = (H - i) % H;
            for (int j = 0; j < W; j++) {
                const double fxj = fx[(size_t)j];
                if (!(fxj > 0.0)) continue;
                const double f = std::hypot(fy[(size_t)i], fxj) / 2.0;
                if (!(f <= FMAX)) continue;
                const int jm = (W - j) % W;
                const std::complex<double> z = Z[(size_t)i * W + j], zm = std::conj(Z[(size_t)im * W + jm]);
                const std::complex<double> F1 = (z + zm) * 0.5;
                const std::complex<double> F2 = (z - zm) * std::complex<double>(0.0, -0.5);
                const double ang = 2.0 * PI * (fy[(size_t)i] * dy + fxj * dx);
                const std::complex<double> X = F1 * std::conj(F2) * std::complex<double>(std::cos(ang), std::sin(ang));
                const int k = std::min((int)(f / FMAX * (double)NB), NB - 1);
                S[k] += X.real();
                V[k] += X.imag() * X.imag();
                cnt[k]++;
            }
        }
        double zz[SHARP_CUT_BINS];
        for (int k = 0; k < NB; k++) {
            zz[k] = S[k] / std::sqrt(std::max(V[k], 1e-30));
            o.z[k] = zz[k];
            o.S[k] = S[k];
            o.V[k] = V[k];
            o.n[k] = cnt[k];
        }
        const double df = FMAX / NB;
        auto fc = [&](int k) { return ((double)k + 0.5) * df; };
        int k = K0;
        while (k < NB && zz[k] >= ZMIN) k++;
        o.z_max = zz[K0];
        for (int q = K0; q < NB; q++) o.z_max = std::max(o.z_max, zz[q]);
        o.z_low = (zz[2] + zz[3] + zz[4] + zz[5]) / 4.0;
        if (k == K0) {
            o.state = SHARP_CUT_NO_SIGNAL;
            o.cut_i = o.cut_run = fc(K0) / 2;
        } else {
            o.state = SHARP_CUT_OK;
            o.run_bins = k - K0;
            o.cut_run = fc(k - 1);
            if (k == NB) {
                o.cut_i = FMAX;
            } else {
                const double t = (zz[k - 1] - ZMIN) / std::max(zz[k - 1] - zz[k], 1e-12);
                o.cut_i = fc(k - 1) + t * df;
            }
        }
        return finish();
    });
}
