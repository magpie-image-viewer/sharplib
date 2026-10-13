/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Part Match: the template-in-search matcher of Burst Registration. The same definitions as Magpie's field/pairs.py
 * match_part (the numpy reference); see include/sharp/matchpart.h. Double precision, the same operators (FFT low-pass
 * and FFT correlation, integral images), so the readings agree with the reference to rounding. One translation
 * unit, no ISA paths: the work is the FFTs. */
#include "api_util.h"
#include "internal.h"
#define POCKETFFT_NAMESPACE sharp_pocketfft_matchpart
#include "third_party/pocketfft/pocketfft_hdronly.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <vector>

namespace sharp {
namespace {

namespace pf = POCKETFFT_NAMESPACE;
typedef std::complex<double> cd;

const double PI = 3.14159265358979323846;

/* numpy's fftfreq(n)[k] (k times 1 / n, the way numpy forms it) */
inline double freq(int k, int n) { return (double)(k < (n + 1) / 2 ? k : k - n) * (1.0 / (double)n); }

/* Real 2-D plane (h x w, dense) -> half spectrum (h x (w / 2 + 1)), and back (scaled by 1 / (h w)) */
struct Fft2 {
    int h, w, wc;
    pf::shape_t shape, axes{0, 1};
    pf::stride_t sr, sc;
    Fft2(int h_, int w_)
        : h(h_), w(w_), wc(w_ / 2 + 1), shape{(size_t)h_, (size_t)w_},
          sr{(ptrdiff_t)(w_ * sizeof(double)), (ptrdiff_t)sizeof(double)},
          sc{(ptrdiff_t)(wc * sizeof(cd)), (ptrdiff_t)sizeof(cd)}
    {}
    void fwd(const double *in, cd *out) const { pf::r2c<double>(shape, sr, sc, axes, true, in, out, 1.0, 1); }
    void inv(const cd *in, double *out) const
    { pf::c2r<double>(shape, sc, sr, axes, false, in, out, 1.0 / ((double)h * (double)w), 1); }
};

/* transfer function of the low-pass at spectrum entry (ky, kx) of an h x w plane: numpy's
 * exp(-2 (pi sigma)^2 (fy^2 + fx^2)) with fftfreq on both axes */
inline double lp_gain(int ky, int kx, int h, int w, double c)
{
    const double fy = freq(ky, h), fx = freq(kx, w);
    return std::exp(c * (fy * fy + fx * fx));
}

/* numpy's mean and var of a dense array: pairwise sum is not reproduced (the plain sum agrees to ~1e-16 relative) */
inline double mean_of(const double *p, size_t n)
{
    double s = 0;
    for (size_t i = 0; i < n; i++) s += p[i];
    return s / (double)n;
}

/* P minus its mean, low-passed (the spectrum of the mean-free plane times the gain), into out */
void lowpass0(const double *P, int h, int w, double sigma, std::vector<double> &out)
{
    const Fft2 f(h, w);
    std::vector<double> z((size_t)h * w);
    const double m = mean_of(P, z.size());
    for (size_t i = 0; i < z.size(); i++) z[i] = P[i] - m;
    std::vector<cd> spec((size_t)h * f.wc);
    f.fwd(z.data(), spec.data());
    const double c = -2.0 * ((PI * sigma) * (PI * sigma));
    for (int ky = 0; ky < h; ky++)
        for (int kx = 0; kx < f.wc; kx++) spec[(size_t)ky * f.wc + kx] *= lp_gain(ky, kx, h, w, c);
    out.assign(z.size(), 0.0);
    f.inv(spec.data(), out.data());
}

} // namespace
} // namespace sharp

using namespace sharp;

extern "C" SHARP_API ic_status sharp_match_part(const double *T, int32_t th, int32_t tw, ptrdiff_t t_stride,
                                                const double *B, int32_t bh, int32_t bw, ptrdiff_t b_stride,
                                                const double nT[2], const double nB[2], double sigma,
                                                sharp_match_part_result *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && T && B && nT && nB && th >= 2 && tw >= 2 && bh >= th && bw >= tw && t_stride >= tw &&
                        b_stride >= bw && std::isfinite(sigma) && sigma > 0 && std::isfinite(nT[0]) &&
                        std::isfinite(nT[1]) && std::isfinite(nB[0]) && std::isfinite(nB[1]),
                    "invalid argument");
        const auto t0 = std::chrono::steady_clock::now();
        const size_t nt = (size_t)th * tw, nb = (size_t)bh * bw;
        /* dense copies of the raw planes */
        std::vector<double> Tr(nt), Br(nb);
        for (int y = 0; y < th; y++)
            std::copy(T + (ptrdiff_t)y * t_stride, T + (ptrdiff_t)y * t_stride + tw, &Tr[(size_t)y * tw]);
        for (int y = 0; y < bh; y++)
            std::copy(B + (ptrdiff_t)y * b_stride, B + (ptrdiff_t)y * b_stride + bw, &Br[(size_t)y * bw]);
        /* 1 low-pass of both planes (mean removed) */
        std::vector<double> A, Bl;
        lowpass0(Tr.data(), th, tw, sigma, A);
        lowpass0(Br.data(), bh, bw, sigma, Bl);
        /* 2 match: ncc map over the (bh - th + 1) x (bw - tw + 1) positions */
        const int mh = bh - th + 1, mw = bw - tw + 1;
        const double mA = mean_of(A.data(), nt);
        /* the correlation runs on a plane of a fast FFT size (fh x fw, at least the search size): the positions kept
         * are those where the template lies wholly inside the search plane, which no wrap-around reaches, so the
         * values equal the circular correlation at the search size that the reference computes */
        const int fh = (int)pf::detail::util::good_size_real((size_t)bh),
                  fw = (int)pf::detail::util::good_size_real((size_t)bw);
        const size_t nf = (size_t)fh * fw;
        std::vector<double> Tz(nf, 0.0),
            Sp(nf, 0.0); /* zero-mean template, reversed; the low-passed search plane; both padded */
        double ss = 0;
        for (int y = 0; y < th; y++)
            for (int x = 0; x < tw; x++) {
                const double v = A[(size_t)y * tw + x] - mA;
                Tz[(size_t)(th - 1 - y) * fw + (tw - 1 - x)] = v;
                ss += v * v;
            }
        for (int y = 0; y < bh; y++) std::copy(&Bl[(size_t)y * bw], &Bl[(size_t)y * bw] + bw, &Sp[(size_t)y * fw]);
        const double sT = std::sqrt(ss);
        const Fft2 ff(fh, fw);
        std::vector<cd> specT((size_t)fh * ff.wc), specS((size_t)fh * ff.wc);
        ff.fwd(Tz.data(), specT.data());
        ff.fwd(Sp.data(), specS.data());
        for (size_t i = 0; i < specT.size(); i++) specT[i] *= specS[i];
        std::vector<double> cc(nf);
        ff.inv(specT.data(), cc.data());
        /* integral images of Bl and Bl^2 (cumsum down the rows, then along them: numpy's order) */
        const size_t iw = (size_t)bw + 1;
        std::vector<double> I((size_t)(bh + 1) * iw, 0.0), I2((size_t)(bh + 1) * iw, 0.0);
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                const double v = Bl[(size_t)y * bw + x];
                I[(size_t)(y + 1) * iw + x + 1] = v;
                I2[(size_t)(y + 1) * iw + x + 1] = v * v;
            }
        for (int y = 1; y <= bh; y++)
            for (int x = 0; x <= bw; x++) {
                I[(size_t)y * iw + x] += I[(size_t)(y - 1) * iw + x];
                I2[(size_t)y * iw + x] += I2[(size_t)(y - 1) * iw + x];
            }
        for (int y = 0; y <= bh; y++)
            for (int x = 1; x <= bw; x++) {
                I[(size_t)y * iw + x] += I[(size_t)y * iw + x - 1];
                I2[(size_t)y * iw + x] += I2[(size_t)y * iw + x - 1];
            }
        auto box = [&](const std::vector<double> &M, int i, int j) {
            return M[(size_t)(i + th) * iw + (j + tw)] - M[(size_t)i * iw + (j + tw)] - M[(size_t)(i + th) * iw + j] +
                   M[(size_t)i * iw + j];
        };
        double best = -INFINITY;
        int iy = 0, ix = 0;
        double ncc = 0;
        for (int i = 0; i < mh; i++)
            for (int j = 0; j < mw; j++) {
                const double s1 = box(I, i, j);
                const double var = std::max(box(I2, i, j) - s1 * s1 / (double)nt, 1e-9);
                const double v = cc[(size_t)(i + th - 1) * fw + (j + tw - 1)] / (sT * std::sqrt(var));
                if (v > best) {
                    best = v;
                    iy = i;
                    ix = j;
                    ncc = v;
                }
            }
        /* 3 ceiling */
        double g = 0;
        {
            const double c = -4.0 * ((PI * sigma) * (PI * sigma));
            for (int ky = 0; ky < th; ky++)
                for (int kx = 0; kx < tw; kx++) {
                    const double fy = freq(ky, th), fx = freq(kx, tw);
                    g += std::exp(c * (fy * fy + fx * fx));
                }
            g /= (double)nt;
        }
        auto keep = [&](const double *X, const double *Xraw, const double *n, int xstride) {
            /* variance of the low-passed block X (rows of stride xstride) and mean of the raw block */
            double s = 0, sr = 0;
            for (int y = 0; y < th; y++)
                for (int x = 0; x < tw; x++) {
                    s += X[(size_t)y * xstride + x];
                    sr += Xraw[(size_t)y * xstride + x];
                }
            const double m = s / (double)nt;
            double q = 0;
            for (int y = 0; y < th; y++)
                for (int x = 0; x < tw; x++) {
                    const double d = X[(size_t)y * xstride + x] - m;
                    q += d * d;
                }
            const double v = q / (double)nt;
            const double nv = g * (n[0] * std::max(sr / (double)nt, 0.0) + n[1]);
            return v > 0 ? std::max(v - nv, 0.0) / v : 0.0;
        };
        const double kT = keep(A.data(), Tr.data(), nT, tw);
        const double kB = keep(&Bl[(size_t)iy * bw + ix], &Br[(size_t)iy * bw + ix], nB, bw);
        const double ceil_ = std::sqrt(kT * kB);
        sharp_match_part_result o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_MATCHPART_VERSION;
        o.iy = iy;
        o.ix = ix;
        o.edge = (iy == 0 || iy == mh - 1 || ix == 0 || ix == mw - 1) ? 1 : 0;
        o.ncc = ncc;
        o.ceil = ceil_;
        o.score = ceil_ > 0 ? ncc / ceil_ : 0.0;
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *out = o;
        return IC_OK;
    });
}
