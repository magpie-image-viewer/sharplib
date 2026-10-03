/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Block Vectors (sharp_motion_mh): the multi-hypothesis block matcher of Magpie's pan-vector view.
 *
 * Two grey frames of a burst, a panning camera: the background moves one way between them, a subject the
 * photographer holds still stays near its frame position. The function finds the competing motions and says,
 * for every block of a grid, which one explains it.
 *
 *   both frames are reduced 2x (2 x 2 mean);
 *   hypotheses: the `hyps` strongest separated peaks of the global phase correlation (pocketfft, Hann
 *     window, peaks 13 x 13 px apart) and the zero shift (added when it is not among them);
 *   per block of `block` px at stride `step` and per hypothesis: the best zero-mean normalised cross-
 *     correlation over the hypothesis shift and its four +-jitter neighbours (integral images: the sums of A, A^2,
 *     B, B^2 once, the cross sum once per shift);
 *   the dominant hypothesis is the one that wins most blocks with ncc >= ncc_min (the background); a block is
 *     foreground when another hypothesis beats the dominant one by `margin` with ncc >= ncc_min.
 *
 * Output per block: the shift of the hypothesis assigned to the block (the winner for a foreground block, the
 * dominant one otherwise), in input px, its ncc, and its hypothesis index (-1: the block could not be tested,
 * for example flat or leaving the frame). Scalar single-thread C++ at the baseline ISA, deterministic. It
 * reproduces the numpy prototype of the motion spike (analysis-scripts/motion/motionlib.py of Magpie), which
 * it replaces, up to float summation order. */
#include "motion_pc.h"
#include "sharp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

#define POCKETFFT_NAMESPACE sharp_pocketfft_motion
#include "third_party/pocketfft/pocketfft_hdronly.h"

namespace sharp_motion {


std::vector<float> reduce2(const uint8_t *a, ptrdiff_t stride, int w2, int h2)
{
    std::vector<float> o((size_t)w2 * h2);
    for (int y = 0; y < h2; y++) {
        const uint8_t *r0 = a + (ptrdiff_t)(2 * y) * stride, *r1 = r0 + stride;
        float *d = o.data() + (size_t)y * w2;
        for (int x = 0; x < w2; x++) d[x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
    }
    return o;
}

/* the mean-free, Hann-windowed spectrum of A (w x h floats) */
Spectrum pc_spectrum(const std::vector<float> &A, int w, int h)
{
    std::vector<float> a(A);
    double ma = 0;
    for (size_t i = 0; i < a.size(); i++) ma += a[i];
    ma /= (double)a.size();
    std::vector<float> hy(h), hx(w);
    for (int i = 0; i < h; i++) hy[i] = h > 1 ? 0.5f - 0.5f * std::cos(2 * 3.14159265f * i / (h - 1)) : 1.f;
    for (int i = 0; i < w; i++) hx[i] = w > 1 ? 0.5f - 0.5f * std::cos(2 * 3.14159265f * i / (w - 1)) : 1.f;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) a[(size_t)y * w + x] = (a[(size_t)y * w + x] - (float)ma) * (hy[y] * hx[x]);
    using namespace sharp_pocketfft_motion;
    const size_t wc = (size_t)w / 2 + 1;
    Spectrum S;
    S.w = w;
    S.h = h;
    S.F.resize((size_t)h * wc);
    shape_t sh{(size_t)h, (size_t)w};
    stride_t si{(ptrdiff_t)(w * sizeof(float)), (ptrdiff_t)sizeof(float)};
    stride_t so{(ptrdiff_t)(wc * sizeof(std::complex<float>)), (ptrdiff_t)sizeof(std::complex<float>)};
    shape_t ax{0, 1};
    r2c(sh, si, so, ax, true, a.data(), S.F.data(), 1.0f, 1);
    return S;
}

/* the phase-correlation surface of two spectra of one size: the cross spectrum B conj(A) divided by
 * |B conj(A)| + eps_abs + eps_rel max |B conj(A)|, inverse transformed (h x w floats) */
std::vector<float> pc_surface(const Spectrum &A, const Spectrum &B, float eps_abs, float eps_rel)
{
    const int w = A.w, h = A.h;
    using namespace sharp_pocketfft_motion;
    const size_t wc = (size_t)w / 2 + 1;
    std::vector<std::complex<float>> R(A.F.size());
    float mx = 0;
    for (size_t i = 0; i < R.size(); i++) {
        R[i] = B.F[i] * std::conj(A.F[i]);
        if (eps_rel > 0) mx = std::max(mx, std::abs(R[i]));
    }
    const float add = eps_abs + eps_rel * mx;
    for (size_t i = 0; i < R.size(); i++) R[i] = R[i] / (std::abs(R[i]) + add);
    std::vector<float> c((size_t)h * w);
    shape_t sh{(size_t)h, (size_t)w};
    stride_t si{(ptrdiff_t)(w * sizeof(float)), (ptrdiff_t)sizeof(float)};
    stride_t so{(ptrdiff_t)(wc * sizeof(std::complex<float>)), (ptrdiff_t)sizeof(std::complex<float>)};
    shape_t ax{0, 1};
    c2r(sh, so, si, ax, false, R.data(), c.data(), 1.0f, 1);
    return c;
}

/* the k strongest separated peaks (13 x 13 px apart) of the phase correlation of A and B (w x h floats) */
std::vector<Peak> pc_peaks(const std::vector<float> &A, const std::vector<float> &B, int w, int h, int k)
{
    std::vector<float> c = pc_surface(pc_spectrum(A, w, h), pc_spectrum(B, w, h), 1e-6f, 0.f);
    std::vector<Peak> out;
    for (int n = 0; n < k; n++) {
        size_t bi = 0;
        float bv = -1e30f;
        for (size_t i = 0; i < c.size(); i++)
            if (c[i] > bv) {
                bv = c[i];
                bi = i;
            }
        int y = (int)(bi / w), x = (int)(bi % w);
        out.push_back({x > w / 2 ? x - w : x, y > h / 2 ? y - h : y});
        for (int dy = -6; dy <= 6; dy++)
            for (int dx = -6; dx <= 6; dx++) c[(size_t)(((y + dy) % h + h) % h) * w + ((x + dx) % w + w) % w] = -1e30f;
    }
    return out;
}

/* the k strongest separated peaks of a surface from pc_surface, each refined to sub-pixel by a parabola through
 * its row and column neighbours (wrapping at the edges), and its z-score (peak minus the surface mean, over the
 * surface standard deviation) */
std::vector<SubPeak> pc_peaks_sub(const std::vector<float> &c, int w, int h, int k)
{
    double s1 = 0, s2 = 0;
    for (size_t i = 0; i < c.size(); i++) {
        s1 += c[i];
        s2 += (double)c[i] * c[i];
    }
    const double mean = s1 / (double)c.size();
    const double sd = std::sqrt(std::max(0.0, s2 / (double)c.size() - mean * mean));
    std::vector<float> cs(c);
    std::vector<SubPeak> out;
    for (int n = 0; n < k; n++) {
        size_t bi = 0;
        float bv = -1e30f;
        for (size_t i = 0; i < cs.size(); i++)
            if (cs[i] > bv) {
                bv = cs[i];
                bi = i;
            }
        if (bv <= -1e29f) break;
        const int y = (int)(bi / w), x = (int)(bi % w);
        const float m = c[bi];
        auto at = [&](int yy, int xx) { return c[(size_t)((yy % h + h) % h) * w + (xx % w + w) % w]; };
        float d[2];
        for (int ax = 0; ax < 2; ax++) {
            const float l = ax == 0 ? at(y - 1, x) : at(y, x - 1), r = ax == 0 ? at(y + 1, x) : at(y, x + 1);
            const float den = l - 2 * m + r;
            const float off = std::fabs(den) > 1e-12f ? 0.5f * (l - r) / den : 0.f;
            const int i = ax == 0 ? y : x, nn = ax == 0 ? h : w;
            const float v = (float)i + off;
            d[ax] = v > (float)nn / 2 ? v - (float)nn : v;
        }
        out.push_back({d[1], d[0], (float)((m - mean) / (sd + 1e-12))});
        for (int dy = -6; dy <= 6; dy++)
            for (int dx = -6; dx <= 6; dx++) cs[(size_t)(((y + dy) % h + h) % h) * w + ((x + dx) % w + w) % w] = -1e30f;
    }
    return out;
}

} // namespace sharp_motion

namespace {

using sharp_motion::pc_peaks;
using sharp_motion::Peak;
using sharp_motion::reduce2;

constexpr int MAX_HYP = SHARP_MH_MAX_HYP;

/* (w+1) x (h+1) integral image of v(x, y) over a w x h image */
template <class F> void integral(std::vector<double> &I, int w, int h, F v)
{
    const size_t W = (size_t)w + 1;
    I.assign(W * ((size_t)h + 1), 0.0);
    for (int y = 0; y < h; y++) {
        double row = 0;
        double *dst = I.data() + (size_t)(y + 1) * W + 1;
        const double *up = I.data() + (size_t)y * W + 1;
        for (int x = 0; x < w; x++) {
            row += v(x, y);
            dst[x] = up[x] + row;
        }
    }
}

inline double bsum(const std::vector<double> &I, int w, int x, int y, int bs)
{
    const size_t W = (size_t)w + 1;
    return I[(size_t)(y + bs) * W + x + bs] - I[(size_t)y * W + x + bs] - I[(size_t)(y + bs) * W + x] +
           I[(size_t)y * W + x];
}

int run(const uint8_t *a8, const uint8_t *b8, int width, int height, ptrdiff_t stride, const sharp_mh_params *par,
        float *vx, float *vy, float *ncc_out, int8_t *hyp_out, sharp_mh_info *info)
{
    const auto t0 = std::chrono::steady_clock::now();
    const int bs = par->block, step = par->step, jit = par->jitter;
    const int w = width / 2, h = height / 2;
    if (w < bs || h < bs) return SHARP_E_SMALL;
    const int ny = (h - bs) / step + 1, nx = (w - bs) / step + 1;
    info->nx = nx;
    info->ny = ny;
    info->grid_x0 = (float)bs;
    info->grid_y0 = (float)bs;
    info->grid_step = (float)(2 * step);
    info->block = 2 * bs;
    if (!vx) return SHARP_OK;
    const size_t nb = (size_t)nx * ny;

    const std::vector<float> A = reduce2(a8, stride, w, h), B = reduce2(b8, stride, w, h);
    std::vector<Peak> hyps = pc_peaks(A, B, w, h, par->hyps);
    bool zero = false;
    for (const Peak &p : hyps) zero = zero || (p.dx == 0 && p.dy == 0);
    if (!zero) hyps.push_back({0, 0});
    const int nh = (int)hyps.size();

    std::vector<double> Ia, Iaa, Ib, Ibb, Iab;
    integral(Ia, w, h, [&](int x, int y) { return (double)A[(size_t)y * w + x]; });
    integral(Iaa, w, h, [&](int x, int y) {
        double v = A[(size_t)y * w + x];
        return v * v;
    });
    integral(Ib, w, h, [&](int x, int y) { return (double)B[(size_t)y * w + x]; });
    integral(Ibb, w, h, [&](int x, int y) {
        double v = B[(size_t)y * w + x];
        return v * v;
    });
    const double n = (double)bs * bs;
    std::vector<float> best((size_t)nh * nb, -1.f);
    std::vector<int> bsx((size_t)nh * nb, 0), bsy((size_t)nh * nb, 0);
    static const int ox[5] = {0, 1, -1, 0, 0}, oy[5] = {0, 0, 0, 1, -1};
    for (int hi = 0; hi < nh; hi++)
        for (int o = 0; o < 5; o++) {
            const int sx = hyps[hi].dx + ox[o] * jit, sy = hyps[hi].dy + oy[o] * jit;
            /* a(x, y) is compared with b(x + sx, y + sy): the overlap of A with the shifted B */
            const int xa0 = std::max(0, -sx), xa1 = std::min(w, w - sx), ya0 = std::max(0, -sy),
                      ya1 = std::min(h, h - sy);
            if (xa1 - xa0 < bs || ya1 - ya0 < bs) continue;
            if (o > 0 && jit == 0) continue;
            integral(Iab, w, h, [&](int x, int y) {
                return (x >= xa0 && x < xa1 && y >= ya0 && y < ya1)
                           ? (double)A[(size_t)y * w + x] * B[(size_t)(y + sy) * w + x + sx]
                           : 0.0;
            });
            for (int by = 0; by < ny; by++)
                for (int bx = 0; bx < nx; bx++) {
                    const int x = bx * step, y = by * step;
                    if (x < xa0 || y < ya0 || x + bs > xa1 || y + bs > ya1) continue;
                    const double sa = bsum(Ia, w, x, y, bs), saa = bsum(Iaa, w, x, y, bs);
                    const double sb = bsum(Ib, w, x + sx, y + sy, bs), sbb = bsum(Ibb, w, x + sx, y + sy, bs);
                    const double sab = bsum(Iab, w, x, y, bs);
                    const double va = saa - sa * sa / n, vb = sbb - sb * sb / n;
                    if (va <= 4 * n || vb <= 4 * n) continue;
                    const float ncc = (float)((sab - sa * sb / n) / std::sqrt(std::max(va * vb, 1e-3)));
                    const size_t i = (size_t)hi * nb + (size_t)by * nx + bx;
                    if (ncc > best[i]) {
                        best[i] = ncc;
                        bsx[i] = sx;
                        bsy[i] = sy;
                    }
                }
        }

    /* winner per block (first maximum), dominant hypothesis = most blocks won with ncc >= ncc_min */
    std::vector<int> win(nb), votes(nh, 0);
    std::vector<float> top(nb);
    for (size_t i = 0; i < nb; i++) {
        int bi = 0;
        float bv = -1.f;
        for (int hi = 0; hi < nh; hi++)
            if (best[(size_t)hi * nb + i] > bv) {
                bv = best[(size_t)hi * nb + i];
                bi = hi;
            }
        win[i] = bi;
        top[i] = bv;
        if (bv >= par->ncc_min) votes[bi]++;
    }
    const int dom = (int)(std::max_element(votes.begin(), votes.end()) - votes.begin());
    int nfg = 0, nok = 0;
    for (size_t i = 0; i < nb; i++) {
        const float nd = best[(size_t)dom * nb + i];
        const bool fg = win[i] != dom && top[i] >= par->ncc_min && nd > -0.99f && top[i] - nd >= par->margin;
        const bool ok = fg || nd > 0.f;
        const int hi = fg ? win[i] : dom;
        const size_t k = (size_t)hi * nb + i;
        vx[i] = ok ? 2.f * (float)bsx[k] : 0.f;
        vy[i] = ok ? 2.f * (float)bsy[k] : 0.f;
        if (!ok) {
            /* a block that cannot be tested keeps the dominant shift so a plot has no hole */
            vx[i] = 2.f * (float)hyps[dom].dx;
            vy[i] = 2.f * (float)hyps[dom].dy;
        }
        if (ncc_out) ncc_out[i] = ok ? best[k] : -1.f;
        if (hyp_out) hyp_out[i] = (int8_t)(ok ? hi : -1);
        nfg += fg;
        nok += ok;
    }
    info->nh = nh;
    info->dom = dom;
    for (int i = 0; i < MAX_HYP; i++) {
        info->hyp_dx[i] = i < nh ? 2 * hyps[i].dx : 0;
        info->hyp_dy[i] = i < nh ? 2 * hyps[i].dy : 0;
        info->votes[i] = i < nh ? votes[i] : 0;
    }
    info->fg = nfg;
    info->ok = nok;
    info->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

} // namespace

extern "C" SHARP_API int sharp_motion_version(void) { return SHARP_MOTION_VERSION; }

extern "C" SHARP_API void sharp_mh_params_default(sharp_mh_params *p)
{
    if (!p) return;
    p->block = 24;
    p->step = 12;
    p->hyps = 3;
    p->jitter = 1;
    p->ncc_min = 0.5f;
    p->margin = 0.15f;
}

extern "C" SHARP_API int sharp_motion_mh(const uint8_t *a, const uint8_t *b, int width, int height, ptrdiff_t stride,
                                         const sharp_mh_params *params, float *vx, float *vy, float *ncc, int8_t *hyp,
                                         sharp_mh_info *info)
{
    if (!a || !b || !info || width <= 0 || height <= 0) return SHARP_E_ARG;
    const ptrdiff_t as = stride < 0 ? -stride : stride;
    if (as < width || as > PTRDIFF_MAX / height) return SHARP_E_ARG;
    if ((vx == nullptr) != (vy == nullptr)) return SHARP_E_ARG;
    sharp_mh_params par;
    sharp_mh_params_default(&par);
    if (params) par = *params;
    if (par.block < 4 || par.block > 256 || par.step < 1 || par.step > par.block || par.hyps < 1 ||
        par.hyps > MAX_HYP - 1 || par.jitter < 0 || par.jitter > 16 || !std::isfinite(par.ncc_min) ||
        !std::isfinite(par.margin))
        return SHARP_E_ARG;
    try {
        return run(a, b, width, height, stride, &par, vx, vy, ncc, hyp, info);
    } catch (const std::bad_alloc &) {
        return SHARP_E_NOMEM;
    } catch (...) {
        return SHARP_E_INTERNAL;
    }
}
