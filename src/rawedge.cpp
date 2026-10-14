/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Width: the blur of the edges inside a RAW Bayer window, read from the two green planes. The same
 * definitions and constants as Magpie's field/rawedge.py (the numpy reference); see include/sharp/rawedge.h.
 * Row by row: the separable filters run on one output row at a time (rows of the padded planes in, one row of each
 * map out), so no gradient map is stored; the per-ISA kernels (rawedge_impl.inl) do the element-wise work. The sums
 * follow numpy's order (taps in order, pairwise sums of the block lists), so the readings agree with the reference to
 * a few ulp. */
#include "api_util.h"
#include "internal.h"
#include "heat_internal.h"
#include "rawedge_internal.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace sharp {
namespace {

const int BAND = 5;                        /* dilation of the confirmed core for the measurement band */
const int MIN_CORE = 20;                   /* minimum confirmed core px for a reading */
const int MIN_BLOCKS = 4;                  /* minimum 16 x 16 blocks holding band px (jackknife) */
const double FDR_MAX = 0.05;               /* accepted share of false confirmations */
const double MAX_CORE_SHARE = 0.5;         /* core share of the zone above which the zone is texture */
const int BLOCK = 16;
const double SCALES[3] = {0.6, 1.5, 3.0};  /* SF, SM, SC, half px; SM is also the detection scale */
const double SMOOTH_SD = 2.0;              /* scale of the local mean, half px */
const double P_MIN = 0.5, P_MAX = 2.0;     /* range of the edge-profile exponent */
const double MU0 = 0.36502371814827494, TAU0 = 0.6086496393668217; /* prior of log2 s: empirical Bayes */
const double SAT_K = 3.0;                  /* saturation margin in noise sd */
const double SAT_R = 9.0;                  /* exclusion radius around a saturated sample: 3 SC, half px */
const int ZONE_MARGIN = 8;                 /* half px */
const double MIN_SE = 0.03;                /* floor of the jackknife standard error of log2 s */
const double T_GRID[6] = {3.0, 3.25, 3.5, 4.0, 4.5, 5.0};
const int PAD = 14; /* reflect padding of the green planes: widest kernel radius (13) plus one */
const int MAX_TAPS = 27; /* 2 * 13 + 1 */
const int MIN_PLANE = 32; /* smallest plane side the reflection and the zone need */
const size_t KEEP_BYTES = (size_t)16 << 20; /* scratch kept between calls */

/* step table: sensor-px sigma of noise-free Gaussian steps against L1 = ln(E_f / E_m) of the same pipeline */
const double S_GRID[15] = {0.4, 0.5, 0.6, 0.75, 0.9, 1.1, 1.35, 1.65, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0};
const double CAL_L1[15] = {0.8439883186260245,  0.807563287970031,   0.7927997646215539, 0.757422411173208,
                           0.7204958429751043,  0.6601383607678337,  0.5897613167830831, 0.5109283478177804,
                           0.4308046721198957,  0.33947300540781167, 0.2705224489218986, 0.17925335536458958,
                           0.12533926255817063, 0.07965668075587942, 0.05493071899040396};

/* numpy's pairwise sum of n doubles (the order of np.sum on a contiguous array) */
double pairwise(const double *a, int n)
{
    if (n < 8) {
        double r = 0.0;
        for (int i = 0; i < n; i++) r += a[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        int i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise(a, n2) + pairwise(a + n2, n - n2);
}

/* 1-D Gaussian g and derivative-of-Gaussian d sampled at tap positions t - shift: sum g = 1, the derivative of a unit
 * ramp is 1 (kernels() of the reference); sg2 and sd2 the sums of squares */
struct Kern {
    int r = 0, nt = 0;
    double g[MAX_TAPS], d[MAX_TAPS];
    double sg2 = 0.0, sd2 = 0.0;
};

void make_kernel(double sigma, double shift, Kern &k)
{
    const int r = (int)std::ceil(4.0 * sigma) + 1;
    const int nt = 2 * r + 1;
    double x[MAX_TAPS], xd[MAX_TAPS], sq[MAX_TAPS];
    k.r = r;
    k.nt = nt;
    for (int i = 0; i < nt; i++) {
        x[i] = (double)(i - r) + shift;
        const double q = x[i] / sigma;
        k.g[i] = std::exp(-0.5 * (q * q));
    }
    const double sg = pairwise(k.g, nt);
    for (int i = 0; i < nt; i++) k.g[i] /= sg;
    for (int i = 0; i < nt; i++) k.d[i] = -x[i] * k.g[i];
    const double sd = pairwise(k.d, nt);
    for (int i = 0; i < nt; i++) k.d[i] -= k.g[i] * sd;
    for (int i = 0; i < nt; i++) xd[i] = x[i] * k.d[i];
    const double sxd = pairwise(xd, nt);
    for (int i = 0; i < nt; i++) k.d[i] /= -sxd;
    for (int i = 0; i < nt; i++) sq[i] = k.g[i] * k.g[i];
    k.sg2 = pairwise(sq, nt);
    for (int i = 0; i < nt; i++) sq[i] = k.d[i] * k.d[i];
    k.sd2 = pairwise(sq, nt);
}

/* the kernels of one green plane at the four scales (0.6, 1.5, 3.0, and 2.0 for the local mean) */
struct PlaneKern {
    Kern y[4], x[4];
};

const double KERN_SIGMA[4] = {SCALES[0], SCALES[1], SCALES[2], SMOOTH_SD};

/* the tables the solve reads, built once (a static initialiser: thread-safe, constant afterwards) */
struct Tables {
    double l1[15], logs[15];
    Tables()
    {
        for (int i = 0; i < 15; i++) {
            l1[i] = CAL_L1[14 - i];
            logs[i] = std::log(S_GRID[14 - i]);
        }
    }
};
const Tables &tables()
{
    static const Tables t;
    return t;
}

/* sensor-px sigma of a step with this L1 (L1 falls as s grows), clipped to the table ends; np.interp's arithmetic */
double s_from_step_l1(double L1)
{
    const Tables &t = tables();
    const double x = std::min(std::max(L1, t.l1[0]), t.l1[14]);
    if (std::isnan(x)) return x;
    if (x >= t.l1[14]) return std::exp(t.logs[14]);
    int j = (int)(std::upper_bound(t.l1, t.l1 + 15, x) - t.l1) - 1;
    if (j < 0) j = 0;
    const double slope = (t.logs[j + 1] - t.logs[j]) / (t.l1[j + 1] - t.l1[j]);
    return std::exp(slope * (x - t.l1[j]) + t.logs[j]);
}

/* (y = log2 s in sensor px, p) from the three energies; false unless E_f > E_m > E_c > 0 */
bool solve(const double E[3], double &y, double &p_out)
{
    const double Ef = E[0], Em = E[1], Ec = E[2];
    if (!(Ec > 0 && Em > Ec && Ef > Em)) return false;
    const double L1 = std::log(Ef / Em), L2 = std::log(Em / Ec);
    const double sm = SCALES[1], sc = SCALES[2];
    double p = 0.5;
    double s = s_from_step_l1(L1);
    for (int it = 0; it < 3; it++) {
        const double sh = s / 2.0;
        const double sh2 = sh * sh; /* half px */
        p = std::min(std::max(L2 / std::log((sh2 + sc * sc) / (sh2 + sm * sm)), P_MIN), P_MAX);
        s = s_from_step_l1(L1 * 0.5 / p);
    }
    y = std::log2(s);
    p_out = p;
    return true;
}

/* disk dilation (di^2 + dj^2 <= r^2), no wrap-around: out = src dilated, h x w bytes; c: w + 1 ints of scratch */
void dilate(const uint8_t *src, int h, int w, double r, uint8_t *out, int32_t *c)
{
    std::memset(out, 0, (size_t)h * w);
    const int ri = (int)r;
    int wd[64];
    for (int di = -ri; di <= ri; di++)
        wd[di + ri] = (int)std::floor(std::sqrt(std::max(r * r - (double)di * di, 0.0)) + 1e-9);
    for (int i = 0; i < h; i++) {
        const uint8_t *row = src + (size_t)i * w;
        c[0] = 0;
        for (int j = 0; j < w; j++) c[j + 1] = c[j] + (row[j] != 0);
        if (c[w] == 0) continue;
        for (int di = -ri; di <= ri; di++) {
            const int ti = i + di;
            if (ti < 0 || ti >= h) continue;
            const int wv = wd[di + ri];
            uint8_t *o = out + (size_t)ti * w;
            for (int j = 0; j < w; j++) {
                const int lo = j - wv < 0 ? 0 : j - wv;
                const int hi = j + wv + 1 > w ? w : j + wv + 1;
                o[j] |= (uint8_t)(c[hi] - c[lo] > 0);
            }
        }
    }
}

/* scratch of one call, kept per thread and trimmed after a large window; every region is set before it is read */
struct EdgeScratch {
    std::unique_ptr<double[]> d;
    size_t dcap = 0;
    std::unique_ptr<uint8_t[]> b;
    size_t bcap = 0;
    std::vector<int32_t> c;
    double *get_d(size_t n)
    {
        if (dcap < n) {
            d.reset();
            dcap = 0;
            d.reset(new double[n]);
            dcap = n;
        }
        return d.get();
    }
    uint8_t *get_b(size_t n)
    {
        if (bcap < n) {
            b.reset();
            bcap = 0;
            b.reset(new uint8_t[n]);
            bcap = n;
        }
        return b.get();
    }
    void trim()
    {
        if (dcap * sizeof(double) > KEEP_BYTES) {
            d.reset();
            dcap = 0;
        }
        if (bcap > KEEP_BYTES) {
            b.reset();
            bcap = 0;
        }
        if (c.capacity() * sizeof(int32_t) > KEEP_BYTES) std::vector<int32_t>().swap(c);
    }
};
thread_local EdgeScratch t_edge_scratch;

const EdgeOps &ops_for_isa()
{
#if defined(SHARP_HAVE_X86)
    int32_t isa = 0;
    sharp_get_isa(&isa);
    if (isa == SHARP_ISA_AVX512) return isa_avx512::edge_ops();
    if (isa == SHARP_ISA_AVX2) return isa_avx2::edge_ops();
#endif
    return isa_scalar::edge_ops();
}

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

bool finite4(const double *v)
{ return v && std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]); }

int reflect(int k, int n) { return k < 0 ? -k : (k >= n ? 2 * (n - 1) - k : k); }

/* the whole reading; every pointer is valid and the plane is at least MIN_PLANE a side */
void edge_width(const EdgeOps &ops, const uint16_t *win, ptrdiff_t stride, int H1, int W1, const int pr[4],
                const int pc[4], const double black[4], const double ob_var[4], double a, double white,
                sharp_raw_edge_width &o, EdgeTrace *tr)
{
    EdgeScratch &sc = t_edge_scratch;
    const int Hp = H1 + 2 * PAD, Wp = W1 + 2 * PAD;
    const int zh = H1 - 2 * ZONE_MARGIN, zw = W1 - 2 * ZONE_MARGIN;
    const size_t np = (size_t)Hp * Wp;
    double *buf = sc.get_d(2 * np + 18 * (size_t)Wp);
    double *P[2] = {buf, buf + np}; /* padded G1, G2 */
    double *rb = buf + 2 * np; /* row buffers */
    double *V[4] = {rb, rb + Wp, rb + 2 * (size_t)Wp, rb + 3 * (size_t)Wp};
    double *O[6] = {rb + 4 * (size_t)Wp, rb + 5 * (size_t)Wp, rb + 6 * (size_t)Wp,
                    rb + 7 * (size_t)Wp, rb + 8 * (size_t)Wp, rb + 9 * (size_t)Wp};
    double *PR[3] = {rb + 10 * (size_t)Wp, rb + 11 * (size_t)Wp, rb + 12 * (size_t)Wp};
    double *TMP = rb + 13 * (size_t)Wp;
    double *S1 = rb + 14 * (size_t)Wp, *S2 = rb + 15 * (size_t)Wp; /* local means (smooth rows) */
    double *VS = rb + 16 * (size_t)Wp; /* vertical pass of the local mean */
    const size_t nsat = (size_t)H1 * W1, nzone = (size_t)zh * zw;
    uint8_t *byt = sc.get_b(2 * nsat + 2 * nzone);
    uint8_t *sat = byt, *excl = byt + nsat, *code = byt + 2 * nsat, *band = byt + 2 * nsat + nzone;
    sc.c.resize((size_t)std::max(W1, zw) + 2);
    int32_t *cs = sc.c.data();

    /* the four planes, black subtracted; G1 and G2 padded by reflection; the saturation map */
    std::memset(sat, 0, nsat);
    bool any_sat = false;
    for (int p = 0; p < 4; p++) {
        const double full = white - black[p];
        const double thr = full - SAT_K * std::sqrt(a * full + ob_var[p]);
        const bool green = (p == 1 || p == 2);
        for (int i = 0; i < H1; i++) {
            const uint16_t *src = win + (ptrdiff_t)(2 * i + pr[p]) * stride + pc[p];
            double *row = green ? P[p - 1] + (size_t)(i + PAD) * Wp + PAD : TMP;
            ops.extract(src, W1, black[p], row);
            if (ops.sat_or(row, W1, thr, sat + (size_t)i * W1)) any_sat = true;
            if (green) {
                double *full_row = row - PAD;
                for (int k = 1; k <= PAD; k++) {
                    full_row[PAD - k] = row[reflect(-k, W1)];
                    full_row[PAD + W1 - 1 + k] = row[reflect(W1 - 1 + k, W1)];
                }
            }
        }
    }
    for (int p = 0; p < 2; p++) {
        double *pp = P[p];
        for (int k = 1; k <= PAD; k++) {
            std::memcpy(pp + (size_t)(PAD - k) * Wp, pp + (size_t)(PAD + reflect(-k, H1)) * Wp,
                        (size_t)Wp * sizeof(double));
            std::memcpy(pp + (size_t)(PAD + H1 - 1 + k) * Wp, pp + (size_t)(PAD + reflect(H1 - 1 + k, H1)) * Wp,
                        (size_t)Wp * sizeof(double));
        }
    }
    const uint8_t *exclp = nullptr;
    o.sat_px = 0;
    if (any_sat) {
        dilate(sat, H1, W1, SAT_R, excl, cs);
        exclp = excl;
        int64_t n = 0;
        for (size_t i = 0; i < nsat; i++) n += excl[i];
        o.sat_px = (int)n;
    }

    /* kernels of both green planes: the plane positions in G1-grid coordinates, half px */
    PlaneKern K[2];
    for (int q = 0; q < 2; q++) {
        const int pi = q + 1;
        const double oy = (double)(pr[pi] - pr[1]) / 2.0, ox = (double)(pc[pi] - pc[1]) / 2.0;
        for (int s = 0; s < 4; s++) {
            make_kernel(KERN_SIGMA[s], -oy, K[q].y[s]);
            make_kernel(KERN_SIGMA[s], -ox, K[q].x[s]);
        }
    }
    const Kern &d1y = K[0].y[1], &d1x = K[0].x[1];
    const double gain_y = std::sqrt(d1y.sd2 * d1x.sg2), gain_x = std::sqrt(d1y.sg2 * d1x.sd2);
    const double kgain = 0.5 * (gain_y + gain_x);

    /* one output row of the separable gradient of padded plane pl at scale index s: oa = gy, ob = gx (DN per half px) */
    auto grad_row = [&](int pl, int s, int i, int c0, int n, double *oa, double *ob) {
        const Kern &ky = K[pl].y[s], &kx = K[pl].x[s];
        const int r = ky.r, nt = ky.nt;
        const double *rows[MAX_TAPS];
        for (int k = 0; k < nt; k++) rows[k] = P[pl] + (size_t)(i - (k - r) + PAD) * Wp + (c0 - r + PAD);
        ops.vert2(rows, ky.d, ky.g, nt, n + 2 * r, V[0], V[1]);
        ops.horiz(V[0], kx.g, nt, n, oa);
        ops.horiz(V[1], kx.d, nt, n, ob);
    };
    auto smooth_row = [&](int pl, int i, int c0, int n, double *out) {
        const Kern &ky = K[pl].y[3], &kx = K[pl].x[3];
        const int r = ky.r, nt = ky.nt;
        const double *rows[MAX_TAPS];
        for (int k = 0; k < nt; k++) rows[k] = P[pl] + (size_t)(i - (k - r) + PAD) * Wp + (c0 - r + PAD);
        ops.vert1(rows, ky.g, nt, n + 2 * r, VS);
        ops.horiz(VS, kx.g, nt, n, out);
    };

    /* 1 mask: the codes of the zone and the counts per threshold */
    int64_t nal[7] = {0, 0, 0, 0, 0, 0, 0}, nop[7] = {0, 0, 0, 0, 0, 0, 0};
    const int c0 = ZONE_MARGIN;
    for (int zi = 0; zi < zh; zi++) {
        const int i = ZONE_MARGIN + zi;
        grad_row(0, 1, i, c0, zw, O[0], O[1]);
        grad_row(1, 1, i, c0, zw, O[2], O[3]);
        smooth_row(0, i, c0, zw, S1);
        smooth_row(1, i, c0, zw, S2);
        uint8_t *cr = code + (size_t)zi * zw;
        ops.classify(O[0], O[1], O[2], O[3], S1, S2, exclp ? exclp + (size_t)i * W1 + c0 : nullptr, zw, a, ob_var[1],
                     ob_var[2], kgain, cr);
        ops.count_codes(cr, zw, nal, nop);
    }
    int64_t zpx = (int64_t)zh * zw;
    if (exclp) {
        for (int zi = 0; zi < zh; zi++) {
            const uint8_t *e = exclp + (size_t)(ZONE_MARGIN + zi) * W1 + c0;
            for (int j = 0; j < zw; j++) zpx -= e[j];
        }
    }
    o.zone_px = (int)zpx;
    int lvl = 0; /* the chosen threshold index + 1 */
    for (int k = 1; k <= 6; k++) {
        if (nal[k] >= 1 && (double)nop[k] / (double)std::max<int64_t>(nal[k], 1) <= FDR_MAX) {
            lvl = k;
            break;
        }
    }
    o.state = SHARP_EDGE_NONE;
    o.core = 0;
    o.share = 0.0;
    if (lvl == 0) return;
    o.t = T_GRID[lvl - 1];
    o.core = (int)nal[lvl];
    o.share = (double)nal[lvl] / (double)std::max<int64_t>(zpx, 1);
    if (nal[lvl] < MIN_CORE) return;
    o.state = o.share > MAX_CORE_SHARE ? SHARP_EDGE_TEXTURE : SHARP_EDGE_EDGE;

    /* the band: the core dilated by BAND, inside the zone */
    {
        uint8_t *core = band; /* the core goes into the band buffer, then is replaced by its dilation */
        const uint8_t *cd = code;
        for (size_t i = 0; i < nzone; i++) core[i] = ((cd[i] & 48) == 16) & ((cd[i] & 15) >= lvl);
        if (tr) {
            tr->plane_h = H1;
            tr->plane_w = W1;
            for (int zi = 0; zi < zh; zi++)
                for (int j = 0; j < zw; j++)
                    if (core[(size_t)zi * zw + j]) {
                        tr->core.push_back(ZONE_MARGIN + zi);
                        tr->core.push_back(ZONE_MARGIN + j);
                    }
        }
        uint8_t *tmp = code; /* the codes are no longer needed */
        dilate(core, zh, zw, (double)BAND, tmp, cs);
        for (int zi = 0; zi < zh; zi++) {
            const uint8_t *e = exclp ? exclp + (size_t)(ZONE_MARGIN + zi) * W1 + c0 : nullptr;
            for (int j = 0; j < zw; j++)
                band[(size_t)zi * zw + j] = (uint8_t)(tmp[(size_t)zi * zw + j] && !(e && e[j]));
        }
    }

    /* 2 energy: the cross products at the three scales, summed over the band per block (the band rows only) */
    const int nbj = (W1 + BLOCK - 1) / BLOCK;
    std::vector<double> vals((size_t)3 * nbj * BLOCK * BLOCK);
    std::vector<int> cnt((size_t)nbj);
    std::vector<double> Bs;
    Bs.reserve(3 * 64);
    int nb = 0;
    for (int i0 = ZONE_MARGIN - ZONE_MARGIN % BLOCK; i0 < H1; i0 += BLOCK) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = std::max(i0, ZONE_MARGIN); i < std::min(i0 + BLOCK, H1 - ZONE_MARGIN); i++) {
            const uint8_t *br = band + (size_t)(i - ZONE_MARGIN) * zw;
            int lo = -1, hi = -1;
            for (int j = 0; j < zw; j++)
                if (br[j]) {
                    if (lo < 0) lo = j;
                    hi = j;
                }
            if (lo < 0) continue;
            const int cA = c0 + lo, n = hi - lo + 1;
            for (int s = 0; s < 3; s++) {
                grad_row(0, s, i, cA, n, O[0], O[1]);
                grad_row(1, s, i, cA, n, O[2], O[3]);
                ops.prod(O[0], O[2], O[1], O[3], n, PR[s]);
            }
            for (int j = 0; j < n; j++) {
                if (!br[lo + j]) continue;
                const int bj = (cA + j) / BLOCK;
                const int k = cnt[bj]++;
                for (int s = 0; s < 3; s++) vals[((size_t)s * nbj + bj) * BLOCK * BLOCK + k] = PR[s][j];
            }
        }
        for (int bj = 0; bj < nbj; bj++) {
            if (cnt[bj] == 0) continue;
            for (int s = 0; s < 3; s++) Bs.push_back(pairwise(&vals[((size_t)s * nbj + bj) * BLOCK * BLOCK], cnt[bj]));
            if (tr) {
                EdgeTraceBlock tb;
                tb.bi = i0 / BLOCK;
                tb.bj = bj;
                tb.band_px = cnt[bj];
                for (int s = 0; s < 3; s++) tb.E[s] = Bs[(size_t)nb * 3 + s];
                double yb, pb;
                tb.status = solve(tb.E, yb, pb) ? 0 : 1;
                tb.log2_s = tb.status ? std::numeric_limits<double>::quiet_NaN() : yb;
                tb.p = tb.status ? std::numeric_limits<double>::quiet_NaN() : pb;
                tr->blocks.push_back(tb);
            }
            nb++;
        }
    }
    o.blocks = nb;
    if (tr) {
        const int nbi = (H1 + BLOCK - 1) / BLOCK;
        std::vector<int32_t> bmap((size_t)nbi * nbj, -1);
        for (size_t k = 0; k < tr->blocks.size(); k++)
            bmap[(size_t)tr->blocks[k].bi * nbj + tr->blocks[k].bj] = (int32_t)k;
        for (size_t k = 0; k + 1 < tr->core.size(); k += 2)
            tr->core_block.push_back(bmap[(size_t)(tr->core[k] / BLOCK) * nbj + tr->core[k + 1] / BLOCK]);
    }
    if (nb < MIN_BLOCKS) {
        o.state = SHARP_EDGE_NONE;
        return;
    }

    /* 3 solve and 4 jackknife */
    double E[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < nb; k++)
        for (int s = 0; s < 3; s++) E[s] += Bs[(size_t)k * 3 + s];
    double y, p;
    if (!solve(E, y, p)) {
        o.state = SHARP_EDGE_LOWSNR;
        return;
    }
    std::vector<double> loo((size_t)nb);
    for (int k = 0; k < nb; k++) {
        const double Ek[3] = {E[0] - Bs[(size_t)k * 3], E[1] - Bs[(size_t)k * 3 + 1], E[2] - Bs[(size_t)k * 3 + 2]};
        double yk, pk;
        loo[k] = solve(Ek, yk, pk) ? yk : y;
    }
    double se = std::numeric_limits<double>::infinity();
    if (nb > 1) {
        const double mean = pairwise(loo.data(), nb) / (double)nb;
        for (int k = 0; k < nb; k++) loo[k] = (loo[k] - mean) * (loo[k] - mean);
        se = std::sqrt((double)(nb - 1) / (double)nb * pairwise(loo.data(), nb));
    }
    se = std::max(se, MIN_SE);
    const double xs = (y / (se * se) + MU0 / (TAU0 * TAU0)) / (1.0 / (se * se) + 1.0 / (TAU0 * TAU0));
    o.x_e = -xs;
    o.s_hat = std::pow(2.0, y);
    o.se = se;
    o.p = p;
}

} // namespace
} // namespace sharp

using namespace sharp;

ic_status sharp::edge_width_traced(const ic_image *win_img, int32_t cfa, const double black[4], const double ob_var[4],
                                   double a, double white, sharp_raw_edge_width *out, EdgeTrace *tr)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && win_img && cfa >= 0 && cfa <= 3 && finite4(black) && finite4(ob_var) && std::isfinite(a) &&
                        a > 0 && std::isfinite(white),
                    "invalid argument");
        auto wv = view_of<const uint16_t>(win_img, IC_CFA_RGGB);
        const auto t0 = std::chrono::steady_clock::now();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        sharp_raw_edge_width o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_RAWEDGE_VERSION;
        o.state = SHARP_EDGE_NONE;
        o.x_e = o.s_hat = o.se = o.p = o.t = nan;
        const int H1 = (wv.height & ~1) / 2 - 1, W1 = (wv.width & ~1) / 2 - 1;
        if (H1 < MIN_PLANE || W1 < MIN_PLANE) {
            *out = o;
            return to_status(SHARP_E_SMALL);
        }
        int pr[4], pc[4];
        plane_offsets(cfa, pr, pc);
        if (tr) {
            tr->pr1 = pr[1];
            tr->pc1 = pc[1];
        }
        try {
            edge_width(ops_for_isa(), wv.data, wv.stride, H1, W1, pr, pc, black, ob_var, a, white, o, tr);
        } catch (...) {
            t_edge_scratch.trim();
            throw;
        }
        t_edge_scratch.trim();
        o.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        *out = o;
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_raw_mosaic_edge_width(const ic_image *win_img, int32_t cfa, const double black[4],
                                                           const double ob_var[4], double a, double white,
                                                           sharp_raw_edge_width *out)
{ return sharp::edge_width_traced(win_img, cfa, black, ob_var, a, white, out, nullptr); }
