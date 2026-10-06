/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Point Runner (research prototype, see include/sharp/ptrack.h): the KLT tracks of a burst, the M2 and H3 carries
 * (on demand, memoised), the candidate refine, Leapfrog Steering and the bridge between its anchors. A port of
 * Magpie's numpy research code (analysis-scripts/track: point_eval.py m2_step / M3.step, point_eval3.py H3x,
 * bt_b_dino.py ncc_refine, bt_c_eval.py run_lf / bridge): the same steps in the same order, rounding as Python's
 * round() (half to even). The NCC numerators are exact integer sums (ptrack_ops.h) where numpy used an FFT or
 * float32 sums, so a map can differ from numpy's in its last bits. The backward check of the numpy M3 step, which no
 * result here uses, is not computed. */
#include "ptrack_internal.h"
#include "klt_internal.h"
#include <algorithm>
#include <cmath>
#include <cstring>

using ptrack::Carry;
using ptrack::Grey;
using ptrack::Tmpl;

namespace {

inline int rnd(double v) { return (int)std::nearbyint(v); } // Python round(): half to even (default FP mode)
inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* wid x hei window of a grey frame with its top-left at (cx, cy), the edge pixels repeated outside (numpy _crop) */
void crop16(const Grey &g, int W, int H, int cx, int cy, int wid, int hei, int16_t *dst, ptrdiff_t ds)
{
    const bool inside_x = cx >= 0 && cx + wid <= W;
    for (int r = 0; r < hei; r++) {
        const uint8_t *row = g.data + (ptrdiff_t)clampi(cy + r, 0, H - 1) * g.stride;
        int16_t *o = dst + (ptrdiff_t)r * ds;
        if (inside_x) {
            const uint8_t *s = row + cx;
            for (int x = 0; x < wid; x++) o[x] = s[x];
        } else {
            for (int x = 0; x < wid; x++) o[x] = row[clampi(cx + x, 0, W - 1)];
        }
    }
}

void make_tmpl(const Grey &g, int W, int H, int cx, int cy, int s, Tmpl &t)
{
    t.s = s;
    t.v.resize((size_t)s * s);
    crop16(g, W, H, cx, cy, s, s, t.v.data(), s);
    int64_t a = 0, b = 0;
    for (int16_t v : t.v) {
        a += v;
        b += (int64_t)v * v;
    }
    t.sum = (double)a;
    t.sumsq = (double)b;
    t.ok = true;
}

/* numpy _peak: the first maximum (row-major) of an m x m map, inside rows u0..u1 - 1, columns v0..v1 - 1, with a
 * parabola fit per axis over the full map's neighbours. -> row, column (fractional), score */
void peak(const double *m, int mm, int u0, int u1, int v0, int v1, double &row, double &col, double &sc)
{
    int bu = u0, bv = v0;
    double best = m[(size_t)u0 * mm + v0];
    for (int u = u0; u < u1; u++)
        for (int v = v0; v < v1; v++)
            if (m[(size_t)u * mm + v] > best) {
                best = m[(size_t)u * mm + v];
                bu = u;
                bv = v;
            }
    double du = 0, dv = 0;
    if (bu > 0 && bu < mm - 1) {
        const double a = m[(size_t)(bu - 1) * mm + bv], b = best, c = m[(size_t)(bu + 1) * mm + bv];
        const double t = a - 2 * b + c;
        if (t < -1e-9) du = std::min(std::max(0.5 * (a - c) / t, -0.5), 0.5);
    }
    if (bv > 0 && bv < mm - 1) {
        const double a = m[(size_t)bu * mm + bv - 1], b = best, c = m[(size_t)bu * mm + bv + 1];
        const double t = a - 2 * b + c;
        if (t < -1e-9) dv = std::min(std::max(0.5 * (a - c) / t, -0.5), 0.5);
    }
    row = bu + du;
    col = bv + dv;
    sc = best;
}

double median(std::vector<double> &v)
{
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

} // namespace

/* ---- KLT and the pan ------------------------------------------------------------------------------------ */

int sharp_ptrack::open_klt(const ic_image *const *g4)
{
    sharp_klt_params kp;
    sharp_klt_params_default(&kp);
    sharp_klt *k = nullptr;
    if (sharp_klt_open(g4w, g4h, &kp, &k) != IC_OK) return SHARP_E_ARG;
    std::unique_ptr<sharp_klt, void (*)(sharp_klt *)> hold(k, sharp_klt_close);
    k->pool = pool.get(); // the track loop on the runner's workers (same tracks as one thread)
    for (int f = 0; f < n; f++)
        if (sharp_klt_push(k, g4[f]) != IC_OK) return SHARP_E_ARG;
    ntracks = (int)k->tr.size();
    tf0.resize(ntracks);
    tlen.resize(ntracks);
    toff.resize((size_t)ntracks + 1);
    size_t tot = 0;
    for (int t = 0; t < ntracks; t++) {
        tf0[t] = k->tr[t].f0;
        tlen[t] = std::min((int)k->tr[t].x.size(), n - k->tr[t].f0);
        toff[t] = tot;
        tot += (size_t)tlen[t];
    }
    toff[ntracks] = tot;
    tx.resize(tot);
    ty.resize(tot);
    std::vector<int32_t> cnt((size_t)n + 1, 0);
    for (int t = 0; t < ntracks; t++) {
        const Track &tk = k->tr[t];
        for (int i = 0; i < tlen[t]; i++) {
            /* as point_eval.klt_run and Ctx: the float32 input px, then x full / 1/4 width in float64 */
            tx[toff[t] + i] = (double)k->to_in(tk.x[i]) * s4;
            ty[toff[t] + i] = (double)k->to_in(tk.y[i]) * s4;
            if (std::isfinite(tx[toff[t] + i]) && std::isfinite(ty[toff[t] + i])) cnt[tk.f0 + i + 1]++;
        }
    }
    foff.assign((size_t)n + 1, 0);
    for (int f = 0; f < n; f++) foff[f + 1] = foff[f] + cnt[f + 1];
    fid.resize((size_t)foff[n]);
    fx.resize((size_t)foff[n]);
    fy.resize((size_t)foff[n]);
    std::vector<int32_t> pos(foff.begin(), foff.end() - 1);
    for (int t = 0; t < ntracks; t++)
        for (int i = 0; i < tlen[t]; i++) {
            const double x = tx[toff[t] + i], y = ty[toff[t] + i];
            if (!std::isfinite(x) || !std::isfinite(y)) continue;
            const int q = pos[tf0[t] + i]++;
            fid[q] = t;
            fx[q] = x;
            fy[q] = y;
        }
    if (P.pan_src == SHARP_PTRACK_PAN_KLT) {
        pan.assign((size_t)n * 2, 0.0);
        A.assign((size_t)n * 6, 0.0);
        for (int s = 0; s + 1 < n; s++) {
            const sharp_klt_step &st = k->steps[s];
            pan[(size_t)(s + 1) * 2] = (double)st.bgx * s4;
            pan[(size_t)(s + 1) * 2 + 1] = (double)st.bgy * s4;
            double *a = &A[(size_t)s * 6];
            if (st.ok && st.ninl >= P.klt_min_inl) {
                a[0] = st.a[0];
                a[1] = st.a[1];
                a[2] = (double)st.a[2] * s4;
                a[3] = st.a[3];
                a[4] = st.a[4];
                a[5] = (double)st.a[5] * s4;
            } else {
                a[0] = a[4] = 1.0;
                a[2] = pan[(size_t)(s + 1) * 2];
                a[5] = pan[(size_t)(s + 1) * 2 + 1];
            }
        }
    }
    return SHARP_OK;
}

/* the point p of frame k carried by the background to frame k + dirn (point_eval3 Ctx3.step_pt) */
void sharp_ptrack::pan_step(int k, int dirn, const double *p, double *q) const
{
    if (!P.h3_affine) {
        const double *d = &pan[(size_t)(dirn > 0 ? k + 1 : k) * 2];
        q[0] = dirn > 0 ? p[0] + d[0] : p[0] + (-d[0]);
        q[1] = dirn > 0 ? p[1] + d[1] : p[1] + (-d[1]);
        return;
    }
    const double *M = dirn > 0 ? &A[(size_t)k * 6] : &Ai[(size_t)(k - 1) * 6];
    q[0] = (M[0] * p[0] + M[1] * p[1]) + M[2];
    q[1] = (M[3] * p[0] + M[4] * p[1]) + M[5];
}

/* the displacements (x and y, d[0 .. n) and d[n .. 2n)) of the KLT tracks alive in frames k and k1 within rad of
 * p at frame k (point_eval._near) -> n */
int sharp_ptrack::near(int k, int k1, double px, double py, double rad, std::vector<double> &d) const
{
    d.clear();
    std::vector<double> dy;
    const double r2 = rad * rad;
    for (int q = foff[k]; q < foff[k + 1]; q++) {
        const double x0 = fx[q], y0 = fy[q];
        if (!((x0 - px) * (x0 - px) + (y0 - py) * (y0 - py) <= r2)) continue;
        const int t = fid[q], i = k1 - tf0[t];
        if (i < 0 || i >= tlen[t]) continue;
        const double x1 = tx[toff[t] + i], y1 = ty[toff[t] + i];
        if (!std::isfinite(x1) || !std::isfinite(y1)) continue;
        d.push_back(x1 - x0);
        dy.push_back(y1 - y0);
    }
    const int n0 = (int)d.size();
    d.insert(d.end(), dy.begin(), dy.end());
    return n0;
}

/* M2 step (point_eval.m2_step): the median displacement of the near tracks, or the pan translation */
void sharp_ptrack::m2_step(int k, int dirn, const double *p, double *out, int *ntr) const
{
    std::vector<double> d;
    const int nn = near(k, k + dirn, p[0], p[1], P.klt_rad * W, d);
    if (ntr) *ntr = nn;
    if (nn < P.min_tracks) {
        const double *s = &pan[(size_t)(dirn > 0 ? k + 1 : k) * 2];
        out[0] = dirn > 0 ? p[0] + s[0] : p[0] + (-s[0]);
        out[1] = dirn > 0 ? p[1] + s[1] : p[1] + (-s[1]);
        return;
    }
    std::vector<double> a(d.begin(), d.begin() + nn), b(d.begin() + nn, d.end());
    out[0] = p[0] + median(a);
    out[1] = p[1] + median(b);
}

/* ---- NCC maps --------------------------------------------------------------------------------------------- */

/* the maps of the region in wk.reg (s + 2R square, row stride rstride, columns padded) against nt templates:
 * numpy _maps (out[i] m x m, m = 2R + 1; 0 where the window's spread is under 1 grey level) when nt > 0 and
 * T[0]->s == s; the window variance and sums are shared. */
void sharp_ptrack::maps(int s, int R, const Tmpl *const *T, int nt, double *const *out)
{
    const int L = s + 2 * R, m = 2 * R + 1, nx = (m + 7) / 8 * 8;
    const ptrdiff_t rs = nx + s + 8;
    const int L1 = L + 1;
    wk.ii.assign((size_t)L1 * L1, 0);
    wk.sq.assign((size_t)L1 * L1, 0);
    for (int y = 0; y < L; y++) {
        int64_t ra = 0, rb = 0;
        const int16_t *r = &wk.reg[(size_t)y * rs];
        for (int x = 0; x < L; x++) {
            ra += r[x];
            rb += (int64_t)r[x] * r[x];
            wk.ii[(size_t)(y + 1) * L1 + x + 1] = wk.ii[(size_t)y * L1 + x + 1] + ra;
            wk.sq[(size_t)(y + 1) * L1 + x + 1] = wk.sq[(size_t)y * L1 + x + 1] + rb;
        }
    }
    wk.raw.resize((size_t)nt * m * nx);
    const int nb = pool ? std::min(pool->threads(), m) : 1;
    auto band = [&](int b, int) {
        const int r0 = m * b / nb, r1 = m * (b + 1) / nb;
        for (int i = 0; i < nt; i++)
            ops->xcorr(&wk.reg[(size_t)r0 * rs], rs, T[i]->v.data(), s, r1 - r0, nx, &wk.raw[((size_t)i * m + r0) * nx],
                       nx);
    };
    if (nb > 1) pool->run(nb, band);
    else band(0, 0);
    const double n2 = (double)s * s;
    for (int i = 0; i < nt; i++) {
        const double mT = T[i]->sum / n2;
        const double tn = std::sqrt(std::max(T[i]->sumsq - T[i]->sum * T[i]->sum / n2, 0.0));
        double *o = out[i];
        for (int u = 0; u < m; u++)
            for (int v = 0; v < m; v++) {
                const int64_t *a = wk.ii.data(), *q = wk.sq.data();
                const size_t p00 = (size_t)u * L1 + v, p01 = p00 + s, p10 = p00 + (size_t)s * L1, p11 = p10 + s;
                const double S = (double)(a[p11] - a[p01] - a[p10] + a[p00]);
                const double Q = (double)(q[p11] - q[p01] - q[p10] + q[p00]);
                const double var = Q - S * S / n2;
                const double cross = (double)wk.raw[((size_t)i * m + u) * nx + v] - mT * S;
                double val = 0.0;
                if (var > n2 && tn > 1e-6) val = cross / (tn * std::sqrt(std::max(var, 1e-9)) + 1e-9);
                o[(size_t)u * m + v] = val;
            }
    }
}

/* ---- H3 step ---------------------------------------------------------------------------------------------- */

/* point_eval3 H3x.step (pe.M3.step with the h2_predict3 prediction; no backward check): p at frame k -> out at
 * frame k + dirn, full px */
void sharp_ptrack::h3_step(Carry &c, int k, int dirn, const double *p, double *out)
{
    const int k1 = k + dirn, s = P.patch, R = P.search, o = s / 2, m = 2 * R + 1;
    double q0[2], p1k[2];
    pan_step(k, dirn, p, q0);
    const double pan_[2] = {q0[0] - p[0], q0[1] - p[1]};
    int ntr = 0;
    m2_step(k, dirn, p, p1k, &ntr);
    const int nh = (int)c.hist.size() / 2;
    double prior[2] = {0, 0};
    if (nh > 0) {
        const int h0 = std::max(0, nh - P.hist_n), cnt = nh - h0;
        for (int i = h0; i < nh; i++) {
            prior[0] += c.hist[(size_t)i * 2];
            prior[1] += c.hist[(size_t)i * 2 + 1];
        }
        prior[0] /= cnt;
        prior[1] /= cnt;
    }
    double res[2];
    if (ntr >= P.min_tracks) {
        const double loc[2] = {(p1k[0] - p[0]) - pan_[0], (p1k[1] - p[1]) - pan_[1]};
        if (nh == 0) {
            res[0] = loc[0];
            res[1] = loc[1];
        } else {
            const double wl = ntr / (ntr + P.hist_w);
            res[0] = wl * loc[0] + (1.0 - wl) * prior[0];
            res[1] = wl * loc[1] + (1.0 - wl) * prior[1];
        }
    } else {
        res[0] = prior[0];
        res[1] = prior[1];
    }
    const double pred[2] = {((p[0] + pan_[0]) + res[0]) / s2, ((p[1] + pan_[1]) + res[1]) / s2};
    const double pc[2] = {p[0] / s2, p[1] / s2};
    const int cx = rnd(pc[0]), cy = rnd(pc[1]);
    make_tmpl(g2[k], g2w, g2h, cx - o, cy - o, s, wk.t);
    const int qx = rnd(pred[0]), qy = rnd(pred[1]);
    const int L = s + 2 * R, nx = (m + 7) / 8 * 8;
    const ptrdiff_t rs = nx + s + 8;
    wk.reg.assign((size_t)(L + 8) * rs, 0);
    crop16(g2[k1], g2w, g2h, qx - R - o, qy - R - o, L, L, wk.reg.data(), rs);
    wk.map0.resize((size_t)m * m);
    wk.map1.resize((size_t)m * m);
    const Tmpl *T[2] = {&wk.t, &c.seed};
    double *const outm[2] = {wk.map0.data(), wk.map1.data()};
    maps(s, R, T, 2, outm);
    double ry, rx, sc;
    peak(wk.map0.data(), m, 0, m, 0, m, ry, rx, sc);
    double pn[2] = {pc[0] + (((double)(qx - R) + rx) - cx), pc[1] + (((double)(qy - R) + ry) - cy)};
    const int sn = P.seed_near;
    double row, col, sc2;
    peak(wk.map1.data(), m, std::max(0, rnd(ry - sn)), std::min(m, rnd(ry + sn) + 1), std::max(0, rnd(rx - sn)),
         std::min(m, rnd(rx + sn) + 1), row, col, sc2);
    if (sc2 >= P.seed_min && sc2 >= sc - P.seed_gap) {
        pn[0] = ((double)(qx - R) + col) + c.fx;
        pn[1] = ((double)(qy - R) + row) + c.fy;
    }
    out[0] = pn[0] * s2;
    out[1] = pn[1] * s2;
    c.hist.push_back((out[0] - p[0]) - pan_[0]);
    c.hist.push_back((out[1] - p[1]) - pan_[1]);
}

/* ---- carries ---------------------------------------------------------------------------------------------- */

/* the point at index idx (frame j + dirn idx) of the carry of kind (0 H3, 1 M2) started at run frame j with p
 * (bt_c_eval Tgt.carry, memoised per start frame, p rounded to 0.01 px and direction; extended on demand) */
const double *sharp_ptrack::carry_at(int kind, int j, const double *p, int dirn, int idx)
{
    const auto key = std::make_tuple(kind, j, (long long)std::nearbyint(p[0] * 100.0),
                                     (long long)std::nearbyint(p[1] * 100.0), dirn);
    auto it = memo.find(key);
    if (it == memo.end()) {
        std::unique_ptr<Carry> c(new Carry());
        c->kind = kind;
        c->j0 = j;
        c->dirn = dirn;
        c->nmax = dirn > 0 ? in->m - 1 - j : j;
        c->xy = {p[0], p[1]};
        if (kind == 0) {
            const double pc[2] = {p[0] / s2, p[1] / s2};
            const int cx = rnd(pc[0]), cy = rnd(pc[1]);
            make_tmpl(g2[in->k0 + j], g2w, g2h, cx - P.patch / 2, cy - P.patch / 2, P.patch, c->seed);
            c->fx = pc[0] - cx;
            c->fy = pc[1] - cy;
        }
        tm.carries++;
        it = memo.emplace(key, std::move(c)).first;
    }
    Carry &c = *it->second;
    if (idx > c.nmax) idx = c.nmax;
    int have = (int)c.xy.size() / 2 - 1;
    if (have < idx) {
        const auto t0 = ptrack::Clock::now();
        c.xy.resize((size_t)(idx + 1) * 2);
        for (; have < idx; have++) {
            const int k = in->k0 + c.j0 + c.dirn * have;
            const double *pp = &c.xy[(size_t)have * 2];
            double *q = &c.xy[(size_t)(have + 1) * 2];
            if (c.kind == 0) {
                h3_step(c, k, c.dirn, pp, q);
                tm.h3_steps++;
            } else {
                m2_step(k, c.dirn, pp, q, nullptr);
                tm.m2_steps++;
            }
        }
        tm.carry += ptrack::ms_since(t0);
    }
    return &c.xy[(size_t)idx * 2];
}

/* ---- candidate refine ------------------------------------------------------------------------------------- */

/* bt_b_dino.ncc_refine of candidate ci of run frame j against the seed frame's template (memoised) */
void sharp_ptrack::refine(int j, int ci, double *out)
{
    const sharp_ptrack_cand &cd = in->cand[ci];
    out[0] = cd.x;
    out[1] = cd.y;
    if (cd.top || !rtmpl.ok || P.ncc_r <= 0) return;
    if (rdone[ci]) {
        out[0] = rxy[(size_t)ci * 2];
        out[1] = rxy[(size_t)ci * 2 + 1];
        return;
    }
    const auto t0 = ptrack::Clock::now();
    const int s = P.ncc_t, R = P.ncc_r, m = 2 * R + 1, L = s + 2 * R, nx = (m + 7) / 8 * 8;
    const int x0 = rnd(cd.x / s2) - s / 2 - R, y0 = rnd(cd.y / s2) - s / 2 - R;
    const double n2 = (double)s * s;
    const double tn = std::sqrt(std::max(rtmpl.sumsq - rtmpl.sum * rtmpl.sum / n2, 0.0));
    if (x0 >= 0 && y0 >= 0 && x0 + L <= g2w && y0 + L <= g2h && tn >= 1e-6) {
        const ptrdiff_t rs = nx + s + 8;
        wk.reg.assign((size_t)(L + 8) * rs, 0);
        crop16(g2[in->k0 + j], g2w, g2h, x0, y0, L, L, wk.reg.data(), rs);
        /* the raw sums through maps() (its NCC output is not this one's: no spread gate, another floor) */
        wk.map0.resize((size_t)m * m);
        const Tmpl *T[1] = {&rtmpl};
        double *const outm[1] = {wk.map0.data()};
        maps(s, R, T, 1, outm);
        const int L1 = L + 1;
        const double mT = rtmpl.sum / n2;
        std::vector<double> &mp = wk.map1;
        mp.resize((size_t)m * m);
        for (int u = 0; u < m; u++)
            for (int v = 0; v < m; v++) {
                const int64_t *a = wk.ii.data(), *q = wk.sq.data();
                const size_t p00 = (size_t)u * L1 + v, p01 = p00 + s, p10 = p00 + (size_t)s * L1, p11 = p10 + s;
                const double S = (double)(a[p11] - a[p01] - a[p10] + a[p00]);
                const double Q = (double)(q[p11] - q[p01] - q[p10] + q[p00]);
                const double num = (double)wk.raw[(size_t)u * nx + v] - mT * S;
                mp[(size_t)u * m + v] = num / (std::sqrt(std::max(Q - S * S / n2, 1e-6)) * tn);
            }
        int iy = 0, ix = 0;
        double best = mp[0];
        for (int u = 0; u < m; u++)
            for (int v = 0; v < m; v++)
                if (mp[(size_t)u * m + v] > best) {
                    best = mp[(size_t)u * m + v];
                    iy = u;
                    ix = v;
                }
        double y = iy, x = ix;
        if (ix > 0 && ix < m - 1) {
            const double l = mp[(size_t)iy * m + ix - 1], c = best, r = mp[(size_t)iy * m + ix + 1];
            const double d = l - 2 * c + r;
            if (d < 0) x += 0.5 * (l - r) / d;
        }
        if (iy > 0 && iy < m - 1) {
            const double l = mp[(size_t)(iy - 1) * m + ix], c = best, r = mp[(size_t)(iy + 1) * m + ix];
            const double d = l - 2 * c + r;
            if (d < 0) y += 0.5 * (l - r) / d;
        }
        out[0] = (x0 + x + s / 2.0) * s2;
        out[1] = (y0 + y + s / 2.0) * s2;
    }
    rxy[(size_t)ci * 2] = out[0];
    rxy[(size_t)ci * 2 + 1] = out[1];
    rdone[ci] = 1;
    tm.refines++;
    tm.refine += ptrack::ms_since(t0);
}

/* ---- Leapfrog Steering ------------------------------------------------------------------------------------ */

/* bt_c_eval Tgt.disagree: the median distance (% width) of the H3 carries forward from (a, pa) and backward from
 * (b, pb) over the middle third of the gap is above agree */
bool sharp_ptrack::disagree(int a, const double *pa, int b, const double *pb)
{
    if (b - a < 2) return false;
    const int lo = a + (b - a) / 3, hi = b - (b - a) / 3;
    std::vector<double> d, all;
    for (int j = a + 1; j < b; j++) {
        const double *f = carry_at(0, a, pa, 1, j - a);
        const double *g = carry_at(0, b, pb, -1, b - j);
        const double v = std::hypot(f[0] - g[0], f[1] - g[1]) / W * 100;
        all.push_back(v);
        if (lo <= j && j <= hi) d.push_back(v);
    }
    if (d.empty()) d.push_back(all[all.size() / 2]);
    return median(d) > P.agree;
}

int sharp_ptrack::run(const sharp_ptrack_input *I, double *out_xy, uint8_t *out_flags)
{
    const auto t_all = ptrack::Clock::now();
    in = I;
    memo.clear();
    const int m = I->m, k0 = I->k0;
    const double p0[2] = {I->x0, I->y0};
    std::vector<uint8_t> flags((size_t)m, 0);
    if (P.mode != SHARP_PTRACK_MODE_LF) {
        const int kind = P.mode == SHARP_PTRACK_MODE_H3 ? 0 : 1;
        carry_at(kind, 0, p0, 1, m - 1);
        const double *xy = memo.begin()->second->xy.data();
        std::memcpy(out_xy, xy, sizeof(double) * 2 * m);
        flags[0] = 1;
    } else {
        /* candidates: per frame by score, best first (stable) */
        const int nc = I->cand_off[m];
        corder.resize((size_t)nc);
        for (int i = 0; i < nc; i++) corder[i] = i;
        for (int j = 0; j < m; j++)
            std::stable_sort(corder.begin() + I->cand_off[j], corder.begin() + I->cand_off[j + 1],
                             [&](int x, int y) { return I->cand[x].score > I->cand[y].score; });
        rxy.assign((size_t)nc * 2, 0.0);
        rdone.assign((size_t)nc, 0);
        rtmpl.ok = false;
        {
            const int s = P.ncc_t, cx = rnd(p0[0] / s2) - s / 2, cy = rnd(p0[1] / s2) - s / 2;
            if (cx >= 0 && cy >= 0 && cx + s <= g2w && cy + s <= g2h) make_tmpl(g2[k0], g2w, g2h, cx, cy, s, rtmpl);
        }
        const auto t_lf = ptrack::Clock::now();
        const double c0 = tm.carry, r0 = tm.refine;
        struct Anchor {
            int j;
            double x, y;
            bool soft;
        };
        std::vector<Anchor> an;
        an.push_back({0, p0[0], p0[1], false});
        int a = 0;
        double pa[2] = {p0[0], p0[1]};
        std::vector<double> bsc((size_t)m);
        std::vector<int> bci((size_t)m, -1);
        const bool ch3 = P.prior == SHARP_PTRACK_PRIOR_CH3 && I->chain_box && I->chain_det;
        while (a < m - 1) {
            const int end = std::min(a + P.gap, m - 1);
            std::vector<int> js;
            for (int j = a + 1; j <= end; j++) {
                bci[j] = -1;
                if (I->src_coast && I->src_coast[j]) continue;
                for (int q = I->cand_off[j]; q < I->cand_off[j + 1]; q++) {
                    const int ci = corder[q];
                    const sharp_ptrack_cand &cd = I->cand[ci];
                    if (cd.score < P.tau) continue;
                    double sc;
                    if (P.prior == SHARP_PTRACK_PRIOR_NONE) {
                        sc = cd.score;
                    } else {
                        const double *Q = carry_at(0, a, pa, 1, j - a);
                        double qj[2] = {Q[0], Q[1]};
                        if (ch3 && I->chain_det[j]) {
                            const double *b = &I->chain_box[(size_t)j * 4];
                            const double t = P.chain_tol * std::max(b[2] - b[0], b[3] - b[1]);
                            qj[0] = std::min(std::max(qj[0], b[0] - t), b[2] + t);
                            qj[1] = std::min(std::max(qj[1], b[1] - t), b[3] + t);
                        }
                        const double *Q2 = carry_at(1, a, pa, 1, j - a);
                        Q = carry_at(0, a, pa, 1, j - a); // the memo may have moved (new entries do not move it)
                        double p[2];
                        refine(j, ci, p);
                        const double d = std::hypot(p[0] - qj[0], p[1] - qj[1]) / W * 100;
                        const double rho =
                            (P.rho0 + P.rho1 * (j - a)) + std::hypot(Q[0] - Q2[0], Q[1] - Q2[1]) / W * 100;
                        sc = cd.score - P.lam * std::max(0.0, d / rho - 1.0);
                    }
                    if (bci[j] < 0 || sc > bsc[j]) {
                        if (bci[j] < 0) js.push_back(j);
                        bsc[j] = sc;
                        bci[j] = ci;
                    }
                }
            }
            if (js.empty()) {
                const double *Q = carry_at(0, a, pa, 1, end - a);
                an.push_back({end, Q[0], Q[1], true});
                pa[0] = Q[0];
                pa[1] = Q[1];
                a = end;
                continue;
            }
            std::stable_sort(js.begin(), js.end(), [&](int x, int y) { return bsc[x] > bsc[y]; });
            int pj = -1;
            double pp[2] = {0, 0};
            for (int t = 0; t < (int)js.size() && t < P.tries; t++) {
                double p[2];
                refine(js[t], bci[js[t]], p);
                if (!disagree(a, pa, js[t], p)) {
                    pj = js[t];
                    pp[0] = p[0];
                    pp[1] = p[1];
                    break;
                }
            }
            if (pj < 0) {
                pj = js[0];
                refine(pj, bci[pj], pp);
            }
            an.push_back({pj, pp[0], pp[1], false});
            a = pj;
            pa[0] = pp[0];
            pa[1] = pp[1];
        }
        tm.steer += ptrack::ms_since(t_lf) - (tm.carry - c0) - (tm.refine - r0);
        tm.anchors = (int)an.size();
        /* bridge (bt_c_eval Tgt.bridge, fill 'c') */
        const auto t_br = ptrack::Clock::now();
        const double c1 = tm.carry;
        for (int j = 0; j < m * 2; j++) out_xy[j] = NAN;
        for (size_t i = 0; i < an.size(); i++) {
            const int aa = an[i].j;
            const double paa[2] = {an[i].x, an[i].y};
            out_xy[(size_t)aa * 2] = paa[0];
            out_xy[(size_t)aa * 2 + 1] = paa[1];
            flags[aa] |= an[i].soft ? 5 : 1;
            if (i + 1 < an.size()) {
                const int b = an[i + 1].j;
                const double pb[2] = {an[i + 1].x, an[i + 1].y};
                for (int j = aa + 1; j < b; j++) {
                    const double *f = carry_at(0, aa, paa, 1, j - aa);
                    const double *g = carry_at(0, b, pb, -1, b - j);
                    const double d = std::hypot(f[0] - g[0], f[1] - g[1]) / W * 100;
                    const double w = (double)(b - j) / (b - aa);
                    double bl[2] = {w * f[0] + (1 - w) * g[0], w * f[1] + (1 - w) * g[1]};
                    if (d > P.agree) {
                        flags[j] |= 2;
                        const bool coast = I->src_coast && I->src_coast[j];
                        if (!coast && I->src_xy) {
                            bl[0] = I->src_xy[(size_t)j * 2];
                            bl[1] = I->src_xy[(size_t)j * 2 + 1];
                        }
                    }
                    out_xy[(size_t)j * 2] = bl[0];
                    out_xy[(size_t)j * 2 + 1] = bl[1];
                }
            } else {
                for (int j = aa + 1; j < m; j++) {
                    const double *f = carry_at(0, aa, paa, 1, j - aa);
                    out_xy[(size_t)j * 2] = f[0];
                    out_xy[(size_t)j * 2 + 1] = f[1];
                }
            }
        }
        tm.bridge += ptrack::ms_since(t_br) - (tm.carry - c1);
    }
    if (out_flags) std::memcpy(out_flags, flags.data(), (size_t)m);
    memo.clear();
    in = nullptr;
    tm.total += ptrack::ms_since(t_all);
    return SHARP_OK;
}
