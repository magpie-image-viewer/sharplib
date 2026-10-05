/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Subject finder (sharp_subject_rgb): GrabCut-lite around the AF box.
 *
 * 1. The region is area-averaged to a low-res grid (long side ~Prm::grid px) and converted to CIE Lab.
 * 2. Background colour model: a GMM fitted to the region's border ring. Seeding: the pixels of the AF box
 *    core are split into a few colour clusters; the cluster with the best product of core share and
 *    unlikeness to the ring background is the seed colour, its pixels in the inner box are hard seeds.
 *    Ring pixels of the seed colour leave the background model (the subject may reach the border).
 *    The foreground GMM starts from the seed colour and the box pixels unlike the background.
 * 3. GrabCut rounds: unary costs from the two GMMs (plus a weak distance prior), 8-way contrast-sensitive
 *    pairwise costs (gamma exp(-beta |dz|^2) / dist, beta from the mean contrast), min-cut by
 *    Boykov-Kolmogorov max-flow (maxflow.h), then hard-EM refits of the GMMs from the labels.
 * 4. The foreground is reduced to the 8-connected parts holding the seeds and small enclosed holes are
 *    filled. Appendage cut: an opening with a radius of app x sqrt(mask area) splits the mask into thick
 *    parts and thin residue; the thick parts holding seeds stay, other thick parts stay when big and near
 *    them (a subject cut in pieces by grass blades), residue parts stay when short next to the subject
 *    and not reaching the region border (legs, bill, tail) and go otherwise (a perch, a branch, a post).
 *    objectness = separation of the two models along the cut x no leak (a mask that fills the
 *    region or runs along its border) x (1 - share of the ring that has the seed colour).
 * 5. Fallback when the box seed gives no clear object (objectness < fb_obj; the box on sky beside a
 *    flying bird, or next to the subject): the most salient blob near the box (pixels far above the
 *    ring median of -log p under the background model, weighted by closeness to the box) seeds a second
 *    GrabCut; the more object-like of the two wins.
 * 6. conf = objectness; below conf_min the result is "no subject" (conf 0, empty mask). Stuff rule, also
 *    conf 0: a mask that is a speck next to the AF box (area < stuff_abox x box area), or one whose colours
 *    separate weakly from the surroundings (sep < stuff_sep) while the foreground model also claims much of
 *    the region outside the mask (uniq > stuff_uniq x mask area): foliage, bark, grass, a fence.
 * 7. Back to the region grid: labels are copied, and the band of low-res cells around the boundary is
 *    cut again at the region grid (final GMMs as unaries, 8-way contrast pairwise terms, the fixed
 *    pixels outside the band as terminal costs), so the outline follows the region's own edges.
 *
 * Defocus Cue (proposed; sharp_subject_dfx_rgb): a Defocus Map (blur sigma per map cell, sharp_defocus_map_u8)
 * adds a histogram unary on the mean log sigma of each low-res cell, fitted like the texture term (the last
 * bin holds the unmeasured cells), and lowers the pairwise weight across defocus steps (x exp(-pw (d log
 * sigma)^2)). Unmeasured cells whose Lab L varies little around them (flat sky, plain walls) carry no defocus
 * evidence: they stay out of both histograms and get no defocus unary. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "subject_internal.h"
#include <algorithm>
#include <cfloat>
#include <memory>
#ifdef SHARP_SUBJ_TUNE
#include <cstdio>
#include <cstdlib>
#include <string>
#endif

namespace sharp {

#ifdef SHARP_SUBJ_TUNE
/* debug dump of a low-res map as PGM (value*scale+off clamped), SHARP_SUBJ_DUMP=dir */
void dump(const char *name, const float *v, int w, int h, float scale, float off)
{
    const char *d = std::getenv("SHARP_SUBJ_DUMP");
    if (!d) return;
    std::string p = std::string(d) + "/" + name + ".pgm";
    FILE *fp = std::fopen(p.c_str(), "wb");
    if (!fp) return;
    std::fprintf(fp, "P5 %d %d 255\n", w, h);
    for (int i = 0; i < w * h; i++) {
        float x = v[i] * scale + off;
        std::fputc((int)std::max(0.0f, std::min(255.0f, x)), fp);
    }
    std::fclose(fp);
}
#endif

/* ---- Gaussian mixture on 3-D colour ---- */

/* principal eigenvector of a symmetric 3x3 (power iteration) */
static void principal(const double *cv, double *v)
{
    v[0] = 1.0;
    v[1] = 0.7;
    v[2] = 0.4;
    for (int it = 0; it < 30; it++) {
        double x = cv[0] * v[0] + cv[1] * v[1] + cv[2] * v[2];
        double y = cv[1] * v[0] + cv[3] * v[1] + cv[4] * v[2];
        double z = cv[2] * v[0] + cv[4] * v[1] + cv[5] * v[2];
        double n = std::sqrt(x * x + y * y + z * z);
        if (n < 1e-12) break;
        v[0] = x / n;
        v[1] = y / n;
        v[2] = z / n;
    }
}

void set_comp(Comp &q, const Acc &a, double wsum, double var_min)
{
    double m[3], c[6];
    a.stats(m, c, var_min);
    double det =
        c[0] * (c[3] * c[5] - c[4] * c[4]) - c[1] * (c[1] * c[5] - c[4] * c[2]) + c[2] * (c[1] * c[4] - c[3] * c[2]);
    if (det < 1e-9) det = 1e-9;
    double id = 1.0 / det;
    q.ic[0] = (float)((c[3] * c[5] - c[4] * c[4]) * id);
    q.ic[1] = (float)((c[2] * c[4] - c[1] * c[5]) * id);
    q.ic[2] = (float)((c[1] * c[4] - c[2] * c[3]) * id);
    q.ic[3] = (float)((c[0] * c[5] - c[2] * c[2]) * id);
    q.ic[4] = (float)((c[1] * c[2] - c[0] * c[4]) * id);
    q.ic[5] = (float)((c[0] * c[3] - c[1] * c[1]) * id);
    for (int i = 0; i < 3; i++) q.m[i] = (float)m[i];
    q.w = a.w;
    double pw = a.w / (wsum > 0 ? wsum : 1.0);
    if (pw < 1e-6) pw = 1e-6;
    q.c = (float)(std::log(pw) - 0.5 * std::log(det) - 1.5 * std::log(2.0 * 3.14159265358979));
}

/* Orchard-Bouman style initial clustering: split the cluster with the largest weighted spread along its
 * principal axis until k clusters. lab: n x 3, wt: weights (<= 0 = unused), lbl: out cluster per sample
 * (-1 unused). Returns the number of clusters made. */
int split_clusters(const float *lab, const float *wt, int n, int k, int *lbl, double var_min)
{
    for (int i = 0; i < n; i++) lbl[i] = wt[i] > 0 ? 0 : -1;
    int nc = 1;
    while (nc < k) {
        Acc a[8];
        for (int c = 0; c < nc; c++) a[c].clear();
        for (int i = 0; i < n; i++)
            if (lbl[i] >= 0) a[lbl[i]].add(lab + 3 * i, wt[i]);
        int bc = -1;
        double be = 0.0, bv[3] = {0, 0, 0}, bm[3] = {0, 0, 0};
        for (int c = 0; c < nc; c++) {
            if (a[c].w <= 0) continue;
            double m[3], cv[6], v[3];
            a[c].stats(m, cv, 0.0);
            principal(cv, v);
            double lam = cv[0] * v[0] * v[0] + cv[3] * v[1] * v[1] + cv[5] * v[2] * v[2] +
                         2 * (cv[1] * v[0] * v[1] + cv[2] * v[0] * v[2] + cv[4] * v[1] * v[2]);
            double e = lam * a[c].w;
            if (lam > var_min && e > be) {
                be = e;
                bc = c;
                for (int t = 0; t < 3; t++) {
                    bv[t] = v[t];
                    bm[t] = m[t];
                }
            }
        }
        if (bc < 0) break;
        for (int i = 0; i < n; i++) {
            if (lbl[i] != bc) continue;
            const float *z = lab + 3 * i;
            double p = (z[0] - bm[0]) * bv[0] + (z[1] - bm[1]) * bv[1] + (z[2] - bm[2]) * bv[2];
            if (p > 0) lbl[i] = nc;
        }
        nc++;
    }
    return nc;
}

/* fit a GMM from samples with component labels */
static void fit_gmm(GMM &g, const float *lab, const float *wt, const int *lbl, int n, int k, double var_min)
{
    Acc a[8];
    for (int c = 0; c < k; c++) a[c].clear();
    double ws = 0.0;
    for (int i = 0; i < n; i++)
        if (lbl[i] >= 0 && wt[i] > 0) {
            a[lbl[i]].add(lab + 3 * i, wt[i]);
            ws += wt[i];
        }
    g.k = 0;
    for (int c = 0; c < k; c++) {
        if (a[c].w <= 0 || a[c].w < 1e-3 * ws) continue;
        set_comp(g.g[g.k++], a[c], ws, var_min);
    }
}

/* initial GMM from weighted samples: split clustering, then two hard-EM refinements */
void init_gmm(GMM &g, const float *lab, const float *wt, int n, int k, double var_min, std::vector<int> &lbl)
{
    lbl.assign(n, -1);
    int nc = split_clusters(lab, wt, n, k, lbl.data(), var_min);
    fit_gmm(g, lab, wt, lbl.data(), n, nc, var_min);
    for (int it = 0; it < 2 && g.k > 0; it++) {
        for (int i = 0; i < n; i++) lbl[i] = wt[i] > 0 ? g.best(lab + 3 * i) : -1;
        fit_gmm(g, lab, wt, lbl.data(), n, g.k, var_min);
    }
}
/* texture histogram (TBINS bins) -> log probabilities, smoothed */
static void tex_model(const std::vector<uint8_t> &tb, const float *wt, int n, float a, float *lp)
{
    double c[TBINS] = {0}, t = 0.0;
    for (int i = 0; i < n; i++)
        if (wt[i] > 0) {
            c[tb[i]] += wt[i];
            t += wt[i];
        }
    double s[TBINS];
    for (int b = 0; b < TBINS; b++) s[b] = 0.5 * c[b] + 0.25 * (c[b > 0 ? b - 1 : b] + c[b + 1 < TBINS ? b + 1 : b]);
    double pc = std::max(1e-3, a * t / TBINS), tot = t + pc * TBINS;
    for (int b = 0; b < TBINS; b++) lp[b] = (float)std::log((s[b] + pc) / tot);
}
const int DX[4] = {1, 0, 1, -1}, DY[4] = {0, 1, 1, 1};

/* chamfer 3-4 distance (x3 px) of each pixel with m[i] != 0 to the nearest pixel with m[i] == 0 (the image
 * outside counts as 0 when `edge0`); 0 on pixels with m[i] == 0 */
void chamfer(const uint8_t *m, int w, int h, bool edge0, std::vector<int> &d)
{
    const int BIG = 1 << 28, E = edge0 ? 0 : BIG;
    const size_t n = (size_t)w * h, W = (size_t)w;
    d.resize(n);
    for (size_t i = 0; i < n; i++) d[i] = m[i] ? BIG : 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * W + x;
            if (!d[i]) continue;
            int v = d[i];
            v = std::min(v, (x > 0 ? d[i - 1] : E) + 3);
            v = std::min(v, (y > 0 ? d[i - W] : E) + 3);
            v = std::min(v, (x > 0 && y > 0 ? d[i - W - 1] : E) + 4);
            v = std::min(v, (x < w - 1 && y > 0 ? d[i - W + 1] : E) + 4);
            d[i] = v;
        }
    for (int y = h - 1; y >= 0; y--)
        for (int x = w - 1; x >= 0; x--) {
            const size_t i = (size_t)y * W + x;
            if (!d[i]) continue;
            int v = d[i];
            v = std::min(v, (x < w - 1 ? d[i + 1] : E) + 3);
            v = std::min(v, (y < h - 1 ? d[i + W] : E) + 3);
            v = std::min(v, (x < w - 1 && y < h - 1 ? d[i + W + 1] : E) + 4);
            v = std::min(v, (x > 0 && y < h - 1 ? d[i + W - 1] : E) + 4);
            d[i] = v;
        }
}

/* 8-connected step distance from the pixels with src != 0 through the pixels with pass != 0 (-1 = unreached) */
void geo_steps(const std::vector<uint8_t> &src, const std::vector<uint8_t> &pass, int w, int h, std::vector<int> &gd)
{
    const size_t n = (size_t)w * h;
    gd.assign(n, -1);
    std::vector<size_t> cur, nxt;
    for (size_t i = 0; i < n; i++)
        if (src[i]) {
            gd[i] = 0;
            cur.push_back(i);
        }
    for (int step = 1; !cur.empty(); step++) {
        nxt.clear();
        for (size_t q : cur) {
            const int qx = (int)(q % (size_t)w), qy = (int)(q / (size_t)w);
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = qx + dx, yy = qy + dy;
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    const size_t r = (size_t)yy * w + xx;
                    if (pass[r] && gd[r] < 0) {
                        gd[r] = step;
                        nxt.push_back(r);
                    }
                }
        }
        cur.swap(nxt);
    }
}

/* GrabCut from hard seed pixels `hard` whose colour, weighted by `seedw` (> 0 on the seed colour's pixels),
 * is the seed colour; false when there are no seed pixels */
bool segment(const Ctx &C, const std::vector<uint8_t> &hard, const std::vector<float> &seedw,
             const std::vector<int> &seedl, Seg &S, Cut &cut)
{
    const Prm &P = *C.P;
    const int w = C.w, h = C.h, n = C.n;
    const float *lab = C.lab.data();
    int nh = 0;
    for (int i = 0; i < n; i++) nh += hard[i];
    if (nh == 0) return false;
    S.nh = nh;

    /* background model without the ring pixels of the seed colour (the subject may leave the region) */
    GMM s1;
    {
        Acc sa[8];
        int ns = 0;
        for (int i = 0; i < n; i++)
            if (seedw[i] > 0) ns = std::max(ns, std::min(7, seedl[i]) + 1);
        for (int c = 0; c < ns; c++) sa[c].clear();
        for (int i = 0; i < n; i++)
            if (seedw[i] > 0) sa[std::min(7, seedl[i])].add(lab + 3 * (size_t)i, seedw[i]);
        s1.k = 0;
        for (int c = 0; c < ns; c++)
            if (sa[c].w > 0) {
                set_comp(s1.g[s1.k], sa[c], sa[c].w, P.var_min);
                s1.g[s1.k++].c = 0.0f;
            }
        if (s1.k == 0) return false;
    }
    auto seed_m2 = [&](const float *z) {
        float b = -FLT_MAX;
        for (int j = 0; j < s1.k; j++) b = std::max(b, s1.lcomp(j, z));
        return -2.0f * b;
    };
    GMM bg = C.bg0, fg;
    std::vector<float> lbg = C.lbg0;
    std::vector<float> wt(n, 0.0f);
    std::vector<int> lbl;
    int nr = 0;
    for (int i = 0; i < n; i++) {
        if (C.ringw[i] <= 0) continue;
        float m2 = seed_m2(lab + 3 * (size_t)i);
        wt[i] = (P.ring_excl > 0 ? std::min(1.0f, m2 / P.ring_excl) : 1.0f) * C.ringw[i];
        nr += m2 > 9.0f;
    }
    S.ring_seed = 1.0f - (float)nr / C.nring;
    float ltf[TBINS], ltb[TBINS];
    const bool tex = P.tex_w > 0 && !C.tb.empty();
    if (tex) {
        tex_model(C.tb, wt.data(), n, P.tex_a, ltb);
        std::vector<float> sw2(n);
        for (int i = 0; i < n; i++) sw2[i] = hard[i] ? 1.0f : seedw[i];
        tex_model(C.tb, sw2.data(), n, P.tex_a, ltf);
    }
    float ldf[TBINS], ldb[TBINS];
    const bool dfx = P.dfx_w > 0 && !C.db.empty();
    auto noev = [&](int i) { return !C.dflat.empty() && C.dflat[i]; };
    if (dfx) {
        std::vector<float> w1(wt), sw2(n);
        for (int i = 0; i < n; i++) {
            if (noev(i)) w1[i] = 0.0f;
            sw2[i] = noev(i) ? 0.0f : (hard[i] ? 1.0f : seedw[i]);
        }
        tex_model(C.db, w1.data(), n, P.dfx_a, ldb);
        tex_model(C.db, sw2.data(), n, P.dfx_a, ldf);
    }
    if (P.ring_excl > 0) {
        int nk = 0;
        for (int i = 0; i < n; i++) nk += wt[i] > 0.5f;
        if (nk >= 16) {
            GMM b2;
            init_gmm(b2, lab, wt.data(), n, P.kbg, P.var_min, lbl);
            if (b2.k > 0) {
                bg = b2;
                for (int i = 0; i < n; i++) lbg[i] = bg.logp(lab + 3 * (size_t)i);
            }
        }
    }
    /* novelty under the first background model, relative to its ring median */
    std::vector<float> nov;
    if (P.nov_t > 0) {
        std::vector<float> v;
        for (int i = 0; i < n; i++)
            if (C.ringw[i] > 0) v.push_back(-lbg[i]);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        float med = v[v.size() / 2];
        nov.resize(n);
        for (int i = 0; i < n; i++) nov[i] = -lbg[i] - med - P.nov_t;
    }
#ifdef SHARP_SUBJ_TUNE
    {
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = -lbg[i] - C.ring_med;
        DUMP("novR", v.data(), w, h, 8.0f, 64.0f);
        for (int i = 0; i < n; i++) v[i] = -C.lbg0[i] - C.ring_med;
        DUMP("nov0", v.data(), w, h, 8.0f, 64.0f);
        for (int i = 0; i < n; i++) v[i] = hard[i] ? 255.f : (seedw[i] > 0 ? 128.f : 0.f);
        DUMP("seed", v.data(), w, h, 1.0f, 0.0f);
    }
#endif
    /* first foreground model: the seed cluster at full weight, other box pixels by how unlike the
     * background they are */
    for (int i = 0; i < n; i++) {
        float u = (-lbg[i] - C.ring_med) / 4.0f;
        wt[i] = hard[i] || seedw[i] > 0 ? 1.0f : (C.inbox[i] ? std::min(1.0f, std::max(0.0f, u)) : 0.0f);
    }
    init_gmm(fg, lab, wt.data(), n, P.kfg, P.var_min, lbl);
    if (fg.k == 0) return false;

    /* GrabCut rounds */
    const float SCALE = 64.0f;
    const MaxFlow::cap_t HARD = 1 << 24;
    std::vector<uint8_t> lab1(n, 0);
    std::vector<float> lfg(n);
    std::vector<int> lf(n), lb(n);
    for (int i = 0; i < n; i++) wt[i] = 1.0f;
    for (int it = 0; it < P.iters; it++) {
        for (int i = 0; i < n; i++) lfg[i] = fg.logp(lab + 3 * (size_t)i);
        if (it > 0)
            for (int i = 0; i < n; i++) lbg[i] = bg.logp(lab + 3 * (size_t)i);
        const bool fresh = !cut.g;
        if (fresh) {
            cut.g.reset(new MaxFlow(n, 4 * n));
            cut.net.assign(n, 0);
        }
        MaxFlow &g = *cut.g;
        /* terminal capacities: the change from the graph's current ones */
        auto set_t = [&](int i, MaxFlow::cap_t cs, MaxFlow::cap_t ck) {
            const MaxFlow::cap_t t = cs - ck, d = t - cut.net[i];
            if (d > 0) g.add_tweights(i, d, 0);
            else if (d < 0) g.add_tweights(i, 0, -d);
            cut.net[i] = t;
        };
        for (int i = 0; i < n; i++) {
            if (hard[i]) {
                set_t(i, HARD, 0);
                continue;
            }
            float dfg = -lfg[i] + C.prior[i], dbg = -lbg[i];
            if (tex) {
                dfg -= P.tex_w * ltf[C.tb[i]];
                dbg -= P.tex_w * ltb[C.tb[i]];
            }
            if (dfx && !noev(i)) {
                dfg -= P.dfx_w * ldf[C.db[i]];
                dbg -= P.dfx_w * ldb[C.db[i]];
            }
            if (!nov.empty() && nov[i] > 0) dfg = std::min(dfg, dbg - P.nov_g * nov[i] + C.prior[i]);
            float m = std::min(dfg, dbg);
            set_t(i, (MaxFlow::cap_t)std::lround(std::min(1e5f, dbg - m) * SCALE),
                  (MaxFlow::cap_t)std::lround(std::min(1e5f, dfg - m) * SCALE));
        }
        if (fresh)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    for (int d = 0; d < 4; d++) {
                        int xx = x + DX[d], yy = y + DY[d];
                        if (xx < 0 || xx >= w || yy >= h) continue;
                        size_t i = (size_t)y * w + x;
                        MaxFlow::cap_t c = (MaxFlow::cap_t)std::lround(C.pw[4 * i + d] * SCALE);
                        if (c > 0) g.add_edge((int)i, yy * w + xx, c, c);
                    }
        g.run();
        for (int i = 0; i < n; i++) lab1[i] = (uint8_t)g.is_source(i);
        if (it + 1 == P.iters) break; /* the features below use the models of the final cut */
        /* refit: each pixel to its model's best component */
        for (int i = 0; i < n; i++) {
            const float *z = lab + 3 * (size_t)i;
            lf[i] = lab1[i] ? fg.best(z) : -1;
            lb[i] = lab1[i] ? -1 : bg.best(z);
        }
        GMM nfg, nbg;
        fit_gmm(nfg, lab, wt.data(), lf.data(), n, fg.k, P.var_min);
        fit_gmm(nbg, lab, wt.data(), lb.data(), n, bg.k, P.var_min);
        if (nfg.k > 0) fg = nfg;
        if (nbg.k > 0) bg = nbg;
        if (tex) {
            std::vector<float> a1(n), a0(n);
            for (int i = 0; i < n; i++) {
                a1[i] = lab1[i];
                a0[i] = 1.0f - lab1[i];
            }
            tex_model(C.tb, a1.data(), n, P.tex_a, ltf);
            tex_model(C.tb, a0.data(), n, P.tex_a, ltb);
        }
        if (dfx) {
            std::vector<float> a1(n), a0(n);
            for (int i = 0; i < n; i++) {
                const float q = noev(i) ? 0.0f : 1.0f;
                a1[i] = q * lab1[i];
                a0[i] = q * (1.0f - lab1[i]);
            }
            tex_model(C.db, a1.data(), n, P.dfx_a, ldf);
            tex_model(C.db, a0.data(), n, P.dfx_a, ldb);
        }
    }

    /* connected parts holding the seeds (8-way), then small enclosed holes (4-way) */
    std::vector<int> stk;
    std::vector<uint8_t> &keep = S.keep;
    keep.assign(n, 0);
    for (int i = 0; i < n; i++)
        if (hard[i] && lab1[i] && !keep[i]) {
            keep[i] = 1;
            stk.push_back(i);
            while (!stk.empty()) {
                int p = stk.back();
                stk.pop_back();
                int px = p % w, py = p / w;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = px + dx, yy = py + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        int q = yy * w + xx;
                        if (lab1[q] && !keep[q]) {
                            keep[q] = 1;
                            stk.push_back(q);
                        }
                    }
            }
        }
    int area = 0;
    for (int i = 0; i < n; i++) area += keep[i];
    if (area == 0) return false;
    {
        std::vector<uint8_t> seen(n, 0);
        std::vector<int> members;
        const int NX[4] = {1, -1, 0, 0}, NY[4] = {0, 0, 1, -1};
        for (int s = 0; s < n; s++) {
            if (keep[s] || seen[s]) continue;
            members.clear();
            bool border = false;
            seen[s] = 1;
            stk.push_back(s);
            while (!stk.empty()) {
                int p = stk.back();
                stk.pop_back();
                members.push_back(p);
                int px = p % w, py = p / w;
                if (px == 0 || py == 0 || px == w - 1 || py == h - 1) border = true;
                for (int d = 0; d < 4; d++) {
                    int xx = px + NX[d], yy = py + NY[d];
                    if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                    int q = yy * w + xx;
                    if (!keep[q] && !seen[q]) {
                        seen[q] = 1;
                        stk.push_back(q);
                    }
                }
            }
            if (!border && (float)members.size() < P.hole * area)
                for (int p : members) keep[p] = 1;
        }
    }
    /* appendage cut: an opening with a radius relative to the mask size splits the mask into thick parts and
     * thin residue. Thick parts stay when they hold seeds or are big next to the seeded part (a subject cut in
     * pieces by grass blades); residue parts stay when they are short next to the subject size (legs, bill,
     * tail tip) and go when long (a perch, a branch, a post). A mask that is thin everywhere vanishes. */
    if (P.app > 0) {
        int a0 = 0;
        for (int i = 0; i < n; i++) a0 += keep[i];
        const float r3 = 3.0f * std::max(P.app_min, P.app * std::sqrt((float)a0));
        std::vector<int> d;
        chamfer(keep.data(), w, h, false, d);
        std::vector<uint8_t> ner(n), op(n, 0);
        int ne = 0;
        for (int i = 0; i < n; i++) {
            ner[i] = !(d[i] > r3);
            ne += !ner[i];
        }
        if (ne > 0) {
            chamfer(ner.data(), w, h, false, d); /* distance to the eroded set */
            for (int i = 0; i < n; i++) op[i] = keep[i] && d[i] <= r3 + 1.5f;
        }
        /* label the thick parts */
        std::vector<int> lab(n, -1), stk;
        std::vector<int> la; /* area per label */
        std::vector<uint8_t> lseed; /* holds a seed */
        for (int i = 0; i < n; i++)
            if (op[i] && lab[i] < 0) {
                int L = (int)la.size();
                la.push_back(0);
                lseed.push_back(0);
                lab[i] = L;
                stk.push_back(i);
                while (!stk.empty()) {
                    int q = stk.back();
                    stk.pop_back();
                    la[L]++;
                    if (hard[q]) lseed[L] = 1;
                    int qx = q % w, qy = q / w;
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = qx + dx, yy = qy + dy;
                            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                            int r = yy * w + xx;
                            if (op[r] && lab[r] < 0) {
                                lab[r] = L;
                                stk.push_back(r);
                            }
                        }
                }
            }
        int as = 0;
        for (size_t L = 0; L < la.size(); L++)
            if (lseed[L]) as += la[L];
        std::vector<uint8_t> nk(n, 0);
        if (as > 0) {
            /* seeded thick parts, then unseeded thick parts that are big and close (through the mask) to them */
            for (int i = 0; i < n; i++)
                if (lab[i] >= 0 && lseed[lab[i]]) nk[i] = 1;
            std::vector<int> gd;
            geo_steps(nk, keep, w, h, gd);
            const int glim = std::max(1, (int)std::lround(P.app_gap * std::sqrt((float)as)));
            std::vector<int> lmin(la.size(), 1 << 30);
            for (int i = 0; i < n; i++)
                if (lab[i] >= 0 && gd[i] >= 0) lmin[lab[i]] = std::min(lmin[lab[i]], gd[i]);
            for (int i = 0; i < n; i++)
                if (lab[i] >= 0 && !lseed[lab[i]] && la[lab[i]] >= P.app_big * as && lmin[lab[i]] <= glim) nk[i] = 1;
            /* residue: geodesic (8-connected steps) distance from the kept thick parts through the removed
             * pixels; a residue part is re-added when its farthest pixel is within app_len sqrt(area) and,
             * with app_bord, it does not reach the region border (perches and branches run out of it) */
            int ak = 0;
            for (int i = 0; i < n; i++) ak += nk[i];
            const int lim = std::max(1, (int)std::lround(P.app_len * std::sqrt((float)ak)));
            std::vector<uint8_t> res(n);
            for (int i = 0; i < n; i++) res[i] = keep[i] && !nk[i];
            geo_steps(nk, res, w, h, gd);
            /* residue parts: components of keep & !nk reached from the kept parts */
            std::vector<uint8_t> seen(n, 0);
            std::vector<int> mem;
            for (int i = 0; i < n; i++)
                if (keep[i] && !nk[i] && gd[i] > 0 && !seen[i]) {
                    mem.clear();
                    seen[i] = 1;
                    stk.push_back(i);
                    int mx = 0;
                    bool bord = false;
                    while (!stk.empty()) {
                        int q = stk.back();
                        stk.pop_back();
                        mem.push_back(q);
                        mx = std::max(mx, gd[q]);
                        int qx = q % w, qy = q / w;
                        if (qx == 0 || qy == 0 || qx == w - 1 || qy == h - 1) bord = true;
                        for (int dy = -1; dy <= 1; dy++)
                            for (int dx = -1; dx <= 1; dx++) {
                                int xx = qx + dx, yy = qy + dy;
                                if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                                int r = yy * w + xx;
                                if (keep[r] && !nk[r] && gd[r] > 0 && !seen[r]) {
                                    seen[r] = 1;
                                    stk.push_back(r);
                                }
                            }
                    }
                    if (mx <= lim && !(bord && P.app_bord))
                        for (int q : mem) nk[q] = 2;
                }
            for (int i = 0; i < n; i++) nk[i] = nk[i] ? 1 : 0;
        }
        keep.swap(nk);
        int a1 = 0;
        for (int i = 0; i < n; i++) a1 += keep[i];
        S.adrop = a0 ? 1.0f - (float)a1 / a0 : 0.0f;
        if (a1 == 0) return false;
    }

#ifdef SHARP_SUBJ_TUNE
    {
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = keep[i] ? 255.f : (lab1[i] ? 100.f : 0.f);
        DUMP("keep", v.data(), w, h, 1.0f, 0.0f);
    }
#endif
    /* features: separation of the final colour models near the cut, leaks */
    area = 0;
    int bord = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            area += keep[i];
            if ((x == 0 || y == 0 || x == w - 1 || y == h - 1) && keep[i]) bord++;
        }
    S.area = area;
    /* pixels within 3 px of the cut: separable 7x7 box count of mask pixels, neither 0 nor 49 */
    std::vector<uint8_t> rs(n);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int s = 0, c = 0;
            for (int dx = -3; dx <= 3; dx++) {
                int xx = x + dx;
                if (xx < 0 || xx >= w) continue;
                s += keep[(size_t)y * w + xx];
                c++;
            }
            rs[(size_t)y * w + x] = (uint8_t)(s == 0 ? 0 : (s == c ? 2 : 1));
        }
    double sep = 0.0;
    int nsep = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            bool any0 = false, any1 = false;
            for (int dy = -3; dy <= 3; dy++) {
                int yy = y + dy;
                if (yy < 0 || yy >= h) continue;
                uint8_t v = rs[(size_t)yy * w + x];
                if (v != 2) any0 = true;
                if (v != 0) any1 = true;
            }
            if (!(any0 && any1)) continue;
            size_t i = (size_t)y * w + x;
            const float *z = lab + 3 * i;
            float r = fg.logp(z) - bg.logp(z);
            if (!keep[i]) r = -r;
            sep += std::max(-5.0f, std::min(5.0f, r));
            nsep++;
        }
    S.sep = nsep ? (float)(sep / nsep) : 0.0f;
    S.fill = (float)area / n;
    S.fbord = (float)bord / (2 * (w + h) - 4);
    float c_sep = std::min(1.0f, std::max(0.0f, S.sep / 3.0f));
    float c_leak = std::min(1.0f, std::max(0.0f, (0.85f - S.fill) / 0.35f)) *
                   std::min(1.0f, std::max(0.0f, (0.6f - S.fbord) / 0.4f));
    S.obj = c_sep * c_leak * (1.0f - S.ring_seed);
    S.fg = fg;
    S.bg = bg;
    return true;
}

/* shape and context features of a segmentation: compactness 4 pi A / P^2, thickness (mean chamfer distance to
 * the outside over sqrt(area)), uniqueness (pixels outside the mask that the foreground model explains better than
 * the background model, over the mask area), ring pixels the foreground model explains better, texture step
 * (mean texture bin inside minus outside the mask, in bins), share of the box on the mask, mask area over box area */
void shape_feats(const Ctx &C, Seg &S)
{
    const int w = C.w, h = C.h, n = C.n;
    const std::vector<uint8_t> &k = S.keep;
    int per = 0, area = 0, nbox = 0, cbox = 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            nbox += C.inbox[i];
            if (!k[i]) continue;
            area++;
            cbox += C.inbox[i];
            per +=
                (x == 0 || !k[i - 1]) + (x == w - 1 || !k[i + 1]) + (y == 0 || !k[i - w]) + (y == h - 1 || !k[i + w]);
        }
    if (area == 0) return;
    S.compact = (float)(4.0 * 3.14159265 * area / ((double)per * per));
    std::vector<int> d;
    chamfer(k.data(), w, h, true, d);
    double ds = 0.0;
    for (int i = 0; i < n; i++) ds += d[i] / 3.0;
    S.thick = (float)(ds / area / std::sqrt((double)area));
    int u = 0, rf = 0, nr = 0;
    double ti = 0.0, to = 0.0;
    for (int i = 0; i < n; i++) {
        const float *z = &C.lab[3 * (size_t)i];
        bool f = S.fg.logp(z) > S.bg.logp(z);
        if (!k[i] && f) u++;
        if (C.ringw[i] > 0) {
            nr++;
            rf += f;
        }
        if (!C.tb.empty()) (k[i] ? ti : to) += C.tb[i];
    }
    S.uniq = (float)u / area;
    S.ringfg = nr ? (float)rf / nr : 0.0f;
    S.texd = C.tb.empty() || area == n ? 0.0f : (float)(ti / area - to / (n - area));
    S.cov = nbox ? (float)cbox / nbox : 0.0f;
    S.abox = nbox ? (float)area / nbox : 0.0f;
}

} // namespace sharp
