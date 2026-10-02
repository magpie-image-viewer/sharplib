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
#include "internal.h"
#include "maxflow.h"
#include <algorithm>
#include <cfloat>
#include <memory>
#ifdef SHARP_SUBJ_TUNE
#include <cstdio>
#include <cstdlib>
#include <string>
#endif

namespace {

using sharp::MaxFlow;

struct Prm {
    int grid = 160;            /* low-res long side (px) */
    int kfg = 5, kbg = 6;      /* GMM components */
    int iters = 3;             /* GrabCut rounds */
    float gamma = 20.0f;       /* pairwise weight */
    float ring = 0.08f;        /* border ring width (share of the short side) for the first background model */
    float core = 0.6f;         /* box core (share of the box side) whose colour clusters are the seed candidates */
    float seed_core = 0.5f;    /* hard seeds: inner share of the box side */
    int kseed = 3;             /* colour clusters of the box core */
    float prior = 1.0f;        /* foreground cost at the region's far corner (nats) */
    float prior_r0 = 1.0f;     /* no prior within this many box half-diagonals of the box centre */
    float var_min = 4.0f;      /* covariance floor (Lab units^2) */
    float hole = 0.15f;        /* fill holes smaller than this share of the mask */
    float lscale = 1.0f;       /* weight of L against a, b */
    float conf_min = 0.15f;    /* below this conf the result is "no subject" (conf 0) */
    float ring_excl = 9.0f;    /* ring pixels within this squared Mahalanobis distance of the seed colour leave the
                                  background model (0 = off) */
    float gamma_r = 20.0f;     /* pairwise weight of the region-grid cut */
    float uw_r = 1.0f;         /* unary weight of the region-grid cut */
    int fb = 1;                /* 1: salient-blob fallback when the box seed gives no clear object */
    float fb_obj = 0.5f;       /* the fallback runs when the box seed's objectness is below this */
    float fb_zone = 3.0f;      /* fallback search zone: box half-sizes around the box centre */
    float fb_sal = 12.0f; /* salient pixel: -log p under the ring background above the ring median by this (nats) */
    float nov_t = 0.0f; /* novel colour: -log p under the first background model above its ring median by more
                                  than this (nats) caps the foreground cost (multi-coloured subjects; 0 = off) */
    float nov_g = 0.5f; /* foreground cost below the background cost per nat of novelty above nov_t */
    float tex_w = 0.0f; /* weight of the texture term (log |Laplacian| histograms of the two sides; 0 = off) */
    float tex_a = 1.0f;
    float dfx_w = 0.0f; /* weight of the defocus term (log sigma histograms of the two sides; 0 = off) */
    float dfx_a = 1.0f;
    float dfx_pw = 0.0f; /* pairwise weight x exp(-dfx_pw (d log sigma)^2) between measured cells (0 = off) */
    float app = 0.15f; /* appendage cut: opening radius, share of sqrt(mask area) (0 = off) */
    float app_min = 1.0f; /* smallest opening radius (low-res px) */
    float app_big = 0.25f; /* unseeded thick parts stay when at least this share of the seeded parts' area ... */
    float app_gap = 0.3f; /* ... and within app_gap sqrt(seeded area) steps of them through the mask */
    float app_len = 1.2f; /* thin residue parts stay when their geodesic length <= app_len sqrt(kept area) ... */
    int app_bord = 1; /* ... and (with 1 here) they do not reach the region border */
    float stuff_abox = 0.12f; /* stuff rule: mask area / AF box area below this gives conf 0 (0 = off) ... */
    float stuff_sep = 2.0f; /* ... as does colour separation below stuff_sep with uniqueness above stuff_uniq */
    float stuff_uniq = 2.0f;
    float bs_disc = 0.0f; /* seed score x (1 - bs_disc min(1, border share / bs_sat)) (crawl's discount; 0 = off) */
    float bs_sat = 0.4f;
    float join_u = 0.0f; /* other box-core clusters join the seeds when their mean unlikeness to the ring
                                  background is at least this (nats; 0 = off) ... */
    float join_bs = 0.15f; /* ... their border share at most this ... */
    float join_w = 0.1f; /* ... and their core share at least this */
    /* seeded calls (sharp_subject_rgb_seeded with a seed mask) */
    float sd_core = 0.4f; /* seed core: seed cells at least this share of the seed's largest inner distance deep */
    float sd_dil = 0.15f; /* background model: cells farther than sd_dil sqrt(seed cells) (at least 2) from the seed;
                                  less (down to 0) when that leaves fewer than RING_MIN cells */
    float sd_join_u = 2.0f; /* join rule of the seeded call (join_u; join_bs and join_w as above) */
    float sd_occ = 0.5f; /* occluder colour: a core cluster whose seed cells are at least this share connected,
                                  through cells of its colour, to cells outside the dilated seed (a branch across the
                                  subject runs on out of it) is no seed colour; those cells join the background */
    float sd_cwp = 2.0f; /* seed core weight: (inner distance / largest inner distance)^sd_cwp (0 = flat) */
    float sd_thin = 0.35f; /* occluder colour (sd_occ): only crossing parts at most this share of the seed's inner
                                  radius thick count */
    float sd_fbcov = 2.0f; /* seeded fallback: objectness x min(1, sd_fbcov x covered share of the seed core weight) */
    float sd_near = 0.08f; /* hybrid mask: finder pixels outside the seed are added within this share of the seed
                                  box's long side (at least 2 px) of the seed */
    /* hybrid calls (sharp_subject_rgb_hybrid: the seed plus the AF-box finder's "camera" mask) */
    float hx_in = 0.5f; /* the camera rule applies when at least this share of the camera mask's cells lie in
                                  the seed ... */
    float hx_cov = 0.3f; /* ... and the camera mask covers at least this share of the seed core's weight */
    float hx_thin = 0.15f; /* it removes the parts of (seed AND finder mask) outside the camera mask whose
                                  largest inner distance is at most this share of (seed AND finder mask)'s */
};
enum { TBINS = 16 };

#ifdef SHARP_SUBJ_TUNE
/* tuning hook: SHARP_SUBJ="name=value,..." overrides Prm fields */
static void tune(Prm &P)
{
    const char *s = std::getenv("SHARP_SUBJ");
    if (!s) return;
    struct Item {
        const char *k;
        float *f;
        int *i;
    };
    const Item T[] = {
#define F(x) {#x, &P.x, nullptr}
#define I(x) {#x, nullptr, &P.x}
        I(grid),       I(kfg),       I(kbg),        I(iters),   F(gamma),   F(ring),    F(core),     F(seed_core),
        I(kseed),      F(prior),     F(prior_r0),   F(var_min), F(hole),    F(lscale),  F(conf_min), F(ring_excl),
        F(gamma_r),    F(uw_r),      I(fb),         F(fb_obj),  F(fb_zone), F(fb_sal),  F(nov_t),    F(nov_g),
        F(tex_w),      F(tex_a),     F(app),        F(app_min), F(app_big), F(app_len), F(app_gap),  I(app_bord),
        F(stuff_abox), F(stuff_sep), F(stuff_uniq), F(bs_disc), F(bs_sat),  F(join_u),  F(join_bs),  F(join_w),
        F(sd_core),    F(sd_dil),    F(sd_join_u),  F(sd_near), F(sd_occ),  F(sd_thin), F(sd_cwp),   F(sd_fbcov),
        F(hx_in),      F(hx_cov),    F(hx_thin),
#undef F
#undef I
    };
    while (*s) {
        const char *e = std::strchr(s, '=');
        if (!e) break;
        std::string k(s, e - s);
        char *end = nullptr;
        double v = std::strtod(e + 1, &end);
        for (const Item &t : T)
            if (k == t.k) {
                if (t.f) *t.f = (float)v;
                else *t.i = (int)v;
            }
        s = end;
        while (*s == ',' || *s == ' ') s++;
    }
}
/* debug dump of a low-res map as PGM (value*scale+off clamped), SHARP_SUBJ_DUMP=dir */
static void dump(const char *name, const float *v, int w, int h, float scale, float off)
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
#define DUMP(name, v, w, h, sc, off) dump(name, v, w, h, sc, off)
#else
#define DUMP(name, v, w, h, sc, off) ((void)0)
#endif

static inline float srgb_lin(float v)
{
    v *= 1.0f / 255.0f;
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}
static inline float lab_f(float t) { return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f; }
/* linear RGB -> Lab (D65) */
static inline void lin_lab(float r, float g, float b, float lscale, float *o)
{
    float x = (0.4124f * r + 0.3576f * g + 0.1805f * b) / 0.95047f;
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    float z = (0.0193f * r + 0.1192f * g + 0.9505f * b) / 1.08883f;
    float fx = lab_f(x), fy = lab_f(y), fz = lab_f(z);
    o[0] = (116.0f * fy - 16.0f) * lscale;
    o[1] = 500.0f * (fx - fy);
    o[2] = 200.0f * (fy - fz);
}

/* ---- Gaussian mixture on 3-D colour ---- */
struct Comp {
    float m[3];
    float ic[6]; /* inverse covariance: xx xy xz yy yz zz */
    float c; /* log(weight) - 0.5 log det - 1.5 log(2 pi) */
    double w;
};
struct GMM {
    int k = 0;
    Comp g[8];
    inline float lcomp(int j, const float *z) const
    {
        const Comp &q = g[j];
        float dx = z[0] - q.m[0], dy = z[1] - q.m[1], dz = z[2] - q.m[2];
        float d = q.ic[0] * dx * dx + q.ic[3] * dy * dy + q.ic[5] * dz * dz +
                  2.0f * (q.ic[1] * dx * dy + q.ic[2] * dx * dz + q.ic[4] * dy * dz);
        return q.c - 0.5f * d;
    }
    inline float logp(const float *z) const
    {
        float l[8], mx = -FLT_MAX;
        for (int j = 0; j < k; j++) {
            l[j] = lcomp(j, z);
            if (l[j] > mx) mx = l[j];
        }
        float s = 0.0f;
        for (int j = 0; j < k; j++) s += std::exp(l[j] - mx);
        return mx + std::log(s);
    }
    inline int best(const float *z) const
    {
        int b = 0;
        float bl = -FLT_MAX;
        for (int j = 0; j < k; j++) {
            float l = lcomp(j, z);
            if (l > bl) {
                bl = l;
                b = j;
            }
        }
        return b;
    }
};

/* one segmentation from one seed candidate */
struct Seg {
    std::vector<uint8_t> keep;
    int area = 0, nh = 0;
    float ring_seed = 0, fill = 0, fbord = 0, sep = 0, obj = 0;
    GMM fg, bg; /* colour models of the final cut */
    /* shape / context features (shape_feats) */
    float compact = 0, thick = 0, uniq = 0, ringfg = 0, texd = 0, cov = 0, abox = 0, adrop = 0;
};

struct Acc {
    double w, s[3], ss[6];
    void clear() { std::memset(this, 0, sizeof(*this)); }
    void add(const float *z, double wt)
    {
        w += wt;
        for (int c = 0; c < 3; c++) s[c] += wt * z[c];
        ss[0] += wt * z[0] * z[0];
        ss[1] += wt * z[0] * z[1];
        ss[2] += wt * z[0] * z[2];
        ss[3] += wt * z[1] * z[1];
        ss[4] += wt * z[1] * z[2];
        ss[5] += wt * z[2] * z[2];
    }
    void stats(double *m, double *cv, double var_min) const
    {
        double iw = w > 0 ? 1.0 / w : 0.0;
        for (int c = 0; c < 3; c++) m[c] = s[c] * iw;
        cv[0] = ss[0] * iw - m[0] * m[0];
        cv[1] = ss[1] * iw - m[0] * m[1];
        cv[2] = ss[2] * iw - m[0] * m[2];
        cv[3] = ss[3] * iw - m[1] * m[1];
        cv[4] = ss[4] * iw - m[1] * m[2];
        cv[5] = ss[5] * iw - m[2] * m[2];
        cv[0] += var_min;
        cv[3] += var_min;
        cv[5] += var_min;
    }
};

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

static void set_comp(Comp &q, const Acc &a, double wsum, double var_min)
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
static int split_clusters(const float *lab, const float *wt, int n, int k, int *lbl, double var_min)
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
static void init_gmm(GMM &g, const float *lab, const float *wt, int n, int k, double var_min, std::vector<int> &lbl)
{
    lbl.assign(n, -1);
    int nc = split_clusters(lab, wt, n, k, lbl.data(), var_min);
    fit_gmm(g, lab, wt, lbl.data(), n, nc, var_min);
    for (int it = 0; it < 2 && g.k > 0; it++) {
        for (int i = 0; i < n; i++) lbl[i] = wt[i] > 0 ? g.best(lab + 3 * i) : -1;
        fit_gmm(g, lab, wt, lbl.data(), n, g.k, var_min);
    }
}

/* Defocus Cue input of one call: map cell (x, y) has its centre at image px (ox + (x + 0.5) sxn / sxd,
 * oy + (y + 0.5) syn / syd); cells whose centre falls outside the image are ignored */
struct DfxIn {
    const float *map = nullptr;
    int dw = 0, dh = 0;
    double ox = 0, oy = 0, sxn = 1, sxd = 1, syn = 1, syd = 1;
    float w = 0, a = 1, pw = 0, lo = 0.7f, hi = 25.0f, flat = 0;
};

/* shared state of one call on the low-res grid */
struct Ctx {
    const Prm *P = nullptr;
    int w = 0, h = 0, n = 0, nring = 0, nc = 0;
    std::vector<float> lab; /* 3 n, Lab */
    std::vector<float> ringw; /* 1 on border-ring pixels outside the box */
    std::vector<float> lbg0; /* log density under the ring background model */
    float ring_med = 0; /* median of -lbg0 over the ring */
    std::vector<float> cw; /* box-core weights (centre-weighted) */
    std::vector<int> cl; /* colour cluster of each box-core pixel (-1 outside the core) */
    std::vector<uint8_t> seedzone; /* inner box part where seeds may sit */
    std::vector<uint8_t> inbox;
    std::vector<float> pw; /* 4 n pairwise weights (right, down, down-right, down-left) */
    std::vector<float> prior; /* foreground cost from the distance to the box */
    std::vector<uint8_t> tb; /* texture bin of each pixel (log mean |Laplacian| of the region's luma) */
    std::vector<uint8_t> db; /* defocus bin of each cell (TBINS - 1: no measurement) */
    std::vector<float> dl; /* mean log sigma of each cell (NAN: no measurement) */
    std::vector<uint8_t> dflat; /* unmeasured and flat (no contrast to blur): no defocus evidence */
    GMM bg0;
};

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
static const int DX[4] = {1, 0, 1, -1}, DY[4] = {0, 1, 1, 1};

/* chamfer 3-4 distance (x3 px) of each pixel with m[i] != 0 to the nearest pixel with m[i] == 0 (the image
 * outside counts as 0 when `edge0`); 0 on pixels with m[i] == 0 */
static void chamfer(const uint8_t *m, int w, int h, bool edge0, std::vector<int> &d)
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
static void geo_steps(const std::vector<uint8_t> &src, const std::vector<uint8_t> &pass, int w, int h,
                      std::vector<int> &gd)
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

/* the low-res graph of a call, kept across GrabCut rounds and segment() calls: the n-links (C.pw) are the
 * same in all of them, only the terminal capacities change, so each max-flow starts from the previous one's
 * residual graph (MaxFlow reuse; the cut is the same as from a new graph) */
struct Cut {
    std::unique_ptr<MaxFlow> g;
    std::vector<MaxFlow::cap_t> net; /* terminal capacity (source - sink) of each node in the graph now */
};

/* GrabCut from hard seed pixels `hard` whose colour, weighted by `seedw` (> 0 on the seed colour's pixels),
 * is the seed colour; false when there are no seed pixels */
static bool segment(const Ctx &C, const std::vector<uint8_t> &hard, const std::vector<float> &seedw,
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
static void shape_feats(const Ctx &C, Seg &S)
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

/* hybrid mask on the region grid: M = (seed AND M) plus the pixels of M inside the seed's bounding box and
 * within `near` x its long side of the seed that are 8-connected to (seed AND M) (thin parts a detector
 * trimmed). With a camera mask (the AF-box finder's mask on the same grid; subject_run passes it only when
 * the camera rule applies), the 8-connected parts of (seed AND M AND NOT camera) whose largest inner distance
 * is at most `thin` x that of (seed AND M) are removed first: a blade or leaf strip across the subject that
 * the camera finder cut off. A thicker part is a subject part the camera finder missed (a pale belly under a
 * dark back) and stays. Removed pixels are not added back as thin parts either. */
static void hybrid_mask(const uint8_t *seed, const uint8_t *cam, float thin, int width, int height, float near,
                        std::vector<uint8_t> &M)
{
    const size_t n = (size_t)width * height;
    int sx0 = width, sy0 = height, sx1 = 0, sy1 = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
            if (seed[(size_t)y * width + x]) {
                sx0 = std::min(sx0, x);
                sy0 = std::min(sy0, y);
                sx1 = std::max(sx1, x + 1);
                sy1 = std::max(sy1, y + 1);
            }
    if (sx1 <= sx0) {
        std::fill(M.begin(), M.end(), 0);
        return;
    }
    std::vector<uint8_t> drop; /* pixels that may not be in the result */
    if (cam) {
        /* on the seed's bounding box (seed AND M lies inside it; outside counts as 0) */
        const int bw = sx1 - sx0, bh = sy1 - sy0;
        const size_t bn = (size_t)bw * bh;
        std::vector<uint8_t> r(bn), sm(bn);
        size_t nr = 0;
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                const size_t i = (size_t)(y + sy0) * width + x + sx0;
                const size_t j = (size_t)y * bw + x;
                sm[j] = seed[i] && M[i];
                r[j] = sm[j] && !cam[i];
                nr += r[j];
            }
        if (nr > 0) {
            std::vector<int> ds, dr;
            std::vector<uint8_t> seen(bn, 0);
            std::vector<size_t> stk, part;
            chamfer(sm.data(), bw, bh, true, ds);
            chamfer(r.data(), bw, bh, true, dr);
            int smax = 0;
            for (size_t j = 0; j < bn; j++) smax = std::max(smax, ds[j]);
            const float lim = thin * (float)smax;
            drop.assign(n, 0);
            for (size_t s0 = 0; s0 < bn; s0++) {
                if (!r[s0] || seen[s0]) continue;
                int dmax = 0;
                part.clear();
                seen[s0] = 1;
                stk.push_back(s0);
                while (!stk.empty()) {
                    const size_t q = stk.back();
                    stk.pop_back();
                    part.push_back(q);
                    dmax = std::max(dmax, dr[q]);
                    const int qx = (int)(q % (size_t)bw), qy = (int)(q / (size_t)bw);
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = qx + dx, yy = qy + dy;
                            if (xx < 0 || yy < 0 || xx >= bw || yy >= bh) continue;
                            const size_t q2 = (size_t)yy * bw + xx;
                            if (r[q2] && !seen[q2]) {
                                seen[q2] = 1;
                                stk.push_back(q2);
                            }
                        }
                }
                if ((float)dmax <= lim)
                    for (size_t q : part) drop[(q / (size_t)bw + sy0) * (size_t)width + q % (size_t)bw + sx0] = 1;
            }
        }
    }
    const int rad = std::max(2, (int)std::lround(near * std::max(sx1 - sx0, sy1 - sy0)));
    std::vector<uint8_t> notseed(n);
    for (size_t i = 0; i < n; i++) notseed[i] = seed[i] == 0;
    std::vector<int> d;
    chamfer(notseed.data(), width, height, false, d); /* distance (x3) to the seed */
    std::vector<uint8_t> src(n), pass(n);
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            const size_t i = (size_t)y * width + x;
            const bool ok = M[i] && (drop.empty() || !drop[i]);
            src[i] = ok && seed[i];
            pass[i] = ok && x >= sx0 && x < sx1 && y >= sy0 && y < sy1 && d[i] <= 3 * rad;
        }
    std::vector<int> gd;
    geo_steps(src, pass, width, height, gd);
    for (size_t i = 0; i < n; i++) M[i] = (uint8_t)(src[i] || (pass[i] && gd[i] >= 0));
}

/* feat (tuning builds only, may be NULL): NFEAT diagnostic values of the chosen segmentation */
enum { NFEAT = 32 };
/* largest image (pixels) the finder accepts: 2^28, so 8 x pixels fits an int */
static const int64_t SUBJ_MAX_PIXELS = (int64_t)1 << 28;
/* fewest background (ring) cells the finder builds its background model from; fewer give conf 0 */
enum { RING_MIN = 16 };
static int subject_run(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                       const uint8_t *seed, const uint8_t *cam, sharp_subject *out, uint8_t *mask, float *feat,
                       int *how, const DfxIn *dfx = nullptr)
{
    if (how) *how = 0;
    if (!rgb || !box || !out || width <= 0 || height <= 0 || stride < 3 * (ptrdiff_t)width) return SHARP_E_ARG;
    /* pixel counts and max-flow node / arc indices are int (out->area, the band cut's up to 8 arcs per pixel) */
    if ((uint64_t)width * (uint64_t)height > (uint64_t)SUBJ_MAX_PIXELS) return SHARP_E_ARG;
    auto t0 = std::chrono::steady_clock::now();
    *out = sharp_subject{};
    if (mask) std::memset(mask, 0, (size_t)width * height);
    Prm P;
#ifdef SHARP_SUBJ_TUNE
    tune(P);
#endif
    if (dfx && dfx->map) {
        P.dfx_w = dfx->w;
        P.dfx_a = dfx->a;
        P.dfx_pw = dfx->pw;
    }
    int bx0 = sharp::clampi(std::min(box[0], box[2]), 0, width),
        bx1 = sharp::clampi(std::max(box[0], box[2]), 0, width);
    int by0 = sharp::clampi(std::min(box[1], box[3]), 0, height),
        by1 = sharp::clampi(std::max(box[1], box[3]), 0, height);
    auto finish = [&](int rc) {
        out->ms = (float)(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return rc;
    };
    if (bx1 - bx0 < 2 || by1 - by0 < 2 || width < 8 || height < 8) return finish(SHARP_OK);

    Ctx C;
    C.P = &P;
    /* ---- 1. low-res Lab grid ---- */
    const int f = std::max(1, (int)std::lround((double)std::max(width, height) / P.grid));
    const int w = (width + f - 1) / f, h = (height + f - 1) / f, n = w * h;
    C.w = w;
    C.h = h;
    C.n = n;
    float lin[256];
    for (int v = 0; v < 256; v++) lin[v] = srgb_lin((float)v);
    std::vector<float> &lab = C.lab;
    lab.resize(3 * (size_t)n);
    {
        std::vector<float> acc(3 * (size_t)w);
        std::vector<int> cnt(w);
        for (int gy = 0; gy < h; gy++) {
            std::fill(acc.begin(), acc.end(), 0.0f);
            std::fill(cnt.begin(), cnt.end(), 0);
            int y1 = std::min(height, (gy + 1) * f);
            for (int y = gy * f; y < y1; y++) {
                const uint8_t *r = rgb + (ptrdiff_t)y * stride;
                for (int x = 0; x < width; x++) {
                    int gx = x / f;
                    acc[3 * gx] += lin[r[3 * x]];
                    acc[3 * gx + 1] += lin[r[3 * x + 1]];
                    acc[3 * gx + 2] += lin[r[3 * x + 2]];
                    cnt[gx]++;
                }
            }
            for (int gx = 0; gx < w; gx++) {
                float ic = 1.0f / (float)cnt[gx];
                lin_lab(acc[3 * gx] * ic, acc[3 * gx + 1] * ic, acc[3 * gx + 2] * ic, P.lscale,
                        &lab[3 * ((size_t)gy * w + gx)]);
            }
        }
    }
    /* texture: log(1 + mean |Laplacian| of the luma) per low-res cell, 3x3 smoothed, binned between its 1st and
     * 99th percentiles */
    if (P.tex_w > 0) {
        std::vector<float> acc(n, 0.0f), cnt(n, 0.0f);
        std::vector<float> Y((size_t)width * 3);
        auto luma = [&](int y, float *o) {
            const uint8_t *r = rgb + (ptrdiff_t)y * stride;
            for (int x = 0; x < width; x++) o[x] = 0.299f * r[3 * x] + 0.587f * r[3 * x + 1] + 0.114f * r[3 * x + 2];
        };
        float *y0 = &Y[0], *y1 = &Y[width], *y2 = &Y[2 * (size_t)width];
        luma(0, y1);
        luma(std::min(1, height - 1), y2);
        for (int y = 0; y < height; y++) {
            std::swap(y0, y1);
            std::swap(y1, y2); /* y0 = row y-1, y1 = row y */
            if (y + 1 < height) luma(y + 1, y2);
            if (y == 0 || y + 1 >= height) continue;
            float *a = &acc[(size_t)(y / f) * w], *c = &cnt[(size_t)(y / f) * w];
            for (int x = 1; x + 1 < width; x++) {
                float l = std::fabs(4.0f * y1[x] - y1[x - 1] - y1[x + 1] - y0[x] - y2[x]);
                a[x / f] += l;
                c[x / f] += 1.0f;
            }
        }
        std::vector<float> t(n), t2(n);
        for (int i = 0; i < n; i++) t[i] = std::log1p(cnt[i] > 0 ? acc[i] / cnt[i] : 0.0f);
        for (int gy = 0; gy < h; gy++)
            for (int gx = 0; gx < w; gx++) {
                float s = 0.0f;
                int k = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = gx + dx, yy = gy + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        s += t[(size_t)yy * w + xx];
                        k++;
                    }
                t2[(size_t)gy * w + gx] = s / k;
            }
        std::vector<float> v(t2);
        std::nth_element(v.begin(), v.begin() + n / 100, v.end());
        float lo = v[n / 100];
        std::nth_element(v.begin(), v.begin() + (n - 1 - n / 100), v.end());
        float hi = std::max(lo + 1e-3f, v[n - 1 - n / 100]);
        C.tb.resize(n);
        for (int i = 0; i < n; i++)
            C.tb[i] = (uint8_t)sharp::clampi((int)((t2[i] - lo) / (hi - lo) * TBINS), 0, TBINS - 1);
        DUMP("tex", t2.data(), w, h, 255.0f / (hi - lo), -lo * 255.0f / (hi - lo));
    }
    /* defocus: mean log sigma of the Defocus Map cells inside each low-res cell */
    if (dfx && dfx->map && (P.dfx_w > 0 || P.dfx_pw > 0)) {
        const int dw = dfx->dw, dh = dfx->dh;
        std::vector<double> acc(n, 0.0);
        std::vector<int> cnt(n, 0);
        for (int y = 0; y < dh; y++) {
            const int py = (int)std::floor(dfx->oy + ((double)y + 0.5) * dfx->syn / dfx->syd);
            if (py < 0 || py >= height) continue;
            for (int x = 0; x < dw; x++) {
                const float v = dfx->map[(size_t)y * dw + x];
                if (!(v > 0) || !std::isfinite(v)) continue;
                const int px = (int)std::floor(dfx->ox + ((double)x + 0.5) * dfx->sxn / dfx->sxd);
                if (px < 0 || px >= width) continue;
                const int i = std::min(h - 1, py / f) * w + std::min(w - 1, px / f);
                acc[i] += std::log(v);
                cnt[i]++;
            }
        }
        C.dl.assign(n, NAN);
        C.db.assign(n, (uint8_t)(TBINS - 1));
        const float lo = std::log(dfx->lo), hi = std::log(dfx->hi);
        for (int i = 0; i < n; i++)
            if (cnt[i]) {
                C.dl[i] = (float)(acc[i] / cnt[i]);
                C.db[i] = (uint8_t)sharp::clampi((int)((C.dl[i] - lo) / (hi - lo) * (TBINS - 1)), 0, TBINS - 2);
            }
        if (dfx->flat > 0) {
            /* local contrast of an unmeasured cell: standard deviation of L over the 5 x 5 cells around it */
            C.dflat.assign(n, 0);
            const int r = 2;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const int i = y * w + x;
                    if (C.db[i] != TBINS - 1) continue;
                    double s1 = 0, s2 = 0;
                    int c = 0;
                    for (int yy = std::max(0, y - r); yy <= std::min(h - 1, y + r); yy++)
                        for (int xx = std::max(0, x - r); xx <= std::min(w - 1, x + r); xx++) {
                            const double L = C.lab[3 * ((size_t)yy * w + xx)];
                            s1 += L;
                            s2 += L * L;
                            c++;
                        }
                    const double m = s1 / c, v = std::max(0.0, s2 / c - m * m);
                    C.dflat[i] = std::sqrt(v) < dfx->flat;
                }
        }
        /* cells whose centre lies outside the map's rectangle carry no defocus evidence either */
        const double mx0 = dfx->ox, my0 = dfx->oy, mx1 = dfx->ox + dw * dfx->sxn / dfx->sxd,
                     my1 = dfx->oy + dh * dfx->syn / dfx->syd;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                const double cx = (x + 0.5) * f, cy = (y + 0.5) * f;
                if (cx >= mx0 && cx < mx1 && cy >= my0 && cy < my1) continue;
                if (C.dflat.empty()) C.dflat.assign(n, 0);
                C.dflat[(size_t)y * w + x] = 1;
            }
    }
    /* box on the low-res grid */
    const float fb0 = (float)bx0 / f, fb1 = (float)bx1 / f, fc0 = (float)by0 / f, fc1 = (float)by1 / f;
    const float bcx = 0.5f * (fb0 + fb1), bcy = 0.5f * (fc0 + fc1);
    const float bhw = std::max(0.5f, 0.5f * (fb1 - fb0)), bhh = std::max(0.5f, 0.5f * (fc1 - fc0));
    C.inbox.assign(n, 0);
    C.seedzone.assign(n, 0);
    C.cw.assign(n, 0.0f);
    C.ringw.assign(n, 0.0f);
    /* seeded call: sD = the dilated seed on the low-res grid (fallback zone, hybrid mask) */
    std::vector<uint8_t> sD;
    int seed_dmax = 0; /* the seed's largest inner distance (chamfer units, 3 per cell) */
    if (!seed) cam = nullptr;
    if (seed) {
        /* seed cells: at least half of the cell's pixels are seed pixels; core: the deep part of the seed;
         * background: every cell farther than the dilation from the seed */
        std::vector<int> cnt(n, 0), tot(n, 0);
        for (int y = 0; y < height; y++) {
            const uint8_t *r = seed + (ptrdiff_t)y * width;
            int *c = &cnt[(size_t)(y / f) * w], *t = &tot[(size_t)(y / f) * w];
            for (int x = 0; x < width; x++) {
                c[x / f] += r[x] != 0;
                t[x / f]++;
            }
        }
        std::vector<uint8_t> S(n), notS(n);
        int ns = 0;
        for (int i = 0; i < n; i++) {
            S[i] = 2 * cnt[i] >= tot[i] && cnt[i] > 0;
            notS[i] = !S[i];
            ns += S[i];
        }
        if (ns < 4) return finish(SHARP_OK);
        std::vector<int> din, dout;
        chamfer(S.data(), w, h, false, din);
        chamfer(notS.data(), w, h, false, dout);
        int dmax = 0;
        for (int i = 0; i < n; i++) dmax = std::max(dmax, din[i]);
        seed_dmax = dmax;
        const int dcore = std::max(3, (int)std::lround(P.sd_core * dmax));
        int ncore = 0;
        for (int i = 0; i < n; i++) ncore += S[i] && din[i] >= dcore;
        const bool core_all = ncore < 4;
        int ddil = 3 * std::max(2, (int)std::lround(P.sd_dil * std::sqrt((double)ns)));
        /* a seed that fills nearly the whole region (a close, large subject) leaves fewer than RING_MIN cells
         * outside that dilation: shrink it, one cell at a time, down to none (every non-seed cell, dout >= 3
         * there). Only a seed that leaves fewer than RING_MIN cells outside itself still gives conf 0. */
        for (;;) {
            int nout = 0;
            for (int i = 0; i < n && nout < RING_MIN; i++) nout += dout[i] > ddil;
            if (nout >= RING_MIN || ddil <= 0) break;
            ddil = std::max(0, ddil - 3);
        }
        /* hybrid call: the camera rule applies when the camera finder found the seed's subject (at least
         * hx_in of the camera mask's cells in the seed, at least hx_cov of the seed core's weight covered, on
         * this grid with a cell = camera when at least half its pixels are). Otherwise (the camera mask empty,
         * mostly outside the seed, or a small part of it) the call is exactly the seeded call. Measured and
         * rejected (Magpie subject_mode/hybrid_x, 520 unrated set frames): the seed core AND the camera mask as the
         * colour seed (the literal seed intersection) loses subject parts of other colours that the camera
         * finder missed (7 of 53 frames with a clean detector mask and an under-segmented camera mask lose over
         * 10 % of the mask; 17 of 53 when those parts also give no first-model weight) and, on R52_6465, lets the
         * leaves inside the detector's mask into the result; subtracting a camera mask that lies mostly outside
         * the seed changed 1 unrated frame, wrongly (a sky mask spilling into the bird). */
        if (cam) {
            std::vector<int> cc(n, 0);
            for (int y = 0; y < height; y++) {
                const uint8_t *r = cam + (ptrdiff_t)y * width;
                int *c = &cc[(size_t)(y / f) * w];
                for (int x = 0; x < width; x++) c[x / f] += r[x] != 0;
            }
            int nc = 0, ncs = 0;
            double wk = 0.0, wkc = 0.0;
            for (int i = 0; i < n; i++) {
                const bool ci = 2 * cc[i] >= tot[i] && cc[i] > 0;
                nc += ci;
                ncs += ci && S[i];
                if (S[i] && (core_all || din[i] >= dcore)) {
                    double cw = P.sd_cwp > 0 ? std::pow((double)din[i] / dmax, (double)P.sd_cwp) : 1.0;
                    wk += cw;
                    if (ci) wkc += cw;
                }
            }
            const double in = nc ? (double)ncs / nc : 0.0, cov = wk > 0 ? wkc / wk : 0.0;
            if (!(nc >= 4 && in >= P.hx_in && cov >= P.hx_cov)) cam = nullptr;
#ifdef SHARP_SUBJ_TUNE
            if (std::getenv("SHARP_SUBJ_V"))
                std::fprintf(stderr, "hybrid: camera cells %d, in seed %.3f, core covered %.3f -> %s\n", nc, in, cov,
                             cam ? "camera rule" : "seed as is");
#endif
        }
        sD.assign(n, 0);
        for (int i = 0; i < n; i++) {
            bool core = S[i] && (core_all || din[i] >= dcore);
            C.inbox[i] = S[i];
            C.seedzone[i] = core;
            C.cw[i] = core ? (P.sd_cwp > 0 ? std::pow((float)din[i] / (float)dmax, P.sd_cwp) : 1.0f) : 0.0f;
            sD[i] = S[i] || dout[i] <= ddil;
            if (!sD[i]) {
                C.ringw[i] = 1.0f;
                C.nring++;
            }
        }
    } else {
        const float chw = std::max(0.5f, bhw * P.core), chh = std::max(0.5f, bhh * P.core);
        const float shw = std::max(0.5f, bhw * P.seed_core), shh = std::max(0.5f, bhh * P.seed_core);
        const int rw = std::max(2, (int)std::lround(P.ring * std::min(w, h)));
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                float px = x + 0.5f, py = y + 0.5f;
                C.inbox[i] = px >= fb0 && px < fb1 && py >= fc0 && py < fc1;
                float dx = (px - bcx) / chw, dy = (py - bcy) / chh;
                if (std::fabs(dx) <= 1.0f && std::fabs(dy) <= 1.0f) C.cw[i] = std::exp(-(dx * dx + dy * dy));
                C.seedzone[i] = std::fabs(px - bcx) <= shw && std::fabs(py - bcy) <= shh;
                bool ring = x < rw || y < rw || x >= w - rw || y >= h - rw;
                if (ring && !C.inbox[i]) {
                    C.ringw[i] = 1.0f;
                    C.nring++;
                }
            }
    }
    if (C.nring < RING_MIN) return finish(SHARP_OK);

    /* ---- 2. ring background model, box-core colour clusters ---- */
    std::vector<int> lbl;
    init_gmm(C.bg0, lab.data(), C.ringw.data(), n, P.kbg, P.var_min, lbl);
    if (C.bg0.k == 0) return finish(SHARP_OK);
    C.lbg0.resize(n);
    for (int i = 0; i < n; i++) C.lbg0[i] = C.bg0.logp(&lab[3 * (size_t)i]);
    {
        std::vector<float> v;
        for (int i = 0; i < n; i++)
            if (C.ringw[i] > 0) v.push_back(-C.lbg0[i]);
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        C.ring_med = v[v.size() / 2];
    }
    C.cl.assign(n, -1);
    C.nc = split_clusters(lab.data(), C.cw.data(), n, P.kseed, C.cl.data(), P.var_min);
    double W[8] = {0}, U[8] = {0}, Wt = 0.0;
    for (int i = 0; i < n; i++)
        if (C.cl[i] >= 0) {
            W[C.cl[i]] += C.cw[i];
            Wt += C.cw[i];
        }

    /* ---- 3. pairwise weights (8-way, contrast-sensitive) and the distance prior ---- */
    C.pw.assign(4 * (size_t)n, 0.0f);
    {
        double sd = 0.0;
        long cnt = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int d = 0; d < 4; d++) {
                    int xx = x + DX[d], yy = y + DY[d];
                    if (xx < 0 || xx >= w || yy >= h) continue;
                    const float *a = &lab[3 * ((size_t)y * w + x)], *b = &lab[3 * ((size_t)yy * w + xx)];
                    float e =
                        (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
                    C.pw[4 * ((size_t)y * w + x) + d] = e;
                    sd += e;
                    cnt++;
                }
        double beta = cnt && sd > 0 ? 0.5 / (sd / cnt) : 0.0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                for (int d = 0; d < 4; d++) {
                    int xx = x + DX[d], yy = y + DY[d];
                    size_t k = 4 * ((size_t)y * w + x) + d;
                    if (xx < 0 || xx >= w || yy >= h) {
                        C.pw[k] = 0.0f;
                        continue;
                    }
                    C.pw[k] = P.gamma * (float)std::exp(-beta * C.pw[k]) * (d >= 2 ? 0.70710678f : 1.0f);
                    if (P.dfx_pw > 0 && !C.dl.empty()) {
                        const float a = C.dl[(size_t)y * w + x], b = C.dl[(size_t)yy * w + xx];
                        if (std::isfinite(a) && std::isfinite(b)) C.pw[k] *= std::exp(-P.dfx_pw * (a - b) * (a - b));
                    }
                }
    }
    C.prior.resize(n);
    {
        float r0 = P.prior_r0 * std::sqrt(bhw * bhw + bhh * bhh);
        float far = 0.0f;
        for (int c = 0; c < 4; c++) {
            float cx = (c & 1) ? (float)w : 0.0f, cy = (c & 2) ? (float)h : 0.0f;
            far = std::max(far, std::hypot(cx - bcx, cy - bcy));
        }
        float den = std::max(1.0f, far - r0);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float d = std::hypot(x + 0.5f - bcx, y + 0.5f - bcy) - r0;
                C.prior[(size_t)y * w + x] = d > 0 ? P.prior * d / den : 0.0f;
            }
    }

    /* ---- 4. GrabCut from the seed colour: the box-core cluster with the best core share x unlikeness to the
     * ring background (so an occluder crossing the box edge or sky around a small bird is not the seed) ---- */
    /* border share of each core cluster: ring pixels within Mahalanobis^2 9 of its colour */
    double BS[8] = {0};
    GMM g1s[8]; /* each core cluster's colour as a one-component model */
    bool occ[8] = {false};
    std::vector<uint8_t> occpix; /* seeded call: seed cells of an occluder (a colour region crossing the seed edge) */
    {
        Acc a[8];
        for (int c = 0; c < C.nc; c++) a[c].clear();
        for (int i = 0; i < n; i++)
            if (C.cl[i] >= 0) a[C.cl[i]].add(&lab[3 * (size_t)i], C.cw[i]);
        std::vector<uint8_t> mc, cross;
        std::vector<int> comp, stk;
        if (seed) occpix.assign(n, 0);
        for (int c = 0; c < C.nc; c++) {
            if (a[c].w <= 0) continue;
            GMM &g1 = g1s[c];
            g1.k = 1;
            set_comp(g1.g[0], a[c], a[c].w, P.var_min);
            g1.g[0].c = 0.0f;
            int k = 0;
            for (int i = 0; i < n; i++)
                if (C.ringw[i] > 0 && -2.0f * g1.lcomp(0, &lab[3 * (size_t)i]) <= 9.0f) k++;
            BS[c] = (double)k / C.nring;
            if (!seed) continue;
            /* occluder: the seed cells of this colour that are 8-connected, through cells of the same colour,
             * to cells of it outside the dilated seed (a branch running on out of the subject). The colour is
             * an occluder colour when such cells are at least sd_occ of its seed cells. */
            mc.assign(n, 0);
            for (int i = 0; i < n; i++) mc[i] = -2.0f * g1.lcomp(0, &lab[3 * (size_t)i]) <= 9.0f;
            comp.assign(n, -1);
            cross.clear();
            int nin = 0, nocc = 0;
            for (int s0 = 0; s0 < n; s0++) {
                if (!mc[s0] || comp[s0] >= 0) continue;
                const int L = (int)cross.size();
                bool out = false;
                comp[s0] = L;
                stk.push_back(s0);
                while (!stk.empty()) {
                    int q = stk.back();
                    stk.pop_back();
                    if (C.ringw[q] > 0) out = true;
                    int qx = q % w, qy = q / w;
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++) {
                            int xx = qx + dx, yy = qy + dy;
                            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                            int r = yy * w + xx;
                            if (mc[r] && comp[r] < 0) {
                                comp[r] = L;
                                stk.push_back(r);
                            }
                        }
                }
                cross.push_back(out ? 1 : 0);
            }
            /* only thin crossing parts are occluders: the component's largest inner distance inside the seed is
             * at most sd_thin of the seed's (a subject part that runs on out of the seed is thick) */
            {
                std::vector<uint8_t> in(n);
                for (int i = 0; i < n; i++) in[i] = C.inbox[i] && mc[i];
                std::vector<int> din;
                chamfer(in.data(), w, h, false, din);
                std::vector<int> thick(cross.size(), 0);
                for (int i = 0; i < n; i++)
                    if (in[i]) thick[comp[i]] = std::max(thick[comp[i]], din[i]);
                for (size_t L = 0; L < cross.size(); L++)
                    if (cross[L] && thick[L] > P.sd_thin * seed_dmax) cross[L] = 0;
            }
            for (int i = 0; i < n; i++)
                if (C.inbox[i] && mc[i]) {
                    nin++;
                    if (cross[comp[i]]) nocc++;
                }
            occ[c] = nin > 0 && nocc >= P.sd_occ * nin;
            if (occ[c])
                for (int i = 0; i < n; i++)
                    if (C.inbox[i] && mc[i] && cross[comp[i]]) occpix[i] = 1;
        }
    }
    /* seeded call: occluder cells join the background sample (with a weight that gives them at least 1 / kbg
     * of it, so the background model has a component for them) and the ring background model is refitted,
     * so the cut removes the occluder from the seed */
    if (seed) {
        int added = 0;
        for (int i = 0; i < n; i++) added += occpix[i] && C.ringw[i] <= 0;
        if (added > 0) {
            const float wo = std::max(1.0f, (float)C.nring / ((float)P.kbg * added));
            for (int i = 0; i < n; i++)
                if (occpix[i] && C.ringw[i] <= 0) C.ringw[i] = wo;
            C.nring += added;
            GMM b0;
            init_gmm(b0, lab.data(), C.ringw.data(), n, P.kbg, P.var_min, lbl);
            if (b0.k > 0) {
                C.bg0 = b0;
                for (int i = 0; i < n; i++) C.lbg0[i] = C.bg0.logp(&lab[3 * (size_t)i]);
                std::vector<float> v;
                for (int i = 0; i < n; i++)
                    if (C.ringw[i] > 0) v.push_back(-C.lbg0[i]);
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                C.ring_med = v[v.size() / 2];
            }
            /* the border shares count the background sample, which now holds the occluder cells */
            for (int c = 0; c < C.nc; c++) {
                if (g1s[c].k == 0) continue;
                int k = 0;
                for (int i = 0; i < n; i++)
                    if (C.ringw[i] > 0 && -2.0f * g1s[c].lcomp(0, &lab[3 * (size_t)i]) <= 9.0f) k++;
                BS[c] = (double)k / C.nring;
            }
        }
    }
    /* unlikeness of each core cluster to the ring background, under the final background model (after the
     * seeded call's occluder refit, which the seed choice and the segmentation both use) */
    for (int i = 0; i < n; i++)
        if (C.cl[i] >= 0) U[C.cl[i]] += C.cw[i] * (-C.lbg0[i] - C.ring_med);
    int cbest = -1;
    double pbest = 0.0;
    bool any_ok = false;
    for (int c = 0; c < C.nc; c++) any_ok |= W[c] > 0 && !occ[c];
    for (int c = 0; c < C.nc; c++)
        if (W[c] > 0 && (!any_ok || !occ[c])) {
            double unlike = std::min(1.0, std::max(0.1, U[c] / W[c] / 4.0));
            double pre = W[c] / Wt * unlike * (1.0 - P.bs_disc * std::min(1.0, BS[c] / P.bs_sat));
            if (cbest < 0 || pre > pbest) {
                cbest = c;
                pbest = pre;
            }
        }
#ifdef SHARP_SUBJ_TUNE
    if (std::getenv("SHARP_SUBJ_V"))
        for (int c = 0; c < C.nc; c++)
            std::fprintf(stderr, "cl %d W %.3f U %.2f BS %.3f%s%s\n", c, W[c] / Wt, W[c] > 0 ? U[c] / W[c] : 0.0, BS[c],
                         c == cbest ? " best" : "", occ[c] ? " occluder" : "");
    {
        std::vector<float> v(n);
        for (int i = 0; i < n; i++) v[i] = C.cl[i] < 0 ? 0.f : 60.f + 60.f * C.cl[i];
        DUMP("cl", v.data(), w, h, 1.0f, 0.0f);
    }
#endif
    Seg best;
    bool found = false;
    int used_fb = 0;
    Cut cut;
    if (cbest >= 0) {
        bool join[8] = {false};
        join[cbest] = true;
        const float ju = seed ? P.sd_join_u : P.join_u;
        if (ju > 0)
            for (int c = 0; c < C.nc; c++)
                if (W[c] > 0 && !occ[c] && U[c] / W[c] >= ju && BS[c] <= P.join_bs && W[c] / Wt >= P.join_w)
                    join[c] = true;
        std::vector<uint8_t> hard(n);
        std::vector<float> sw(n);
        std::vector<int> sl(n, 0);
        for (int i = 0; i < n; i++) {
            bool j = C.cl[i] >= 0 && join[C.cl[i]];
            hard[i] = j && C.seedzone[i];
            sw[i] = j ? C.cw[i] : 0.0f;
            sl[i] = j ? C.cl[i] : 0;
        }
        found = segment(C, hard, sw, sl, best, cut);
    }
    /* ---- fallback: the box sits on background (sky beside a flying bird, the box next to the subject):
     * seed from the most salient blob near the box, salient = badly explained by the ring background ---- */
    if (P.fb && (!found || best.obj < P.fb_obj)) {
        const float zx = bhw * P.fb_zone + 1.0f, zy = bhh * P.fb_zone + 1.0f;
        const float diag = std::sqrt(bhw * bhw + bhh * bhh);
        std::vector<uint8_t> cand(n, 0);
        std::vector<int> comp(n, -1), stk;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                bool zone = seed ? sD[i] != 0 : std::fabs(x + 0.5f - bcx) <= zx && std::fabs(y + 0.5f - bcy) <= zy;
                cand[i] = zone && C.ringw[i] <= 0 && -C.lbg0[i] - C.ring_med > P.fb_sal;
            }
        int ncomp = 0, bestc = -1;
        double bests = 0.0;
        for (int s0 = 0; s0 < n; s0++) {
            if (!cand[s0] || comp[s0] >= 0) continue;
            double sc = 0.0;
            int cnt = 0;
            comp[s0] = ncomp;
            stk.push_back(s0);
            while (!stk.empty()) {
                int p = stk.back();
                stk.pop_back();
                int px = p % w, py = p / w;
                float ddx = std::max(0.0f, std::fabs(px + 0.5f - bcx) - bhw),
                      ddy = std::max(0.0f, std::fabs(py + 0.5f - bcy) - bhh);
                sc += std::min(20.0f, -C.lbg0[p] - C.ring_med) * std::exp(-std::hypot(ddx, ddy) / diag);
                cnt++;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = px + dx, yy = py + dy;
                        if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
                        int q = yy * w + xx;
                        if (cand[q] && comp[q] < 0) {
                            comp[q] = ncomp;
                            stk.push_back(q);
                        }
                    }
            }
            if (cnt >= 3 && sc > bests) {
                bests = sc;
                bestc = ncomp;
            }
            ncomp++;
        }
        if (bestc >= 0) {
            std::vector<uint8_t> hard(n);
            std::vector<float> sw(n);
            for (int i = 0; i < n; i++) {
                hard[i] = comp[i] == bestc;
                sw[i] = hard[i] ? 1.0f : 0.0f;
            }
            Seg S;
            std::vector<int> sl(n, 0);
            /* seeded call: the fallback competes by objectness x how much of the seed core it covers (a
             * salient occluder at the seed's edge does not replace a weak but central subject) */
            auto score = [&](const Seg &g) {
                if (!seed) return (double)g.obj;
                double a = 0.0, t = 0.0;
                for (int i = 0; i < n; i++) {
                    t += C.cw[i];
                    if (g.keep[i]) a += C.cw[i];
                }
                return g.obj * std::min(1.0, t > 0 ? P.sd_fbcov * a / t : 0.0);
            };
            bool ok = segment(C, hard, sw, sl, S, cut);
#ifdef SHARP_SUBJ_TUNE
            if (std::getenv("SHARP_SUBJ_V"))
                std::fprintf(stderr, "fallback obj %.3f score %.3f vs first obj %.3f score %.3f\n", ok ? S.obj : -1.f,
                             ok ? score(S) : -1.0, found ? best.obj : -1.f, found ? score(best) : -1.0);
#endif
            if (ok && (!found || score(S) > score(best))) {
                best = std::move(S);
                found = true;
                used_fb = 1;
            }
        }
    }
    if (!found) return finish(SHARP_OK);
    shape_feats(C, best);
    if (feat) {
        float *q = feat;
        q[0] = best.obj;
        q[1] = best.sep;
        q[2] = best.fill;
        q[3] = best.fbord;
        q[4] = best.ring_seed;
        q[5] = cbest >= 0 ? (float)BS[cbest] : -1.f;
        q[6] = cbest >= 0 && W[cbest] > 0 ? (float)(U[cbest] / W[cbest]) : -1.f;
        q[7] = cbest >= 0 ? (float)(W[cbest] / Wt) : -1.f;
        q[8] = (float)used_fb;
        q[9] = best.abox;
        q[10] = best.cov;
        q[11] = best.compact;
        q[12] = best.uniq;
        q[13] = best.thick;
        q[14] = best.texd;
        q[15] = best.ringfg;
        q[16] = (float)best.area / n;
        q[17] = best.adrop;
    }
    float conf = best.obj;
    if (conf < P.conf_min) return finish(SHARP_OK);
    /* stuff rule: a mask that is a speck next to the AF box, or one whose colours are weakly separated from
     * the surroundings and common outside the mask (foliage, bark, grass), is no subject: conf 0 */
    if (best.abox < P.stuff_abox || (best.sep < P.stuff_sep && best.uniq > P.stuff_uniq)) return finish(SHARP_OK);
    const std::vector<uint8_t> &keep = best.keep;

    /* ---- 5. back to the region grid ---- */
    /* low-res cells whose 3x3 neighbourhood is mixed hold the boundary; elsewhere the label is copied */
    std::vector<uint8_t> mixc(n, 0);
    for (int gy = 0; gy < h; gy++)
        for (int gx = 0; gx < w; gx++) {
            int v0 = keep[(size_t)gy * w + gx];
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = sharp::clampi(gx + dx, 0, w - 1), yy = sharp::clampi(gy + dy, 0, h - 1);
                    if (keep[(size_t)yy * w + xx] != v0) mixc[(size_t)gy * w + gx] = 1;
                }
        }
    const size_t N = (size_t)width * height;
    std::vector<uint8_t> M(N);
    std::vector<int> bid(N, -1);
    int nb = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            size_t c = (size_t)(y / f) * w + x / f;
            M[(size_t)y * width + x] = keep[c];
            if (mixc[c]) bid[(size_t)y * width + x] = nb++;
        }
    auto pix_lab = [&](int x, int y, float *z) {
        const uint8_t *r = rgb + (ptrdiff_t)y * stride + 3 * x;
        lin_lab(lin[r[0]], lin[r[1]], lin[r[2]], P.lscale, z);
    };
    if (nb > 0) {
        /* second cut on the band pixels at the region grid: the final colour models as unaries, 8-way
         * contrast pairwise terms; pixels outside the band are fixed and enter as terminal costs */
        std::vector<float> zb(3 * (size_t)nb);
        std::vector<int> bx(nb), by(nb);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                int b = bid[(size_t)y * width + x];
                if (b < 0) continue;
                bx[b] = x;
                by[b] = y;
                pix_lab(x, y, &zb[3 * (size_t)b]);
            }
        static const int NX8[8] = {1, 0, 1, -1, -1, 0, -1, 1}, NY8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        auto dist2 = [](const float *a, const float *b) {
            return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
        };
        double sd = 0.0;
        long cnt = 0;
        for (int b = 0; b < nb; b++)
            for (int d = 0; d < 4; d++) {
                int xx = bx[b] + NX8[d], yy = by[b] + NY8[d];
                if (xx < 0 || xx >= width || yy >= height) continue;
                int q = bid[(size_t)yy * width + xx];
                if (q < 0) continue;
                sd += dist2(&zb[3 * (size_t)b], &zb[3 * (size_t)q]);
                cnt++;
            }
        const double beta = cnt && sd > 0 ? 0.5 / (sd / cnt) : 0.0;
        const float SCALE = 64.0f;
        MaxFlow g(nb, 4 * nb);
        for (int b = 0; b < nb; b++) {
            const float *z = &zb[3 * (size_t)b];
            float dfg = -best.fg.logp(z) * P.uw_r, dbg = -best.bg.logp(z) * P.uw_r;
            float m = std::min(dfg, dbg);
            float cs = std::min(1e5f, dbg - m), ck = std::min(1e5f, dfg - m);
            for (int d = 0; d < 8; d++) {
                int xx = bx[b] + NX8[d], yy = by[b] + NY8[d];
                if (xx < 0 || yy < 0 || xx >= width || yy >= height) continue;
                size_t pq = (size_t)yy * width + xx;
                int q = bid[pq];
                if (q >= 0 && d >= 4) continue; /* band pairs: once, from the forward side */
                float zq[3];
                const float *zp = zq;
                if (q >= 0) zp = &zb[3 * (size_t)q];
                else pix_lab(xx, yy, zq);
                float wgt =
                    P.gamma_r * (float)std::exp(-beta * dist2(z, zp)) * ((NX8[d] && NY8[d]) ? 0.70710678f : 1.0f);
                if (q >= 0) {
                    MaxFlow::cap_t c = (MaxFlow::cap_t)std::lround(wgt * SCALE);
                    if (c > 0) g.add_edge(b, q, c, c);
                } else if (M[pq]) {
                    cs += wgt;
                } else {
                    ck += wgt;
                }
            }
            g.add_tweights(b, (MaxFlow::cap_t)std::lround(cs * SCALE), (MaxFlow::cap_t)std::lround(ck * SCALE));
        }
        g.run();
        for (int b = 0; b < nb; b++) M[(size_t)by[b] * width + bx[b]] = (uint8_t)g.is_source(b);
    }
    if (seed) hybrid_mask(seed, cam, P.hx_thin, width, height, P.sd_near, M);
    int ax0 = width, ay0 = height, ax1 = 0, ay1 = 0, area = 0;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) {
            uint8_t v = M[(size_t)y * width + x];
            if (mask) mask[(size_t)y * width + x] = v ? 255 : 0;
            if (!v) continue;
            area++;
            if (x < ax0) ax0 = x;
            if (x + 1 > ax1) ax1 = x + 1;
            if (y < ay0) ay0 = y;
            if (y + 1 > ay1) ay1 = y + 1;
        }
    if (area == 0) {
        if (mask) std::memset(mask, 0, (size_t)width * height);
        return finish(SHARP_OK);
    }
    out->box[0] = ax0;
    out->box[1] = ay0;
    out->box[2] = ax1;
    out->box[3] = ay1;
    out->area = area;
    out->conf = conf;
    if (how) *how = cam ? 1 : 0;
    return finish(SHARP_OK);
}

} // namespace

/* C ABI argument check of the subject finders' RGB image: unlike the grey measurements, only a positive
 * (top-down) row stride of at least 3 * width bytes is accepted */
static bool subject_image_ok(const uint8_t *rgb, int width, int height, ptrdiff_t stride)
{ return sharp::image_ok(rgb, width, height, stride, 3) && stride > 0; }

extern "C" SHARP_API int sharp_subject_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                           const int box[4], sharp_subject *out, uint8_t *mask)
{
    if (!subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard(
        [&] { return subject_run(rgb, width, height, stride, box, nullptr, nullptr, out, mask, nullptr, nullptr); });
}

extern "C" SHARP_API int sharp_subject_rgb_seeded(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                                  const int box[4], const uint8_t *seed, sharp_subject *out,
                                                  uint8_t *mask)
{
    if (!subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard(
        [&] { return subject_run(rgb, width, height, stride, box, seed, nullptr, out, mask, nullptr, nullptr); });
}

extern "C" SHARP_API int sharp_subject_rgb_hybrid(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                                  const int box[4], const uint8_t *seed, const uint8_t *cam,
                                                  sharp_subject *out, uint8_t *mask, int *how)
{
    if (how) *how = 0;
    if (!subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard(
        [&] { return subject_run(rgb, width, height, stride, box, seed, cam, out, mask, nullptr, how); });
}

extern "C" SHARP_API void sharp_defocus_cue_default(sharp_defocus_cue *c)
{
    if (!c) return;
    std::memset(c, 0, sizeof(*c));
    c->w = 5.0f;
    c->a = 1.0f;
    c->pw = 0.3f;
    c->lo = 0.7f;
    c->hi = 25.0f;
    c->flat = 0.5f;
    c->margin = 0.4f;
    c->found = 0.7f;
}

/* the finder with the Defocus Cue, then (a weak cue result: conf below 1 - margin or below found) the colour-only
 * finder: its result replaces the cue's when its conf exceeds the cue's by more than margin; when it finds no
 * subject and the cue's conf is below found, no subject is reported (the cue alone does not create a find) */
int sharp::subject_dfx(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4],
                       const uint8_t *seed, const sharp_defocus_cue *cue, sharp_subject *out, uint8_t *mask, int *how)
{
    if (how) *how = 0;
    if (!subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    if (!cue || !cue->map)
        return subject_run(rgb, width, height, stride, box, seed, nullptr, out, mask, nullptr, nullptr);
    const float *r = cue->rect;
    const bool whole = r[0] == 0 && r[1] == 0 && r[2] == 0 && r[3] == 0;
    if (cue->dw <= 0 || cue->dh <= 0 || !(cue->lo > 0) || !(cue->hi > cue->lo) || !std::isfinite(cue->hi) ||
        !(cue->w >= 0) || !(cue->a > 0) || !(cue->pw >= 0) || !(cue->flat >= 0) || !(cue->margin >= 0) ||
        !(cue->found >= 0) || !(cue->found <= 1) || !std::isfinite(cue->w) || !std::isfinite(cue->pw) ||
        !std::isfinite(cue->margin) ||
        (!whole && !(std::isfinite(r[0]) && std::isfinite(r[1]) && r[2] > r[0] && r[3] > r[1] && std::isfinite(r[2]) &&
                     std::isfinite(r[3]))))
        return SHARP_E_ARG;
    DfxIn d;
    d.map = cue->map;
    d.dw = cue->dw;
    d.dh = cue->dh;
    if (whole) {
        d.sxn = width;
        d.syn = height;
    } else {
        d.ox = r[0];
        d.oy = r[1];
        d.sxn = (double)r[2] - r[0];
        d.syn = (double)r[3] - r[1];
    }
    d.sxd = cue->dw;
    d.syd = cue->dh;
    d.w = cue->w;
    d.a = cue->a;
    d.pw = cue->pw;
    d.lo = cue->lo;
    d.hi = cue->hi;
    d.flat = cue->flat;
    int rc = subject_run(rgb, width, height, stride, box, seed, nullptr, out, mask, nullptr, nullptr, &d);
    if (rc != SHARP_OK) return rc;
    if (how) *how = 1;
    const bool weak = cue->margin > 0 && out->conf < 1.0f - cue->margin;
    const bool unsure = out->conf > 0 && out->conf < cue->found;
    if (!weak && !unsure) return SHARP_OK;
    sharp_subject o2;
    std::vector<uint8_t> m2(mask ? (size_t)width * height : 0);
    rc = subject_run(rgb, width, height, stride, box, seed, nullptr, &o2, mask ? m2.data() : nullptr, nullptr, nullptr);
    if (rc != SHARP_OK) return rc;
    if (unsure && !(o2.conf > 0)) {
        /* colour finds no subject and the cue is not sure: no subject */
        const float ms = out->ms + o2.ms;
        *out = o2;
        out->ms = ms;
        if (mask) std::memcpy(mask, m2.data(), m2.size());
        if (how) *how = 0;
    } else if (weak && o2.conf > out->conf + cue->margin) {
        const float ms = out->ms + o2.ms;
        *out = o2;
        out->ms = ms;
        if (mask) std::memcpy(mask, m2.data(), m2.size());
        if (how) *how = 0;
    } else {
        out->ms += o2.ms;
    }
    return SHARP_OK;
}

extern "C" SHARP_API int sharp_subject_dfx_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                               const int box[4], const uint8_t *seed, const sharp_defocus_cue *cue,
                                               sharp_subject *out, uint8_t *mask, int *how)
{
    if (how) *how = 0;
    return sharp::api_guard(
        [&] { return sharp::subject_dfx(rgb, width, height, stride, box, seed, cue, out, mask, how); });
}

#ifdef SHARP_SUBJ_TUNE
extern "C" SHARP_API int sharp_subject_rgb_feat(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                                const int box[4], sharp_subject *out, uint8_t *mask, float *feat)
{
    if (feat)
        for (int i = 0; i < NFEAT; i++) feat[i] = NAN;
    if (!subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard(
        [&] { return subject_run(rgb, width, height, stride, box, nullptr, nullptr, out, mask, feat, nullptr); });
}
#endif
