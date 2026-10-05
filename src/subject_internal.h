/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared declarations of the subject finder modules (subject_finder.cpp, subject_hybrid.cpp, subject_run.cpp,
 * subject_dfx.cpp, api_subject.cpp): the parameter set, the colour models, the per-call state and the functions
 * that cross a module boundary. */
#pragma once
#include "internal.h"
#include "maxflow.h"
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace sharp {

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
void dump(const char *name, const float *v, int w, int h, float scale, float off);
#define DUMP(name, v, w, h, sc, off) dump(name, v, w, h, sc, off)
#else
#define DUMP(name, v, w, h, sc, off) ((void)0)
#endif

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

/* the low-res graph of a call, kept across GrabCut rounds and segment() calls: the n-links (C.pw) are the
 * same in all of them, only the terminal capacities change, so each max-flow starts from the previous one's
 * residual graph (MaxFlow reuse; the cut is the same as from a new graph) */
struct Cut {
    std::unique_ptr<MaxFlow> g;
    std::vector<MaxFlow::cap_t> net; /* terminal capacity (source - sink) of each node in the graph now */
};

/* NFEAT diagnostic values of the chosen segmentation (sharp_subject_rgb_feat, tuning builds) */
enum { NFEAT = 32 };

/* module boundaries */
extern const int DX[4], DY[4];
void set_comp(Comp &q, const Acc &a, double wsum, double var_min);
int split_clusters(const float *lab, const float *wt, int n, int k, int *lbl, double var_min);
void init_gmm(GMM &g, const float *lab, const float *wt, int n, int k, double var_min, std::vector<int> &lbl);
void chamfer(const uint8_t *m, int w, int h, bool edge0, std::vector<int> &d);
void geo_steps(const std::vector<uint8_t> &src, const std::vector<uint8_t> &pass, int w, int h, std::vector<int> &gd);
bool segment(const Ctx &C, const std::vector<uint8_t> &hard, const std::vector<float> &seedw,
             const std::vector<int> &seedl, Seg &S, Cut &cut);
void shape_feats(const Ctx &C, Seg &S);
void hybrid_mask(const uint8_t *seed, const uint8_t *cam, float thin, int width, int height, float near,
                 std::vector<uint8_t> &M);
int subject_run(const uint8_t *rgb, int width, int height, ptrdiff_t stride, const int box[4], const uint8_t *seed,
                const uint8_t *cam, sharp_subject *out, uint8_t *mask, float *feat, int *how,
                const DfxIn *dfx = nullptr);
bool subject_image_ok(const uint8_t *rgb, int width, int height, ptrdiff_t stride);

} // namespace sharp
