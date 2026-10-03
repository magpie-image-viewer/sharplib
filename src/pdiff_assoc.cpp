/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Pan Diff Blobs, association: see pdiff_assoc.h. The target step reproduces the numpy spike (Track.step of
 * analysis-scripts/motion/track_diff.py in Magpie, branch track-diff) with its constants as parameters. */
#include "pdiff_assoc.h"

#include <algorithm>
#include <cmath>

namespace pdiffx {

float appearance_gap(bool has_a, const float *fa, bool has_b, const float *fb)
{
    if (!has_a || !has_b) return 0.f;
    float s = 0;
    for (int i = 0; i < SHARP_PDIFF_FEAT; i++) s += (fa[i] - fb[i]) * (fa[i] - fb[i]);
    return std::sqrt(s);
}

bool gate_accepts(const Cand &b, float pcx, float pcy, float gwx, float gwy, float feat_gate, bool has_feat,
                  const float *feat)
{
    if (std::fabs(b.box.cx() - pcx) > gwx || std::fabs(b.box.cy() - pcy) > gwy) return false;
    if (feat_gate > 0 && appearance_gap(b.has_feat, b.feat, has_feat, feat) > feat_gate) return false;
    return true;
}

void BlobIds::step(float pan_x, float pan_y, const std::vector<Cand> &blobs, std::vector<int> &id,
                   std::vector<int> &age, std::vector<float> &vx, std::vector<float> &vy)
{
    const int nb = (int)blobs.size();
    id.assign(nb, 0);
    age.assign(nb, 0);
    vx.assign(nb, 0.f);
    vy.assign(nb, 0.f);
    struct Pair {
        float d;
        int t, b;
    };
    std::vector<Pair> pairs;
    const size_t nt = tr.size();
    std::vector<float> pcx(nt), pcy(nt);
    for (size_t t = 0; t < nt; t++) {
        const Tr &k = tr[t];
        pcx[t] = k.box.cx() + pan_x + k.vx;
        pcy[t] = k.box.cy() + pan_y + k.vy;
        const float gwx = std::max(k.box.w(), 4.f) * (0.5f + P.blob_gate) * (1.f + P.gate_grow * (float)k.missed);
        const float gwy = std::max(k.box.h(), 4.f) * (0.5f + P.blob_gate) * (1.f + P.gate_grow * (float)k.missed);
        for (int b = 0; b < nb; b++)
            if (gate_accepts(blobs[b], pcx[t], pcy[t], gwx, gwy, P.feat_gate, k.has_feat, k.feat))
                pairs.push_back(
                    {std::max(std::fabs(blobs[b].box.cx() - pcx[t]) / gwx, std::fabs(blobs[b].box.cy() - pcy[t]) / gwy),
                     (int)t, b});
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) { return a.d < b.d; });
    std::vector<int> of_blob(nb, -1);
    std::vector<char> taken(nt, 0);
    for (const Pair &p : pairs) {
        if (taken[p.t] || of_blob[p.b] >= 0) continue;
        taken[p.t] = 1;
        of_blob[p.b] = p.t;
    }
    // tracks without a blob move to their prediction; those missed for too long end
    std::vector<Tr> next_tr;
    next_tr.reserve(nt + nb);
    std::vector<int> new_index(nt, -1);
    for (size_t t = 0; t < nt; t++) {
        Tr k = tr[t];
        if (!taken[t]) {
            k.missed++;
            k.vx *= P.vel_smooth;
            k.vy *= P.vel_smooth;
            const float w = k.box.w(), h = k.box.h();
            k.box = {pcx[t] - 0.5f * w, pcy[t] - 0.5f * h, pcx[t] + 0.5f * w, pcy[t] + 0.5f * h};
            if (k.missed > P.blob_gap) continue;
        }
        new_index[t] = (int)next_tr.size();
        next_tr.push_back(k);
    }
    for (int b = 0; b < nb; b++) {
        const Cand &c = blobs[b];
        if (of_blob[b] < 0) {
            Tr k;
            k.id = next++;
            k.box = c.box;
            k.vx = k.vy = 0;
            k.missed = 0;
            k.age = 1;
            k.has_feat = c.has_feat;
            std::copy(c.feat, c.feat + SHARP_PDIFF_FEAT, k.feat);
            next_tr.push_back(k);
            id[b] = k.id;
            age[b] = 1;
            continue;
        }
        Tr &k = next_tr[new_index[of_blob[b]]];
        const float ox = tr[of_blob[b]].box.cx(), oy = tr[of_blob[b]].box.cy();
        vx[b] = c.box.cx() - ox;
        vy[b] = c.box.cy() - oy;
        k.vx = P.vel_smooth * k.vx + (1.f - P.vel_smooth) * (c.box.cx() - (ox + pan_x));
        k.vy = P.vel_smooth * k.vy + (1.f - P.vel_smooth) * (c.box.cy() - (oy + pan_y));
        k.box = c.box;
        k.missed = 0;
        k.age++;
        if (c.has_feat) {
            if (k.has_feat)
                for (int i = 0; i < SHARP_PDIFF_FEAT; i++) k.feat[i] = 0.5f * k.feat[i] + 0.5f * c.feat[i];
            else std::copy(c.feat, c.feat + SHARP_PDIFF_FEAT, k.feat);
            k.has_feat = true;
        }
        id[b] = k.id;
        age[b] = k.age;
    }
    tr.swap(next_tr);
}

static Box box_union(const Box &a, const Box &b)
{ return {std::min(a.x0, b.x0), std::min(a.y0, b.y0), std::max(a.x1, b.x1), std::max(a.y1, b.y1)}; }

/* the Euclidean gap between two boxes, 0 when they overlap */
static float box_gap(const Box &a, const Box &b)
{
    return std::hypot(std::max(0.f, std::max(a.x0, b.x0) - std::min(a.x1, b.x1)),
                      std::max(0.f, std::max(a.y0, b.y0) - std::min(a.y1, b.y1)));
}

std::vector<const Cand *> choose_group(const sharp_pdiff_params &P, const std::vector<const Cand *> &cand, float pcx,
                                       float pcy, float sw, float sh, const Cand **best_out)
{
    std::vector<const Cand *> grp;
    if (best_out) *best_out = nullptr;
    if (cand.empty()) return grp;
    if (!P.pick) { // every candidate; the nearest one alone when their union is too wide
        Box u = cand[0]->box;
        for (const Cand *g : cand) u = box_union(u, g->box);
        if (u.w() > P.merge_max * sw || u.h() > P.merge_max * sh) {
            const Cand *best = cand[0];
            float bd = 1e30f;
            for (const Cand *g : cand) {
                const float d = std::hypot(g->box.cx() - pcx, g->box.cy() - pcy);
                if (d < bd) {
                    bd = d;
                    best = g;
                }
            }
            grp.push_back(best);
        } else grp = cand;
        return grp;
    }
    const float diag = std::hypot(sw, sh);
    const Cand *best = cand[0];
    float bs = -1.f;
    for (const Cand *g : cand) {
        const float sc = (float)g->area * g->mean_res / (1.f + std::hypot(g->box.cx() - pcx, g->box.cy() - pcy) / diag);
        if (sc > bs) {
            bs = sc;
            best = g;
        }
    }
    const float best_mass = (float)best->area * best->mean_res;
    for (const Cand *g : cand)
        if (g == best ||
            (box_gap(g->box, best->box) <= P.neigh * diag && (float)g->area * g->mean_res >= P.nmin * best_mass))
            grp.push_back(g);
    if (best_out) *best_out = best;
    return grp;
}

/* the share of the box b that lies inside the frame (0, 0, W, H) inset by t px on every side */
static float visible_share(const Box &b, float W, float H, float t)
{
    const float a = std::max(0.f, b.w()) * std::max(0.f, b.h());
    if (!(a > 0.f)) return 0.f;
    const float v = std::max(0.f, std::min(b.x1, W - t) - std::max(b.x0, t)) *
                    std::max(0.f, std::min(b.y1, H - t) - std::max(b.y0, t));
    return v / a;
}

/* the first frame edge (0 left, 1 right, 2 top, 3 bottom) that the box b lies beyond (the frame inset by t) while the
 * displacement (dx, dy) of the step points toward that edge; -1 when there is none */
static int edge_crossed(const Box &b, float W, float H, float t, float dx, float dy)
{
    if (b.x0 < t && dx < 0) return 0;
    if (b.x1 > W - t && dx > 0) return 1;
    if (b.y0 < t && dy < 0) return 2;
    if (b.y1 > H - t && dy > 0) return 3;
    return -1;
}

void TargetSet::start(const Box &seed, const std::vector<Cand> &seed_frame_blobs)
{
    Track t;
    t.box = seed;
    t.sw = t.sw0 = seed.w();
    t.sh = t.sh0 = seed.h();
    double s = 0;
    int n = 0;
    for (const Cand &b : seed_frame_blobs)
        if (b.box.cx() >= seed.x0 && b.box.cx() <= seed.x1 && b.box.cy() >= seed.y0 && b.box.cy() <= seed.y1) {
            s += b.mean_res;
            n++;
        }
    if (n) {
        t.has_avg = true;
        t.mres_avg = (float)(s / n);
    }
    tr.push_back(t);
}

std::vector<TargetStep> TargetSet::step(const std::vector<Cand> &blobs, float pan_x, float pan_y)
{
    const size_t nt = tr.size();
    std::vector<float> pcx(nt), pcy(nt), gwx(nt), gwy(nt);
    for (size_t k = 0; k < nt; k++) {
        const Track &t = tr[k];
        pcx[k] = t.box.cx() + pan_x + t.vx;
        pcy[k] = t.box.cy() + pan_y + t.vy;
        gwx[k] = t.sw * (0.5f + P.gate) * (1.f + P.gate_grow * (float)t.lost);
        gwy[k] = t.sh * (0.5f + P.gate) * (1.f + P.gate_grow * (float)t.lost);
    }
    // a blob belongs to the track whose predicted centre is nearest (max norm, in units of that track's gate), when
    // that is inside the gate
    std::vector<std::vector<const Cand *>> own(nt);
    for (const Cand &b : blobs) {
        int bk = -1;
        float bd = 1e30f;
        for (size_t k = 0; k < nt; k++) {
            const float d = std::max(std::fabs(b.box.cx() - pcx[k]) / gwx[k], std::fabs(b.box.cy() - pcy[k]) / gwy[k]);
            if (d < bd) {
                bd = d;
                bk = (int)k;
            }
        }
        if (bk >= 0 && bd <= 1.f) own[bk].push_back(&b);
    }
    std::vector<TargetStep> out;
    for (size_t k = 0; k < nt; k++) out.push_back(step_one(tr[k], own[k], pcx[k], pcy[k]));
    return out;
}

TargetStep TargetSet::step_one(Track &t, const std::vector<const Cand *> &cand, float pcx, float pcy)
{
    const bool relost = t.lost > P.lost_n; // already lost: a re-acquired measurement must look like the target
    const float ocx = t.box.cx(), ocy = t.box.cy(); // the centre before this step
    const Cand *best = nullptr;
    const std::vector<const Cand *> grp = choose_group(P, cand, pcx, pcy, t.sw, t.sh, &best);
    bool have = false;
    Box meas{0, 0, 0, 0};
    float gm = 0;
    if (!grp.empty()) {
        Box u = grp[0]->box;
        double ms = 0, ma = 0;
        for (const Cand *g : grp) {
            u = box_union(u, g->box);
            ms += (double)g->area * g->mean_res;
            ma += g->area;
        }
        gm = (float)(ms / ma);
        const float ar = u.w() * u.h() / (t.sw * t.sh);
        const float lo = relost ? P.reacq_lo : P.area_lo, hi = relost ? P.reacq_hi : P.area_hi;
        bool ok = ar >= lo && ar <= hi;
        // strength gate: the group must be about as strong as the target has been
        if (ok && P.str_frac > 0 && t.has_avg && gm < P.str_frac * t.mres_avg) ok = false;
        // after an exit a re-acquired group must lie near the edge the target left by
        if (ok && relost && P.exit_reacq > 0 && t.exit_edge >= 0) {
            const float d[4] = {u.cx(), W - u.cx(), u.cy(), H - u.cy()};
            if (d[t.exit_edge] > P.exit_reacq * std::hypot(t.sw, t.sh)) ok = false;
        }
        if (ok) {
            meas = u;
            have = true;
        }
    }
    if (!have) {
        t.lost++;
        t.vx *= P.vel_smooth;
        t.vy *= P.vel_smooth;
        t.box = {pcx - 0.5f * t.sw, pcy - 0.5f * t.sh, pcx + 0.5f * t.sw, pcy + 0.5f * t.sh};
        if (P.exit_x > 0 && !relost) { // the hold box has mostly left the frame, moving outward: the target is gone
            const int e = edge_crossed(t.box, W, H, 0.f, pcx - ocx, pcy - ocy);
            if (e >= 0 && visible_share(t.box, W, H, 0.f) < P.exit_x) {
                t.lost = std::max(t.lost, P.lost_n + 1);
                t.exit_edge = e;
            }
        }
        if (t.lost > P.lost_n) return {SHARP_PDIFF_LOST, {0, 0, 0, 0}, 0};
        return {SHARP_PDIFF_HELD, t.box, 0};
    }
    const float mcx = meas.cx(), mcy = meas.cy();
    float mw = meas.w(), mh = meas.h();
    if (P.size_cap > 0 && best) { // at most size_cap x the seed size, unless the picked blob alone is larger
        mw = std::min(mw, std::max(P.size_cap * t.sw0, best->box.w()));
        mh = std::min(mh, std::max(P.size_cap * t.sh0, best->box.h()));
    }
    const float nw = std::min(std::max(mw, P.size_lo * t.sw), P.size_hi * t.sw);
    const float nh = std::min(std::max(mh, P.size_lo * t.sh), P.size_hi * t.sh);
    t.sw = P.size_smooth * t.sw + (1.f - P.size_smooth) * nw;
    t.sh = P.size_smooth * t.sh + (1.f - P.size_smooth) * nh;
    int state = SHARP_PDIFF_OK;
    if (relost) {
        t.id++;
        state = SHARP_PDIFF_REACQ;
        t.exit_edge = -1;
    }
    t.lost = 0;
    // the pan is already inside the prediction: pcx = cx + pan + v, so the new velocity uses the measured shift
    t.vx = P.vel_smooth * t.vx + (1.f - P.vel_smooth) * (mcx - (pcx - t.vx));
    t.vy = P.vel_smooth * t.vy + (1.f - P.vel_smooth) * (mcy - (pcy - t.vy));
    t.mres_avg = t.has_avg ? (1.f - P.str_ema) * t.mres_avg + P.str_ema * gm : gm;
    t.has_avg = true;
    t.box = {mcx - 0.5f * t.sw, mcy - 0.5f * t.sh, mcx + 0.5f * t.sw, mcy + 0.5f * t.sh};
    if (P.exit_x > 0) { // edge exit: the new box sticks out of the (inset) frame in the direction of motion
        const float tol = P.exit_tol * W;
        const int e = edge_crossed(t.box, W, H, tol, pcx - ocx, pcy - ocy);
        if (e >= 0 && visible_share(t.box, W, H, tol) < P.exit_x) {
            t.lost = P.lost_n + 1;
            t.exit_edge = e;
            return {SHARP_PDIFF_LOST, {0, 0, 0, 0}, 0};
        }
    }
    return {state, t.box, (int)grp.size()};
}

} // namespace pdiffx
