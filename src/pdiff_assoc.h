/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The association half of Pan Diff Blobs (src/pdiff_core.cpp): gating, constant-velocity prediction, ids for all blobs
 * and the target track. Kept apart from the pixel stages so the gate can change without touching them. Every
 * tunable is a field of sharp_pdiff_params (include/sharp.h); nothing here reads a pixel. */
#pragma once
#include "sharp.h"

#include <vector>

namespace pdiffx {

struct Box {
    float x0, y0, x1, y1;
    float cx() const { return 0.5f * (x0 + x1); }
    float cy() const { return 0.5f * (y0 + y1); }
    float w() const { return x1 - x0; }
    float h() const { return y1 - y0; }
};

/* one blob of one frame, as the pixel stages deliver it */
struct Cand {
    Box box;
    int area = 0; // cells
    float mean_res = 0;
    float cx = 0, cy = 0; // centroid of the cells
    bool has_feat = false;
    float feat[SHARP_PDIFF_FEAT] = {0, 0};
};

/* ---- the gate -------------------------------------------------------------------------------------------- */

/* appearance hook: how far apart (grey levels) the appearance of a blob and of a track is; 0 when either has no
 * feature. The only place the colour feature enters; replace the body to change the metric. */
float appearance_gap(bool has_a, const float *fa, bool has_b, const float *fb);

/* the gate: a blob is a candidate for a track predicted at (pcx, pcy) with half-widths (gwx, gwy), and its
 * appearance, when feat_gate > 0, is near the track's */
bool gate_accepts(const Cand &b, float pcx, float pcy, float gwx, float gwy, float feat_gate, bool has_feat,
                  const float *feat);

/* ---- ids for all blobs ------------------------------------------------------------------------------------- */

/* A constant-velocity track per id. step() is called once per frame in order with the pan from the previous
 * frame; it gives every blob of the frame an id (a new one when no track claims it), the track's age and its
 * image velocity. Candidate pairs inside the gate are taken greedily by normalised distance. */
class BlobIds {
  public:
    explicit BlobIds(const sharp_pdiff_params &p) : P(p) {}
    void step(float pan_x, float pan_y, const std::vector<Cand> &blobs, std::vector<int> &id, std::vector<int> &age,
              std::vector<float> &vx, std::vector<float> &vy);

  private:
    struct Tr {
        int id;
        Box box;
        float vx, vy; // pan-compensated velocity
        int missed; // frames since a blob
        int age;
        bool has_feat;
        float feat[SHARP_PDIFF_FEAT];
    };
    sharp_pdiff_params P;
    std::vector<Tr> tr;
    int next = 1;
};

/* ---- the target tracks ------------------------------------------------------------------------------------ */

struct TargetStep {
    int state; // SHARP_PDIFF_OK / HELD / LOST / REACQ
    Box box; // all 0 when lost
    int nmerge;
};

/* One target: a box with a size, a pan-compensated velocity, an id and the running mean residual. */
struct Track {
    Box box;
    float vx = 0, vy = 0, sw = 0, sh = 0;
    int id = 1;
    int lost = 0; // misses in a row
    bool has_avg = false;
    float mres_avg = 0;
    float sw0 = 0, sh0 = 0; // the seed size (the reference of the size cap)
    int exit_edge = -1; // the frame edge (0 left, 1 right, 2 top, 3 bottom) the target left by, -1 none
};

/* The gate and the choice of the measurement of one track: from the candidates (blobs inside the gate) the group that
 * forms the measurement (pick = 1: the best-scoring blob plus those near it whose mass, area x mean residual, is at
 * least nmin x the best one's; pick = 0: all, or the nearest when their union is too wide). *best_out gets the
 * best-scoring blob (pick = 1), else nullptr. */
std::vector<const Cand *> choose_group(const sharp_pdiff_params &P, const std::vector<const Cand *> &cand, float pcx,
                                       float pcy, float sw, float sh, const Cand **best_out);

/* The tracks of a burst, stepped together so that a blob belongs to one track only. start() adds a track (seeded at
 * a box with the mean residual of the blobs of its seed frame inside the box); step() gets the blobs of the next
 * frame in the direction of tracking and the pan from the frame before to this one (the caller negates the pan
 * when it tracks backward in time) and returns one TargetStep per track in the order of start(). */
class TargetSet {
  public:
    TargetSet(const sharp_pdiff_params &p, int width, int height) : P(p), W((float)width), H((float)height) {}
    void start(const Box &seed, const std::vector<Cand> &seed_frame_blobs);
    std::vector<TargetStep> step(const std::vector<Cand> &blobs, float pan_x, float pan_y);
    int size() const { return (int)tr.size(); }
    int id(int k) const { return tr[k].id; }

  private:
    TargetStep step_one(Track &t, const std::vector<const Cand *> &cand, float pcx, float pcy);
    sharp_pdiff_params P;
    float W, H; // the frame, input px (the edge exit rules)
    std::vector<Track> tr;
};

} // namespace pdiffx
