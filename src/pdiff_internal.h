/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared declarations of the Pan Diff Blobs modules (pdiff_core.cpp, api_pdiff.cpp): the detector state and the types
 * of its members. */
#pragma once
#include "motion_pc.h"
#include <imgcore/pool.hpp>
#include "pdiff_assoc.h"
#include "sharp.h"
#include "api_util.h"
#include <cstdint>
#include <memory>
#include <vector>

using pdiffx::Box;
using pdiffx::Cand;

namespace pdiffcore {


/* the scratch memory of one worker */
struct Scratch {
    std::vector<float> a, b, c; // row and band buffers
    std::vector<int> cnt;
    std::vector<uint32_t> hist;
};

struct Chroma {
    const uint8_t *cb = nullptr, *cr = nullptr;
    int cw = 0, ch = 0;
    ptrdiff_t cs = 0;
};

} // namespace pdiffcore

using pdiffcore::Chroma;
using pdiffcore::Scratch;

struct sharp_pdiff {
    sharp_pdiff_params P;
    int W = 0, H = 0, pw = 0, ph = 0, nframes = 0;
    bool finished = false;
    struct Seed {
        int frame;
        Box box;
    };
    std::vector<Seed> seeds;
    // per-frame working state
    // the spectra of the last two pan frames live in memory the session owns (ping-pong by frame parity): the
    // thread-local MotionScratch is shared by every session and call on a thread, so it cannot hold them between pushes
    sharp_motion::MotionBuffer<std::complex<float>> spec_buf[2];
    sharp_motion::Spectrum spec_prev;
    std::vector<float> bp, bt, R, sub, dev, pan_a;
    // the worker pool (made by the first push, from `threads`) and its scratch memory
    int threads = 0; // sharp_pdiff_threads: 0 = auto
    std::unique_ptr<ic::Pool> pool;
    std::vector<Scratch> scr;
    void ensure_pool();
    // results
    std::vector<sharp_pdiff_frame> frames;
    std::vector<std::vector<Cand>> cands;
    std::vector<std::vector<uint8_t>> maps;
    std::vector<std::vector<float>> resid;
    std::vector<sharp_pdiff_blob> blobs;
    std::vector<sharp_pdiff_target> target;
    int map_w = 0, map_h = 0;
    float ms_pan = 0, ms_resid = 0, ms_blobs = 0, ms_assoc = 0;

    int push(const uint8_t *grey, ptrdiff_t stride, const Chroma &cc);
    int finish();
    void analyse(int f, const float *cur, const float *prev, float sx, float sy, bool use, const Chroma &cc);
    void blobs_stage(int f, bool use, const Chroma &cc);
    void hold_chroma(const Chroma &cc);
    Chroma held() const;
    std::vector<float> Rf; // min3: the residual of frame nframes - 1 against its predecessor, until its successor comes
    std::vector<uint8_t> hcb, hcr; // min3: the chroma planes of that frame
    int hw = 0, hh = 0;
    std::vector<uint8_t> c0cb, c0cr; // chroma planes of frame 0, until frame 1 gives it its residual
    int c0w = 0, c0h = 0;
};
