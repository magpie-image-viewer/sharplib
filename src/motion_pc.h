/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Phase-correlation helpers shared by Block Vectors (motion.cpp) and Point Trails (klt_core.cpp). */
#pragma once
#include <cstddef>
#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

#include <imgcore/pool.hpp>

namespace sharp_motion {

struct Peak {
    int dx, dy;
};

/* a sub-pixel peak of a phase-correlation surface: the shift dx, dy of the content from A to B, in px, and its z-score */
struct SubPeak {
    float dx, dy, z;
};

/* the spectrum of a frame prepared for phase correlation (mean removed, Hann window, r2c transform). F points at
 * memory the caller owns when the spectrum comes from pc_spectrum_into, and into the calling thread's MotionScratch
 * (valid only until the next call on that thread) when it comes from pc_spectrum */
struct Spectrum {
    int w = 0, h = 0;
    std::complex<float> *F = nullptr; // h x (w / 2 + 1)
    std::complex<float> *data() { return F; }
    const std::complex<float> *data() const { return F; }
    size_t size() const { return (size_t)h * ((size_t)w / 2 + 1); }
};

/* reusable thread-local scratch arena with amortized capacity for motion phase correlation */
template <typename T> struct MotionBuffer {
    std::unique_ptr<T[]> p;
    size_t cap = 0;
    T *get(size_t n)
    {
        if (cap < n) {
            p.reset();
            cap = 0;
            p.reset(new T[n]);
            cap = n;
        }
        return p.get();
    }
    void reset()
    {
        p.reset();
        cap = 0;
    }
};

struct MotionScratch {
    MotionBuffer<float> spatial; // a in pc_spectrum
    MotionBuffer<std::complex<float>> spec[2]; // spectrum buffers (ping-pong / A & B)
    MotionBuffer<std::complex<float>> cross; // R in pc_surface
    MotionBuffer<float> surface; // c in pc_surface / pc_peaks
    MotionBuffer<float> peak_buf; // cs in pc_peaks_sub
    MotionBuffer<float> hx, hy; // Hann window buffers in pc_spectrum
    MotionBuffer<float> part; // task max buffer in pc_surface

    int spec_slot = 0;

    std::complex<float> *get_spec(size_t n, int slot = -1)
    {
        if (slot < 0) {
            slot = spec_slot;
            spec_slot = (spec_slot + 1) % 2;
        }
        return spec[slot % 2].get(n);
    }
    /* frees every buffer when the capacity held is above keep_bytes (default 16 MB) in total; a call with a small
     * frame keeps its buffers (the speed-up of the arena), a call with a large frame gives its memory back */
    void trim(size_t keep_bytes = (size_t)16 << 20)
    {
        const size_t held = spatial.cap * sizeof(float) +
                            (spec[0].cap + spec[1].cap + cross.cap) * sizeof(std::complex<float>) +
                            (surface.cap + peak_buf.cap + hx.cap + hy.cap + part.cap) * sizeof(float);
        if (held <= keep_bytes) return;
        spatial.reset();
        spec[0].reset();
        spec[1].reset();
        cross.reset();
        surface.reset();
        peak_buf.reset();
        hx.reset();
        hy.reset();
        part.reset();
    }
};

MotionScratch &motion_scratch();

/* w2 x h2 floats: the 2 x 2 mean of a uint8 grey image (row stride `stride` bytes, may be negative) */
std::vector<float> reduce2(const uint8_t *a, ptrdiff_t stride, int w2, int h2);

/* the k strongest separated peaks (13 x 13 px apart) of the phase correlation of A and B (w x h floats,
 * Hann window): the shift dx, dy of the content from A to B, in px, best first */
std::vector<Peak> pc_peaks(const std::vector<float> &A, const std::vector<float> &B, int w, int h, int k);

/* the spectrum of A (w x h floats). pool (optional): the windowing and the transform run on its workers (the result
 * is the same); total (optional): the exact sum of A when the caller knows it, which saves the sequential sum;
 * slot (optional): explicit spectrum buffer slot (0 or 1) in MotionScratch (-1 for auto-toggle) */
Spectrum pc_spectrum(const std::vector<float> &A, int w, int h, ic::Pool *pool = nullptr, const double *total = nullptr,
                     int slot = -1);
Spectrum pc_spectrum(const float *A, int w, int h, ic::Pool *pool = nullptr, const double *total = nullptr,
                     int slot = -1);

/* as pc_spectrum, into dst (h x (w / 2 + 1) complex values owned by the caller, which stay valid as long as the caller
 * keeps them: a session that holds a spectrum between calls uses this, so no other call on the thread can touch it) */
Spectrum pc_spectrum_into(const std::vector<float> &A, int w, int h, ic::Pool *pool, const double *total,
                          std::complex<float> *dst);

/* the phase-correlation surface (h x w floats) of two spectra of one size; the cross spectrum is divided by
 * |cross| + eps_abs + eps_rel x max |cross|. out (optional): if non-null, writes directly to out without heap
 * allocation */
std::vector<float> pc_surface(const Spectrum &A, const Spectrum &B, float eps_abs, float eps_rel,
                              ic::Pool *pool = nullptr, float *out = nullptr);

/* the k strongest separated peaks of a surface from pc_surface, sub-pixel, best first (fewer when the surface is
 * exhausted) */
std::vector<SubPeak> pc_peaks_sub(const std::vector<float> &c, int w, int h, int k);
std::vector<SubPeak> pc_peaks_sub(const float *c, int w, int h, int k);

} // namespace sharp_motion
