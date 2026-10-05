/* SPDX-License-Identifier: GPL-3.0-or-later */
/* The subject finder with the Defocus Cue (sharp_subject_dfx_rgb without the exception guard). */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "subject_internal.h"
#include <algorithm>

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
