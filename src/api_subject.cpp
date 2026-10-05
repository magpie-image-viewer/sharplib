/* SPDX-License-Identifier: GPL-3.0-or-later */
/* C exports of the subject finders. */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "subject_internal.h"
#include <cmath>
#include <cstring>

/* C ABI argument check of the subject finders' RGB image: unlike the grey measurements, only a positive
 * (top-down) row stride of at least 3 * width bytes is accepted */
bool sharp::subject_image_ok(const uint8_t *rgb, int width, int height, ptrdiff_t stride)
{ return sharp::image_ok(rgb, width, height, stride, 3) && stride > 0; }

extern "C" SHARP_API int sharp_subject_rgb(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                           const int box[4], sharp_subject *out, uint8_t *mask)
{
    if (!sharp::subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard([&] {
        return sharp::subject_run(rgb, width, height, stride, box, nullptr, nullptr, out, mask, nullptr, nullptr);
    });
}

extern "C" SHARP_API int sharp_subject_rgb_seeded(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                                  const int box[4], const uint8_t *seed, sharp_subject *out,
                                                  uint8_t *mask)
{
    if (!sharp::subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard([&] {
        return sharp::subject_run(rgb, width, height, stride, box, seed, nullptr, out, mask, nullptr, nullptr);
    });
}

extern "C" SHARP_API int sharp_subject_rgb_hybrid(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                                  const int box[4], const uint8_t *seed, const uint8_t *cam,
                                                  sharp_subject *out, uint8_t *mask, int *how)
{
    if (how) *how = 0;
    if (!sharp::subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard(
        [&] { return sharp::subject_run(rgb, width, height, stride, box, seed, cam, out, mask, nullptr, how); });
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
        for (int i = 0; i < sharp::NFEAT; i++) feat[i] = NAN;
    if (!sharp::subject_image_ok(rgb, width, height, stride) || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard([&] {
        return sharp::subject_run(rgb, width, height, stride, box, nullptr, nullptr, out, mask, feat, nullptr);
    });
}
#endif
