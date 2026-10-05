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

/* the RGB image of a subject finder call, checked: IC_RGB8, a positive stride; pixels counted by the core */
static ic::ImageView<const uint8_t> subject_view(const ic_image *rgb)
{
    auto v = sharp::view_of<const uint8_t>(rgb, IC_RGB8);
    ic::require(v.stride > 0, "the stride of an RGB image must be positive");
    return v;
}

extern "C" SHARP_API ic_status sharp_subject_rgb(const ic_image *rgb, const ic_box *box, sharp_subject *out,
                                                 uint8_t *mask)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        auto v = subject_view(rgb);
        const sharp::IBox b(box);
        return sharp::to_status(sharp::subject_run(v.data, v.width, v.height, v.stride, b.v, nullptr, nullptr, out,
                                                   mask, nullptr, nullptr));
    });
}

extern "C" SHARP_API ic_status sharp_subject_rgb_seeded(const ic_image *rgb, const ic_box *box, const uint8_t *seed,
                                                        sharp_subject *out, uint8_t *mask)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        auto v = subject_view(rgb);
        const sharp::IBox b(box);
        return sharp::to_status(
            sharp::subject_run(v.data, v.width, v.height, v.stride, b.v, seed, nullptr, out, mask, nullptr, nullptr));
    });
}

extern "C" SHARP_API ic_status sharp_subject_rgb_hybrid(const ic_image *rgb, const ic_box *box, const uint8_t *seed,
                                                        const uint8_t *cam, sharp_subject *out, uint8_t *mask,
                                                        int32_t *how)
{
    if (how) *how = 0;
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        auto v = subject_view(rgb);
        const sharp::IBox b(box);
        int h = 0;
        const int rc = sharp::subject_run(v.data, v.width, v.height, v.stride, b.v, seed, cam, out, mask, nullptr, &h);
        if (how) *how = h;
        return sharp::to_status(rc);
    });
}

extern "C" SHARP_API ic_status sharp_defocus_cue_default(sharp_defocus_cue *c)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(c, "null argument");
        std::memset(c, 0, sizeof(*c));
        c->w = 5.0f;
        c->a = 1.0f;
        c->pw = 0.3f;
        c->lo = 0.7f;
        c->hi = 25.0f;
        c->flat = 0.5f;
        c->margin = 0.4f;
        c->found = 0.7f;
        return IC_OK;
    });
}

extern "C" SHARP_API ic_status sharp_subject_dfx_rgb(const ic_image *rgb, const ic_box *box, const uint8_t *seed,
                                                     const sharp_defocus_cue *cue, sharp_subject *out, uint8_t *mask,
                                                     int32_t *how)
{
    if (how) *how = 0;
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        auto v = subject_view(rgb);
        const sharp::IBox b(box);
        int h = 0;
        const int rc = sharp::subject_dfx(v.data, v.width, v.height, v.stride, b.v, seed, cue, out, mask, &h);
        if (how) *how = h;
        return sharp::to_status(rc);
    });
}

#ifdef SHARP_SUBJ_TUNE
extern "C" SHARP_API ic_status sharp_subject_rgb_feat(const ic_image *rgb, const ic_box *box, sharp_subject *out,
                                                      uint8_t *mask, float *feat)
{
    if (feat)
        for (int i = 0; i < sharp::NFEAT; i++) feat[i] = NAN;
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        auto v = subject_view(rgb);
        const sharp::IBox b(box);
        return sharp::to_status(
            sharp::subject_run(v.data, v.width, v.height, v.stride, b.v, nullptr, nullptr, out, mask, feat, nullptr));
    });
}
#endif
