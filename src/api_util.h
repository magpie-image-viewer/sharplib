/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Shared pieces of the public API modules (src/api_*.cpp): the cores' internal return codes, their mapping to
 * ic_status, and the argument checks every export makes. */
#pragma once
#include <imgcore/error.hpp>
#include <imgcore/imgcore.h>
#include <imgcore/view.hpp>

#include <cstddef>
#include <cstdint>

/* The cores return these (0 on success); the exports map them with to_status. Never visible to callers. */
#define SHARP_OK 0
#define SHARP_E_ARG -1
#define SHARP_E_NOMEM -2
#define SHARP_E_SMALL -3  /* the box is too small to measure (< 32 px a side) */
#define SHARP_E_JPEG -4   /* JPEG decode failed (or the library was built without turbojpeg) */
#define SHARP_E_IO -5     /* file could not be read */
#define SHARP_E_FORMAT -6 /* not a CR3 with an embedded JPEG (unknown or damaged layout) */
#define SHARP_E_HEVC -7   /* an HDR PQ CR3: the embedded images are HEVC, there is no full-size JPEG */
#define SHARP_E_INTERNAL -8

namespace sharp {

/* A core's return code as an ic_status. A failure also sets the calling thread's last-error message, unless the
 * code is one the caller sets a more exact message for afterwards. */
inline ic_status to_status(int rc)
{
    switch (rc) {
    case SHARP_OK: return IC_OK;
    case SHARP_E_ARG: ic::set_error("invalid argument"); return IC_E_ARG;
    case SHARP_E_NOMEM: ic::set_error("out of memory"); return IC_E_NOMEM;
    case SHARP_E_SMALL: ic::set_error("the box is too small to measure"); return IC_E_SMALL;
    case SHARP_E_JPEG: ic::set_error("JPEG decode failed"); return IC_E_DECODE;
    case SHARP_E_IO: ic::set_error("file could not be read"); return IC_E_IO;
    case SHARP_E_FORMAT: ic::set_error("not a CR3 with an embedded JPEG"); return IC_E_FORMAT;
    case SHARP_E_HEVC: ic::set_error("HDR PQ CR3: the embedded images are HEVC"); return IC_E_DECODE;
    default: ic::set_error("internal error"); return IC_E_INTERNAL;
    }
}

/* ic::ImageView::from plus the bound the cores rely on: y * stride cannot overflow for any row y < height */
template <class T> inline ic::ImageView<T> view_of(const ic_image *im, ic_layout layout)
{
    auto v = ic::ImageView<T>::from(im, layout);
    ic::require(v.stride != PTRDIFF_MIN, "image stride is too large");
    const ptrdiff_t a = v.stride < 0 ? -v.stride : v.stride;
    ic::require(a <= PTRDIFF_MAX / v.height, "image stride is too large");
    return v;
}

/* a box as the cores take it */
struct IBox {
    int v[4];
    explicit IBox(const ic_box *b) : v{b->x0, b->y0, b->x1, b->y1} {}
};

} // namespace sharp
