/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Burst subject tracking, prototype: one Crawl Tracker step at a candidate box (sharp_crawl_at).
 *
 * The Magpie Crawl Tracker (field/track.py) follows the subject by crawling it with the Region Crawler (the
 * seeded subject finder, sharp_subject_rgb_seeded) at the predicted or NCC-matched box on every frame. This
 * function does one such crawl:
 *
 *   region:  the candidate box grown by `grow` x its long side on every side, clipped to the image, and
 *            box-averaged down to at most `max_side` px on its long side;
 *   seed:    the previous frame's subject mask (the prior, any size, stretched over the candidate box),
 *            dilated by `dilate` x the box's long side, so that the crawl can grow into parts the prior
 *            missed (the seeded finder never returns pixels outside its seed's bounding box);
 *   crawl:   sharp_subject_rgb_seeded on the region with that seed;
 *   result:  the largest connected part of the crawled mask that meets the undilated prior (else the
 *            largest part), its bounding box and area in image px, how well it agrees with the prior (IoU,
 *            covered share), its mean colour and the mean colour of a ring around it, and the mask itself
 *            resampled over its bounding box to mw x mh (the next frame's prior).
 *
 * The caller decides from these numbers whether the crawl holds the subject (field/track.py). Prototype:
 * not bit-identity critical (no model features depend on it). */
#include "internal.h"
#include "subject_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

/* square dilation of a w x h byte mask by r px: a pixel is set when a set pixel lies within r of it along
 * the row (first pass) and then along the column (second pass); distances to the nearest set pixel on
 * either side, O(w h) per pass */
void dilate_sq(std::vector<uint8_t> &m, int w, int h, int r)
{
    if (r <= 0) return;
    std::vector<uint8_t> t((size_t)w * h, 0);
    std::vector<int> left(std::max(w, h));
    for (int y = 0; y < h; y++) {
        const uint8_t *s = m.data() + (size_t)y * w;
        uint8_t *d = t.data() + (size_t)y * w;
        int prev = -1000000;
        for (int x = 0; x < w; x++) {
            if (s[x]) prev = x;
            left[x] = x - prev;
        }
        prev = 1000000;
        for (int x = w - 1; x >= 0; x--) {
            if (s[x]) prev = x;
            d[x] = (left[x] <= r || prev - x <= r) ? 255 : 0;
        }
    }
    for (int x = 0; x < w; x++) {
        int prev = -1000000;
        for (int y = 0; y < h; y++) {
            if (t[(size_t)y * w + x]) prev = y;
            left[y] = y - prev;
        }
        prev = 1000000;
        for (int y = h - 1; y >= 0; y--) {
            if (t[(size_t)y * w + x]) prev = y;
            m[(size_t)y * w + x] = (left[y] <= r || prev - y <= r) ? 255 : 0;
        }
    }
}

/* 4-connected components of m (> 0); lab receives 1.. per component, returns the count */
int label(const std::vector<uint8_t> &m, int w, int h, std::vector<int> &lab)
{
    lab.assign((size_t)w * h, 0);
    std::vector<int> st;
    int n = 0;
    for (int i = 0; i < w * h; i++) {
        if (!m[i] || lab[i]) continue;
        lab[i] = ++n;
        st.push_back(i);
        while (!st.empty()) {
            int j = st.back();
            st.pop_back();
            int x = j % w, y = j / w;
            const int nb[4] = {x > 0 ? j - 1 : -1, x < w - 1 ? j + 1 : -1, y > 0 ? j - w : -1, y < h - 1 ? j + w : -1};
            for (int q : nb)
                if (q >= 0 && m[q] && !lab[q]) {
                    lab[q] = n;
                    st.push_back(q);
                }
        }
    }
    return n;
}

int crawl_at(const uint8_t *rgb, int w, int h, ptrdiff_t stride, const uint8_t *prior, int pw, int ph,
             ptrdiff_t pstride, const float box[4], float grow, float dil, int max_side, const sharp_defocus_cue *cue,
             sharp_crawl_res *out, uint8_t *mask, int mw, int mh, ptrdiff_t mstride)
{
    auto t0 = std::chrono::steady_clock::now();
    std::memset(out, 0, sizeof(*out));
    for (int i = 0; i < 4; i++)
        if (!std::isfinite(box[i])) return SHARP_E_ARG;
    if (!(grow >= 0 && grow <= 8) || !(dil >= 0 && dil <= 2) || max_side < 16 || max_side > 4096 ||
        (prior && (pw < 1 || ph < 1)) || (mask && (mw < 1 || mh < 1)))
        return SHARP_E_ARG;
    const float bw = box[2] - box[0], bh = box[3] - box[1];
    if (!(bw >= 2 && bh >= 2)) return SHARP_E_ARG;
    const float side = std::max(bw, bh), g = grow * side;
    /* region in image px, clipped */
    const int rx0 = sharp::clampf_i(std::floor(box[0] - g), 0, w), ry0 = sharp::clampf_i(std::floor(box[1] - g), 0, h);
    const int rx1 = sharp::clampf_i(std::ceil(box[2] + g), 0, w), ry1 = sharp::clampf_i(std::ceil(box[3] + g), 0, h);
    if (rx1 - rx0 < 8 || ry1 - ry0 < 8) return SHARP_E_SMALL;
    const int k = std::max(1, (int)std::ceil((double)std::max(rx1 - rx0, ry1 - ry0) / max_side));
    const int gw = (rx1 - rx0) / k, gh = (ry1 - ry0) / k;
    if (gw < 8 || gh < 8) return SHARP_E_SMALL;
    /* region image, box-averaged by k */
    std::vector<uint8_t> reg((size_t)gw * gh * 3);
    const float inv = 1.f / (k * k);
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++) {
            int s0 = 0, s1 = 0, s2 = 0;
            for (int j = 0; j < k; j++) {
                const uint8_t *r = rgb + (size_t)(ry0 + y * k + j) * stride + (size_t)(rx0 + x * k) * 3;
                for (int i = 0; i < k; i++) {
                    s0 += r[3 * i];
                    s1 += r[3 * i + 1];
                    s2 += r[3 * i + 2];
                }
            }
            uint8_t *d = reg.data() + ((size_t)y * gw + x) * 3;
            d[0] = (uint8_t)(s0 * inv + 0.5f);
            d[1] = (uint8_t)(s1 * inv + 0.5f);
            d[2] = (uint8_t)(s2 * inv + 0.5f);
        }
    /* the prior placed over the box on the region grid (nearest); NULL: the ellipse inscribed in the box */
    std::vector<uint8_t> pl((size_t)gw * gh, 0);
    const float bx0 = (box[0] - rx0) / k, by0 = (box[1] - ry0) / k, gbw = bw / k, gbh = bh / k;
    int np = 0;
    for (int y = std::max(0, (int)std::floor(by0)); y < std::min(gh, (int)std::ceil(by0 + gbh)); y++)
        for (int x = std::max(0, (int)std::floor(bx0)); x < std::min(gw, (int)std::ceil(bx0 + gbw)); x++) {
            float u = (x + 0.5f - bx0) / gbw, v = (y + 0.5f - by0) / gbh;
            if (u < 0 || v < 0 || u >= 1 || v >= 1) continue;
            bool on;
            if (prior)
                on = prior[(ptrdiff_t)std::min(ph - 1, (int)(v * ph)) * pstride + std::min(pw - 1, (int)(u * pw))] > 0;
            else on = (2 * u - 1) * (2 * u - 1) + (2 * v - 1) * (2 * v - 1) <= 1.f;
            if (on) {
                pl[(size_t)y * gw + x] = 255;
                np++;
            }
        }
    out->seed_area = (float)np * k * k;
    if (np < 4) {
        out->ms = 0;
        return SHARP_OK;
    }                  /* the prior lies (almost) outside the image */
    std::vector<uint8_t> seed = pl;
    dilate_sq(seed, gw, gh, (int)std::lround(dil * side / k));
    int sb[4] = {gw, gh, 0, 0};
    for (int y = 0; y < gh; y++)
        for (int x = 0; x < gw; x++)
            if (seed[(size_t)y * gw + x]) {
                sb[0] = std::min(sb[0], x);
                sb[1] = std::min(sb[1], y);
                sb[2] = std::max(sb[2], x + 1);
                sb[3] = std::max(sb[3], y + 1);
            }
    std::vector<uint8_t> fm((size_t)gw * gh, 0);
    sharp_subject so;
    int rc;
    if (cue && cue->map) {
        /* the cue's rectangle from frame px to region px (the whole frame when its rect is all 0) */
        sharp_defocus_cue c = *cue;
        const float *r = cue->rect;
        const bool whole = r[0] == 0 && r[1] == 0 && r[2] == 0 && r[3] == 0;
        const float fr[4] = {whole ? 0.f : r[0], whole ? 0.f : r[1], whole ? (float)w : r[2], whole ? (float)h : r[3]};
        c.rect[0] = (fr[0] - rx0) / k;
        c.rect[1] = (fr[1] - ry0) / k;
        c.rect[2] = (fr[2] - rx0) / k;
        c.rect[3] = (fr[3] - ry0) / k;
        if (c.rect[0] == 0 && c.rect[1] == 0 && c.rect[2] == 0 && c.rect[3] == 0) c.rect[2] = c.rect[3] = -1;
        rc = sharp::subject_dfx(reg.data(), gw, gh, (ptrdiff_t)gw * 3, sb, seed.data(), &c, &so, fm.data(), nullptr);
    } else {
        rc = sharp::subject_run(reg.data(), gw, gh, (ptrdiff_t)gw * 3, sb, seed.data(), nullptr, &so, fm.data(),
                                nullptr, nullptr);
    }
    if (rc != SHARP_OK) return rc;
    out->conf = so.conf;
    if (so.conf > 0) {
        std::vector<int> lab;
        int n = label(fm, gw, gh, lab);
        std::vector<int> sz(n + 1, 0), ov(n + 1, 0);
        for (int i = 0; i < gw * gh; i++)
            if (lab[i]) {
                sz[lab[i]]++;
                if (pl[i]) ov[lab[i]]++;
            }
        int best = 0;
        for (int c = 1; c <= n; c++)
            if (!best || ov[c] > ov[best] || (ov[c] == ov[best] && sz[c] > sz[best])) best = c;
        int bb[4] = {gw, gh, 0, 0}, area = 0, inter = 0;
        double c0 = 0, c1 = 0, c2 = 0;
        for (int y = 0; y < gh; y++)
            for (int x = 0; x < gw; x++) {
                size_t i = (size_t)y * gw + x;
                fm[i] = best && lab[i] == best ? 255 : 0;
                if (!fm[i]) continue;
                area++;
                if (pl[i]) inter++;
                bb[0] = std::min(bb[0], x);
                bb[1] = std::min(bb[1], y);
                bb[2] = std::max(bb[2], x + 1);
                bb[3] = std::max(bb[3], y + 1);
                c0 += reg[3 * i];
                c1 += reg[3 * i + 1];
                c2 += reg[3 * i + 2];
            }
        if (area > 0) {
            out->box[0] = (float)(rx0 + bb[0] * k);
            out->box[1] = (float)(ry0 + bb[1] * k);
            out->box[2] = (float)(rx0 + bb[2] * k);
            out->box[3] = (float)(ry0 + bb[3] * k);
            out->area = (float)area * k * k;
            out->iou = (float)inter / (float)(area + np - inter);
            out->cover = (float)inter / (float)np;
            out->rgb[0] = (float)(c0 / area);
            out->rgb[1] = (float)(c1 / area);
            out->rgb[2] = (float)(c2 / area);
            /* ring: the mask's bounding box grown by a quarter of its long side, outside the mask */
            int rg = std::max(1, (int)std::lround(0.25 * std::max(bb[2] - bb[0], bb[3] - bb[1])));
            double r0 = 0, r1 = 0, r2 = 0;
            int nr = 0;
            for (int y = std::max(0, bb[1] - rg); y < std::min(gh, bb[3] + rg); y++)
                for (int x = std::max(0, bb[0] - rg); x < std::min(gw, bb[2] + rg); x++) {
                    size_t i = (size_t)y * gw + x;
                    if (fm[i]) continue;
                    r0 += reg[3 * i];
                    r1 += reg[3 * i + 1];
                    r2 += reg[3 * i + 2];
                    nr++;
                }
            if (nr) {
                out->ring[0] = (float)(r0 / nr);
                out->ring[1] = (float)(r1 / nr);
                out->ring[2] = (float)(r2 / nr);
            }
            if (mask)
                for (int y = 0; y < mh; y++)
                    for (int x = 0; x < mw; x++) {
                        int sx = bb[0] + std::min(bb[2] - bb[0] - 1, (int)((x + 0.5f) * (bb[2] - bb[0]) / mw));
                        int sy = bb[1] + std::min(bb[3] - bb[1] - 1, (int)((y + 0.5f) * (bb[3] - bb[1]) / mh));
                        mask[(ptrdiff_t)y * mstride + x] = fm[(size_t)sy * gw + sx];
                    }
        } else {
            out->conf = 0;
        }
    }
    out->ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}

} // namespace

/* the crawl's images: the RGB frame (a positive stride), an optional prior and an optional output mask (grey u8) */
static ic_status crawl_api(const ic_image *rgb, const ic_image *prior, const float box[4], float grow, float dilate,
                           int32_t max_side, const sharp_defocus_cue *cue, sharp_crawl_res *out, const ic_image *mask)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(rgb && box && out, "null argument");
        const auto v = sharp::view_of<const uint8_t>(rgb, IC_RGB8);
        ic::require(v.stride > 0, "the stride of an RGB image must be positive");
        ic::ImageView<const uint8_t> pv{}, mv{};
        if (prior) pv = sharp::view_of<const uint8_t>(prior, IC_GREY);
        ic::ImageView<uint8_t> mo{};
        if (mask) mo = sharp::view_of<uint8_t>(mask, IC_GREY);
        return sharp::to_status(crawl_at(v.data, v.width, v.height, v.stride, prior ? pv.data : nullptr, pv.width,
                                         pv.height, pv.stride, box, grow, dilate, max_side, cue, out,
                                         mask ? mo.data : nullptr, mo.width, mo.height, mo.stride));
    });
}

extern "C" SHARP_API ic_status sharp_crawl_at(const ic_image *rgb, const ic_image *prior, const float box[4],
                                              float grow, float dilate, int32_t max_side, sharp_crawl_res *out,
                                              const ic_image *mask)
{ return crawl_api(rgb, prior, box, grow, dilate, max_side, nullptr, out, mask); }

extern "C" SHARP_API int sharp_crawl_at_dfx(const uint8_t *rgb, int width, int height, ptrdiff_t stride,
                                            const uint8_t *prior, int pw, int ph, const float box[4], float grow,
                                            float dilate, int max_side, const sharp_defocus_cue *cue,
                                            sharp_crawl_res *out, uint8_t *mask, int mw, int mh)
{
    if (!sharp::image_ok(rgb, width, height, stride, 3) || stride <= 0 || !box || !out) return SHARP_E_ARG;
    return sharp::api_guard([&] {
        return crawl_at(rgb, width, height, stride, prior, pw, ph, pw, box, grow, dilate, max_side, cue, out, mask, mw,
                        mh, mw);
    });
}
