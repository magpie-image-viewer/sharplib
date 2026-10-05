/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Mask-aware features (Subject mode). */
#define SHARP_BUILD 1
#include "sharp.h"
#include "api_util.h"
#include "internal.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace sharp {

/* ------------------------------------------------------------------ mask-aware features (Subject mode) */

static float median_of(std::vector<float> &v)
{
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const size_t k = v.size();
    return k % 2 ? v[k / 2] : 0.5f * (v[k / 2 - 1] + v[k / 2]);
}

/* the value at which the cumulative weight reaches q of the total (the kernel's weighted_quantile) */
static float weighted_q(std::vector<std::pair<float, float>> &sw, double q)
{
    if (sw.empty()) return NAN;
    std::sort(sw.begin(), sw.end(),
              [](const std::pair<float, float> &a, const std::pair<float, float> &b) { return a.first < b.first; });
    double tot = 0.0, acc = 0.0;
    for (auto &p : sw) tot += p.second;
    for (auto &p : sw) {
        acc += p.second;
        if (acc / tot >= q) return p.first;
    }
    return sw.back().first;
}

/* The mask call's geometry: bx = the band's bounding box in crop pixels, R = the crop region in image
 * pixels (even origin), band = the (W/2) x (H/2) half-res band map of the crop. A half-res sample is in
 * the band when a mask pixel lies within 8 px (square) of one of its 2 x 2 pixels, that is when one of
 * the 9 x 9 half-res blocks around it holds a mask pixel. Returns false when the band's bounding box is
 * under MIN_BOX a side. */
static bool mask_region(const uint8_t *mask, int width, int height, int dil, int R[4], int bx[4],
                        std::vector<uint8_t> &band)
{
    int mx0 = width, my0 = height, mx1 = 0, my1 = 0;
    double cnt = 0.0;
    for (int y = 0; y < height; y++) {
        const uint8_t *row = mask + (size_t)y * width;
        int a = 0;
        /* skip empty 8-byte words quickly */
        while (a + 8 <= width) {
            uint64_t v;
            memcpy(&v, row + a, 8);
            if (v) break;
            a += 8;
        }
        while (a < width && !row[a]) a++;
        if (a >= width) continue;
        int b = width - 1;
        while (b > a && !row[b]) b--;
        mx0 = std::min(mx0, a);
        mx1 = std::max(mx1, b + 1);
        my0 = std::min(my0, y);
        my1 = y + 1;
        long rc = 0;
        for (int x = a; x <= b; x++)
            if (row[x]) rc++;
        cnt += (double)rc;
    }
    if (cnt == 0.0) return false;
    /* the band's bounding box: the whole mask, dilated, clipped to the image (no size cap) */
    const double b0 = mx0 - dil, b1 = my0 - dil, b2 = mx1 + dil, b3 = my1 + dil;
    int b[4];
    b[0] = clampi((int)std::lround(b0), 0, width);
    b[2] = clampi((int)std::lround(b2), 0, width);
    b[1] = clampi((int)std::lround(b1), 0, height);
    b[3] = clampi((int)std::lround(b3), 0, height);
    if (b[2] - b[0] < MIN_BOX || b[3] - b[1] < MIN_BOX) return false;
    R[0] = std::max(0, b[0] - MARGIN) & ~1;
    R[1] = std::max(0, b[1] - MARGIN) & ~1;
    R[2] = std::min(width, b[2] + MARGIN);
    R[3] = std::min(height, b[3] + MARGIN);
    bx[0] = b[0] - R[0];
    bx[1] = b[1] - R[1];
    bx[2] = b[2] - R[0];
    bx[3] = b[3] - R[1];
    /* block-any map over the crop's half-res samples extended by rb blocks on each side, clipped to the image */
    const int W = R[2] - R[0], H = R[3] - R[1], w = W / 2, h = H / 2;
    const int rb = (dil + 1) / 2;
    const int ew = w + 2 * rb, eh = h + 2 * rb;
    std::vector<uint8_t> any((size_t)ew * eh, 0), rowd((size_t)ew * eh, 0);
    for (int ey = 0; ey < eh; ey++) {
        const int py = R[1] + 2 * (ey - rb);
        for (int dy = 0; dy < 2; dy++) {
            const int yy = py + dy;
            if (yy < 0 || yy >= height) continue;
            const uint8_t *row = mask + (size_t)yy * width;
            uint8_t *ar = any.data() + (size_t)ey * ew;
            for (int ex = 0; ex < ew; ex++) {
                const int xx = R[0] + 2 * (ex - rb);
                if ((xx >= 0 && xx < width && row[xx]) || (xx + 1 >= 0 && xx + 1 < width && row[xx + 1])) ar[ex] = 1;
            }
        }
    }
    /* separable (2 rb + 1)-block dilation: running counts along rows, then along columns */
    const int k = 2 * rb + 1;
    for (int ey = 0; ey < eh; ey++) {
        const uint8_t *a = any.data() + (size_t)ey * ew;
        uint8_t *o = rowd.data() + (size_t)ey * ew;
        int run = 0;
        for (int ex = 0; ex < ew + rb; ex++) {
            if (ex < ew) run += a[ex];
            if (ex - k >= 0) run -= a[ex - k];
            if (ex - rb >= 0) o[ex - rb] = run > 0;
        }
    }
    band.assign((size_t)w * h, 0);
    for (int x = 0; x < w; x++) {
        const int ex = x + rb;
        int run = 0;
        for (int ey = 0; ey < h + 2 * rb; ey++) {
            run += rowd[(size_t)ey * ew + ex];
            if (ey - k >= 0) run -= rowd[(size_t)(ey - k) * ew + ex];
            if (ey - 2 * rb >= 0) band[(size_t)(ey - 2 * rb) * w + x] = run > 0;
        }
    }
    return true;
}

static void init_subject_features(sharp_subject_features *o)
{
    memset(o, 0, sizeof *o);
    o->es_c50_best = o->es_n50_best = o->ob_q25_best = NAN;
    o->es_c50_all = o->es_n50_all = o->ob_q25_all = NAN;
    for (int i = 0; i < 4; i++) o->zone[i] = -1;
}

/* the subject features from the kernel's box features f on the band and its capture mc; R: crop origin.
 * keep (one per mc.tiles, or NULL = all) and pkeep (one per mc.points, or NULL = all): the tiles and
 * outline points left after occluder rejection; with them the *_all features are recomputed from the
 * capture (the kernel's own box features use every tile and point). */
static void mask_features(const Features &f, const MaskCapture &mc, const Params &P, const int R[4],
                          sharp_subject_features *o, const std::vector<uint8_t> *keep = nullptr,
                          const std::vector<uint8_t> *pkeep = nullptr)
{
    auto kept = [&](size_t i) { return !keep || (*keep)[i]; };
    auto pkept = [&](size_t i) { return !pkeep || (*pkeep)[i]; };
    o->tiles_total = mc.tiles_cov_max;
    if (!keep && !pkeep) {
        o->es_c50_all = f.es_c50;
        o->es_n50_all = f.es_n50;
        o->ob_q25_all = f.ob_q25;
        o->tiles_q = f.tiles_c;
    } else {
        double sc = 0.0, sn = 0.0;
        int kc = 0, kn = 0, tq = 0;
        std::vector<float> vc, vn;
        for (int g = 0; g < mc.n_grid; g++) {
            vc.clear();
            vn.clear();
            for (size_t i = 0; i < mc.tiles.size(); i++) {
                const MaskTile &t = mc.tiles[i];
                if (t.grid != g || !kept(i)) continue;
                if (std::isfinite(t.es_c)) vc.push_back(t.es_c);
                if (std::isfinite(t.es_n)) vn.push_back(t.es_n);
            }
            tq = std::max(tq, (int)vc.size());
            if (!vc.empty()) {
                sc += median_of(vc);
                kc++;
            }
            if (!vn.empty()) {
                sn += median_of(vn);
                kn++;
            }
        }
        o->es_c50_all = kc ? (float)(sc / kc) : NAN;
        o->es_n50_all = kn ? (float)(sn / kn) : NAN;
        o->tiles_q = tq;
        std::vector<std::pair<float, float>> sw;
        int cand = 0;
        for (size_t i = 0; i < mc.points.size(); i++) {
            if (!pkept(i)) continue;
            cand++;
            if (mc.points[i].pass) sw.emplace_back(mc.points[i].sigma, mc.points[i].weight);
        }
        o->ob_q25_all = cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n ? weighted_q(sw, 0.25) : NAN;
    }
    const int Z = std::max(1, P.mask_zone);
    double sc = 0.0, sn = 0.0;
    int kc = 0, kn = 0;
    float best = -INFINITY;
    int zr[4] = {-1, -1, -1, -1};
    std::vector<float> vc, vn;
    for (int g = 0; g < mc.n_grid; g++) {
        /* this grid's tiles on their lattice */
        int nx = 0, ny = 0;
        for (const MaskTile &t : mc.tiles)
            if (t.grid == g) {
                nx = std::max(nx, t.ix + 1);
                ny = std::max(ny, t.iy + 1);
            }
        if (!nx) continue;
        std::vector<int> at((size_t)nx * ny, -1);
        for (size_t i = 0; i < mc.tiles.size(); i++)
            if (mc.tiles[i].grid == g) at[(size_t)mc.tiles[i].iy * nx + mc.tiles[i].ix] = (int)i;
        const int zx = std::min(Z, nx), zy = std::min(Z, ny), need = (zx * zy + 1) / 2;
        float gbest = -INFINITY, gbest_n = NAN;
        int gz[4] = {0, 0, 0, 0};
        for (int ay = 0; ay + zy <= ny; ay++)
            for (int ax = 0; ax + zx <= nx; ax++) {
                vc.clear();
                vn.clear();
                int r[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
                for (int yy = ay; yy < ay + zy; yy++)
                    for (int xx = ax; xx < ax + zx; xx++) {
                        const int i = at[(size_t)yy * nx + xx];
                        if (i < 0 || !kept((size_t)i)) continue;
                        const MaskTile &t = mc.tiles[(size_t)i];
                        if (std::isfinite(t.es_c)) vc.push_back(t.es_c);
                        if (std::isfinite(t.es_n)) vn.push_back(t.es_n);
                        r[0] = std::min(r[0], t.x0);
                        r[1] = std::min(r[1], t.y0);
                        r[2] = std::max(r[2], t.x1);
                        r[3] = std::max(r[3], t.y1);
                    }
                if ((int)vc.size() < need) continue;
                const float v = median_of(vc);
                if (v > gbest) {
                    gbest = v;
                    gbest_n = median_of(vn);
                    memcpy(gz, r, sizeof gz);
                }
            }
        if (!(gbest > -INFINITY)) continue;
        sc += gbest;
        kc++;
        if (std::isfinite(gbest_n)) {
            sn += gbest_n;
            kn++;
        }
        if (gbest > best) {
            best = gbest;
            memcpy(zr, gz, sizeof zr);
        }
    }
    if (kc) o->es_c50_best = (float)(sc / kc);
    if (kn) o->es_n50_best = (float)(sn / kn);
    if (zr[0] >= 0) {
        std::vector<std::pair<float, float>> sw;
        int cand = 0;
        for (size_t i = 0; i < mc.points.size(); i++) {
            const MaskPoint &p = mc.points[i];
            if (p.x < zr[0] || p.x >= zr[2] || p.y < zr[1] || p.y >= zr[3] || !pkept(i)) continue;
            cand++;
            if (p.pass) sw.emplace_back(p.sigma, p.weight);
        }
        if (cand >= P.ob_min_cand && (int)sw.size() >= P.ob_min_n) o->ob_q25_best = weighted_q(sw, 0.25);
        o->zone[0] = zr[0] + R[0];
        o->zone[1] = zr[1] + R[1];
        o->zone[2] = zr[2] + R[0];
        o->zone[3] = zr[3] + R[1];
    }
}

/* half-res block-any map (w x h) of a full-res width x height mask over the crop R: a sample is set when
 * one of its 2 x 2 pixels is */
static void half_any(const uint8_t *mask, int width, int height, const int R[4], int w, int h,
                     std::vector<uint8_t> &out)
{
    out.assign((size_t)w * h, 0);
    for (int y = 0; y < h; y++)
        for (int dy = 0; dy < 2; dy++) {
            const int yy = R[1] + 2 * y + dy;
            if (yy >= height) continue;
            const uint8_t *row = mask + (size_t)yy * width;
            uint8_t *o = out.data() + (size_t)y * w;
            for (int x = 0; x < w; x++) {
                const int xx = R[0] + 2 * x;
                if ((xx < width && row[xx]) || (xx + 1 < width && row[xx + 1])) o[x] = 1;
            }
        }
}

/* occluder rejection on the capture: per tile the flagged share of its strongest candidates (frac) and
 * whether it is rejected, per point whether it is kept; returns the qualifying tiles rejected (summed
 * over the grids) */
static int occluder_reject(const float *Y, int W, int H, const uint8_t *mask, const uint8_t *exclude, int width,
                           int height, const int R[4], const std::vector<uint8_t> &band, const MaskCapture &mc,
                           const Params &P, bool keep_all, std::vector<float> &frac, std::vector<uint8_t> &keep,
                           std::vector<uint8_t> &pkeep)
{
    OccMaps m;
    occluder_maps(Y, W, H, P, m);
    const int w = m.w, h = m.h;
    std::vector<uint8_t> hm, hx, flag;
    half_any(mask, width, height, R, w, h, hm);
    if (exclude) half_any(exclude, width, height, R, w, h, hx);
    occluder_flags(m, hm.data(), exclude ? hx.data() : nullptr, band.data(), (P.mask_band + 1) / 2, P, flag);
    frac.assign(mc.tiles.size(), NAN);
    keep.assign(mc.tiles.size(), 1);
    std::vector<float> buf;
    /* integral images of the candidates (gated band samples) and of the flagged candidates: a tile without
     * candidates has frac NaN, one without flagged candidates frac 0, without the quantile */
    const size_t iw = (size_t)w + 1;
    std::vector<int> ic(iw * (h + 1), 0), ifl(iw * (h + 1), 0);
    for (int y = 0; y < h; y++) {
        int rc = 0, rf = 0;
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t)y * w + x;
            const int c = band[i] && m.gate[i];
            rc += c;
            rf += c && flag[i];
            ic[(y + 1) * iw + x + 1] = ic[y * iw + x + 1] + rc;
            ifl[(y + 1) * iw + x + 1] = ifl[y * iw + x + 1] + rf;
        }
    }
    auto box_sum = [&](const std::vector<int> &I, int xa, int ya, int xb, int yb) {
        return I[yb * iw + xb] - I[ya * iw + xb] - I[yb * iw + xa] + I[ya * iw + xa];
    };
    int nrej = 0, nkeep_q = 0;
    for (size_t i = 0; i < mc.tiles.size(); i++) {
        const MaskTile &t = mc.tiles[i];
        const int ya = std::max(0, t.y0 / 2), yb = std::min(h, (t.y1 + 1) / 2);
        const int xa = std::max(0, t.x0 / 2), xb = std::min(w, (t.x1 + 1) / 2);
        if (xa >= xb || ya >= yb || box_sum(ic, xa, ya, xb, yb) == 0) frac[i] = NAN;
        else if (box_sum(ifl, xa, ya, xb, yb) == 0) frac[i] = 0.0f;
        else frac[i] = occluder_tile_frac(m, band.data(), flag, t.x0, t.y0, t.x1, t.y1, buf);
        const bool q = std::isfinite(t.es_c);
        if (frac[i] >= P.occ_frac) {
            keep[i] = 0;
            nrej += q;
        } else {
            nkeep_q += q;
        }
    }
    /* outline points on or next to a flagged sample */
    std::vector<uint8_t> fd((size_t)w * h);
    dilate_map(flag.data(), w, h, 1, fd.data());
    pkeep.assign(mc.points.size(), 1);
    for (size_t i = 0; i < mc.points.size(); i++) {
        const int x = clampi((int)(mc.points[i].x / 2), 0, w - 1), y = clampi((int)(mc.points[i].y / 2), 0, h - 1);
        if (w > 0 && h > 0 && fd[(size_t)y * w + x]) pkeep[i] = 0;
    }
    if (keep_all && !nkeep_q && nrej) std::fill(keep.begin(), keep.end(), (uint8_t)1);
    return nrej;
}

/* sharp_measure_mask_u8 / _debug_u8 / _ex_u8: dbg NULL = the plain mask kernel; exclude, flags, ex, tiles:
 * the _ex call's additions (NULL / 0 = the plain call, bit for bit) */
int measure_mask(const uint8_t *img, int width, int height, ptrdiff_t stride, const uint8_t *mask, float iso,
                 sharp_subject_features *out, sharp_debug *dbg, const uint8_t *exclude, int flags,
                 sharp_subject_features_ex *ex, sharp_mask_tile *tiles, int tiles_cap)
{
    auto t0 = std::chrono::steady_clock::now();
    init_subject_features(out);
    const Params &P = params();
    int R[4], bx[4];
    std::vector<uint8_t> band;
    if (!mask_region(mask, width, height, P.mask_band, R, bx, band)) return SHARP_E_SMALL;
    const int W = R[2] - R[0], H = R[3] - R[1];
    const KernelTable *kt = table_for(current_isa());
    TLS &t = tls();
    if (t.Y.size() < (size_t)W * H) t.Y.resize((size_t)W * H);
    kt->to_f32(img + (ptrdiff_t)R[1] * stride + R[0], stride, W, H, t.Y.data());
    sharp_features f;
    init_features(&f);
    f.box = ic_box{bx[0] + R[0], bx[1] + R[1], bx[2] + R[0], bx[3] + R[1]};
    MaskCapture mc;
    if (dbg) {
        const int rc = measure_crop_debug(W, H, R, bx, iso, &f, dbg, band.data(), &mc);
        if (rc != SHARP_OK) return rc;
    } else {
        f.crop_w = W;
        f.crop_h = H;
        kt->measure_mask(t.Y.data(), W, H, bx, iso, P, t.ws, f, band.data(), mc);
    }
    if (!ex) {
        mask_features(f, mc, P, R, out);
        out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return SHARP_OK;
    }
    /* the _ex call: the features without rejection first, then (SHARP_MASK_REJECT) with it */
    sharp_subject_features raw;
    init_subject_features(&raw);
    mask_features(f, mc, P, R, &raw);
    ex->es_c50_all_raw = raw.es_c50_all;
    ex->es_n50_all_raw = raw.es_n50_all;
    ex->ob_q25_all_raw = raw.ob_q25_all;
    ex->tiles_q_raw = raw.tiles_q;
    std::vector<float> frac;
    std::vector<uint8_t> keep, pkeep;
    if (flags & SHARP_MASK_REJECT) {
        auto tr = std::chrono::steady_clock::now();
        ex->tiles_rejected = occluder_reject(t.Y.data(), W, H, mask, exclude, width, height, R, band, mc, P,
                                             (flags & SHARP_MASK_KEEP_ALL) != 0, frac, keep, pkeep);
        mask_features(f, mc, P, R, out, &keep, &pkeep);
        ex->reject_ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr).count();
    } else {
        *out = raw;
    }
    int nq = 0;
    for (const MaskTile &m : mc.tiles) nq += std::isfinite(m.es_c);
    ex->tiles_measured = nq;
    ex->n_tiles = (int)mc.tiles.size();
    for (size_t i = 0; i < mc.tiles.size() && (int)i < tiles_cap && tiles; i++) {
        const MaskTile &m = mc.tiles[i];
        sharp_mask_tile &o = tiles[i];
        o.grid = m.grid;
        o.box[0] = m.x0 + R[0];
        o.box[1] = m.y0 + R[1];
        o.box[2] = m.x1 + R[0];
        o.box[3] = m.y1 + R[1];
        o.es_c = m.es_c;
        o.es_n = m.es_n;
        o.cover = m.cover;
        o.occ_frac = frac.empty() ? NAN : frac[i];
        o.rejected = keep.empty() ? 0 : !keep[i];
    }
    out->ms = (float)std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return SHARP_OK;
}
} // namespace sharp
