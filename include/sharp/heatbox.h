/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Heat Box maps, the per-tile parts of three box readings. Included by sharp.h; also usable alone. */
#ifndef SHARP_HEATBOX_H
#define SHARP_HEATBOX_H

#include "core.h"
#include "rawfeat.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Heat Box maps
 * The tiles behind three scalar box readings, for a heat map drawn over the box. Each export runs the same kernel code
 * as the scored reading on the same grey (or mosaic) and returns what that reading is made of, in caller-owned buffers
 * (capacity in elements, no allocation across the ABI). When a buffer is too small the call returns IC_E_ARG, the
 * count fields of the struct are still set (the capacity needed), and the buffer holds the first `capacity` elements.
 * Rectangles are half-open and in pixels of the input image (for a RAW Box grey: the grey's own pixels).
 *
 *   1 edges   AF Box Edges. The es_q75 of sharp_measure is the 75 % quantile of the values of the qualifying tiles of
 *             all 16 grids (tile_px square tiles of 4 x 4 cells; x and y offsets 0, 1/4, 1/2, 3/4 tile
 *             independently; a tile that falls in several grids is listed once per grid). The export returns every
 *             tile of those grids with its candidate count, its top-10 % count and its value (NaN when the tile did not
 *             qualify), and es_q50 / es_q75 / es_max recomputed from them with the scored quantile. Same input as
 *             sharp_measure (grey image, box, iso). The scored values from the very same kernel call come along
 *             (es_q75_scored ...), they equal the recomputed ones bit for bit and sharp_measure's by construction.
 *   2 detail  RAW Detail. lum_features is additive over the window: with a(x) and c(x) the zero-filled, windowed,
 *             plane-mean-removed (G1 + G2) and (R + B) images, S_band = sum over the band cells of Re[A conj C]
 *             = N sum_x a(x) c_band(x) (Parseval, c_band = c filtered by the band mask, N = W H). The export
 *             returns the pixel sum of s(x) = N (a c_band + c a_band) / 2 over each tile (tile_px sensor px square,
 *             from the window origin), for the REF and B2 bands: the tile sums add up to S_REF and S_B2 (so that
 *             lum_r2post and lum_z2_log10 follow exactly from any set of tiles by the scored formulas). The
 *             transforms are double precision (the scored path is float32), so the sums equal the scored ones to
 *             float32 rounding, not bit for bit; the struct carries the sums, the scored-formula values computed from
 *             them and the parts needed to form z of any subset (noise power per plane, cell counts, window energy).
 *             The tile z of a subset needs a noise share: the library gives each tile its share of the window energy
 *             sum(w^2); using that share for the noise variance of a subset is a heuristic of the caller, not part of
 *             the estimator.
 *   3 noise   RAW Noise. The 16 px blocks of the noise reading of sharp_measure: per block the high-pass sigma, the
 *             mean local range, the mean grey and whether the block is in the flattest quarter of the unclipped
 *             blocks, with the range threshold and the scored noise_sigma (the median of the used sigma over 0.62,
 *             NaN when not positive; the stored rb_sn). Blocks start at the origin of the analysed region (the box
 *             plus margin), see origin_x / origin_y.
 * Same version for the three. The scored scalars are not changed by these exports. */
#define SHARP_HEATBOX_VERSION 1

typedef struct sharp_heatbox_edge_tile {
    int32_t x0, y0, x1, y1; /* rectangle in input pixels, clipped to the box */
    int32_t ncand; /* gated candidate pixels in the tile */
    int32_t nsel; /* strongest-10 % pixels (0 when ncand is below the candidate floor) */
    int32_t qualified; /* 1 when the tile enters es_q50 / es_q75 / es_max */
    float value; /* tile median of the strongest-10 % values; NaN unless qualified */
} sharp_heatbox_edge_tile;

typedef struct sharp_heatbox_edges {
    int version; /* SHARP_HEATBOX_VERSION */
    int32_t n_tiles; /* tiles of all 16 grids (the capacity needed) */
    int32_t n_qualified;
    int32_t tile_px; /* tile side, px */
    int32_t min_cand; /* candidate floor of a tile */
    int32_t min_edge_px; /* top-10 % floor of a tile */
    float es_q50, es_q75, es_max; /* recomputed from the tile list */
    float es_q50_scored, es_q75_scored, es_max_scored; /* of the same kernel call (the sharp_measure values) */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_heatbox_edges;

/* AF Box Edges of a grey image (IC_U8 or IC_F32) in a box, as sharp_measure. tiles: caller buffer of `capacity`
 * elements (may be NULL when capacity is 0, to get the count). IC_E_SMALL for a box under 32 px a side, IC_E_ARG for a
 * bad argument or a short buffer. */
SHARP_API ic_status sharp_heatbox_edge_map(const ic_image *img, const ic_box *box, float iso, sharp_heatbox_edges *out,
                                           sharp_heatbox_edge_tile *tiles, int32_t capacity);

typedef struct sharp_heatbox_detail_tile {
    int32_t x0, y0, x1, y1; /* rectangle in window pixels (sensor px), clipped to the even window */
    double s_b2, s_ref; /* pixel sums of the B2 and REF cross-spectrum contribution inside the tile */
    double w2_share; /* sum of the squared window over the tile / over the window */
} sharp_heatbox_detail_tile;

typedef struct sharp_heatbox_detail {
    int version; /* SHARP_HEATBOX_VERSION */
    int32_t width, height; /* the analysed window (input rounded down to even) */
    int32_t tile_px; /* tile side, sensor px */
    int32_t n_tx, n_ty; /* tiles per row and per column */
    int32_t n_tiles; /* n_tx * n_ty, row-major from the top-left (the capacity needed) */
    double s_b2, s_ref; /* sums over all tiles (= the cross-spectrum band sums of the window) */
    double n_b2, n_ref; /* frequency cells of the full spectrum in each band */
    double mean[4]; /* plane means above black, R, G1, G2, B (DN) */
    double noise[4]; /* model noise power per cell of each zero-filled plane, as sharp_rawfeat */
    double a, w2; /* a(ISO) used, sum of the squared window */
    double z_b2, z_ref; /* of the summed sums, as sharp_rawfeat */
    double lum_r2post, lum_z2_log10; /* the sharp_raw_lum_features formulas on the summed sums, double precision */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_heatbox_detail;

/* RAW Detail tile sums of a RAW window. Arguments as sharp_raw_lum_features, plus tile_px (even, >= 8) and the tile
 * buffer of `capacity` elements. IC_E_SMALL for a window under 8 x 8 px, IC_E_ARG for a bad argument or a short buffer. */
SHARP_API ic_status sharp_heatbox_detail_map(const ic_image *win, int32_t cfa, const double black[4],
                                             const double ob_var[4], double iso, const sharp_raw_noise *noise,
                                             int32_t tile_px, sharp_heatbox_detail *out,
                                             sharp_heatbox_detail_tile *tiles, int32_t capacity);

typedef struct sharp_heatbox_noise_block {
    int32_t x0, y0; /* top-left of the 16 x 16 block, input pixels */
    int32_t used; /* 1 when in the flattest quarter of the unclipped blocks (enters noise_sigma) */
    int32_t clipped; /* 1 when the block holds too many clipped pixels (never used, never moves the threshold) */
    float sigma; /* high-pass sigma of the block */
    float range; /* mean local range */
    float grey; /* mean grey */
} sharp_heatbox_noise_block;

typedef struct sharp_heatbox_noise {
    int version; /* SHARP_HEATBOX_VERSION */
    int32_t blocks_x, blocks_y;
    int32_t n_blocks; /* blocks_x * blocks_y, row-major (the capacity needed) */
    int32_t n_used;
    int32_t origin_x, origin_y; /* top-left of the analysed region in input pixels */
    float range_thr; /* the 25 % quantile of the range of the unclipped blocks; NaN when there is none */
    float noise_sigma; /* recomputed: median of the used sigma over 0.62, NaN when not positive */
    float noise_sigma_scored; /* of the same kernel call (the sharp_measure value; rb_sn) */
    double total_ms;
    double reserved[4];
} sharp_heatbox_noise;

/* RAW Noise blocks of a grey image (IC_U8 or IC_F32) in a box, as sharp_measure. */
SHARP_API ic_status sharp_heatbox_noise_map(const ic_image *img, const ic_box *box, float iso, sharp_heatbox_noise *out,
                                            sharp_heatbox_noise_block *blocks, int32_t capacity);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_HEATBOX_H */
