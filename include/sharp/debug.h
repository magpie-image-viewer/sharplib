/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Debug API: what the library sees. Included by sharp.h; also usable alone. */
#ifndef SHARP_DEBUG_H
#define SHARP_DEBUG_H

#include "core.h"
#include "model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- "what the library sees" (debug API)
 *
 * sharp_measure_debug_u8 / _f32 run exactly the measurement of sharp_measure_u8 / _f32 (same region, same
 * arithmetic on the same ISA path: *out is bit-identical except for `ms`) and additionally return what the
 * measurement looked at, in buffers owned by the library. Release them with sharp_debug_free. The call
 * overwrites *dbg without freeing what it held; on an error return *dbg holds no buffers (all zero).
 *
 * Coordinates: "crop pixels" are pixels of the analysed region (x0, y0, w, h); crop pixel (i, j) is image
 * pixel (x0 + i, y0 + j). Continuous positions (the outline points) use pixel-edge coordinates, in which
 * pixel i covers [i, i + 1).
 *
 * The debug API is additive: a caller detects it with sharp_debug_version() (absent in libraries built
 * before it) and must check it equals SHARP_DEBUG_VERSION, since sharp_debug embeds sharp_features.
 * Version 2 (SHARP_VERSION 3): sharp_features with the texture fields; grain_measured, grain_limit,
 * tex_energy, tex_grain, tex_fallback added; z / terms NaN when p_sharp comes from the texture fallback.
 * Version 3 (independent x / y grid offsets): the fields of version 2 keep their places and meaning for the
 * diagonal grids; the grid fields (n_grid, grid_*) are appended at the end of sharp_debug, so the struct is
 * larger. sharp_debug_tile.offset is the grid index. */
#define SHARP_DEBUG_VERSION 3
#define SHARP_DEBUG_MAX_GRIDS 16

/* one steepness tile at one grid offset (es_c / es_n tile values; NaN when the tile did not qualify:
 * fewer than 400 gated candidates, or fewer than 40 in the top 10 %) */
typedef struct sharp_debug_tile {
    int offset; /* index of the grid (0 .. n_grid - 1): grid_x[offset], grid_y[offset]; grids 0 .. n_off - 1
                                are the diagonal grids of offsets[] */
    int x0, y0, x1, y1; /* tile rectangle in crop pixels (clipped to the box) */
    int cand_c, cand_n; /* gated candidate pixels of es_c / es_n in the tile */
    float es_c, es_n; /* tile values (the per-offset medians are taken over these) */
} sharp_debug_tile;

/* one outline-blur candidate: an NMS point of the coarse gradient inside the box */
typedef struct sharp_debug_point {
    float x, y; /* centre of the half-resolution sample, crop pixel-edge coordinates */
    float sigma; /* estimated blur sigma (px) */
    float weight; /* coarse gradient magnitude: the point's weight in the ob quantiles */
    float ratio; /* fine / coarse gradient ratio (step edges <= 2.1) */
    float amp; /* estimated step amplitude (grey levels) */
    int pass; /* 1 when the point passed the gates (amp >= ob_amin, ratio <= ob_rstep): it is one of ob_n */
} sharp_debug_point;

typedef struct sharp_debug {
    int version; /* SHARP_DEBUG_VERSION */
    int isa; /* SHARP_ISA_* path that ran */
    /* analysed region (box + 32 px margin, clipped, origin rounded down to even) in input image pixels */
    int x0, y0, w, h;
    int box[4]; /* measured box (x0, y0, x1, y1) in crop pixels (sharp_features.box is in image pixels) */
    float *crop; /* w * h grey levels as analysed (row stride w) */
    /* noise */
    float noise_ref, noise_sigma; /* = the features */
    float grain_energy[5]; /* grain energy per operator at relative noise variance 1: high pass Y - G1, band pass
                                G0.5 - G1, gradient of Y, gradient of G2, gradient of G0.5 (NaN = not measured) */
    float grain_measured[5]; /* the same energies as measured (median over the flattest blocks), before the grain cap */
    float grain_limit[5]; /* the grain cap per operator: grain_cap x the R5 II's NR-off grain at iso (src/grain.cpp);
                                NaN = no cap (unknown iso, cap off, the G2 gradient). grain_energy = min(measured, limit) */
    int block; /* noise block size (16 px); block (i, j) covers crop pixels [16 i, 16 i + 16) x [16 j, ...) */
    int blocks_x, blocks_y;
    float *block_sigma; /* blocks_x * blocks_y: high-pass (Y - G1) residual sigma of each block */
    float *block_range; /* mean local range of each block (grey levels) */
    float *block_grey; /* mean grey of each block */
    uint8_t
        *block_used; /* 1: the block is in the flattest quarter (range <= block_range_thr) and fed the noise estimate */
    float block_range_thr;
    int grain_w, grain_h; /* w / 2, h / 2 */
    float *grain_sigma; /* grain_w * grain_h (each sample covers 2 x 2 crop pixels): expected high-pass grain sigma
                                at that grey level, noise_ref * sqrt(nlf(grey)); NaN when noise_ref is not measured */
    /* coherent-edge steepness (es_c50 / es_n50) */
    int tile, cell; /* tile size (160 px) and the cell size the tiles are built from (40 px) */
    int n_off; /* grid offsets per axis (4) */
    int offsets[8]; /* the offsets in px (0, 40, 80, 120) relative to the box corner, tiles start at -offset */
    float es_c50_off[8], es_n50_off[8]; /* median tile value of diagonal grid k (x and y offset offsets[k]; NaN when
                                             no tile qualified); = grid_es_c50[k], grid_es_n50[k] */
    int tiles_c_off[8], tiles_n_off[8]; /* qualifying tiles of diagonal grid k */
    int n_tiles;
    sharp_debug_tile *tiles; /* every tile of every offset */
    uint8_t *edge_c, *edge_n; /* w * h: 0 not a candidate, 1 gated candidate, 1 + k selected (top 10 % of its tile)
                                   in k of the n_grid grids (the tiles of one grid do not overlap, so k <= n_grid);
                                   es_c: fine noise-corrected coherence gate, es_n: coarse */
    /* outline blur (ob_q25 / ob_med are weighted quantiles of sigma over the passing points) */
    int n_points;
    sharp_debug_point *points;
    float ob_amin, ob_rstep; /* amplitude floor used (max(50, 8 noise_sigma)) and ratio ceiling */
    /* texture measure (features tx, tx_ok, tx_s, p_tex) */
    float tex_energy[3]; /* box mean energy of b2 = G1 - G2, b3 = G1 - G2 of the half-res image, b0 = Y - G0.5 */
    float tex_grain[3]; /* grain energy expected in each band over the box, before the tx_s scaling (the smaller of
                                the frame's estimate x 1.25 and the ISO prior, per grey level); NaN when the box was not
                                measured, infinite when there is neither a frame estimate nor an ISO */
    int tex_fallback; /* 1: p_sharp is p_tex (no edge tile qualified, the box holds texture) */
    /* decision: z = t_b0 + t_es + t_es2 + t_hf + t_hp + t_ob + t_iso (float, in sharp_classify's order), p = 1/(1+e^-z) */
    sharp_model model; /* the model that rated the region */
    float iso;
    float z; /* logit (NaN when the band is nodata or noedge, and when p_sharp = p_tex: the
                                texture fallback of a box without edge tiles) */
    float t_b0, t_es, t_es2, t_hf, t_hp, t_ob, t_iso; /* terms (0 when the model does not use them) */
    int ob_imputed; /* 1: t_ob is the model's ob_missing (ob_q25 not measured) */
    float es, es2, hf, hp; /* the feature values the terms use (depend on model.kind) */
    sharp_features features; /* = *out */
    /* version 3: the grids of es_c50 / es_n50, every pair (x offset, y offset) of offsets[], the diagonal grids first
       (grid k < n_off has x = y = offsets[k]); es_c50 / es_n50 are the means of grid_es_c50 / grid_es_n50 over the
       grids that had a qualifying tile. With SHARP_TILES=legacy only the n_off diagonal grids exist. */
    int n_grid;
    int grid_x[SHARP_DEBUG_MAX_GRIDS],
        grid_y[SHARP_DEBUG_MAX_GRIDS]; /* offsets of grid g in px; tiles start at -offset */
    float grid_es_c50[SHARP_DEBUG_MAX_GRIDS],
        grid_es_n50[SHARP_DEBUG_MAX_GRIDS]; /* median tile value (NaN: none qualified) */
    int grid_tiles_c[SHARP_DEBUG_MAX_GRIDS], grid_tiles_n[SHARP_DEBUG_MAX_GRIDS]; /* qualifying tiles */
} sharp_debug;

SHARP_API int sharp_debug_version(void);
SHARP_API int sharp_measure_debug_u8(const uint8_t *img, int width, int height, ptrdiff_t stride, const int box[4],
                                     float iso, sharp_features *out, sharp_debug *dbg);
/* the _f32 variant rejects non-finite values in the analysed crop with SHARP_E_ARG (dbg stays zeroed) */
SHARP_API int sharp_measure_debug_f32(const float *img, int width, int height, ptrdiff_t stride, const int box[4],
                                      float iso, sharp_features *out, sharp_debug *dbg);
SHARP_API void sharp_debug_free(sharp_debug *dbg);

#ifdef __cplusplus
}
#endif
#endif
