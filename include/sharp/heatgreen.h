/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Green Detail heat (the per-tile sums behind the scalar). Included by sharp.h; also usable
 * alone. */
#ifndef SHARP_HEATGREEN_H
#define SHARP_HEATGREEN_H

#include "core.h"
#include "greendetail.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Green Detail heat
 * What Green Detail (greendetail.h) measured, kept per 16 x 16 plane-px tile (32 x 32 sensor px): for every tile of
 * the interior grid the sum e of hp(S)^2 - var_hp over its clean px, the sum var of var_hp and the number n of clean
 * px, and the signed tile reading gd = e / var in units of the tile's own noise power. It runs the very computation of
 * sharp_raw_mosaic_green_detail (the same code with a trace switched on): same planes, noise line, half-px Fourier
 * shift (Lanczos sinc), high-pass and clipping rule, so the summed tiles reproduce the scored gd_z, e_s and var_hp.
 *   counted     a tile is counted (the scored reading uses it) when more than half of its px are clean; the scalar is
 *               gd_z = (sum e over the counted tiles) / (sum var over the counted tiles), which the call reports
 *   grid        ny x nx tiles, row by row; tile (r, c) covers plane px rows margin + 16 r to +15 and columns
 *               margin + 16 c to +15 of the window's planes; its top-left G1 sample is at the sensor position
 *               (2 (margin + 16 c) + origin_x, 2 (margin + 16 r) + origin_y) in the window
 * One call reads one window. For a frame and its burst reference call it twice with the windows of the same size and
 * the same margin; the two grids then have the same shape and tile (r, c) of one is compared with tile (r, c) of the
 * other (the page draws the signed difference of gd per tile, frame minus reference; each window keeps its own noise
 * line a, b). A tile's gd is the mean detail over the tile, not a map per px.
 * Output buffers belong to the caller; the call never allocates across the ABI. A null buffer with capacity 0 only
 * counts. The call keeps no state. */
#define SHARP_HEATGREEN_VERSION 1

typedef struct sharp_heat_green_tile {
    double e;        /* sum of hp(S)^2 - var_hp over the tile's clean px, DN^2 */
    double var;      /* sum of var_hp over the tile's clean px, DN^2 */
    double gd;       /* e / var; NaN when var is 0 (no clean px) */
    int32_t n;       /* clean px in the tile (0 to 256) */
    int32_t counted; /* 1 when the scored reading uses the tile (n over 128), else 0 */
} sharp_heat_green_tile;

typedef struct sharp_heat_green {
    int version;       /* SHARP_HEATGREEN_VERSION */
    int state;         /* SHARP_GD_* as the scored reading */
    int tiles;         /* counted tiles, as sharp_raw_green_detail */
    int tiles_total;   /* tiles of the interior (ny * nx) */
    int ny, nx;        /* tile rows and columns (0 when the model is missing) */
    int tiles_written; /* tiles stored (min of tiles_total and the capacity) */
    int origin_x;      /* sensor column of the G1 sample of plane px (0, 0) in the window (0 or 1) */
    int origin_y;      /* sensor row of the same (0 or 1) */
    int margin;        /* plane px cut off every side (the argument) */
    int tile_px;       /* side of a tile in plane px (16); 2 * tile_px in sensor px */
    double gd_z;       /* the scored reading; NaN unless state is SHARP_GD_OK */
    double e_s;        /* mean of hp(S)^2 minus the noise power over the counted px, DN^2; NaN likewise */
    double var_hp;     /* mean noise power of hp(S) over the counted px, DN^2; NaN likewise */
    double ok_share;   /* counted px / px of the interior */
    double total_ms;   /* wall time of the call */
    double reserved[4];
} sharp_heat_green;

/* Green Detail heat of a Bayer mosaic window; arguments as sharp_raw_mosaic_green_detail. tiles (capacity tiles_cap,
 * in elements) receives the ny * nx tiles; a null pointer needs a capacity of 0. With a missing model (state
 * SHARP_GD_NO_MODEL) there are no tiles. IC_E_SMALL when a plane is under 32 samples a side; IC_E_ARG for a bad
 * argument. */
SHARP_API ic_status sharp_raw_mosaic_heat_green(const ic_image *win, int32_t cfa, const double black[4], double a,
                                                double b, double white, int32_t margin, sharp_heat_green_tile *tiles,
                                                int32_t tiles_cap, sharp_heat_green *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_HEATGREEN_H */
