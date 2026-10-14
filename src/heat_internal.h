/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Library-internal hooks of the heat exports (include/sharp/heatedge.h, heatgreen.h): the scored RAW Edge Width and
 * Green Detail computations run with an optional trace that keeps the intermediate values the scalar readings are
 * made of. With a null trace the computations are exactly the scored ones. */
#pragma once
#include "sharp.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sharp {

/* one 16 x 16 plane px block that holds band px of RAW Edge Width */
struct EdgeTraceBlock {
    int32_t bi, bj;  /* block row and column in the plane grid (plane px / 16) */
    int32_t band_px; /* band px in the block */
    int32_t status;  /* 0 solved, 1 the energies of this block alone are out of order */
    double log2_s;   /* log2 of the block's s in sensor px (NaN unless solved) */
    double p;        /* edge-profile exponent (NaN unless solved) */
    double E[3];     /* the block's band sums of the cross-gradient products at the three scales */
};

struct EdgeTrace {
    int pr1 = 0, pc1 = 0;              /* sensor row and column of the G1 sample of plane px (0, 0) */
    int plane_h = 0, plane_w = 0;      /* plane size, px */
    std::vector<int32_t> core;         /* the core px as (plane row, plane column) pairs */
    std::vector<EdgeTraceBlock> blocks; /* in the order of the scored block list */
    std::vector<int32_t> core_block;   /* index into blocks of each core px (-1: none) */
};

/* RAW Edge Width exactly as sharp_raw_mosaic_edge_width; tr (may be null) receives the core px and the blocks when a
 * band exists (state at least reached the band) */
ic_status edge_width_traced(const ic_image *win, int32_t cfa, const double black[4], const double ob_var[4], double a,
                            double white, sharp_raw_edge_width *out, EdgeTrace *tr);

/* the 16 x 16 tiles of Green Detail on the interior grid */
struct GreenTrace {
    int ny = 0, nx = 0;
    int pr1 = 0, pc1 = 0; /* sensor row and column of the G1 sample of plane px (0, 0) */
    int margin = 0;       /* plane px cut off every side */
    std::vector<double> e, var, n; /* per tile: sum of hp(S)^2 - var_hp, sum of var_hp, clean px */
};

/* Green Detail exactly as sharp_raw_mosaic_green_detail; tr (may be null) receives the tile sums */
ic_status green_detail_traced(const ic_image *win, int32_t cfa, const double black[4], double a, double b, double white,
                              int32_t margin, sharp_raw_green_detail *out, GreenTrace *tr);

} // namespace sharp
