/* SPDX-License-Identifier: GPL-3.0-or-later */
/* RAW Edge Width heat: the core px and the blocks of the scored reading, copied into caller buffers; see
 * include/sharp/heatedge.h. The reading is edge_width_traced of rawedge.cpp, the scored code itself. */
#include "api_util.h"
#include "heat_internal.h"
#include <algorithm>
#include <cstring>

extern "C" SHARP_API ic_status sharp_raw_mosaic_heat_edge(const ic_image *win, int32_t cfa, const double black[4],
                                                          const double ob_var[4], double a, double white,
                                                          sharp_heat_edge_point *points, int32_t points_cap,
                                                          sharp_heat_edge_block *blocks, int32_t blocks_cap,
                                                          sharp_heat_edge *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && points_cap >= 0 && blocks_cap >= 0 && (points || points_cap == 0) &&
                        (blocks || blocks_cap == 0),
                    "invalid argument");
        sharp::EdgeTrace tr;
        sharp_raw_edge_width w;
        const ic_status rc = sharp::edge_width_traced(win, cfa, black, ob_var, a, white, &w, &tr);
        if (rc != IC_OK) return rc;
        sharp_heat_edge o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_HEATEDGE_VERSION;
        o.state = w.state;
        o.core = w.core;
        o.zone_px = w.zone_px;
        o.sat_px = w.sat_px;
        o.blocks = w.blocks;
        o.origin_x = tr.pc1;
        o.origin_y = tr.pr1;
        o.block_px = 32;
        o.share = w.share;
        o.x_e = w.x_e;
        o.s_hat = w.s_hat;
        o.se = w.se;
        o.p = w.p;
        o.t = w.t;
        o.total_ms = w.total_ms;
        const int np = (int)std::min<size_t>(tr.core.size() / 2, (size_t)points_cap);
        for (int k = 0; k < np; k++) {
            points[k].x = 2 * tr.core[2 * (size_t)k + 1] + tr.pc1;
            points[k].y = 2 * tr.core[2 * (size_t)k] + tr.pr1;
            points[k].block = tr.core_block.empty() ? -1 : tr.core_block[(size_t)k];
        }
        const int nb = (int)std::min<size_t>(tr.blocks.size(), (size_t)blocks_cap);
        for (int k = 0; k < nb; k++) {
            const sharp::EdgeTraceBlock &s = tr.blocks[(size_t)k];
            sharp_heat_edge_block &d = blocks[k];
            d.x0 = 32 * s.bj + tr.pc1;
            d.y0 = 32 * s.bi + tr.pr1;
            d.band_px = s.band_px;
            d.status = s.status;
            d.log2_s = s.log2_s;
            d.p = s.p;
            for (int q = 0; q < 3; q++) d.energy[q] = s.E[q];
        }
        o.points_written = np;
        o.blocks_written = nb;
        *out = o;
        return IC_OK;
    });
}
