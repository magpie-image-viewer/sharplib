/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Green Detail heat: the per-tile sums of the scored reading, copied into a caller buffer; see
 * include/sharp/heatgreen.h. The reading is green_detail_traced of greendetail.cpp, the scored code itself. */
#include "api_util.h"
#include "heat_internal.h"
#include <algorithm>
#include <cstring>
#include <limits>

extern "C" SHARP_API ic_status sharp_raw_mosaic_heat_green(const ic_image *win, int32_t cfa, const double black[4],
                                                           double a, double b, double white, int32_t margin,
                                                           sharp_heat_green_tile *tiles, int32_t tiles_cap,
                                                           sharp_heat_green *out)
{
    return ic::api_guard([&]() -> ic_status {
        ic::require(out && tiles_cap >= 0 && (tiles || tiles_cap == 0), "invalid argument");
        sharp::GreenTrace tr;
        sharp_raw_green_detail g;
        const ic_status rc = sharp::green_detail_traced(win, cfa, black, a, b, white, margin, &g, &tr);
        if (rc != IC_OK) return rc;
        sharp_heat_green o;
        std::memset(&o, 0, sizeof(o));
        o.version = SHARP_HEATGREEN_VERSION;
        o.state = g.state;
        o.tiles = g.tiles;
        o.tiles_total = g.tiles_total;
        o.ny = tr.ny;
        o.nx = tr.nx;
        o.origin_x = tr.pc1;
        o.origin_y = tr.pr1;
        o.margin = margin;
        o.tile_px = 16;
        o.gd_z = g.gd_z;
        o.e_s = g.e_s;
        o.var_hp = g.var_hp;
        o.ok_share = g.ok_share;
        o.total_ms = g.total_ms;
        const int nt = (int)std::min<size_t>(tr.e.size(), (size_t)tiles_cap);
        for (int k = 0; k < nt; k++) {
            sharp_heat_green_tile &t = tiles[k];
            t.e = tr.e[(size_t)k];
            t.var = tr.var[(size_t)k];
            t.gd = t.var > 0.0 ? t.e / t.var : std::numeric_limits<double>::quiet_NaN();
            t.n = (int32_t)tr.n[(size_t)k];
            t.counted = tr.n[(size_t)k] > 0.5 * 16 * 16 ? 1 : 0;
        }
        o.tiles_written = nt;
        *out = o;
        return IC_OK;
    });
}
