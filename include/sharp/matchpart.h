/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp public header: Burst Registration matcher. Included by sharp.h; also usable alone. */
#ifndef SHARP_MATCHPART_H
#define SHARP_MATCHPART_H

#include "core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ Part Match
 * Find a template (the reference frame's part) in a search plane (a frame's window), both green planes in DN with the
 * black level subtracted. Same definitions as Magpie's field/pairs.py match_part (the numpy reference), which it
 * agrees with to about 1e-12 (double precision throughout, the same FFT-based operators).
 *   1 low-pass  each plane loses its mean and goes through a periodic Gaussian low-pass of sigma plane px (the
 *               transfer function exp(-2 (pi sigma)^2 f^2) on the DFT grid, by FFT)
 *   2 match     zero-mean normalised cross-correlation of the template with every position of the search plane that
 *               holds it (FFT for the sums, integral images for the local mean and energy); the first maximum
 *               (row-major) wins; the match is whole plane px, there is no sub-pixel step
 *   3 ceiling   the noise the low-pass leaves, g (a m + b), is taken off the variance of the template and of the
 *               matched block (m the mean of the raw plane, (a, b) its noise line, g the mean squared transfer
 *               function over the template's DFT grid); keep = max(var - noise, 0) / var; ceil = sqrt(keep_T keep_B)
 *   4 score     ncc / ceil, the correlation over what two noisy copies of the same content can reach; 0 when ceil is 0
 * The call keeps no state. */
#define SHARP_MATCHPART_VERSION 1

typedef struct sharp_match_part_result {
    int version;     /* SHARP_MATCHPART_VERSION */
    int iy, ix;      /* top-left of the match in the search plane (plane px) */
    int edge;        /* 1 when the best match is on the border of the search (the true one may lie outside) */
    double ncc;      /* correlation at the best match */
    double ceil;     /* the ceiling above; 0 when the noise leaves no signal */
    double score;    /* ncc / ceil; 0 when ceil is 0 */
    double total_ms; /* wall time of the call */
    double reserved[4];
} sharp_match_part_result;

/* Part Match of the template T (th x tw doubles, row stride t_stride in elements) in the search plane B (bh x bw,
 * b_stride); both at least 2 x 2 and B at least as large as T in each direction, else IC_E_ARG. nT, nB: the (a, b)
 * noise lines (variance = a m + b) of the two planes. sigma: low-pass sigma in plane px, finite and > 0 (Magpie
 * uses 2). */
SHARP_API ic_status sharp_match_part(const double *T, int32_t th, int32_t tw, ptrdiff_t t_stride, const double *B,
                                     int32_t bh, int32_t bw, ptrdiff_t b_stride, const double nT[2], const double nB[2],
                                     double sigma, sharp_match_part_result *out);

#ifdef __cplusplus
}
#endif

#endif /* SHARP_MATCHPART_H */
