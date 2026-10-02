#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure the noise of the R5 II embedded JPEG (luma) from flat regions of real frames.

For every ISO group, whole-frame luma planes are decoded from the CR3s' embedded JPEGs and cut into
64 x 64 patches. Each patch has a plane (a + b x + c y) removed; clipped patches are dropped. Within
each 16-level brightness bin the flattest 10 % of patches (lowest residual std) are taken as flat;
their mean residual variance gives sigma(brightness), and their Hann-windowed power spectra give the
noise power spectrum (NPS). The NPS shape is stored normalised to mean 1 (so it integrates to a
unit variance), per ISO, from the mid-tone bins.

    python3 tools/ladder/noise_model.py --frames $MAGPIE_DATA/sharplib_work/frames.csv --out $MAGPIE_DATA/sharplib_work/hiso/A/ladder/noise_model.npz

Writes the .npz (iso, bin_lo, bin_hi, sigma[iso, bin], count[iso, bin], nps[iso, 64, 64] fftshifted,
nps_by_bright[iso, 3, 64, 64], hp_sigma[iso, bin]: the library's noise statistic (median std of Y - G1(Y)
in 16 px blocks / 0.62, over the quarter of blocks with the least structure) per brightness bin) and a CSV sigma table next to it (noise_sigma_table.csv).
"""

import argparse, io, os, sys
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'python'))
import sharplib  # noqa: E402

S = 64
BINS = np.arange(0, 257, 16)
GROUPS = {  # label ISO -> the ISO values pooled for it
    800: [320, 400, 500, 640, 800, 1000, 1250],  # the clean-frame source (ISO < 1600)
    1600: [1600],
    3200: [2500, 3200, 4000],
    6400: [5000, 6400],
    8000: [8000],
    10000: [10000],
    12800: [12800],
}


def luma(path):
    _, _, jb = sharplib.cr3_jpeg(path)
    im = Image.open(io.BytesIO(jb))
    im.draft('L', im.size)
    return np.asarray(im.convert('L'), dtype=np.float32)


def patches(g):
    H, W = g.shape
    P = g[: H // S * S, : W // S * S].reshape(H // S, S, W // S, S).transpose(0, 2, 1, 3).reshape(-1, S, S)
    return P


def block_hp_stats(y):
    """library-style noise statistic per 16 px block: std of Y - G1(Y), block mean, structure range
    (max - min of G3(Y) in the block). Uses the central 3000 x 5000 px of the frame."""
    from make_ladder import gblur

    H, W = y.shape
    y = y[max(0, H // 2 - 1500) : H // 2 + 1500, max(0, W // 2 - 2500) : W // 2 + 2500].astype(np.float64)
    g1 = gblur(y, 1.0)
    g3 = gblur(y, 3.0)
    H, W = y.shape[0] // 16 * 16, y.shape[1] // 16 * 16

    def blk(a):
        return a[:H, :W].reshape(H // 16, 16, W // 16, 16).transpose(0, 2, 1, 3).reshape(-1, 256)

    st = blk(g3)
    return blk(y).mean(1), blk(y - g1).std(1), st.max(1) - st.min(1)


def hp_table(mn, hp, rg, nb):
    """per brightness bin: median block hp std / 0.62 over the quarter of blocks with the lowest structure range"""
    out = np.full(nb, np.nan)
    for bi in range(nb):
        inb = (mn >= BINS[bi]) & (mn < BINS[bi + 1])
        if inb.sum() < 50:
            continue
        sel = inb & (rg <= np.quantile(rg[inb], 0.25))
        out[bi] = float(np.median(hp[sel]) / 0.62)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--per-iso', type=int, default=40, help='frames per ISO group (spread over bursts)')
    ap.add_argument('--flat-q', type=float, default=0.10)
    a = ap.parse_args()
    d = pd.read_csv(a.frames)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
    A = np.stack([np.ones(S * S), xx.ravel(), yy.ravel()], 1)
    pinv = np.linalg.pinv(A)
    han = np.outer(np.hanning(S), np.hanning(S))
    wnorm = (han**2).mean()
    isos = sorted(GROUPS)
    nb = len(BINS) - 1
    sigma = np.full((len(isos), nb), np.nan)
    count = np.zeros((len(isos), nb), int)
    nps = np.zeros((len(isos), S, S))
    nps_b = np.zeros((len(isos), 3, S, S))
    hp_sigma = np.full((len(isos), nb), np.nan)
    for gi, iso in enumerate(isos):
        sub = d[d.iso.isin(GROUPS[iso])]
        # spread over bursts: round-robin one frame per burst until per_iso frames
        sub = sub.sample(frac=1.0, random_state=1)
        sub = sub.assign(k=sub.groupby('burst').cumcount()).sort_values(['k', 'burst']).head(a.per_iso)

        def frame_patches(p, hp=None):
            g = luma(p)
            if hp is not None:
                hp.append(block_hp_stats(g))
            P = patches(g).astype(np.float64)
            lo = P.min((1, 2))
            hi = P.max((1, 2))
            P = P[(lo > 2) & (hi < 253)]
            R = P.reshape(len(P), -1)
            R = (R - (R @ pinv.T) @ A.T).reshape(-1, S, S)
            return P.mean((1, 2)), R

        # pass 1: brightness and residual std of every patch (the residuals are not kept: memory)
        means, sds, hps = [], [], []
        for p in sub.path:
            mm, R = frame_patches(p, hps)
            means.append(mm)
            sds.append(R.std((1, 2)))
        m = np.concatenate(means)
        s = np.concatenate(sds)
        hp_sigma[gi] = hp_table(*(np.concatenate([h[k] for h in hps]) for k in range(3)), nb)
        thr = np.full(nb, -1.0)
        for bi in range(nb):
            inb = (m >= BINS[bi]) & (m < BINS[bi + 1])
            if inb.sum() < 30:
                continue
            thr[bi] = np.quantile(s[inb], a.flat_q)
            sel = inb & (s <= thr[bi])
            sigma[gi, bi] = float(np.sqrt((s[sel] ** 2).mean()))
            count[gi, bi] = int(sel.sum())
        # pass 2: power spectra of the flat patches, accumulated per brightness group
        groups = [(32, 208), (16, 80), (80, 160), (160, 240)]
        acc = np.zeros((len(groups), S, S))
        nacc = np.zeros(len(groups))
        nflat = 0
        for p in sub.path:
            mm, R = frame_patches(p)
            bi = np.clip(np.digitize(mm, BINS) - 1, 0, nb - 1)
            sel = (thr[bi] >= 0) & (R.std((1, 2)) <= thr[bi] + 1e-12)
            nflat += int(sel.sum())
            if not sel.any():
                continue
            F = np.abs(np.fft.fft2(R[sel] * han)) ** 2
            for k, (lo_, hi_) in enumerate(groups):
                g = (mm[sel] >= lo_) & (mm[sel] < hi_)
                acc[k] += F[g].sum(0)
                nacc[k] += g.sum()

        def spec(k):
            if nacc[k] == 0:
                return np.full((S, S), np.nan)
            ps = np.fft.fftshift(acc[k] / nacc[k])
            return ps / ps.mean()

        nps[gi] = spec(0)
        for k in range(3):
            nps_b[gi, k] = spec(k + 1)
        print(
            f'ISO {iso}: {len(sub)} frames, {len(m)} patches, flat {nflat}; sigma by bin: '
            + ' '.join('-' if np.isnan(v) else f'{v:.2f}' for v in sigma[gi])
            + '; hp (library-style) by bin: '
            + ' '.join('-' if np.isnan(v) else f'{v:.2f}' for v in hp_sigma[gi]),
            flush=True,
        )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(
        a.out,
        iso=np.array(isos),
        bin_lo=BINS[:-1],
        bin_hi=BINS[1:],
        sigma=sigma,
        count=count,
        nps=nps,
        nps_by_bright=nps_b,
        hp_sigma=hp_sigma,
    )
    rows = []
    for gi, iso in enumerate(isos):
        for bi in range(nb):
            rows.append(
                dict(
                    iso=iso,
                    pooled=' '.join(map(str, GROUPS[iso])),
                    bin_lo=int(BINS[bi]),
                    bin_hi=int(BINS[bi + 1]),
                    sigma=sigma[gi, bi],
                    n_flat=count[gi, bi],
                    hp_sigma_lib=hp_sigma[gi, bi],
                )
            )
    pd.DataFrame(rows).to_csv(
        os.path.join(os.path.dirname(os.path.abspath(a.out)), 'noise_sigma_table.csv'), index=False
    )
    print('wrote', a.out)


if __name__ == '__main__':
    main()
