#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired cluster-bootstrap (over bursts) of the univariate AUC difference between two feature
columns on the rated frames, overall and per ISO bin, plus the ISO-stratified AUC (only
sharp/fail pairs shot at the same ISO are compared), which removes the between-ISO confound
(the share of sharp frames rises with ISO in this data, so any feature that rises with noise
gains pooled AUC without measuring sharpness).

    auc_diff.py feat.csv col_a col_b
"""

import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from eval_b import load, BINS, W


def auc(s, y):
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.min() == y.max():
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_strat(s, y, iso):
    num = den = 0.0
    for v in np.unique(iso):
        k = (iso == v) & np.isfinite(s)
        n1 = y[k].sum()
        n0 = k.sum() - n1
        if n1 == 0 or n0 == 0:
            continue
        num += auc(s[k], y[k]) * n1 * n0
        den += n1 * n0
    return num / den if den else np.nan


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('box')
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--boot', type=int, default=2000)
    x = ap.parse_args()
    _, r = load(f'{W}/frames.csv', x.box)
    y = (r.rating == 'sharp').to_numpy(int)
    g = r.grp.to_numpy()
    ug = np.unique(g)
    idx_of = {k: np.nonzero(g == k)[0] for k in ug}
    rng = np.random.default_rng(1)
    for lo, hi in ((0, 1e9),) + BINS:
        k = ((r.iso >= lo) & (r.iso < hi)).to_numpy()
        sa, sb = r[x.a].to_numpy(float), r[x.b].to_numpy(float)
        d0 = auc(sa[k], y[k]) - auc(sb[k], y[k])
        ds = []
        gk = [q for q in ug if k[idx_of[q]].any()]
        for _ in range(x.boot):
            pick = rng.choice(gk, len(gk))
            ii = np.concatenate([idx_of[q][k[idx_of[q]]] for q in pick])
            ds.append(auc(sa[ii], y[ii]) - auc(sb[ii], y[ii]))
        lo_, hi_ = np.nanquantile(ds, [0.025, 0.975])
        print(
            f'[{lo},{hi if hi < 1e8 else "inf"}) n={k.sum():3d}  AUC({x.a}) - AUC({x.b}) = {d0:+.3f} [{lo_:+.3f}, {hi_:+.3f}]'
            f'   ({auc(sa[k], y[k]):.3f} vs {auc(sb[k], y[k]):.3f})'
        )
    iso = r.iso.to_numpy(float)
    sa, sb = r[x.a].to_numpy(float), r[x.b].to_numpy(float)
    a0, b0 = auc_strat(sa, y, iso), auc_strat(sb, y, iso)
    ds = []
    for _ in range(x.boot):
        ii = np.concatenate([idx_of[q] for q in rng.choice(ug, len(ug))])
        ds.append(auc_strat(sa[ii], y[ii], iso[ii]) - auc_strat(sb[ii], y[ii], iso[ii]))
    lo_, hi_ = np.nanquantile(ds, [0.025, 0.975])
    print(f'ISO-stratified AUC: {x.a} {a0:.3f}, {x.b} {b0:.3f}, difference {a0 - b0:+.3f} [{lo_:+.3f}, {hi_:+.3f}]')
