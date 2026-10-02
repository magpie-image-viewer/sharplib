# SPDX-License-Identifier: GPL-3.0-or-later
"""Load SHARP_GRAIN_DUMP block files into per-frame estimator tables (hiso-grain experiments)."""

import numpy as np, pandas as pd

OPS = ['hp', 'dog', 'gy', 'g2', 'g05']
COLS = ['tag', 'iso', 'W', 'H', 'x0', 'y0', 'x1', 'y1', 'blk', 'range', 'mean'] + OPS


def load(path):
    d = pd.read_csv(path, header=None, names=COLS)
    d['fid'] = d.tag.astype(str) + '|' + d.x0.astype(str) + ',' + d.y0.astype(str)
    return d


def estimators(d, quants=(0.02, 0.05, 0.1, 0.25)):
    rows = []
    for fid, g in d.groupby('fid', sort=False):
        r = dict(fid=fid, tag=g.tag.iloc[0], iso=g.iso.iloc[0], nblk=len(g))
        thr = np.quantile(g['range'], 0.25)
        fl = g[g['range'] <= thr]
        r['grey_flat'] = fl['mean'].median()
        for op in OPS:
            v = fl[op].dropna().to_numpy()
            r[f'base_{op}'] = max(np.median(v), 0) if len(v) else np.nan
            a = g[op].dropna().to_numpy()
            for q in quants:
                r[f'q{int(q * 100):02d}_{op}'] = max(np.quantile(a, q), 0) if len(a) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
