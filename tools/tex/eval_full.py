#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paired LOBO OOF AUC / accuracy of the default spec (es_c50, es_n50, ob_q25) against the default spec
plus a texture term, on the 249 rated frames, with burst-cluster bootstrap CIs.

    eval_full.py --feat feat.csv --tex tex.csv [--m 0.1 --v 0.25]
tex.csv: crops_tex.py output (E_*, G_* per path), or a feat CSV that already has a 'tex' column.
"""

import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import evaluate as ev  # noqa: E402
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
BASE = ['es_c50', 'es_n50', 'ob_q25']


def tex_of(t, m, v):
    Tf = t.E_b2 - (1 + m) * t.G_b2
    Tc = t.E_b3 - (1 + m) * t.G_b3
    return (np.maximum(Tf, 0) / np.maximum(Tc, 1e-6)).where(Tc >= v * t.G_b3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--tex')
    ap.add_argument('--m', type=float, default=0.1)
    ap.add_argument('--v', type=float, default=0.25)
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--col', default=None, help='use this precomputed column of --tex as the texture term')
    a = ap.parse_args()
    man = pd.read_csv(f'{W}/frames.csv', dtype={'rating': str})
    f = pd.read_csv(a.feat)
    d = man.merge(f, on='path', how='left', validate='1:1')
    if a.tex:
        t = pd.read_csv(a.tex)
        t['tex'] = t[a.col] if a.col else tex_of(t, a.m, a.v)
        d = d.merge(t[['path', 'tex']], on='path', how='left')
    d['grp'] = d.dir.astype(str) + '/' + d.burst.astype(str)
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    r['ltex'] = np.log(r.tex + 0.05)
    y = (r.rating == 'sharp').to_numpy(int)
    g = r.grp.to_numpy()
    print(
        f'{len(r)} rated, {int(y.sum())} sharp, {len(np.unique(g))} bursts; tex NaN {int(r.tex.isna().sum())}; '
        f'edge features NaN (es_c50 or es_n50) {int((r.es_c50.isna() | r.es_n50.isna()).sum())}'
    )
    pb = ev.oof_predict(ev.Spec('b', BASE), r, y, g)
    pb = np.where(np.isfinite(pb), pb, 0.0)
    ug = np.unique(g)
    by = {k: np.nonzero(g == k)[0] for k in ug}
    for name in ['tex', 'ltex']:
        pv = ev.oof_predict(ev.Spec('v', BASE + [name]), r, y, g)
        pv = np.where(np.isfinite(pv), pv, 0.0)
        rng = np.random.default_rng(7)
        da, dacc = [], []
        for _ in range(a.boot):
            ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
            da.append(ev.auc(pv[ii], y[ii]) - ev.auc(pb[ii], y[ii]))
            dacc.append(((pv[ii] >= 0.5) == y[ii]).mean() - ((pb[ii] >= 0.5) == y[ii]).mean())
        ca = np.nanquantile(da, [0.025, 0.975])
        cc = np.nanquantile(dacc, [0.025, 0.975])
        print(
            f'+{name}: OOF AUC {ev.auc(pv, y):.3f} vs default {ev.auc(pb, y):.3f}, diff {ev.auc(pv, y) - ev.auc(pb, y):+.3f} '
            f'[{ca[0]:+.3f}, {ca[1]:+.3f}]; LOBO acc {((pv >= 0.5) == y).mean():.3f} vs {((pb >= 0.5) == y).mean():.3f}, '
            f'diff [{cc[0]:+.3f}, {cc[1]:+.3f}]'
        )
        for lo, hi in ((0, 1600), (1600, 6400), (6400, 12800), (12800, 1e9)):
            k = ((r.iso >= lo) & (r.iso < hi)).to_numpy()
            print(
                f'   [{lo},{hi:.0f}) n={k.sum():3d} AUC {ev.auc(pv[k], y[k]):.3f} vs {ev.auc(pb[k], y[k]):.3f}  '
                f'acc {((pv[k] >= 0.5) == y[k]).mean():.3f} vs {((pb[k] >= 0.5) == y[k]).mean():.3f}'
            )


if __name__ == '__main__':
    main()
