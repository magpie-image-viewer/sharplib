#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Out-of-fold accuracy per ISO bin for chosen feature sets (reuses tools/evaluate.py).

eval_b.py --box feat.csv [--frames frames.csv] --spec 'name:col1,col2,...' ...
"""

import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import evaluate as ev
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
BINS = ((0, 1600), (1600, 6400), (6400, 12800), (12800, 1e9))


def load(frames, box, extra=None):
    m = pd.read_csv(frames, dtype={'rating': str})
    b = pd.read_csv(box)
    d = m.merge(b, on='path', how='left', validate='1:1')
    d['iso_l2'] = np.log2(d.iso / 1600.0)
    d['grp'] = d.dir.astype(str) + '/' + d.burst.astype(str)
    if extra is not None:
        extra(d)
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    return d, r


def run(r, specs, repeats=20, lam=1e-2, boot=1000):
    y = (r.rating == 'sharp').to_numpy(int)
    groups = r.grp.to_numpy()
    hi = (r.iso >= 6400).to_numpy()
    lo = (r.iso < 1600).to_numpy()
    out = {}
    print(
        f'{"model":44s} {"LOBO":22s} {"kf20":6s} {"AUC":6s} '
        + ' '.join(f'{f"[{a},{int(b) if b < 1e8 else "inf"})":>12s}' for a, b in BINS)
        + f' {"ISO>=6400 [CI]":24s}'
    )
    for name, cols in specs:
        sp = ev.Spec(name, cols)
        p = ev.oof_predict(sp, r, y, groups, None, lam)
        pred = (np.where(np.isfinite(p), p, 0) >= 0.5).astype(int)
        accs = []
        for rep in range(repeats):
            pk = ev.oof_predict(sp, r, y, groups, ev.kfold_groups(groups, 10, rep), lam)
            accs.append(((np.where(np.isfinite(pk), pk, 0) >= 0.5).astype(int) == y).mean())
        acc = (pred == y).mean()
        ci = ev.boot_ci(ev.acc_of(pred, y), groups, boot)
        cih = ev.boot_ci(ev.acc_of(pred[hi], y[hi]), groups[hi], boot)
        fin = np.isfinite(p)
        per = []
        for a, b in BINS:
            k = ((r.iso >= a) & (r.iso < b)).to_numpy()
            per.append((pred[k] == y[k]).mean())
        print(
            f'{name:44s} {ev.fmt_ci(acc, ci):22s} {np.mean(accs):.3f}  {ev.auc(p[fin], y[fin]):.3f} '
            + ' '.join(f'{v:12.3f}' for v in per)
            + f' {ev.fmt_ci((pred[hi] == y[hi]).mean(), cih):24s}'
        )
        out[name] = p
        pa, ba = [], []
        for a, b in BINS:
            k = ((r.iso >= a) & (r.iso < b)).to_numpy() & fin
            pa.append(ev.auc(p[k], y[k]))
            kk = ((r.iso >= a) & (r.iso < b)).to_numpy()
            tp = (pred[kk] == 1) & (y[kk] == 1)
            tn = (pred[kk] == 0) & (y[kk] == 0)
            ba.append(0.5 * (tp.sum() / max(1, y[kk].sum()) + tn.sum() / max(1, (1 - y[kk]).sum())))
        print(
            f'{"   per-bin AUC / balanced acc":44s} {"":22s} {"":6s} {"":6s} '
            + ' '.join(f'{u:5.3f}/{v:5.3f}'.rjust(12) for u, v in zip(pa, ba))
        )
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=f'{W}/frames.csv')
    ap.add_argument('--box', required=True)
    ap.add_argument('--spec', action='append', required=True)
    ap.add_argument('--repeats', type=int, default=20)
    a = ap.parse_args()
    d, r = load(a.frames, a.box)
    print(f'{len(r)} rated frames')
    y = (r.rating == 'sharp').to_numpy(int)
    print(
        'per-bin n / share sharp / trivial all-fail acc: '
        + '  '.join(
            f'[{a},{b:.0f}) {k.sum()} / {y[k].mean():.3f} / {1 - y[k].mean():.3f}'
            for a, b in BINS
            for k in [((r.iso >= a) & (r.iso < b)).to_numpy()]
        )
    )
    specs = [(s.split(':')[0], s.split(':')[1].split(',')) for s in a.spec]
    run(r, specs, a.repeats)
