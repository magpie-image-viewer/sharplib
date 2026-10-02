#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Band invariance of candidate logistic models on the ISO ladder.

Each model (a list of feature columns) is fitted, as tools/evaluate.py does (ridge 1e-2 on
standardised features), on all rated frames of the manifest feature file, and then applied to every
rung of the ladder feature file written by ladder_eval.py. A frame passes when p >= 0.5. Reported per
rung: pass agreement with the clean rung, P->F and F->P flips, pass rate, and the median / half-IQR
change of the logit. The labels only fix the direction and scale of each model; the ladder itself
carries no labels, so this is a label-free invariance check of the fitted decision.
A NaN in ob_q25 is imputed with the training median (as model_default's ob_missing); rows with any
other NaN feature are counted as fail.

    python3 tools/ladder/ladder_models.py --feat MANIFEST_FEAT.csv --ladder-feat LADDER_FEAT.csv \
        --spec 'name:es_c50,hf_n,ob_q25' [--spec ...] [--iso-col iso_l2]
A column iso_l2 = log2(iso / 1600) is available (manifest ISO, the ladder rung's equivalent ISO).
"""

import argparse, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import evaluate as ev  # noqa: E402
import _paths  # noqa: E402

W = _paths.data('sharplib_work')


def fit(r, cols):
    X = r[cols].to_numpy(float)
    y = (r.rating == 'sharp').to_numpy(int)
    med = {c: float(np.nanmedian(r[c])) for c in cols}
    if 'ob_q25' in cols:
        j = cols.index('ob_q25')
        X[:, j] = np.where(np.isfinite(X[:, j]), X[:, j], med['ob_q25'])
    ok = np.isfinite(X).all(1)
    mu, sd = ev.standardise_fit(X[ok])
    w = ev.fit_logistic((X[ok] - mu) / sd, y[ok], 1e-2)
    return w, mu, sd, med


def logit(d, cols, model):
    w, mu, sd, med = model
    X = d[cols].to_numpy(float)
    if 'ob_q25' in cols:
        j = cols.index('ob_q25')
        X[:, j] = np.where(np.isfinite(X[:, j]), X[:, j], med['ob_q25'])
    z = w[0] + ((X - mu) / sd) @ w[1:]
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', required=True)
    ap.add_argument('--ladder-feat', required=True)
    ap.add_argument('--frames', default=f'{W}/frames.csv')
    ap.add_argument('--spec', action='append', required=True)
    a = ap.parse_args()
    m = pd.read_csv(a.frames, dtype={'rating': str})
    f = pd.read_csv(a.feat)
    d = m[['path', 'rating', 'iso']].merge(f, on='path', how='inner')
    d['iso_l2'] = np.log2(d.iso / 1600.0)
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    L = pd.read_csv(a.ladder_feat, dtype={'rating': str})
    L['iso_l2'] = np.log2(L.iso_equiv / 1600.0)
    clean = L[L.rung == 'clean'].set_index('idx')
    rungs = [g for g in L.rung.unique() if g != 'clean']
    print(
        f'{"model":>28} {"rung":>6} {"pass agree":>10} {"P->F":>5} {"F->P":>5} {"pass rate":>9} {"dlogit med/hIQR":>16}'
    )
    for s in a.spec:
        name, cols = s.split(':')[0], s.split(':')[1].split(',')
        mod = fit(r, cols)
        zc = pd.Series(logit(clean, cols, mod), index=clean.index)
        pc = zc >= 0
        print(f'{name:>28} {"clean":>6} {"":>10} {"":>5} {"":>5} {pc.mean():9.3f}')
        for g in rungs:
            x = L[L.rung == g].set_index('idx').reindex(clean.index)
            z = pd.Series(logit(x, cols, mod), index=clean.index)
            p = z >= 0
            dz = (z - zc).dropna()
            q1, q3 = np.quantile(dz, [0.25, 0.75])
            print(
                f'{name:>28} {g:>6} {(p == pc).mean():10.3f} {int((pc & ~p).sum()):5d} {int((~pc & p).sum()):5d} '
                f'{p.mean():9.3f} {np.median(dz):+8.3f}/{(q3 - q1) / 2:.3f}'
            )


if __name__ == '__main__':
    main()
