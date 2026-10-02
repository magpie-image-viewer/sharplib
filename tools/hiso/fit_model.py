#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fit a logistic model's coefficients for src/sharp.cpp and report its out-of-fold accuracy.

Ridge 1e-2 on standardised features (tools/evaluate.py) of the user's ratings (sharp = pass) over
the rated frames of the manifest, no ISO term unless iso_l2 is among the columns. ob_missing =
b_ob * median(ob_q25) (the ob term imputed at the median when ob is not measured). The coefficients
are printed in the raw feature units that model_default() uses; the accuracy printed below them is
out of fold for the same specification (LOBO, 10-fold x 20 grouped by burst, cluster-bootstrap CI).

    SHARP_LIB=build/libsharp.so fit_model.py --box feat.csv --cols es_c50,es_n50,ob_q25
feat.csv: build/sharp_cli --out feat.csv $MAGPIE_DATA/sharplib_work/frames.csv (the library's own decode and box).
"""

import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from eval_b import load, run, W
import evaluate as ev

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--box', required=True)
    ap.add_argument('--frames', default=f'{W}/frames.csv')
    ap.add_argument('--cols', default='es_c50,es_n50,ob_q25')
    a = ap.parse_args()
    cols = a.cols.split(',')
    _, r = load(a.frames, a.box)
    y = (r.rating == 'sharp').to_numpy(int)
    X = r[cols].to_numpy(float)
    ok = np.isfinite(X).all(1)
    mu, sd = ev.standardise_fit(X[ok])
    w = ev.fit_logistic((X[ok] - mu) / sd, y[ok], 1e-2)
    raw = w[1:] / sd
    b0 = w[0] - (raw * mu).sum()
    print(f'n = {ok.sum()} rated frames with all features ({len(r)} rated)')
    print(f'b0 {b0:.5f}  ' + '  '.join(f'{c} {v:.5f}' for c, v in zip(cols, raw)))
    if 'ob_q25' in cols:
        print(f'ob_missing {raw[cols.index("ob_q25")] * float(np.nanmedian(r.ob_q25)):.5f}')
    run(r, [(a.cols, cols)])
