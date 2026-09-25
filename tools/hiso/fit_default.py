#!/usr/bin/env python3
"""Fit the default (noise-robust) model's coefficients for src/sharp.cpp model_default(): logistic
regression with ridge 1e-2 on standardised features (tools/evaluate.py) of the user's ratings
(sharp = pass) on es_n50, hf_n, ob_q25 over the rated frames of the manifest, no ISO term.
ob_missing = b_ob * median(ob_q25) (the ob term imputed at the median when ob is not measured).
Also prints the out-of-fold accuracy of the same specification (LOBO, 10-fold x 20).

    SHARP_LIB=build/libsharp.so fit_default.py --box feat.csv
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from eval_b import load, run, W
import evaluate as ev

COLS = ['es_n50', 'hf_n', 'ob_q25']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--box', required=True)
    ap.add_argument('--frames', default=f'{W}/frames.csv')
    a = ap.parse_args()
    _, r = load(a.frames, a.box)
    y = (r.rating == 'sharp').to_numpy(int)
    X = r[COLS].to_numpy(float)
    ok = np.isfinite(X).all(1)
    mu, sd = ev.standardise_fit(X[ok])
    w = ev.fit_logistic((X[ok] - mu) / sd, y[ok], 1e-2)
    raw = w[1:] / sd
    b0 = w[0] - (raw * mu).sum()
    obm = float(np.nanmedian(r.ob_q25))
    print(f'n = {ok.sum()} rated frames with all features ({len(r)} rated)')
    print(f'#define MODEL_B0 {b0:.5f}f\n#define MODEL_BES {raw[0]:.5f}f\n#define MODEL_BHF {raw[1]:.5f}f\n'
          f'#define MODEL_BOB {raw[2]:.5f}f\n#define MODEL_OBMISS {raw[2] * obm:.5f}f')
    run(r, [('default (es_n50, hf_n, ob_q25)', COLS)])
