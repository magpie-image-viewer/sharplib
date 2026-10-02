#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-ISO table over the full manifest: label-free band shares on every frame, and accuracy, AUC and
balanced accuracy per ISO bin on the user-rated frames (out of fold, plus the shipped model in sample).

    iso_table.py --box feat.csv [--frames frames.csv] [--spec 'name:col1,col2,...' ...]

feat.csv: build/sharp_cli --out feat.csv $MAGPIE_DATA/sharplib_work/frames.csv (the library's own decode, box and default model).
Rows:
  all frames      number of frames per bin and the share the library passes (band sharp or likely);
                  no labels involved
  shipped         the library's own band from model_default() on the rated frames. IN SAMPLE: the
                  default model was fitted on these frames (tools/hiso/fit_model.py)
  OOF <spec>      the same logistic specification fitted out of fold, leave-one-burst-out (as
                  tools/evaluate.py; pass = p >= 0.5), per bin accuracy / AUC / balanced accuracy
  all-fail        the trivial classifier: its accuracy is the share of fails in the bin
Ground truth: the user's ratings only (sharp = pass).
"""

import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from eval_b import load, BINS, W
import evaluate as ev

PASS = ('sharp', 'likely')


def bal_acc(pred, y):
    if y.sum() == 0 or (1 - y).sum() == 0:
        return float('nan')
    return 0.5 * (((pred == 1) & (y == 1)).sum() / y.sum() + ((pred == 0) & (y == 0)).sum() / (1 - y).sum())


def safe_auc(s, y):
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    return ev.auc(s, y) if 0 < y.sum() < len(y) else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default=f'{W}/frames.csv')
    ap.add_argument('--box', required=True)
    ap.add_argument('--spec', action='append', default=None)
    a = ap.parse_args()
    specs = a.spec or ['default:es_c50,es_n50,ob_q25', 'legacy:es_q75,hf_snr,hp_snr,ob_q25,iso_l2']
    d, r = load(a.frames, a.box)
    names = [f'[{lo},{int(hi) if hi < 1e8 else "inf"})' for lo, hi in BINS]
    bins_all = [((d.iso >= lo) & (d.iso < hi)).to_numpy() for lo, hi in BINS]
    bins_r = [((r.iso >= lo) & (r.iso < hi)).to_numpy() for lo, hi in BINS]
    y = (r.rating == 'sharp').to_numpy(int)
    print('| row | ' + ' | '.join(names) + ' | all |')
    print('|---|' + '---|' * (len(BINS) + 1))
    ok = (d.rc == 0).to_numpy()
    passes = d.band.isin(PASS).to_numpy()
    cells = [f'{int((k & ok).sum())} / {passes[k & ok].mean():.3f}' for k in bins_all]
    print(
        '| all frames: n / pass share (label-free) | '
        + ' | '.join(cells)
        + f' | {int(ok.sum())} / {passes[ok].mean():.3f} |'
    )
    cells = [f'{int(k.sum())} / {y[k].mean():.3f}' for k in bins_r]
    print('| rated: n / sharp share | ' + ' | '.join(cells) + f' | {len(y)} / {y.mean():.3f} |')
    cells = [f'{1 - y[k].mean():.3f}' for k in bins_r]
    print('| all-fail accuracy | ' + ' | '.join(cells) + f' | {1 - y.mean():.3f} |')
    pred = r.band.isin(PASS).to_numpy(int)
    ps = r.p_sharp.to_numpy(float)
    cells = [
        f'{(pred[k] == y[k]).mean():.3f} / {safe_auc(ps[k], y[k]):.3f} / {bal_acc(pred[k], y[k]):.3f}' for k in bins_r
    ]
    print(
        '| shipped model, in sample: acc / AUC / bal acc | '
        + ' | '.join(cells)
        + f' | {(pred == y).mean():.3f} / {safe_auc(ps, y):.3f} / {bal_acc(pred, y):.3f} |'
    )
    g = r.grp.to_numpy()
    for s in specs:
        name, cols = s.split(':')[0], s.split(':')[1].split(',')
        p = ev.oof_predict(ev.Spec(name, cols), r, y, g, None, 1e-2)
        pr = (np.where(np.isfinite(p), p, 0) >= 0.5).astype(int)
        ci = ev.boot_ci(ev.acc_of(pr, y), g, 1000)
        cells = [
            f'{(pr[k] == y[k]).mean():.3f} / {safe_auc(p[k], y[k]):.3f} / {bal_acc(pr[k], y[k]):.3f}' for k in bins_r
        ]
        print(
            f'| OOF (LOBO) {name}: acc / AUC / bal acc | '
            + ' | '.join(cells)
            + f' | {ev.fmt_ci((pr == y).mean(), ci)} / {safe_auc(p, y):.3f} / {bal_acc(pr, y):.3f} |'
        )


if __name__ == '__main__':
    main()
