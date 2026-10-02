#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""fa4-swap with the noise-robust features: Magpie's fa4 classifier (field.focus_abs.classify, read-only
import) with the library's box features in place of fa4's own, detector features unchanged.

Configurations:
  legacy   es_q75 / hf_snr (1.5 x + 0.75, tools/fa4_swap.py) / ob_med, the frame's ISO
  robust   es_n75 and hf_n mapped to the fa_tile75 / fa_hf scale by an affine fit on the frames
           below ISO 1600 (label-free: fa4's own features against the library's, where noise is
           negligible), ob_med; the ISO term is kept as in production ('robust') and, since the
           features no longer drift with noise, also neutralised ('robust_iso1600': iso = 1600)
  es_c     as robust with es_c75 in place of es_n75 (ISO term neutralised)
  lib_p    fa4's box probability replaced by the library's own p_sharp (the default contrast model,
           no ISO term); the detector stage (p_bird, wrong-part and no-bird rules) is fa4's, unchanged.
           fa4's p_bird weights were fitted on fa4's box p, so this is a drop-in check, not a refit.

    fa4_swap_n.py --box feat.csv [--repo <Magpie checkout>]
Accuracy is reported per ISO bin with a cluster-bootstrap CI over bursts. fa4's coefficients were
fitted in Magpie on these ratings, so these figures are in-sample for fa4 (not out of fold).
"""

import argparse, math, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from eval_b import load, BINS, W
import evaluate as ev
import _paths  # noqa: E402

SSD = _paths.data()
PASS = ('sharp', 'likely')


def num(v, d=float('nan')):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    return v if math.isfinite(v) else d


def affine(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    A = np.c_[x[ok], np.ones(ok.sum())]
    return np.linalg.lstsq(A, y[ok], rcond=None)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=_paths.repo_default())
    ap.add_argument('--box', required=True)
    ap.add_argument('--det', default=f'{SSD}/testsel_work/det_ncnn32.csv')
    a = ap.parse_args()
    sys.path.insert(0, _paths.repo(a.repo))
    from field import focus_abs

    d, _ = load(f'{W}/frames.csv', a.box)
    lo = (d.iso < 1600) & (d.rc == 0)
    es_map = affine(d.es_n75[lo].to_numpy(float), d.fa_tile75[lo].to_numpy(float))
    hf_map = affine(d.hf_n[lo].to_numpy(float), d.fa_hf[lo].to_numpy(float))
    print(
        f'label-free maps on {int(lo.sum())} frames < ISO 1600: fa_tile75 ~ {es_map[0]:.4f} es_n75 + {es_map[1]:.4f}; '
        f'fa_hf ~ {hf_map[0]:.4f} hf_n + {hf_map[1]:.4f}'
    )
    det = pd.read_csv(a.det)
    det = det.set_index(det.dir + '/' + det.file)
    esc_map = affine(d.es_c75[lo].to_numpy(float), d.fa_tile75[lo].to_numpy(float))
    cfg = {'fa4_ref': [], 'legacy': [], 'robust': [], 'robust_iso1600': [], 'es_c': [], 'lib_p': []}
    p_fa4 = focus_abs.p_sharp
    for _, r in d.iterrows():
        key = r.dir + '/' + r.file
        s = det.loc[key] if key in det.index else {}
        dd = (
            s.get('fa_s_bb'),
            s.get('fa_s_bbn', 0),
            s.get('fa_s_cov'),
            s.get('fa_s_ob25'),
            s.get('fa_s_bf25'),
            s.get('fa_s_conf'),
        )
        iso = num(r.iso)
        cfg['fa4_ref'].append(
            focus_abs.classify(
                num(r.fa_tile75), int(num(r.fa_tiles, 0)), num(r.fa_hf), iso, num(r.fa_ob), int(num(r.fa_obn, 0)), *dd
            )[1]
        )
        cfg['legacy'].append(
            focus_abs.classify(
                num(r.es_q75),
                int(num(r.tiles, 0)),
                num(r.hf_snr) * 1.5 + 0.75,
                iso,
                num(r.ob_med),
                int(num(r.ob_n, 0)),
                *dd,
            )[1]
        )
        es = num(r.es_n75) * es_map[0] + es_map[1]
        hf = num(r.hf_n) * hf_map[0] + hf_map[1]
        for name, iv in (('robust', iso), ('robust_iso1600', 1600.0)):
            cfg[name].append(
                focus_abs.classify(es, int(num(r.tiles_n, 0)), hf, iv, num(r.ob_med), int(num(r.ob_n, 0)), *dd)[1]
            )
        esc = num(r.es_c75) * esc_map[0] + esc_map[1]
        cfg['es_c'].append(
            focus_abs.classify(esc, int(num(r.tiles_c, 0)), hf, 1600.0, num(r.ob_med), int(num(r.ob_n, 0)), *dd)[1]
        )
        p_lib = num(r.p_sharp)
        focus_abs.p_sharp = lambda t75, hf_, iso_: p_lib  # in-memory only: classify() looks p_sharp up at call time
        try:
            cfg['lib_p'].append(
                focus_abs.classify(
                    float('nan'), int(num(r.tiles_c, 0)), hf, iso, num(r.ob_med), int(num(r.ob_n, 0)), *dd
                )[1]
            )
        finally:
            focus_abs.p_sharp = p_fa4
    for k, v in cfg.items():
        d['band_' + k] = v
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    y = (r.rating == 'sharp').to_numpy(int)
    g = r.grp.to_numpy()
    hi = (r.iso >= 6400).to_numpy()
    print(
        f'{"config":16s} {"all [CI]":22s} '
        + ' '.join(f'{f"[{a_},{int(b_) if b_ < 1e8 else "inf"})":>12s}' for a_, b_ in BINS)
        + '  ISO>=6400 [CI]'
    )
    for k in cfg:
        pred = r['band_' + k].isin(PASS).to_numpy(int)
        ci = ev.boot_ci(ev.acc_of(pred, y), g, 1000)
        cih = ev.boot_ci(ev.acc_of(pred[hi], y[hi]), g[hi], 1000)
        per = [(pred[m] == y[m]).mean() for m in (((r.iso >= a_) & (r.iso < b_)).to_numpy() for a_, b_ in BINS)]
        print(
            f'{k:16s} {ev.fmt_ci((pred == y).mean(), ci):22s} '
            + ' '.join(f'{v:12.3f}' for v in per)
            + f'  {ev.fmt_ci((pred[hi] == y[hi]).mean(), cih)}'
        )


if __name__ == '__main__':
    main()
