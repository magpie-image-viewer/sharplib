#!/usr/bin/env python3
"""fa4-swap with the noise-robust features: r52's fa4 classifier (field.focus_abs.classify, read-only
import) with the library's box features in place of fa4's own, detector features unchanged.

Configurations:
  legacy   es_q75 / hf_snr (1.5 x + 0.75, tools/fa4_swap.py) / ob_med, the frame's ISO
  robust   es_n75 and hf_n mapped to the fa_tile75 / fa_hf scale by an affine fit on the frames
           below ISO 1600 (label-free: fa4's own features against the library's, where noise is
           negligible), ob_med; the ISO term is kept as in production ('robust') and, since the
           features no longer drift with noise, also neutralised ('robust_iso1600': iso = 1600)

    fa4_swap_n.py --box feat.csv [--repo <repo>]
Accuracy is reported per ISO bin with a cluster-bootstrap CI over bursts. fa4's coefficients were
fitted in r52 on these ratings, so these figures are in-sample for fa4 (not out of fold).
"""
import argparse, math, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from eval_b import load, BINS, W
import evaluate as ev

SSD = '$R52_DATA'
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
    ap.add_argument('--repo', default='<repo>')
    ap.add_argument('--box', required=True)
    ap.add_argument('--det', default=f'{SSD}/testsel_work/det_ncnn32.csv')
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    from field import focus_abs
    d, _ = load(f'{W}/frames.csv', a.box)
    lo = (d.iso < 1600) & (d.rc == 0)
    es_map = affine(d.es_n75[lo].to_numpy(float), d.fa_tile75[lo].to_numpy(float))
    hf_map = affine(d.hf_n[lo].to_numpy(float), d.fa_hf[lo].to_numpy(float))
    print(f'label-free maps on {int(lo.sum())} frames < ISO 1600: fa_tile75 ~ {es_map[0]:.4f} es_n75 + {es_map[1]:.4f}; '
          f'fa_hf ~ {hf_map[0]:.4f} hf_n + {hf_map[1]:.4f}')
    det = pd.read_csv(a.det)
    det = det.set_index(det.dir + '/' + det.file)
    cfg = {'fa4_ref': [], 'legacy': [], 'robust': [], 'robust_iso1600': []}
    for _, r in d.iterrows():
        key = r.dir + '/' + r.file
        s = det.loc[key] if key in det.index else {}
        dd = (s.get('fa_s_bb'), s.get('fa_s_bbn', 0), s.get('fa_s_cov'), s.get('fa_s_ob25'), s.get('fa_s_bf25'), s.get('fa_s_conf'))
        iso = num(r.iso)
        cfg['fa4_ref'].append(focus_abs.classify(num(r.fa_tile75), int(num(r.fa_tiles, 0)), num(r.fa_hf), iso, num(r.fa_ob), int(num(r.fa_obn, 0)), *dd)[1])
        cfg['legacy'].append(focus_abs.classify(num(r.es_q75), int(num(r.tiles, 0)), num(r.hf_snr) * 1.5 + 0.75, iso,
                                                num(r.ob_med), int(num(r.ob_n, 0)), *dd)[1])
        es = num(r.es_n75) * es_map[0] + es_map[1]
        hf = num(r.hf_n) * hf_map[0] + hf_map[1]
        for name, iv in (('robust', iso), ('robust_iso1600', 1600.0)):
            cfg[name].append(focus_abs.classify(es, int(num(r.tiles_n, 0)), hf, iv, num(r.ob_med), int(num(r.ob_n, 0)), *dd)[1])
    for k, v in cfg.items():
        d['band_' + k] = v
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    y = (r.rating == 'sharp').to_numpy(int)
    g = r.grp.to_numpy()
    hi = (r.iso >= 6400).to_numpy()
    print(f'{"config":16s} {"all [CI]":22s} ' + ' '.join(f'{f"[{a_},{int(b_) if b_ < 1e8 else "inf"})":>12s}' for a_, b_ in BINS) + '  ISO>=6400 [CI]')
    for k in cfg:
        pred = r['band_' + k].isin(PASS).to_numpy(int)
        ci = ev.boot_ci(ev.acc_of(pred, y), g, 1000)
        cih = ev.boot_ci(ev.acc_of(pred[hi], y[hi]), g[hi], 1000)
        per = [(pred[m] == y[m]).mean() for m in (((r.iso >= a_) & (r.iso < b_)).to_numpy() for a_, b_ in BINS)]
        print(f'{k:16s} {ev.fmt_ci((pred == y).mean(), ci):22s} ' + ' '.join(f'{v:12.3f}' for v in per)
              + f'  {ev.fmt_ci((pred[hi] == y[hi]).mean(), cih)}')


if __name__ == '__main__':
    main()
