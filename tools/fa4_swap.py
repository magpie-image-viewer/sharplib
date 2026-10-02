#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Integration check: run the Magpie focus model (field.focus_abs.classify, fa4b) with the library's
box features in place of fa_tile75 / fa_hf / fa_ob, keeping the detector's subject features.
This is what the viewer would compute once frame.py calls the library instead of focus_abs.measure.

    python3 tools/fa4_swap.py --repo /path/to/magpie --frames frames.csv --box feat_box.csv
"""

import argparse, math, os, sys
import numpy as np
import pandas as pd
import _paths

SSD = _paths.data()
PASS = ('sharp', 'likely')


def num(v, d=float('nan')):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return d
    return v if math.isfinite(v) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=_paths.repo_default())
    ap.add_argument('--frames', default=f'{SSD}/sharplib_work/frames.csv')
    ap.add_argument('--box', required=True)
    ap.add_argument('--det', default=f'{SSD}/testsel_work/det_ncnn32.csv')
    ap.add_argument('--hf-scale', type=float, default=1.0, help='multiply the library hf_snr before the fa2 logistic')
    ap.add_argument('--hf-shift', type=float, default=0.0)
    a = ap.parse_args()
    sys.path.insert(0, _paths.repo(a.repo))
    from field import focus_abs

    m = pd.read_csv(a.frames, dtype={'rating': str})
    b = pd.read_csv(a.box)
    d = m.merge(b, on='path', how='left')
    det = pd.read_csv(a.det)
    det = det.set_index(det.dir + '/' + det.file)
    d['key'] = d.dir + '/' + d.file
    rows = []
    for _, r in d.iterrows():
        s = det.loc[r.key] if r.key in det.index else {}
        iso = num(r.iso)
        args_det = (
            s.get('fa_s_bb'),
            s.get('fa_s_bbn', 0),
            s.get('fa_s_cov'),
            s.get('fa_s_ob25'),
            s.get('fa_s_bf25'),
            s.get('fa_s_conf'),
        )
        p_ref, band_ref = focus_abs.classify(
            num(r.fa_tile75), int(num(r.fa_tiles, 0)), num(r.fa_hf), iso, num(r.fa_ob), int(num(r.fa_obn, 0)), *args_det
        )
        hf = num(r.hf_snr) * a.hf_scale + a.hf_shift
        p_lib, band_lib = focus_abs.classify(
            num(r.es_q75), int(num(r.tiles, 0)), hf, iso, num(r.ob_med), int(num(r.ob_n, 0)), *args_det
        )
        rows.append(
            dict(path=r.path, rating=r.rating, iso=iso, band_ref=band_ref, band_lib=band_lib, p_ref=p_ref, p_lib=p_lib)
        )
    o = pd.DataFrame(rows)
    rated = o[o.rating.notna()]
    y = rated.rating == 'sharp'
    acc_ref = (rated.band_ref.isin(PASS) == y).mean()
    acc_lib = (rated.band_lib.isin(PASS) == y).mean()
    print(
        f'{len(o)} frames, {len(rated)} rated; band changes {int((o.band_ref != o.band_lib).sum())}, '
        f'pass changes {int((o.band_ref.isin(PASS) != o.band_lib.isin(PASS)).sum())}, '
        f'|dp| median {float((o.p_ref - o.p_lib).abs().median()):.4f}'
    )
    print(f'accuracy on rated: fa4 with fa4 box features {acc_ref:.3f}; fa4 with library box features {acc_lib:.3f}')
    hi = rated.iso >= 6400
    print(
        f'ISO >= 6400 (n={int(hi.sum())}): ref {(rated.band_ref[hi].isin(PASS) == y[hi]).mean():.3f}  lib {(rated.band_lib[hi].isin(PASS) == y[hi]).mean():.3f}'
    )
    print(pd.crosstab(o.band_ref, o.band_lib, rownames=['fa4 features'], colnames=['library features']))


if __name__ == '__main__':
    main()
