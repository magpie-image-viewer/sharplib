#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure the shared realistic-noise ISO ladder (agent A's make_ladder.py output: ladder.csv with one
JPEG crop per frame and rung) with this library and report invariance against the clean rung for any
feature columns (tools/ladder/ladder_eval.py is the main ladder report).

    SHARP_LIB=build/libsharp.so ladder_b.py --ladder $MAGPIE_DATA/sharplib_work/hiso/A/ladder/ladder.csv --out feats.csv [--feats a,b,...]
"""

import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
import sharplib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

PASS = ('sharp', 'likely')
DEF = 'noise_sigma,es_q50,es_q75,tiles,hf_snr,hp_snr,ob_med,ob_q25,ob_n,p_sharp'


def measure(lad, iso_mode):
    rows = []
    for r in lad.itertuples():
        box = tuple(int(v) for v in r.box.split(','))
        with open(r.jpg, 'rb') as fh:
            b = fh.read()
        iso = float(r.iso_equiv) if iso_mode == 'rung' else float(iso_mode)
        try:
            f = sharplib.measure_jpeg(b, box, iso)
        except sharplib.SharpError:
            continue
        d = f.as_dict()
        d.pop('box', None)
        d.update(idx=r.idx, rung=r.rung, iso_equiv=r.iso_equiv, src_path=r.src_path, burst=r.burst, rating=r.rating)
        rows.append(d)
    return pd.DataFrame(rows)


def report(m, feats, pcol='p_sharp', bcol='band_name'):
    clean = m[m.rung == 'clean'].set_index('idx')
    rungs = [r for r in ['3200', '6400', '12800', '25600'] if r in set(m.rung.astype(str))]
    out = []
    for f in feats:
        a = clean[f].astype(float)
        row = {'feature': f, 'clean_sd': float(np.nanstd(a))}
        for rg in rungs:
            x = m[m.rung.astype(str) == rg].set_index('idx').reindex(clean.index)
            b = x[f].astype(float)
            both = a.notna() & b.notna()
            dd = (b - a)[both]
            if len(dd):
                q1, q3 = np.quantile(dd, [0.25, 0.75])
                row[rg] = f'{np.median(dd):+.3f}/{(q3 - q1) / 2:.3f}'
                row[rg + '_z'] = np.median(dd) / row['clean_sd'] if row['clean_sd'] > 0 else np.nan
            row[rg + '_nan'] = float((a.notna() != b.notna()).mean())
        out.append(row)
    t = pd.DataFrame(out).set_index('feature')
    print('bias/spread (median / half-IQR of noisy - clean); _z = bias / clean sd')
    print(t[[c for c in t.columns if not c.endswith('_nan')]].to_string(float_format=lambda v: f'{v:.3f}'))
    if bcol in m.columns:
        cp = clean[bcol].isin(PASS)
        print(f'band: clean pass rate {cp.mean():.3f}')
        for rg in rungs:
            x = m[m.rung.astype(str) == rg].set_index('idx').reindex(clean.index)
            xp = x[bcol].isin(PASS)
            print(
                f'  {rg:>6}: band agree {(x[bcol] == clean[bcol]).mean():.3f}  pass agree {(xp == cp).mean():.3f}  '
                f'P->F {int((cp & ~xp).sum())}  F->P {int((~cp & xp).sum())}  |dp| med {np.nanmedian(np.abs(x[pcol] - clean[pcol])):.3f}'
            )
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladder', default=_paths.data('sharplib_work', 'hiso', 'A', 'ladder', 'ladder.csv'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--feats', default=DEF)
    ap.add_argument('--iso', default='rung', help="'rung' (the rung's equivalent ISO, as in production) or a fixed ISO")
    ap.add_argument('--reuse', action='store_true')
    a = ap.parse_args()
    if a.reuse and os.path.exists(a.out):
        m = pd.read_csv(a.out, dtype={'rating': str})
    else:
        m = measure(pd.read_csv(a.ladder, dtype={'rating': str}), a.iso)
        m.to_csv(a.out, index=False)
    report(m, a.feats.split(','))
