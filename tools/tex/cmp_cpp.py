#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare the library's texture fields (tx, tx_ok, tx_s) with the Python reference (texlib via
run_tex.py) on the real2 crops.  cmp_cpp.py CROPDIR REF_CSV [--isa scalar|avx2|avx512]"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'python'))
import sharplib

ap = argparse.ArgumentParser()
ap.add_argument('crops')
ap.add_argument('ref')
ap.add_argument('--isa', default=None)
ap.add_argument('--out', default=None)
a = ap.parse_args()
if a.isa:
    sharplib.set_isa(a.isa)
idx = pd.read_csv(os.path.join(a.crops, 'index.csv'))
ref = pd.read_csv(a.ref)
rows = []
for r in idx.itertuples():
    Y = cv2.imread(os.path.join(a.crops, r.file.replace('.CR3', '.png')), cv2.IMREAD_GRAYSCALE)
    for bn, bs in (('384', r.b384), ('192', r.b192)):
        box = [int(t) for t in bs.split(',')]
        f = sharplib.measure_u8(Y, box, float(r.iso)).as_dict()
        rows.append(
            dict(
                file=r.file,
                box=int(bn),
                c_tx=f['tx'],
                c_ok=f['tx_ok'],
                c_s=f['tx_s'],
                c_p=f['p_tex'],
                p_sharp=f['p_sharp'],
                band=f['band_name'],
            )
        )
c = pd.DataFrame(rows).merge(ref[['file', 'box', 'iso', 'scene', 'focus', 'tx', 'tx_ok', 's']], on=['file', 'box'])
if a.out:
    c.to_csv(a.out, index=False)
both = c[(c.c_ok == 1) & (c.tx_ok == 1)]
print(f'n {len(c)}  ok agree {(c.c_ok == c.tx_ok).mean():.3f}  both ok {len(both)}')
d = (both.c_tx - both.tx).abs()
print(
    f'|d tx| median {d.median():.4f} p95 {d.quantile(0.95):.4f} max {d.max():.4f}; rel median {(d / both.tx.abs().clip(lower=0.05)).median():.4f}'
)
print(f'|d s| max {(both.c_s - both.s).abs().max():.4f}')
bad = c[c.c_ok != c.tx_ok]
if len(bad):
    print(bad[['file', 'box', 'iso', 'scene', 'focus', 'c_tx', 'tx', 'c_ok', 'tx_ok']].to_string())
print(
    both.assign(d=d)
    .sort_values('d')
    .tail(6)[['file', 'box', 'iso', 'scene', 'focus', 'c_tx', 'tx', 'c_s', 's']]
    .to_string()
)
