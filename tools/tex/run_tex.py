#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compute the texture measure (texlib) on crop sets, on the library's region (box + 32 px margin).

    run_tex.py real2  --tex $MAGPIE_DATA/sharplib_work/hiso/tex --prior prior2_real1.npz --out real2_tx.csv
    run_tex.py crops  --crops DIR (extract_crops.py index) --prior ... --out rated_tx.csv
Variants per row: grain = min(frame, prior) (tx), prior only (tx_p), frame only (tx_f).
"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import texlib

MARG = 32


def region(Y, box):
    x0, y0, x1, y1 = box
    H, W = Y.shape
    cx0, cy0, cx1, cy1 = max(0, x0 - MARG), max(0, y0 - MARG), min(W, x1 + MARG), min(H, y1 + MARG)
    return Y[cy0:cy1, cx0:cx1], (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)


def all_variants(Y, box, iso, P, m, v, c, smax=2.0):
    R, b = region(Y, box)
    out = {}
    for tag, uf, up in (('', True, True), ('_p', False, True), ('_f', True, False)):
        r = texlib.measure(R, b, iso, P, m, v, uf, up, c, smax)
        for k, val in r.items():
            if tag == '' or k in ('tx', 'tx_ok', 'G2', 'G3', 's'):
                out[k + tag] = val
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['real2', 'crops'])
    ap.add_argument('--tex')
    ap.add_argument('--crops')
    ap.add_argument('--prior', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--m', type=float, default=0.1)
    ap.add_argument('--v', type=float, default=0.25)
    ap.add_argument('--c', type=float, default=1.25)
    ap.add_argument('--smax', type=float, default=2.0)
    a = ap.parse_args()
    P = texlib.Prior(a.prior)
    rows = []
    if a.mode == 'real2':
        ix = pd.read_csv(os.path.join(a.tex, 'crops', 'index.csv'))
        for r in ix.itertuples():
            Y = cv2.imread(os.path.join(a.tex, 'crops', r.file[:-4] + '.png'), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            for bn, bs in ((192, r.b192), (384, r.b384)):
                box = [int(t) for t in bs.split(',')]
                row = dict(file=r.file, iso=r.iso, scene=r.scene, focus=r.focus, exclude=r.exclude, box=bn)
                row.update(all_variants(Y, box, r.iso, P, a.m, a.v, a.c, a.smax))
                rows.append(row)
    else:
        ix = pd.read_csv(os.path.join(a.crops, 'index.csv'))
        for r in ix.itertuples():
            f = os.path.join(a.crops, r.crop)
            Y = (np.load(f) if f.endswith('.npy') else cv2.imread(f, cv2.IMREAD_GRAYSCALE)).astype(np.float32)
            row = dict(path=r.path, iso=r.iso)
            row.update(all_variants(Y, (r.bx0, r.by0, r.bx1, r.by1), r.iso, P, a.m, a.v, a.c, a.smax))
            rows.append(row)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print('wrote', a.out, len(rows))


if __name__ == '__main__':
    main()
