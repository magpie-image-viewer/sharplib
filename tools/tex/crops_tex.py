#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Band energies (E_*) and prior grain energies (G_*) over the box of each crop of an extract_crops.py
directory (index.csv with crop, bx0..by1, iso). Same definitions as proto.py.

    crops_tex.py CROP_DIR --prior prior_real1.npz --out tex.csv
"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from proto import Prior, bands, blur, BANDS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('crops')
    ap.add_argument('--prior', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    P = Prior(a.prior, [2.044, 1.880, 1.713, 1.781, 1.935])
    ix = pd.read_csv(os.path.join(a.crops, 'index.csv'))
    rows = []
    for r in ix.itertuples():
        f = os.path.join(a.crops, r.crop)
        y = (np.load(f) if f.endswith('.npy') else cv2.imread(f, cv2.IMREAD_GRAYSCALE)).astype(np.float32)
        d, _ = bands(y)
        G = P.per_pixel(r.iso, blur(y, 4.0))
        sl = (slice(r.by0, r.by1), slice(r.bx0, r.bx1))
        row = dict(path=r.path, iso=r.iso)
        for i, b in enumerate(BANDS):
            row['E_' + b] = float(np.mean(d[i][sl] ** 2))
            row['G_' + b] = float(np.mean(G[i][sl]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
