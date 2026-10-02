#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure extracted crops (extract_crops.py) with the library; optional per-crop transform.

measure_crops.py CROP_DIR OUT.csv
"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
import sharplib


def measure_dir(cdir, transform=None, iso_override=None):
    idx = pd.read_csv(os.path.join(cdir, 'index.csv'))
    rows = []
    for _, r in idx.iterrows():
        img = cv2.imread(os.path.join(cdir, r.crop), cv2.IMREAD_GRAYSCALE)
        if transform is not None:
            img = transform(img, r)
        iso = r.iso if iso_override is None else iso_override
        try:
            f = sharplib.measure_u8(np.ascontiguousarray(img), (r.bx0, r.by0, r.bx1, r.by1), iso)
            d = f.as_dict()
            d['rc'] = 0
        except sharplib.SharpError:
            d = {'rc': -1}
        d['path'] = r.path
        rows.append(d)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cdir')
    ap.add_argument('out')
    a = ap.parse_args()
    measure_dir(a.cdir).to_csv(a.out, index=False)
