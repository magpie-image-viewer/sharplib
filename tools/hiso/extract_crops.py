#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract the grey box crops (box + 64 px margin, clipped) of a manifest from the CR3s' embedded
JPEGs into PNG files, plus an index CSV with the box in crop coordinates. Read-only on the CR3s.

    extract_crops.py MANIFEST.csv OUT_DIR [--box-col af_box]
"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
import sharplib

MARGIN = 64


def parse_box(s):
    v = [float(t) for t in str(s).replace(',', ' ').split()]
    return [int(round(t)) for t in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('out')
    ap.add_argument('--box-col', default='af_box')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    m = pd.read_csv(a.manifest, dtype={'rating': str})
    rows = []
    for i, r in m.iterrows():
        if not isinstance(r[a.box_col], str):
            continue
        b = parse_box(r[a.box_col])
        name = f'{r.dir}_{os.path.splitext(r.file)[0]}.png'
        dst = os.path.join(a.out, name)
        _, _, jpg = sharplib.cr3_jpeg(r.path)
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
        H, W = img.shape
        cx0, cy0 = max(0, b[0] - MARGIN), max(0, b[1] - MARGIN)
        cx1, cy1 = min(W, b[2] + MARGIN), min(H, b[3] + MARGIN)
        crop = np.ascontiguousarray(img[cy0:cy1, cx0:cx1])
        cv2.imwrite(dst, crop)
        rows.append(
            dict(
                path=r.path,
                crop=name,
                bx0=b[0] - cx0,
                by0=b[1] - cy0,
                bx1=b[2] - cx0,
                by1=b[3] - cy0,
                cx0=cx0,
                cy0=cy0,
                iso=r.iso,
            )
        )
        if i % 50 == 0:
            print(i, name, crop.shape, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'index.csv'), index=False)


if __name__ == '__main__':
    main()
