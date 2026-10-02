#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Decode the embedded JPEG luma of the real2 ISO-ladder frames (read-only on the CR3s) and write
OUT/crops/<file>.png   the box384 crop plus a 128 px margin (grey uint8), and OUT/crops/index.csv
OUT/blocks/<file>.npz  per 16 px block of the whole frame: mean grey and the energy of a set of
                       octave band-passes (for a label-free per-ISO grain reference)

  extract_real2.py MANIFEST.csv OUT [--jobs 6]
"""

import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
import sharplib

MARGIN = 128
SIG = [0.5, 1.0, 2.0, 4.0]


def box(s):
    return [int(round(float(t))) for t in str(s).replace(',', ' ').split()]


def blur(y, s):
    r = int(np.ceil(3 * s))
    return cv2.GaussianBlur(y, (2 * r + 1, 2 * r + 1), s, borderType=cv2.BORDER_REFLECT)


def work(args):
    r, out = args
    cv2.setNumThreads(1)
    stem = os.path.splitext(r['file'])[0]
    _, _, jpg = sharplib.cr3_jpeg(r['path'])
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE)
    H, W = img.shape
    b = box(r['box384'])
    cx0, cy0, cx1, cy1 = max(0, b[0] - MARGIN), max(0, b[1] - MARGIN), min(W, b[2] + MARGIN), min(H, b[3] + MARGIN)
    cv2.imwrite(os.path.join(out, 'crops', stem + '.png'), img[cy0:cy1, cx0:cx1])
    y = img.astype(np.float32)
    g = [y] + [blur(y, s) for s in SIG]
    H16, W16 = H // 16, W // 16

    def blk(a):
        return a[: H16 * 16, : W16 * 16].reshape(H16, 16, W16, 16).mean(axis=(1, 3)).astype(np.float32)

    res = dict(grey=blk(y))
    names = ['b0', 'b1', 'b2', 'b3']  # Y-G0.5, G0.5-G1, G1-G2, G2-G4
    for i, n in enumerate(names):
        d = g[i] - g[i + 1]
        res[n] = blk(d * d)
    hp = y - g[2]
    res['hp'] = blk(hp * hp)
    np.savez_compressed(os.path.join(out, 'blocks', stem + '.npz'), **res)
    bb = box(r['af_box'])
    return dict(
        file=r['file'],
        iso=r['iso'],
        scene=r['scene'],
        focus=r['focus'],
        exclude=r['exclude'],
        cx0=cx0,
        cy0=cy0,
        b384=f'{b[0] - cx0},{b[1] - cy0},{b[2] - cx0},{b[3] - cy0}',
        b192=f'{bb[0] - cx0},{bb[1] - cy0},{bb[2] - cx0},{bb[3] - cy0}',
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('out')
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'crops'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'blocks'), exist_ok=True)
    m = pd.read_csv(a.manifest)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(work, [(r, a.out) for r in m.to_dict('records')]))
    pd.DataFrame(rows).to_csv(os.path.join(a.out, 'crops', 'index.csv'), index=False)
    print('done', len(rows))


if __name__ == '__main__':
    main()
