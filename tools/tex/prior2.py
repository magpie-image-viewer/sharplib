#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the per-ISO grain prior for the texture operators (texlib.ops: b2 full, b3 half) from strongly
defocused whole frames (read-only on the CR3s), bands b2, b3, b0: per ISO and 16-level grey bin, the median block variance.

    prior2.py MANIFEST.csv OUT.npz --series B,C,D [--jobs 6]
"""

import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'python'))
import texlib, sharplib


def work(path):
    cv2.setNumThreads(1)
    _, _, jpg = sharplib.cr3_jpeg(path)
    Y = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    B = texlib.blocks(texlib.ops(Y))
    return {k: v.ravel().astype(np.float32) for k, v in B.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest')
    ap.add_argument('out')
    ap.add_argument('--series', default='B,C,D')
    ap.add_argument('--jobs', type=int, default=6)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    # excluded frames are kept: their exclusion is a flicker band over the box, which only moves blocks
    # to darker grey bins (the table is per grey bin); it keeps ISO 51200 (R52_7888) in the prior
    m = m[m.series.isin(a.series.split(','))]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(work, m.path))
    isos = sorted(m.iso.unique())
    E = np.full((len(isos), 3, 16), np.nan)
    for i, iso in enumerate(isos):
        sel = [r for r, s in zip(res, m.iso) if s == iso]
        g = np.concatenate([r['grey'] for r in sel])
        k = np.clip((g // 16).astype(int), 0, 15)
        for bi, b in enumerate(['v2', 'v3', 'v0']):
            e = np.concatenate([r[b] for r in sel])
            for j in range(16):
                if (k == j).sum() >= 300:
                    E[i, bi, j] = np.median(e[k == j])
        print(
            iso,
            'b2',
            ' '.join(f'{np.sqrt(x):.2f}' for x in E[i, 0]),
            '| b3',
            ' '.join(f'{np.sqrt(x):.2f}' for x in E[i, 1]),
            '| b0',
            ' '.join(f'{np.sqrt(x):.2f}' for x in E[i, 2]),
        )
    np.savez(a.out, iso=np.array(isos, float), E=E)


if __name__ == '__main__':
    main()
