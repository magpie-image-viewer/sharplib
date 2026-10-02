#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-ISO grain prior from strongly defocused frames: for each ISO and 16-level grey bin, the median
16 px block energy of each band (b0 Y-G0.5, b1 G0.5-G1, b2 G1-G2, b3 G2-G4, hp Y-G1), pooled over the
frames of that ISO. Input: the blocks/ written by extract_real2.py.

    grain_prior.py BLOCKS_DIR INDEX.csv OUT.npz --series B,C,D
"""

import argparse, os
import numpy as np, pandas as pd

BANDS = ['b0', 'b1', 'b2', 'b3', 'hp']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('blocks')
    ap.add_argument('index')
    ap.add_argument('out')
    ap.add_argument('--manifest')
    ap.add_argument('--series', default='B,C,D')
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    m = m[m.series.isin(a.series.split(',')) & (m.exclude.isna() | (m.exclude == 0))]
    isos = sorted(m.iso.unique())
    E = np.full((len(isos), len(BANDS), 16), np.nan)
    N = np.zeros((len(isos), 16), int)
    for i, iso in enumerate(isos):
        gs, es = [], {b: [] for b in BANDS}
        for f in m[m.iso == iso].file:
            z = np.load(os.path.join(a.blocks, f[:-4] + '.npz'))
            gs.append(z['grey'].ravel())
            for b in BANDS:
                es[b].append(z[b].ravel())
        g = np.concatenate(gs)
        k = np.clip((g // 16).astype(int), 0, 15)
        for j in range(16):
            s = k == j
            N[i, j] = s.sum()
            if s.sum() >= 300:
                for bi, b in enumerate(BANDS):
                    E[i, bi, j] = np.median(np.concatenate(es[b])[s])
    np.savez(a.out, iso=np.array(isos, float), bands=np.array(BANDS), E=E, N=N)
    for bi, b in enumerate(BANDS):
        print(b, 'sigma by ISO (rows) x grey bin (cols 0..15)')
        for i, iso in enumerate(isos):
            print(f'{iso:6d}', ' '.join('  -  ' if not np.isfinite(v) else f'{np.sqrt(v):5.2f}' for v in E[i, bi]))


if __name__ == '__main__':
    main()
