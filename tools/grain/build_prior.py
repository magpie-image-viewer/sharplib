#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-ISO grain prior of the R5 II embedded JPEG (NR off, Fine Detail 4) from flat real-ladder series.

Sources: second real ladder (cat F, cat O, wall O: boxes with flat areas or no texture in focus) and
the first real ladder (series B and D, defocused; C left out, it sits 1.2-1.3x above the rest). Per
ISO and operator, the median over sources of the per-frame flattest-quarter grain energy
(NLF-normalised, grey levels^2); then a running maximum over ISO (grain does not fall with ISO).

    build_prior.py --est1 est_real1.csv --est2 est_real2.csv --out grain_prior.csv
"""

import argparse, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
OPS = ['hp', 'dog', 'gy', 'g2', 'g05']
FLAT = ['cat_F', 'cat_O', 'wall_O', 'r1B', 'r1D']


def flat_frames(est1, est2):
    e2 = pd.read_csv(est2)
    m2 = pd.read_csv(f'{W}/hiso/real2/real2_manifest.csv', keep_default_na=False)
    a = m2[m2.exclude == ''][['path', 'series']].merge(e2, left_on='path', right_on='tag')
    e1 = pd.read_csv(est1)
    m1 = pd.read_csv(f'{W}/hiso/real/real_manifest.csv', keep_default_na=False)
    b = m1[m1.exclude == ''][['path', 'series']].merge(e1, left_on='path', right_on='tag')
    b['series'] = 'r1' + b.series
    d = pd.concat([a, b])
    return d[d.series.isin(FLAT)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--est1', required=True)
    ap.add_argument('--est2', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    f = flat_frames(a.est1, a.est2)
    t = f.groupby('iso')[[f'base_{o}' for o in OPS]].median()
    t = t.cummax()
    t.columns = OPS
    t.index = t.index.astype(int)
    t.to_csv(a.out, header=False, float_format='%.5g')
    print(t.assign(hp_sigma=np.sqrt(t.hp)).round(4).to_string())


if __name__ == '__main__':
    main()
