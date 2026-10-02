#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Univariate AUC (rated sharp vs not) of feature columns, by ISO bin. auc_table.py FEAT.csv col ..."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
import evaluate as ev, eval_b

d, r = eval_b.load(eval_b.W + '/frames.csv', sys.argv[1])
y = (r.rating == 'sharp').to_numpy(int)
bins = [(0, 1600), (1600, 6400), (6400, 1e9), (0, 1e9)]
print(f'{"feature":12s} ' + ' '.join(f'{f"{a}-{b:.0f}":>12s}' for a, b in bins))
for c in sys.argv[2:]:
    out = []
    for a, b in bins:
        k = ((r.iso >= a) & (r.iso < b)).to_numpy() & np.isfinite(r[c].to_numpy(float))
        out.append(ev.auc(r[c].to_numpy(float)[k], y[k]))
    print(f'{c:12s} ' + ' '.join(f'{v:12.3f}' for v in out))
