#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measurement timing on pre-decoded box crops (no JPEG decode), robust to a busy machine: every
frame is measured K times per ISA and the per-frame minimum of the library's own wall time
(sharp_features.ms) is kept; stage times (sharp_profile_ms) are the minimum over the K passes.
Run single-threaded under the shared lock, pinned:

    flock $MAGPIE_DATA/sharplib_work/hiso/bench.lock taskset -c 2 python3 tools/hiso/bench_crops.py [--isa avx512,avx2,scalar] [-k 7]
"""

import argparse, ctypes, os, sys
import numpy as np, pandas as pd
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'python'))
import sharplib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
# sharp_profile_ms slot -> stage name, in execution order (version 2; version 1 has slots 0-5 only,
# with slot 0 covering binning, blurs and noise)
STAGES = {
    6: 'bin+range',
    7: 'range_s',
    8: 'blurs',
    0: 'noise',
    1: 'tensor',
    4: 'coarse',
    2: 'steepness',
    3: 'hf',
    5: 'outline',
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', default=f'{W}/hiso/B/crops/lowiso,{W}/hiso/B/crops/hiso')
    ap.add_argument('--isa', default='avx512,avx2,scalar')
    ap.add_argument('-k', type=int, default=7)
    a = ap.parse_args()
    lib = sharplib.load()
    lib.sharp_profile_ms.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    crops = []
    for d in a.dirs.split(','):
        ix = pd.read_csv(os.path.join(d, 'index.csv'))
        for r in ix.itertuples():
            y = np.ascontiguousarray(np.asarray(Image.open(os.path.join(d, r.crop)).convert('L')))
            crops.append((y, (r.bx0, r.by0, r.bx1, r.by1), float(r.iso)))
    mpx = np.mean([min(b[2] - b[0], 1200) * min(b[3] - b[1], 1200) / 1e6 for _, b, _ in crops])
    print(f'libsharp {sharplib.version()}: {len(crops)} crops, mean box {mpx:.3f} Mpx, {a.k} passes, per-frame minimum')
    st = (ctypes.c_double * 16)()
    for isa in a.isa.split(','):
        if isa not in sharplib.available_isas():
            continue
        sharplib.set_isa(isa)
        ms = np.full((a.k, len(crops)), np.nan)
        stages = np.full((a.k, 16), np.nan)
        for k in range(a.k):
            lib.sharp_profile_ms(st, 1)
            for i, (y, b, iso) in enumerate(crops):
                try:
                    ms[k, i] = sharplib.measure_u8(y, b, iso).ms
                except sharplib.SharpError:
                    pass
            lib.sharp_profile_ms(st, 1)
            stages[k] = np.array(st[:16]) / len(crops)
        per = np.nanmin(ms, 0)
        print(
            f'{isa:7s} measure {np.nanmean(per):6.2f} ms/frame (median {np.nanmedian(per):.2f}, p90 {np.nanquantile(per, 0.9):.2f})  stages: '
            + '  '.join(f'{n} {stages[:, i].min():.2f}' for i, n in STAGES.items() if stages[:, i].max() > 0)
        )
