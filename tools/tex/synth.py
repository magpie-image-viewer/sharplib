#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""False-sharpness check on the synthetic ISO ladder: take ISO 100 crops of the real2 scenes, add grain
with the camera's measured noise spectrum and sigma(brightness) (tools/ladder noise model, calibrated
through the JPEG re-encode like make_ladder.py), re-encode with the camera's luma table, and compute
the texture measure (texlib, all grain variants) at the rung's ISO.

    synth.py --tex $MAGPIE_DATA/sharplib_work/hiso/tex --prior prior_real1.npz --model $MAGPIE_DATA/sharplib_work/hiso/A/ladder/noise_model.npz --out synth.csv
"""

import argparse, os, sys
import numpy as np, pandas as pd, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'ladder'))
sys.path.insert(0, HERE)
import make_ladder as ML
import texlib
from run_tex import all_variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', required=True)
    ap.add_argument('--prior', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--smax', type=float, default=2.0)
    a = ap.parse_args()
    P = texlib.Prior(a.prior)
    ix = pd.read_csv(os.path.join(a.tex, 'crops', 'index.csv'))
    src = ix[(ix.iso == 100)]
    man = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(a.tex)), 'real2', 'real2_manifest.csv'))
    qt = ML.camera_qtable(man.path.iloc[0])
    centers, sig, nps = ML.load_model(a.model)
    rng = np.random.default_rng(7)
    cal = ML.calibrate(nps, sig, centers, qt, rng, True)
    kern = {iso: (ML.kernel_from_nps(cal[iso][0]), cal[iso][1]) for iso in cal}
    rows = []
    for r in src.itertuples():
        y8 = cv2.imread(os.path.join(a.tex, 'crops', r.file[:-4] + '.png'), cv2.IMREAD_GRAYSCALE)
        y = y8.astype(np.float64)
        lum = ML.gblur(y, 2.0)
        s_clean = np.interp(lum, centers, sig[800])
        clean = ML.decode(ML.encode(y8, qt)).astype(np.float32)
        for rung in [None, 3200, 6400, 12800, 25600]:
            for seed in range(a.seeds if rung else 1):
                if rung is None:
                    out = clean
                    iso = 100
                else:
                    k, gain = kern[rung]
                    s_add = np.sqrt(np.maximum(np.interp(lum, centers, sig[rung]) ** 2 - s_clean**2, 0)) * gain
                    n = ML.conv_fft(np.random.default_rng([seed, rung, r.Index]).standard_normal(y.shape), k) * s_add
                    out = ML.decode(ML.encode(np.clip(np.round(y + n), 0, 255).astype(np.uint8), qt)).astype(np.float32)
                    iso = rung
                for bn, bs in (('192', r.b192), ('384', r.b384)):
                    box = [int(t) for t in bs.split(',')]
                    row = dict(
                        file=r.file, scene=r.scene, focus=r.focus, rung=rung or 0, seed=seed, box=int(bn), iso=iso
                    )
                    row.update(all_variants(out, box, iso, P, 0.1, 0.25, 1.25, a.smax))
                    rows.append(row)
        print(r.file, flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == '__main__':
    main()
