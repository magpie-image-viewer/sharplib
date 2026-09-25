#!/usr/bin/env python3
"""DEV ONLY crude noise ladder (Gaussian noise blurred by G(0.6), level sqrt-signal dependent),
used by agent B until the shared realistic synthesiser from agent A exists. Not for reporting.

    ladder_dev.py CROP_DIR OUT_PREFIX
"""
import argparse, os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(__file__))
from measure_crops import measure_dir

FEATS = ['noise_sigma', 'es_q50', 'es_q75', 'tiles', 'hf_snr', 'hp_snr', 'ob_med', 'ob_q25', 'ob_n', 'p_sharp'] + ['xf%d' % i for i in range(16)]
RUNGS = [('clean', 0.0, None), ('3200', 1.5, 3200), ('6400', 3.0, 6400), ('12800', 4.5, 12800), ('25600', 7.0, 25600)]


_K = np.array([0.567, 0.681, 0.846, 0.975, 1.051, 1.048, 0.992, 0.918, 0.817, 0.801, 0.795, 0.793, 0.576, 0.446, 0.338, 0.231])
NLF_SIGMA = np.interp(np.arange(256), 8 + 16 * np.arange(16), _K).astype(np.float32)   # the library's NLF template


def noiser(level, seed):
    def f(img, r):
        if level == 0:
            return img
        rng = np.random.default_rng(seed + hash(r.crop) % 100000)
        n = rng.standard_normal(img.shape).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 0.6)
        n /= n.std()
        y = img.astype(np.float32)
        s = level * NLF_SIGMA[np.clip(y, 0, 255).astype(np.uint8)]
        out = np.clip(np.rint(y + s * n), 0, 255).astype(np.uint8)
        return out
    return f


def summarise(clean, noisy, name):
    d = clean.merge(noisy, on='path', suffixes=('_c', '_n'))
    out = {'rung': name}
    for c in FEATS:
        a, b = d[c + '_c'].to_numpy(float), d[c + '_n'].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        diff = b[ok] - a[ok]
        out[c + '_bias'] = np.median(diff) if ok.any() else np.nan
        out[c + '_mad'] = np.median(np.abs(diff - np.median(diff))) if ok.any() else np.nan
        out[c + '_sd0'] = np.nanstd(a) if ok.any() else np.nan
    pc = d.band_name_c.isin(['sharp', 'likely']); pn = d.band_name_n.isin(['sharp', 'likely'])
    out['band_agree'] = (d.band_name_c == d.band_name_n).mean()
    out['pass_flips'] = int((pc != pn).sum())
    out['flips_up'] = int((~pc & pn).sum())
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cdir'); ap.add_argument('prefix')
    ap.add_argument('--fixed-iso', type=float, default=None, help='pass this ISO for every rung (else the rung ISO)')
    a = ap.parse_args()
    clean = measure_dir(a.cdir, iso_override=a.fixed_iso)
    rows = [summarise(clean, clean, 'clean')]
    for name, lvl, iso in RUNGS[1:]:
        noisy = measure_dir(a.cdir, noiser(lvl, 7), iso_override=a.fixed_iso if a.fixed_iso else iso)
        noisy.to_csv(f'{a.prefix}_{name}.csv', index=False)
        rows.append(summarise(clean, noisy, name))
    t = pd.DataFrame(rows).set_index('rung').T
    pd.set_option('display.width', 200)
    print(t.round(3).to_string())
