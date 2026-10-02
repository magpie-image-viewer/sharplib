#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure every rung of the ISO ladder with the library and report invariance against the clean rung.

    SHARP_LIB=build/libsharp.so python3 tools/ladder/ladder_eval.py --ladder $MAGPIE_DATA/sharplib_work/hiso/A/ladder/ladder.csv \
        --out $MAGPIE_DATA/sharplib_work/hiso/A/r1_ladder_feats.csv [--isa avx512] [--magpie <Magpie checkout>]

Per rung it prints, for each feature, the median difference to the clean rung of the same frame
(bias) and the half inter-quartile range of that difference (spread, robust), plus the share of frames
where the feature became or stopped being available (NaN changes); then the band agreement with the
clean rung and the pass/fail flips (pass = band sharp or likely), for the library's own model and,
with --magpie, for Magpie's fa4 classifier with the library box features swapped in (fa4_swap.py mapping,
detector features unchanged). The ISO passed to the model is the rung's equivalent ISO (clean: the
frame's own ISO), as in production.
"""

import argparse, math, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'python'))
import sharplib  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

FEATS = ['noise_sigma', 'es_q75', 'es_n50', 'es_c50', 'hf_snr', 'hf_n', 'ob_q25', 'p_sharp']
PASS = ('sharp', 'likely')
SSD = _paths.data()


def measure(lad, isa):
    if isa:
        sharplib.set_isa(isa)
    rows = []
    for r in lad.itertuples():
        box = tuple(int(v) for v in r.box.split(','))
        with open(r.jpg, 'rb') as fh:
            b = fh.read()
        try:
            if r.jpg.endswith('.png'):
                import io
                from PIL import Image

                y = np.asarray(Image.open(io.BytesIO(b)).convert('L'))
                f = sharplib.measure_u8(y, box, float(r.iso_equiv))
            else:
                f = sharplib.measure_jpeg(b, box, float(r.iso_equiv))
        except sharplib.SharpError:
            continue  # box under 32 px: no measurement at any rung
        d = f.as_dict()
        d.pop('box', None)
        d.update(idx=r.idx, rung=r.rung, iso_equiv=r.iso_equiv, src_path=r.src_path, burst=r.burst, rating=r.rating)
        rows.append(d)
    return pd.DataFrame(rows)


def fa4_bands(m, magpie, frames, det_path):
    sys.path.insert(0, magpie)
    from field import focus_abs

    det = pd.read_csv(det_path)
    det = det.set_index(det.dir + '/' + det.file)
    fr = pd.read_csv(frames).set_index('path')

    def num(v, d=float('nan')):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return d
        return v if math.isfinite(v) else d

    out = []
    for r in m.itertuples():
        key = fr.loc[r.src_path, 'dir'] + '/' + fr.loc[r.src_path, 'file']
        s = det.loc[key] if key in det.index else {}
        args_det = (
            s.get('fa_s_bb'),
            s.get('fa_s_bbn', 0),
            s.get('fa_s_cov'),
            s.get('fa_s_ob25'),
            s.get('fa_s_bf25'),
            s.get('fa_s_conf'),
        )
        hf = num(r.hf_snr) * 1.5 + 0.75
        p, b = focus_abs.classify(
            num(r.es_q75), int(num(r.tiles, 0)), hf, float(r.iso_equiv), num(r.ob_med), int(num(r.ob_n, 0)), *args_det
        )
        out.append(b)
    return out


def report(m, band_cols):
    clean = m[m.rung == 'clean'].set_index('idx')
    rungs = [r for r in m.rung.unique() if r != 'clean']
    lines = []
    hdr = f"{'rung':>6} " + ' '.join(f'{f:>16}' for f in FEATS)
    lines.append(f'{len(clean)} measured frames')
    lines.append('feature bias (median diff vs clean) / spread (half IQR of diff) [NaN-change %]')
    lines.append(hdr)
    for rg in rungs:
        x = m[m.rung == rg].set_index('idx').reindex(clean.index)
        cells = []
        nfr = len(clean)
        for f in FEATS:
            a, b = clean[f].astype(float), x[f].astype(float)
            both = a.notna() & b.notna()
            dd = (b - a)[both]
            nanc = float((a.notna() != b.notna()).mean() * 100)
            if len(dd):
                q1, q3 = np.quantile(dd, [0.25, 0.75])
                cells.append(f'{np.median(dd):+7.3f}/{(q3 - q1) / 2:5.3f}[{nanc:2.0f}]')
            else:
                cells.append(f'{"-":>16}')
        lines.append(f'{rg:>6} ' + ' '.join(f'{c:>16}' for c in cells))
    lines.append('')
    lines.append(
        f"{'rung':>6} {'model':>8} {'band agree':>10} {'pass agree':>10} {'P->F':>5} {'F->P':>5} {'pass rate':>9}"
    )
    for col in band_cols:
        cp = clean[col].isin(PASS)
        lines.append(f"{'clean':>6} {col:>8} {'':>10} {'':>10} {'':>5} {'':>5} {cp.mean():9.3f}")
        for rg in rungs:
            x = m[m.rung == rg].set_index('idx').reindex(clean.index)
            xp = x[col].isin(PASS)
            lines.append(
                f'{rg:>6} {col:>8} {(x[col] == clean[col]).mean():10.3f} {(xp == cp).mean():10.3f} '
                f'{int((cp & ~xp).sum()):5d} {int((~cp & xp).sum()):5d} {xp.mean():9.3f}'
            )
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ladder', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--isa', default='')
    ap.add_argument('--magpie', default='')
    ap.add_argument('--frames', default=f'{SSD}/sharplib_work/hiso/frames_lowiso_clean.csv')
    ap.add_argument('--det', default=f'{SSD}/testsel_work/det_ncnn32.csv')
    ap.add_argument('--reuse', action='store_true', help='report from an existing --out CSV')
    a = ap.parse_args()
    if a.reuse and os.path.exists(a.out):
        m = pd.read_csv(a.out, dtype={'rating': str})
    else:
        lad = pd.read_csv(a.ladder, dtype={'rating': str})
        m = measure(lad, a.isa)
        m['lib'] = m.band_name
        if a.magpie:
            m['fa4swap'] = fa4_bands(m, a.magpie, a.frames, a.det)
        m.to_csv(a.out, index=False)
    cols = ['lib'] + (['fa4swap'] if 'fa4swap' in m.columns else [])
    print(report(m, cols))


if __name__ == '__main__':
    main()
