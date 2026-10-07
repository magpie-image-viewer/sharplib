#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""STALE: the grain cap and SHARP_GRAIN_CAP are removed from the library (no cap, no ISO table), so every variant
below measures the same no-cap build. Kept as the record of the evaluation that built the cap; use a build from before
the removal (git history of src/grain.cpp) to rerun it.

Grain-cap evaluation (hiso-grain): measure and report library variants selected by SHARP_GRAIN_CAP.

    grain_eval.py measure base 0                   # no cap (the version-2 estimate); required for the paired figures
    grain_eval.py measure cap ''                   # library default (grain_cap 4, all operators but G2)
    grain_eval.py measure k4all '4,31'             # cap factor 4 on every operator (bit i = NOP_i)
    grain_eval.py report TAG [TAG ...] [--parts real,ladder,full,slice]   # against TAG 'base'

Outputs in $MAGPIE_DATA/sharplib_work/hiso/grain/: r2_TAG_{192,384}.csv, r1_TAG_{192,384}.csv, lad_TAG.csv, full_TAG.csv, slice_TAG.csv.
Report:
  real2 (second real ladder, F/O per scene): box384 and 192: F p_sharp at ISO <= 1600 per scene (mean, min),
    O max p at <= 1600 and over all ISO, F vs O AUC of p per scene and ISO bin, F/O p at 25600 / 51200;
  real1: series A p at <= 1600 / >= 3200, contrast, OLS slope per octave, AUC A vs B/C/D;
  synthetic ladder (159 frames x 5 rungs): shipped-band pass agreement with the clean rung;
  full set (249 rated frames): AUC of the shipped p_sharp (default coefficients) and LOBO OOF AUC / accuracy
    of es_c50 + es_n50 + ob_q25 refitted, paired against base with burst-cluster bootstrap CIs.
"""

import argparse, os, subprocess, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import evaluate as ev  # noqa: E402
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
OUT = f'{W}/hiso/grain'
R2 = f'{W}/hiso/real2/real2_manifest.csv'
R1 = f'{W}/hiso/real/real_manifest.csv'
SLICE = f'{W}/hiso/slice/frames_slice.csv'
LADDER = f'{W}/hiso/A/ladder/ladder.csv'
FULL = f'{W}/frames.csv'
CLI = os.path.join(ROOT, 'build', 'sharp_cli')
SPEC = ['es_c50', 'es_n50', 'ob_q25']
auc2 = lambda a, b: float(
    (np.asarray(a)[:, None] > np.asarray(b)[None, :]).mean()
    + 0.5 * (np.asarray(a)[:, None] == np.asarray(b)[None, :]).mean()
)


def env_of(g):
    e = dict(os.environ)
    for k in ('SHARP_GRAIN_CAP', 'SHARP_GRAIN_DUMP'):
        e.pop(k, None)
    if g:
        e['SHARP_GRAIN_CAP'] = g
    e['SHARP_LIB'] = os.path.join(ROOT, 'build', 'libsharp.so')
    return e


def cli(env, manifest, out, box_col=None):
    cmd = [CLI, '--threads', '8', '--out', out]
    if box_col:
        cmd += ['--box-col', box_col]
    subprocess.run(cmd + [manifest], env=env, check=True, stdout=subprocess.DEVNULL)


LADDER_CODE = r'''
import sys, pandas as pd
sys.path.insert(0, sys.argv[3])
import ladder_eval
lad = pd.read_csv(sys.argv[1], dtype={'rating': str})
ladder_eval.measure(lad, '').to_csv(sys.argv[2], index=False)
'''


def measure(tag, g, parts):
    os.makedirs(OUT, exist_ok=True)
    env = env_of(g)
    if 'real' in parts:
        cli(env, R2, f'{OUT}/r2_{tag}_384.csv', 'box384')
        cli(env, R2, f'{OUT}/r2_{tag}_192.csv', 'af_box')
        cli(env, R1, f'{OUT}/r1_{tag}_384.csv', 'box384')
        cli(env, R1, f'{OUT}/r1_{tag}_192.csv', 'af_box')
    if 'slice' in parts:
        cli(env, SLICE, f'{OUT}/slice_{tag}.csv')
    if 'full' in parts:
        cli(env, FULL, f'{OUT}/full_{tag}.csv')
    if 'ladder' in parts:
        subprocess.run(
            [sys.executable, '-c', LADDER_CODE, LADDER, f'{OUT}/lad_{tag}.csv', os.path.join(HERE, '..', 'ladder')],
            env=env,
            check=True,
        )


def real2_report(tag, box):
    m = pd.read_csv(R2, keep_default_na=False)
    m = m[m.exclude == '']
    f = pd.read_csv(f'{OUT}/r2_{tag}_{box}.csv')
    d = m[['path', 'iso', 'scene', 'focus']].merge(f, on='path')
    out = []
    for sc, g in d.groupby('scene'):
        lo = g[g.iso <= 1600]
        F, O = lo[lo.focus == 'F'].p_sharp, lo[lo.focus == 'O'].p_sharp
        s = f'{sc:7s} F<=1600 mean {F.mean():.2f} min {F.min():.2f} | O<=1600 max {O.max():.2f} O all max {g[g.focus == "O"].p_sharp.max():.2f} | nr F/O lo {g[(g.iso <= 200) & (g.focus == "F")].noise_ref.mean():.2f}/{g[(g.iso <= 200) & (g.focus == "O")].noise_ref.mean():.2f}'
        aucs = []
        for lab, sel in [
            ('<=1600', g.iso <= 1600),
            ('3200-12800', g.iso.between(3200, 12800)),
            ('>=25600', g.iso >= 25600),
        ]:
            h = g[sel].dropna(subset=['p_sharp'])
            if h.focus.nunique() == 2:
                aucs.append(f'{lab} {auc2(h[h.focus == "F"].p_sharp, h[h.focus == "O"].p_sharp):.2f}')
        hi = g[g.iso >= 25600].sort_values('iso')
        hs = ' '.join(f'{r.focus}{int(r.iso)}:{r.p_sharp:.2f}' for r in hi.itertuples())
        out.append(s + ' | AUC ' + ', '.join(aucs) + ' | ' + hs)
    return out


def real1_report(tag, box):
    m = pd.read_csv(R1, keep_default_na=False)
    f = pd.read_csv(f'{OUT}/r1_{tag}_{box}.csv')
    d = m[m.exclude == ''][['path', 'iso', 'series']].merge(f, on='path')
    d['con'] = d.es_c50 - d.es_n50
    a = d[d.series == 'A'].sort_values('iso')
    slope = np.polyfit(np.log2(a.iso.to_numpy(float)), a.p_sharp.to_numpy(float), 1)[0]
    bcd = d[d.series != 'A'].p_sharp.fillna(0)
    return (
        f'A p lo {a[a.iso <= 1600].p_sharp.mean():.3f} hi {a[a.iso >= 3200].p_sharp.mean():.3f} slope/oct {slope:+.4f} '
        f'con lo {a[a.iso <= 1600].con.mean():.4f} hi {a[a.iso >= 3200].con.mean():.4f} | BCD max p {bcd.max():.3f} '
        f'AUC A vs BCD {auc2(a.p_sharp.fillna(0), bcd):.3f} | '
        + ' '.join(f'{int(i)}:{p:.2f}' for i, p in zip(a.iso, a.p_sharp))
    )


def ladder_report(tag):
    L = pd.read_csv(f'{OUT}/lad_{tag}.csv', dtype={'rating': str})
    L['pass'] = L.band_name.isin(['sharp', 'likely'])
    c = L[L.rung == 'clean'].set_index('idx')
    res = [f'clean pass {c["pass"].mean():.3f}']
    for g in [r for r in L.rung.unique() if r != 'clean']:
        x = L[L.rung == g].set_index('idx').reindex(c.index)
        xp = x['pass'].fillna(False).astype(bool)
        dp = (x.p_sharp - c.p_sharp).dropna()
        res.append(
            f'{g}: agree {(xp == c["pass"]).mean():.3f} PF {int((c["pass"] & ~xp).sum())} FP {int((~c["pass"] & xp).sum())} dp {dp.median():+.3f}'
        )
    return '  '.join(res)


def rated(path_feat, manifest):
    m = pd.read_csv(manifest, dtype={'rating': str})
    b = pd.read_csv(path_feat)
    d = m.merge(b, on='path', how='left', validate='1:1')
    d['grp'] = d.dir.astype(str) + '/' + d.burst.astype(str)
    return d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)


def full_report(tag, boot=2000):
    rb = rated(f'{OUT}/full_base.csv', FULL)
    rv = rated(f'{OUT}/full_{tag}.csv', FULL)
    assert (rb.path.to_numpy() == rv.path.to_numpy()).all()
    y = (rb.rating == 'sharp').to_numpy(int)
    g = rb.grp.to_numpy()
    sp = ev.Spec('s', SPEC)
    pb = ev.oof_predict(sp, rb, y, g)
    pv = ev.oof_predict(sp, rv, y, g)
    pb = np.where(np.isfinite(pb), pb, 0.0)
    pv = np.where(np.isfinite(pv), pv, 0.0)
    sb = rb.p_sharp.fillna(0).to_numpy(float)
    sv = rv.p_sharp.fillna(0).to_numpy(float)
    passb = rb.band.isin(['sharp', 'likely']).to_numpy()
    passv = rv.band.isin(['sharp', 'likely']).to_numpy()
    ug = np.unique(g)
    by = {k: np.nonzero(g == k)[0] for k in ug}
    rng = np.random.default_rng(7)
    da, dacc, ds, dsa = [], [], [], []
    for _ in range(boot):
        ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
        da.append(ev.auc(pv[ii], y[ii]) - ev.auc(pb[ii], y[ii]))
        dacc.append(((pv[ii] >= 0.5) == y[ii]).mean() - ((pb[ii] >= 0.5) == y[ii]).mean())
        ds.append(ev.auc(sv[ii], y[ii]) - ev.auc(sb[ii], y[ii]))
        dsa.append((passv[ii] == y[ii]).mean() - (passb[ii] == y[ii]).mean())
    q = lambda v: np.nanquantile(v, [0.025, 0.975])
    return dict(
        oof_auc_b=ev.auc(pb, y),
        oof_auc_v=ev.auc(pv, y),
        ci_oof=q(da),
        acc_b=((pb >= 0.5) == y).mean(),
        acc_v=((pv >= 0.5) == y).mean(),
        ci_acc=q(dacc),
        def_auc_b=ev.auc(sb, y),
        def_auc_v=ev.auc(sv, y),
        ci_def=q(ds),
        def_acc_b=(passb == y).mean(),
        def_acc_v=(passv == y).mean(),
        ci_defacc=q(dsa),
        n_changed=int((np.abs(rv.noise_ref.fillna(-1) - rb.noise_ref.fillna(-1)) > 1e-6).sum()),
        n_all_changed=int(
            (
                np.abs(
                    pd.read_csv(f'{OUT}/full_{tag}.csv').noise_ref.fillna(-1)
                    - pd.read_csv(f'{OUT}/full_base.csv').noise_ref.fillna(-1)
                )
                > 1e-6
            ).sum()
        ),
    )


def slice_report(tag):
    r = rated(f'{OUT}/slice_{tag}.csv', SLICE)
    y = (r.rating == 'sharp').to_numpy(int)
    p = ev.oof_predict(ev.Spec('s', SPEC), r, y, r.grp.to_numpy())
    fin = np.isfinite(p)
    return f'slice: OOF AUC {ev.auc(p[fin], y[fin]):.3f}  shipped-p AUC {ev.auc(r.p_sharp.fillna(0).to_numpy(float), y):.3f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['measure', 'report'])
    ap.add_argument('args', nargs='+')
    ap.add_argument('--parts', default='real,ladder,full,slice')
    a = ap.parse_args()
    parts = a.parts.split(',')
    if a.cmd == 'measure':
        measure(a.args[0], a.args[1] if len(a.args) > 1 else '', parts)
        return
    for tag in a.args:
        print(f'== {tag}')
        if 'real' in parts:
            for box in ('384', '192'):
                print(f' real2 box{box}:')
                for s in real2_report(tag, box):
                    print('   ' + s)
                print(f' real1 box{box}: ' + real1_report(tag, box))
        if 'ladder' in parts and os.path.exists(f'{OUT}/lad_{tag}.csv'):
            print(' ladder: ' + ladder_report(tag))
        if 'slice' in parts and os.path.exists(f'{OUT}/slice_{tag}.csv'):
            print(' ' + slice_report(tag))
        if 'full' in parts and os.path.exists(f'{OUT}/full_{tag}.csv'):
            fr = full_report(tag)
            print(
                f' full: default-coef AUC {fr["def_auc_v"]:.3f} vs {fr["def_auc_b"]:.3f} [{fr["ci_def"][0]:+.3f}, {fr["ci_def"][1]:+.3f}]'
                f' acc {fr["def_acc_v"]:.3f} vs {fr["def_acc_b"]:.3f} [{fr["ci_defacc"][0]:+.3f}, {fr["ci_defacc"][1]:+.3f}]'
                f' | refit OOF AUC {fr["oof_auc_v"]:.3f} vs {fr["oof_auc_b"]:.3f} [{fr["ci_oof"][0]:+.3f}, {fr["ci_oof"][1]:+.3f}]'
                f' LOBO acc {fr["acc_v"]:.3f} vs {fr["acc_b"]:.3f} [{fr["ci_acc"][0]:+.3f}, {fr["ci_acc"][1]:+.3f}]'
                f' | grain changed on {fr["n_changed"]}/249 rated, {fr["n_all_changed"]}/837 all'
            )


if __name__ == '__main__':
    main()
