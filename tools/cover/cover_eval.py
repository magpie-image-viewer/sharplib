#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tile-coverage evaluation (hiso-cover): measure and report es_n / es_c tile layouts selected by SHARP_TILES.

    cover_eval.py measure base legacy              # the version-2 layout (SHARP_TILES=legacy); the paired baseline
    cover_eval.py measure def default              # the library default (SHARP_TILES unset)
    cover_eval.py report TAG [TAG ...] [--base base] [--parts full,shift,pair,place,burst,ladder,real]

The rejected layouts of README "Tried and rejected" were measured at commit 332d2fd, whose SHARP_TILES took
"layout,tile_min,q50,cand_scale" (src/internal.h there): e.g. 'measure anc 1', 'measure t80s 1,80,0.5,1',
'measure ind5 5' (the layout that became the default).
Outputs in $MAGPIE_DATA/sharplib_work/hiso/cover/: full_TAG.csv (837 frames), shift_TAG.csv (rated frames, box moved by dx, dy in
{-32,-16,0,16,32}), r2s_TAG_{192,384}.csv (real2, the same shifts), r2_/r1_TAG_{192,384}.csv, lad_TAG.csv,
pair_TAG.csv (R52_6489 / 6490, shifted), place_TAG.csv (synthetic feature placement).

Every p in the report is from the variant's own refit of es_c50 + es_n50 + ob_q25 on the 249 rated frames
(tools/hiso/fit_model.py's fit), so layouts are compared at their own calibration:
  shift   per-frame sd of logit p over the 25 box shifts, the same relative to the between-frame sd of logit p,
          median per-frame p range; rated frames by box size and real2 box192 / box384;
  pair    R52_6489 / R52_6490 (user: both sharp) p at the unshifted box and over the shifts;
  place   a sharp 40 px detail patch pasted at 9 positions of a blurred 192 px box: logit rise over the unpatched
          box per position (min / max / sd);
  full    LOBO accuracy, LOBO AUC and 10-fold x 20 AUC of the refit, paired against base (burst bootstrap);
  burst   within-burst pair accuracy (sharp against any other rating in the same burst) of p, es_c50, contrast;
  ladder  synthetic ISO ladder pass agreement with the clean rung (refit bands);
  real    real2 F vs O AUC per scene, F p at ISO <= 1600; real1 series A p and AUC A vs B/C/D.
"""

import argparse, io, os, subprocess, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import evaluate as ev  # noqa: E402
import _paths  # noqa: E402

W = _paths.data('sharplib_work')
OUT = f'{W}/hiso/cover'
R2 = f'{W}/hiso/real2/real2_manifest.csv'
R1 = f'{W}/hiso/real/real_manifest.csv'
LADDER = f'{W}/hiso/A/ladder/ladder.csv'
FULL = f'{W}/frames.csv'
CLI = os.path.join(ROOT, 'build', 'sharp_cli')
SPEC = ['es_c50', 'es_n50', 'ob_q25']
SHIFTS = [(dx, dy) for dy in (-32, -16, 0, 16, 32) for dx in (-32, -16, 0, 16, 32)]
PAIR = ['park1/100EOSR5/R52_6489.CR3', 'park1/100EOSR5/R52_6490.CR3']  # under MAGPIE_RAWS
PAIR_BOX = (3900, 2514, 4092, 2706)
auc2 = lambda a, b: float(
    (np.asarray(a)[:, None] > np.asarray(b)[None, :]).mean()
    + 0.5 * (np.asarray(a)[:, None] == np.asarray(b)[None, :]).mean()
)


def env_of(g):
    e = dict(os.environ)
    e.pop('SHARP_TILES', None)
    if g != 'default':
        e['SHARP_TILES'] = '0' if g == 'legacy' else g
    e['SHARP_LIB'] = os.path.join(ROOT, 'build', 'libsharp.so')
    return e


def cli(env, manifest, out, box_col=None):
    cmd = [CLI, '--threads', '12', '--out', out]
    if box_col:
        cmd += ['--box-col', box_col]
    subprocess.run(cmd + [manifest], env=env, check=True, stdout=subprocess.DEVNULL)


def parse_box(s):
    return [int(v) for v in str(s).replace(' ', ',').split(',') if v != '']


def shifted(m, box_col):
    rows = []
    for r in m.itertuples():
        b = parse_box(getattr(r, box_col))
        for dx, dy in SHIFTS:
            rows.append(
                dict(path=r.path, iso=r.iso, sbox=f'{b[0] + dx},{b[1] + dy},{b[2] + dx},{b[3] + dy}', dx=dx, dy=dy)
            )
    return pd.DataFrame(rows)


def manifests():
    os.makedirs(OUT, exist_ok=True)
    f = f'{OUT}/man_shift.csv'
    if not os.path.exists(f):
        m = pd.read_csv(FULL, dtype={'rating': str})
        shifted(m[m.rating.notna()], 'af_box').to_csv(f, index=False)
        r2 = pd.read_csv(R2, keep_default_na=False)
        r2 = r2[r2.exclude == '']
        for col, n in (('af_box', '192'), ('box384', '384')):
            shifted(r2, col).to_csv(f'{OUT}/man_r2s_{n}.csv', index=False)
        pd.DataFrame([dict(path=_paths.raws(p), iso=8000, af_box=','.join(map(str, PAIR_BOX))) for p in PAIR]).pipe(
            lambda d: shifted(d, 'af_box')
        ).to_csv(f'{OUT}/man_pair.csv', index=False)


LADDER_CODE = r'''
import sys, pandas as pd
sys.path.insert(0, sys.argv[3])
import ladder_eval
lad = pd.read_csv(sys.argv[1], dtype={'rating': str})
ladder_eval.measure(lad, '').to_csv(sys.argv[2], index=False)
'''

PLACE_CODE = r'''
import os, sys, io, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2])
RAWS = os.environ.get('MAGPIE_RAWS') or sys.exit('MAGPIE_RAWS is not set: point it at the root directory of the CR3 raws')
import sharplib
from PIL import Image
rows = []
rng = np.random.default_rng(5)
def gblur(a, s):
    r = int(3 * s + 0.5); x = np.arange(-r, r + 1); k = np.exp(-x * x / (2 * s * s)); k /= k.sum()
    a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 0, a)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode='edge'), k, 'valid'), 1, a)
# (source CR3, 192 px box, patch centre in box pixels): the eye of R52_6490, and a 40 px feather/edge detail of 6489
SRC = [(os.path.join(RAWS, 'park1', '100EOSR5', 'R52_6490.CR3'), (3900, 2514, 4092, 2706), (173, 130)),
       (os.path.join(RAWS, 'park1', '100EOSR5', 'R52_6489.CR3'), (3900, 2514, 4092, 2706), (100, 60))]
PS, M = 40, 48
for si, (path, box, (pcx, pcy)) in enumerate(SRC):
    jpg = sharplib.cr3_jpeg(path)[2]
    img = np.asarray(Image.open(io.BytesIO(jpg)).convert('L')).astype(np.float32)
    x0, y0, x1, y1 = box
    reg = img[y0 - M:y1 + M, x0 - M:x1 + M]
    f0 = sharplib.measure_u8(np.ascontiguousarray(reg.astype(np.uint8)), (M, M, M + x1 - x0, M + y1 - y0), 8000)
    sig = float(f0.noise_sigma) if np.isfinite(f0.noise_sigma) else 3.0
    patch = img[y0 + pcy - PS // 2:y0 + pcy + PS // 2, x0 + pcx - PS // 2:x0 + pcx + PS // 2]
    t = np.minimum(np.arange(PS) + 0.5, PS - np.arange(PS) - 0.5) / 6.0
    w1 = np.clip(t, 0, 1); w1 = 0.5 - 0.5 * np.cos(np.pi * w1)
    alpha = w1[:, None] * w1[None, :]
    for blur in (1.5, 2.5):
        for rep in range(3):
            base = gblur(reg, blur) + rng.normal(0, sig, reg.shape)
            def meas(a):
                a = np.ascontiguousarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
                return sharplib.measure_u8(a, (M, M, M + x1 - x0, M + y1 - y0), 8000).as_dict()
            d = meas(base); d.update(src=si, blur=blur, rep=rep, px=-1, py=-1); rows.append(d)
            for py in (4, 76, 148):
                for px in (4, 76, 148):
                    a = base.copy()
                    sl = (slice(M + py, M + py + PS), slice(M + px, M + px + PS))
                    a[sl] = alpha * patch + (1 - alpha) * a[sl]
                    d = meas(a); d.update(src=si, blur=blur, rep=rep, px=px, py=py); rows.append(d)
pd.DataFrame(rows).drop(columns=['box'], errors='ignore').to_csv(sys.argv[1], index=False)
'''


def measure(tag, g, parts):
    manifests()
    env = env_of(g)
    if 'full' in parts:
        cli(env, FULL, f'{OUT}/full_{tag}.csv')
    if 'shift' in parts:
        cli(env, f'{OUT}/man_shift.csv', f'{OUT}/shift_{tag}.csv', 'sbox')
        for n in ('192', '384'):
            cli(env, f'{OUT}/man_r2s_{n}.csv', f'{OUT}/r2s_{tag}_{n}.csv', 'sbox')
    if 'pair' in parts:
        cli(env, f'{OUT}/man_pair.csv', f'{OUT}/pair_{tag}.csv', 'sbox')
    if 'real' in parts:
        cli(env, R2, f'{OUT}/r2_{tag}_384.csv', 'box384')
        cli(env, R2, f'{OUT}/r2_{tag}_192.csv', 'af_box')
        cli(env, R1, f'{OUT}/r1_{tag}_384.csv', 'box384')
        cli(env, R1, f'{OUT}/r1_{tag}_192.csv', 'af_box')
    if 'ladder' in parts:
        subprocess.run(
            [sys.executable, '-c', LADDER_CODE, LADDER, f'{OUT}/lad_{tag}.csv', os.path.join(HERE, '..', 'ladder')],
            env=env,
            check=True,
        )
    if 'place' in parts:
        subprocess.run(
            [sys.executable, '-c', PLACE_CODE, f'{OUT}/place_{tag}.csv', os.path.join(ROOT, 'python')],
            env=env,
            check=True,
        )


# ------------------------------------------------------------------ refit and p


def rated(path_feat):
    m = pd.read_csv(FULL, dtype={'rating': str})
    b = pd.read_csv(path_feat)
    d = m.merge(b, on='path', how='left', validate='1:1')
    d['grp'] = d.dir.astype(str) + '/' + d.burst.astype(str)
    return d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)


def refit(tag):
    r = rated(f'{OUT}/full_{tag}.csv')
    y = (r.rating == 'sharp').to_numpy(int)
    X = r[SPEC].to_numpy(float)
    ok = np.isfinite(X).all(1)
    mu, sd = ev.standardise_fit(X[ok])
    w = ev.fit_logistic((X[ok] - mu) / sd, y[ok], 1e-2)
    raw = w[1:] / sd
    b0 = w[0] - (raw * mu).sum()
    obm = raw[2] * float(np.nanmedian(r.ob_q25))
    return dict(b0=b0, b=raw, ob_missing=obm, n=int(ok.sum()))


def logit_of(c, d):
    ob = d.ob_q25.to_numpy(float)
    z = c['b0'] + c['b'][0] * d.es_c50.to_numpy(float) + c['b'][1] * d.es_n50.to_numpy(float)
    z = z + np.where(np.isfinite(ob), c['b'][2] * ob, c['ob_missing'])
    z = np.where(d.tiles_c.to_numpy() > 0, z, np.nan)
    return z


def p_of(c, d):
    return 1 / (1 + np.exp(-logit_of(c, d)))


def pass_of(c, d):
    p = p_of(c, d)
    wrong = (d.ob_n.to_numpy() >= 22) & (d.ob_med.to_numpy(float) >= 3.0)
    return np.nan_to_num(p) >= 0.5, (np.nan_to_num(p) >= 0.5) & ~wrong


# ------------------------------------------------------------------ reports


def shift_stats(d, z, key):
    d = d.assign(z=np.clip(z, -8, 8), p=1 / (1 + np.exp(-np.clip(z, -8, 8))))
    g = d.groupby(key)
    sdz = g.z.std()
    rng = g.p.max() - g.p.min()
    nanfrac = g.z.apply(lambda v: v.isna().mean())
    z0 = d[(d.dx == 0) & (d.dy == 0)].set_index(key).z
    between = float(np.nanstd(z0))
    return dict(
        sdz=float(np.nanmean(sdz)),
        sdz_med=float(np.nanmedian(sdz)),
        ratio=float(np.nanmean(sdz)) / between,
        prange=float(np.nanmedian(rng)),
        prange_mean=float(np.nanmean(rng)),
        nan=float(nanfrac.mean()),
        n=int(len(sdz)),
    )


def shift_report(tag, c):
    m = pd.read_csv(f'{OUT}/man_shift.csv')
    f = pd.read_csv(f'{OUT}/shift_{tag}.csv')
    assert len(m) == len(f)
    d = pd.concat(
        [m[['path', 'dx', 'dy']].reset_index(drop=True), f.drop(columns=['path']).reset_index(drop=True)], axis=1
    )
    fr = pd.read_csv(FULL)
    bb = fr.af_box.map(parse_box)
    side = pd.Series(np.minimum(bb.map(lambda b: b[2] - b[0]), bb.map(lambda b: b[3] - b[1])).to_numpy(), index=fr.path)
    d['side'] = d.path.map(side)
    z = logit_of(c, d)
    out = []
    for lab, k in (
        ('all', np.ones(len(d), bool)),
        ('<=240', (d.side <= 240).to_numpy()),
        ('>240', (d.side > 240).to_numpy()),
    ):
        s = shift_stats(d[k], z[k], 'path')
        out.append(
            f'rated {lab:5s} n {s["n"]:3d}: sd logit {s["sdz"]:.3f} (med {s["sdz_med"]:.3f}) /between {s["ratio"]:.3f}  p range med {s["prange"]:.3f} mean {s["prange_mean"]:.3f}  nan {s["nan"]:.3f}'
        )
    for n in ('192', '384'):
        m2 = pd.read_csv(f'{OUT}/man_r2s_{n}.csv')
        f2 = pd.read_csv(f'{OUT}/r2s_{tag}_{n}.csv')
        d2 = pd.concat([m2[['path', 'dx', 'dy']], f2.drop(columns=['path'])], axis=1)
        s = shift_stats(d2, logit_of(c, d2), 'path')
        out.append(
            f'real2 {n}  n {s["n"]:3d}: sd logit {s["sdz"]:.3f} (med {s["sdz_med"]:.3f}) /between {s["ratio"]:.3f}  p range med {s["prange"]:.3f} mean {s["prange_mean"]:.3f}  nan {s["nan"]:.3f}'
        )
    return out


def pair_report(tag, c):
    m = pd.read_csv(f'{OUT}/man_pair.csv')
    f = pd.read_csv(f'{OUT}/pair_{tag}.csv')
    d = pd.concat([m[['path', 'dx', 'dy']], f.drop(columns=['path'])], axis=1)
    d['p'] = p_of(c, d)
    out = []
    for p, g in d.groupby('path'):
        z0 = g[(g.dx == 0) & (g.dy == 0)].iloc[0]
        out.append(
            f'{os.path.basename(p)}: p {z0.p:.3f} (range {g.p.min():.2f}-{g.p.max():.2f}, mean {g.p.mean():.2f})  '
            f'es_c50 {z0.es_c50:.4f} es_n50 {z0.es_n50:.4f} tiles_c {int(z0.tiles_c)}  shipped p {z0.p_sharp:.3f}'
        )
    return out


def place_report(tag, c):
    d = pd.read_csv(f'{OUT}/place_{tag}.csv')
    d['z'] = logit_of(c, d)
    d['con'] = d.es_c50 - d.es_n50
    out = []
    for (s, b), g in d.groupby(['src', 'blur']):
        base = g[g.px < 0].set_index('rep')
        pt = g[g.px >= 0].copy()
        pt['dz'] = pt.z.to_numpy() - base.z.reindex(pt.rep).to_numpy()
        pt['dcon'] = pt.con.to_numpy() - base.con.reindex(pt.rep).to_numpy()
        pos = pt.groupby(['py', 'px']).dz.mean()
        out.append(
            f'src {s} blur {b}: base z {base.z.mean():+.2f}  dz by position min {pos.min():+.2f} max {pos.max():+.2f} '
            f'sd {pos.std():.2f} mean {pos.mean():+.2f}  | ' + ' '.join(f'{v:+.1f}' for v in pos.to_numpy())
        )
    return out


def full_report(tag, cb, cv, boot=2000, base='base'):
    rb = rated(f'{OUT}/full_{base}.csv')
    rv = rated(f'{OUT}/full_{tag}.csv')
    assert (rb.path.to_numpy() == rv.path.to_numpy()).all()
    y = (rb.rating == 'sharp').to_numpy(int)
    g = rb.grp.to_numpy()
    sp = ev.Spec('s', SPEC)
    pb = np.nan_to_num(ev.oof_predict(sp, rb, y, g))
    pv = np.nan_to_num(ev.oof_predict(sp, rv, y, g))
    kb, kv = [], []
    for rep in range(20):
        fo = ev.kfold_groups(g, 10, rep)
        kb.append(ev.auc(np.nan_to_num(ev.oof_predict(sp, rb, y, g, fo)), y))
        kv.append(ev.auc(np.nan_to_num(ev.oof_predict(sp, rv, y, g, fo)), y))
    ug = np.unique(g)
    by = {k: np.nonzero(g == k)[0] for k in ug}
    rng = np.random.default_rng(7)
    da, dacc = [], []
    for _ in range(boot):
        ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
        da.append(ev.auc(pv[ii], y[ii]) - ev.auc(pb[ii], y[ii]))
        dacc.append(((pv[ii] >= 0.5) == y[ii]).mean() - ((pb[ii] >= 0.5) == y[ii]).mean())
    q = lambda v: np.nanquantile(v, [0.025, 0.975])
    small = (rv.af_box.map(parse_box).map(lambda b: min(b[2] - b[0], b[3] - b[1])) <= 240).to_numpy()
    return (
        f'LOBO acc {((pv >= 0.5) == y).mean():.3f} vs {((pb >= 0.5) == y).mean():.3f} [{q(dacc)[0]:+.3f}, {q(dacc)[1]:+.3f}]  '
        f'LOBO AUC {ev.auc(pv, y):.3f} vs {ev.auc(pb, y):.3f} [{q(da)[0]:+.3f}, {q(da)[1]:+.3f}]  '
        f'kf20 AUC {np.mean(kv):.3f} vs {np.mean(kb):.3f}  | box<=240 n {small.sum()} AUC {ev.auc(pv[small], y[small]):.3f} vs {ev.auc(pb[small], y[small]):.3f}'
        f'  >240 AUC {ev.auc(pv[~small], y[~small]):.3f} vs {ev.auc(pb[~small], y[~small]):.3f}'
    )


def burst_pairs(r):
    out = []
    for gname, b in r.groupby('grp'):
        idx = b.index.to_numpy()
        s = (b.rating == 'sharp').to_numpy()
        for i in idx[s]:
            for j in idx[~s]:
                out.append((i, j, gname))
    return pd.DataFrame(out, columns=['hi', 'lo', 'grp'])


def burst_report(tag, cb, cv, boot=2000, base='base'):
    rb = rated(f'{OUT}/full_{base}.csv')
    rv = rated(f'{OUT}/full_{tag}.csv')
    P = burst_pairs(rb)
    ug = P.grp.unique()
    by = {k: np.nonzero(P.grp.to_numpy() == k)[0] for k in ug}
    rng = np.random.default_rng(11)
    res = []
    for name, fn in (
        ('p', lambda r, c: logit_of(c, r)),
        ('es_c50', lambda r, c: r.es_c50.to_numpy(float)),
        ('con', lambda r, c: (r.es_c50 - r.es_n50).to_numpy(float)),
    ):
        sb, sv = np.nan_to_num(fn(rb, cb), nan=-9), np.nan_to_num(fn(rv, cv), nan=-9)
        wb = (sb[P.hi] > sb[P.lo]) + 0.5 * (sb[P.hi] == sb[P.lo])
        wv = (sv[P.hi] > sv[P.lo]) + 0.5 * (sv[P.hi] == sv[P.lo])
        dd = []
        for _ in range(boot):
            ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
            dd.append(wv[ii].mean() - wb[ii].mean())
        lo, hi = np.quantile(dd, [0.025, 0.975])
        res.append(f'{name} {wv.mean():.3f} vs {wb.mean():.3f} [{lo:+.3f}, {hi:+.3f}]')
    return f'burst pairs n {len(P)} ({len(ug)} bursts): ' + '  '.join(res)


def ladder_report(tag, c):
    L = pd.read_csv(f'{OUT}/lad_{tag}.csv', dtype={'rating': str})
    L['pass'] = pass_of(c, L)[1]
    L['p'] = p_of(c, L)
    cl = L[L.rung == 'clean'].set_index('idx')
    res = [f'clean pass {cl["pass"].mean():.3f}']
    for g in [r for r in L.rung.unique() if r != 'clean']:
        x = L[L.rung == g].set_index('idx').reindex(cl.index)
        xp = x['pass'].fillna(False).astype(bool)
        dp = (x.p - cl.p).dropna()
        res.append(f'{g}: agree {(xp == cl["pass"]).mean():.3f} dp {dp.median():+.3f}')
    return '  '.join(res)


def real2_report(tag, box, c):
    m = pd.read_csv(R2, keep_default_na=False)
    m = m[m.exclude == '']
    f = pd.read_csv(f'{OUT}/r2_{tag}_{box}.csv')
    d = m[['path', 'iso', 'scene', 'focus']].merge(f, on='path')
    d['p'] = p_of(c, d)
    out = []
    for sc, g in d.groupby('scene'):
        if g.p.isna().all():
            continue
        lo = g[g.iso <= 1600]
        F = lo[lo.focus == 'F'].p
        aucs = []
        for lab, sel in [
            ('<=1600', g.iso <= 1600),
            ('3200-12800', g.iso.between(3200, 12800)),
            ('>=25600', g.iso >= 25600),
        ]:
            h = g[sel].dropna(subset=['p'])
            if h.focus.nunique() == 2:
                aucs.append(f'{lab} {auc2(h[h.focus == "F"].p, h[h.focus == "O"].p):.2f}')
        out.append(
            f'{sc:7s} F<=1600 mean {F.mean():.2f} min {F.min():.2f} O<=1600 max {lo[lo.focus == "O"].p.max():.2f} | AUC '
            + ', '.join(aucs)
        )
    return out


def real1_report(tag, box, c):
    m = pd.read_csv(R1, keep_default_na=False)
    f = pd.read_csv(f'{OUT}/r1_{tag}_{box}.csv')
    d = m[m.exclude == ''][['path', 'iso', 'series']].merge(f, on='path')
    d['p'] = p_of(c, d)
    a = d[d.series == 'A'].sort_values('iso')
    bcd = d[d.series != 'A'].p.fillna(0)
    return (
        f'A p lo {a[a.iso <= 1600].p.mean():.3f} hi {a[a.iso >= 3200].p.mean():.3f} | BCD max p {bcd.max():.3f} '
        f'AUC A vs BCD {auc2(a.p.fillna(0), bcd):.3f}'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['measure', 'report'])
    ap.add_argument('args', nargs='+')
    ap.add_argument('--parts', default='full,shift,pair,place,burst,ladder,real')
    ap.add_argument('--base', default='base')
    a = ap.parse_args()
    parts = a.parts.split(',')
    if a.cmd == 'measure':
        measure(a.args[0], a.args[1] if len(a.args) > 1 else 'default', parts)
        return
    cb = refit(a.base)
    for tag in a.args:
        c = refit(tag)
        print(
            f'== {tag}: refit b0 {c["b0"]:.5f} es_c50 {c["b"][0]:.5f} es_n50 {c["b"][1]:.5f} ob_q25 {c["b"][2]:.5f} '
            f'ob_missing {c["ob_missing"]:.5f} (n {c["n"]})'
        )
        ex = lambda p: os.path.exists(p)
        if 'shift' in parts and ex(f'{OUT}/shift_{tag}.csv'):
            for s in shift_report(tag, c):
                print(' shift ' + s)
        if 'pair' in parts and ex(f'{OUT}/pair_{tag}.csv'):
            for s in pair_report(tag, c):
                print(' pair ' + s)
        if 'place' in parts and ex(f'{OUT}/place_{tag}.csv'):
            for s in place_report(tag, c):
                print(' place ' + s)
        if 'full' in parts:
            print(' full ' + full_report(tag, cb, c, base=a.base))
        if 'burst' in parts:
            print(' ' + burst_report(tag, cb, c, base=a.base))
        if 'ladder' in parts and ex(f'{OUT}/lad_{tag}.csv'):
            print(' ladder ' + ladder_report(tag, c))
        if 'real' in parts and ex(f'{OUT}/r2_{tag}_192.csv'):
            for box in ('384', '192'):
                print(f' real2 box{box}:')
                for s in real2_report(tag, box, c):
                    print('   ' + s)
                print(f' real1 box{box}: ' + real1_report(tag, box, c))


if __name__ == '__main__':
    main()
