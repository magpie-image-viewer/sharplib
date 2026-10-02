#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Score the library's features against the user's ratings and the fa4 baseline.

    python3 tools/evaluate.py --frames $MAGPIE_DATA/sharplib_work/frames.csv \
        --box $MAGPIE_DATA/sharplib_work/v2/feat_avx512.csv [--subj $MAGPIE_DATA/sharplib_work/v2/feat_subj.csv]

frames.csv comes from tools/make_manifest.py (user rating, burst, ISO, fa4 features and band);
the feature CSVs from sharp_cli (AF box run, and optionally the run on the detector's subject box).

Ground truth: the user's ratings only (rating column; pass = 'sharp', everything else including
wrongpart / slight / soft / motion / nobird = fail), as analysis-scripts/viewer/compare_det_modes.py.
Models are ridge logistic regressions (Newton steps, numpy only) on the library's features; every
accuracy is out of fold: leave-one-burst-out (LOBO) and 10-fold x 20 repeats grouped by burst.
Confidence intervals: cluster bootstrap over bursts (2000 draws), 95 %.
"""

import argparse, math, os, sys
import numpy as np
import pandas as pd

PASS = ('sharp', 'likely')
rng = np.random.default_rng(20260925)


# ------------------------------------------------------------------ ridge logistic (numpy)
def fit_logistic(X, y, lam=1e-2, iters=50):
    """ridge-penalised logistic regression by Newton steps; X without the intercept column"""
    n, d = X.shape
    A = np.hstack([np.ones((n, 1)), X])
    w = np.zeros(d + 1)
    for _ in range(iters):
        z = A @ w
        p = 1 / (1 + np.exp(-z))
        g = A.T @ (p - y)
        g[1:] += lam * w[1:]
        Wd = p * (1 - p)
        H = (A * Wd[:, None]).T @ A
        H[1:, 1:] += lam * np.eye(d)
        step = np.linalg.solve(H + 1e-9 * np.eye(d + 1), g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, X):
    return 1 / (1 + np.exp(-(w[0] + X @ w[1:])))


def auc(p, y):
    o = np.argsort(p)
    r = np.empty(len(p))
    r[o] = np.arange(1, len(p) + 1)
    # average ranks for ties
    ps = p[o]
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        if j > i:
            r[o[i : j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------------------ feature sets
def standardise_fit(X):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return mu, sd


class Spec:
    """a model: named feature columns, missing values handled by a submodel without them"""

    def __init__(self, name, cols):
        self.name, self.cols = name, cols

    def matrix(self, d):
        return d[self.cols].to_numpy(float)


def oof_predict(spec, d, y, groups, folds=None, lam=1e-2):
    """out-of-fold p for every row. folds: list of test index arrays (LOBO when None).
    Rows with a NaN feature use the submodel fitted without that feature (on the training rows
    that have the remaining features)."""
    X = spec.matrix(d)
    n = len(d)
    p = np.full(n, np.nan)
    if folds is None:
        folds = [np.nonzero(groups == g)[0] for g in np.unique(groups)]
    for te in folds:
        tr = np.ones(n, bool)
        tr[te] = False
        # submodels by NaN pattern of the test rows
        pats = {}
        for i in te:
            pats.setdefault(tuple(np.isfinite(X[i])), []).append(i)
        for pat, idx in pats.items():
            keep = np.array(pat)
            if not keep.any():
                continue
            trm = tr & np.isfinite(X[:, keep]).all(1)
            if trm.sum() < 10 or len(np.unique(y[trm])) < 2:
                continue
            Xt = X[trm][:, keep]
            mu, sd = standardise_fit(Xt)
            w = fit_logistic((Xt - mu) / sd, y[trm], lam)
            p[idx] = predict(w, (X[idx][:, keep] - mu) / sd)
    return p


def kfold_groups(groups, k, seed):
    ug = np.unique(groups)
    r = np.random.default_rng(seed)
    perm = r.permutation(len(ug))
    out = []
    for f in range(k):
        gs = set(ug[perm[f::k]])
        out.append(np.nonzero([g in gs for g in groups])[0])
    return out


def boot_ci(stat, groups, n=2000):
    """cluster bootstrap over bursts of a statistic stat(idx) -> float"""
    ug = np.unique(groups)
    by = {g: np.nonzero(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([by[g] for g in pick])
        vals.append(stat(idx))
    vals = np.array(vals)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def acc_of(pred, truth):
    return lambda idx: float((pred[idx] == truth[idx]).mean())


def diff_of(pa, pb, truth):
    return lambda idx: float((pa[idx] == truth[idx]).mean() - (pb[idx] == truth[idx]).mean())


def fmt_ci(v, ci):
    return f'{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--frames', required=True)
    ap.add_argument('--box', required=True, help='sharp_cli run on the AF box')
    ap.add_argument('--subj', help='sharp_cli run on the subject box (--box-col subj_box)')
    ap.add_argument('--lam', type=float, default=1e-2)
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--out', help='write the out-of-fold predictions here')
    a = ap.parse_args()

    m = pd.read_csv(a.frames, dtype={'rating': str})
    b = pd.read_csv(a.box)
    d = m.merge(b, on='path', how='left', validate='1:1')
    if a.subj:
        s = pd.read_csv(a.subj)
        s = s[s.rc == 0].add_prefix('s_').rename(columns={'s_path': 'path'})
        d = d.merge(s, on='path', how='left', validate='1:1')
    d['iso_l2'] = np.log2(d.iso / 1600.0)
    d['grp'] = d.dir.astype(str) + '/' + d.burst.astype(str)
    r = d[d.rating.notna() & (d.rc == 0)].reset_index(drop=True)
    y = (r.rating == 'sharp').to_numpy(int)
    groups = r.grp.to_numpy()
    print(
        f'{len(d)} single-box frames, {len(r)} rated ({y.sum()} sharp, {len(np.unique(groups))} bursts); '
        f'library ISA run: {os.path.basename(a.box)}'
    )
    print('ratings:', r.rating.value_counts().to_dict())
    hi = (r.iso >= 6400).to_numpy()
    print(f'ISO >= 6400: {hi.sum()} rated frames ({y[hi].sum()} sharp); ISO 12800: {(r.iso == 12800).sum()}')

    # ---------------------------------------------------------------- baselines
    fa4_pass = r.fa4_band.isin(PASS).to_numpy().astype(int)
    fa2_pass = r.fa_band_box.isin(PASS).to_numpy().astype(int)
    print('\n== baselines (bands as stored / rescored with the current focus_abs.classify)')
    for name, pred in (('fa4 (box + detector, fa4b)', fa4_pass), ('fa2 box-only band', fa2_pass)):
        print(
            f'  {name:32s} acc {fmt_ci((pred == y).mean(), boot_ci(acc_of(pred, y), groups))}'
            f'   ISO>=6400 acc {fmt_ci((pred[hi] == y[hi]).mean(), boot_ci(acc_of(pred[hi], y[hi]), groups[hi]))}'
        )
    fa4_p = r.fa4_p.to_numpy(float)
    ok = np.isfinite(fa4_p)
    print(f'  fa4 p AUC (rows with p): {auc(fa4_p[ok], y[ok]):.3f} (n={ok.sum()})')

    # ---------------------------------------------------------------- correlation with fa4 features
    print('\n== library features vs the fa4 box features (all frames)')
    for fa, lib in (
        ('fa_tile75', 'es_q75'),
        ('fa_hf', 'hf_snr'),
        ('fa_hf', 'hp_snr'),
        ('fa_sn', 'noise_sigma'),
        ('fa_ob', 'ob_med'),
    ):
        k = d[[fa, lib]].dropna()
        print(
            f'  {fa:10s} ~ {lib:12s} n={len(k):4d}  pearson {np.corrcoef(k[fa], k[lib])[0, 1]:.3f}  spearman {k[fa].rank().corr(k[lib].rank()):.3f}'
        )

    # ---------------------------------------------------------------- library models
    specs = [
        Spec('box: es75 + hf + iso (fa2-like)', ['es_q75', 'hf_snr', 'iso_l2']),
        Spec('box: es75 + hf + hp + iso', ['es_q75', 'hf_snr', 'hp_snr', 'iso_l2']),
        Spec('box: es75 + hf + ob25 + iso', ['es_q75', 'hf_snr', 'ob_q25', 'iso_l2']),
        Spec('box: es75 + hf + hp + ob25 + iso', ['es_q75', 'hf_snr', 'hp_snr', 'ob_q25', 'iso_l2']),
        Spec('box: es75 + hf + hp + obmed + iso', ['es_q75', 'hf_snr', 'hp_snr', 'ob_med', 'iso_l2']),
    ]
    if a.subj:
        # subject features where the detector found a bird, else the box features
        for c in ('es_q75', 'hf_snr', 'hp_snr', 'ob_q25', 'ob_med', 'noise_sigma'):
            r['c_' + c] = np.where(np.isfinite(r.get('s_' + c, np.nan)), r.get('s_' + c, np.nan), r[c])
        r['has_subj'] = np.isfinite(r['s_es_q75']).astype(float) if 's_es_q75' in r else 0.0
        specs += [
            Spec('subj: es75 + hf + iso', ['s_es_q75', 's_hf_snr', 'iso_l2']),
            Spec('subj: es75 + hf + hp + ob25 + iso', ['s_es_q75', 's_hf_snr', 's_hp_snr', 's_ob_q25', 'iso_l2']),
            Spec(
                'subj+box: s_es75 + s_ob25 + b_es75 + b_ob25 + iso',
                ['s_es_q75', 's_ob_q25', 'es_q75', 'ob_q25', 'iso_l2'],
            ),
            Spec(
                'subj+box: s_es75 + s_hf + s_ob25 + b_es75 + b_hf + b_ob25 + iso',
                ['s_es_q75', 's_hf_snr', 's_ob_q25', 'es_q75', 'hf_snr', 'ob_q25', 'iso_l2'],
            ),
            Spec(
                'fallback: subj else box (es75 + hf + hp + ob25 + iso)',
                ['c_es_q75', 'c_hf_snr', 'c_hp_snr', 'c_ob_q25', 'iso_l2'],
            ),
        ]
    print('\n== library models, out of fold (LOBO = leave one burst out; 10-fold x %d grouped by burst)' % a.repeats)
    print(
        f'  {"model":64s} {"LOBO acc [95% CI]":24s} {"kfold acc":10s} {"AUC":6s} {"ISO>=6400 acc [CI]":24s} {"d vs fa4 [CI]":24s}'
    )
    best = None
    results = {}
    for sp in specs:
        p = oof_predict(sp, r, y, groups, None, a.lam)
        pred = (p >= 0.5).astype(int)
        pred[~np.isfinite(p)] = 0
        accs = []
        for rep in range(a.repeats):
            pk = oof_predict(sp, r, y, groups, kfold_groups(groups, 10, rep), a.lam)
            pk = np.where(np.isfinite(pk), pk, 0)
            accs.append(((pk >= 0.5).astype(int) == y).mean())
        acc = (pred == y).mean()
        ci = boot_ci(acc_of(pred, y), groups)
        cih = boot_ci(acc_of(pred[hi], y[hi]), groups[hi])
        dci = boot_ci(diff_of(pred, fa4_pass, y), groups)
        fin = np.isfinite(p)
        print(
            f'  {sp.name:64s} {fmt_ci(acc, ci):24s} {np.mean(accs):.3f}      {auc(p[fin], y[fin]):.3f}  '
            f'{fmt_ci((pred[hi] == y[hi]).mean(), cih):24s} {fmt_ci(acc - (fa4_pass == y).mean(), dci):24s}'
        )
        results[sp.name] = (p, pred, acc)
        if best is None or acc > best[1]:
            best = (sp, acc, p)
    # ---------------------------------------------------------------- the chosen box model: coefficients
    sp = specs[3]
    X = sp.matrix(r)
    ok = np.isfinite(X).all(1)
    mu, sd = standardise_fit(X[ok])
    w = fit_logistic((X[ok] - mu) / sd, y[ok], a.lam)
    raw = w[1:] / sd
    b0 = w[0] - (raw * mu).sum()
    print(f'\n== full-data fit of "{sp.name}" (n={ok.sum()}), raw-scale coefficients:')
    print('  b0 = %.4f, ' % b0 + ', '.join(f'{c} = {v:.4f}' for c, v in zip(sp.cols, raw)))
    # without ob (rows where ob is NaN)
    sp2 = Spec('no-ob', [c for c in sp.cols if c != 'ob_q25'])
    X2 = sp2.matrix(r)
    ok2 = np.isfinite(X2).all(1)
    mu2, sd2 = standardise_fit(X2[ok2])
    w2 = fit_logistic((X2[ok2] - mu2) / sd2, y[ok2], a.lam)
    raw2 = w2[1:] / sd2
    b02 = w2[0] - (raw2 * mu2).sum()
    print('  submodel without ob_q25: b0 = %.4f, ' % b02 + ', '.join(f'{c} = {v:.4f}' for c, v in zip(sp2.cols, raw2)))
    p_full = predict(w, (X[ok] - mu) / sd)
    print('  in-sample acc %.3f (optimistic; use the LOBO figures above)' % ((p_full >= 0.5) == y[ok]).mean())
    # band purity of the LOBO p of that model
    p = results[sp.name][0]
    print('  LOBO band purity (share rated sharp): ', end='')
    for lo, hi_, name in ((0.8, 1.01, 'sharp'), (0.5, 0.8, 'likely'), (0.2, 0.5, 'unsure'), (-0.01, 0.2, 'soft')):
        k = np.isfinite(p) & (p >= lo) & (p < hi_)
        print(f'{name} {y[k].mean() if k.any() else float("nan"):.2f} (n={k.sum()})  ', end='')
    print()
    # per ISO band
    print('  LOBO accuracy by ISO:')
    pred = (np.where(np.isfinite(p), p, 0) >= 0.5).astype(int)
    for lo, hi_ in ((0, 1600), (1600, 6400), (6400, 12800), (12800, 1e9)):
        k = ((r.iso >= lo) & (r.iso < hi_)).to_numpy()
        if k.sum():
            print(
                f'    ISO [{lo}, {hi_}): n={k.sum():3d}  library {(pred[k] == y[k]).mean():.3f}   fa4 {(fa4_pass[k] == y[k]).mean():.3f}   fa2 box {(fa2_pass[k] == y[k]).mean():.3f}'
            )
    print('  LOBO confusion of the library box model by rating:')
    tab = pd.crosstab(r.rating, np.where(pred == 1, 'pass', 'fail'))
    print('   ' + tab.to_string().replace('\n', '\n   '))
    if a.out:
        o = r[['path', 'dir', 'file', 'burst', 'rating', 'iso', 'fa4_band', 'fa4_p']].copy()
        for name, (pp, pr, _) in results.items():
            o[name] = pp
        o.to_csv(a.out, index=False)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
