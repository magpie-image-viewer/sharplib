#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Score a subject finder's masks on the test set made by tools/subject/prep.py.

    python3 tools/subject/eval.py MASKDIR [--set DIR] [--name NAME] [-j 14] [--boot 1000]
    python3 tools/subject/eval.py yolo          # the YOLO reference masks (sanity: reproduces cpp_model.py)
    python3 tools/subject/eval.py MASKDIR --iou-only   # tuning: agreement with YOLO on the unrated frames only

MASKDIR holds, per frame id of meta.jsonl, <id>.png: the subject mask on the region grid of <id>.png in
the set (0 = background, > 0 = subject); a missing file means "no subject found". An optional
<id>.json {"conf": c} gives the finder's confidence (default 1; 0 = no subject).

Reported:
  1. agreement with the YOLO mask on the frames where YOLO found a subject with conf >= 0.5 (a proxy:
     YOLO masks are not ground truth; they leak into occluders too): IoU median / mean, precision
     (share of the finder's mask inside YOLO's), recall;
  2. the focus score with the finder's mask: its subject features (Magpie focus_abs.measure_subject, the same
     function the viewer uses, fed the finder's mask in place of YOLO's) go through Magpie's
     analysis-scripts/focus_abs/cpp_model.py, leave-one-burst-out on the user's ratings; the model row
     that matches the viewer is 'fa4 + legacy p, contrast band' (p_bird refitted per fold). Its accuracy
     is compared with the YOLO reference, paired, with a cluster bootstrap over bursts.
--iou-only reports part 1 on the frames not listed in SET/rated.txt and skips part 2 (no raw decode, no
ratings touched), so it is the one to tune with.
Outputs go to MASKDIR/eval/ (det.csv, oof.csv, cpp_model.txt, summary.json).
"""

import argparse, json, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

MAGPIE = _paths.repo()
sys.path.insert(0, MAGPIE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from field import cr3, focus_abs, frame, tjdec  # noqa: E402

SSD = _paths.data()
SET = f'{SSD}/subject_cpu/set'
BOX = f'{SSD}/subject_cpu/box_v3.csv'
ROW = 'fa4 + legacy p, contrast band'
COLS = ['dir', 'file', 'subj_box'] + list(focus_abs.SUBJECT_KEYS) + ['s_model', 'error']


def load_mask(path):
    if not os.path.exists(path):
        return None
    m = np.asarray(Image.open(path).convert('L')) > 0
    return m if m.any() else None


def work(a):
    m, setd, mdir, name, iou_only = a
    i, R, sc = m['id'], m['R'], m['sc']
    mk = load_mask(f'{setd}/{i}.yolo.png' if mdir == 'yolo' else f'{mdir}/{i}.png')
    conf = 1.0
    if mdir == 'yolo':
        conf = (m['yolo'] or {}).get('conf', 0.0)
    elif os.path.exists(f'{mdir}/{i}.json'):
        conf = float(json.load(open(f'{mdir}/{i}.json')).get('conf', 1.0))
    row = dict(dir=m['dir'], file=m['file'], s_model=name, error='')
    ag = None
    ym = load_mask(f'{setd}/{i}.yolo.png')
    if ym is not None and m['yolo'] and m['yolo']['conf'] >= 0.5:
        if mk is None:
            ag = (0.0, np.nan, 0.0)
        else:
            it = (mk & ym).sum()
            ag = (it / (mk | ym).sum(), it / mk.sum(), it / ym.sum())
    if iou_only:
        return None, ag
    try:
        if mk is None or conf <= 0:
            row.update(focus_abs.subject_empty(True))
        else:
            ys, xs = np.nonzero(mk)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            fb = (int(R[0] + x0 * sc), int(R[1] + y0 * sc), int(R[0] + x1 * sc), int(R[1] + y1 * sc))
            sub = dict(box=fb, conf=conf, mask=mk[y0:y1, x0:x1])
            head, jpg = cr3.read_cr3(m['path'])
            W, H = m['W'], m['H']
            cx, cy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
            X0, X1 = (
                max(fb[0] - frame.SUBJ_MARGIN, cx - frame.SUBJ_MAX / 2),
                min(fb[2] + frame.SUBJ_MARGIN, cx + frame.SUBJ_MAX / 2),
            )
            Y0, Y1 = (
                max(fb[1] - frame.SUBJ_MARGIN, cy - frame.SUBJ_MAX / 2),
                min(fb[3] + frame.SUBJ_MARGIN, cy + frame.SUBJ_MAX / 2),
            )
            Rr = (int(max(0, X0)), int(max(0, Y0)), int(min(W, np.ceil(X1))), int(min(H, np.ceil(Y1))))
            y = tjdec.decode_gray(jpg, Rr)
            row.update(focus_abs.measure_subject(y, (Rr[0], Rr[1]), sub, tuple(m['box'])))
    except Exception as e:  # noqa: BLE001
        row['error'] = type(e).__name__
    return {k: row.get(k, '') for k in COLS}, ag


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('maskdir')
    ap.add_argument('--set', default=SET)
    ap.add_argument('--name')
    ap.add_argument('--ref', default=f'{SSD}/subject_cpu/yolo_eval/oof.csv', help='OOF of the YOLO reference')
    ap.add_argument('-j', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--iou-only', action='store_true', help='agreement with YOLO on the unrated frames only')
    a = ap.parse_args()
    meta = [json.loads(l) for l in open(f'{a.set}/meta.jsonl')]
    if a.iou_only:
        rated = set(open(f'{a.set}/rated.txt').read().split())
        meta = [m for m in meta if m['id'] not in rated]
    out = f'{SSD}/subject_cpu/yolo_eval' if a.maskdir == 'yolo' else f'{a.maskdir}/eval'
    os.makedirs(out, exist_ok=True)
    name = a.name or os.path.basename(a.maskdir.rstrip('/'))
    with ProcessPoolExecutor(a.j) as ex:
        res = list(ex.map(work, [(m, a.set, a.maskdir, name, a.iou_only) for m in meta], chunksize=4))
    ag = np.array([x for _, x in res if x is not None], float)
    if a.iou_only:
        summ = dict(name=name, unrated_frames=len(meta), yolo_frames=len(ag))
        if len(ag):
            summ.update(
                iou_median=float(np.median(ag[:, 0])),
                iou_mean=float(ag[:, 0].mean()),
                precision=float(np.nanmean(ag[:, 1])),
                recall=float(ag[:, 2].mean()),
                missed=int((ag[:, 2] == 0).sum()),
            )
        json.dump(summ, open(f'{out}/iou_unrated.json', 'w'), indent=1)
        print(json.dumps(summ))
        return
    pd.DataFrame([r for r, _ in res], columns=COLS).to_csv(f'{out}/det.csv', index=False)
    summ = dict(
        name=name,
        frames=len(meta),
        found=int(sum(r['fa_s_conf'] not in ('', 0, 0.0) and float(r['fa_s_conf']) > 0 for r, _ in res)),
        errors=int(sum(bool(r['error']) for r, _ in res)),
    )
    if len(ag):
        summ.update(
            yolo_frames=len(ag),
            iou_median=float(np.median(ag[:, 0])),
            iou_mean=float(ag[:, 0].mean()),
            precision=float(np.nanmean(ag[:, 1])),
            recall=float(ag[:, 2].mean()),
        )
    txt = subprocess.run(
        [
            sys.executable,
            f'{MAGPIE}/analysis-scripts/focus_abs/cpp_model.py',
            '--box',
            BOX,
            '--det',
            f'{out}/det.csv',
            '--out',
            f'{out}/oof.csv',
            '--boot',
            str(a.boot),
        ],
        capture_output=True,
        text=True,
    )
    open(f'{out}/cpp_model.txt', 'w').write(txt.stdout + txt.stderr)
    for l in txt.stdout.splitlines():
        if l.startswith(ROW) or l.startswith('contrast  ') or l.startswith('cpp with detector'):
            print(l)
    o = pd.read_csv(f'{out}/oof.csv')
    y = (o.rating == 'sharp').to_numpy(int)
    pred = o[f'band [{ROW}]'].isin(['sharp', 'likely']).to_numpy(int)
    summ['acc'] = float((pred == y).mean())
    summ['wrongpart_caught'] = float((pred[o.rating == 'wrongpart'] == 0).mean())
    summ['sharp_kept'] = float((pred[o.rating == 'sharp'] == 1).mean())
    if a.maskdir != 'yolo' and os.path.exists(a.ref):
        rf = pd.read_csv(a.ref).set_index('path').loc[o.path]
        pr = rf[f'band [{ROW}]'].isin(['sharp', 'likely']).to_numpy(int)
        g = o.grp.to_numpy()
        gs = np.unique(g)
        idx = {k: np.nonzero(g == k)[0] for k in gs}
        rng = np.random.default_rng(1)
        d = [
            (lambda i: (pred[i] == y[i]).mean() - (pr[i] == y[i]).mean())(
                np.concatenate([idx[k] for k in rng.choice(gs, len(gs))])
            )
            for _ in range(a.boot)
        ]
        summ['vs_yolo'] = float((pred == y).mean() - (pr == y).mean())
        summ['vs_yolo_ci'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    json.dump(summ, open(f'{out}/summary.json', 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
