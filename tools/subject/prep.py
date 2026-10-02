#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the subject-finder test set: for every single-box frame of the Magpie test selection, the
detector's search region in colour plus the YOLO reference subject (box, confidence, mask).

    MAGPIE_SUBJECT_CLASSES=bird <Magpie detector venv>/bin/python tools/subject/prep.py [--out DIR] [-j 8]

Per frame (id = dir__file stem) DIR gets:
  <id>.png       the search region (field/subject.search_region: the AF box grown and shifted along its
                 motion, as the detector sees it), RGB, decoded at the DCT scale `sc` (1, 2, 4 or 8) that
                 keeps its long side >= LONG_MIN px
  <id>.yolo.png  the YOLO11-seg subject mask on the same grid (0 / 255), only when the detector found one
and one line of meta.jsonl: id, dir, file, path, W, H (full-res), R (region, full-res px), sc,
box / prev (AF box and the previous frame's box, full-res px), frozen, and yolo = {box, conf} or null.
A CPU subject finder reads <id>.png and the AF box in region pixels ((box - R[:2]) / sc) and writes a
mask on the same grid; tools/subject/eval.py scores it.

The frame list, the burst geometry (previous box, frozen flag) and the detector come from the Magpie
checkout (MAGPIE_REPO, default: the sibling checkout ../magpie): the same frames as
analysis-scripts/focus_abs/cpp_model.py rates. The raws are only read. For a small extra set of hand-picked
frames from another shoot, pass its --cache, --raw, --out and --only STEM ...
"""

import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

MAGPIE = _paths.repo()
sys.path.insert(0, MAGPIE)
sys.path.insert(0, os.path.join(MAGPIE, 'analysis-scripts', 'park1-work', 'focus_abs'))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from field import cr3, subject, tjdec  # noqa: E402

SSD = _paths.data()
LONG_MIN = 512


def fid(f):
    return f"{f['dir']}__{os.path.splitext(f['file'])[0]}"


def work(a):
    f, out = a
    head, jpg = cr3.read_cr3(f['path'])
    W, H, _ = tjdec.header(jpg)
    box, prev = [float(v) for v in f['box']], f['prev']
    R = subject.search_region(box, prev, W, H, f['frozen'])
    long_ = max(R[2] - R[0], R[3] - R[1])
    sc = 1
    for s in (8, 4, 2):
        if long_ / s >= LONG_MIN:
            sc = s
            break
    Rs = (R[0] // sc, R[1] // sc, -(-R[2] // sc), -(-R[3] // sc))
    rgb = tjdec.decode(jpg, Rs, scale=sc, gray=False)
    i = fid(f)
    Image.fromarray(rgb).save(f'{out}/{i}.png')
    R = [Rs[0] * sc, Rs[1] * sc, Rs[0] * sc + rgb.shape[1] * sc, Rs[1] * sc + rgb.shape[0] * sc]
    res = subject.find_subject(jpg, box, prev, W, H, f['frozen'])
    y = None
    if res is not None:
        b = res['box']
        y = dict(box=list(b), conf=res['conf'], cls=res.get('cls'))
        if res['mask'] is not None:
            m = np.zeros(rgb.shape[:2], np.uint8)
            x0, y0 = (b[0] - R[0]) / sc, (b[1] - R[1]) / sc
            w, h = max(1, round((b[2] - b[0]) / sc)), max(1, round((b[3] - b[1]) / sc))
            mm = np.asarray(Image.fromarray(res['mask'].astype(np.uint8) * 255).resize((w, h), Image.BILINEAR)) >= 128
            xa, ya = int(round(x0)), int(round(y0))
            xs, ys = slice(max(0, xa), min(m.shape[1], xa + w)), slice(max(0, ya), min(m.shape[0], ya + h))
            m[ys, xs] = mm[ys.start - ya : ys.stop - ya, xs.start - xa : xs.stop - xa] * 255
            Image.fromarray(m).save(f'{out}/{i}.yolo.png')
    return dict(
        id=i,
        dir=f['dir'],
        file=f['file'],
        path=f['path'],
        W=W,
        H=H,
        R=R,
        sc=sc,
        box=box,
        prev=None if prev is None else [float(v) for v in prev],
        frozen=bool(f['frozen']),
        yolo=y,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', default=f'{SSD}/subject_cpu/set')
    ap.add_argument('--cache', default=f'{SSD}/testsel_work/box/cache.json')
    ap.add_argument('--raw', default=f'{SSD}/testsel')
    ap.add_argument('-j', type=int, default=8)
    ap.add_argument('--only', nargs='*', help='only these file stems (e.g. R52_6465), for a small extra set')
    a = ap.parse_args()
    import subject_park1

    if not subject.available():
        sys.exit('no detector (run with the Magpie detector venv)')
    from field import det_backend

    det_backend.serve_in_thread(subject.session())
    os.makedirs(a.out, exist_ok=True)
    frames = subject_park1.geometry(a.cache, a.raw)
    if a.only:
        frames = [f for f in frames if os.path.splitext(f['file'])[0] in a.only]
    t0 = time.time()
    with ProcessPoolExecutor(a.j) as ex, open(f'{a.out}/meta.jsonl', 'w') as fo:
        for k, m in enumerate(ex.map(work, [(f, a.out) for f in frames], chunksize=2)):
            fo.write(json.dumps(m) + '\n')
            if k % 100 == 99:
                print(f'{k + 1}/{len(frames)} {time.time() - t0:.0f} s', flush=True)
    print(f'{len(frames)} frames in {time.time() - t0:.0f} s -> {a.out}')


if __name__ == '__main__':
    main()
