#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the library's subject finder (sharp_subject_rgb) over the test set of tools/subject/prep.py.

    python3 tools/subject/run.py OUTDIR [--lib build/libsharp.so] [--set DIR] [-j 8] [--only ID ...] [--seed yolo]

--seed yolo runs the hybrid source instead: sharp_subject_rgb_seeded seeded with the YOLO mask
(<id>.yolo.png) and the YOLO box; frames without a YOLO mask are skipped. With --fallback the YOLO mask is
written where the finder returns conf 0 (as the viewer's Hybrid source does).

Writes OUTDIR/<id>.png (the mask, 0 / 255, on the region grid; no file when conf is 0) and
OUTDIR/<id>.json ({"conf", "area", "ms"}), then prints the median and 95th percentile time per frame.
Score the result with tools/subject/eval.py OUTDIR.
"""

import argparse, ctypes, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

SSD = _paths.data()
HERE = os.path.dirname(os.path.abspath(__file__))


class Subject(ctypes.Structure):
    _fields_ = [('box', ctypes.c_int * 4), ('conf', ctypes.c_float), ('area', ctypes.c_int), ('ms', ctypes.c_float)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('--lib', default=os.path.join(HERE, '..', '..', 'build', 'libsharp.so'))
    ap.add_argument('--set', default=f'{SSD}/subject_cpu/set')
    ap.add_argument('-j', type=int, default=8)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--seed', choices=['yolo'])
    ap.add_argument('--fallback', action='store_true')
    a = ap.parse_args()
    lib = ctypes.CDLL(os.path.abspath(a.lib))
    f = lib.sharp_subject_rgb
    f.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_ssize_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(Subject),
        ctypes.c_void_p,
    ]
    f.restype = ctypes.c_int
    fs = lib.sharp_subject_rgb_seeded if a.seed else None
    if fs:
        fs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.POINTER(Subject),
            ctypes.c_void_p,
        ]
        fs.restype = ctypes.c_int
    meta = [json.loads(l) for l in open(f'{a.set}/meta.jsonl')]
    if a.only:
        meta = [m for m in meta if m['id'] in a.only or m['file'].split('.')[0] in a.only]
    os.makedirs(a.out, exist_ok=True)

    def one(m):
        rgb = np.ascontiguousarray(np.asarray(Image.open(f"{a.set}/{m['id']}.png").convert('RGB')))
        h, w = rgb.shape[:2]
        R, sc = m['R'], m['sc']
        seed = None
        if a.seed:
            yp = f"{a.set}/{m['id']}.yolo.png"
            if not m.get('yolo') or not os.path.exists(yp):
                return None
            seed = np.ascontiguousarray((np.asarray(Image.open(yp).convert('L')) > 127).astype(np.uint8) * 255)
            b = m['yolo']['box']
        else:
            b = m['box']
        box = (ctypes.c_int * 4)(
            int(round((b[0] - R[0]) / sc)),
            int(round((b[1] - R[1]) / sc)),
            int(round((b[2] - R[0]) / sc)),
            int(round((b[3] - R[1]) / sc)),
        )
        mask = np.zeros((h, w), np.uint8)
        s = Subject()
        t = time.perf_counter()
        if seed is not None:
            rc = fs(rgb.ctypes.data, w, h, w * 3, box, seed.ctypes.data, ctypes.byref(s), mask.ctypes.data)
        else:
            rc = f(rgb.ctypes.data, w, h, w * 3, box, ctypes.byref(s), mask.ctypes.data)
        ms = (time.perf_counter() - t) * 1e3
        conf = float(s.conf) if rc == 0 else 0.0
        if seed is not None and a.fallback and not (conf > 0 and mask.any()):
            mask, conf = seed.copy(), -1.0  # conf -1 marks the YOLO fallback
        if os.path.exists(f"{a.out}/{m['id']}.png"):
            os.remove(f"{a.out}/{m['id']}.png")
        if conf != 0 and mask.any():
            Image.fromarray(mask).save(f"{a.out}/{m['id']}.png")
        json.dump(dict(rc=rc, conf=conf, area=int(s.area), ms=ms), open(f"{a.out}/{m['id']}.json", 'w'))
        return ms, rc

    if not meta:
        sys.exit('no frames selected')
    with ThreadPoolExecutor(a.j) as ex:
        r = [x for x in ex.map(one, meta) if x is not None]
    ms = np.array([x for x, _ in r])
    bad = sum(rc != 0 for _, rc in r)
    print(
        f'{len(r)} frames, {bad} errors, ms/frame median {np.median(ms):.1f}, p95 {np.percentile(ms, 95):.1f} '
        f'(wall per frame with -j {a.j}; single-thread cost = these with -j 1)'
    )


if __name__ == '__main__':
    main()
