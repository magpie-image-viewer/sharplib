#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that sharp_subject_rgb_seeded with seed NULL reproduces sharp_subject_rgb bit for bit, on every
frame of the subject test set, against a reference build of the library (the build before the change).

    python3 tools/subject/seed_equiv.py --ref /path/to/old/libsharp.so [--lib build/libsharp.so] [-j 8]

Compares the result struct (box, conf, area) and the mask of: the reference sharp_subject_rgb, the new
sharp_subject_rgb and the new sharp_subject_rgb_seeded(seed = NULL). Exit status 1 on any difference.
"""

import argparse, ctypes, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # tools/: _paths
import _paths  # noqa: E402

SSD = _paths.data()
HERE = os.path.dirname(os.path.abspath(__file__))


class Subject(ctypes.Structure):
    _fields_ = [('box', ctypes.c_int * 4), ('conf', ctypes.c_float), ('area', ctypes.c_int), ('ms', ctypes.c_float)]


def bind(path, seeded):
    lib = ctypes.CDLL(os.path.abspath(path))
    if seeded:
        f = lib.sharp_subject_rgb_seeded
        f.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ssize_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_void_p,
            ctypes.POINTER(Subject),
            ctypes.c_void_p,
        ]
    else:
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
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ref', required=True)
    ap.add_argument('--lib', default=os.path.join(HERE, '..', '..', 'build', 'libsharp.so'))
    ap.add_argument('--set', default=f'{SSD}/subject_cpu/set')
    ap.add_argument('-j', type=int, default=8)
    a = ap.parse_args()
    ref = bind(a.ref, False)
    new = bind(a.lib, False)
    sd = bind(a.lib, True)
    meta = [json.loads(l) for l in open(f'{a.set}/meta.jsonl')]

    def one(m):
        rgb = np.ascontiguousarray(np.asarray(Image.open(f"{a.set}/{m['id']}.png").convert('RGB')))
        h, w = rgb.shape[:2]
        R, sc, b = m['R'], m['sc'], m['box']
        box = (ctypes.c_int * 4)(*[int(round((b[i] - R[i % 2]) / sc)) for i in range(4)])
        out = []
        for k, fn in enumerate((ref, new, sd)):
            s = Subject()
            mask = np.zeros((h, w), np.uint8)
            if k < 2:
                rc = fn(rgb.ctypes.data, w, h, w * 3, box, ctypes.byref(s), mask.ctypes.data)
            else:
                rc = fn(rgb.ctypes.data, w, h, w * 3, box, None, ctypes.byref(s), mask.ctypes.data)
            out.append((rc, tuple(s.box), np.float32(s.conf).tobytes(), s.area, mask.tobytes()))
        return m['id'], out[0] == out[1], out[0] == out[2], out[0][2] != np.float32(0).tobytes()

    with ThreadPoolExecutor(a.j) as ex:
        r = list(ex.map(one, meta))
    bad_new = [i for i, x, _, _ in r if not x]
    bad_sd = [i for i, _, x, _ in r if not x]
    nsub = sum(s for *_, s in r)
    print(
        f'{len(r)} frames ({nsub} with a subject): sharp_subject_rgb differs on {len(bad_new)}, '
        f'seeded(NULL) differs on {len(bad_sd)}'
    )
    for i in (bad_new + bad_sd)[:20]:
        print('  differs:', i)
    sys.exit(1 if bad_new or bad_sd else 0)


if __name__ == '__main__':
    main()
