#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parity of the Pan Diff Blobs export (sharp_pdiff_*) against the numpy spike of Magpie. Prototype check script.

Runs the C++ tracker through ctypes on the 1/4-scale grey frames the numpy reference prepared (its cached `pre_*.pkl`,
or a fresh decode when there is none), then compares: the pan of every step, the residual of every frame, the blob
count of every frame, the target box and state of every frame, and the reference metrics recomputed from the C++
boxes (hit / IoU against a detector reference, and for a burst with eye-point labels the labels inside the box).

The reference is two Magpie modules, `track_diff.py` and `track_diff2.py` (branch track-diff2), found in the folder
$PDIFF_REF_DIR; the Magpie checkout must be on PYTHONPATH (it supplies the `field` package they import). The
reference reads $TRACKDET_RAWS, $TRACKDET_LABELS and $TRACKDET_OUT (the folder of its caches and `detref_<first>.pkl`).
The detector reference is the Magpie subject detector's boxes, NOT human ratings; the eye-point labels are human.

  PDIFF_REF_DIR=<ref> PYTHONPATH=<magpie> python tools/pdiff_parity.py first last [hyps]

The library is loaded from $MAGPIE_SHARPLIB (a build folder or a library file), else from <repo>/build.
"""

import ctypes as C
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('PDIFF_REF_DIR', '<ref>'))
import track_diff as td  # noqa: E402
import track_diff2 as t2  # noqa: E402

QS = td.QS


# ---- the library ---------------------------------------------------------------------------------------------


class Params(C.Structure):
    _fields_ = [
        ('pan_reduce', C.c_int),
        ('hyps', C.c_int),
        ('pan_min_z', C.c_float),
        ('eps', C.c_float),
        ('k_sig', C.c_float),
        ('r_floor', C.c_float),
        ('cell', C.c_int),
        ('cell_frac', C.c_float),
        ('min_cells', C.c_int),
        ('blob_gate', C.c_float),
        ('blob_gap', C.c_int),
        ('feat_gate', C.c_float),
        ('gate', C.c_float),
        ('gate_grow', C.c_float),
        ('pick', C.c_int),
        ('neigh', C.c_float),
        ('str_frac', C.c_float),
        ('str_ema', C.c_float),
        ('lost_n', C.c_int),
        ('size_smooth', C.c_float),
        ('size_lo', C.c_float),
        ('size_hi', C.c_float),
        ('merge_max', C.c_float),
        ('area_lo', C.c_float),
        ('area_hi', C.c_float),
        ('reacq_lo', C.c_float),
        ('reacq_hi', C.c_float),
        ('vel_smooth', C.c_float),
        ('keep_maps', C.c_int),
        ('map_div', C.c_int),
        ('min3', C.c_int),  # version 2 fields
        ('nmin', C.c_float),
        ('size_cap', C.c_float),
        ('exit_x', C.c_float),
        ('exit_tol', C.c_float),
        ('exit_reacq', C.c_float),
    ]


class Info(C.Structure):
    _fields_ = [
        ('frames', C.c_int),
        ('blobs', C.c_int),
        ('targets', C.c_int),
        ('map_w', C.c_int),
        ('map_h', C.c_int),
        ('ms_pan', C.c_float),
        ('ms_resid', C.c_float),
        ('ms_blobs', C.c_float),
        ('ms_assoc', C.c_float),
    ]


class Frame(C.Structure):
    _fields_ = [
        ('pan_x', C.c_float),
        ('pan_y', C.c_float),
        ('pan_z', C.c_float),
        ('nhyp', C.c_int),
        ('hyp', C.c_int),
        ('hyp_x', C.c_float * 4),
        ('hyp_y', C.c_float * 4),
        ('hyp_res', C.c_float * 4),
        ('level', C.c_float),
        ('med', C.c_float),
        ('mad', C.c_float),
        ('nblobs', C.c_int),
    ]


class Blob(C.Structure):
    _fields_ = [
        ('frame', C.c_int),
        ('id', C.c_int),
        ('x0', C.c_float),
        ('y0', C.c_float),
        ('x1', C.c_float),
        ('y1', C.c_float),
        ('area', C.c_int),
        ('mean_res', C.c_float),
        ('cx', C.c_float),
        ('cy', C.c_float),
        ('vx', C.c_float),
        ('vy', C.c_float),
        ('age', C.c_int),
        ('has_feat', C.c_int),
        ('feat', C.c_float * 2),
    ]


class Target(C.Structure):
    _fields_ = [
        ('track', C.c_int),
        ('frame', C.c_int),
        ('state', C.c_int),
        ('id', C.c_int),
        ('x0', C.c_float),
        ('y0', C.c_float),
        ('x1', C.c_float),
        ('y1', C.c_float),
        ('nmerge', C.c_int),
    ]


class ICImage(C.Structure):
    """imgcore's ic_image (stride in elements)"""

    _fields_ = [
        ('data', C.c_void_p),
        ('width', C.c_int32),
        ('height', C.c_int32),
        ('stride', C.c_ssize_t),
        ('pixel', C.c_int32),
        ('layout', C.c_int32),
    ]


IC_U8, IC_F32, IC_GREY = 1, 3, 1


def load_lib():
    p = os.environ.get('MAGPIE_SHARPLIB') or os.path.join(os.path.dirname(HERE), 'build')
    if os.path.isdir(p):
        p = os.path.join(p, 'libsharp.so')
    lib = C.CDLL(p)
    lib.sharp_pdiff_params_default.argtypes = [C.POINTER(Params)]
    lib.sharp_pdiff_open.argtypes = [C.c_int, C.c_int, C.POINTER(Params), C.POINTER(C.c_void_p)]
    lib.sharp_pdiff_push.argtypes = [C.c_void_p, C.POINTER(ICImage), C.c_void_p, C.c_void_p]
    lib.sharp_pdiff_seed.argtypes = [C.c_void_p, C.c_int, C.POINTER(C.c_float)]
    lib.sharp_pdiff_finish.argtypes = [C.c_void_p, C.POINTER(Info)]
    lib.sharp_pdiff_get.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.sharp_pdiff_residual.argtypes = [C.c_void_p, C.c_int, C.POINTER(ICImage)]
    lib.sharp_pdiff_close.argtypes = [C.c_void_p]
    return lib


def run_cpp(lib, greys, seeds, **over):
    """greys: list of uint8 (h, w); seeds: list of (frame, box in input px) -> dict(info, frames, blobs, target,
    residual (list of float32 arrays))"""
    p = Params()
    lib.sharp_pdiff_params_default(C.byref(p))
    p.keep_maps = 2
    for k in ('min3', 'nmin', 'size_cap', 'exit_x', 'exit_reacq'):  # the numpy reference is the version 1 tracker
        setattr(p, k, 0)
    for k, v in over.items():
        setattr(p, k, v)
    h, w = greys[0].shape
    d = C.c_void_p()
    assert lib.sharp_pdiff_open(w, h, C.byref(p), C.byref(d)) == 0
    for g in greys:
        g = np.ascontiguousarray(g)
        gi = ICImage(g.ctypes.data, w, h, g.strides[0], IC_U8, IC_GREY)
        assert lib.sharp_pdiff_push(d, C.byref(gi), None, None) == 0
    for f, bx in seeds:
        b = (C.c_float * 4)(*bx)
        assert lib.sharp_pdiff_seed(d, f, b) == 0
    info = Info()
    assert lib.sharp_pdiff_finish(d, C.byref(info)) == 0
    fr = (Frame * info.frames)()
    bl = (Blob * max(info.blobs, 1))()
    tg = (Target * max(info.targets * info.frames, 1))()
    assert lib.sharp_pdiff_get(d, fr, bl, tg) == 0
    res = []
    for i in range(info.frames):
        r = np.zeros((h, w), np.float32)
        ri = ICImage(r.ctypes.data, w, h, w, IC_F32, IC_GREY)  # the stride is in floats
        assert lib.sharp_pdiff_residual(d, i, C.byref(ri)) == 0
        res.append(r)
    lib.sharp_pdiff_close(d)
    return dict(
        info=info,
        frames=list(fr),
        blobs=list(bl)[: info.blobs],
        target=list(tg)[: info.targets * info.frames],
        residual=res,
    )


# ---- comparison ----------------------------------------------------------------------------------------------

STATE = {0: 'ok', 1: 'held', 2: 'lost', 3: 'ok'}  # a re-acquisition is 'ok' with a new id in the reference


def cpp_res(out, k=0):
    """the C++ target k as the reference's list of dict(box, status, id), boxes in full px"""
    res = []
    for t in out['target']:
        if t.track != k:
            continue
        box = None if t.state == 2 else [QS * t.x0, QS * t.y0, QS * t.x1, QS * t.y1]
        res.append(dict(box=box, status=STATE[t.state], id=t.id))
    return res


def box_diff(a, b):
    if a is None or b is None:
        return 0.0 if a is b else float('inf')
    return max(abs(x - y) for x, y in zip(a, b))


def compare(pre, out, ref, cpp, a):
    """prints the parity of one reference config against the C++ target"""
    n = len(pre['frames'])
    print('  per frame target box difference (full px) and state, frames where they differ:')
    bad = []
    for i in range(n):
        d = box_diff(ref[i]['box'], cpp[i]['box'])
        s = ref[i]['status'], cpp[i]['status']
        if i and (d > 1.0 or (s[0] != s[1] and not (s[0] == 'seed'))):
            bad.append('%d: d=%.1f ref %s/%s cpp %s/%s' % (pre['frames'][i], d, s[0], ref[i]['id'], s[1], cpp[i]['id']))
    print('   ', '; '.join(bad) if bad else 'none (every box within 1 px of the reference, same states)')


def main():
    a, b = int(sys.argv[1]), int(sys.argv[2])
    hyps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    lib = load_lib()
    pre = t2.get_pre(a, b)
    det = t2.load_det(a)
    labels = {n: v for n, v in td.load_labels().items() if a <= n <= b}
    n = len(pre['frames'])
    greys = pre['grey']
    seed = det.get(a)
    print(
        'burst %d..%d, %d frames, grey %s, seed (detector box of frame %d, full px) %s'
        % (a, b, n, greys[0].shape, a, [round(v) for v in seed])
    )
    sd = [(0, [v / QS for v in seed])]

    # the pan and the residual, C++ at hyps=1 against the reference (strongest peak)
    out = run_cpp(lib, greys, sd, hyps=hyps)
    fr = out['frames']
    dpan = [max(abs(fr[i].pan_x - pre['pans'][i][0]), abs(fr[i].pan_y - pre['pans'][i][1])) for i in range(1, n)]
    print('hyps=%d: pan max abs diff %.4f px (1/4-scale), median %.4f' % (hyps, max(dpan), float(np.median(dpan))))
    bad = [pre['frames'][i + 1] for i, d in enumerate(dpan) if d > 0.05]
    print('  frames with a pan differing by more than 0.05 px: %s' % (bad or 'none'))
    mx, rel = 0.0, []
    for i in range(n):
        r_ref = pre['R'][i].astype(np.float32)
        r_cpp = out['residual'][i]
        d = np.abs(r_ref - r_cpp)
        mx = max(mx, float(d.max()))
        rel.append(float((d > 0.02).mean()))
    print(
        '  residual (ref is float16): max abs diff %.4f, share of pixels differing by more than 0.02: max %.5f'
        % (mx, max(rel))
    )
    nb_ref = [len(x) for x in pre['blobs']]
    nb_cpp = [f.nblobs for f in fr]
    same = sum(1 for p, q in zip(nb_ref, nb_cpp) if p == q)
    print(
        '  blob counts equal in %d of %d frames (ref %d blobs, cpp %d); thresholds: max abs diff %.5f'
        % (same, n, sum(nb_ref), sum(nb_cpp), max(abs(fr[i].level - pre['thr'][i]) for i in range(n)))
    )
    diff = [(pre['frames'][i], nb_ref[i], nb_cpp[i]) for i in range(n) if nb_ref[i] != nb_cpp[i]]
    print('  frames with other counts (frame, ref, cpp): %s' % (diff or 'none'))

    # target configurations
    cfgs = [
        ('best+strg lost_n=2', dict(t2.FLAGS0, pick='best', strg=1), dict(t2.PAR, lost_n=2), dict(lost_n=2)),
        ('best+strg lost_n=4', dict(t2.FLAGS0, pick='best', strg=1), dict(t2.PAR, lost_n=4), dict(lost_n=4)),
        (
            'baseline (merge, no strg) lost_n=4',
            dict(t2.FLAGS0),
            dict(t2.PAR, lost_n=4),
            dict(pick=0, str_frac=0.0, lost_n=4),
        ),
    ]
    for name, F, par, over in cfgs:
        ref = t2.run_assoc(pre, list(seed), F, par)
        o = run_cpp(lib, greys, sd, hyps=hyps, **over)
        cpp = cpp_res(o)
        print('config %s' % name)
        s_ref = t2.evaluate(pre, ref, det, labels, 753 if a == 730 else None)
        s_cpp = t2.evaluate(pre, cpp, det, labels, 753 if a == 730 else None)
        print('  numpy ', t2.fmt(s_ref))
        print('  C++   ', t2.fmt(s_cpp))
        compare(pre, o, ref, cpp, a)
        i = o['info']
        print(
            '  timing ms/frame (C++): pan %.1f resid %.1f blobs %.1f assoc %.2f'
            % (i.ms_pan / n, i.ms_resid / n, i.ms_blobs / n, i.ms_assoc / n)
        )
    print('numpy per frame (ms): %s' % {k: round(v, 1) for k, v in pre['tm'].items()})


if __name__ == '__main__':
    main()
