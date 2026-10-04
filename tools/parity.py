#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parity check of sharplib builds: records every export's outputs on a fixed input set, then compares a new build
byte for byte. Reference files go to $MAGPIE_DATA/parity/sharplib/, never into the repository.

    python tools/parity.py record --lib <ref build>/libsharp.so --isa all
    python tools/parity.py check  --lib <new build>/libsharp.so --isa all
    python tools/parity.py layout --include <sharplib>/include    (struct layouts of the adapter against sharp.h)

One npz per case and ISA plus manifest.json (sha256 of every npz). Output: `REC <case> <isa>` when recording,
`OK <case> <isa>` or `DIFF <case> <isa> <field> max_abs=<x> max_rel=<y> n=<count>` when checking; exit 0 when all match.
Cases live in parity_cases.py and call only its adapter; ISA selection is done here through the adapter.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _paths
import parity_cases

ISAS = {'scalar': 0, 'avx2': 1, 'avx512': 2}


def store():
    """the reference folder $MAGPIE_DATA/parity/sharplib (created)"""
    d = _paths.data('parity', 'sharplib')
    os.makedirs(d, exist_ok=True)
    return d


def load(path):
    """-> (CDLL, ABI number): sharp_abi_version when the library has it, else sharp_version"""
    lib = C.CDLL(os.path.abspath(path))
    lib.sharp_version.restype = C.c_int
    abi = lib.sharp_abi_version() if hasattr(lib, 'sharp_abi_version') else lib.sharp_version()
    return lib, abi


def flat(out):
    """case output dict -> {name: np.ndarray} (bytes become uint8 arrays, numbers 0-d arrays)"""
    res = {}
    for k, v in out.items():
        if isinstance(v, (bytes, bytearray)):
            v = np.frombuffer(bytes(v), np.uint8)
        res[k] = np.asarray(v)
    return res


def _same(a, b):
    """byte equality of two arrays of the same dtype and shape (NaNs with equal bits count as equal)"""
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def compare(ref, new):
    """-> list of (field, max_abs, max_rel, n_diff) for fields that differ; n -1 marks a missing field or other shape"""
    bad = []
    for k in sorted(set(ref) | set(new)):
        if k not in ref or k not in new:
            bad.append((k, float('nan'), float('nan'), -1))
            continue
        a, b = ref[k], new[k]
        if a.shape != b.shape or a.dtype != b.dtype:
            bad.append((k, float('nan'), float('nan'), -1))
        elif a.tobytes() != b.tobytes():
            if a.dtype.kind in 'fiub':
                x, y = a.astype(np.float64), b.astype(np.float64)
                with np.errstate(invalid='ignore'):
                    d = np.abs(x - y)
                    rel = d / np.maximum(np.abs(x), 1e-12)
                nd = (
                    int(
                        np.count_nonzero(
                            a.view(np.uint8).reshape(a.shape + (-1,)) != b.view(np.uint8).reshape(b.shape + (-1,))
                        )
                    )
                    if a.size
                    else 0
                )
                # nd counts differing bytes when the values compare equal (NaN payloads, -0.0), else differing values
                nv = int(np.count_nonzero(~((x == y) | (np.isnan(x) & np.isnan(y)))))
                bad.append((k, float(np.nanmax(d)) if np.isfinite(d).any() else float('nan'),
                            float(np.nanmax(rel)) if np.isfinite(rel).any() else float('nan'), nv or nd))  # fmt: skip
            else:
                bad.append((k, float('nan'), float('nan'), int(a.size)))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['record', 'check', 'layout'])
    ap.add_argument('--lib', help='libsharp to record or check')
    ap.add_argument('--include', help='layout: folder with sharp.h')
    ap.add_argument('--isa', default='all', choices=['all', *ISAS])
    ap.add_argument('--case', default='', help='run only cases whose name starts with this')
    a = ap.parse_args()
    if a.mode == 'layout':
        if not a.include:
            sys.exit('layout needs --include <folder with sharp.h>')
        sys.exit(1 if parity_cases.layout_check(a.include) else 0)
    if not a.lib:
        sys.exit(f'{a.mode} needs --lib')
    lib, abi = load(a.lib)
    ad = parity_cases.adapter(abi, lib)
    d = store()
    manifest_path = os.path.join(d, 'manifest.json')
    manifest = {}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    isas = list(ISAS) if a.isa == 'all' else [a.isa]
    failed = 0
    t0 = time.time()
    for isa in isas:
        if not ad.set_isa(ISAS[isa]):
            print(f'SKIP {isa} (not available on this CPU)')
            continue
        for name, fn in parity_cases.CASES:
            if not name.startswith(a.case):
                continue
            out = flat(fn(ad))
            f = os.path.join(d, f'{name}.{isa}.npz')
            if a.mode == 'record':
                np.savez_compressed(f, **out)
                with open(f, 'rb') as fh:
                    manifest[f'{name}.{isa}'] = hashlib.sha256(fh.read()).hexdigest()
                print(f'REC {name} {isa}', flush=True)
                continue
            if not os.path.exists(f):
                print(f'DIFF {name} {isa} <no reference file> max_abs=nan max_rel=nan n=-1')
                failed += 1
                continue
            with np.load(f) as z:
                ref = {k: z[k] for k in z.files}
            bad = compare(ref, out)
            for k, mx, rel, n in bad:
                print(f'DIFF {name} {isa} {k} max_abs={mx:.6g} max_rel={rel:.6g} n={n}')
            failed += bool(bad)
            if not bad:
                print(f'OK {name} {isa}', flush=True)
    if a.mode == 'record':
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
    print(f'{a.mode} took {time.time() - t0:.1f} s', file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
