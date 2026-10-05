#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check that every public header compiles alone, as C99 and as C++17, and that the umbrella sharp.h does too.

Each of include/sharp.h and include/sharp/*.h is the only line of a translation unit that is compiled with
-fsyntax-only -Wall -Wextra -pedantic -Werror (so a header that forgets an include or a guard fails), once with the
C compiler and once with the C++ compiler; every header is also included twice to prove the include guard.

Usage: check_headers.py INCLUDE_DIR [--imgcore-include DIR] [--cc CC] [--cxx CXX]. Exit 0 = all compile, 1 = a failure, 77 = no compiler."""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('include')
    ap.add_argument('--imgcore-include', help='folder with imgcore/imgcore.h, which the public headers include')
    ap.add_argument('--cc', default=os.environ.get('CC', 'cc'))
    ap.add_argument('--cxx', default=os.environ.get('CXX', 'c++'))
    a = ap.parse_args()
    cc, cxx = shutil.which(a.cc), shutil.which(a.cxx)
    if not cc or not cxx:
        print('no C or C++ compiler found')
        return 77
    heads = ['sharp.h'] + sorted(
        'sharp/' + os.path.basename(p) for p in glob.glob(os.path.join(a.include, 'sharp', '*.h'))
    )
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for h in heads:
            for lang, exe, std in (('c', cc, '-std=c99'), ('c++', cxx, '-std=c++17')):
                src = os.path.join(tmp, 'unit.' + ('c' if lang == 'c' else 'cpp'))
                with open(src, 'w') as f:
                    f.write(f'#include "{h}"\n#include "{h}"\n')
                cmd = [
                    exe,
                    std,
                    '-fsyntax-only',
                    '-Wall',
                    '-Wextra',
                    '-pedantic',
                    '-Werror',
                    '-I' + a.include,
                    *(['-I' + a.imgcore_include] if a.imgcore_include else []),
                    src,
                ]
                r = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if r.returncode:
                    bad += 1
                    print(f'FAIL {h} [{lang}]\n{r.stderr}')
                else:
                    print(f'OK {h} [{lang}]')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
