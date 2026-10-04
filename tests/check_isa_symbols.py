#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the linked library: no AVX code on a baseline path, no FMA anywhere.

The AVX2 and AVX-512 translation units are compiled with -mavx2 / -mavx512f. A function with external
linkage that several units emit (a COMDAT symbol: an inline function or a template instantiation such
as std::vector<float>::_M_default_append) is merged by the linker into one copy, and nothing in the
language says which unit's copy is kept. If the copy of an AVX unit were kept, a caller in a baseline
unit would execute AVX instructions on a CPU that has none (SIGILL). The build lists the ISA units
after the baseline units, so the usual linkers keep the baseline copy; this check proves it for the
library that was actually built, whatever the linker, link order or LTO did:

1. COMDAT copies: every function that units of different ISA levels define (read from the objects
   with nm) must, in the linked library, contain only instructions of the lowest of those levels:
   no VEX or EVEX encoded instruction for the baseline (x86-64 SSE2), no EVEX encoded instruction
   (AVX-512) for the AVX2 level. The encoding is read from the instruction bytes.
2. Undispatched calls: a lower-level unit must not call a function that only higher-level units
   define, except the per-ISA entry points, which the runtime dispatch only calls on a CPU that
   has the ISA (their names carry the ISA: isa_avx2 / isa_avx512 namespaces, *_avx2 / *_avx512).
3. FMA: no function may contain an FMA instruction (vfmadd, vfmsub, vfnmadd, vfnmsub). The library is
   compiled with -ffp-contract=off so that every path rounds every product, which keeps the kernels
   bit-identical to numpy and to each other; an FMA in the binary means a compile option (for example
   one added to SHARP_AVX512_OPTS) turned contraction back on, or code uses an FMA intrinsic.

Usage: check_isa_symbols.py LIBRARY OBJECT... [--nm NM] [--objdump OBJDUMP]
       an OBJECT argument @FILE reads object paths from FILE, one per line or separated by ';'.
Exit status: 0 pass, 1 violation, 77 skipped (no objdump / nm, not x86-64 ELF, stripped library,
objects nm cannot read).
"""

import os
import re
import shutil
import subprocess
import sys

FUNC = re.compile(r'^[0-9a-f]+ <(.+)>:$')
NM_LINE = re.compile(r'^[0-9a-fA-F]*\s+([A-Za-z])\s(.+)$')
INSN = re.compile(r'^\s*[0-9a-f]+:\s((?:[0-9a-f]{2}\s)+)\s*(.*)$')  # GNU and LLVM objdump layouts
ISA_NAME = re.compile(r'isa_avx512|isa_avx2|_avx512|_avx2')
PREFIXES = {'26', '2e', '36', '3e', '64', '65', '66', '67', 'f2', 'f3'}
FMA = ('vfmadd', 'vfmsub', 'vfnmadd', 'vfnmsub')


def level(path):
    b = os.path.basename(path)
    return 2 if '_avx512' in b else 1 if '_avx2' in b else 0


def read_objects(args):
    objs = []
    for a in args:
        if a.startswith('@'):
            with open(a[1:]) as f:
                objs += [tok.strip() for tok in re.split(r'[;\n]', f.read()) if tok.strip()]
        else:
            objs.append(a)
    return objs


def nm_syms(nm, obj):
    """(defined global functions, undefined references) of one object file, demangled"""
    out = subprocess.run([nm, '-C', obj], capture_output=True, text=True, check=False)
    if out.returncode:
        return None, None
    defs, undef = set(), set()
    for ln in out.stdout.splitlines():
        m = NM_LINE.match(ln)  # value (blank when undefined; 8 or 16 digits), type, name
        if m is None:
            continue
        t, name = m.group(1), m.group(2)
        if t in ('T', 'W', 'i'):  # global functions (W: weak, the COMDAT copies)
            defs.add(name)
        elif t == 'U':
            undef.add(name)
    return defs, undef


def main():
    argv = sys.argv[1:]
    opt = {}
    for k in ('--nm', '--objdump'):
        if k in argv:
            i = argv.index(k)
            opt[k] = argv[i + 1]
            del argv[i : i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 2
    lib, objs = argv[0], read_objects(argv[1:])
    nm, objdump = opt.get('--nm', 'nm'), opt.get('--objdump', 'objdump')
    for tool in (nm, objdump):
        if shutil.which(tool) is None:
            print(f'skipped: {tool} not found')
            return 77
    head = subprocess.run([objdump, '-f', lib], capture_output=True, text=True, check=False)
    if head.returncode or 'x86-64' not in head.stdout:
        print('skipped: not an x86-64 ELF library')
        return 77

    # 1 and 2 from the objects: which functions several ISA levels define, which calls cross levels
    defined = {}  # name -> set of levels
    undef = []  # (level, name)
    for o in objs:
        d, u = nm_syms(nm, o)
        if d is None or (not d and not u):
            print(f'skipped: {nm} cannot read {o} (an LTO object needs the matching nm, e.g. gcc-nm or llvm-nm)')
            return 77
        lv = level(o)
        for n in d:
            defined.setdefault(n, set()).add(lv)
        undef.extend((lv, n) for n in u)
    need = {n: min(lv) for n, lv in defined.items() if len(lv) > 1}
    errors = []
    for lv, n in sorted(set(undef)):
        if n in defined and min(defined[n]) > lv and not ISA_NAME.search(n):
            errors.append(f'level {lv} code calls {n}, which only level {min(defined[n])} units define')

    # 1 and 3 on the linked library
    dis = subprocess.run([objdump, '-d', '-C', '-M', 'att', lib], capture_output=True, text=True, check=True).stdout
    nfunc, seen, fma = 0, set(), []
    name, lv_need = None, None
    for line in dis.splitlines():
        m = FUNC.match(line)
        if m:
            name = m.group(1)
            nfunc += 1
            lv_need = need.get(name)
            if lv_need is not None:
                seen.add(name)
            continue
        m = INSN.match(line.replace('\t', ' '))  # address: instruction bytes, instruction
        if name is None or m is None or not m.group(2).strip():
            continue
        ins = ' '.join(m.group(2).split())
        if ins.split(' ', 1)[0].startswith(FMA):
            fma.append(name)
        if lv_need is None:
            continue
        op = next((b for b in m.group(1).split() if b not in PREFIXES), '')
        enc = 2 if op == '62' else 1 if op in ('c4', 'c5') else 0  # EVEX (AVX-512), VEX (AVX), legacy
        if enc > lv_need:
            what = 'AVX-512' if enc == 2 else 'AVX'
            errors.append(
                f'{name}: the {what} copy of a function level {lv_need} units also define won the link ({ins})'
            )
            lv_need = None  # one message per function
    if nfunc == 0:
        print('skipped: no functions in the disassembly (stripped library?)')
        return 77
    errors += [f'{n}: FMA instruction (floating-point contraction is on?)' for n in sorted(set(fma))]
    print(
        f'{len(objs)} objects, {nfunc} functions; {len(need)} functions defined at several ISA levels, '
        f'{len(seen)} of them out of line in the library; {len(errors)} errors'
    )
    for e in errors:
        print('ERROR:', e)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
