#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Benchmark every ISA path on a manifest: single thread, then all cores on the best path.
#   tools/bench.sh MANIFEST.csv OUT_DIR [BOX_COL] [REPEAT]
# Writes OUT_DIR/feat_<isa>.csv and prints ms/frame lines.
set -e
M="$1"; O="$2"; COL="${3:-af_box}"; REP="${4:-3}"
B="$(dirname "$0")/../build"
mkdir -p "$O"
for isa in scalar avx2 avx512; do
    echo "== $isa, 1 thread"
    "$B/sharp_cli" --isa $isa --threads 1 --repeat "$REP" --box-col "$COL" --out "$O/feat_$isa.csv" "$M" 2>&1 | grep -E 'best|not available' || true
done
for isa in avx2 avx512; do
    echo "== $isa, all threads"
    "$B/sharp_cli" --isa $isa --threads 0 --repeat "$REP" --box-col "$COL" --out "$O/feat_${isa}_mt.csv" "$M" 2>&1 | grep -E 'best|not available' || true
done
