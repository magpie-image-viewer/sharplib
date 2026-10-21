/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: CPU-only image sharpness / focus features for culling photos by focus (Canon R5 II tools).
 *
 * Plain C ABI. One shared library holds a portable scalar path and, on x86-64, an AVX2 path and an
 * AVX-512 path, or on AArch64 a NEON path; the fastest one the CPU supports is picked at load time
 * (override with the environment variable SHARP_ISA=scalar|avx2|avx512|neon, or SHARP_SIMD with the
 * same values when SHARP_ISA is unset, or sharp_set_isa()).
 *
 * All functions are thread-safe; each call uses its own thread-local scratch memory.
 * Return codes: 0 = ok, SHARP_E_* < 0 otherwise.
 */
#ifndef SHARP_H
#define SHARP_H

/* One header per domain in include/sharp/; each compiles alone (it includes core.h and what it needs). */
#include "sharp/core.h"
#include "sharp/model.h"
#include "sharp/measure.h"
#include "sharp/jpeg.h"
#include "sharp/cr3.h"
#include "sharp/debug.h"
#include "sharp/subject.h"
#include "sharp/mask.h"
#include "sharp/rawfeat.h"
#include "sharp/denoise.h"
#include "sharp/track.h"
#include "sharp/motion.h"
#include "sharp/klt.h"
#include "sharp/pdiff.h"
#include "sharp/crawl.h"
#include "sharp/defocus.h"
#include "sharp/ptrack.h"
#include "sharp/rawsteep.h"
#include "sharp/rawcross.h"
#include "sharp/rawedge.h"
#include "sharp/greendetail.h"
#include "sharp/rawcutoff.h"
#include "sharp/bandladder.h"
#include "sharp/heatbox.h"
#include "sharp/heatedge.h"
#include "sharp/heatgreen.h"
#include "sharp/matchpart.h"
#include "sharp/eye.h"
#include "sharp/patch.h"
#include "sharp/submeasure.h"
#include "sharp/fusion.h"

#endif
