/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx2 instantiation of the Point Runner kernel (see ptrack_ops.h, ptrack_ops_impl.inl). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#include "ptrack_ops_impl.inl"
