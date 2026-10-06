/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the Point Runner kernel (see ptrack_ops.h, ptrack_ops_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#include "ptrack_ops_impl.inl"
