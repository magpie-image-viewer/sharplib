/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the RAW Edge Width row kernels (see rawedge_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#include "rawedge_impl.inl"
