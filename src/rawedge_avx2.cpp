/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx2 instantiation of the RAW Edge Width row kernels (see rawedge_impl.inl). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#include "rawedge_impl.inl"
