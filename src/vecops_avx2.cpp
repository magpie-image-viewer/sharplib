/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx2 instantiation of the image-map vector kernels (see vecops.h, vecops_impl.inl). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#include "vecops_impl.inl"
