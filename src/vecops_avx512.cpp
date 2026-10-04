/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the image-map vector kernels (see vecops.h, vecops_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#include "vecops_impl.inl"
