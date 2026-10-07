/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the RAW edge gated cross kernel (see rawcross_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#define POCKETFFT_NAMESPACE sharp_pocketfft_cross_avx512
#include "rawcross_impl.inl"
