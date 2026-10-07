/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the RAW luminance spectrum kernel (see rawfeat_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#define POCKETFFT_NAMESPACE sharp_pocketfft_avx512
#include "rawfeat_impl.inl"
