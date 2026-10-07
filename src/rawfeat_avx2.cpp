/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx2 instantiation of the RAW luminance spectrum kernel (see rawfeat_impl.inl). */
#define SHARP_ISA_LEVEL 1
#define SHARP_ISA_NS isa_avx2
#define POCKETFFT_NAMESPACE sharp_pocketfft_avx2
#include "rawfeat_impl.inl"
