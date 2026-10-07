/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the RAW luminance spectrum kernel (see rawfeat_impl.inl). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#define POCKETFFT_NAMESPACE sharp_pocketfft_scalar
#include "rawfeat_impl.inl"
