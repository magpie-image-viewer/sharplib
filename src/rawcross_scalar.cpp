/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the RAW edge gated cross kernel (see rawcross_impl.inl). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#define POCKETFFT_NAMESPACE sharp_pocketfft_cross_scalar
#include "rawcross_impl.inl"
