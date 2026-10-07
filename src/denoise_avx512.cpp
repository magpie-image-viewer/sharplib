/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the RAW denoiser (see denoise_impl.inl). */
#define SHARP_ISA_LEVEL 2
#define SHARP_ISA_NS isa_avx512
#define POCKETFFT_NAMESPACE sharp_pocketfft_dn_avx512
#include "denoise_impl.inl"
