/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the RAW denoiser (see denoise_impl.inl). */
#define SHARP_ISA_LEVEL 0
#define SHARP_ISA_NS isa_scalar
#define POCKETFFT_NAMESPACE sharp_pocketfft_dn_scalar
#include "denoise_impl.inl"
