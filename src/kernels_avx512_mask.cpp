/* SPDX-License-Identifier: GPL-3.0-or-later */
/* avx512 instantiation of the mask kernel (sharp_measure_mask_*; see kernels_impl.inl). A translation unit
 * of its own, so the normal kernel in kernels_avx512.cpp compiles exactly as it would without the mask API. */
#define SHARP_KERNEL_MASK 1
#include "kernels_avx512.cpp"
