/* SPDX-License-Identifier: GPL-3.0-or-later */
/* WebAssembly SIMD128 instantiation of the mask debug kernel (sharp_measure_mask_debug_*; see kernels_impl.inl). */
#define SHARP_KERNEL_MASK 1
#define SHARP_KERNEL_DEBUG 1
#include "kernels_wasm128.cpp"
