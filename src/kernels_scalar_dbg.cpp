/* SPDX-License-Identifier: GPL-3.0-or-later */
/* scalar instantiation of the debug kernel (sharp_measure_debug_*; see kernels_impl.inl). A translation
 * unit of its own, so the normal kernel in kernels_scalar.cpp compiles (and inlines) exactly as it would
 * without the debug API. */
#define SHARP_KERNEL_DEBUG 1
#include "kernels_scalar.cpp"
