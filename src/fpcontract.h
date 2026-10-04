/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Floating-point contraction off for the unit that includes this header first: no a * b + c fused into one
 * FMA, so every path rounds every product and the results stay those of the scalar code and numpy.
 * GCC and Clang get -ffp-contract=off from CMakeLists.txt (GCC has no pragma for it); the pragmas cover
 * MSVC (Visual Studio 2019 and older could contract under /fp:precise with /arch:AVX2) and Clang without
 * that option. tests/check_isa_symbols.py checks the built library for FMA instructions. */
#pragma once
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#elif defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
