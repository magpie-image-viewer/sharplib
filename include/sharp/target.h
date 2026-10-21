/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: Dynamic Language & Toolchain Targeting System.
 * Detects C++17, C++20, C++23, and C++26 capabilities and provides
 * guarded fallbacks so newer language features can be used on modern
 * compilers while preserving graceful degradation to C++17 baseline.
 */
#pragma once

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>
#else
#include <stddef.h>
#include <stdint.h>
#endif

// Language standard detection
#if defined(__cplusplus)
#if __cplusplus >= 202400L
#define SHARP_DIALECT_CXX26 1
#define SHARP_DIALECT_CXX23 1
#define SHARP_DIALECT_CXX20 1
#define SHARP_DIALECT_CXX17 1
#elif __cplusplus >= 202302L
#define SHARP_DIALECT_CXX23 1
#define SHARP_DIALECT_CXX20 1
#define SHARP_DIALECT_CXX17 1
#elif __cplusplus >= 202002L
#define SHARP_DIALECT_CXX20 1
#define SHARP_DIALECT_CXX17 1
#elif __cplusplus >= 201703L
#define SHARP_DIALECT_CXX17 1
#endif
#endif

// Feature-test macros
#if defined(__has_include)
#if __has_include(<version>)
#include <version>
#endif
#endif

// 1. std::mdspan (C++23)
#if defined(__cpp_lib_mdspan) && __cpp_lib_mdspan >= 202207L
#define SHARP_HAS_MDSPAN 1
#elif defined(SHARP_DIALECT_CXX23) && defined(__has_include)
#if __has_include(<mdspan>)
#define SHARP_HAS_MDSPAN 1
#endif
#endif

// 2. std::span (C++20)
#if defined(__cpp_lib_span) && __cpp_lib_span >= 202002L
#define SHARP_HAS_SPAN 1
#elif defined(SHARP_DIALECT_CXX20) && defined(__has_include)
#if __has_include(<span>)
#define SHARP_HAS_SPAN 1
#endif
#endif

// 3. std::expected (C++23)
#if defined(__cpp_lib_expected) && __cpp_lib_expected >= 202202L
#define SHARP_HAS_EXPECTED 1
#elif defined(SHARP_DIALECT_CXX23) && defined(__has_include)
#if __has_include(<expected>)
#define SHARP_HAS_EXPECTED 1
#endif
#endif

// 4. consteval / constexpr math (C++20 / C++23)
#if defined(__cpp_consteval) && defined(__cpp_constexpr)
#define SHARP_HAS_CONSTEVAL 1
#endif
