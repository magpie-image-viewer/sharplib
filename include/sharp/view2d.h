/* SPDX-License-Identifier: GPL-3.0-or-later */
/* sharp: 2D Strided Array View.
 * Implements a lightweight non-owning view for 2D plane data.
 * Uses std::mdspan with std::layout_stride when compiled in C++23 mode,
 * and falls back gracefully to a zero-overhead struct in C++17 mode.
 */
#pragma once

#include "sharp/target.h"

#ifdef __cplusplus
#include <cstddef>
#include <cstdint>

#if defined(SHARP_HAS_MDSPAN)
#include <mdspan>

namespace sharp {

template <typename T> class View2D {
  public:
    using extents_type = std::dextents<size_t, 2>;
    using mapping_type = std::layout_stride::mapping<extents_type>;
    using mdspan_type = std::mdspan<T, extents_type, std::layout_stride>;

    View2D(T *data, size_t rows, size_t cols, size_t row_stride)
        : span_(data, mapping_type(extents_type(rows, cols), std::array<size_t, 2>{row_stride, 1}))
    {}

    constexpr T &operator()(size_t i, size_t j) const noexcept { return span_[i, j]; }
    constexpr size_t rows() const noexcept { return span_.extent(0); }
    constexpr size_t cols() const noexcept { return span_.extent(1); }
    constexpr T *data() const noexcept { return span_.data_handle(); }

  private:
    mdspan_type span_;
};

} // namespace sharp

#else

namespace sharp {

template <typename T> class View2D {
  public:
    View2D(T *data, size_t rows, size_t cols, size_t row_stride)
        : data_(data), rows_(rows), cols_(cols), stride_(row_stride)
    {}

    constexpr T &operator()(size_t i, size_t j) const noexcept { return data_[(ptrdiff_t)i * stride_ + j]; }
    constexpr size_t rows() const noexcept { return rows_; }
    constexpr size_t cols() const noexcept { return cols_; }
    constexpr T *data() const noexcept { return data_; }

  private:
    T *data_;
    size_t rows_;
    size_t cols_;
    size_t stride_;
};

} // namespace sharp

#endif
#endif /* __cplusplus */
