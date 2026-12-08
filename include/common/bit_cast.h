// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include <cstring>
#include <type_traits>

#include "scalars_macros.h"

// std::bit_cast is constexpr but not __device__, so CUDA/HIP TUs (compiled
// without --expt-relaxed-constexpr) use the SCALARS_HOST_DEVICE fallback.
#if __has_include(<bit>) && (defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L) && \
    !defined(__CUDACC__) && !defined(__HIPCC__)
#include <bit>
#define SCALARS_HAVE_STD_BIT_CAST 1
#else
#define SCALARS_HAVE_STD_BIT_CAST 0
#endif  // __has_include(<bit>) && (__cplusplus >= 202002L ||
        // (defined(__cpp_lib_bit_cast) && __cpp_lib_bit_cast >= 201806L))

namespace scalars
{

#if SCALARS_HAVE_STD_BIT_CAST
using std::bit_cast;
#else
// Implementations of std::bit_cast() from C++ 20.
//
// This is a less sketchy version of reinterpret_cast.
//
// See https://en.cppreference.com/w/cpp/numeric/bit_cast for more
// information as well as the source of our implementations.
template <class To, class From>
SCALARS_HOST_DEVICE std::enable_if_t<sizeof(To) == sizeof(From) &&
                                         std::is_trivially_copyable_v<From> &&
                                         std::is_trivially_copyable_v<To>,
    To>
// constexpr support needs compiler magic
bit_cast(const From& src) noexcept
{
    static_assert(std::is_trivially_constructible_v<To>,
        "This implementation additionally requires "
        "destination type to be trivially constructible");

    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}
#endif  // SCALARS_HAVE_STD_BIT_CAST
#undef SCALARS_HAVE_STD_BIT_CAST

}  // namespace scalars
