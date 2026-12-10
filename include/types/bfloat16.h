// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Defines the bloat16 type (brain floating-point). This representation uses
// 1 bit for the sign, 8 bits for the exponent and 7 bits for the mantissa.

#include "common/bit_cast.h"
#include "scalars_macros.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iosfwd>
#include <ostream>

// __nv_bfloat16 and the intrinsics built on it below come from NVIDIA's
// cuda_bf16.h and have no AMD/ROCm equivalent, so this branch is CUDA-only;
// the HIP_VERSION>=702 disjunct this file inherited from c10 can only ever
// be true together with SCALARS_USE_HIP and __CUDACC__ both defined, which
// happens only under HIP's (now removed) NVIDIA backend, never on real
// AMD/ROCm hipcc builds (__HIPCC__ without __CUDACC__) -- dropped as dead.
#if defined(__CUDACC__) && !defined(SCALARS_USE_HIP)
#include <cuda_bf16.h>
#endif

#if defined(CL_SYCL_LANGUAGE_VERSION)
#include <CL/sycl.hpp>  // for SYCL 1.2.1
#elif defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>  // for SYCL 2020
#endif

namespace scalars
{

struct alignas(2) bfloat16
{
    uint16_t x;

    // HIP wants __host__ __device__ tag, CUDA does not
#if defined(SCALARS_USE_HIP) && defined(__HIPCC__)
    SCALARS_HOST_DEVICE bfloat16() = default;
#else
    bfloat16() = default;
#endif

    struct from_bits_t
    {
    };
    static constexpr SCALARS_HOST_DEVICE from_bits_t from_bits() { return from_bits_t(); }

    constexpr SCALARS_HOST_DEVICE bfloat16(unsigned short bits, from_bits_t /*unused*/) : x(bits) {}
    /* implicit */ inline SCALARS_HOST_DEVICE bfloat16(float value);
    inline SCALARS_HOST_DEVICE                operator float() const;

#if defined(__CUDACC__) && !defined(SCALARS_USE_HIP)
    inline SCALARS_HOST_DEVICE          bfloat16(const __nv_bfloat16& value);
    explicit inline SCALARS_HOST_DEVICE operator __nv_bfloat16() const;
#endif

#if defined(SYCL_EXT_ONEAPI_BFLOAT16_MATH_FUNCTIONS)
    inline SCALARS_HOST_DEVICE          bfloat16(const sycl::ext::oneapi::bfloat16& value);
    explicit inline SCALARS_HOST_DEVICE operator sycl::ext::oneapi::bfloat16() const;
#endif
};

inline std::ostream& operator<<(std::ostream& out, const bfloat16& value)
{
    out << (float)value;
    return out;
}

namespace detail
{
inline SCALARS_HOST_DEVICE float f32_from_bits(uint16_t src)
{
    float    res = 0;
    uint32_t tmp = src;
    tmp <<= 16u;

#if defined(SCALARS_USE_HIP) && defined(__HIPCC__)
    float* tempRes;

    // We should be using memcpy in order to respect the strict aliasing rule
    // but it fails in the HIP environment.
    tempRes = reinterpret_cast<float*>(&tmp);
    res     = *tempRes;
#else
    std::memcpy(&res, &tmp, sizeof(tmp));
#endif

    return res;
}

inline SCALARS_HOST_DEVICE uint16_t bits_from_f32(float src)
{
    uint32_t res = 0;

#if defined(SCALARS_USE_HIP) && defined(__HIPCC__)
    // We should be using memcpy in order to respect the strict aliasing rule
    // but it fails in the HIP environment.
    uint32_t* tempRes = reinterpret_cast<uint32_t*>(&src);
    res               = *tempRes;
#else
    std::memcpy(&res, &src, sizeof(res));
#endif

    return res >> 16u;
}

inline SCALARS_HOST_DEVICE uint16_t round_to_nearest_even(float src)
{
#if defined(SCALARS_USE_HIP) && defined(__HIPCC__)
    if (src != src)
    {
#elif defined(_MSC_VER)
    if (isnan(src))
    {
#else
    if (std::isnan(src))
    {
#endif
        return UINT16_C(0x7FC0);
    }
    else
    {
        const uint32_t U32           = scalars::bit_cast<uint32_t>(src);
        uint32_t       rounding_bias = ((U32 >> 16u) & 1u) + UINT32_C(0x7FFF);
        return static_cast<uint16_t>((U32 + rounding_bias) >> 16u);
    }
}

}  // namespace detail

//-------- the following is copied from c10/util/bfloat16-inl.h ---------//
SCALARS_CLANG_DIAGNOSTIC_PUSH()
#if SCALARS_CLANG_HAS_WARNING("-Wimplicit-int-float-conversion")
SCALARS_CLANG_DIAGNOSTIC_IGNORE("-Wimplicit-int-float-conversion")
#endif

/// Constructors
inline SCALARS_HOST_DEVICE bfloat16::bfloat16(float value)
    :
#if defined(__CUDACC__) && !defined(SCALARS_USE_HIP) && defined(__CUDA_ARCH__) &&                  \
    __CUDA_ARCH__ >= 800
      x(__bfloat16_as_ushort(__float2bfloat16(value)))
#elif defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_EXT_ONEAPI_BFLOAT16_MATH_FUNCTIONS)
      x(scalars::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(value)))
#else
      // RNE by default
      x(detail::round_to_nearest_even(value))
#endif
{
}

/// Implicit conversions
inline SCALARS_HOST_DEVICE bfloat16::operator float() const
{
#if defined(__CUDACC__) && !defined(SCALARS_USE_HIP)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&x));
#elif defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_EXT_ONEAPI_BFLOAT16_MATH_FUNCTIONS)
    return float(*reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(&x));
#else
    return detail::f32_from_bits(x);
#endif
}

#if defined(__CUDACC__) && !defined(SCALARS_USE_HIP)
inline SCALARS_HOST_DEVICE bfloat16::bfloat16(const __nv_bfloat16& value)
{
    x = *reinterpret_cast<const unsigned short*>(&value);
}
inline SCALARS_HOST_DEVICE bfloat16::operator __nv_bfloat16() const
{
    return *reinterpret_cast<const __nv_bfloat16*>(&x);
}
#endif

#if defined(SYCL_EXT_ONEAPI_BFLOAT16_MATH_FUNCTIONS)
inline SCALARS_HOST_DEVICE bfloat16::bfloat16(const sycl::ext::oneapi::bfloat16& value)
{
    x = *reinterpret_cast<const unsigned short*>(&value);
}
inline SCALARS_HOST_DEVICE bfloat16::operator sycl::ext::oneapi::bfloat16() const
{
    return *reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(&x);
}
#endif

// CUDA intrinsics

#if defined(__CUDACC__) || defined(__HIPCC__)
inline SCALARS_DEVICE bfloat16 __ldg(const bfloat16* ptr)
{
#if !defined(SCALARS_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __ldg(reinterpret_cast<const __nv_bfloat16*>(ptr));
#else
    return *ptr;
#endif
}
#endif

/// Arithmetic

inline SCALARS_HOST_DEVICE bfloat16 operator+(const bfloat16& a, const bfloat16& b)
{
    return static_cast<float>(a) + static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator-(const bfloat16& a, const bfloat16& b)
{
    return static_cast<float>(a) - static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator*(const bfloat16& a, const bfloat16& b)
{
    return static_cast<float>(a) * static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator/(
    const bfloat16& a, const bfloat16& b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return static_cast<float>(a) / static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator-(const bfloat16& a)
{
    return -static_cast<float>(a);
}

inline SCALARS_HOST_DEVICE bfloat16& operator+=(bfloat16& a, const bfloat16& b)
{
    a = a + b;
    return a;
}

inline SCALARS_HOST_DEVICE bfloat16& operator-=(bfloat16& a, const bfloat16& b)
{
    a = a - b;
    return a;
}

inline SCALARS_HOST_DEVICE bfloat16& operator*=(bfloat16& a, const bfloat16& b)
{
    a = a * b;
    return a;
}

inline SCALARS_HOST_DEVICE bfloat16& operator/=(bfloat16& a, const bfloat16& b)
{
    a = a / b;
    return a;
}

inline SCALARS_HOST_DEVICE bfloat16 operator|(const bfloat16& a, const bfloat16& b)
{
    bfloat16 result;
    result.x = a.x | b.x;
    return result;
}

inline SCALARS_HOST_DEVICE bfloat16 operator^(const bfloat16& a, const bfloat16& b)
{
    bfloat16 result;
    result.x = a.x ^ b.x;
    return result;
}

inline SCALARS_HOST_DEVICE bfloat16 operator&(const bfloat16& a, const bfloat16& b)
{
    bfloat16 result;
    result.x = a.x & b.x;
    return result;
}

/// Arithmetic with floats

inline SCALARS_HOST_DEVICE float operator+(bfloat16 a, float b)
{
    return static_cast<float>(a) + b;
}
inline SCALARS_HOST_DEVICE float operator-(bfloat16 a, float b)
{
    return static_cast<float>(a) - b;
}
inline SCALARS_HOST_DEVICE float operator*(bfloat16 a, float b)
{
    return static_cast<float>(a) * b;
}
inline SCALARS_HOST_DEVICE float operator/(bfloat16 a, float b)
{
    return static_cast<float>(a) / b;
}

inline SCALARS_HOST_DEVICE float operator+(float a, bfloat16 b)
{
    return a + static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator-(float a, bfloat16 b)
{
    return a - static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator*(float a, bfloat16 b)
{
    return a * static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator/(float a, bfloat16 b)
{
    return a / static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE float& operator+=(float& a, const bfloat16& b)
{
    return a += static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator-=(float& a, const bfloat16& b)
{
    return a -= static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator*=(float& a, const bfloat16& b)
{
    return a *= static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator/=(float& a, const bfloat16& b)
{
    return a /= static_cast<float>(b);
}

/// Arithmetic with doubles

inline SCALARS_HOST_DEVICE double operator+(bfloat16 a, double b)
{
    return static_cast<double>(a) + b;
}
inline SCALARS_HOST_DEVICE double operator-(bfloat16 a, double b)
{
    return static_cast<double>(a) - b;
}
inline SCALARS_HOST_DEVICE double operator*(bfloat16 a, double b)
{
    return static_cast<double>(a) * b;
}
inline SCALARS_HOST_DEVICE double operator/(bfloat16 a, double b)
{
    return static_cast<double>(a) / b;
}

inline SCALARS_HOST_DEVICE double operator+(double a, bfloat16 b)
{
    return a + static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator-(double a, bfloat16 b)
{
    return a - static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator*(double a, bfloat16 b)
{
    return a * static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator/(double a, bfloat16 b)
{
    return a / static_cast<double>(b);
}

/// Arithmetic with ints

inline SCALARS_HOST_DEVICE bfloat16 operator+(bfloat16 a, int b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a + static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator-(bfloat16 a, int b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a - static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator*(bfloat16 a, int b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a * static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator/(bfloat16 a, int b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a / static_cast<bfloat16>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator+(int a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) + b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator-(int a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) - b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator*(int a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) * b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator/(int a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) / b;
}

//// Arithmetic with int64_t

inline SCALARS_HOST_DEVICE bfloat16 operator+(bfloat16 a, int64_t b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a + static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator-(bfloat16 a, int64_t b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a - static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator*(bfloat16 a, int64_t b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a * static_cast<bfloat16>(b);
}
inline SCALARS_HOST_DEVICE bfloat16 operator/(bfloat16 a, int64_t b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return a / static_cast<bfloat16>(b);
}

inline SCALARS_HOST_DEVICE bfloat16 operator+(int64_t a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) + b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator-(int64_t a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) - b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator*(int64_t a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) * b;
}
inline SCALARS_HOST_DEVICE bfloat16 operator/(int64_t a, bfloat16 b)
{
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-narrowing-conversions)
    return static_cast<bfloat16>(a) / b;
}

// No comparison operators are defined for (bfloat16, bfloat16), for the same
// reason as scalars::half: bfloat16 has an implicit constructor from float
// and an implicit conversion to float, so a custom operator<(bfloat16,
// bfloat16) would make `b < 1.0f` ambiguous between it and the built-in
// float comparison. Every comparison, including std::max/std::min on two
// bfloat16 values, resolves through the implicit conversion to float.

SCALARS_CLANG_DIAGNOSTIC_POP()
}  // namespace scalars

namespace std
{

template <> class numeric_limits<scalars::bfloat16>
{
public:
    static constexpr bool is_signed         = true;
    static constexpr bool is_specialized    = true;
    static constexpr bool is_integer        = false;
    static constexpr bool is_exact          = false;
    static constexpr bool has_infinity      = true;
    static constexpr bool has_quiet_NaN     = true;
    static constexpr bool has_signaling_NaN = true;
    static constexpr auto has_denorm        = numeric_limits<float>::has_denorm;
    static constexpr auto has_denorm_loss   = numeric_limits<float>::has_denorm_loss;
    static constexpr auto round_style       = numeric_limits<float>::round_style;
    static constexpr bool is_iec559         = false;
    static constexpr bool is_bounded        = true;
    static constexpr bool is_modulo         = false;
    static constexpr int  digits            = 8;
    static constexpr int  digits10          = 2;
    static constexpr int  max_digits10      = 4;
    static constexpr int  radix             = 2;
    static constexpr int  min_exponent      = -125;
    static constexpr int  min_exponent10    = -37;
    static constexpr int  max_exponent      = 128;
    static constexpr int  max_exponent10    = 38;
    static constexpr auto traps             = numeric_limits<float>::traps;
    static constexpr auto tinyness_before   = numeric_limits<float>::tinyness_before;

    static constexpr scalars::bfloat16 min()
    {
        return scalars::bfloat16(0x0080, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 lowest()
    {
        return scalars::bfloat16(0xFF7F, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 max()
    {
        return scalars::bfloat16(0x7F7F, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 epsilon()
    {
        return scalars::bfloat16(0x3C00, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 round_error()
    {
        return scalars::bfloat16(0x3F00, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 infinity()
    {
        return scalars::bfloat16(0x7F80, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 quiet_NaN()
    {
        return scalars::bfloat16(0x7FC0, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 signaling_NaN()
    {
        return scalars::bfloat16(0x7FA0, scalars::bfloat16::from_bits());
    }
    static constexpr scalars::bfloat16 denorm_min()
    {
        return scalars::bfloat16(0x0001, scalars::bfloat16::from_bits());
    }
};

}  // namespace std

namespace scalars
{
using bfloat16 = scalars::bfloat16;
}
