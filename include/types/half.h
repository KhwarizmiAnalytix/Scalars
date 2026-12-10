// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// SPDX-License-Identifier: BSD-3-Clause AND MIT

#pragma once

/// Defines the half type (half-precision floating-point) including conversions
/// to standard C types and basic arithmetic operations. Note that arithmetic
/// operations are implemented by converting to floating point and
/// performing the operation in float32, instead of using CUDA half intrinsics.
/// Most uses of this type are memory bound, including element-wise kernels,
/// and the half intrinsics aren't efficient on all GPUs. If you are writing a
/// compute bound kernel, you can use the CUDA half intrinsics directly on the
/// half type from device code.

#include "common/bit_cast.h"
#include "common/floating_point_utils.h"
#include "scalars_macros.h"

#if defined(__cplusplus)
#include <cmath>
#elif !defined(__OPENCL_VERSION__)
#include <math.h>
#endif

#include <cstdint>
#include <cstring>
#include <ostream>
#include <type_traits>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#endif

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#endif

#if defined(CL_SYCL_LANGUAGE_VERSION)
#include <CL/sycl.hpp>  // for SYCL 1.2.1
#elif defined(SYCL_LANGUAGE_VERSION)
#include <sycl/sycl.hpp>  // for SYCL 2020
#endif

#if (defined(SCALARS_CPU_CAPABILITY_AVX2) || defined(SCALARS_CPU_CAPABILITY_AVX512)) &&            \
    !defined(__APPLE__)
#include "common/vec_half.h"
#endif

#if (defined(__aarch64__) || defined(__x86_64__) || defined(_M_X64) || defined(__i386) ||          \
     defined(_M_IX86)) &&                                                                          \
    !defined(__CUDACC__) && !defined(__HIPCC__)
#include "common/intrinsics.h"
#endif

// F16C gives hardware half<->float conversion (VCVTPH2PS/VCVTPS2PH) instead of
// the portable bit-twiddling fallback below. __F16C__ is predefined by
// GCC/Clang whenever -mf16c is active, and cmake/utils.cmake passes
// /D__F16C__ to MSVC under the same condition, so this mirrors the compiler's
// own ISA selection rather than guessing it. Excluded whenever
// common/intrinsics.h above was not included (CUDA/HIP TUs), since the x86
// intrinsic headers that declare _cvtsh_ss/_cvtss_sh are not pulled in there.
#if defined(__F16C__) &&                                                                           \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)) &&           \
    !defined(__CUDACC__) && !defined(__HIPCC__)
#define SCALARS_X86_F16 1
#endif

namespace scalars
{

struct alignas(2) half
{
    unsigned short x;

    struct from_bits_t
    {
    };
    SCALARS_HOST_DEVICE static constexpr from_bits_t from_bits() { return from_bits_t(); }

    // HIP wants __host__ __device__ tag, CUDA does not
#if defined(SCALARS_USE_HIP)
    SCALARS_HOST_DEVICE half() = default;
#else
    half() = default;
#endif

    constexpr SCALARS_HOST_DEVICE half(unsigned short bits, from_bits_t /*unused*/) : x(bits) {}
#if defined(__aarch64__) && !defined(__CUDACC__) && !defined(__HIPCC__)
    inline half(float16_t value);
    inline operator float16_t() const;
#else
    inline SCALARS_HOST_DEVICE half(float value);
    inline SCALARS_HOST_DEVICE operator float() const;
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
    inline SCALARS_HOST_DEVICE half(const __half& value);
    inline SCALARS_HOST_DEVICE operator __half() const;
#endif
#ifdef SYCL_LANGUAGE_VERSION
    inline SCALARS_HOST_DEVICE half(const sycl::half& value);
    inline SCALARS_HOST_DEVICE operator sycl::half() const;
#endif
};

inline std::ostream& operator<<(std::ostream& out, const half& value)
{
    out << (float)value;
    return out;
}

namespace detail
{
/*
 * Convert a 16-bit floating-point number in IEEE half-precision format, in bit
 * representation, to a 32-bit floating-point number in IEEE single-precision
 * format.
 *
 * @note The implementation relies on IEEE-like (no assumption about rounding
 * mode and no operations on denormals) floating-point operations and bitcasts
 * between integer and floating-point variables.
 */
SCALARS_HOST_DEVICE inline float fp16_ieee_to_fp32_value(uint16_t h)
{
#ifdef SCALARS_X86_F16
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC has no scalar _cvtsh_ss; use the packed F16C form on lane 0.
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return _cvtsh_ss(h);
#endif
#else
    /*
     * Extend the half-precision floating-point number to 32 bits and shift to the
     * upper part of the 32-bit word:
     *      +---+-----+------------+-------------------+
     *      | S |EEEEE|MM MMMM MMMM|0000 0000 0000 0000|
     *      +---+-----+------------+-------------------+
     * Bits  31  26-30    16-25            0-15
     *
     * S - sign bit, E - bits of the biased exponent, M - bits of the mantissa, 0
     * - zero bits.
     */
    const uint32_t w = (uint32_t)h << 16u;
    /*
     * Extract the sign of the input number into the high bit of the 32-bit word:
     *
     *      +---+----------------------------------+
     *      | S |0000000 00000000 00000000 00000000|
     *      +---+----------------------------------+
     * Bits  31                 0-31
     */
    const uint32_t sign = w & UINT32_C(0x80000000);
    /*
     * Extract mantissa and biased exponent of the input number into the high bits
     * of the 32-bit word:
     *
     *      +-----+------------+---------------------+
     *      |EEEEE|MM MMMM MMMM|0 0000 0000 0000 0000|
     *      +-----+------------+---------------------+
     * Bits  27-31    17-26            0-16
     */
    const uint32_t two_w = w + w;

    /*
     * Shift mantissa and exponent into bits 23-28 and bits 13-22 so they become
     * mantissa and exponent of a single-precision floating-point number:
     *
     *       S|Exponent |          Mantissa
     *      +-+---+-----+------------+----------------+
     *      |0|000|EEEEE|MM MMMM MMMM|0 0000 0000 0000|
     *      +-+---+-----+------------+----------------+
     * Bits   | 23-31   |           0-22
     *
     * Next, there are some adjustments to the exponent:
     * - The exponent needs to be corrected by the difference in exponent bias
     * between single-precision and half-precision formats (0x7F - 0xF = 0x70)
     * - Inf and NaN values in the inputs should become Inf and NaN values after
     * conversion to the single-precision number. Therefore, if the biased
     * exponent of the half-precision input was 0x1F (max possible value), the
     * biased exponent of the single-precision output must be 0xFF (max possible
     * value). We do this correction in two steps:
     *   - First, we adjust the exponent by (0xFF - 0x1F) = 0xE0 (see exp_offset
     * below) rather than by 0x70 suggested by the difference in the exponent bias
     * (see above).
     *   - Then we multiply the single-precision result of exponent adjustment by
     * 2**(-112) to reverse the effect of exponent adjustment by 0xE0 less the
     * necessary exponent adjustment by 0x70 due to difference in exponent bias.
     *     The floating-point multiplication hardware would ensure than Inf and
     * NaN would retain their value on at least partially IEEE754-compliant
     * implementations.
     *
     * Note that the above operations do not handle denormal inputs (where biased
     * exponent == 0). However, they also do not operate on denormal inputs, and
     * do not produce denormal results.
     */
    constexpr uint32_t exp_offset = UINT32_C(0xE0) << 23u;
    // const float exp_scale = 0x1.0p-112f;
    constexpr uint32_t scale_bits    = (uint32_t)15 << 23u;
    float              exp_scale_val = 0;
#if defined(_MSC_VER) && defined(__clang__)
    __builtin_memcpy(&exp_scale_val, &scale_bits, sizeof(exp_scale_val));
#else
    std::memcpy(&exp_scale_val, &scale_bits, sizeof(exp_scale_val));
#endif

    const float exp_scale        = exp_scale_val;
    const float normalized_value = fp32_from_bits((two_w >> 4u) + exp_offset) * exp_scale;

    /*
     * Convert denormalized half-precision inputs into single-precision results
     * (always normalized). Zero inputs are also handled here.
     *
     * In a denormalized number the biased exponent is zero, and mantissa has
     * on-zero bits. First, we shift mantissa into bits 0-9 of the 32-bit word.
     *
     *                  zeros           |  mantissa
     *      +---------------------------+------------+
     *      |0000 0000 0000 0000 0000 00|MM MMMM MMMM|
     *      +---------------------------+------------+
     * Bits             10-31                0-9
     *
     * Now, remember that denormalized half-precision numbers are represented as:
     *    FP16 = mantissa * 2**(-24).
     * The trick is to construct a normalized single-precision number with the
     * same mantissa and thehalf-precision input and with an exponent which would
     * scale the corresponding mantissa bits to 2**(-24). A normalized
     * single-precision floating-point number is represented as: FP32 = (1 +
     * mantissa * 2**(-23)) * 2**(exponent - 127) Therefore, when the biased
     * exponent is 126, a unit change in the mantissa of the input denormalized
     * half-precision number causes a change of the constructed single-precision
     * number by 2**(-24), i.e. the same amount.
     *
     * The last step is to adjust the bias of the constructed single-precision
     * number. When the input half-precision number is zero, the constructed
     * single-precision number has the value of FP32 = 1 * 2**(126 - 127) =
     * 2**(-1) = 0.5 Therefore, we need to subtract 0.5 from the constructed
     * single-precision number to get the numerical equivalent of the input
     * half-precision number.
     */
    constexpr uint32_t magic_mask  = UINT32_C(126) << 23u;
    constexpr float    magic_bias  = 0.5f;
    const float denormalized_value = fp32_from_bits((two_w >> 17u) | magic_mask) - magic_bias;

    /*
     * - Choose either results of conversion of input as a normalized number, or
     * as a denormalized number, depending on the input exponent. The variable
     * two_w contains input exponent in bits 27-31, therefore if it's smaller than
     * 2**27, the input is either a denormal number, or zero.
     * - Combine the result of conversion of exponent and mantissa with the sign
     * of the input number.
     */
    constexpr uint32_t denormalized_cutoff = UINT32_C(1) << 27u;
    const uint32_t result = sign | (two_w < denormalized_cutoff ? fp32_to_bits(denormalized_value)
                                                                : fp32_to_bits(normalized_value));
    return fp32_from_bits(result);
#endif  // SCALARS_X86_F16
}

/*
 * Convert a 32-bit floating-point number in IEEE single-precision format to a
 * 16-bit floating-point number in IEEE half-precision format, in bit
 * representation.
 *
 * @note The implementation relies on IEEE-like (no assumption about rounding
 * mode and no operations on denormals) floating-point operations and bitcasts
 * between integer and floating-point variables.
 */
inline uint16_t fp16_ieee_from_fp32_value(float f)
{
#ifdef SCALARS_X86_F16
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC has no scalar _cvtss_sh; use the packed F16C form on lane 0.
    return static_cast<uint16_t>(
        _mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
#else
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT);
#endif
#else
    // const float scale_to_inf = 0x1.0p+112f;
    // const float scale_to_zero = 0x1.0p-110f;
    constexpr uint32_t scale_to_inf_bits  = (uint32_t)239 << 23u;
    constexpr uint32_t scale_to_zero_bits = (uint32_t)17 << 23u;
    float              scale_to_inf_val = 0, scale_to_zero_val = 0;
    std::memcpy(&scale_to_inf_val, &scale_to_inf_bits, sizeof(scale_to_inf_val));
    std::memcpy(&scale_to_zero_val, &scale_to_zero_bits, sizeof(scale_to_zero_val));
    const float scale_to_inf  = scale_to_inf_val;
    const float scale_to_zero = scale_to_zero_val;

#if defined(_MSC_VER) && _MSC_VER == 1916
    float base = ((signbit(f) != 0 ? -f : f) * scale_to_inf) * scale_to_zero;
#else
    float base = (fabsf(f) * scale_to_inf) * scale_to_zero;
#endif

    const uint32_t w      = fp32_to_bits(f);
    const uint32_t shl1_w = w + w;
    const uint32_t sign   = w & UINT32_C(0x80000000);
    uint32_t       bias   = shl1_w & UINT32_C(0xFF000000);
    if (bias < UINT32_C(0x71000000))
    {
        bias = UINT32_C(0x71000000);
    }

    base                         = fp32_from_bits((bias >> 1u) + UINT32_C(0x07800000)) + base;
    const uint32_t bits          = fp32_to_bits(base);
    const uint32_t exp_bits      = (bits >> 13u) & UINT32_C(0x00007C00);
    const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
    const uint32_t nonsign       = exp_bits + mantissa_bits;
    return static_cast<uint16_t>(
        (sign >> 16u) | (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
#endif  // SCALARS_X86_F16
}

/*
 * Convert a 16-bit floating-point number in IEEE half-precision format, in bit
 * representation, to a 32-bit floating-point number in IEEE single-precision
 * format, in bit representation.
 *
 * @note The implementation doesn't use any floating-point operations.
 */
inline uint32_t fp16_ieee_to_fp32_bits(uint16_t h)
{
    /*
     * Extend the half-precision floating-point number to 32 bits and shift to the
     * upper part of the 32-bit word:
     *      +---+-----+------------+-------------------+
     *      | S |EEEEE|MM MMMM MMMM|0000 0000 0000 0000|
     *      +---+-----+------------+-------------------+
     * Bits  31  26-30    16-25            0-15
     *
     * S - sign bit, E - bits of the biased exponent, M - bits of the mantissa, 0
     * - zero bits.
     */
    const uint32_t w = (uint32_t)h << 16u;
    /*
     * Extract the sign of the input number into the high bit of the 32-bit word:
     *
     *      +---+----------------------------------+
     *      | S |0000000 00000000 00000000 00000000|
     *      +---+----------------------------------+
     * Bits  31                 0-31
     */
    const uint32_t sign = w & UINT32_C(0x80000000);
    /*
     * Extract mantissa and biased exponent of the input number into the bits 0-30
     * of the 32-bit word:
     *
     *      +---+-----+------------+-------------------+
     *      | 0 |EEEEE|MM MMMM MMMM|0000 0000 0000 0000|
     *      +---+-----+------------+-------------------+
     * Bits  30  27-31     17-26            0-16
     */
    const uint32_t nonsign = w & UINT32_C(0x7FFFFFFF);
    /*
     * Renorm shift is the number of bits to shift mantissa left to make the
     * half-precision number normalized. If the initial number is normalized, some
     * of its high 6 bits (sign == 0 and 5-bit exponent) equals one. In this case
     * renorm_shift == 0. If the number is denormalize, renorm_shift > 0. Note
     * that if we shift denormalized nonsign by renorm_shift, the unit bit of
     * mantissa will shift into exponent, turning the biased exponent into 1, and
     * making mantissa normalized (i.e. without leading 1).
     */
#ifdef _MSC_VER
    unsigned long nonsign_bsr = 0;
    // BitScanReverse is undefined for 0. A zero input renorms by 32 bits.
    uint32_t renorm_shift = 32;
    if (_BitScanReverse(&nonsign_bsr, (unsigned long)nonsign))
    {
        renorm_shift = (uint32_t)nonsign_bsr ^ 31;
    }
#else
    // __builtin_clz(0) is undefined and UBSan rejects it. Zero renorms by 32.
    uint32_t renorm_shift = nonsign == 0 ? 32u : static_cast<uint32_t>(__builtin_clz(nonsign));
#endif
    renorm_shift = renorm_shift > 5 ? renorm_shift - 5 : 0;
    /*
     * Iff half-precision number has exponent of 15, the addition overflows
     * it into bit 31, and negating that bit sets every bit, of which the
     * exponent field is kept. Thus inf_nan_mask == 0x7F800000 if the
     * half-precision number had exponent of 15 (i.e. was NaN or infinity)
     * 0x00000000 otherwise
     */
    const uint32_t inf_nan_mask =
        (0u - ((nonsign + UINT32_C(0x04000000)) >> 31u)) & UINT32_C(0x7F800000);
    /*
     * Iff nonsign is 0, it overflows into 0xFFFFFFFF, turning bit 31
     * into 1. Otherwise, bit 31 remains 0. Negating bit 31 broadcasts it
     * into all bits of the zero_mask. Thus zero_mask ==
     * 0xFFFFFFFF if the half-precision number was zero (+0.0h or -0.0h)
     * 0x00000000 otherwise
     */
    const uint32_t zero_mask = 0u - ((nonsign - 1u) >> 31u);
    /*
     * 1. Shift nonsign left by renorm_shift to normalize it (if the input
     * was denormal)
     * 2. Shift nonsign right by 3 so the exponent (5 bits originally)
     * becomes an 8-bit field and 10-bit mantissa shifts into the 10 high
     * bits of the 23-bit mantissa of IEEE single-precision number.
     * 3. Add 0x70 to the exponent (starting at bit 23) to compensate the
     * different in exponent bias (0x7F for single-precision number less 0xF
     * for half-precision number).
     * 4. Subtract renorm_shift from the exponent (starting at bit 23) to
     * account for renormalization. As renorm_shift is less than 0x70, this
     * can be combined with step 3.
     * 5. Binary OR with inf_nan_mask to turn the exponent into 0xFF if the
     * input was NaN or infinity.
     * 6. Binary ANDNOT with zero_mask to turn the mantissa and exponent
     * into zero if the input was zero.
     * 7. Combine with the sign of the input number.
     */
    return sign |
           ((((nonsign << renorm_shift >> 3u) + ((0x70u - renorm_shift) << 23u)) | inf_nan_mask) &
               ~zero_mask);
}

#ifdef SCALARS_X86_F16
#undef SCALARS_X86_F16
#endif  // SCALARS_X86_F16

#if defined(__aarch64__) && !defined(__CUDACC__) && !defined(__HIPCC__)
inline float16_t fp16_from_bits(uint16_t h)
{
    return scalars::bit_cast<float16_t>(h);
}

inline uint16_t fp16_to_bits(float16_t f)
{
    return scalars::bit_cast<uint16_t>(f);
}

// According to https://godbolt.org/z/frExdbsWG it would translate to single
// fcvt s0, h0
inline float native_fp16_to_fp32_value(uint16_t h)
{
    return static_cast<float>(fp16_from_bits(h));
}

inline uint16_t native_fp16_from_fp32_value(float f)
{
    return fp16_to_bits(static_cast<float16_t>(f));
}
#endif

}  // namespace detail

//---------- below is copied from c10/util/half-inl.h ----------------//
SCALARS_CLANG_DIAGNOSTIC_PUSH()
#if SCALARS_CLANG_HAS_WARNING("-Wimplicit-int-float-conversion")
SCALARS_CLANG_DIAGNOSTIC_IGNORE("-Wimplicit-int-float-conversion")
#endif

#if defined(__aarch64__) && !defined(__CUDACC__) && !defined(__HIPCC__)
/// Constructors
inline half::half(float16_t value) : x(detail::fp16_to_bits(value)) {}
inline half::operator float16_t() const
{
    return detail::fp16_from_bits(x);
}
#else

inline SCALARS_HOST_DEVICE half::half(float value)
    :
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      x(__half_as_short(__float2half(value)))
#elif defined(__SYCL_DEVICE_ONLY__)
      x(scalars::bit_cast<uint16_t>(sycl::half(value)))
#elif (defined(SCALARS_CPU_CAPABILITY_AVX2) || defined(SCALARS_CPU_CAPABILITY_AVX512)) &&          \
    !defined(__APPLE__)
      x(scalars::vec::float2half_scalar(value))
#else
      x(detail::fp16_ieee_from_fp32_value(value))
#endif
{
}

/// Implicit conversions

inline SCALARS_HOST_DEVICE half::operator float() const
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&x));
#elif defined(__SYCL_DEVICE_ONLY__)
    return float(scalars::bit_cast<sycl::half>(x));
#elif (defined(SCALARS_CPU_CAPABILITY_AVX2) || defined(SCALARS_CPU_CAPABILITY_AVX512)) &&          \
    !defined(__APPLE__)
    return scalars::vec::half2float_scalar(x);
#else
    return detail::fp16_ieee_to_fp32_value(x);
#endif
}

#endif /* !defined(__aarch64__) || defined(__CUDACC__)                                             \
        */

#if defined(__CUDACC__) || defined(__HIPCC__)
inline SCALARS_HOST_DEVICE half::half(const __half& value)
{
    x = *reinterpret_cast<const unsigned short*>(&value);
}
inline SCALARS_HOST_DEVICE half::operator __half() const
{
    return *reinterpret_cast<const __half*>(&x);
}
#endif

#ifdef SYCL_LANGUAGE_VERSION
inline SCALARS_HOST_DEVICE half::half(const sycl::half& value)
{
    x = *reinterpret_cast<const unsigned short*>(&value);
}
inline SCALARS_HOST_DEVICE half::operator sycl::half() const
{
    return *reinterpret_cast<const sycl::half*>(&x);
}
#endif

// CUDA intrinsics

#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 350)) || (defined(__clang__) && defined(__CUDA__))
inline __device__ half __ldg(const half* ptr)
{
    return __ldg(reinterpret_cast<const __half*>(ptr));
}
#endif

/// Arithmetic

inline SCALARS_HOST_DEVICE half operator+(const half& a, const half& b)
{
    return static_cast<float>(a) + static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE half operator-(const half& a, const half& b)
{
    return static_cast<float>(a) - static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE half operator*(const half& a, const half& b)
{
    return static_cast<float>(a) * static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE half operator/(
    const half& a, const half& b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return static_cast<float>(a) / static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE half operator-(const half& a)
{
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530) || defined(__HIP_DEVICE_COMPILE__)
    return __hneg(static_cast<__half>(a));
#elif defined(__SYCL_DEVICE_ONLY__)
    return -scalars::bit_cast<sycl::half>(a);
#else
    return -static_cast<float>(a);
#endif
}

inline SCALARS_HOST_DEVICE half& operator+=(half& a, const half& b)
{
    a = a + b;
    return a;
}

inline SCALARS_HOST_DEVICE half& operator-=(half& a, const half& b)
{
    a = a - b;
    return a;
}

inline SCALARS_HOST_DEVICE half& operator*=(half& a, const half& b)
{
    a = a * b;
    return a;
}

inline SCALARS_HOST_DEVICE half& operator/=(half& a, const half& b)
{
    a = a / b;
    return a;
}

/// Arithmetic with floats

inline SCALARS_HOST_DEVICE float operator+(half a, float b)
{
    return static_cast<float>(a) + b;
}
inline SCALARS_HOST_DEVICE float operator-(half a, float b)
{
    return static_cast<float>(a) - b;
}
inline SCALARS_HOST_DEVICE float operator*(half a, float b)
{
    return static_cast<float>(a) * b;
}
inline SCALARS_HOST_DEVICE float operator/(
    half a, float b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return static_cast<float>(a) / b;
}

inline SCALARS_HOST_DEVICE float operator+(float a, half b)
{
    return a + static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator-(float a, half b)
{
    return a - static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator*(float a, half b)
{
    return a * static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float operator/(
    float a, half b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return a / static_cast<float>(b);
}

inline SCALARS_HOST_DEVICE float& operator+=(float& a, const half& b)
{
    return a += static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator-=(float& a, const half& b)
{
    return a -= static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator*=(float& a, const half& b)
{
    return a *= static_cast<float>(b);
}
inline SCALARS_HOST_DEVICE float& operator/=(float& a, const half& b)
{
    return a /= static_cast<float>(b);
}

/// Arithmetic with doubles

inline SCALARS_HOST_DEVICE double operator+(half a, double b)
{
    return static_cast<double>(a) + b;
}
inline SCALARS_HOST_DEVICE double operator-(half a, double b)
{
    return static_cast<double>(a) - b;
}
inline SCALARS_HOST_DEVICE double operator*(half a, double b)
{
    return static_cast<double>(a) * b;
}
inline SCALARS_HOST_DEVICE double operator/(
    half a, double b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return static_cast<double>(a) / b;
}

inline SCALARS_HOST_DEVICE double operator+(double a, half b)
{
    return a + static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator-(double a, half b)
{
    return a - static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator*(double a, half b)
{
    return a * static_cast<double>(b);
}
inline SCALARS_HOST_DEVICE double operator/(
    double a, half b) SCALARS_UBSAN_IGNORE_FLOAT_DIVIDE_BY_ZERO
{
    return a / static_cast<double>(b);
}

/// Arithmetic with ints

inline SCALARS_HOST_DEVICE half operator+(half a, int b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a + static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator-(half a, int b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a - static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator*(half a, int b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a * static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator/(half a, int b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a / static_cast<half>(b);
}

inline SCALARS_HOST_DEVICE half operator+(int a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) + b;
}
inline SCALARS_HOST_DEVICE half operator-(int a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) - b;
}
inline SCALARS_HOST_DEVICE half operator*(int a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) * b;
}
inline SCALARS_HOST_DEVICE half operator/(int a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) / b;
}

//// Arithmetic with int64_t

inline SCALARS_HOST_DEVICE half operator+(half a, int64_t b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a + static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator-(half a, int64_t b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a - static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator*(half a, int64_t b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a * static_cast<half>(b);
}
inline SCALARS_HOST_DEVICE half operator/(half a, int64_t b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return a / static_cast<half>(b);
}

inline SCALARS_HOST_DEVICE half operator+(int64_t a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) + b;
}
inline SCALARS_HOST_DEVICE half operator-(int64_t a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) - b;
}
inline SCALARS_HOST_DEVICE half operator*(int64_t a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) * b;
}
inline SCALARS_HOST_DEVICE half operator/(int64_t a, half b)
{
    // NOLINTNEXTLINE(cppcoreguidelines-narrowing-conversions,bugprone-narrowing-conversions)
    return static_cast<half>(a) / b;
}

/// Comparisons
//
// Non-template (half, half) overloads would make `h == 1.0f` ambiguous: the
// overload needs 1.0f -> half, the built-in float comparison needs h -> float.
// Relying on the implicit conversion alone is also ambiguous under CUDA/HIP,
// where half converts to both float and __half and cuda_fp16.h declares global
// operator<(const __half&, const __half&) etc. These templates match both
// operands exactly, so they beat both alternatives. Operands are compared in
// the usual arithmetic common type, with half treated as float, so results
// match what the built-in comparison through float gives (h < 1 compares in
// float, h < 1.0 in double).
namespace detail
{
template <class T>
using half_compare_operand_t = std::conditional_t<std::is_same_v<T, half>, float, T>;

template <class A, class B>
inline constexpr bool is_half_comparison_v = (std::is_same_v<A, half> || std::is_same_v<B, half>) &&
                                             (std::is_same_v<A, half> || std::is_arithmetic_v<A>) &&
                                             (std::is_same_v<B, half> || std::is_arithmetic_v<B>);

template <class A, class B>
using half_compare_t = std::common_type_t<half_compare_operand_t<A>, half_compare_operand_t<B>>;

template <class R, class T> SCALARS_HOST_DEVICE inline R half_compare_cast(const T& value)
{
    if constexpr (std::is_same_v<T, half>)
    {
        return static_cast<R>(static_cast<float>(value));
    }
    else
    {
        return static_cast<R>(value);
    }
}
}  // namespace detail

#define SCALARS_HALF_COMPARISON(op)                                                                \
    template <class A, class B, std::enable_if_t<detail::is_half_comparison_v<A, B>, int> = 0>     \
    SCALARS_HOST_DEVICE inline bool operator op(const A& a, const B& b)                            \
    {                                                                                              \
        using common_t = detail::half_compare_t<A, B>;                                             \
        return detail::half_compare_cast<common_t>(a) op detail::half_compare_cast<common_t>(b);   \
    }

SCALARS_HALF_COMPARISON(==)
SCALARS_HALF_COMPARISON(!=)
SCALARS_HALF_COMPARISON(<)
SCALARS_HALF_COMPARISON(<=)
SCALARS_HALF_COMPARISON(>)
SCALARS_HALF_COMPARISON(>=)

#undef SCALARS_HALF_COMPARISON

SCALARS_CLANG_DIAGNOSTIC_POP()

}  // namespace scalars

namespace std
{

template <> class numeric_limits<scalars::half>
{
public:
    static constexpr bool          is_specialized    = true;
    static constexpr bool          is_signed         = true;
    static constexpr bool          is_integer        = false;
    static constexpr bool          is_exact          = false;
    static constexpr bool          has_infinity      = true;
    static constexpr bool          has_quiet_NaN     = true;
    static constexpr bool          has_signaling_NaN = true;
    static constexpr auto          has_denorm        = numeric_limits<float>::has_denorm;
    static constexpr auto          has_denorm_loss   = numeric_limits<float>::has_denorm_loss;
    static constexpr auto          round_style       = numeric_limits<float>::round_style;
    static constexpr bool          is_iec559         = true;
    static constexpr bool          is_bounded        = true;
    static constexpr bool          is_modulo         = false;
    static constexpr int           digits            = 11;
    static constexpr int           digits10          = 3;
    static constexpr int           max_digits10      = 5;
    static constexpr int           radix             = 2;
    static constexpr int           min_exponent      = -13;
    static constexpr int           min_exponent10    = -4;
    static constexpr int           max_exponent      = 16;
    static constexpr int           max_exponent10    = 4;
    static constexpr auto          traps             = numeric_limits<float>::traps;
    static constexpr auto          tinyness_before   = numeric_limits<float>::tinyness_before;
    static constexpr scalars::half min()
    {
        return scalars::half(0x0400, scalars::half::from_bits());
    }
    static constexpr scalars::half lowest()
    {
        return scalars::half(0xFBFF, scalars::half::from_bits());
    }
    static constexpr scalars::half max()
    {
        return scalars::half(0x7BFF, scalars::half::from_bits());
    }
    static constexpr scalars::half epsilon()
    {
        return scalars::half(0x1400, scalars::half::from_bits());
    }
    static constexpr scalars::half round_error()
    {
        return scalars::half(0x3800, scalars::half::from_bits());
    }
    static constexpr scalars::half infinity()
    {
        return scalars::half(0x7C00, scalars::half::from_bits());
    }
    static constexpr scalars::half quiet_NaN()
    {
        return scalars::half(0x7E00, scalars::half::from_bits());
    }
    static constexpr scalars::half signaling_NaN()
    {
        return scalars::half(0x7D00, scalars::half::from_bits());
    }
    static constexpr scalars::half denorm_min()
    {
        return scalars::half(0x0001, scalars::half::from_bits());
    }
};

}  // namespace std
