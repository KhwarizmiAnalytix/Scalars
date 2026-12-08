// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

// GPU scalar backend for double — shared by CUDA (nvcc) and HIP (hipcc).
// See backend/gpu/float/simd.h for design notes.
//
// The two runtimes expose identical unsuffixed double math (::fma, ::pow,
// ::erfc, ::erfinv, ...) in the global namespace, so a single implementation
// serves both; only the runtime header include differs.

#include <cmath>
#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#elif defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#include "scalars_macros.h"

namespace scalars
{

// Primary template forward declaration required before the explicit specialization.
template <typename T> struct simd;

template <> struct simd<double>
{
    using simd_t  = double;
    using mask_t  = uint64_t;
    using value_t = double;
    using int_t   = uint64_t;

    static constexpr int size = 1;

    SCALARS_SIMD_RETURN_TYPE prefetch(const value_t*) {}

    // -------------------------------------------------------------------------
    // Load / store / set
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD simd_t load(const value_t* addr) { return *addr; }
    SCALARS_SIMD_METHOD simd_t loadu(const value_t* addr) { return *addr; }

    SCALARS_SIMD_RETURN_TYPE store(simd_t from, value_t* to) { *to = from; }
    SCALARS_SIMD_RETURN_TYPE storeu(simd_t from, value_t* to) { *to = from; }

    template <typename scalar_t,
        typename std::enable_if<std::is_fundamental<scalar_t>::value, bool>::type = true>
    SCALARS_SIMD_METHOD simd_t set(scalar_t alpha)
    {
        return static_cast<value_t>(alpha);
    }

    SCALARS_SIMD_METHOD simd_t setzero() { return 0.0; }

    // -------------------------------------------------------------------------
    // Arithmetic
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD simd_t add(simd_t x, simd_t y) { return x + y; }
    SCALARS_SIMD_METHOD simd_t sub(simd_t x, simd_t y) { return x - y; }
    SCALARS_SIMD_METHOD simd_t mul(simd_t x, simd_t y) { return x * y; }
    SCALARS_SIMD_METHOD simd_t div(simd_t x, simd_t y) { return x / y; }

    SCALARS_SIMD_METHOD simd_t fma(simd_t x, simd_t y, simd_t z) { return ::fma(x, y, z); }

    SCALARS_SIMD_METHOD simd_t pow(simd_t x, simd_t y) { return ::pow(x, y); }

    SCALARS_SIMD_METHOD simd_t hypot(simd_t x, simd_t y) { return ::hypot(x, y); }

    SCALARS_SIMD_METHOD simd_t min(simd_t x, simd_t y) { return ::fmin(x, y); }
    SCALARS_SIMD_METHOD simd_t max(simd_t x, simd_t y) { return ::fmax(x, y); }

    SCALARS_SIMD_METHOD simd_t signcopy(simd_t x, simd_t y) { return ::copysign(x, y); }

    // -------------------------------------------------------------------------
    // Unary math
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD simd_t sqrt(simd_t x) { return ::sqrt(x); }
    // No double-precision rsqrt hardware on CUDA or HIP; division is correct.
    SCALARS_SIMD_METHOD simd_t invsqrt(simd_t x) { return 1.0 / ::sqrt(x); }
    SCALARS_SIMD_METHOD simd_t sqr(simd_t x) { return x * x; }
    SCALARS_SIMD_METHOD simd_t fabs(simd_t x) { return ::fabs(x); }
    SCALARS_SIMD_METHOD simd_t neg(simd_t x) { return -x; }
    SCALARS_SIMD_METHOD simd_t ceil(simd_t x) { return ::ceil(x); }
    SCALARS_SIMD_METHOD simd_t floor(simd_t x) { return ::floor(x); }
    SCALARS_SIMD_METHOD simd_t trunc(simd_t x) { return ::trunc(x); }

    SCALARS_SIMD_METHOD simd_t exp(simd_t x) { return ::exp(x); }
    SCALARS_SIMD_METHOD simd_t expm1(simd_t x) { return ::expm1(x); }
    SCALARS_SIMD_METHOD simd_t exp2(simd_t x) { return ::exp2(x); }
    SCALARS_SIMD_METHOD simd_t exp10(simd_t x) { return ::exp10(x); }
    SCALARS_SIMD_METHOD simd_t log(simd_t x) { return ::log(x); }
    SCALARS_SIMD_METHOD simd_t log1p(simd_t x) { return ::log1p(x); }
    SCALARS_SIMD_METHOD simd_t log2(simd_t x) { return ::log2(x); }
    SCALARS_SIMD_METHOD simd_t log10(simd_t x) { return ::log10(x); }
    SCALARS_SIMD_METHOD simd_t cbrt(simd_t x) { return ::cbrt(x); }

    SCALARS_SIMD_METHOD simd_t sin(simd_t x) { return ::sin(x); }
    SCALARS_SIMD_METHOD simd_t cos(simd_t x) { return ::cos(x); }
    SCALARS_SIMD_METHOD simd_t tan(simd_t x) { return ::tan(x); }
    SCALARS_SIMD_METHOD simd_t asin(simd_t x) { return ::asin(x); }
    SCALARS_SIMD_METHOD simd_t acos(simd_t x) { return ::acos(x); }
    SCALARS_SIMD_METHOD simd_t atan(simd_t x) { return ::atan(x); }
    SCALARS_SIMD_METHOD simd_t sinh(simd_t x) { return ::sinh(x); }
    SCALARS_SIMD_METHOD simd_t cosh(simd_t x) { return ::cosh(x); }
    SCALARS_SIMD_METHOD simd_t tanh(simd_t x) { return ::tanh(x); }
    SCALARS_SIMD_METHOD simd_t asinh(simd_t x) { return ::asinh(x); }
    SCALARS_SIMD_METHOD simd_t acosh(simd_t x) { return ::acosh(x); }
    SCALARS_SIMD_METHOD simd_t atanh(simd_t x) { return ::atanh(x); }

    // N(x) = 0.5 * erfc(-x / sqrt(2))
    SCALARS_SIMD_METHOD simd_t cdf(simd_t x) { return 0.5 * ::erfc(-x * 0.7071067811865475244); }

    // N^{-1}(p) = -sqrt(2) * erfinv(1 - 2p)
    SCALARS_SIMD_METHOD simd_t inv_cdf(simd_t x)
    {
        return -1.4142135623730950488 * ::erfinv(1.0 - 2.0 * x);
    }

    // -------------------------------------------------------------------------
    // Gather / scatter
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD simd_t gather(const value_t* base, const int* offsets)
    {
        return base[offsets[0]];
    }

    // On GPU, stride is the pre-computed absolute element index for this thread.
    SCALARS_SIMD_METHOD simd_t gather(const value_t* base, int stride) { return base[stride]; }

    SCALARS_SIMD_RETURN_TYPE scatter(simd_t val, const int* offsets, value_t* to)
    {
        to[offsets[0]] = val;
    }

    // On GPU, stride is the pre-computed absolute element index for this thread.
    SCALARS_SIMD_RETURN_TYPE scatter(simd_t val, int stride, value_t* to) { to[stride] = val; }

    // -------------------------------------------------------------------------
    // Reductions — trivial identity for size=1
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD simd_t accumulate(simd_t x) { return x; }
    SCALARS_SIMD_METHOD simd_t hmin(simd_t x) { return x; }
    SCALARS_SIMD_METHOD simd_t hmax(simd_t x) { return x; }

    // -------------------------------------------------------------------------
    // Comparisons
    // -------------------------------------------------------------------------

    SCALARS_SIMD_METHOD mask_t eq(simd_t x, simd_t y)
    {
        return x == y ? ~uint64_t(0) : uint64_t(0);
    }
    SCALARS_SIMD_METHOD mask_t neq(simd_t x, simd_t y)
    {
        return x != y ? ~uint64_t(0) : uint64_t(0);
    }
    SCALARS_SIMD_METHOD mask_t lt(simd_t x, simd_t y) { return x < y ? ~uint64_t(0) : uint64_t(0); }
    SCALARS_SIMD_METHOD mask_t le(simd_t x, simd_t y)
    {
        return x <= y ? ~uint64_t(0) : uint64_t(0);
    }
    SCALARS_SIMD_METHOD mask_t gt(simd_t x, simd_t y) { return x > y ? ~uint64_t(0) : uint64_t(0); }
    SCALARS_SIMD_METHOD mask_t ge(simd_t x, simd_t y)
    {
        return x >= y ? ~uint64_t(0) : uint64_t(0);
    }

    SCALARS_SIMD_METHOD mask_t and_mask(mask_t x, mask_t y) { return x & y; }
    SCALARS_SIMD_METHOD mask_t or_mask(mask_t x, mask_t y) { return x | y; }
    SCALARS_SIMD_METHOD mask_t xor_mask(mask_t x, mask_t y) { return x ^ y; }
    SCALARS_SIMD_METHOD mask_t not_mask(mask_t x) { return ~x; }

    SCALARS_SIMD_METHOD simd_t if_else(mask_t m, simd_t t, simd_t f) { return m ? t : f; }
};

}  // namespace scalars
