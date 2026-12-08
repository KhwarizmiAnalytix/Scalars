// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#if SCALARS_HAS_SVML && SCALARS_HAS_SSE

#define svml_ps(op) __svml_##op##f4
#define svml_pd(op) __svml_##op##2
#define svml_ps_ha(op) __svml_##op##f4_ha
#define svml_pd_ha(op) __svml_##op##2_ha
#define svml_ps_mask(op) __svml_##op##f4_mask
#define svml_pd_mask(op) __svml_##op##2_mask

// Under clang on Windows the entry points are redeclared below as __vectorcall
// under the same symbol names; a default-convention declaration of the same
// symbol would take precedence and reintroduce the by-pointer call.
#if !(defined(_MSC_VER) && defined(__clang__))
extern "C"
{
    __m128  __svml_expf4(__m128);
    __m128d __svml_exp2(__m128d);
    __m128  __svml_expm1f4(__m128);
    __m128d __svml_expm12(__m128d);
    __m128  __svml_exp2f4(__m128);
    __m128d __svml_exp22(__m128d);
    __m128  __svml_exp10f4(__m128);
    __m128d __svml_exp102(__m128d);
    __m128  __svml_logf4(__m128);
    __m128d __svml_log2(__m128d);
    __m128  __svml_log1pf4(__m128);
    __m128d __svml_log1p2(__m128d);
    __m128  __svml_log2f4(__m128);
    __m128d __svml_log22(__m128d);
    __m128  __svml_log10f4(__m128);
    __m128d __svml_log102(__m128d);
    __m128  __svml_sinf4(__m128);
    __m128d __svml_sin2(__m128d);
    __m128  __svml_cosf4(__m128);
    __m128d __svml_cos2(__m128d);
    __m128  __svml_tanf4(__m128);
    __m128d __svml_tan2(__m128d);
    __m128  __svml_asinf4(__m128);
    __m128d __svml_asin2(__m128d);
    __m128  __svml_acosf4(__m128);
    __m128d __svml_acos2(__m128d);
    __m128  __svml_atanf4(__m128);
    __m128d __svml_atan2(__m128d);
    __m128  __svml_sinhf4(__m128);
    __m128d __svml_sinh2(__m128d);
    __m128  __svml_coshf4(__m128);
    __m128d __svml_cosh2(__m128d);
    __m128  __svml_tanhf4(__m128);
    __m128d __svml_tanh2(__m128d);
    __m128  __svml_asinhf4(__m128);
    __m128d __svml_asinh2(__m128d);
    __m128  __svml_acoshf4(__m128);
    __m128d __svml_acosh2(__m128d);
    __m128  __svml_atanhf4(__m128);
    __m128d __svml_atanh2(__m128d);
    __m128  __svml_cbrtf4(__m128);
    __m128d __svml_cbrt2(__m128d);
    __m128  __svml_cdfnormf4(__m128);
    __m128d __svml_cdfnorm2(__m128d);
    __m128  __svml_cdfnorminvf4(__m128);
    __m128d __svml_cdfnorminv2(__m128d);
    __m128  __svml_truncf4(__m128);
    __m128d __svml_trunc2(__m128d);
    __m128  __svml_invsqrtf4(__m128);
    __m128d __svml_invsqrt2(__m128d);
    __m128  __svml_powf4(__m128, __m128);
    __m128d __svml_pow2(__m128d, __m128d);
    __m128  __svml_powf4_ha(__m128, __m128);
    __m128d __svml_pow2_ha(__m128d, __m128d);
    __m128  __svml_hypotf4(__m128, __m128);
    __m128d __svml_hypot2(__m128d, __m128d);
    __m128  __svml_hypotf4_ha(__m128, __m128);
    __m128d __svml_hypot2_ha(__m128d, __m128d);
#if defined(__SCALARS_COMPILER_MSVC__) && _MSC_VER <= 1920
    __m128  __svml_ceilf4(__m128);
    __m128d __svml_ceil2(__m128d);
    __m128  __svml_floorf4(__m128);
    __m128d __svml_floor2(__m128d);
#endif
}
#endif  // !(defined(_MSC_VER) && defined(__clang__))

// MSVC provides these names as intrinsics once the compiler probe succeeds.
// Defining them is error C2169. simd.h then calls the compiler entry points.
#if !defined(_MSC_VER) || !SCALARS_COMPILER_SUPPORTS_SVML_EXTENSIONS
#if defined(_MSC_VER) && defined(__clang__)

// Intel SVML takes and returns vectors in registers (__vectorcall). Under
// clang SCALARS_VECTORCALL is empty, so the reinterpret_cast wrapper in the
// MSVC branch below would call SVML with the default x64 convention, which
// passes the vector by pointer in rcx; SVML then computes on whatever value
// is left in its argument register. Declare each entry point __vectorcall
// instead; the \01 prefix keeps the undecorated DLL symbol (no @@N suffix).
#define SVML_FUNCTION_ONE_ARG(op)                                                                  \
    extern "C" __m128 __vectorcall scalars_svml_##op##f4(__m128) __asm__("\01"                     \
                                                                         "__svml_" #op "f4");      \
    extern "C" __m128d __vectorcall scalars_svml_##op##2(__m128d) __asm__("\01"                    \
                                                                          "__svml_" #op "2");      \
    SCALARS_FORCE_INLINE __m128 __vectorcall _mm_##op##_ps(__m128 x)                               \
    {                                                                                              \
        return scalars_svml_##op##f4(x);                                                           \
    }                                                                                              \
    SCALARS_FORCE_INLINE __m128d __vectorcall _mm_##op##_pd(__m128d x)                             \
    {                                                                                              \
        return scalars_svml_##op##2(x);                                                            \
    }

#define SVML_FUNCTION_TWO_ARGS(op)                                                                 \
    extern "C" __m128 __vectorcall scalars_svml_##op##f4(__m128, __m128) __asm__(                  \
        "\01"                                                                                      \
        "__svml_" #op "f4");                                                                       \
    extern "C" __m128d __vectorcall scalars_svml_##op##2(__m128d, __m128d) __asm__(                \
        "\01"                                                                                      \
        "__svml_" #op "2");                                                                        \
    SCALARS_FORCE_INLINE __m128 __vectorcall _mm_##op##_ps(__m128 x, __m128 y)                     \
    {                                                                                              \
        return scalars_svml_##op##f4(x, y);                                                        \
    }                                                                                              \
    SCALARS_FORCE_INLINE __m128d __vectorcall _mm_##op##_pd(__m128d x, __m128d y)                  \
    {                                                                                              \
        return scalars_svml_##op##2(x, y);                                                         \
    }

#elif defined(_MSC_VER)

#define SVML_FUNCTION_ONE_ARG(op)                                                                  \
    SCALARS_FORCE_INLINE __m128 SCALARS_VECTORCALL _mm_##op##_ps(__m128 x)                         \
    {                                                                                              \
        return reinterpret_cast<__m128(SCALARS_VECTORCALL*)(__m128)>(svml_ps(op))(x);              \
    }                                                                                              \
                                                                                                   \
    SCALARS_FORCE_INLINE __m128d SCALARS_VECTORCALL _mm_##op##_pd(__m128d x)                       \
    {                                                                                              \
        return reinterpret_cast<__m128d(SCALARS_VECTORCALL*)(__m128d)>(svml_pd(op))(x);            \
    }

#define SVML_FUNCTION_TWO_ARGS(op)                                                                 \
    SCALARS_FORCE_INLINE __m128 SCALARS_VECTORCALL _mm_##op##_ps(__m128 x, __m128 y)               \
    {                                                                                              \
        return reinterpret_cast<__m128(SCALARS_VECTORCALL*)(__m128, __m128)>(svml_ps(op))(x, y);   \
    }                                                                                              \
                                                                                                   \
    SCALARS_FORCE_INLINE __m128d SCALARS_VECTORCALL _mm_##op##_pd(__m128d x, __m128d y)            \
    {                                                                                              \
        return reinterpret_cast<__m128d(SCALARS_VECTORCALL*)(__m128d, __m128d)>(svml_pd(op))(      \
            x, y);                                                                                 \
    }

#else  // !_MSC_VER

#define SVML_FUNCTION_ONE_ARG(op)                                                                  \
    SCALARS_FORCE_INLINE __m128 SCALARS_VECTORCALL _mm_##op##_ps(__m128 x)                         \
    {                                                                                              \
        return svml_ps(op)(x);                                                                     \
    }                                                                                              \
                                                                                                   \
    SCALARS_FORCE_INLINE __m128d SCALARS_VECTORCALL _mm_##op##_pd(__m128d x)                       \
    {                                                                                              \
        return svml_pd(op)(x);                                                                     \
    }

#define SVML_FUNCTION_TWO_ARGS(op)                                                                 \
    SCALARS_FORCE_INLINE __m128 SCALARS_VECTORCALL _mm_##op##_ps(__m128 x, __m128 y)               \
    {                                                                                              \
        return svml_ps(op)(x, y);                                                                  \
    }                                                                                              \
                                                                                                   \
    SCALARS_FORCE_INLINE __m128d SCALARS_VECTORCALL _mm_##op##_pd(__m128d x, __m128d y)            \
    {                                                                                              \
        return svml_pd(op)(x, y);                                                                  \
    }

#endif  // defined(_MSC_VER)

SVML_FUNCTION_ONE_ARG(exp)
SVML_FUNCTION_ONE_ARG(expm1)
SVML_FUNCTION_ONE_ARG(exp2)
SVML_FUNCTION_ONE_ARG(exp10)
SVML_FUNCTION_ONE_ARG(log)
SVML_FUNCTION_ONE_ARG(log1p)
SVML_FUNCTION_ONE_ARG(log2)
SVML_FUNCTION_ONE_ARG(log10)
SVML_FUNCTION_ONE_ARG(sin)
SVML_FUNCTION_ONE_ARG(cos)
SVML_FUNCTION_ONE_ARG(tan)
SVML_FUNCTION_ONE_ARG(asin)
SVML_FUNCTION_ONE_ARG(acos)
SVML_FUNCTION_ONE_ARG(atan)
SVML_FUNCTION_ONE_ARG(sinh)
SVML_FUNCTION_ONE_ARG(cosh)
SVML_FUNCTION_ONE_ARG(tanh)
SVML_FUNCTION_ONE_ARG(asinh)
SVML_FUNCTION_ONE_ARG(acosh)
SVML_FUNCTION_ONE_ARG(atanh)
SVML_FUNCTION_ONE_ARG(cbrt)
SVML_FUNCTION_ONE_ARG(cdfnorm)
SVML_FUNCTION_ONE_ARG(cdfnorminv)
SVML_FUNCTION_ONE_ARG(trunc)
SVML_FUNCTION_ONE_ARG(invsqrt)
SVML_FUNCTION_TWO_ARGS(pow)
SVML_FUNCTION_TWO_ARGS(hypot)

#if defined(__SCALARS_COMPILER_MSVC__) && _MSC_VER <= 1920
SVML_FUNCTION_ONE_ARG(ceil)
SVML_FUNCTION_ONE_ARG(floor)
#endif

#undef SVML_FUNCTION_TWO_ARGS_HA
#undef SVML_FUNCTION_TWO_ARGS
#undef SVML_FUNCTION_ONE_ARG
#undef svml_ps
#undef svml_pd
#undef svml_ps_ha
#undef svml_pd_ha
#undef svml_ps_mask
#undef svml_pd_mask

#endif  // !MSVC or the compiler does not already provide the SVML intrinsics
#elif SCALARS_HAS_SLEEF && SCALARS_HAS_SSE

#include <sleef.h>

#include "math/normal_cdf.h"  // scalars::inv_normalcdf for cdfnorminv below

// clang-format off

// SSE SLEEF wrappers: float=4 lanes (f4), double=2 lanes (d2), accuracy=1 ULP (u10).
// SLEEF uses standard C calling conventions — no MSVC/GCC split required.

#define SVML_FUNCTION_ONE_ARG(op)                                  \
    SCALARS_FORCE_INLINE __m128 _mm_##op##_ps(__m128 x)      \
    { return Sleef_##op##f4_u10(x); }                              \
                                                                   \
    SCALARS_FORCE_INLINE __m128d _mm_##op##_pd(__m128d x)    \
    { return Sleef_##op##d2_u10(x); }

#define SVML_FUNCTION_TWO_ARGS(op)                                           \
    SCALARS_FORCE_INLINE __m128 _mm_##op##_ps(__m128 x, __m128 y)      \
    { return Sleef_##op##f4_u10(x, y); }                                      \
                                                                             \
    SCALARS_FORCE_INLINE __m128d _mm_##op##_pd(__m128d x, __m128d y)   \
    { return Sleef_##op##d2_u10(x, y); }

SVML_FUNCTION_ONE_ARG(exp)
SVML_FUNCTION_ONE_ARG(expm1)
SVML_FUNCTION_ONE_ARG(exp2)
SVML_FUNCTION_ONE_ARG(exp10)
SVML_FUNCTION_ONE_ARG(log)
SVML_FUNCTION_ONE_ARG(log1p)
SVML_FUNCTION_ONE_ARG(log2)
SVML_FUNCTION_ONE_ARG(log10)
SVML_FUNCTION_ONE_ARG(sin)
SVML_FUNCTION_ONE_ARG(cos)
SVML_FUNCTION_ONE_ARG(tan)
SVML_FUNCTION_ONE_ARG(asin)
SVML_FUNCTION_ONE_ARG(acos)
SVML_FUNCTION_ONE_ARG(atan)
SVML_FUNCTION_ONE_ARG(sinh)
SVML_FUNCTION_ONE_ARG(cosh)
SVML_FUNCTION_ONE_ARG(tanh)
SVML_FUNCTION_ONE_ARG(asinh)
SVML_FUNCTION_ONE_ARG(acosh)
SVML_FUNCTION_ONE_ARG(atanh)
SVML_FUNCTION_ONE_ARG(cbrt)
SVML_FUNCTION_TWO_ARGS(pow)

// hypot uses 0.5 ULP accuracy in SLEEF (no u10 variant exists).
SCALARS_FORCE_INLINE __m128  _mm_hypot_ps(__m128  x, __m128  y) { return Sleef_hypotf4_u05(x, y); }
SCALARS_FORCE_INLINE __m128d _mm_hypot_pd(__m128d x, __m128d y) { return Sleef_hypotd2_u05(x, y); }

// trunc is mathematically exact — SLEEF uses no ULP suffix.
SCALARS_FORCE_INLINE __m128  _mm_trunc_ps(__m128  x) { return Sleef_truncf4(x); }
SCALARS_FORCE_INLINE __m128d _mm_trunc_pd(__m128d x) { return Sleef_truncd2(x); }

// invsqrt: no direct SLEEF equivalent — derived from high-precision sqrt (0.5 ULP).
SCALARS_FORCE_INLINE __m128  _mm_invsqrt_ps(__m128  x) { return _mm_div_ps(_mm_set1_ps(1.0f), Sleef_sqrtf4_u05(x)); }
SCALARS_FORCE_INLINE __m128d _mm_invsqrt_pd(__m128d x) { return _mm_div_pd(_mm_set1_pd(1.0),  Sleef_sqrtd2_u05(x)); }

// cdfnorm: Φ(x) = 0.5 * erfc(-x / sqrt(2)) — derived from SLEEF erfc (1.5 ULP).
SCALARS_FORCE_INLINE __m128  _mm_cdfnorm_ps(__m128  x) { return _mm_mul_ps(_mm_set1_ps(0.5f), Sleef_erfcf4_u15(_mm_mul_ps(_mm_set1_ps(-0.7071067811865475f), x))); }
SCALARS_FORCE_INLINE __m128d _mm_cdfnorm_pd(__m128d x) { return _mm_mul_pd(_mm_set1_pd(0.5),  Sleef_erfcd2_u15(_mm_mul_pd(_mm_set1_pd(-0.7071067811865475244), x))); }

// cdfnorminv: no SLEEF equivalent — scalar loop via scalars::inv_normalcdf.
SCALARS_FORCE_INLINE __m128 _mm_cdfnorminv_ps(__m128 x)
{
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, x);
    for (int i = 0; i < 4; ++i) tmp[i] = static_cast<float>(scalars::inv_normalcdf(static_cast<double>(tmp[i])));
    return _mm_load_ps(tmp);
}
SCALARS_FORCE_INLINE __m128d _mm_cdfnorminv_pd(__m128d x)
{
    alignas(16) double tmp[2];
    _mm_store_pd(tmp, x);
    for (int i = 0; i < 2; ++i) tmp[i] = scalars::inv_normalcdf(tmp[i]);
    return _mm_load_pd(tmp);
}

#undef SVML_FUNCTION_TWO_ARGS
#undef SVML_FUNCTION_ONE_ARG

// clang-format on

#endif  // SCALARS_HAS_SVML || SCALARS_HAS_SLEEF && SCALARS_HAS_SSE
