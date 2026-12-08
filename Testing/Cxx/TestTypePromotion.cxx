// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "common/type_promotion.h"

#include <type_traits>

#include "scalars_test.h"

using namespace scalars;

TEST(TypePromotion, RealAndComplex)
{
    static_assert(std::is_same_v<promote_t<half, half>, half>);
    static_assert(std::is_same_v<promote_t<half, bfloat16>, float>);
    static_assert(std::is_same_v<promote_t<half, float>, float>);
    static_assert(std::is_same_v<promote_t<float, double>, double>);
    static_assert(std::is_same_v<promote_t<float, float>, float>);
    static_assert(std::is_same_v<promote_t<complex<half>, complex<bfloat16>>, complex<float>>);
    static_assert(std::is_same_v<promote_t<complex<half>, double>, complex<double>>);
    static_assert(std::is_same_v<promote_t<float, complex<double>>, complex<double>>);
    static_assert(std::is_same_v<promote_t<complex<float>, complex<float>>, complex<float>>);
    EXPECT_TRUE((std::is_same_v<promote_t<half, bfloat16>, float>));

    // Confirmed bug: long double used to be narrowed away instead of
    // dominating the promotion, matching the usual arithmetic conversions.
    static_assert(std::is_same_v<promote_t<long double, long double>, long double>);
    static_assert(std::is_same_v<promote_t<long double, double>, long double>);
    static_assert(std::is_same_v<promote_t<double, long double>, long double>);
    static_assert(std::is_same_v<promote_t<long double, float>, long double>);
    static_assert(std::is_same_v<promote_t<float, long double>, long double>);
}
