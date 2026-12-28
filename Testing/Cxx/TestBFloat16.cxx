// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#include "common/scalar_traits.h"
#include "types/bfloat16.h"
#include "types/half.h"

#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>

using namespace scalars;

TEST(bfloat16, Representation)
{
    static_assert(sizeof(bfloat16) == 2);
    EXPECT_EQ(bfloat16(1.0f).x, 0x3f80);
    const bfloat16 from_bits(0x3f80, bfloat16::from_bits());
    EXPECT_FLOAT_EQ(static_cast<float>(from_bits), 1.0f);
    EXPECT_EQ((-bfloat16(1.0f)).x, bfloat16(-1.0f).x);
    EXPECT_TRUE(std::isnan(static_cast<float>(bfloat16(std::numeric_limits<float>::quiet_NaN()))));
    EXPECT_TRUE(std::isinf(static_cast<float>(bfloat16(std::numeric_limits<float>::infinity()))));
    EXPECT_EQ(detail::round_to_nearest_even(std::numeric_limits<float>::quiet_NaN()), 0x7fc0);
    EXPECT_EQ(detail::bits_from_f32(1.0f), 0x3f80);
    EXPECT_FLOAT_EQ(detail::f32_from_bits(0x3f80), 1.0f);
    EXPECT_EQ(detail::round_to_nearest_even(1.0f), 0x3f80);
    EXPECT_NE(detail::round_to_nearest_even(1.1f), detail::round_to_nearest_even(-1.1f));
}

TEST(bfloat16, Arithmetic)
{
    bfloat16 value(1.0f);
    value += bfloat16(2.0f);
    value -= bfloat16(1.0f);
    value *= bfloat16(4.0f);
    value /= bfloat16(2.0f);
    EXPECT_EQ(value.x, bfloat16(4.0f).x);
    EXPECT_NEAR(static_cast<float>(bfloat16(1.5f) + bfloat16(2.5f)), 4.0f, 0.05f);
    EXPECT_NEAR(static_cast<float>(bfloat16(5.0f) - bfloat16(2.0f)), 3.0f, 0.05f);
    EXPECT_NEAR(static_cast<float>(bfloat16(1.5f) * bfloat16(2.0f)), 3.0f, 0.05f);
    EXPECT_NEAR(static_cast<float>(bfloat16(3.0f) / bfloat16(2.0f)), 1.5f, 0.05f);

    EXPECT_FLOAT_EQ(bfloat16(1.0f) + 2.0f, 3.0f);
    EXPECT_FLOAT_EQ(2.0f + bfloat16(1.0f), 3.0f);
    EXPECT_FLOAT_EQ(bfloat16(3.0f) - 1.0f, 2.0f);
    EXPECT_FLOAT_EQ(3.0f - bfloat16(1.0f), 2.0f);
    EXPECT_FLOAT_EQ(bfloat16(1.5f) * 2.0f, 3.0f);
    EXPECT_FLOAT_EQ(2.0f * bfloat16(1.5f), 3.0f);
    EXPECT_FLOAT_EQ(bfloat16(3.0f) / 2.0f, 1.5f);
    EXPECT_FLOAT_EQ(3.0f / bfloat16(2.0f), 1.5f);
    float slot = 1.0f;
    slot += bfloat16(2.0f);
    slot -= bfloat16(1.0f);
    slot *= bfloat16(2.0f);
    slot /= bfloat16(2.0f);
    EXPECT_FLOAT_EQ(slot, 2.0f);

    EXPECT_DOUBLE_EQ(bfloat16(1.0f) + 2.0, 3.0);
    EXPECT_DOUBLE_EQ(2.0 + bfloat16(1.0f), 3.0);
    EXPECT_DOUBLE_EQ(bfloat16(3.0f) - 1.0, 2.0);
    EXPECT_DOUBLE_EQ(3.0 - bfloat16(1.0f), 2.0);
    EXPECT_DOUBLE_EQ(bfloat16(1.5f) * 2.0, 3.0);
    EXPECT_DOUBLE_EQ(2.0 * bfloat16(1.5f), 3.0);
    EXPECT_DOUBLE_EQ(bfloat16(3.0f) / 2.0, 1.5);
    EXPECT_DOUBLE_EQ(3.0 / bfloat16(2.0f), 1.5);

    EXPECT_EQ((bfloat16(1.0f) + 2).x, bfloat16(3.0f).x);
    EXPECT_EQ((2 + bfloat16(1.0f)).x, bfloat16(3.0f).x);
    EXPECT_EQ((bfloat16(5.0f) - 2).x, bfloat16(3.0f).x);
    EXPECT_EQ((5 - bfloat16(2.0f)).x, bfloat16(3.0f).x);
    EXPECT_EQ((bfloat16(2.0f) * 3).x, bfloat16(6.0f).x);
    EXPECT_EQ((3 * bfloat16(2.0f)).x, bfloat16(6.0f).x);
    EXPECT_EQ((bfloat16(6.0f) / 2).x, bfloat16(3.0f).x);
    EXPECT_EQ((6 / bfloat16(2.0f)).x, bfloat16(3.0f).x);

    EXPECT_EQ((bfloat16(1.0f) + std::int64_t{2}).x, bfloat16(3.0f).x);
    EXPECT_EQ((std::int64_t{2} + bfloat16(1.0f)).x, bfloat16(3.0f).x);
    EXPECT_EQ((bfloat16(5.0f) - std::int64_t{2}).x, bfloat16(3.0f).x);
    EXPECT_EQ((std::int64_t{5} - bfloat16(2.0f)).x, bfloat16(3.0f).x);
    EXPECT_EQ((bfloat16(2.0f) * std::int64_t{3}).x, bfloat16(6.0f).x);
    EXPECT_EQ((std::int64_t{3} * bfloat16(2.0f)).x, bfloat16(6.0f).x);
    EXPECT_EQ((bfloat16(6.0f) / std::int64_t{2}).x, bfloat16(3.0f).x);
    EXPECT_EQ((std::int64_t{6} / bfloat16(2.0f)).x, bfloat16(3.0f).x);
}

TEST(bfloat16, BitwiseAndComparison)
{
    bfloat16 left(1.0f);
    bfloat16 right(2.0f);
    EXPECT_TRUE(left < right);
    EXPECT_TRUE(right > left);
    EXPECT_FALSE(right < left);
    EXPECT_FALSE(left > right);

    bfloat16 bits(1.0f);
    bits = (bits | right);
    bits = (bits ^ right);
    bits = (bits & left);
    EXPECT_EQ(bits.x, static_cast<std::uint16_t>(bfloat16(1.0f).x & left.x));
}

TEST(bfloat16, BitwiseOperatorsDoNotMutateOperands)
{
    // Confirmed bug: operator|, operator^, and operator& used to take their
    // left operand by non-const reference and write the result into it, so
    // `c = a | b` also changed `a`.
    const bfloat16 a(1.0f);
    const bfloat16 b(2.0f);
    const auto     a_before = a.x;
    const auto     b_before = b.x;

    const bfloat16 or_result  = a | b;
    const bfloat16 xor_result = a ^ b;
    const bfloat16 and_result = a & b;

    EXPECT_EQ(a.x, a_before);
    EXPECT_EQ(b.x, b_before);
    EXPECT_EQ(or_result.x, static_cast<std::uint16_t>(a_before | b_before));
    EXPECT_EQ(xor_result.x, static_cast<std::uint16_t>(a_before ^ b_before));
    EXPECT_EQ(and_result.x, static_cast<std::uint16_t>(a_before & b_before));
}

TEST(bfloat16, MixedComparisons)
{
    const bfloat16 b(1.0f);

    EXPECT_TRUE(b == 1.0f);
    EXPECT_TRUE(1.0f == b);
    EXPECT_TRUE(b == 1.0);
    EXPECT_TRUE(b == 1);

    EXPECT_TRUE(b != 2.0f);
    EXPECT_TRUE(b != 2.0);
    EXPECT_TRUE(b != 2);

    EXPECT_TRUE(b < 2.0f);
    EXPECT_TRUE(0.5f < b);
    EXPECT_TRUE(b < 2.0);
    EXPECT_TRUE(b < 2);

    EXPECT_TRUE(b > 0.5f);
    EXPECT_TRUE(2.0f > b);
    EXPECT_TRUE(b > 0.5);
    EXPECT_TRUE(b > 0);

    EXPECT_TRUE(b <= 1.0f);
    EXPECT_TRUE(1.0f <= b);
    EXPECT_TRUE(b <= 1);

    EXPECT_TRUE(b >= 1.0f);
    EXPECT_TRUE(1.0f >= b);
    EXPECT_TRUE(b >= 1);

    EXPECT_TRUE(bfloat16(1.0f) == bfloat16(1.0f));
    EXPECT_TRUE(bfloat16(1.0f) < bfloat16(2.0f));
    EXPECT_TRUE(bfloat16(2.0f) > bfloat16(1.0f));
}

TEST(bfloat16, NumericLimitsStreamAndRoundTrip)
{
    using limits = std::numeric_limits<bfloat16>;
    EXPECT_TRUE(limits::is_specialized);
    EXPECT_FALSE(limits::is_iec559);
    EXPECT_GT(static_cast<float>(limits::min()), 0.0f);
    EXPECT_LT(static_cast<float>(limits::lowest()), 0.0f);
    EXPECT_GT(static_cast<float>(limits::max()), 0.0f);
    EXPECT_GT(static_cast<float>(limits::epsilon()), 0.0f);
    EXPECT_GT(static_cast<float>(limits::round_error()), 0.0f);
    EXPECT_TRUE(std::isinf(static_cast<float>(limits::infinity())));
    EXPECT_TRUE(std::isnan(static_cast<float>(limits::quiet_NaN())));
    // Confirmed bug: signaling_NaN() used to reuse infinity()'s bit pattern
    // (0x7F80), so isnan() on it was false.
    EXPECT_TRUE(std::isnan(static_cast<float>(limits::signaling_NaN())));
    // Quiet bit (mantissa MSB, bit 6) clear, and distinct from infinity.
    EXPECT_EQ(limits::signaling_NaN().x & 0x0040U, 0U);
    EXPECT_NE(limits::signaling_NaN().x, limits::infinity().x);
    EXPECT_GT(static_cast<float>(limits::denorm_min()), 0.0f);

    std::ostringstream stream;
    stream << bfloat16(1.5f);
    EXPECT_FALSE(stream.str().empty());

    for (int step = -200; step <= 200; ++step)
    {
        const float    sample = static_cast<float>(step) * 0.25f;
        const bfloat16 encoded(sample);
        const float    back = static_cast<float>(encoded);
        if (sample == 0.0f)
        {
            EXPECT_EQ(back, 0.0f);
        }
        else
        {
            EXPECT_NEAR(back, sample, std::abs(sample) * 0.02f + 1.0e-3f);
        }
    }
}

TEST(bfloat16, AccumulationType)
{
    static_assert(std::is_same_v<accumulation_type_t<bfloat16>, float>,
        "bfloat16 accumulation type must be float");
    static_assert(
        std::is_same_v<accumulation_type_t<half>, float>, "half accumulation type must be float");
    static_assert(std::is_same_v<accumulation_type_t<float>, double>,
        "float accumulation type must be double, matching acc_type<float, false>");
    static_assert(std::is_same_v<accumulation_type_t<double>, double>,
        "double accumulation type must be double");
}

TEST(bfloat16, AccumulationSimple)
{
    using accum_type = accumulation_type_t<bfloat16>;
    accum_type sum   = 0;

    sum += static_cast<accum_type>(bfloat16(1.0f));
    sum += static_cast<accum_type>(bfloat16(2.0f));
    sum += static_cast<accum_type>(bfloat16(3.0f));

    EXPECT_FLOAT_EQ(sum, 6.0f);
}

TEST(bfloat16, AccumulationWithError)
{
    using accum_type = accumulation_type_t<bfloat16>;
    accum_type sum   = 0;

    for (int i = 0; i < 100; ++i)
    {
        sum += static_cast<accum_type>(bfloat16(0.1f));
    }

    EXPECT_NEAR(sum, 10.0f, 0.01f);
}

TEST(bfloat16, AccumulationLargeValues)
{
    using accum_type = accumulation_type_t<bfloat16>;
    accum_type sum   = 0;

    sum += static_cast<accum_type>(bfloat16(1000.0f));
    sum += static_cast<accum_type>(bfloat16(2000.0f));
    sum += static_cast<accum_type>(bfloat16(3000.0f));

    EXPECT_NEAR(sum, 6000.0f, 50.0f);
}

TEST(half, AccumulationType)
{
    static_assert(
        std::is_same_v<accumulation_type_t<half>, float>, "half accumulation type must be float");
}

TEST(half, AccumulationSimple)
{
    using accum_type = accumulation_type_t<half>;
    accum_type sum   = 0;

    sum += static_cast<accum_type>(half(1.0f));
    sum += static_cast<accum_type>(half(2.0f));
    sum += static_cast<accum_type>(half(3.0f));

    EXPECT_FLOAT_EQ(sum, 6.0f);
}

TEST(half, AccumulationWithError)
{
    using accum_type = accumulation_type_t<half>;
    accum_type sum   = 0;

    for (int i = 0; i < 100; ++i)
    {
        sum += static_cast<accum_type>(half(0.1f));
    }

    EXPECT_NEAR(sum, 10.0f, 0.01f);
}

TEST(half, AccumulationLargeValues)
{
    using accum_type = accumulation_type_t<half>;
    accum_type sum   = 0;

    sum += static_cast<accum_type>(half(1000.0f));
    sum += static_cast<accum_type>(half(2000.0f));
    sum += static_cast<accum_type>(half(3000.0f));

    EXPECT_NEAR(sum, 6000.0f, 10.0f);
}
