// SPDX-FileCopyrightText: Copyright (c) 2025-2026 XSigma
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial

#pragma once

#include "common/scalars_export.h"

namespace scalars
{
/**
    //tex:
    //$$N(x)=\int_{-\infty}^{x}\frac{\exp{(-\frac{u^2}{2})}}{\sqrt{2\pi}}du$$
    **/
SCALARS_API double normalcdf(double z);

/**
    //tex:
    //$$N^{-1}(x)$$
    **/
SCALARS_API double inv_normalcdf(double p);
}  // namespace scalars
