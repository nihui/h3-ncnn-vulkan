// SPDX-License-Identifier: Apache-2.0
#include "audio_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace h3
{
std::vector<float> resample_audio(const std::vector<float>& source, int source_rate, int target_rate, size_t limit)
{
    const auto length = source.size();
    if (!length || !limit)
        return {};
    if (source_rate == target_rate)
        return std::vector<float>(source.begin(), source.begin() + std::min(length, limit));

    constexpr int radius = 24;
    constexpr int phases = 256;
    constexpr double pi = 3.14159265358979323846;
    const double cutoff = 0.94 * std::min(1.0, (double)target_rate / source_rate);
    std::array<std::array<float, 2 * radius + 1>, phases + 1> table {};
    for (int phase = 0; phase <= phases; phase++)
    {
        auto& coefficients = table[phase];
        double total = 0;
        for (int k = -radius; k <= radius; k++)
        {
            const double x = k - (double)phase / phases;
            const double angle = cutoff * pi * x;
            const double window = 0.5 + 0.5 * std::cos(pi * x / (radius + 1));
            const double value = (angle == 0 ? 1.0 : std::sin(angle) / angle) * window;
            coefficients[k + radius] = (float)value;
            total += value;
        }
        for (auto& coefficient : coefficients)
            coefficient /= (float)total;
    }

    const uint64_t samples = (uint64_t(length) * target_rate + source_rate / 2) / source_rate;
    std::vector<float> result(std::min<uint64_t>(samples, limit));
    for (size_t i = 0; i < result.size(); i++)
    {
        const uint64_t position = uint64_t(i) * source_rate;
        const int64_t center = position / target_rate;
        const int phase = (position % target_rate * phases + target_rate / 2) / target_rate;
        const auto& coefficients = table[phase];
        double value = 0;
        for (int k = -radius; k <= radius; k++)
            value += source[std::clamp<int64_t>(center + k, 0, length - 1)] * coefficients[k + radius];
        result[i] = (float)value;
    }
    return result;
}
}
