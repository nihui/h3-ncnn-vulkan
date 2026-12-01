// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace ncnn
{
class Net;
class Option;
class VulkanDevice;
}

namespace h3
{
inline int ffn_tile_rows(int rows, int cap, uint64_t width, uint64_t max_range)
{
    if (rows <= 0 || cap <= 0 || width == 0)
        return 0;
    if (max_range)
        cap = static_cast<int>(std::min<uint64_t>(cap, max_range / 2 / width));
    return rows <= cap ? rows : cap / 4 * 4;
}

int ffn_weight_columns(const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, bool gate, bool live);
bool register_h3ffn(ncnn::Net& net);
}
