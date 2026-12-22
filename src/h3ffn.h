// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

namespace ncnn
{
class GpuInfo;
class Net;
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

struct FfnKernels;

struct FfnWeightLayout
{
    int columns = 0;
    int conversion_row_alignment = 0;
    bool scaled_fp16 = false;
    int hidden_row_alignment = 1;
    bool cooperative = false;
    int adapter_columns = 0;
};
bool supports_native_bf16_cooperative_matrix(const ncnn::GpuInfo& info);
std::shared_ptr<FfnKernels> create_ffn_kernels(const ncnn::VulkanDevice* device, bool scaled_fp16);
FfnWeightLayout linear_weight_layout(FfnKernels& kernels, int rows, int k, int n, bool heads);
std::array<FfnWeightLayout, 2> ffn_weight_layout(FfnKernels& kernels, int rows, int width, int hidden, int up_rank, int down_rank);
bool register_h3ffn(ncnn::Net& net, FfnKernels* kernels);
}
