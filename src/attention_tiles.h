// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ncnn
{
class Net;
class Pipeline;
class VulkanDevice;
}

namespace h3
{
class ReferenceKVCache;

struct AttentionTile
{
    int rows;
    int heads;
};

struct AttentionPipelines
{
    std::unique_ptr<ncnn::Pipeline> contiguous;
    std::unique_ptr<ncnn::Pipeline> segmented;
    int tile = 0;
    int threads = 0;

    const ncnn::Pipeline* pipeline(bool split) const
    {
        return split ? segmented.get() : contiguous.get();
    }
};

struct AttentionConfig
{
    int heads = 0;
    bool scaled_fp16 = false;

    bool unpack() const { return heads && !scaled_fp16; }
};

// All transformer blocks on a device share the same D=128 pipelines.
struct AttentionKernels
{
    AttentionKernels();
    ~AttentionKernels();

    const ncnn::VulkanDevice* device = nullptr;
    AttentionPipelines direct;
    AttentionPipelines unpacked;
    AttentionPipelines tiled_bf16;
    AttentionPipelines scaled_fp16;
    AttentionPipelines range_fallback;
    std::unique_ptr<ncnn::Pipeline> convert_fp16;
    std::unique_ptr<ncnn::Pipeline> permute;
    std::unique_ptr<ncnn::Pipeline> copy_rows;
    std::unique_ptr<ncnn::Pipeline> rope;
    std::unique_ptr<ncnn::Pipeline> merge;
    bool prefer_native = false;
    AttentionConfig config;
    ReferenceKVCache* cache = nullptr;

    const ncnn::Pipeline* pipeline(bool split, AttentionConfig mode) const
    {
        return (mode.unpack() ? unpacked : direct).pipeline(split);
    }
    bool supports_segmented(AttentionConfig mode) const
    {
        return pipeline(true, mode) && (!mode.scaled_fp16 || !convert_fp16 || (scaled_fp16.segmented && range_fallback.segmented));
    }
    bool pack_keys_values() const { return permute && copy_rows && rope && merge; }
};

struct AttentionPlane
{
    int rows = 0, channels = 0, pack = 0;
    // cstep and nstep are packed elements. Offsets and capacity are bytes.
    uint64_t cstep = 0, nstep = 0, buffer_offset = 0, offset = 0, capacity = 0;
};

struct AttentionDispatchLimits
{
    uint64_t alignment = 0, range = 0;
    uint32_t max_x = 0, max_z = 0;
    int tile = 0, threads = 0;
    uint32_t max_conversion_y = 0;
    AttentionConfig config;
};

struct AttentionDispatch
{
    const ncnn::Pipeline* pipeline = nullptr;
    const ncnn::Pipeline* fallback = nullptr;
    AttentionDispatchLimits limits, fallback_limits;
    std::vector<int> head_counts;
};

// Order: Q, active K/V, output, optionally prefix K/V and reference audio K/V.
bool select_attention(AttentionDispatch& dispatch, const AttentionKernels& kernels,
    const std::vector<AttentionPlane>& planes, int keys, float scale, AttentionConfig config);

void create_attention_kernels(AttentionKernels& kernels, const ncnn::VulkanDevice* device);
bool direct_attention_plane(uint64_t width, uint64_t heads, uint64_t batch, size_t scalar_bytes, unsigned pack);
AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed);
bool register_attention_tiles(ncnn::Net& net, AttentionKernels* kernels = nullptr);
}
