// SPDX-License-Identifier: Apache-2.0
#include "attention_layout.h"
#include "attention_tiles.h"
#include "h3attention_layout_shader.h"
#include "h3_config.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <climits>

namespace h3
{
void create_attention_layout(AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::Option& opt)
{
    const auto& limits = device->info.physicalDeviceProperties().limits;
    if ((!opt.use_bf16_storage && !opt.use_bf16_packed) || limits.maxComputeWorkGroupInvocations < 64
        || limits.maxComputeWorkGroupSize[0] < 16 || limits.maxComputeWorkGroupSize[1] < 4)
        return;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(attention_layout_shader, opt, spirv) || spirv.empty())
        return;

    for (unsigned mode = CopyHeads; mode <= MergeHeads; mode++)
    {
        auto pipeline = std::make_unique<ncnn::Pipeline>(device);
        std::vector<ncnn::vk_specialization_type> specs(3);
        specs[0].u32 = mode;
        specs[1].u32 = kDiTHeads;
        specs[2].u32 = kDiTHeadWidth;
        pipeline->set_local_size_xyz(16, 4, 1);
        if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
            || pipeline->local_size_x() != 16 || pipeline->local_size_y() != 4 || pipeline->local_size_z() != 1
            || pipeline->shader_info().binding_count != 2 || pipeline->shader_info().push_constant_count != 7)
            return;
        if (mode == MergeHeads)
            kernels.merge = std::move(pipeline);
        else
            (mode ? kernels.permute : kernels.copy_rows) = std::move(pipeline);
    }

    spirv.clear();
    if (ncnn::compile_spirv_module(attention_rope_shader, opt, spirv) || spirv.empty())
        return;
    auto pipeline = std::make_unique<ncnn::Pipeline>(device);
    pipeline->set_local_size_xyz(16, 4, 1);
    std::vector<ncnn::vk_specialization_type> specs(3);
    specs[0].i = kDiTHeads;
    specs[1].i = kDiTHeadWidth;
    specs[2].i = kDiTRotaryWidth;
    if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
        || pipeline->local_size_x() != 16 || pipeline->local_size_y() != 4 || pipeline->local_size_z() != 1
        || pipeline->shader_info().binding_count != 4 || pipeline->shader_info().push_constant_count != 3)
        return;
    kernels.rope = std::move(pipeline);
}

namespace
{
bool layout_tensor(const ncnn::VkMat& x)
{
    return x.dims == 3 && x.n == 1 && (x.elempack == 1 || x.elempack == 4) && x.elemsize == size_t(2 * x.elempack)
        && x.w > 0 && x.h > 0 && x.c > 0 && x.cstep <= INT_MAX && !(x.cstep % 8);
}

bool layout_binding(ncnn::VkMat& x, uint32_t& base, const VkPhysicalDeviceLimits& limits)
{
    if (!x.data || !x.data->buffer || x.offset > x.data->capacity || x.data->offset > SIZE_MAX - x.offset
        || x.nstep > (x.data->capacity - x.offset) / x.elemsize)
        return false;
    const size_t prefix = (x.data->offset + x.offset) % limits.minStorageBufferOffsetAlignment;
    const size_t bytes = x.buffer_capacity();
    if (prefix % 16 || prefix > x.offset || prefix > limits.maxStorageBufferRange || bytes > limits.maxStorageBufferRange - prefix)
        return false;
    base = uint32_t(prefix / 16);
    x.offset -= prefix;
    x.nstep += prefix / x.elemsize;
    return true;
}

int write_layout(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, int mode, const ncnn::VkMat& a,
    int first_row, int rows, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    const bool permute = mode == PermuteHeads;
    const bool merge = mode == MergeHeads;
    const int pack = rows % 4 == 0 ? 4 : 1;
    if (merge)
        out.create(kDiTHeadWidth * kDiTHeads, rows / pack, size_t(2 * pack), pack, opt.blob_vkallocator);
    else
        out.create(kDiTHeadWidth, rows, kDiTHeads, size_t(2), 1, opt.blob_vkallocator);
    if (out.empty())
        return -100;
    const auto& limits = device->info.physicalDeviceProperties().limits;
    ncnn::VkMat dispatch;
    dispatch.w = kDiTHeadWidth / 8;
    dispatch.c = kDiTHeads;

    std::vector<ncnn::VkMat> bindings = { a, out };
    std::vector<ncnn::vk_constant_type> constants(7);
    constants[0].u32 = rows;
    constants[1].u32 = uint32_t(a.cstep);
    constants[2].u32 = uint32_t(out.cstep);
    constants[3].u32 = merge ? pack : a.elempack;
    for (size_t i = 0; i < bindings.size(); i++)
        if (!layout_binding(bindings[i], constants[4 + i].u32, limits))
            return -1;
    if (first_row)
        constants[4].u32 += uint32_t(size_t(first_row) * a.w / 8);
    const auto& pipeline = merge ? kernels.merge : permute ? kernels.permute : kernels.copy_rows;
    const int grid_rows = merge ? rows / pack : permute ? a.c : rows;
    const int max_rows = int(std::min<uint64_t>(uint64_t(limits.maxComputeWorkGroupCount[1]) * 4, INT_MAX));
    for (int y = 0; y < grid_rows; y += dispatch.h)
    {
        dispatch.h = std::min(grid_rows - y, max_rows);
        constants[6].u32 = y;
        cmd.record_pipeline(pipeline.get(), bindings, constants, dispatch);
    }
    return 0;
}

class AttentionLayout : public ncnn::Layer
{
public:
    explicit AttentionLayout(AttentionKernels* kernels) : kernels_(kernels)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        mode_ = pd.get(1, 0);
        return mode_ >= PermuteHeads && mode_ <= RotateHeads && kernels_ && kernels_->pack_keys_values() ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.empty() || out.size() != 1)
            return -1;
        const auto& a = in[0];
        if (mode_ == ViewHeads)
        {
            if (a.dims != 2 || a.n != 1 || a.w != kDiTHeads * kDiTHeadWidth || a.elembits() != 16)
                return -1;
            auto& view = out[0];
            view = a;
            view.dims = 3;
            view.c = a.h;
            view.h = kDiTHeads;
            view.w = kDiTHeadWidth;
            view.cstep = a.w;
            return 0;
        }
        if (!layout_tensor(a))
            return -1;
        if (mode_ == MergeHeads)
        {
            if (a.w != kDiTHeadWidth || a.c != kDiTHeads || a.elempack != 1)
                return -1;
            return write_layout(*kernels_, vkdev, MergeHeads, a, 0, a.h, out[0], cmd, opt);
        }
        if (a.w != kDiTHeadWidth || a.h != kDiTHeads)
            return -1;
        const int rows = a.c * a.elempack;
        if (mode_ == PermuteHeads)
            return write_layout(*kernels_, vkdev, mode_, a, 0, rows, out[0], cmd, opt);

        if (in.size() != 3)
            return -1;
        for (int i = 1; i < 3; i++)
            if (!layout_tensor(in[i]) || in[i].w != kDiTRotaryWidth || in[i].h != rows || in[i].c != 1 || in[i].elempack != 1)
                return -1;
        out[0].create(kDiTHeadWidth, rows, kDiTHeads, size_t(2), 1, opt.blob_vkallocator);
        if (out[0].empty())
            return -100;
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        std::vector<ncnn::VkMat> bindings = { a, in[1], in[2], out[0] };
        for (const auto& x : bindings)
            if (x.buffer_capacity() > limits.maxStorageBufferRange || x.buffer_offset() % limits.minStorageBufferOffsetAlignment)
                return -1;
        ncnn::VkMat dispatch;
        dispatch.w = kDiTHeadWidth / 8;
        dispatch.c = kDiTHeads;
        std::vector<ncnn::vk_constant_type> constants(3);
        constants[0].i = rows;
        constants[1].i = a.elempack;
        const int max_rows = int(std::min<uint64_t>(uint64_t(limits.maxComputeWorkGroupCount[1]) * 4, INT_MAX));
        for (int y = 0; y < a.c; y += dispatch.h)
        {
            dispatch.h = std::min(a.c - y, max_rows);
            constants[2].i = y;
            cmd.record_pipeline(kernels_->rope.get(), bindings, constants, dispatch);
        }
        return 0;
    }

private:
    AttentionKernels* kernels_;
    int mode_ = CopyHeads;
};

ncnn::Layer* create_layout(void* kernels)
{
    return new AttentionLayout(static_cast<AttentionKernels*>(kernels));
}
}

bool store_attention_rows(const AttentionKernels& kernels, const ncnn::VulkanDevice* device, const ncnn::VkMat& input,
    int first, int rows, ncnn::VkMat& out, ncnn::VkCompute& cmd, const ncnn::Option& opt)
{
    return layout_tensor(input) && input.elempack == 1 && input.w == kDiTHeadWidth && input.c == kDiTHeads
        && first >= 0 && rows > 0 && first <= input.h - rows
        && write_layout(kernels, device, CopyHeads, input, first, rows, out, cmd, opt) == 0;
}

bool register_attention_layout(ncnn::Net& net, AttentionKernels* kernels)
{
    return net.register_custom_layer("H3AttentionLayout", create_layout, nullptr, kernels) == 0;
}
}
