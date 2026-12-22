// SPDX-License-Identifier: Apache-2.0
#include "h3adaln.h"
#include "h3adaln_shader.h"
#include "h3_config.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <memory>

namespace h3
{
namespace
{
class H3AdaLN : public ncnn::Layer
{
public:
    explicit H3AdaLN(const ncnn::Pipeline* pipeline) : pipeline_(pipeline)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        part_ = pd.get(0, -1);
        return part_ >= 0 && part_ < 4 ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        const bool gate = part_ & 1;
        if (in.size() != (gate ? 5u : 4u) || out.size() != 1)
            return -1;
        const auto& x = in[0];
        const auto& residual = gate ? in[1] : x;
        const auto& selector = in[in.size() - 3];
        const auto& table = in[in.size() - 2];
        const auto& bias = in.back();
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        for (const auto& value : in)
            if (value.dims != 2 || value.elembits() != 16 || value.buffer_capacity() > limits.maxStorageBufferRange)
                return -1;
        if (x.w != kDiTWidth || residual.w != x.w || residual.h != x.h || residual.elempack != x.elempack
            || selector.h != x.h || selector.elempack != x.elempack || selector.w != table.h * table.elempack
            || table.w != 6 * x.w || bias.w != table.w || bias.h != 1)
            return -1;

        auto& y = out[0];
        y.create_like(x, opt.blob_vkallocator);
        if (y.empty())
            return -100;
        std::vector<ncnn::vk_constant_type> constants(6);
        constants[0].i = x.w;
        constants[1].i = selector.w;
        constants[2].i = x.elempack;
        constants[3].i = table.elempack;
        constants[4].i = part_;
        ncnn::VkMat dispatch;
        dispatch.w = x.w * x.elempack / 4;
        dispatch.c = 1;
        for (int first = 0; first < x.h; first += dispatch.h)
        {
            dispatch.h = std::min<unsigned>(x.h - first, limits.maxComputeWorkGroupCount[1]);
            constants[5].i = first;
            cmd.record_pipeline(pipeline_, { x, residual, selector, table, bias, y }, constants, dispatch);
        }
        return 0;
    }

private:
    int part_ = 0;
    const ncnn::Pipeline* pipeline_;
};

ncnn::Layer* create_adaln(void* userdata)
{
    return new H3AdaLN(static_cast<ncnn::Pipeline*>(userdata));
}
}

std::shared_ptr<ncnn::Pipeline> create_adaln_pipeline(const ncnn::VulkanDevice* device)
{
    const auto& info = device->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    if (limits.maxPerStageDescriptorStorageBuffers < 6 || limits.maxDescriptorSetStorageBuffers < 6)
        return {};

    ncnn::Option opt;
    opt.vulkan_device_index = info.device_index();
    opt.use_vulkan_compute = true;
    opt.use_bf16_storage = info.support_bf16_storage();
    opt.use_bf16_packed = info.support_bf16_packed();
    opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = false;
    std::vector<uint32_t> spirv;
    if (ncnn::compile_spirv_module(adaln_shader, opt, spirv) || spirv.empty())
        return {};

    auto pipeline = std::make_shared<ncnn::Pipeline>(device);
    pipeline->set_local_size_xyz(64, 1, 1);
    if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), {}))
        return {};
    return pipeline;
}

bool register_h3adaln(ncnn::Net& net, ncnn::Pipeline* pipeline)
{
    return !pipeline || net.register_custom_layer("H3AdaLN", create_adaln, nullptr, pipeline) == 0;
}
}
