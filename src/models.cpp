// SPDX-License-Identifier: Apache-2.0
#include "models.h"
#include "bf16_reader.h"
#include "runtime.h"
#include "lora.h"
#include "reference_kv.h"
#include "attention_tiles.h"
#include "transformer_graph.h"
#include "transformer_tiles.h"
#include "snake.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace h3
{
const char* model_path(Component component)
{
    switch (component)
    {
    case Component::Vision:
        return "vision/vision_encoder";
    case Component::Text:
        return "text_encoder/text_encoder";
    case Component::VideoEncoder:
        return "vae/encoder_spatial";
    case Component::TemporalVideoEncoder:
        return "vae/encoder_temporal";
    case Component::VideoDecoder:
        return "vae/decoder";
    case Component::AudioEncoder:
        return "audio_vae/encoder";
    case Component::AudioDecoder:
        return "audio_vae/decoder";
    case Component::TransformerCore:
        return "transformer/fl2va/transformer-core";
    case Component::ReferenceTransformerCore:
        return "transformer/ref2va/transformer-core";
    case Component::Modulations:
        return "transformer/fl2va/fixed-build/modulations";
    case Component::ReferenceModulations:
        return "transformer/ref2va/fixed-build/modulations";
    case Component::Count:
        break;
    }
    return "";
}

bool model_bf16(Component component)
{
    return component == Component::Text || component == Component::TransformerCore
        || component == Component::ReferenceTransformerCore || component == Component::Modulations
        || component == Component::ReferenceModulations;
}

bool model_subgroup_ops(Component component, const ncnn::VulkanDevice* device)
{
    // On NVIDIA the multi-workgroup reduction avoids long serial GroupNorm reductions on the encoder tiles.
    return component != Component::TemporalVideoEncoder || device->info.vendor_id() != 0x10de;
}

namespace
{
struct VulkanWorkspace
{
    explicit VulkanWorkspace(const ncnn::VulkanDevice* device)
        : blob(device)
        , staging(device)
    {
    }

    ncnn::VkBlobAllocator blob;
    ncnn::VkStagingAllocator staging;
};
}

H3ModelSet::H3ModelSet(std::string& error, const std::string& directory, int gpu, int rough_mode, uint64_t kv_cache_limit)
    : directory_(directory)
    , gpu_(-1)
{
    if (ncnn::create_gpu_instance() != 0)
    {
        error = "failed to initialize Vulkan";
        return;
    }
    if (gpu == -1)
        gpu = ncnn::get_default_gpu_index();
    if (gpu < 0 || gpu >= ncnn::get_gpu_count())
    {
        ncnn::destroy_gpu_instance();
        error = "requested Vulkan device is unavailable";
        return;
    }
    gpu_ = gpu;
    if (kv_cache_limit)
        cache_ = std::make_unique<ReferenceKVCache>(rough_mode, kv_cache_limit);
    attention_ = std::make_unique<AttentionKernels>();
    attention_->cache = cache_.get();
    create_attention_kernels(*attention_, device());
}

H3ModelSet::~H3ModelSet()
{
    release();
    attention_.reset();
    cache_.reset();
    if (gpu_ >= 0)
        ncnn::destroy_gpu_instance();
}

void H3ModelSet::set_memory_plan(MemoryPlan plan)
{
    attention_->unpack_heads = plan.attention_unpack_heads;
    attention_->scaled_heads = plan.attention_scaled_heads;
    attention_->use_scaled_fp16 = plan.scaled_fp16;
    memory_plan_ = std::move(plan);
}

const ncnn::VulkanDevice* H3ModelSet::device() const
{
    return ncnn::get_gpu_device(gpu_);
}

ncnn::Net* H3ModelSet::prepare(std::string& error, Component component)
{
    if (net_ && loaded_ == component)
        return net_.get();
    release();

    auto plan = memory_plan_.stages[static_cast<size_t>(component)].selected;
    MemorySnapshot available;
    const auto replan = [&]()
    {
        query_weight_disk(available);
        plan = replan_stage(error, memory_plan_, component, device(), available);
        if (!error.empty())
            return false;
        std::fprintf(stderr, "replanned %s weights (VRAM %llu, RAM %llu, disk %llu MiB)\n",
            component_name(component), (unsigned long long)(plan.vram_weights / kMiB),
            (unsigned long long)(plan.host_weights / kMiB), (unsigned long long)(plan.disk_weights / kMiB));
        return true;
    };
    if (plan.vram)
    {
        available = query_memory(error, device());
        const bool released = released_;
        released_ = false;
        if (!error.empty())
            return nullptr;
        if (released && !stage_memory_fits(memory_plan_, component, available))
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            available = query_memory(error, device());
            if (!error.empty())
                return nullptr;
        }
        if (plan.disk_weights)
            query_weight_disk(available);

        if (!stage_memory_fits(memory_plan_, component, available) && !replan())
            return nullptr;
    }

    const char* mode = std::getenv("H3_KEEP_BF16");
    bool keep_bf16 = !mode || std::strcmp(mode, "0") != 0;
    for (int attempt = 0; ; attempt++)
    {
        auto net = load(error, component, plan, available, keep_bf16);
        if (!net && weights_)
        {
            // The weight allocator releases its blocks with the net, not with individual layers.
            std::fprintf(stderr, "retrying %s with the standard loader\n", model_path(component));
            keep_bf16 = false;
            error.clear();
            net = load(error, component, plan, available, false);
        }
        if (!net)
            return nullptr;

        const auto after_upload = plan.vram ? query_memory(error, device()) : MemorySnapshot {};
        if (!error.empty())
            return nullptr;
        if (!plan.vram || check_stage_workspace(error, memory_plan_, component, plan, after_upload))
        {
            loaded_ = component;
            net_ = std::move(net);
            return net_.get();
        }
        if (attempt || !plan.vram_weights || after_upload.vram_available >= plan.vram_workspace)
            return nullptr;

        // Preserve the live heap limit while recomputing weight placement and workspace.
        const uint64_t peak = after_upload.device_usage + plan.vram_workspace;
        const uint64_t deficit = after_upload.device_budget
            ? peak - std::min(peak, after_upload.device_budget)
            : plan.vram_workspace - after_upload.vram_available;
        const uint64_t forward = plan.vram_weights + plan.vram_workspace;
        const uint64_t vram = forward - std::min(forward, deficit);
        net.reset();
        error.clear();
        available = query_memory(error, device());
        if (!error.empty())
            return nullptr;
        if (available.vram_available < vram)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            available = query_memory(error, device());
            if (!error.empty())
                return nullptr;
        }
        available.vram_available = std::min(available.vram_available, vram);
        if (!replan())
            return nullptr;
    }
}

std::unique_ptr<ncnn::Net> H3ModelSet::load(std::string& error, Component component, const StageMemory& plan,
    const MemorySnapshot& available, bool keep_bf16)
{
    weights_.reset();
    const bool bf16 = model_bf16(component);
    const std::string path = directory_ + "/" + model_path(component);
    auto net = std::make_unique<ncnn::Net>();
    net->set_vulkan_device(gpu_);
    if ((component == Component::AudioEncoder || component == Component::AudioDecoder) && !register_snake_layer(*net))
    {
        error = "cannot register the audio VAE activations";
        return nullptr;
    }
    net->opt.use_vulkan_compute = true;
    net->opt.use_subgroup_ops = net->opt.use_subgroup_ops && model_subgroup_ops(component, device());
    net->opt.use_fp16_packed = false;
    net->opt.use_fp16_storage = false;
    net->opt.use_fp16_arithmetic = false;
    net->opt.use_bf16_packed = bf16;
    net->opt.use_bf16_storage = bf16;
    net->opt.use_winograd_convolution = false;
    net->opt.use_local_pool_allocator = false;
    if (plan.paged)
    {
        net->opt.use_weights_in_disk = true;
        net->opt.weight_device_memory_limit = static_cast<size_t>(plan.vram_weight_limit);
        net->opt.weight_host_memory_limit = static_cast<size_t>(plan.host_weight_limit);
        if (plan.disk_weights)
            net->set_weight_file_directory(available.disk_directory.c_str());
    }
    const bool transformer = component == Component::TransformerCore || component == Component::ReferenceTransformerCore;
    const char* projection = nullptr;
#if !__BIG_ENDIAN__
    const auto& info = device()->info;
    if (keep_bf16 && bf16 && (transformer || component == Component::Text) && !lora_
        && net->opt.use_cooperative_matrix && info.support_cooperative_matrix()
        && info.vendor_id() != 0x5143 && supports_native_bf16_cooperative_matrix(info))
    {
        weights_ = std::make_unique<Bf16Reader>(*net);
        if (component == Component::Text)
        {
            if (!register_bf16_gemm(*weights_))
                return nullptr;
            projection = "H3Bf16Gemm";
        }
#ifdef H3_PACKED_BF16
        if (transformer)
        {
            if (!register_bf16_packed_gemm(*weights_))
                return nullptr;
            projection = "H3Bf16PackedGemm";
        }
#endif
    }
#endif
    std::fprintf(stderr, "loading %s%s\n", model_path(component), weights_ ? " (direct BF16)" : "");
    const bool rough = cache_ && transformer;
    const std::string param = path + ".ncnn.param";
    int load_result;
    if (transformer || weights_ || (lora_ && lora_->live(component)))
    {
        const auto core = read_memory_graph(error, param);
        if (!core)
            return nullptr;
        auto graph = *core;
        if (transformer)
        {
            auto* attention = memory_plan_.native_attention ? nullptr : attention_.get();
            if (attention && !attention->pipeline(false, attention->unpack_heads))
                attention = nullptr;
            if (!register_transformer_tiles(*net, attention, weights_.get()))
            {
                error = "cannot register transformer tiles";
                return nullptr;
            }
            const bool segmented = attention && attention->supports_segmented(attention->unpack_heads, memory_plan_.scaled_fp16);
            prepare_transformer_graph(error, graph, rough, plan.ffn_rows, plan.ffn_keep_weights, segmented,
                attention && attention->pack_keys_values(), memory_plan_.scaled_fp16);
            if (!error.empty())
                return nullptr;
        }
        if (lora_)
            lora_->add_live_graph(error, component, graph);
        if (!error.empty())
            return nullptr;
        if (rough && !cache_->register_layer(*net))
        {
            error = "cannot register the transformer K/V cache layer";
            return nullptr;
        }
        if (projection)
            select_bf16_projections(graph, projection);
        load_result = net->load_param_mem(graph_param(graph).c_str());
    }
    else
        load_result = net->load_param(param.c_str());
    if (load_result != 0)
    {
        error = "cannot load " + param;
        return nullptr;
    }
    for (const ncnn::Layer* layer : net->layers())
    {
        if (layer->type != "Input" && !layer->support_vulkan)
        {
            error = "Vulkan implementation required for " + layer->type + " " + layer->name;
            return nullptr;
        }
    }
    const auto load_weights = [&](const std::string& file)
    {
        if (lora_)
            return lora_->load_model(error, *net, component, file);
        if (weights_)
        {
            // On a shared heap device weights count against RAM too.
            const uint64_t budget = std::min(memory_plan_.ram_budget, available.ram_available);
            const uint64_t load_ram = plan.load_ram + (available.shared_heap ? plan.vram_weights : 0);
            const uint64_t read_ahead = transformer && plan.paged && budget > load_ram ? budget - load_ram : 0;
            return weights_->load(file.c_str(), read_ahead) == 0;
        }
        return net->load_model(file.c_str()) == 0;
    };
    if (!load_weights(path + ".ncnn.bin"))
    {
        if (error.empty())
            error = "cannot load " + path + ".ncnn.bin";
        return nullptr;
    }

    return net;
}

void H3ModelSet::release()
{
    if (!net_)
        return;

    net_.reset();
    weights_.reset();
    released_ = true;
    if (cache_ && (loaded_ == Component::TransformerCore || loaded_ == Component::ReferenceTransformerCore))
        cache_->clear();
    loaded_ = Component::Count;
}

ncnn::Mat unpack_float32(std::string& error, const ncnn::Mat& value)
{
    ncnn::Mat output;
    if (value.elembits() == 16)
        ncnn::cast_bfloat16_to_float32(value, output);
    else
        output = value;
    if (output.elempack != 1)
    {
        ncnn::Mat unpacked;
        ncnn::convert_packing(output, unpacked, 1);
        output = unpacked;
    }
    if (output.empty() || output.elembits() != 32 || output.elempack != 1)
    {
        error = "expected unpacked FP32 output";
        return {};
    }
    return output;
}

bool run_model(std::string& error, const ncnn::Net& net, const std::vector<ModelInput>& inputs,
    const std::vector<const char*>& names, std::vector<ncnn::Mat>& outputs, bool active_only)
{
    const auto* device = net.vulkan_device();
    VulkanWorkspace workspace(device);
    ncnn::Option raw_upload = net.opt;
    raw_upload.blob_vkallocator = &workspace.blob;
    raw_upload.staging_vkallocator = &workspace.staging;
    raw_upload.use_bf16_packed = false;
    raw_upload.use_bf16_storage = false;
    ncnn::Extractor extractor = net.create_extractor();
    extractor.set_blob_vkallocator(&workspace.blob);
    extractor.set_workspace_vkallocator(&workspace.blob);
    extractor.set_staging_vkallocator(&workspace.staging);

    for (const auto& input : inputs)
    {
        int status;
        if (input.fp32)
        {
            ncnn::VkMat uploaded;
            ncnn::VkCompute command(device);
            command.record_upload(input.value, uploaded, raw_upload);
            status = command.submit_and_wait();
            if (status == 0)
                status = extractor.input(input.name, uploaded);
        }
        else
        {
            status = extractor.input(input.name, input.value);
        }
        if (status != 0)
        {
            error = std::string("cannot bind model input ") + input.name;
            return false;
        }
    }

    if (active_only)
    {
        ncnn::VkMat active;
        ncnn::VkCompute command(device);
        if (extractor.extract("active_modalities", active, command) || active.empty() || command.submit_and_wait()
            || extractor.input("hidden_0", active))
        {
            error = "cannot bind generated video and audio rows for rough mode";
            return false;
        }
    }

    outputs.clear();
    for (const char* name : names)
    {
        ncnn::Mat value;
        if (extractor.extract(name, value) != 0)
        {
            error = std::string("cannot extract model output ") + name;
            return false;
        }
        outputs.push_back(unpack_float32(error, value));
        if (outputs.back().empty())
            return false;
    }
    return true;
}
}
