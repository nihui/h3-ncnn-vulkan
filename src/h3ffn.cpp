// SPDX-License-Identifier: Apache-2.0
#include "h3ffn.h"
#include "cooperative_matrix.h"
#include "h3_config.h"
#include "h3ffn_shaders.h"

#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <modelbin.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

namespace h3
{
bool supports_native_bf16_cooperative_matrix(const ncnn::GpuInfo& info)
{
    return info.support_bf16_storage() && info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix
        && info.support_bf16_cooperative_matrix()
        && info.support_VK_KHR_cooperative_matrix();
}

namespace
{
enum class ProjectionKind
{
    Linear,
    Heads,
    Gate,
    Down,
    Panel,
    Adapter
};

enum class WeightLayout
{
    Rows,
    Channels4,
    Transposed,
    Cooperative
};

struct Projection
{
    std::unique_ptr<ncnn::Pipeline> pipeline;
    std::unique_ptr<ncnn::Pipeline> pack_a;
    int tile_m = 0, tile_n = 0;
    int fragment_m = 0, fragment_n = 0, fragment_k = 0;
    int sg_m = 0, sg_n = 0;
    WeightLayout layout = WeightLayout::Channels4;
    bool scaled_fp16 = false;
    bool packed_a = false;
    bool direct_heads = false;
    bool cm2 = false;
};

// Each cooperative workgroup reads a complete weight panel, including the last one.
int packed_columns(int n, int tile_n)
{
    if (n <= 0 || tile_n <= 0)
        return 0;
    const int64_t padded = ((int64_t(n) + tile_n - 1) / tile_n) * tile_n;
    return padded <= std::numeric_limits<int>::max() ? static_cast<int>(padded) : 0;
}

bool full_subgroup(const ncnn::GpuInfo& info, int sg)
{
    // SPIR-V 1.6 guarantees full subgroups with a fixed width dividing local_size_x.
    return sg && info.queryMaintenance4Features().maintenance4 && supports_subgroup_size(info, sg);
}

struct CooperativeTile
{
    int m = 0, n = 0, k = 0, subgroup_size = 0;
    bool packed_a = false;
    bool cm2 = false;
    bool shared_b = false;
    bool scaled_fp16 = false;
    static constexpr int sg_k = 2;
    int sg_m = 2, sg_n = 2;
    int wg_m = 2, wg_n = 2;
};

bool cooperative_tile(CooperativeTile& tile, const CooperativeMatrixShape& shape, const ncnn::VulkanDevice* device,
    const ncnn::Option& opt, int rows, int k, int n, ProjectionKind kind, bool live, bool allow_scaled_fp16, bool allow_packed_a)
{
    const auto& info = device->info;
    const bool native_bf16 = opt.use_bf16_storage && supports_native_bf16_cooperative_matrix(info);
    const auto& limits = info.physicalDeviceProperties().limits;
    const bool gate = kind == ProjectionKind::Gate;
    const bool linear = kind == ProjectionKind::Linear || kind == ProjectionKind::Heads;
    tile.scaled_fp16 = allow_scaled_fp16 && (gate || linear) && !native_bf16 && !live
        && (opt.use_bf16_storage || opt.use_bf16_packed) && info.support_fp16_arithmetic()
        && info.support_cooperative_matrix() && (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_BASIC_BIT)
        && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128
        && limits.maxComputeWorkGroupCount[0] && limits.maxComputeWorkGroupCount[1]
        && limits.maxPerStageDescriptorStorageBuffers >= 6 && limits.maxDescriptorSetStorageBuffers >= 6;
    // Live LoRA projections keep the existing BF16 epilogue.
    if (!opt.use_cooperative_matrix || (!native_bf16 && !tile.scaled_fp16) || (native_bf16 && info.vendor_id() == 0x5143)
        || !(info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) || n < 64)
        return false;

    tile.m = shape.m;
    tile.n = shape.n;
    tile.k = shape.k;
    tile.subgroup_size = shape.subgroup;
    if (tile.m % 4 || tile.n % 4 || tile.k % 4 || kDiTHeadWidth % tile.n || k % tile.k || (k / tile.k) % tile.sg_k)
        return false;
    // limit the number of accumulator elements per lane on narrower subgroups
    const bool unroll = uint64_t(tile.m) * tile.n <= 8ull * shape.subgroup;
    if (tile.scaled_fp16 && unroll && rows >= 1024)
    {
        if (linear)
        {
            // reuse A across twice as many columns with one accumulator per output
            tile.sg_n = 4;
            tile.wg_n = 1;
        }
        else if (tile.subgroup_size == 32)
            tile.wg_m = tile.wg_n = 1;
    }
    const bool native_pack = native_bf16
        && limits.maxComputeWorkGroupInvocations >= 128 && limits.maxComputeWorkGroupSize[0] >= 128;

    if (linear && native_pack && allow_packed_a && !live && rows >= 1024 && info.vendor_id() == 0x1002)
        tile.wg_n = 1;
    const int sg = tile.subgroup_size;
    const bool fixed = int(info.min_subgroup_size()) == sg && int(info.max_subgroup_size()) == sg;
    const bool legacy_nv = tile.scaled_fp16 && !info.support_VK_KHR_cooperative_matrix()
        && info.support_VK_NV_cooperative_matrix() && fixed;
    if (!full_subgroup(info, sg) && !legacy_nv)
        return false;
    const auto max_groups = std::min({ limits.maxComputeWorkGroupInvocations / shape.subgroup,
        limits.maxComputeWorkGroupSize[0] / shape.subgroup, info.max_compute_workgroup_subgroups() });
    if (!max_groups)
        return false;
    if (max_groups < 4)
        tile.wg_n = 1;
    if (max_groups < 2)
        tile.wg_m = 1;

    // reuse each weight fragment across more rows, keeping two accumulators per gated column
    if (native_pack && unroll && !live && allow_packed_a && rows >= 1024)
    {
        tile.sg_m = 4;
        if (!gate && n % 128 == 0)
            tile.sg_n = 4;
    }

    // shrink the workgroup before giving up on a supported matrix shape
    for (;;)
    {
        const int groups = tile.wg_m * tile.wg_n;
        const uint64_t a_bytes = uint64_t(tile.m) * tile.k * 2 * tile.sg_m * tile.wg_m * tile.sg_k;
        const uint64_t scale_ranges = (info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? 16 * groups : 0;
        const uint64_t scale_bytes = tile.scaled_fp16
            ? 4 * (tile.m * tile.sg_m * tile.wg_m + (gate ? 2 : 1) * tile.n * tile.sg_n * tile.wg_n + 1) + scale_ranges : 0;
        const uint64_t out_bytes = uint64_t(tile.m) * tile.n * groups * 4 * (gate ? 2 : 1) + scale_bytes;
        const uint64_t b_bytes = uint64_t(tile.n) * tile.k * 2 * tile.sg_n * tile.wg_n * tile.sg_k * (gate ? 2 : 1);
        const int columns = packed_columns(n, tile.n * tile.sg_n * tile.wg_n);
        const uint64_t elements = uint64_t(k) * columns * (gate ? 2 : 1);
        const int alignment = tile.m * tile.sg_m * tile.wg_m;
        const uint64_t padded_rows = (uint64_t(rows) + alignment - 1) / alignment * alignment;
        const bool pack_fits = padded_rows * k * 2 <= limits.maxStorageBufferRange;
        const bool pack_down = info.vendor_id() == 0x1002 && out_bytes + b_bytes <= limits.maxComputeSharedMemorySize;
        tile.packed_a = !live && allow_packed_a && pack_fits && (tile.scaled_fp16 || (native_pack && (gate || linear || pack_down)));
        const uint64_t shared_bytes = out_bytes + (tile.packed_a ? 0 : a_bytes);
        tile.shared_b = shared_bytes + b_bytes <= limits.maxComputeSharedMemorySize
            && !(linear && tile.packed_a && native_bf16 && tile.wg_n == 1);
        if (shared_bytes <= limits.maxComputeSharedMemorySize && (!tile.scaled_fp16 || (tile.packed_a && tile.shared_b))
            && columns && elements <= std::numeric_limits<int>::max() && elements * 2 <= limits.maxStorageBufferRange)
            return true;

        if (tile.wg_n > 1)
            tile.wg_n /= 2;
        else if (tile.wg_m > 1)
            tile.wg_m /= 2;
        else
            return false;
    }
}

bool cooperative_tile_cm2(CooperativeTile& tile, const ncnn::GpuInfo& info, int rows, int k, int n, ProjectionKind kind)
{
    if (!info.support_VK_NV_cooperative_matrix2() || !supports_native_bf16_cooperative_matrix(info)
        || !full_subgroup(info, 32) || info.max_compute_workgroup_subgroups() < 4)
        return false;

    // the gate writes the packed panels consumed directly by the down projection
    if (kind == ProjectionKind::Down || kind == ProjectionKind::Adapter || rows < 1024 || k % 64)
        return false;
    const bool gate = kind == ProjectionKind::Gate;
    const int columns = gate ? 64 : 128;
    const auto& limits = info.physicalDeviceProperties().limits;
    const uint64_t padded_rows = (uint64_t(rows) + 127) / 128 * 128;
    const uint64_t elements = uint64_t(k) * n * (gate ? 2 : 1);
    if (n % columns || elements > std::numeric_limits<int>::max() || elements * 2 > limits.maxStorageBufferRange
        || padded_rows * k * 2 > limits.maxStorageBufferRange)
        return false;
    const auto& features = info.queryCooperativeMatrix2FeaturesNV();
    const auto& props = info.queryCooperativeMatrix2PropertiesNV();
    if (!features.cooperativeMatrixWorkgroupScope || !features.cooperativeMatrixFlexibleDimensions
        || !features.cooperativeMatrixPerElementOperations || !features.cooperativeMatrixTensorAddressing
        || (gate && !features.cooperativeMatrixConversions)
        || props.cooperativeMatrixWorkgroupScopeMaxWorkgroupSize < 128
        || props.cooperativeMatrixFlexibleDimensionsMaxDimension < 128)
        return false;
    for (const auto& p : info.queryCooperativeMatrixFlexibleDimensionsSubPropertiesNV())
    {
        if (p.scope == VK_SCOPE_WORKGROUP_KHR && p.workgroupInvocations == 128 && !p.saturatingAccumulation
            && p.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
            && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
            && p.MGranularity && p.NGranularity && p.KGranularity
            && columns % p.MGranularity == 0 && 128 % p.NGranularity == 0 && 16 % p.KGranularity == 0)
        {
            tile.m = 128;
            tile.n = columns;
            tile.k = 16;
            tile.subgroup_size = 32;
            tile.sg_m = tile.sg_n = 1;
            tile.wg_m = tile.wg_n = 1;
            tile.cm2 = true;
            tile.packed_a = gate || kind == ProjectionKind::Linear;
            return true;
        }
    }
    return false;
}

struct FfnShaders
{
    std::map<const char*, std::vector<uint32_t>> modules[2];

    const std::vector<uint32_t>& compile(const char* shader, const ncnn::Option& opt)
    {
        auto [entry, fresh] = modules[opt.use_shader_local_memory].try_emplace(shader);
        auto& spirv = entry->second;
        if (fresh && ncnn::compile_spirv_module(shader, opt, spirv))
            spirv.clear();
        return spirv;
    }
};

bool create_projection(Projection& projection, FfnShaders& shaders, const std::vector<CooperativeMatrixShape>& shapes,
    const ncnn::VulkanDevice* device, const ncnn::Option& opt,
    int rows, int k, int n, ProjectionKind kind, bool live, bool allow_scaled_fp16, bool allow_packed_a)
{
    const bool gate = kind == ProjectionKind::Gate;
    const bool heads = kind == ProjectionKind::Heads;
    auto options = opt;
    options.vulkan_device_index = device->info.device_index();
    const auto& info = device->info;
    const auto& limits = info.physicalDeviceProperties().limits;
    const auto compile = [&](const char* shader, int lx, int ly, int sg, int bm, int bn, WeightLayout layout,
                             const std::vector<ncnn::vk_specialization_type>& specs = {}, const CooperativeTile& tile = {})
    {
        if (unsigned(lx) > limits.maxComputeWorkGroupSize[0] || unsigned(ly) > limits.maxComputeWorkGroupSize[1]
            || unsigned(lx * ly) > limits.maxComputeWorkGroupInvocations)
            return false;
        auto shader_options = options;
        if (layout == WeightLayout::Cooperative)
            shader_options.use_shader_local_memory = tile.shared_b;
        const auto& spirv = shaders.compile(shader, shader_options);
        if (spirv.empty())
            return false;
        auto pipeline = std::make_unique<ncnn::Pipeline>(device);
        if (sg)
            pipeline->set_subgroup_size(sg);
        pipeline->set_local_size_xyz(lx, ly, 1);
        if (pipeline->local_size_x() != unsigned(lx) || pipeline->local_size_y() != unsigned(ly) || pipeline->local_size_z() != 1)
            return false;
        if (pipeline->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs)
            || pipeline->shader_info().binding_count != (tile.scaled_fp16 ? 6 : live ? 5 : 3)
            || pipeline->shader_info().push_constant_count != (live ? 9 : 7))
            return false;
        projection.scaled_fp16 = tile.scaled_fp16;
        projection.direct_heads = heads;
        projection.cm2 = tile.cm2;
        projection.packed_a = tile.packed_a;
        projection.pipeline = std::move(pipeline);
        projection.tile_m = bm;
        projection.tile_n = bn;
        projection.layout = layout;
        projection.sg_m = tile.sg_m;
        projection.sg_n = tile.sg_n;
        projection.fragment_m = tile.m;
        projection.fragment_n = tile.n;
        projection.fragment_k = tile.k;
        return true;
    };

    CooperativeTile workgroup;
    if (opt.use_cooperative_matrix && opt.use_bf16_storage && allow_packed_a && !live
        && cooperative_tile_cm2(workgroup, info, rows, k, n, kind))
    {
        std::vector<ncnn::vk_specialization_type> specs(1);
        specs[0].u32 = heads ? kDiTHeadWidth : 0;
        if (compile(ffn_cm2_shaders[gate], 128, 1, workgroup.subgroup_size, workgroup.m, workgroup.n,
                WeightLayout::Cooperative, specs, workgroup))
            return true;
    }

    for (const auto& shape : shapes)
    {
        CooperativeTile tile;
        if (!cooperative_tile(tile, shape, device, opt, rows, k, n, kind, live, allow_scaled_fp16, allow_packed_a))
            continue;

        std::vector<ncnn::vk_specialization_type> specs(9);
        specs[0].u32 = tile.m;
        specs[1].u32 = tile.n;
        specs[2].u32 = tile.k;
        specs[3].u32 = tile.subgroup_size;
        specs[4].u32 = tile.sg_m;
        specs[5].u32 = tile.sg_n;
        specs[6].u32 = tile.sg_k;
        specs[7].u32 = tile.wg_m;
        specs[8].u32 = tile.wg_n;
        const char* shader = ffn_cm_shaders[gate][live];
        if (tile.scaled_fp16)
            shader = ffn_bf16s_cm_shaders[gate][tile.wg_m == 1 && tile.wg_n == 1];
        else if (tile.packed_a)
            shader = ffn_cm_packed_a_shaders[gate];
        if (compile(shader, tile.subgroup_size * tile.wg_m * tile.wg_n, 1, tile.subgroup_size,
            tile.m * tile.sg_m * tile.wg_m, tile.n * tile.sg_n * tile.wg_n, WeightLayout::Cooperative, specs, tile))
            return true;
    }

    const int sg = info.subgroup_size();
    if (options.use_shader_local_memory && sg <= 64 && limits.maxComputeSharedMemorySize >= (gate ? 3u : 2u) * 8 * 33 * 8
        && compile(ffn_shaders[gate][live], 8, 8, 0, 32, 32, WeightLayout::Channels4))
        return true;
    options.use_shader_local_memory = false;
    const auto required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    const bool shuffle = info.vendor_id() != 0x5143 || info.queryMaintenance4Features().maintenance4;
    if (options.use_subgroup_ops && shuffle && (!options.use_bf16_storage || full_subgroup(info, sg))
        && sg >= 4 && sg <= 128 && !(sg & (sg - 1))
        && (info.querySubgroupProperties().supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)
        && (info.support_subgroup_ops() & required) == required)
    {
        const int groups_m = sg >= 128 ? 16 : sg >= 32 ? 8 : sg >= 8 ? 4 : 2;
        const int groups_n = sg / groups_m;
        std::vector<ncnn::vk_specialization_type> specs(3);
        specs[0].u32 = sg;
        specs[1].u32 = full_subgroup(info, sg);
        specs[2].u32 = groups_m;
        if (compile(ffn_sg_shaders[gate][live], sg, 1, sg, groups_m * 4, groups_n * 4, WeightLayout::Channels4, specs))
            return true;
    }
    // keep eight rows and cover at least one subgroup in the direct kernel
    const int lx = std::max(8, sg / 8);
    return compile(ffn_shaders[gate][live], lx, 8, 0, 32, lx * 4, WeightLayout::Transposed);
}

std::unique_ptr<ncnn::Pipeline> create_pack_a_pipeline(const Projection& projection, FfnShaders& shaders,
    const ncnn::VulkanDevice* device, const ncnn::Option& opt, int k, int head_width = 0)
{
    auto options = opt;
    const auto& info = device->info;
    options.vulkan_device_index = info.device_index();
    auto convert = std::make_unique<ncnn::Pipeline>(device);
    const auto& limits = info.physicalDeviceProperties().limits;
    const bool scaled = projection.scaled_fp16;
    const bool subgroup_reduction = info.support_subgroup_ops() & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    const unsigned min_local_size = std::max(4u, info.min_subgroup_size());
    unsigned pack_local_size = scaled && subgroup_reduction && limits.maxComputeWorkGroupSize[0] >= 256
        && limits.maxComputeWorkGroupInvocations >= 256
        && info.max_compute_workgroup_subgroups() >= 256 / min_local_size ? 256 : 128;
    while (scaled && pack_local_size > min_local_size && unsigned(k) <= pack_local_size * 2)
        pack_local_size /= 2;
    unsigned pack_reduce_size = pack_local_size;
    if (scaled && subgroup_reduction && info.support_VK_EXT_subgroup_size_control())
        pack_reduce_size = std::min(pack_local_size, info.max_compute_workgroup_subgroups());
    convert->set_local_size_xyz(pack_local_size, 1, 1);
    if (convert->local_size_x() != pack_local_size || convert->local_size_y() != 1 || convert->local_size_z() != 1)
        return {};
    std::vector<ncnn::vk_specialization_type> specs(scaled ? 8 : 7);
    specs[0].u32 = projection.fragment_m;
    specs[1].u32 = projection.fragment_k;
    specs[2].u32 = projection.sg_m;
    specs[3].u32 = CooperativeTile::sg_k;
    specs[4].u32 = projection.tile_m / (projection.fragment_m * projection.sg_m);
    specs[5].u32 = pack_local_size;
    specs[6].u32 = scaled ? pack_reduce_size : head_width;
    if (scaled)
        specs[7].u32 = head_width;
    const char* shader = scaled ? ffn_convert_fp16_shader : ffn_pack_bf16_shader;
    const auto& spirv = shaders.compile(shader, options);
    if (spirv.empty() || convert->create(spirv.data(), spirv.size() * sizeof(uint32_t), specs))
        return {};
    return convert;
}
}

// share the selected pipelines between memory planning and all transformer blocks
struct FfnKernels
{
    const ncnn::VulkanDevice* device;
    ncnn::Option opt;
    bool scaled_fp16;
    FfnShaders shaders;
    std::vector<CooperativeMatrixShape> shapes;
    std::map<std::tuple<int, int, int, ProjectionKind, bool>, Projection> projections;

    const Projection& get(int rows, int k, int n, ProjectionKind kind, bool live)
    {
        auto [entry, fresh] = projections.try_emplace(std::make_tuple(rows, k, n, kind, live));
        auto& projection = entry->second;
        if (!fresh)
            return projection;

        const bool pack = kind != ProjectionKind::Adapter;
        if (create_projection(projection, shaders, shapes, device, opt, rows, k, n, kind, live, scaled_fp16 && pack, pack) && projection.packed_a)
        {
            const int head_width = kind == ProjectionKind::Heads ? kDiTHeadWidth : 0;
            projection.pack_a = create_pack_a_pipeline(projection, shaders, device, opt, k, head_width);
            if (!projection.pack_a)
            {
                projection = {};
                create_projection(projection, shaders, shapes, device, opt, rows, k, n, kind, live, false, false);
            }
        }
        return projection;
    }

    std::pair<const Projection&, const Projection&> ffn(int rows, int width, int hidden, int up_rank, int down_rank)
    {
        const auto& up = get(rows, width, hidden, ProjectionKind::Gate, up_rank != 0);
        const auto kind = up.cm2 && !down_rank ? ProjectionKind::Panel : ProjectionKind::Down;
        return { up, get(rows, hidden, width, kind, down_rank != 0) };
    }

    const Projection& linear(int rows, int k, int n, bool heads)
    {
        return get(rows, k, n, heads ? ProjectionKind::Heads : ProjectionKind::Linear, false);
    }
};

namespace
{
struct Weight
{
    ncnn::Mat host;
    ncnn::VkMat device, scales_device;
    ncnn::Mat scales;
    int packed_columns = 0;
    int fragment_n = 0, fragment_k = 0;
    WeightLayout layout = WeightLayout::Rows;
};

bool load_weight(Weight& weight, const ncnn::ModelBin& mb, int k, int n, bool scaled_fp16 = false, int threads = 1)
{
    if (k <= 0 || n <= 0 || uint64_t(k) * n > std::numeric_limits<int>::max())
        return false;
    const auto source = mb.load(k * n, 0);
    if (source.empty() || source.elembits() != 32)
        return false;
    weight.layout = WeightLayout::Rows;
    if (scaled_fp16)
    {
        weight.host.create(source.w, size_t(2u));
        if (weight.host.empty())
            return false;
        const float* src = source;
        unsigned short* dst = weight.host;
        // use the same bf16 rounding as ncnn's scaled gemm
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
        for (int i = 0; i < source.w; i++)
            dst[i] = ncnn::float32_to_bfloat16(src[i]);
    }
    else
        ncnn::cast_float32_to_bfloat16(source, weight.host);
    return !weight.host.empty();
}

bool prepare_weight(Weight& weight, const Projection& projection, int k, int n, int padded_n, bool gate, int threads)
{
    const int banks = gate ? 2 : 1;
    if (k <= 0 || n <= 0 || padded_n < n || padded_n % 4)
        return false;
    if (projection.layout == WeightLayout::Cooperative)
    {
        const int fn = projection.fragment_n, fk = projection.fragment_k;
        if (fn <= 0 || fn > 128 || kDiTHeadWidth % fn || fk <= 0 || k % fk
            || projection.tile_n % (fn * projection.sg_n))
            return false;
        padded_n = packed_columns(padded_n, projection.tile_n);
    }
    const uint64_t elements = uint64_t(banks) * k * padded_n;
    if (!padded_n || elements > std::numeric_limits<int>::max())
        return false;
    if (weight.layout != WeightLayout::Rows)
        return weight.layout == projection.layout && weight.fragment_n == projection.fragment_n
            && weight.fragment_k == projection.fragment_k && weight.packed_columns == padded_n
            && projection.scaled_fp16 == !weight.scales.empty();
    if (weight.host.w != banks * k * n)
        return false;
    ncnn::Mat packed(banks * k * padded_n, size_t(2u));
    if (packed.empty())
        return false;
    const unsigned short* src = weight.host;
    unsigned short* dst = packed;
    constexpr int unscaled = 256;
    const int* scales = nullptr;
    if (projection.scaled_fp16)
    {
        weight.scales.create(banks * padded_n, size_t(4u));
        if (weight.scales.empty())
            return false;
        int* column_scales = weight.scales;
        scales = column_scales;
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
        for (int row = 0; row < banks * padded_n; row++)
        {
            const int bank = row / padded_n;
            const int col = row % padded_n;
            int emin = 255;
            int emax = 0;
            if (col < n)
            {
                const size_t offset = size_t(bank * n + col) * k;
                for (int j = 0; j < k; j++)
                {
                    const int magnitude = src[offset + j] & 0x7fff;
                    const int exponent = magnitude >> 7;
                    if (magnitude)
                        emin = std::min(emin, exponent);
                    emax = std::max(emax, exponent);
                }
            }
            const int scale = emax ? std::max(emax - 127 - 15, -112) : 0;
            // keep the original bf16 column when it cannot be scaled exactly
            column_scales[row] = emin - 127 - scale >= -14 ? scale : unscaled;
        }
    }
    if (projection.layout == WeightLayout::Cooperative)
    {
        const int fn = projection.fragment_n, fk = projection.fragment_k;
        const int bn = projection.tile_n;
        // pack one N workgroup per panel, with up and gate adjacent at each K step
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
        for (int col = 0; col < padded_n; col += bn)
        {
            auto* panel = dst + size_t(col) * k * banks;
            for (int kb = 0; kb < k; kb += fk)
                for (int bank = 0; bank < banks; bank++)
                    for (int nb = 0; nb < bn; nb += fn)
                        for (int i = 0; i < fk; i++)
                            for (int j = 0; j < fn; j++)
                            {
                                const int out = col + nb + j;
                                unsigned short value = 0;
                                if (out < n)
                                {
                                    value = src[size_t(bank * n + out) * k + kb + i];
                                    if (projection.scaled_fp16 && (value & 0x7fff))
                                    {
                                        const int scale = scales[bank * padded_n + out];
                                        if (scale != unscaled)
                                        {
                                            const int exponent = ((value >> 7) & 255) - 127 - scale + 15;
                                            value = (value & 0x8000) | (exponent << 10) | ((value & 127) << 3);
                                        }
                                    }
                                }
                                *panel++ = value;
                            }
        }
    }
    else
    {
        for (int bank = 0; bank < banks; bank++)
        {
            const unsigned short* in_bank = src + size_t(bank) * n * k;
            auto* out = dst + size_t(bank) * padded_n * k;
            const auto pack4 = [&](int col, int kb, int end, unsigned short* row, int stride)
            {
                if (col + 4 <= n)
                {
                    const unsigned short* in = in_bank + size_t(col) * k;
                    for (int i = kb; i < end; i++)
                        for (int j = 0; j < 4; j++)
                            row[size_t(i - kb) * stride + j] = in[size_t(j) * k + i];
                }
                else
                {
                    for (int i = kb; i < end; i++)
                        for (int j = 0; j < 4; j++)
                            row[size_t(i - kb) * stride + j] = col + j < n ? in_bank[size_t(col + j) * k + i] : 0;
                }
            };
            if (projection.layout == WeightLayout::Channels4)
            {
                // Shared and subgroup kernels read four channels per K position.
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
                for (int col = 0; col < padded_n; col += 4)
                    pack4(col, 0, k, out + size_t(col) * k, 4);
            }
            else
            {
                // Transpose in cache-sized blocks for the direct shader's contiguous N loads.
                constexpr int block = 128;
#if _OPENMP
#pragma omp parallel for num_threads(threads)
#endif
                for (int kb = 0; kb < k; kb += block)
                    for (int nb = 0; nb < padded_n; nb += block)
                        for (int col = nb; col < std::min(nb + block, padded_n); col += 4)
                            pack4(col, kb, std::min(kb + block, k), out + size_t(kb) * padded_n + col, padded_n);
            }
        }
    }
    weight.layout = projection.layout;
    weight.fragment_n = projection.fragment_n;
    weight.fragment_k = projection.fragment_k;
    weight.packed_columns = padded_n;
    weight.host = packed;
    return true;
}

// The live epilogue reads four consecutive rank coefficients of a channel.
bool pad_adapter_rows(Weight& weight, int rank, int channels)
{
    const int stride = (rank + 3) / 4 * 4;
    if (uint64_t(stride) * channels > std::numeric_limits<int>::max())
        return false;
    if (weight.host.w == stride * channels)
        return true;
    if (weight.host.w != rank * channels)
        return false;
    ncnn::Mat packed(stride * channels, size_t(2u));
    if (packed.empty())
        return false;
    const unsigned short* src = weight.host;
    unsigned short* dst = packed;
    for (int i = 0; i < channels; i++)
    {
        std::copy_n(src + size_t(i) * rank, rank, dst);
        std::fill_n(dst + rank, stride - rank, 0);
        dst += stride;
    }
    weight.host = packed;
    return true;
}

// Keep the allocation alive and bind only the addressed rows of this matrix.
ncnn::VkMat row_view(const ncnn::VkMat& matrix, int first, int count)
{
    auto view = matrix;
    view.offset += size_t(first / matrix.elempack) * matrix.w * matrix.elemsize;
    view.h = count / matrix.elempack;
    view.cstep = size_t(view.w) * view.h;
    view.nstep = view.cstep;
    return view;
}

bool valid_bindings(const std::vector<ncnn::VkMat>& bindings, const VkPhysicalDeviceLimits& limits)
{
    for (const auto& buffer : bindings)
        if (buffer.empty() || buffer.buffer_capacity() > limits.maxStorageBufferRange
            || buffer.buffer_offset() % limits.minStorageBufferOffsetAlignment)
            return false;
    return true;
}

bool dispatch(const Projection& projection, const std::vector<ncnn::VkMat>& bindings, int k, int n,
    int rows, int in_pack, int out_pack, int rank, float scale, ncnn::VkCompute& cmd,
    const VkPhysicalDeviceLimits& limits, bool panel_output = false)
{
    if (!valid_bindings(bindings, limits))
        return false;
    const int gx = (n - 1) / projection.tile_n + 1;
    const int gy = (rows - 1) / projection.tile_m + 1;
    if (unsigned(gx) > limits.maxComputeWorkGroupCount[0] || unsigned(gy) > limits.maxComputeWorkGroupCount[1]
        || uint64_t(gx) * projection.pipeline->local_size_x() > std::numeric_limits<int>::max()
        || uint64_t(gy) * projection.pipeline->local_size_y() > std::numeric_limits<int>::max())
        return false;
    ncnn::VkMat dispatcher;
    dispatcher.w = gx * projection.pipeline->local_size_x();
    dispatcher.h = gy * projection.pipeline->local_size_y();
    dispatcher.c = 1;
    std::vector<ncnn::vk_constant_type> constants(rank ? 9 : 7);
    constants[0].i = k;
    constants[1].i = n;
    constants[2].i = rows;
    constants[3].i = projection.direct_heads ? kDiTHeadWidth : 0;
    constants[4].i = panel_output;
    constants[5].i = in_pack;
    constants[6].i = out_pack;
    if (rank)
    {
        constants[7].i = rank;
        constants[8].f = scale;
    }
    cmd.record_pipeline(projection.pipeline.get(), bindings, constants, dispatcher);
    return true;
}

bool pack_activation(const ncnn::Pipeline* pipeline, const ncnn::VkMat& src, const ncnn::VkMat& activation,
    const ncnn::VkMat& scales, int k, int count, int in_pack, ncnn::VkCompute& cmd, const VkPhysicalDeviceLimits& limits)
{
    const unsigned local_size = pipeline->local_size_x();
    const uint64_t rows = activation.h / 4;
    const uint64_t groups = scales.empty() ? (rows * k + local_size - 1) / local_size : rows;
    const int groups_x = int(std::min<uint64_t>({ groups, limits.maxComputeWorkGroupCount[0],
        std::numeric_limits<int>::max() / local_size }));
    const uint64_t groups_y = (groups - 1) / groups_x + 1;
    if (groups_y > std::numeric_limits<int>::max() || groups_y > limits.maxComputeWorkGroupCount[1])
        return false;
    std::vector<ncnn::vk_constant_type> constants(3);
    constants[0].i = k;
    constants[1].i = count;
    constants[2].i = in_pack;
    ncnn::VkMat dispatcher;
    dispatcher.w = groups_x * local_size;
    dispatcher.h = groups_y;
    dispatcher.c = 1;
    std::vector<ncnn::VkMat> pack_bindings = { src, activation };
    if (!scales.empty())
        pack_bindings.push_back(scales);
    if (!valid_bindings(pack_bindings, limits))
        return false;
    cmd.record_pipeline(pipeline, pack_bindings, constants, dispatcher);
    return true;
}

int upload_weight(Weight& weight, ncnn::VkTransfer& cmd, const ncnn::Option& opt, uint32_t limit)
{
    if (weight.host.empty() || weight.host.total() * weight.host.elemsize > limit)
        return -1;
    cmd.record_upload(weight.host, weight.device, opt);
    if (weight.device.empty() || weight.device.elembits() != 16)
        return -100;
    if (opt.lightmode)
        weight.host.release();
    if (!weight.scales.empty())
    {
        auto scale_opt = opt;
        scale_opt.use_bf16_storage = scale_opt.use_bf16_packed = false;
        cmd.record_upload(weight.scales, weight.scales_device, scale_opt);
        if (weight.scales_device.empty() || weight.scales_device.elembits() != 32)
            return -100;
        if (opt.lightmode)
            weight.scales.release();
    }
    return 0;
}

class H3Linear : public ncnn::Layer
{
public:
    explicit H3Linear(FfnKernels& kernels) : kernels_(kernels)
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        rows_ = pd.get(0, 0);
        heads_ = pd.get(1, 0) != 0;
        n_ = pd.get(8, 0);
        k_ = pd.get(9, 0);
        return rows_ > 0 && n_ > 0 && k_ > 0 && n_ % 4 == 0 && k_ % 4 == 0 ? 0 : -1;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        if (!vkdev)
            return -1;
        projection_ = &kernels_.linear(rows_, k_, n_, heads_);
        if (!projection_->pipeline)
            return -1;
        return load_weight(weight_, mb, k_, n_, projection_->scaled_fp16, std::clamp(kernels_.opt.num_threads, 1, 8)) ? 0 : -100;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        return prepare_weight(weight_, *projection_, k_, n_, n_, false, std::clamp(opt.num_threads, 1, 8)) ? 0 : -100;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        return upload_weight(weight_, cmd, opt, vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange);
    }

    int forward(const ncnn::VkMat& x, ncnn::VkMat& y, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        const bool valid = heads_ ? x.dims == 3 && x.w == kDiTHeadWidth && x.c == kDiTHeads && x.elempack == 1
            && x.cstep == size_t(x.w) * x.h && k_ == x.w * x.c
            : x.dims == 2 && x.w == k_ && (x.elempack == 1 || x.elempack == 4);
        if (!valid || x.n != 1
            || x.elembits() != 16 || x.h <= 0 || x.h > rows_ / x.elempack)
            return -1;
        const int rows = x.h * x.elempack;
        const int pack = rows % 4 == 0 ? 4 : 1;
        y.create(n_, rows / pack, size_t(2 * pack), pack, opt.blob_vkallocator);
        if (y.empty())
            return -100;

        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        std::vector<ncnn::VkMat> bindings = { x, weight_.device, y };
        if (projection_->packed_a)
        {
            const int alignment = projection_->tile_m;
            const int padded = (rows + alignment - 1) / alignment * alignment;
            ncnn::VkMat activation(k_, padded, size_t(2u), 1, opt.workspace_vkallocator);
            ncnn::VkMat scales;
            if (projection_->scaled_fp16)
                scales.create(rows, size_t(4u), opt.workspace_vkallocator);
            if (activation.empty() || (projection_->scaled_fp16 && scales.empty()))
                return -100;
            if (!pack_activation(projection_->pack_a.get(), x, activation, scales, k_, rows, x.elempack, cmd, limits))
                return -1;
            bindings[0] = activation;
            if (projection_->scaled_fp16)
            {
                bindings.push_back(scales);
                bindings.push_back(weight_.scales_device);
                bindings.push_back(x);
            }
        }
        return dispatch(*projection_, bindings, k_, n_, rows, x.elempack, pack, 0, 1.f, cmd, limits) ? 0 : -1;
    }

private:
    FfnKernels& kernels_;
    bool heads_ = false;
    int rows_ = 0, k_ = 0, n_ = 0;
    Weight weight_;
    const Projection* projection_ = nullptr;
};

ncnn::Layer* create_linear(void* userdata)
{
    return new H3Linear(*static_cast<FfnKernels*>(userdata));
}

struct FFNWeights
{
    Weight base, low, high;
    int rank = 0;
    float scale = 1.f;
};

class H3FFN : public ncnn::Layer
{
public:
    explicit H3FFN(FfnKernels& kernels) : kernels_(kernels)
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        width_ = pd.get(0, 0);
        hidden_ = pd.get(1, 0);
        tile_rows_ = pd.get(2, 1024);
        up_.rank = pd.get(3, 0);
        down_.rank = pd.get(4, 0);
        up_.scale = pd.get(5, 1.f);
        down_.scale = pd.get(6, 1.f);
        keep_ = pd.get(7, 3);
        const int imax = std::numeric_limits<int>::max();
        if (width_ <= 0 || hidden_ <= 0 || width_ % 4 || hidden_ % 4 || uint64_t(width_) * hidden_ * 2 > imax
            || tile_rows_ < 4 || keep_ < 0 || keep_ > 3)
            return -1;
        for (const auto* weights : { &up_, &down_ })
            if (weights->rank < 0 || weights->rank > imax - 3 || !std::isfinite(weights->scale))
                return -1;
        return 0;
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        if (!vkdev)
            return -1;
        const int threads = std::clamp(kernels_.opt.num_threads, 1, 8);
        const auto load = [&](FFNWeights& weights, int k, int n, bool scaled_fp16 = false)
        {
            const int rank = weights.rank;
            return load_weight(weights.base, mb, k, n, scaled_fp16, threads)
                && (!rank || (load_weight(weights.low, mb, k, rank)
                    && load_weight(weights.high, mb, rank, n)));
        };
        const auto [up, down] = kernels_.ffn(tile_rows_, width_, hidden_, up_.rank, down_.rank);
        up_projection_ = &up;
        down_projection_ = &down;
        if (!up_projection_->pipeline || !down_projection_->pipeline)
            return -1;
        return load(up_, width_, 2 * hidden_, up_projection_->scaled_fp16) && load(down_, hidden_, width_) ? 0 : -100;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if ((!opt.use_bf16_packed && !opt.use_bf16_storage) || opt.use_fp16_packed || opt.use_fp16_storage || opt.use_fp16_arithmetic)
            return -1;
        const int threads = std::clamp(opt.num_threads, 1, 8);
        for (int i = 0; i < 2; i++)
        {
            auto& weights = i ? down_ : up_;
            const int k = i ? hidden_ : width_;
            const int n = i ? width_ : hidden_;
            if (!prepare_weight(weights.base, i ? *down_projection_ : *up_projection_, k, n, n, i == 0, threads))
                return -100;
            if (weights.rank)
            {
                const int padded_rank = (weights.rank + 3) / 4 * 4;
                low_[i] = &kernels_.get(tile_rows_, k, padded_rank, ProjectionKind::Adapter, false);
                if (!low_[i]->pipeline)
                    return -1;
                if (!prepare_weight(weights.low, *low_[i], k, weights.rank, padded_rank, false, threads)
                    || !pad_adapter_rows(weights.high, weights.rank, i ? width_ : 2 * hidden_))
                    return -100;
            }
        }
        return 0;
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        const auto limit = vkdev->info.physicalDeviceProperties().limits.maxStorageBufferRange;
        for (auto* group : { &up_, &down_ })
        {
            Weight* weights[] = { &group->base, &group->low, &group->high };
            for (int j = 0; j < (group->rank ? 3 : 1); j++)
            {
                auto& weight = *weights[j];
                const int ret = upload_weight(weight, cmd, opt, limit);
                if (ret)
                    return ret;
            }
        }
        return 0;
    }

    int forward(const ncnn::VkMat& x, ncnn::VkMat& result, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (x.empty() || x.dims != 2 || x.w != width_ || x.n != 1 || (x.elempack != 1 && x.elempack != 4)
            || x.elembits() != 16 || x.h <= 0 || x.h > std::numeric_limits<int>::max() / x.elempack)
            return -1;
        const int rows = x.h * x.elempack;
        const int pack = rows % 4 == 0 ? 4 : 1;
        const int max_rank = (std::max(up_.rank, down_.rank) + 3) / 4 * 4;
        const auto& limits = vkdev->info.physicalDeviceProperties().limits;
        const uint64_t max_width = std::max({ width_, hidden_, max_rank });
        const int tile = ffn_tile_rows(rows, tile_rows_, max_width, limits.maxStorageBufferRange);
        if (tile <= 0)
            return -1;
        ncnn::VkMat y(width_, rows / pack, size_t(2 * pack), pack, opt.blob_vkallocator);
        // SwiGLU writes the panels consumed directly by the down projection
        const int alignment = down_projection_->cm2 ? down_projection_->tile_m : 1;
        ncnn::VkMat h(hidden_, (tile + alignment - 1) / alignment * alignment, size_t(2u), 1, opt.workspace_vkallocator);
        ncnn::VkMat low;
        if (max_rank)
            low.create(max_rank, tile, size_t(2u), 1, opt.workspace_vkallocator);
        if (y.empty() || h.empty() || (max_rank && low.empty()))
            return -100;

        // A deferred binding is uploaded on every dispatch. Clone it once for
        // this forward when multiple row tiles and the memory plan justify it.
        auto workspace = opt;
        workspace.blob_vkallocator = opt.workspace_vkallocator;
        ncnn::VkMat weights[2][3];
        ncnn::VkMat weight_scales = up_.base.scales_device;
        for (int i = 0; i < 2; i++)
        {
            const auto& group = i ? down_ : up_;
            const Weight* source[] = { &group.base, &group.low, &group.high };
            for (int j = 0; j < (group.rank ? 3 : 1); j++)
            {
                const auto& src = source[j]->device;
                if (src.empty())
                    return -1;
                if (tile < rows && (keep_ & (1 << i)) && src.data->storage_type != 0)
                    cmd.record_clone(src, weights[i][j], workspace);
                else
                    weights[i][j] = src;
                if (weights[i][j].empty())
                    return -100;
            }
            if (!i && !weight_scales.empty() && tile < rows && (keep_ & 1) && weight_scales.data->storage_type != 0)
            {
                cmd.record_clone(group.base.scales_device, weight_scales, workspace);
                if (weight_scales.empty())
                    return -100;
            }
        }

        ncnn::VkMat converted, scales;
        if (up_projection_->packed_a || down_projection_->packed_a)
        {
            const int width = std::max(up_projection_->packed_a ? width_ : 0, down_projection_->packed_a ? hidden_ : 0);
            const int alignment = std::max(up_projection_->packed_a ? up_projection_->tile_m : 0, down_projection_->packed_a ? down_projection_->tile_m : 0);
            converted.create(width, (tile + alignment - 1) / alignment * alignment,
                size_t(2u), 1, opt.workspace_vkallocator);
            if (up_projection_->scaled_fp16)
                scales.create(tile, size_t(4u), opt.workspace_vkallocator);
            if (converted.empty() || (up_projection_->scaled_fp16 && scales.empty()))
                return -100;
        }

        for (int first = 0; first < rows;)
        {
            const int count = std::min(tile, rows - first);
            const int hidden_pack = count % 4 == 0 ? 4 : 1;
            const auto input = row_view(x, first, count);
            const auto output = row_view(y, first, count);
            for (int i = 0; i < 2; i++)
            {
                const auto& src = i ? h : input;
                const auto& dst = i ? output : h;
                const auto& group = i ? down_ : up_;
                const int k = i ? hidden_ : width_;
                const int n = i ? width_ : hidden_;
                // h is reused as raw storage, its packing follows the current tile
                const int in_pack = i ? hidden_pack : x.elempack;
                if (group.rank && !dispatch(*low_[i], { src, weights[i][1], low }, k,
                    (group.rank + 3) / 4 * 4, count, in_pack, 1, 0, 1.f, cmd, limits))
                    return -1;
                std::vector<ncnn::VkMat> bindings = { src, weights[i][0], dst };
                if (group.rank)
                {
                    bindings.push_back(low);
                    bindings.push_back(weights[i][2]);
                }
                const auto& projection = i ? *down_projection_ : *up_projection_;
                if (projection.packed_a)
                {
                    const int alignment = projection.tile_m;
                    const int padded_rows = (count + alignment - 1) / alignment * alignment;
                    auto activation = converted;
                    activation.w = k;
                    activation = row_view(activation, 0, padded_rows);
                    ncnn::VkMat row_scales;
                    if (projection.scaled_fp16)
                    {
                        row_scales = scales;
                        row_scales.w = count;
                        row_scales.cstep = row_scales.nstep = count;
                        bindings.push_back(row_scales);
                        bindings.push_back(weight_scales);
                        bindings.push_back(src);
                    }
                    if (!pack_activation(projection.pack_a.get(), src, activation, row_scales, k, count, in_pack, cmd, limits))
                        return -1;
                    bindings[0] = activation;
                }
                if (!dispatch(projection, bindings, k, n, count, in_pack, i ? pack : hidden_pack,
                    group.rank, group.scale, cmd, limits, !i && down_projection_->cm2))
                    return -1;
            }
            first += count;
        }
        // bound the work in a submission when both projections use ordinary arithmetic
        if (up_projection_->layout != WeightLayout::Cooperative && down_projection_->layout != WeightLayout::Cooperative
            && (cmd.submit_and_wait() || cmd.reset()))
            return -1;
        result = y;
        return 0;
    }

private:
    FfnKernels& kernels_;
    int width_ = 0, hidden_ = 0, tile_rows_ = 0, keep_ = 0;
    FFNWeights up_, down_;
    const Projection* up_projection_ = nullptr;
    const Projection* down_projection_ = nullptr;
    const Projection* low_[2] = {};
};

ncnn::Layer* create_ffn(void* userdata)
{
    return new H3FFN(*static_cast<FfnKernels*>(userdata));
}
}

std::shared_ptr<FfnKernels> create_ffn_kernels(const ncnn::VulkanDevice* device, bool scaled_fp16)
{
    auto kernels = std::make_shared<FfnKernels>();
    kernels->device = device;
    kernels->scaled_fp16 = scaled_fp16;
    auto& opt = kernels->opt;
    opt.use_vulkan_compute = true;
    opt.use_bf16_packed = device->info.support_bf16_packed();
    opt.use_bf16_storage = device->info.support_bf16_storage();
    opt.use_fp16_packed = opt.use_fp16_storage = opt.use_fp16_arithmetic = false;
    opt.use_shader_local_memory = device->info.prefer_shader_local_memory();
    opt.use_subgroup_ops = device->info.support_subgroup_ops() != 0;
    opt.use_cooperative_matrix = device->info.support_cooperative_matrix();
    const bool native = supports_native_bf16_cooperative_matrix(device->info);
    if (opt.use_cooperative_matrix && (native || scaled_fp16))
        kernels->shapes = cooperative_matrix_shapes(device->info,
            native ? VK_COMPONENT_TYPE_BFLOAT16_KHR : VK_COMPONENT_TYPE_FLOAT16_KHR);
    return kernels;
}

static FfnWeightLayout weight_layout(const Projection& p, int n)
{
    if (!p.pipeline)
        return {};
    const bool cooperative = p.layout == WeightLayout::Cooperative;
    return { cooperative ? packed_columns(n, p.tile_n) : n, p.packed_a ? p.tile_m : 0,
        p.scaled_fp16, 1, cooperative };
}

FfnWeightLayout linear_weight_layout(FfnKernels& kernels, int rows, int k, int n, bool heads)
{
    return weight_layout(kernels.linear(rows, k, n, heads), n);
}

std::array<FfnWeightLayout, 2> ffn_weight_layout(FfnKernels& kernels, int rows, int width, int hidden, int up_rank, int down_rank)
{
    const auto [up, down] = kernels.ffn(rows, width, hidden, up_rank, down_rank);
    std::array<FfnWeightLayout, 2> layouts = { weight_layout(up, hidden), weight_layout(down, width) };
    if (down.cm2)
        layouts[1].hidden_row_alignment = down.tile_m;
    for (int i = 0; i < 2; i++)
    {
        const int rank = i ? down_rank : up_rank;
        if (rank)
        {
            const int stride = (rank + 3) / 4 * 4;
            const auto& low = kernels.get(rows, i ? hidden : width, stride, ProjectionKind::Adapter, false);
            layouts[i].adapter_columns = weight_layout(low, stride).columns;
        }
    }
    return layouts;
}

bool register_h3ffn(ncnn::Net& net, FfnKernels* kernels)
{
    return kernels && net.register_custom_layer("H3FFN", create_ffn, nullptr, kernels) == 0
        && net.register_custom_layer("H3Linear", create_linear, nullptr, kernels) == 0;
}
}
