// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gpu.h>

#include <algorithm>
#include <numeric>
#include <vector>

namespace h3
{
struct CooperativeMatrixShape
{
    uint32_t m, n, k, subgroup;
};

inline bool can_set_subgroup_size(const ncnn::GpuInfo& info)
{
    return info.support_subgroup_size_control()
        && (info.querySubgroupSizeControlProperties().requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
}

inline bool supports_subgroup_size(const ncnn::GpuInfo& info, uint32_t size)
{
    return size >= info.min_subgroup_size() && size <= info.max_subgroup_size()
        && (info.min_subgroup_size() == info.max_subgroup_size() || can_set_subgroup_size(info));
}

inline std::vector<CooperativeMatrixShape> cooperative_matrix_shapes(const ncnn::GpuInfo& info, VkComponentTypeKHR type)
{
    std::vector<CooperativeMatrixShape> tiles;
    const auto append = [&](uint32_t m, uint32_t n, uint32_t k, uint32_t subgroup)
    {
        if (!m || !n || !k || subgroup == 0 || (subgroup & (subgroup - 1))
            || !supports_subgroup_size(info, subgroup))
            return;
        for (const auto& tile : tiles)
            if (tile.m == m && tile.n == n && tile.k == k && tile.subgroup == subgroup)
                return;
        tiles.push_back({ m, n, k, subgroup });
    };
    const auto append_flexible = [&](const auto& property, uint32_t subgroup)
    {
        const auto m = std::lcm(property.MGranularity, 4u);
        const auto n = std::lcm(property.NGranularity, 8u);
        const auto k = std::lcm(property.KGranularity, 8u);
        if (std::max({ m, n, k }) <= info.queryCooperativeMatrix2PropertiesNV().cooperativeMatrixFlexibleDimensionsMaxDimension)
            append(m, n, k, subgroup);
    };
    const auto matches = [&](const auto& property)
    {
        return property.AType == type && property.BType == type
            && property.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && property.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR;
    };

    if (info.support_VK_KHR_cooperative_matrix() && info.queryCooperativeMatrixFeatures().cooperativeMatrix)
    {
        const bool flexible = info.support_VK_NV_cooperative_matrix2()
            && info.queryCooperativeMatrix2FeaturesNV().cooperativeMatrixFlexibleDimensions;
        const auto& maintenance = info.queryCooperativeMatrixMaintenance1Features();
        if (maintenance.cooperativeMatrixProperties2 && ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT)
        {
            const auto query = [&](uint32_t subgroup)
            {
                if (!supports_subgroup_size(info, subgroup))
                    return;
                VkPhysicalDeviceCooperativeMatrixInfo2EXT args {};
                args.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_INFO_2_EXT;
                args.scope = VK_SCOPE_SUBGROUP_KHR;
                // SPIR-V 1.6 uses varying subgroup size unless the pipeline forces it
                args.subgroupSize = can_set_subgroup_size(info) ? subgroup : 0;
                uint32_t count = 0;
                if (ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT(info.physicalDevice(), &args, &count, nullptr) != VK_SUCCESS || !count)
                    return;
                std::vector<VkCooperativeMatrixProperties2EXT> props(count);
                for (auto& property : props)
                    property.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_2_EXT;
                if (ncnn::vkGetPhysicalDeviceCooperativeMatrixProperties2EXT(info.physicalDevice(), &args, &count, props.data()) != VK_SUCCESS)
                    return;
                for (uint32_t i = 0; i < count; i++)
                {
                    const auto& property = props[i];
                    if (!matches(property))
                        continue;
                    if (flexible)
                        append_flexible(property, subgroup);
                    else
                        append(property.MGranularity, property.NGranularity, property.KGranularity, subgroup);
                }
            };
            query(info.subgroup_size());
            for (uint32_t size = info.min_subgroup_size(); size && size <= info.max_subgroup_size(); size *= 2)
            {
                if (size != info.subgroup_size())
                    query(size);
                if (size == info.max_subgroup_size())
                    break;
            }
        }
        for (const auto& property : info.queryCooperativeMatrixSubProperties())
            if (matches(property) && property.scope == VK_SCOPE_SUBGROUP_KHR && !property.saturatingAccumulation)
                append(property.MSize, property.NSize, property.KSize, info.subgroup_size());
        if (flexible)
        {
            for (const auto& property : info.queryCooperativeMatrixFlexibleDimensionsSubPropertiesNV())
                if (matches(property) && property.scope == VK_SCOPE_SUBGROUP_KHR && !property.saturatingAccumulation)
                    append_flexible(property, info.subgroup_size());
        }
    }
    else if (type == VK_COMPONENT_TYPE_FLOAT16_KHR)
    {
        for (const auto& property : info.queryCooperativeMatrixSubPropertiesNV())
            if (property.AType == VK_COMPONENT_TYPE_FLOAT16_NV && property.BType == VK_COMPONENT_TYPE_FLOAT16_NV
                && property.CType == VK_COMPONENT_TYPE_FLOAT32_NV && property.DType == VK_COMPONENT_TYPE_FLOAT32_NV
                && property.scope == VK_SCOPE_SUBGROUP_NV)
                append(property.MSize, property.NSize, property.KSize, info.subgroup_size());
    }
    return tiles;
}
}
