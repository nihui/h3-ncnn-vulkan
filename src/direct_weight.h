// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <gpu.h>
#include <mat.h>
#include <option.h>

namespace h3
{
inline bool uploaded_weight(const ncnn::VkMat& weight)
{
    if (weight.empty())
        return false;
#ifdef H3_PACKED_BF16
    // record_upload can leave an allocated device buffer behind if staging fails.
    if (weight.data->storage_type == 0)
        return (weight.data->access_flags & VK_ACCESS_SHADER_READ_BIT) != 0;
#endif
    return true;
}

// Net supplies its weight allocator only to upload_model. Allocate the flattened
// destination once, in the same order as VkTransfer::record_upload.
inline bool create_packed_weight(ncnn::Mat& packed, ncnn::VkMat& weight, int count, ncnn::VkAllocator* allocator)
{
#ifdef H3_PACKED_BF16
    if (allocator)
    {
        weight.create(count, size_t(2u), allocator);
        if (weight.empty())
            return false;

        // The packers only write this mapping, including on uncached host
        // memory. Device-local buffers need the regular transfer barrier.
        const auto* mem = weight.data;
        if ((mem->storage_type == 1 || mem->storage_type == 2) && weight.mapped_ptr())
        {
            packed = ncnn::Mat(count, weight.mapped_ptr(), size_t(2u));
            return true;
        }
    }
#endif
    packed.create(count, size_t(2u));
    return !packed.empty();
}

// Only deferred host weights are writable through the borrowed Mat above.
// The VkMat owns the storage, including when the host view goes out of scope.
inline bool finish_packed_weight(ncnn::VkMat& weight)
{
    if (weight.allocator->flush(weight.data))
        return false;
    weight.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
    weight.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    return true;
}
}
