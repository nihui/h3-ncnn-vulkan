// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

namespace ncnn
{
class Net;
class Pipeline;
class VulkanDevice;
}

namespace h3
{
std::shared_ptr<ncnn::Pipeline> create_adaln_pipeline(const ncnn::VulkanDevice* device);
bool register_h3adaln(ncnn::Net& net, ncnn::Pipeline* pipeline);
}
