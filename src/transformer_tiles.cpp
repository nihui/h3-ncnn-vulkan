// SPDX-License-Identifier: Apache-2.0
#include "transformer_tiles.h"
#include "attention_tiles.h"

#include <blob.h>
#include <command.h>
#include <gpu.h>
#include <layer.h>
#include <net.h>

#include <algorithm>

namespace h3
{
namespace
{
// Match the two row-independent regions of the distributed DiT graph. The
// first Gemm consumes token rows; any other operands are shared by all tiles.
size_t region_length(const std::vector<MemoryNode>& nodes, size_t i)
{
    const auto flag = [](const MemoryNode& node, int key)
    {
        const auto it = node.parameters.find(key);
        return it != node.parameters.end() && it->second != "0";
    };
    const auto row_gemm = [&](const MemoryNode& node)
    { return node.type == "Gemm" && !flag(node, 2) && !flag(node, 4) && !flag(node, 11) && !flag(node, 14); };
    const auto& up = nodes[i];
    if (i + 1 >= nodes.size() || !row_gemm(up) || up.outputs.size() != 1)
        return 0;
    const auto& slice = nodes[i + 1];
    if (slice.type != "Slice" || slice.inputs != up.outputs || !slice.parameters.count(1)
        || slice.parameters.at(1) != "1")
        return 0;
    if (up.inputs.size() == 3 && !flag(up, 5) && !flag(up, 6) && up.name.compare(0, 6, "adaln_") == 0
        && slice.outputs.size() == 6)
        return 2;
    if (up.inputs.size() != 1 || !flag(up, 5) || slice.outputs.size() != 2 || i + 4 >= nodes.size())
        return 0;
    const auto& swish = nodes[i + 2];
    const auto& mul = nodes[i + 3];
    const auto& down = nodes[i + 4];
    if (swish.type != "Swish" || swish.inputs != std::vector<std::string> { slice.outputs[1] }
        || swish.outputs.size() != 1 || mul.type != "BinaryOp"
        || mul.inputs != std::vector<std::string> { slice.outputs[0], swish.outputs[0] } || mul.outputs.size() != 1
        || !row_gemm(down) || !flag(down, 5) || down.inputs != mul.outputs || down.outputs.size() != 1)
        return 0;
    return 5;
}

// Retain the allocation and expose only this aligned range to Vulkan.
ncnn::VkMat row_view(const ncnn::VkMat& matrix, int first, int rows)
{
    ncnn::VkMat view = matrix;
    view.offset += size_t(first / matrix.elempack) * matrix.w * matrix.elemsize;
    view.h = rows / matrix.elempack;
    view.cstep = ncnn::alignSize(size_t(view.w) * view.h * view.elemsize, 16) / view.elemsize;
    view.nstep = view.cstep;
    return view;
}

class TransformerTiles : public ncnn::Layer
{
public:
    explicit TransformerTiles(ncnn::Net* net)
        : net_(net)
    {
        one_blob_only = false;
        support_vulkan = true;
        support_vulkan_packing = true;
    }

    int create_pipeline(const ncnn::Option&) override
    {
        const auto& blobs = net_->blobs();
        auto ports = [&](bool output, size_t count, std::vector<int>& indices)
        {
            indices.clear();
            for (size_t i = 0; i < count; i++)
            {
                const auto port = tile_port(name, output, i);
                const auto it = std::find_if(
                    blobs.begin(), blobs.end(), [&](const ncnn::Blob& blob) { return blob.name == port; });
                if (it == blobs.end())
                    return false;
                indices.push_back(int(it - blobs.begin()));
            }
            return true;
        };
        return ports(false, bottoms.size(), inputs_) && ports(true, tops.size(), outputs_) ? 0 : -1;
    }

    int forward(const std::vector<ncnn::VkMat>& in, std::vector<ncnn::VkMat>& out, ncnn::VkCompute& cmd,
        const ncnn::Option& opt) const override
    {
        if (in.empty() || in[0].dims != 2 || in[0].n != 1 || in[0].empty())
            return -1;
        const int rows = in[0].h * in[0].elempack;
        const int pack = rows % 4 == 0 ? 4 : 1;
        for (int first = 0; first < rows;)
        {
            const int count = std::min(kTransformerTileRows, rows - first);
            auto ex = net_->create_extractor();
            ex.set_blob_vkallocator(opt.blob_vkallocator);
            ex.set_workspace_vkallocator(opt.workspace_vkallocator);
            ex.set_staging_vkallocator(opt.staging_vkallocator);
            for (size_t i = 0; i < in.size(); i++)
                if (ex.input(inputs_[i], i == 0 ? row_view(in[i], first, count) : in[i]) != 0)
                    return -1;
            for (size_t i = 0; i < out.size(); i++)
            {
                ncnn::VkMat tile;
                if (ex.extract(outputs_[i], tile, cmd) != 0 || tile.dims != 2 || tile.h * tile.elempack != count)
                    return -1;
                if (count == rows)
                {
                    out[i] = tile;
                    continue;
                }
                if (first == 0)
                    out[i].create(
                        tile.w, rows / pack, tile.elemsize / tile.elempack * pack, pack, opt.blob_vkallocator);
                if (out[i].empty())
                    return -100;
                if (tile.elempack != pack)
                {
                    ncnn::VkMat converted;
                    vkdev->convert_packing(tile, converted, pack, cmd, opt);
                    if (converted.empty())
                        return -100;
                    tile = converted;
                }
                auto dest = row_view(out[i], first, count);
                cmd.record_clone(tile, dest, opt);
                if (dest.data != out[i].data)
                    return -100;
            }
            first += count;
        }
        return 0;
    }

private:
    ncnn::Net* net_;
    std::vector<int> inputs_, outputs_;
};

ncnn::Layer* create_tiles(void* net)
{
    return new TransformerTiles(static_cast<ncnn::Net*>(net));
}
}

bool register_transformer_tiles(ncnn::Net& net)
{
    return register_attention_tiles(net)
        && net.register_custom_layer("H3TransformerTiles", create_tiles, nullptr, &net) == 0;
}

void tile_transformer_graph(MemoryGraph& graph)
{
    std::vector<MemoryNode> nodes;
    for (size_t i = 0; i < graph.nodes.size();)
    {
        auto& node = graph.nodes[i];
        const auto disabled = [&](int key)
        {
            const auto p = node.parameters.find(key);
            return p == node.parameters.end() || p->second == "0";
        };
        if (node.type == "SDPA" && node.inputs.size() == 3 && node.outputs.size() == 1 && disabled(5) && disabled(7)
            && disabled(18))
            node.type = "H3AttentionTiles";
        const size_t n = region_length(graph.nodes, i);
        if (!n)
        {
            nodes.push_back(std::move(graph.nodes[i++]));
            continue;
        }

        // Leave the original layers in weight-file order. Each tile extractor
        // binds their private inputs and evaluates only this region of the net.
        auto& first = graph.nodes[i];
        auto& last = graph.nodes[i + n - 1];
        MemoryNode tile { "H3TransformerTiles", first.name + "_tiles", first.inputs, last.outputs, { }, { } };
        for (size_t j = 0; j < first.inputs.size(); j++)
        {
            first.inputs[j] = tile_port(tile.name, false, j);
            nodes.push_back({ "Input", first.inputs[j], { }, { first.inputs[j] }, { }, { } });
        }
        for (size_t j = 0; j < last.outputs.size(); j++)
            last.outputs[j] = tile_port(tile.name, true, j);
        for (size_t j = 0; j < n; j++)
            nodes.push_back(std::move(graph.nodes[i++]));
        nodes.push_back(std::move(tile));
    }
    graph.nodes = std::move(nodes);
    graph.producers.clear();
    for (size_t i = 0; i < graph.nodes.size(); i++)
        for (const auto& output : graph.nodes[i].outputs)
            graph.producers.emplace(output, i);
}
}
