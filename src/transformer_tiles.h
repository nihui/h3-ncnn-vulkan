// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"

namespace ncnn
{
class Net;
}

namespace h3
{
constexpr int kTransformerTileRows = 1024;
void tile_transformer_graph(MemoryGraph& graph);
bool register_transformer_tiles(ncnn::Net& net);

inline std::string tile_port(const std::string& name, bool output, size_t i)
{
    return name + (output ? "_out" : "_in") + std::to_string(i);
}
}
