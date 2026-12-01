// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"

namespace h3
{
void prepare_transformer_graph(std::string& error, MemoryGraph& graph, bool rough);
std::string graph_param(const MemoryGraph& graph);
}
