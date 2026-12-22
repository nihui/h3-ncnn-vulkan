// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "shape_memory.h"

namespace h3
{
void prepare_transformer_graph(std::string& error, MemoryGraph& graph, bool rough, int ffn_rows = 1024,
    int keep_weights = 3, bool segmented = false, bool pack_kv = false, bool adaln = false);
void prepare_linear_projections(MemoryGraph& graph, int rows);
std::string graph_param(const MemoryGraph& graph);
}
