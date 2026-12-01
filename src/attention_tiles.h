// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace ncnn
{
class Net;
}

namespace h3
{
struct AttentionTile
{
    int rows;
    int heads;
};

AttentionTile attention_tile(int queries, int keys, int heads, size_t scalar_bytes, bool flash, bool packed);
bool register_attention_tiles(ncnn::Net& net);
}
