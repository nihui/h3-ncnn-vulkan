// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <datareader.h>
#include <mat.h>

#include <cstdint>
#include <cstdio>

namespace ncnn
{
class Net;
}

namespace h3
{
// One cursor for ncnn's ModelBin and H3's BF16 projections.
class Bf16Reader final : public ncnn::DataReader
{
public:
    explicit Bf16Reader(ncnn::Net& net)
        : net(net)
    {
    }

    int load(const ncnn::DataReader& source);
    int load(const char* path, uint64_t read_ahead = 0);
    size_t read(void* dst, size_t size) const override;

    // A positive result consumes the BF16 tag. Zero leaves the record for ModelBin.
    int read_bf16_tag(int count) const;

    // Read the payload after consuming a BF16 tag.
    bool read_bf16_data(ncnn::Mat& result, int count, bool uncached = false) const;

    // An empty result on success leaves the complete record for ModelBin.
    bool read_weight(ncnn::Mat& result, int count) const;

    ncnn::Net& net;

private:
    FILE* file_ = nullptr;
    const ncnn::DataReader* source_ = nullptr;
    mutable unsigned char prefix_[4] {};
    mutable size_t pending_ = 0;
};

bool register_bf16_gemm(Bf16Reader& reader);
#ifdef H3_PACKED_BF16
bool register_bf16_packed_gemm(Bf16Reader& reader);
#endif
}
