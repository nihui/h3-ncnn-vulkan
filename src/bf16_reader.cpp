// SPDX-License-Identifier: Apache-2.0
#include "bf16_reader.h"
#include "direct_weight.h"
#if defined(H3_PACKED_BF16) && defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
#include "bf16_stream.h"
#define H3_BF16_STREAM 1
#endif

#include <command.h>
#include <layer.h>
#include <modelbin.h>
#include <net.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace h3
{
int Bf16Reader::load(const ncnn::DataReader& source)
{
    source_ = &source;
    pending_ = 0;
    const int ret = net.load_model(*this);
    source_ = nullptr;
    return pending_ ? -1 : ret;
}

int Bf16Reader::load(const char* path, uint64_t read_ahead)
{
    FILE* file = std::fopen(path, "rb");
    if (!file)
        return -1;
#ifdef H3_BF16_STREAM
    if (read_ahead >= Bf16ReadAhead::capacity)
    {
        const int ret = load(Bf16ReadAhead(file));
        std::fclose(file);
        return ret;
    }
#else
    (void)read_ahead;
#endif
    ncnn::DataReaderFromStdio source(file);
    file_ = file;
    const int ret = load(source);
    file_ = nullptr;
    std::fclose(file);
    return ret;
}

size_t Bf16Reader::read(void* dst, size_t size) const
{
    if (!source_ || !size)
        return 0;
    const size_t n = std::min(size, pending_);
    if (n)
    {
        std::memcpy(dst, prefix_ + sizeof(prefix_) - pending_, n);
        pending_ -= n;
    }
    return n == size ? n : n + source_->read(static_cast<unsigned char*>(dst) + n, size - n);
}

int Bf16Reader::read_bf16_tag(int count) const
{
    if (!source_ || pending_ || count <= 0)
        return -1;
    if (count % 2)
        return 0;
    if (source_->read(prefix_, sizeof(prefix_)) != sizeof(prefix_))
        return -1;
    const unsigned char bf16[] = { 0x83, 0x8b, 0x34, 0x01 };
    if (std::memcmp(prefix_, bf16, sizeof(bf16)) != 0)
    {
        pending_ = sizeof(prefix_);
        return 0;
    }
    return 1;
}

bool Bf16Reader::read_bf16_data(ncnn::Mat& result, int count, bool uncached) const
{
    result.create(count, size_t(2u));
    if (result.empty())
        return false;

    unsigned short* dst = result;
#ifdef H3_BF16_STREAM
    if (uncached && file_ && !pending_ && (reinterpret_cast<uintptr_t>(dst) % 32 == 0) && ncnn::cpu_support_x86_avx2())
    {
        bool exceptional = false;
        const int ret = Bf16Stream(file_).read(dst, count, exceptional);
        if (ret < 0)
            return false;
        if (ret > 0)
        {
            if (exceptional)
                result = ncnn::Mat::from_bfloat16(dst, count);
            return !result.empty();
        }
    }
#endif

    // Avoid ordinary loads from write-combined memory on the fallback path.
    const int block = uncached ? std::min(count, 512 * 1024) : count;
    ncnn::Mat scratch;
    if (uncached)
    {
        scratch.create(block, size_t(2u));
        if (scratch.empty())
            return false;
    }
    unsigned exceptional = 0;
    for (int pos = 0; pos < count;)
    {
        const int n = std::min(count - pos, block);
        unsigned short* values = uncached ? static_cast<unsigned short*>(scratch) : dst + pos;
        const size_t bytes = size_t(n) * 2;
        if (read(values, bytes) != bytes)
            return false;
        for (int i = 0; i < n; ++i)
        {
            const unsigned mag = values[i] & 0x7fff;
            exceptional |= (mag > 0 && mag < 0x80) || mag >= 0x7f80;
        }
        if (uncached)
            std::memcpy(dst + pos, values, bytes);
        pos += n;
    }

    // Retain the original float conversion for subnormals, infinities and NaNs.
    if (exceptional)
        result = ncnn::Mat::from_bfloat16(dst, count);
    return !result.empty();
}

bool Bf16Reader::read_weight(ncnn::Mat& result, int count) const
{
    result.release();
    const int tag = read_bf16_tag(count);
    return tag > 0 ? read_bf16_data(result, count) : tag == 0;
}

namespace
{
// Upload B once and bind it as a second input to ncnn's Vulkan Gemm.
class Bf16Gemm final : public ncnn::Layer
{
public:
    explicit Bf16Gemm(Bf16Reader& reader)
        : reader_(reader)
        , gemm_(ncnn::create_layer_vulkan("Gemm"))
    {
        one_blob_only = true;
        support_vulkan = true;
        support_vulkan_packing = true;
        support_vulkan_any_packing = true;
    }

    int load_param(const ncnn::ParamDict& pd) override
    {
        k_ = pd.get(9, 0);
        n_ = pd.get(8, 0);
        if (!gemm_ || k_ <= 0 || n_ <= 0 || k_ > std::numeric_limits<int>::max() / n_ || pd.get(2, 0)
            || pd.get(3, 0) != 1 || pd.get(4, 0) || pd.get(5, 0) != 1 || pd.get(6, 0) != 1 || pd.get(10, 0) != -1
            || pd.get(18, 0))
            return -1;
        gemm_->vkdev = vkdev;
        params_ = pd;
        return gemm_->load_param(pd);
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        const int tag = reader_.read_bf16_tag(k_ * n_);
        if (tag <= 0)
            return tag < 0 ? -100 : gemm_->load_model(mb);
#ifdef H3_PACKED_BF16
        // The bundled Net uploads this layer before reading the next one.
        // Only upload_model receives its final weight allocator.
        const auto& opt = reader_.net.opt;
        if (vkdev && !featmask && opt.use_vulkan_compute && opt.use_weights_in_disk && opt.use_bf16_storage
            && opt.use_cooperative_matrix && !opt.use_fp16_storage && !opt.use_fp16_packed)
        {
            pending_ = true;
            return 0;
        }
#endif
        return reader_.read_bf16_data(host_, k_ * n_) ? 0 : -100;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (pending_)
            return 0;
        if (!host_.empty())
        {
            if (host_.elembits() == 16 && opt.use_bf16_storage && opt.use_cooperative_matrix)
            {
                host_ = host_.reshape(k_, n_);
                params_.set(5, 0);
                if (host_.empty() || gemm_->load_param(params_))
                    return -100;
            }
            else
            {
                if (host_.elembits() == 16)
                    host_ = ncnn::Mat::from_bfloat16(host_, k_ * n_);
                if (host_.empty() || gemm_->load_model(ncnn::ModelBinFromMatArray(&host_)))
                    return -100;
                host_.release();
            }
        }
        return gemm_->create_pipeline(opt);
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
#ifdef H3_PACKED_BF16
        if (pending_)
        {
            pending_ = false;
            ncnn::VkMat target(k_, n_, size_t(2u), opt.blob_vkallocator);
            if (target.empty())
                return -100;
            const auto* mem = target.data;
            const bool file = mem->storage_type == 3 && (mem->access_flags & VK_ACCESS_HOST_WRITE_BIT);
            const bool mapped = target.mapped_ptr() && (mem->storage_type == 1 || mem->storage_type == 2 || file);
            const bool uncached = mapped && mem->storage_type == 1 && !vkdev->is_cached(mem->memory_type_index);
            if (mapped)
                host_ = ncnn::Mat(k_ * n_, target.mapped_ptr(), size_t(2u));
            if (!reader_.read_bf16_data(host_, k_ * n_, uncached))
                return -100;
            // Exceptional values need the regular conversion and a fresh weight allocation.
            if (host_.elembits() != 16)
                return -100;
            device_ = target;
            const int ret = create_pipeline(reader_.net.opt);
            if (ret)
                return ret;
            if (mapped)
            {
                host_.release();
                // Net seals file-backed weights after all uploads complete.
                return file || finish_packed_weight(device_) ? 0 : -100;
            }
        }
#endif
        if (host_.empty())
            return gemm_->upload_model(cmd, opt);
        cmd.record_upload(host_, device_, opt, false);
        host_.release();
        return uploaded_weight(device_) ? 0 : -100;
    }

    int forward(const ncnn::VkMat& x, ncnn::VkMat& y, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override
    {
        if (device_.empty())
            return gemm_->forward(x, y, cmd, opt);
        std::vector<ncnn::VkMat> outputs(1);
        const int ret = gemm_->forward({ x, device_ }, outputs, cmd, opt);
        y = outputs[0];
        return ret;
    }

    int destroy_pipeline(const ncnn::Option& opt) override
    {
        return gemm_ ? gemm_->destroy_pipeline(opt) : 0;
    }

private:
    Bf16Reader& reader_;
    std::unique_ptr<ncnn::Layer> gemm_;
    ncnn::ParamDict params_;
    int k_ = 0, n_ = 0;
    bool pending_ = false;
    ncnn::Mat host_;
    ncnn::VkMat device_;
};

ncnn::Layer* create_gemm(void* userdata)
{
    return new Bf16Gemm(*static_cast<Bf16Reader*>(userdata));
}
}

bool register_bf16_gemm(Bf16Reader& reader)
{
    return reader.net.register_custom_layer("H3Bf16Gemm", create_gemm, nullptr, &reader) == 0;
}
}
