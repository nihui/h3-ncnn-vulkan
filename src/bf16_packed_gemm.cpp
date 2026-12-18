// SPDX-License-Identifier: Apache-2.0
#include "bf16_reader.h"
#include "direct_weight.h"
#include "memory_budget.h"
#include "packed_bf16.h"

#include <layer/vulkan/gemm_vulkan.h>
#include <layer_shader_type.h>
#include <modelbin.h>
#include <net.h>
#include <pipeline.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

namespace h3
{
namespace
{
// Only compiled with the bundled static ncnn. Keep its constant-B compute path.
class H3Bf16PackedGemm final : public ncnn::Gemm_vulkan
{
public:
    explicit H3Bf16PackedGemm(Bf16Reader& reader)
        : reader_(reader)
    {
    }

    int load_model(const ncnn::ModelBin& mb) override
    {
        if (!vkdev || transA || !transB || constantA || constantB != 1 || constantC != 1
            || constant_broadcast_type_C != -1 || quantize_term || output_N1M || output_transpose)
            return Gemm_vulkan::load_model(mb);
        if (constantK <= 0 || constantN <= 0 || constantK > std::numeric_limits<int>::max() / constantN)
            return -1;
        if (!reader_.read_weight(B_data, constantK * constantN))
            return -100;
        return B_data.empty() ? Gemm_vulkan::load_model(mb) : 0;
    }

    int create_pipeline(const ncnn::Option& opt) override
    {
        if (B_data.elembits() != 16)
            return Gemm_vulkan::create_pipeline(opt);
        if (opt.lightmode && opt.use_cooperative_matrix && opt.use_bf16_storage && !opt.use_fp16_storage
            && !opt.use_fp16_packed && create_bf16_pipeline(opt))
            return 0;

        // Restore the regular model-bin result before entering ncnn's FP32 packer.
        B_data = ncnn::Mat::from_bfloat16(B_data, constantK * constantN);
        if (B_data.empty())
            return -100;
        return Gemm_vulkan::create_pipeline(opt);
    }

    int upload_model(ncnn::VkTransfer& cmd, const ncnn::Option& opt) override
    {
        if (packed_count_)
        {
            const Bf16PackLayout layout { coopmat_N, coopmat_K, UNROLL_SG_N, UNROLL_SG_K, UNROLL_WG_N };
            if (!create_packed_weight(B_data_packed, B_data_gpu, packed_count_, opt.blob_vkallocator))
                return -100;
            pack_bf16_transposed(B_data, B_data_packed, constantN, constantK, layout, opt.num_threads);
            B_data.release();
            packed_count_ = 0;
            if (!B_data_gpu.empty() && B_data_packed.data == B_data_gpu.mapped_ptr())
            {
                B_data_packed.release();
                return finish_packed_weight(B_data_gpu) ? 0 : -100;
            }
        }
        const int ret = Gemm_vulkan::upload_model(cmd, opt);
        return ret == 0 && constantB && !uploaded_weight(B_data_gpu) ? -100 : ret;
    }

private:
    bool create_bf16_pipeline(const ncnn::Option& opt)
    {
        const auto tile = gemm_kernel(vkdev, constantM, constantN, constantK, false);
        const Bf16PackLayout layout { tile.n, tile.k, tile.sg_n, tile.sg_k, tile.wg_n };
        int width, height;
        if (!tile.m || !bf16_pack_shape(constantN, constantK, layout, width, height))
            return false;

        // gemm_cm.comp specialization ids 0..17 describe Gemm, 18..26 describe its tile.
        const int out_pack = output_elempack ? output_elempack : !constantM ? 0 : constantM % 4 ? 1 : 4;
        const int params[] = { transA, transB, constantA, constantB, constantC, constantM, constantN, constantK,
            constant_broadcast_type_C, output_N1M, output_elempack, output_elemtype, output_transpose,
            A_data_packed.elempack, 1, out_pack };
        const int sizes[]
            = { tile.m, tile.n, tile.k, tile.subgroup, tile.sg_m, tile.sg_n, tile.sg_k, tile.wg_m, tile.wg_n };
        std::vector<ncnn::vk_specialization_type> specs(27);
        specs[0].f = alpha;
        specs[1].f = beta;
        for (int i = 0; i < 16; ++i)
            specs[2 + i].i = params[i];
        for (int i = 0; i < 9; ++i)
            specs[18 + i].u32 = sizes[i];

        auto pipeline = std::make_unique<ncnn::Pipeline>(vkdev);
        pipeline->set_subgroup_size(tile.subgroup);
        pipeline->set_local_size_xyz(tile.subgroup * tile.wg_m * tile.wg_n, 1, 1);
        ncnn::Option cm = opt;
        cm.use_fp16_arithmetic = false;
        if (pipeline->create(ncnn::LayerShaderType::gemm_cm, cm, specs) || !pipeline->pipeline()
            || pipeline->shader_info().binding_count != 5 || pipeline->shader_info().push_constant_count != 13)
            return false;

        if (opt.use_weights_in_disk)
            packed_count_ = width * height;
        else
        {
            B_data_packed.create(width, height, size_t(2u));
            if (B_data_packed.empty())
                return false;
            pack_bf16_transposed(B_data, B_data_packed, constantN, constantK, layout, opt.num_threads);
            B_data.release();
        }

        coopmat_M = tile.m;
        coopmat_N = tile.n;
        coopmat_K = tile.k;
        coopmat_subgroup_size = tile.subgroup;
        UNROLL_SG_M = tile.sg_m;
        UNROLL_SG_N = tile.sg_n;
        UNROLL_SG_K = tile.sg_k;
        UNROLL_WG_M = tile.wg_m;
        UNROLL_WG_N = tile.wg_n;
        use_cooperative_matrix = true;
        pipeline_gemm = pipeline.release();
        return true;
    }

    const Bf16Reader& reader_;
    int packed_count_ = 0;
};

ncnn::Layer* create_packed_gemm(void* userdata)
{
    return new H3Bf16PackedGemm(*static_cast<Bf16Reader*>(userdata));
}
}

bool register_bf16_packed_gemm(Bf16Reader& reader)
{
    return reader.net.register_custom_layer("H3Bf16PackedGemm", create_packed_gemm, nullptr, &reader) == 0;
}
}
