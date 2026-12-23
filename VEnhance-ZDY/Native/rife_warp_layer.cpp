#include "rife_warp_layer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace venhance_zdy {

DEFINE_LAYER_CREATOR(RIFEWarp)

// ncnn's compile_spirv_module injects the shader compatibility preamble
// (sfp / afp / buffer_ld1 / buffer_st1) and GLSL specialization macros.
static const char* kWarpShader = R"GLSL(
#version 450
#if NCNN_fp16_storage
#extension GL_EXT_shader_16bit_storage : require
#endif
#if NCNN_fp16_arithmetic
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
layout (binding = 0) readonly buffer image_blob { sfp image_blob_data[]; };
layout (binding = 1) readonly buffer flow_blob  { sfp flow_blob_data[]; };
layout (binding = 2) writeonly buffer top_blob  { sfp top_blob_data[]; };
layout (push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
} p;

void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);
    if (gx >= p.w || gy >= p.h || gz >= p.c)
        return;

    afp flow_x = buffer_ld1(flow_blob_data, gy * p.w + gx);
    afp flow_y = buffer_ld1(flow_blob_data, p.cstep + gy * p.w + gx);
    afp sample_x = afp(gx) + flow_x;
    afp sample_y = afp(gy) + flow_y;

    int x0 = int(floor(sample_x));
    int y0 = int(floor(sample_y));
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    x0 = clamp(x0, 0, p.w - 1);
    y0 = clamp(y0, 0, p.h - 1);
    x1 = clamp(x1, 0, p.w - 1);
    y1 = clamp(y1, 0, p.h - 1);

    afp alpha = sample_x - afp(x0);
    afp beta  = sample_y - afp(y0);
    afp v0 = buffer_ld1(image_blob_data, gz * p.cstep + y0 * p.w + x0);
    afp v1 = buffer_ld1(image_blob_data, gz * p.cstep + y0 * p.w + x1);
    afp v2 = buffer_ld1(image_blob_data, gz * p.cstep + y1 * p.w + x0);
    afp v3 = buffer_ld1(image_blob_data, gz * p.cstep + y1 * p.w + x1);
    afp v  = (v0 * (afp(1.f) - alpha) + v1 * alpha) * (afp(1.f) - beta)
           + (v2 * (afp(1.f) - alpha) + v3 * alpha) * beta;

    buffer_st1(top_blob_data, gz * p.cstep + gy * p.w + gx, v);
}
)GLSL";

RIFEWarp::RIFEWarp()
    : pipeline_warp(nullptr)
{
    support_vulkan = true;
    // Opt out of packed Vulkan tensors so this custom shader always sees
    // elempack == 1 and stays simple and numerically predictable on Metal.
    support_vulkan_packing = false;
    support_vulkan_any_packing = false;
}

int RIFEWarp::create_pipeline(const ncnn::Option& opt)
{
    if (!vkdev)
        return 0;

    std::vector<uint32_t> spirv;
    int ret = ncnn::compile_spirv_module(kWarpShader, static_cast<int>(strlen(kWarpShader)), opt, spirv);
    if (ret != 0 || spirv.empty())
    {
        NCNN_LOGE("RIFEWarp: compile_spirv_module failed (%d)", ret);
        return -1;
    }

    pipeline_warp = new ncnn::Pipeline(vkdev);
    // 32-wide threadgroups satisfy MoltenVK / Apple Metal subgroup requirements.
    pipeline_warp->set_optimal_local_size_xyz(32, 1, 1);
    std::vector<ncnn::vk_specialization_type> specializations;
    ret = pipeline_warp->create(spirv.data(), spirv.size() * 4, specializations);
    if (ret != 0)
    {
        NCNN_LOGE("RIFEWarp: pipeline create failed (%d)", ret);
        destroy_pipeline(opt);
        return -1;
    }
    return 0;
}

int RIFEWarp::destroy_pipeline(const ncnn::Option& /*opt*/)
{
    delete pipeline_warp;
    pipeline_warp = nullptr;
    return 0;
}

int RIFEWarp::forward(const std::vector<ncnn::Mat>& bottom_blobs,
                      std::vector<ncnn::Mat>& top_blobs,
                      const ncnn::Option& opt) const
{
    const ncnn::Mat& image = bottom_blobs[0];
    const ncnn::Mat& flow = bottom_blobs[1];
    const int w = image.w;
    const int h = image.h;
    const int channels = image.c;
    if (w <= 0 || h <= 0 || flow.w != w || flow.h != h || flow.c < 2)
        return -100;

    ncnn::Mat& top_blob = top_blobs[0];
    top_blob.create(w, h, channels);
    if (top_blob.empty())
        return -100;

    const float* fx_all = flow.channel(0);
    const float* fy_all = flow.channel(1);

    #pragma omp parallel for num_threads(opt.num_threads)
    for (int q = 0; q < channels; ++q)
    {
        const float* img = image.channel(q);
        float* out = top_blob.channel(q);
        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                const int idx = y * w + x;
                const float sx = static_cast<float>(x) + fx_all[idx];
                const float sy = static_cast<float>(y) + fy_all[idx];

                int x0 = static_cast<int>(std::floor(sx));
                int y0 = static_cast<int>(std::floor(sy));
                int x1 = x0 + 1;
                int y1 = y0 + 1;
                x0 = std::min(std::max(x0, 0), w - 1);
                y0 = std::min(std::max(y0, 0), h - 1);
                x1 = std::min(std::max(x1, 0), w - 1);
                y1 = std::min(std::max(y1, 0), h - 1);

                const float alpha = sx - static_cast<float>(x0);
                const float beta = sy - static_cast<float>(y0);
                const float v0 = img[y0 * w + x0];
                const float v1 = img[y0 * w + x1];
                const float v2 = img[y1 * w + x0];
                const float v3 = img[y1 * w + x1];
                out[idx] = (v0 * (1.f - alpha) + v1 * alpha) * (1.f - beta)
                         + (v2 * (1.f - alpha) + v3 * alpha) * beta;
            }
        }
    }
    return 0;
}

int RIFEWarp::forward(const std::vector<ncnn::VkMat>& bottom_blobs,
                      std::vector<ncnn::VkMat>& top_blobs,
                      ncnn::VkCompute& cmd,
                      const ncnn::Option& opt) const
{
    const ncnn::VkMat& image = bottom_blobs[0];
    const ncnn::VkMat& flow = bottom_blobs[1];
    const int w = image.w;
    const int h = image.h;
    const int channels = image.c;

    ncnn::VkMat& top_blob = top_blobs[0];
    top_blob.create(w, h, channels, image.elemsize, image.elempack, opt.blob_vkallocator);
    if (top_blob.empty())
        return -100;

    std::vector<ncnn::VkMat> bindings(3);
    bindings[0] = image;
    bindings[1] = flow;
    bindings[2] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = top_blob.w;
    constants[1].i = top_blob.h;
    constants[2].i = top_blob.c;
    constants[3].i = top_blob.cstep;

    cmd.record_pipeline(pipeline_warp, bindings, constants, top_blob);
    return 0;
}

} // namespace venhance_zdy
