#ifndef AIVIDEO2X_RIFE_WARP_LAYER_H
#define AIVIDEO2X_RIFE_WARP_LAYER_H

#include <ncnn/layer.h>

namespace venhance_zdy {

// Flow-guided bilinear warp used by RIFE v4 flownet graphs.
// Independently implemented from the published RIFE algorithm description:
//   out[c,y,x] = image[c, clamp(y + flow_y), clamp(x + flow_x)]
// Both CPU and Vulkan (MoltenVK -> Metal compute) paths are provided.
class RIFEWarp : public ncnn::Layer
{
public:
    RIFEWarp();

    virtual int create_pipeline(const ncnn::Option& opt);
    virtual int destroy_pipeline(const ncnn::Option& opt);

    virtual int forward(const std::vector<ncnn::Mat>& bottom_blobs,
                        std::vector<ncnn::Mat>& top_blobs,
                        const ncnn::Option& opt) const;
    virtual int forward(const std::vector<ncnn::VkMat>& bottom_blobs,
                        std::vector<ncnn::VkMat>& top_blobs,
                        ncnn::VkCompute& cmd,
                        const ncnn::Option& opt) const;

private:
    ncnn::Pipeline* pipeline_warp;
};

DEFINE_LAYER_CREATOR(RIFEWarp)

} // namespace venhance_zdy

#endif
