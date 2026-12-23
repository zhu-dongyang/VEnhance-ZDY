#import "NCVulkanEngine.h"

#include <ncnn/command.h>
#include <ncnn/gpu.h>
#include <ncnn/mat.h>
#include <ncnn/net.h>
#include <ncnn/option.h>
#include <ncnn/pipelinecache.h>

#include "rife_warp_layer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static ncnn::PipelineCache* g_pipelineCache = nullptr;
static NSString* g_cachePath = nil;

namespace {

using Clock = std::chrono::steady_clock;

static double msSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static int alignUp(int v, int a)
{
    return (v + a - 1) / a * a;
}

static ncnn::Option makeGPUOption()
{
    ncnn::Option opt;
    opt.num_threads = 1; // Apple GPU does the work; avoid CPU oversubscription
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = true;
    opt.use_int8_arithmetic = false;
    opt.pipeline_cache = g_pipelineCache;
    return opt;
}

static ncnn::Mat bgraToRGBFloat(const uint8_t* bgra, int w, int h)
{
    ncnn::Mat u8 = ncnn::Mat::from_pixels(bgra, ncnn::Mat::PIXEL_BGRA2RGB, w, h);
    ncnn::Mat out(w, h, 3);
    const float inv = 1.0f / 255.0f;
    for (int c = 0; c < 3; ++c)
    {
        const unsigned char* src = u8.channel(c);
        float* dst = out.channel(c);
        const int size = w * h;
        for (int i = 0; i < size; ++i)
            dst[i] = static_cast<float>(src[i]) * inv;
    }
    return out;
}

static void rgbFloatToBGRA(const ncnn::Mat& rgb, uint8_t* bgra)
{
    const int w = rgb.w;
    const int h = rgb.h;
    ncnn::Mat u8(w, h, 3);
    for (int c = 0; c < 3; ++c)
    {
        const float* src = rgb.channel(c);
        unsigned char* dst = u8.channel(c);
        const int size = w * h;
        for (int i = 0; i < size; ++i)
        {
            float v = src[i] * 255.0f + 0.5f;
            dst[i] = static_cast<unsigned char>(v < 0.f ? 0 : (v > 255.f ? 255 : v));
        }
    }
    u8.to_pixels(bgra, ncnn::Mat::PIXEL_RGB2BGRA);
}

static ncnn::Mat cropRGB(const ncnn::Mat& src, int w, int h)
{
    ncnn::Mat out(w, h, 3);
    for (int c = 0; c < 3; ++c)
    {
        const float* srcp = src.channel(c);
        float* dstp = out.channel(c);
        for (int y = 0; y < h; ++y)
            memcpy(dstp + y * w, srcp + y * src.w, sizeof(float) * w);
    }
    return out;
}

static ncnn::Mat padRGB(const ncnn::Mat& src, int top, int bottom, int left, int right)
{
    ncnn::Mat out;
    ncnn::copy_make_border(src, out, top, bottom, left, right, ncnn::BORDER_CONSTANT, 0.f);
    return out;
}

struct VkContext {
    const ncnn::VulkanDevice* vkdev;
    ncnn::VkAllocator* blob;
    ncnn::VkAllocator* staging;
    ncnn::Option opt;

    explicit VkContext(const ncnn::Net& net)
        : vkdev(net.vulkan_device()), blob(nullptr), staging(nullptr), opt(net.opt)
    {
        if (vkdev)
        {
            blob = vkdev->acquire_blob_allocator();
            staging = vkdev->acquire_staging_allocator();
            opt.blob_vkallocator = blob;
            opt.workspace_vkallocator = blob;
            opt.staging_vkallocator = staging;
        }
    }
    ~VkContext()
    {
        if (vkdev)
        {
            vkdev->reclaim_blob_allocator(blob);
            vkdev->reclaim_staging_allocator(staging);
        }
    }
    void apply(ncnn::Extractor& ex) const
    {
        ex.set_blob_vkallocator(blob);
        ex.set_workspace_vkallocator(blob);
        ex.set_staging_vkallocator(staging);
    }
};

static ncnn::VkMat uploadRGB(const ncnn::Mat& cpu, VkContext& ctx, ncnn::VkCompute& cmd)
{
    ncnn::VkMat gpu;
    cmd.record_clone(cpu, gpu, ctx.opt);
    return gpu;
}

static ncnn::Mat downloadRGB(const ncnn::VkMat& gpu, VkContext& ctx, ncnn::VkCompute& cmd)
{
    ncnn::Mat cpu;
    cmd.record_clone(gpu, cpu, ctx.opt);
    return cpu;
}

static int rifePadForModel(const std::string& name)
{
    if (name.find("v4.25-lite") != std::string::npos) return 128;
    if (name.find("v4.26") != std::string::npos || name.find("v4.25") != std::string::npos) return 64;
    if (name.find("v4") != std::string::npos) return 32;
    return -1; // v1-v3 use a three-network graph, unsupported by this slim engine
}

static int parseScale(const std::string& name)
{
    if (name.find("x4") != std::string::npos || name.find("up4x") != std::string::npos) return 4;
    if (name.find("x3") != std::string::npos || name.find("up3x") != std::string::npos) return 3;
    if (name.find("x2") != std::string::npos || name.find("up2x") != std::string::npos) return 2;
    return 0;
}

static int cuganPrepadding(int scale)
{
    if (scale == 3) return 14;
    if (scale == 4) return 19;
    return 18;
}

// 8 dihedral transforms used for TTA; flipped back and averaged after inference.
enum Dihedral : int {
    D_IDENTITY = 0, D_FLIP_H, D_FLIP_V, D_ROT180,
    D_TRANSPOSE, D_ANTI_TRANSPOSE, D_ROT90, D_ROT270
};

static ncnn::Mat transformRGB(const ncnn::Mat& src, Dihedral t)
{
    const int w = src.w, h = src.h;
    const bool swap = (t >= D_TRANSPOSE);
    ncnn::Mat dst(swap ? h : w, swap ? w : h, 3);
    for (int c = 0; c < 3; ++c)
    {
        const float* sp = src.channel(c);
        float* dp = dst.channel(c);
        for (int y = 0; y < h; ++y)
        {
            for (int x = 0; x < w; ++x)
            {
                int sx = x, sy = y;
                switch (t) {
                    case D_IDENTITY:       sx = x;     sy = y;     break;
                    case D_FLIP_H:         sx = w-1-x; sy = y;     break;
                    case D_FLIP_V:         sx = x;     sy = h-1-y; break;
                    case D_ROT180:         sx = w-1-x; sy = h-1-y; break;
                    case D_TRANSPOSE:      sx = y;     sy = x;     break;
                    case D_ANTI_TRANSPOSE: sx = h-1-y; sy = w-1-x; break;
                    case D_ROT90:          sx = y;     sy = w-1-x; break;
                    case D_ROT270:         sx = h-1-y; sy = x;     break;
                }
                int dx = swap ? y : x;
                int dy = swap ? x : y;
                dp[dy * dst.w + dx] = sp[sy * w + sx];
            }
        }
    }
    return dst;
}

static ncnn::Mat inverseTransformRGB(const ncnn::Mat& src, Dihedral t)
{
    // Every dihedral element is its own inverse (reflections) or paired with its transpose.
    static const Dihedral inverseMap[8] = {
        D_IDENTITY, D_FLIP_H, D_FLIP_V, D_ROT180,
        D_TRANSPOSE, D_ANTI_TRANSPOSE, D_ROT270, D_ROT90
    };
    return transformRGB(src, inverseMap[t]);
}

static ncnn::Mat runNetTile(ncnn::Net& net, VkContext& ctx, ncnn::VkCompute& cmd,
                            const ncnn::Mat& input, const char* inName, const char* outName,
                            int& inferenceCalls)
{
    ncnn::VkMat inGpu = uploadRGB(input, ctx, cmd);
    ncnn::VkMat outGpu;
    {
        ncnn::Extractor ex = net.create_extractor();
        ctx.apply(ex);
        int rc = ex.input(inName, inGpu);
        if (rc != 0) return ncnn::Mat();
        rc = ex.extract(outName, outGpu, cmd);
        if (rc != 0) return ncnn::Mat();
    }
    ++inferenceCalls;
    ncnn::Mat result = downloadRGB(outGpu, ctx, cmd);
    cmd.submit_and_wait();
    cmd.reset();
    return result;
}

} // namespace

@implementation NCInferenceResult
@end

@implementation NCVulkanEngine {
    NSString* _modelRoot;
    std::unique_ptr<ncnn::Net> _net;
    NCModelKind _loadedKind;
    NSString* _loadedModelName;
    std::string _inputBlob;
    std::string _outputBlob;
    int _scale;
    int _prepadding;
    int _rifePad;
}

+ (BOOL)isVulkanAvailable
{
    return ncnn::get_gpu_count() > 0;
}

+ (NSString *)gpuDeviceName
{
    const ncnn::VulkanDevice* dev = ncnn::get_gpu_device(0);
    return dev ? [NSString stringWithUTF8String:dev->info.device_name()] : @"No Vulkan device";
}

+ (uint32_t)heapBudgetMB
{
    const ncnn::VulkanDevice* dev = ncnn::get_gpu_device(0);
    return dev ? dev->get_heap_budget() : 0;
}

+ (BOOL)loadPipelineCacheAtPath:(NSString *)path
{
    const ncnn::VulkanDevice* dev = ncnn::get_gpu_device(0);
    if (!dev)
        return NO;
    @synchronized (self) {
        if (!g_pipelineCache)
            g_pipelineCache = new ncnn::PipelineCache(dev);
        if (g_pipelineCache->load_cache([path fileSystemRepresentation]) != 0)
            return NO;
        g_cachePath = [path copy];
        return YES;
    }
}

+ (BOOL)savePipelineCacheAtPath:(NSString *)path
{
    @synchronized (self) {
        if (!g_pipelineCache || g_pipelineCache->size() == 0)
            return NO;
        NSString* dir = path.stringByDeletingLastPathComponent;
        [[NSFileManager defaultManager] createDirectoryAtPath:dir
                                  withIntermediateDirectories:YES
                                                   attributes:nil
                                                        error:nil];
        return g_pipelineCache->save_cache([path fileSystemRepresentation]) == 0;
    }
}

- (instancetype)initWithModelRoot:(NSString *)modelRoot
{
    self = [super init];
    if (self)
    {
        _modelRoot = [modelRoot copy];
        _loadedKind = NCModelKindNone;
        _loadedModelName = @"";
        _scale = 1;
        _prepadding = 0;
        _rifePad = 0;
    }
    return self;
}

- (void)dealloc
{
    _net.reset();
}

- (NCModelKind)loadedKind { return _loadedKind; }
- (NSString *)loadedModelName { return _loadedModelName; }

- (BOOL)configureNetWithError:(NSError **)error
{
    if (![NCVulkanEngine isVulkanAvailable])
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:100
            userInfo:@{NSLocalizedDescriptionKey: @"未检测到 Vulkan/Metal GPU 设备，拒绝回退 CPU 推理"}];
        return NO;
    }
    @synchronized ([NCVulkanEngine class]) {
        if (!g_pipelineCache)
            g_pipelineCache = new ncnn::PipelineCache(ncnn::get_gpu_device(0));
    }

    _net.reset(new ncnn::Net());
    _net->opt = makeGPUOption();
    _net->set_vulkan_device(0);
    _net->register_custom_layer("rife.Warp", venhance_zdy::RIFEWarp_layer_creator);
    return YES;
}

- (BOOL)loadRIFEWithName:(NSString *)modelName error:(NSError **)error
{
    std::string name = modelName.UTF8String;
    int pad = rifePadForModel(name);
    if (pad < 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:101
            userInfo:@{NSLocalizedDescriptionKey: @"仅支持 RIFE v4 系列单网络模型"}];
        return NO;
    }
    if (![self configureNetWithError:error])
        return NO;

    NSString* dir = [_modelRoot stringByAppendingPathComponent:[@"rife/" stringByAppendingString:modelName]];
    NSString* param = [dir stringByAppendingPathComponent:@"flownet.param"];
    NSString* bin = [dir stringByAppendingPathComponent:@"flownet.bin"];
    if (_net->load_param([param fileSystemRepresentation]) != 0 ||
        _net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:102
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"RIFE 模型加载失败: %@", modelName]}];
        _net.reset();
        return NO;
    }
    _loadedKind = NCModelKindRIFE;
    _loadedModelName = [modelName copy];
    _rifePad = pad;
    _inputBlob = "in0";
    _outputBlob = "out0";
    return YES;
}

- (BOOL)loadRealESRGANWithRelativePath:(NSString *)relativePath error:(NSError **)error
{
    if (![self configureNetWithError:error])
        return NO;
    NSString* base = [_modelRoot stringByAppendingPathComponent:@"realesrgan"];
    NSString* stem = [relativePath stringByDeletingPathExtension];
    NSString* param = [base stringByAppendingPathComponent:[stem stringByAppendingString:@".param"]];
    NSString* bin = [base stringByAppendingPathComponent:[stem stringByAppendingString:@".bin"]];
    if (_net->load_param([param fileSystemRepresentation]) != 0 ||
        _net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:103
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Real-ESRGAN 模型加载失败: %@", relativePath]}];
        _net.reset();
        return NO;
    }
    _loadedKind = NCModelKindRealESRGAN;
    _loadedModelName = [stem copy];
    _scale = parseScale(stem.UTF8String);
    _prepadding = 10;
    _inputBlob = "data";
    _outputBlob = "output";
    return YES;
}

- (BOOL)loadRealCUGANWithRelativePath:(NSString *)relativePath error:(NSError **)error
{
    if (![self configureNetWithError:error])
        return NO;
    NSString* param = [_modelRoot stringByAppendingPathComponent:
        [[@"realcugan/" stringByAppendingString:relativePath] stringByAppendingString:@".param"]];
    NSString* bin = [_modelRoot stringByAppendingPathComponent:
        [[@"realcugan/" stringByAppendingString:relativePath] stringByAppendingString:@".bin"]];
    if (_net->load_param([param fileSystemRepresentation]) != 0 ||
        _net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:104
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Real-CUGAN 模型加载失败: %@", relativePath]}];
        _net.reset();
        return NO;
    }
    _loadedKind = NCModelKindRealCUGAN;
    _loadedModelName = [relativePath copy];
    _scale = parseScale(relativePath.lastPathComponent.UTF8String);
    _prepadding = cuganPrepadding(_scale);
    _inputBlob = "in0";
    _outputBlob = "out0";
    return YES;
}

- (nullable NSData *)interpolateFrameA:(NSData *)frameA
                                frameB:(NSData *)frameB
                                 width:(int)width
                                height:(int)height
                              timestep:(float)timestep
                                result:(NCInferenceResult **)result
{
    NCInferenceResult* res = [[NCInferenceResult alloc] init];
    res.deviceName = [NCVulkanEngine gpuDeviceName];
    res.backend = @"ncnn Vulkan (MoltenVK -> Metal)";
    res.usedGPU = [NCVulkanEngine isVulkanAvailable];
    if (result) *result = res;

    if (_loadedKind != NCModelKindRIFE || !_net || width <= 0 || height <= 0 ||
        frameA.length < (NSUInteger)width * height * 4 ||
        frameB.length < (NSUInteger)width * height * 4)
    {
        res.errorMessage = @"RIFE 模型未加载或输入尺寸无效";
        return nil;
    }

    const auto start = Clock::now();
    VkContext ctx(*_net);
    ncnn::VkCompute cmd(ctx.vkdev);

    const int paddedW = alignUp(width, _rifePad);
    const int paddedH = alignUp(height, _rifePad);
    ncnn::Mat in0 = padRGB(bgraToRGBFloat((const uint8_t*)frameA.bytes, width, height),
                           0, paddedH - height, 0, paddedW - width);
    ncnn::Mat in1 = padRGB(bgraToRGBFloat((const uint8_t*)frameB.bytes, width, height),
                           0, paddedH - height, 0, paddedW - width);
    ncnn::Mat timestepMap(paddedW, paddedH, 1);
    timestepMap.fill(timestep);

    ncnn::VkMat in0Gpu = uploadRGB(in0, ctx, cmd);
    ncnn::VkMat in1Gpu = uploadRGB(in1, ctx, cmd);
    ncnn::VkMat tsGpu = uploadRGB(timestepMap, ctx, cmd);
    cmd.submit_and_wait();
    cmd.reset();

    // RIFE v4: 4 flow refinement passes + 1 final synthesis pass = 5 flownet calls.
    ncnn::VkMat flows[4];
    int calls = 0;
    for (int fi = 0; fi < 4; ++fi)
    {
        ncnn::Extractor ex = _net->create_extractor();
        ctx.apply(ex);
        if (ex.input("in0", in0Gpu) != 0 || ex.input("in1", in1Gpu) != 0 || ex.input("in2", tsGpu) != 0)
        {
            res.errorMessage = @"RIFE flownet 输入绑定失败";
            return nil;
        }
        for (int k = 0; k < fi; ++k)
        {
            char blobName[16];
            snprintf(blobName, sizeof(blobName), "flow%d", k);
            if (ex.input(blobName, flows[k]) != 0)
            {
                res.errorMessage = @"RIFE flownet 反馈绑定失败";
                return nil;
            }
        }
        char outName[16];
        snprintf(outName, sizeof(outName), "flow%d", fi);
        if (ex.extract(outName, flows[fi], cmd) != 0)
        {
            res.errorMessage = [NSString stringWithFormat:@"RIFE flownet 提取 %s 失败", outName];
            return nil;
        }
        cmd.submit_and_wait();
        cmd.reset();
        ++calls;
    }

    ncnn::VkMat outPaddedGpu;
    {
        ncnn::Extractor ex = _net->create_extractor();
        ctx.apply(ex);
        if (ex.input("in0", in0Gpu) != 0 || ex.input("in1", in1Gpu) != 0 || ex.input("in2", tsGpu) != 0)
        {
            res.errorMessage = @"RIFE 最终合成输入绑定失败";
            return nil;
        }
        for (int k = 0; k < 4; ++k)
        {
            char blobName[16];
            snprintf(blobName, sizeof(blobName), "flow%d", k);
            if (ex.input(blobName, flows[k]) != 0)
            {
                res.errorMessage = @"RIFE 最终合成 flow 绑定失败";
                return nil;
            }
        }
        if (ex.extract("out0", outPaddedGpu, cmd) != 0)
        {
            res.errorMessage = @"RIFE out0 提取失败";
            return nil;
        }
        ++calls;
    }

    ncnn::Mat outPadded = downloadRGB(outPaddedGpu, ctx, cmd);
    cmd.submit_and_wait();

    ncnn::Mat outRGB = cropRGB(outPadded, width, height);
    NSMutableData* outData = [NSMutableData dataWithLength:(NSUInteger)width * height * 4];
    rgbFloatToBGRA(outRGB, (uint8_t*)outData.mutableBytes);

    res.elapsedMs = msSince(start);
    res.inferenceCalls = calls;
    res.tileCount = 1;
    return outData;
}

- (nullable NSData *)superResolveBGRA:(NSData *)frame
                                width:(int)width
                               height:(int)height
                                scale:(int)scale
                             tileSize:(int)tileSize
                                  tta:(BOOL)tta
                               result:(NCInferenceResult **)result
{
    NCInferenceResult* res = [[NCInferenceResult alloc] init];
    res.deviceName = [NCVulkanEngine gpuDeviceName];
    res.backend = @"ncnn Vulkan (MoltenVK -> Metal)";
    res.usedGPU = [NCVulkanEngine isVulkanAvailable];
    if (result) *result = res;

    if ((_loadedKind != NCModelKindRealESRGAN && _loadedKind != NCModelKindRealCUGAN) ||
        !_net || width <= 0 || height <= 0 ||
        frame.length < (NSUInteger)width * height * 4)
    {
        res.errorMessage = @"超分模型未加载或输入尺寸无效";
        return nil;
    }

    const int effectiveScale = scale > 0 ? scale : _scale;
    if (effectiveScale != _scale)
    {
        res.errorMessage = [NSString stringWithFormat:@"模型倍率为 %dx，不能按 %dx 输出", _scale, effectiveScale];
        return nil;
    }

    const auto start = Clock::now();
    VkContext ctx(*_net);
    ncnn::VkCompute cmd(ctx.vkdev);

    const int prepad = _prepadding;
    const int alignReq = (_loadedKind == NCModelKindRealCUGAN && (effectiveScale == 1 || effectiveScale == 3)) ? 4 : 2;
    const int tile = tileSize > 0 ? tileSize : std::max(width, height);
    const int outW = width * effectiveScale;
    const int outH = height * effectiveScale;

    std::vector<uint8_t> outBgra((size_t)outW * outH * 4, 0);
    std::vector<uint8_t> written((size_t)outW * outH, 0);
    const int feather = std::max(1, prepad * effectiveScale / 2);

    ncnn::Mat full = bgraToRGBFloat((const uint8_t*)frame.bytes, width, height);
    const int globalPad = prepad + alignReq;
    ncnn::Mat fullPadded = padRGB(full, globalPad, globalPad, globalPad, globalPad);
    int calls = 0;
    int tileCount = 0;
    const int directions = tta ? 8 : 1;

    for (int y0 = 0; y0 < height; y0 += tile)
    {
        const int y1 = std::min(y0 + tile, height);
        for (int x0 = 0; x0 < width; x0 += tile)
        {
            const int x1 = std::min(x0 + tile, width);
            const int tileW = x1 - x0;
            const int tileH = y1 - y0;
            const int padL = prepad;
            const int padT = prepad;
            const int padR = prepad + ((alignReq - ((tileW + 2 * prepad) % alignReq)) % alignReq);
            const int padB = prepad + ((alignReq - ((tileH + 2 * prepad) % alignReq)) % alignReq);
            const int inW = tileW + padL + padR;
            const int inH = tileH + padT + padB;
            const int outTileW = tileW * effectiveScale;
            const int outTileH = tileH * effectiveScale;

            std::vector<float> accum((size_t)outTileW * outTileH * 3, 0.f);

            for (int ti = 0; ti < directions; ++ti)
            {
                // Origin in fullPadded (which has `globalPad` border around the source frame).
                const int srcX = globalPad + x0 - padL;
                const int srcY = globalPad + y0 - padT;
                ncnn::Mat tileInput(inW, inH, 3);
                for (int c = 0; c < 3; ++c)
                {
                    const float* sp = fullPadded.channel(c);
                    float* dp = tileInput.channel(c);
                    for (int ry = 0; ry < inH; ++ry)
                        memcpy(dp + ry * inW, sp + (srcY + ry) * fullPadded.w + srcX, sizeof(float) * inW);
                }

                ncnn::Mat transformed = tta ? transformRGB(tileInput, static_cast<Dihedral>(ti)) : tileInput;
                ncnn::Mat inferred = runNetTile(*_net, ctx, cmd, transformed,
                                                _inputBlob.c_str(), _outputBlob.c_str(), calls);
                if (inferred.empty())
                {
                    res.errorMessage = @"超分推理失败";
                    return nil;
                }
                ncnn::Mat restored = tta ? inverseTransformRGB(inferred, static_cast<Dihedral>(ti)) : inferred;

                // Center crop corresponds to the tile without prepadding.
                const int offX = padL * effectiveScale;
                const int offY = padT * effectiveScale;
                for (int c = 0; c < 3; ++c)
                {
                    const float* sp = restored.channel(c);
                    float* dp = accum.data() + (size_t)c * outTileW * outTileH;
                    for (int ry = 0; ry < outTileH; ++ry)
                        memcpy(dp + ry * outTileW,
                               sp + (offY + ry) * restored.w + offX,
                               sizeof(float) * outTileW);
                }
            }

            ncnn::Mat tileRGB(outTileW, outTileH, 3);
            const float inv = 1.0f / directions;
            for (int c = 0; c < 3; ++c)
            {
                float* dp = tileRGB.channel(c);
                const float* ap = accum.data() + (size_t)c * outTileW * outTileH;
                for (int i = 0; i < outTileW * outTileH; ++i)
                    dp[i] = ap[i] * inv;
            }

            // Convert to BGRA with feather blend into the output image at (x0*scale, y0*scale)
            const int ox = x0 * effectiveScale;
            const int oy = y0 * effectiveScale;
            const int tw = tileRGB.w, th = tileRGB.h;
            for (int ry = 0; ry < th; ++ry)
            {
                for (int rx = 0; rx < tw; ++rx)
                {
                    const int dstIdx = ((oy + ry) * outW + (ox + rx)) * 4;
                    const int wIdx = (oy + ry) * outW + (ox + rx);
                    float r = std::min(std::max(tileRGB.channel(0)[ry * tw + rx] * 255.f + 0.5f, 0.f), 255.f);
                    float g = std::min(std::max(tileRGB.channel(1)[ry * tw + rx] * 255.f + 0.5f, 0.f), 255.f);
                    float b = std::min(std::max(tileRGB.channel(2)[ry * tw + rx] * 255.f + 0.5f, 0.f), 255.f);
                    if (written[wIdx])
                    {
                        const int edge = std::min(std::min(rx, tw - 1 - rx), std::min(ry, th - 1 - ry));
                        const float alpha = std::min(1.f, (edge + 1.f) / feather);
                        r = outBgra[dstIdx + 2] * (1.f - alpha) + r * alpha;
                        g = outBgra[dstIdx + 1] * (1.f - alpha) + g * alpha;
                        b = outBgra[dstIdx + 0] * (1.f - alpha) + b * alpha;
                    }
                    outBgra[dstIdx + 0] = static_cast<uint8_t>(b + 0.5f);
                    outBgra[dstIdx + 1] = static_cast<uint8_t>(g + 0.5f);
                    outBgra[dstIdx + 2] = static_cast<uint8_t>(r + 0.5f);
                    outBgra[dstIdx + 3] = 255;
                    written[wIdx] = 1;
                }
            }
            ++tileCount;
        }
    }

    res.elapsedMs = msSince(start);
    res.inferenceCalls = calls;
    res.tileCount = tileCount;
    return [NSData dataWithBytes:outBgra.data() length:outBgra.size()];
}

- (nullable NSArray<NSNumber *> *)benchmarkWithWidth:(int)width
                                              height:(int)height
                                          iterations:(int)iterations
{
    if (!_net || width <= 0 || height <= 0 || iterations <= 0)
        return nil;
    NSMutableArray<NSNumber*>* samples = [NSMutableArray arrayWithCapacity:iterations];
    NSMutableData* frame = [NSMutableData dataWithLength:(NSUInteger)width * height * 4];
    memset(frame.mutableBytes, 128, frame.length);

    for (int i = 0; i < iterations; ++i)
    {
        NCInferenceResult* res = nil;
        NSData* out = nil;
        if (_loadedKind == NCModelKindRIFE)
            out = [self interpolateFrameA:frame frameB:frame width:width height:height timestep:0.5f result:&res];
        else
            out = [self superResolveBGRA:frame width:width height:height scale:_scale
                               tileSize:std::min(128, std::max(width, height)) tta:NO result:&res];
        if (!out || res.errorMessage)
            return nil;
        [samples addObject:@(res.elapsedMs)];
    }
    return samples;
}

@end
