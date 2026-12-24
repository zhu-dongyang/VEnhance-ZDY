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
#include <utility>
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

// 两类网络各自常驻一份 ncnn::Net：补帧 + 超分组合设计时无需逐帧重载权重与重建 pipeline。
struct NetSlot {
    std::unique_ptr<ncnn::Net> net;
    std::string name;
    NCModelKind kind = NCModelKindNone;
    std::string inputBlob;
    std::string outputBlob;
    int scale = 1;
    int prepadding = 0;
    int rifePad = 0;
};

} // namespace

@implementation NCInferenceResult
@end

@implementation NCVulkanEngine {
    NSString* _modelRoot;
    NetSlot _rifeSlot;
    NetSlot _srSlot;
    NCModelKind _loadedKind;
    NSString* _loadedModelName;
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
    }
    return self;
}

- (void)dealloc
{
    // NetSlot 中的 unique_ptr 会自动释放两份 ncnn::Net。
}

- (NCModelKind)loadedKind { return _loadedKind; }
- (NSString *)loadedModelName { return _loadedModelName; }

- (BOOL)configureNet:(std::unique_ptr<ncnn::Net>&)net error:(NSError **)error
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

    net.reset(new ncnn::Net());
    net->opt = makeGPUOption();
    net->set_vulkan_device(0);
    net->register_custom_layer("rife.Warp", venhance_zdy::RIFEWarp_layer_creator);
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
    // 已常驻则直接返回，避免补帧/超分组合时逐帧重载权重。
    if (_rifeSlot.net && _rifeSlot.kind == NCModelKindRIFE && _rifeSlot.name == name)
        return YES;
    if (![self configureNet:_rifeSlot.net error:error])
        return NO;

    NSString* dir = [_modelRoot stringByAppendingPathComponent:[@"rife/" stringByAppendingString:modelName]];
    NSString* param = [dir stringByAppendingPathComponent:@"flownet.param"];
    NSString* bin = [dir stringByAppendingPathComponent:@"flownet.bin"];
    if (_rifeSlot.net->load_param([param fileSystemRepresentation]) != 0 ||
        _rifeSlot.net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:102
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"RIFE 模型加载失败: %@", modelName]}];
        _rifeSlot.net.reset();
        _rifeSlot.name.clear();
        return NO;
    }
    _rifeSlot.name = name;
    _rifeSlot.kind = NCModelKindRIFE;
    _rifeSlot.rifePad = pad;
    _rifeSlot.inputBlob = "in0";
    _rifeSlot.outputBlob = "out0";
    _loadedKind = NCModelKindRIFE;
    _loadedModelName = [modelName copy];
    return YES;
}

- (BOOL)loadRealESRGANWithRelativePath:(NSString *)relativePath error:(NSError **)error
{
    NSString* stem = [relativePath stringByDeletingPathExtension];
    std::string stemKey = stem.UTF8String;
    if (_srSlot.net && _srSlot.kind == NCModelKindRealESRGAN && _srSlot.name == stemKey)
        return YES;
    if (![self configureNet:_srSlot.net error:error])
        return NO;

    NSString* base = [_modelRoot stringByAppendingPathComponent:@"realesrgan"];
    NSString* param = [base stringByAppendingPathComponent:[stem stringByAppendingString:@".param"]];
    NSString* bin = [base stringByAppendingPathComponent:[stem stringByAppendingString:@".bin"]];
    if (_srSlot.net->load_param([param fileSystemRepresentation]) != 0 ||
        _srSlot.net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:103
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Real-ESRGAN 模型加载失败: %@", relativePath]}];
        _srSlot.net.reset();
        _srSlot.name.clear();
        return NO;
    }
    _srSlot.name = stemKey;
    _srSlot.kind = NCModelKindRealESRGAN;
    _srSlot.scale = parseScale(stem.UTF8String);
    _srSlot.prepadding = 10;
    _srSlot.inputBlob = "data";
    _srSlot.outputBlob = "output";
    _loadedKind = NCModelKindRealESRGAN;
    _loadedModelName = [stem copy];
    return YES;
}

- (BOOL)loadRealCUGANWithRelativePath:(NSString *)relativePath error:(NSError **)error
{
    std::string relKey = relativePath.UTF8String;
    if (_srSlot.net && _srSlot.kind == NCModelKindRealCUGAN && _srSlot.name == relKey)
        return YES;
    if (![self configureNet:_srSlot.net error:error])
        return NO;

    NSString* param = [_modelRoot stringByAppendingPathComponent:
        [[@"realcugan/" stringByAppendingString:relativePath] stringByAppendingString:@".param"]];
    NSString* bin = [_modelRoot stringByAppendingPathComponent:
        [[@"realcugan/" stringByAppendingString:relativePath] stringByAppendingString:@".bin"]];
    if (_srSlot.net->load_param([param fileSystemRepresentation]) != 0 ||
        _srSlot.net->load_model([bin fileSystemRepresentation]) != 0)
    {
        if (error) *error = [NSError errorWithDomain:@"VEnhance-ZDY" code:104
            userInfo:@{NSLocalizedDescriptionKey: [NSString stringWithFormat:@"Real-CUGAN 模型加载失败: %@", relativePath]}];
        _srSlot.net.reset();
        _srSlot.name.clear();
        return NO;
    }
    _srSlot.name = relKey;
    _srSlot.kind = NCModelKindRealCUGAN;
    _srSlot.scale = parseScale(relativePath.lastPathComponent.UTF8String);
    _srSlot.prepadding = cuganPrepadding(_srSlot.scale);
    _srSlot.inputBlob = "in0";
    _srSlot.outputBlob = "out0";
    _loadedKind = NCModelKindRealCUGAN;
    _loadedModelName = [relativePath copy];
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

    if (_rifeSlot.kind != NCModelKindRIFE || !_rifeSlot.net || width <= 0 || height <= 0 ||
        frameA.length < (NSUInteger)width * height * 4 ||
        frameB.length < (NSUInteger)width * height * 4)
    {
        res.errorMessage = @"RIFE 模型未加载或输入尺寸无效";
        return nil;
    }

    const auto start = Clock::now();
    VkContext ctx(*_rifeSlot.net);
    ncnn::VkCompute cmd(ctx.vkdev);

    const int paddedW = alignUp(width, _rifeSlot.rifePad);
    const int paddedH = alignUp(height, _rifeSlot.rifePad);
    ncnn::Mat in0 = padRGB(bgraToRGBFloat((const uint8_t*)frameA.bytes, width, height),
                           0, paddedH - height, 0, paddedW - width);
    ncnn::Mat in1 = padRGB(bgraToRGBFloat((const uint8_t*)frameB.bytes, width, height),
                           0, paddedH - height, 0, paddedW - width);
    ncnn::Mat timestepMap(paddedW, paddedH, 1);
    timestepMap.fill(timestep);

    // 上传、推理、下载录制进同一个 VkCompute，只做一次 GPU 同步。
    ncnn::VkMat in0Gpu = uploadRGB(in0, ctx, cmd);
    ncnn::VkMat in1Gpu = uploadRGB(in1, ctx, cmd);
    ncnn::VkMat tsGpu = uploadRGB(timestepMap, ctx, cmd);

    // RIFE v4.26 / v4.25-lite 的 flownet.param 是单次前向网络：
    // 输入 in0 / in1（RGB float 0..1）与 in2（与画面同尺寸的 1 通道 timestep 常量图），
    // 直接输出 out0；图中不存在 flow0..flow3 这些可提取的 blob。
    int calls = 0;
    ncnn::VkMat outPaddedGpu;
    {
        ncnn::Extractor ex = _rifeSlot.net->create_extractor();
        ctx.apply(ex);
        if (ex.input("in0", in0Gpu) != 0 || ex.input("in1", in1Gpu) != 0 || ex.input("in2", tsGpu) != 0)
        {
            res.errorMessage = @"RIFE 输入绑定失败";
            return nil;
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
    cmd.reset();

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

    if ((_srSlot.kind != NCModelKindRealESRGAN && _srSlot.kind != NCModelKindRealCUGAN) ||
        !_srSlot.net || width <= 0 || height <= 0 ||
        frame.length < (NSUInteger)width * height * 4)
    {
        res.errorMessage = @"超分模型未加载或输入尺寸无效";
        return nil;
    }

    const int effectiveScale = scale > 0 ? scale : _srSlot.scale;
    if (effectiveScale != _srSlot.scale)
    {
        res.errorMessage = [NSString stringWithFormat:@"模型倍率为 %dx，不能按 %dx 输出", _srSlot.scale, effectiveScale];
        return nil;
    }

    const auto start = Clock::now();
    VkContext ctx(*_srSlot.net);
    ncnn::VkCompute cmd(ctx.vkdev);

    const int prepad = _srSlot.prepadding;
    const int alignReq = (_srSlot.kind == NCModelKindRealCUGAN && (effectiveScale == 1 || effectiveScale == 3)) ? 4 : 2;
    // 单个 tile 的输入面积上限：即使外部传入 0（整帧）或超大值，也强制分块，
    // 避免 MoltenVK/ncnn 一次性分配数百 MB 特征图造成 GPU OOM 闪退。
    int tile = tileSize > 0 ? tileSize : std::max(width, height);
    const long long maxTileArea = 200LL * 200LL;
    if ((long long)tile * tile > maxTileArea) tile = 200;
    tile = std::max(32, tile);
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
    const float inv = 1.0f / directions;

    struct TileGeom {
        int x0, y0, tileW, tileH, padL, padT, padR, padB, inW, inH, outTileW, outTileH;
    };
    std::vector<TileGeom> tiles;
    for (int y0 = 0; y0 < height; y0 += tile)
    {
        const int y1 = std::min(y0 + tile, height);
        for (int x0 = 0; x0 < width; x0 += tile)
        {
            const int x1 = std::min(x0 + tile, width);
            TileGeom g;
            g.x0 = x0; g.y0 = y0;
            g.tileW = x1 - x0; g.tileH = y1 - y0;
            g.padL = prepad; g.padT = prepad;
            g.padR = prepad + ((alignReq - ((g.tileW + 2 * prepad) % alignReq)) % alignReq);
            g.padB = prepad + ((alignReq - ((g.tileH + 2 * prepad) % alignReq)) % alignReq);
            g.inW = g.tileW + g.padL + g.padR;
            g.inH = g.tileH + g.padT + g.padB;
            g.outTileW = g.tileW * effectiveScale;
            g.outTileH = g.tileH * effectiveScale;
            tiles.push_back(g);
        }
    }

    // 批量录制多个 tile（含其 TTA 方向）到同一个 VkCompute，一次 submit_and_wait
    // 取代原先「每个 tile 一次同步」，让 GPU 流水线连续执行；用显存预算限制批大小。
    struct BatchJob {
        ncnn::Mat inputCPU;
        ncnn::VkMat inputGPU;
        ncnn::VkMat outputGPU;
        ncnn::Mat outputCPU;
        int tileIndex;
        int dirIndex;
    };
    const int maxBatchTiles = 4;
    const size_t maxBatchBytes = 48ull * 1024 * 1024;

    size_t batchStart = 0;
    while (batchStart < tiles.size())
    {
        size_t batchEnd = batchStart;
        size_t batchBytes = 0;
        while (batchEnd < tiles.size() && batchEnd - batchStart < (size_t)maxBatchTiles)
        {
            const TileGeom& g = tiles[batchEnd];
            // 按 fp32 保守估算单 tile 所有方向的中间/输出显存占用
            const size_t approx = ((size_t)g.inW * g.inH + (size_t)g.outTileW * g.outTileH)
                                  * 3 * 4 * (size_t)directions;
            if (batchEnd > batchStart && batchBytes + approx > maxBatchBytes)
                break;
            batchBytes += approx;
            ++batchEnd;
        }

        std::vector<BatchJob> jobs;
        jobs.reserve((batchEnd - batchStart) * (size_t)directions);
        for (size_t ti = batchStart; ti < batchEnd; ++ti)
        {
            const TileGeom& g = tiles[ti];
            const int srcX = globalPad + g.x0 - g.padL;
            const int srcY = globalPad + g.y0 - g.padT;
            for (int di = 0; di < directions; ++di)
            {
                ncnn::Mat tileInput(g.inW, g.inH, 3);
                for (int c = 0; c < 3; ++c)
                {
                    const float* sp = fullPadded.channel(c);
                    float* dp = tileInput.channel(c);
                    for (int ry = 0; ry < g.inH; ++ry)
                        memcpy(dp + ry * g.inW, sp + (srcY + ry) * fullPadded.w + srcX, sizeof(float) * g.inW);
                }

                BatchJob job;
                job.tileIndex = (int)ti;
                job.dirIndex = di;
                job.inputCPU = tta ? transformRGB(tileInput, static_cast<Dihedral>(di)) : tileInput;
                job.inputGPU = uploadRGB(job.inputCPU, ctx, cmd);
                {
                    ncnn::Extractor ex = _srSlot.net->create_extractor();
                    ctx.apply(ex);
                    if (ex.input(_srSlot.inputBlob.c_str(), job.inputGPU) != 0 ||
                        ex.extract(_srSlot.outputBlob.c_str(), job.outputGPU, cmd) != 0)
                    {
                        res.errorMessage = @"超分推理失败";
                        cmd.reset();
                        return nil;
                    }
                }
                ++calls;
                job.outputCPU = downloadRGB(job.outputGPU, ctx, cmd);
                jobs.push_back(std::move(job));
            }
        }

        // 整个批次只同步一次；此后 CPU 侧数据已就绪，可安全读取并混合。
        cmd.submit_and_wait();
        cmd.reset();

        std::vector<std::vector<float>> accumList(batchEnd - batchStart);
        for (size_t bi = 0; bi < batchEnd - batchStart; ++bi)
        {
            const TileGeom& g = tiles[batchStart + bi];
            accumList[bi].assign((size_t)g.outTileW * g.outTileH * 3, 0.f);
        }
        for (const auto& job : jobs)
        {
            const TileGeom& g = tiles[job.tileIndex];
            if (job.outputCPU.empty())
            {
                res.errorMessage = @"超分推理失败";
                return nil;
            }
            ncnn::Mat restored = tta ? inverseTransformRGB(job.outputCPU, static_cast<Dihedral>(job.dirIndex))
                                     : job.outputCPU;
            std::vector<float>& accum = accumList[job.tileIndex - batchStart];
            const int offX = g.padL * effectiveScale;
            const int offY = g.padT * effectiveScale;
            for (int c = 0; c < 3; ++c)
            {
                const float* sp = restored.channel(c);
                float* dp = accum.data() + (size_t)c * g.outTileW * g.outTileH;
                for (int ry = 0; ry < g.outTileH; ++ry)
                    memcpy(dp + ry * g.outTileW,
                           sp + (offY + ry) * restored.w + offX,
                           sizeof(float) * g.outTileW);
            }
        }
        jobs.clear();

        for (size_t bi = 0; bi < batchEnd - batchStart; ++bi)
        {
            const TileGeom& geom = tiles[batchStart + bi];
            const std::vector<float>& accum = accumList[bi];
            ncnn::Mat tileRGB(geom.outTileW, geom.outTileH, 3);
            for (int c = 0; c < 3; ++c)
            {
                float* dp = tileRGB.channel(c);
                const float* ap = accum.data() + (size_t)c * geom.outTileW * geom.outTileH;
                for (int i = 0; i < geom.outTileW * geom.outTileH; ++i)
                    dp[i] = ap[i] * inv;
            }

            // Convert to BGRA with feather blend into the output image at (x0*scale, y0*scale)
            const int ox = geom.x0 * effectiveScale;
            const int oy = geom.y0 * effectiveScale;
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
        batchStart = batchEnd;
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
    if ((!_rifeSlot.net && !_srSlot.net) || width <= 0 || height <= 0 || iterations <= 0)
        return nil;
    NSMutableArray<NSNumber*>* samples = [NSMutableArray arrayWithCapacity:iterations];
    NSMutableData* frame = [NSMutableData dataWithLength:(NSUInteger)width * height * 4];
    memset(frame.mutableBytes, 128, frame.length);

    for (int i = 0; i < iterations; ++i)
    {
        NCInferenceResult* res = nil;
        NSData* out = nil;
        if (_loadedKind == NCModelKindRIFE && _rifeSlot.net)
            out = [self interpolateFrameA:frame frameB:frame width:width height:height timestep:0.5f result:&res];
        else if (_srSlot.net)
            out = [self superResolveBGRA:frame width:width height:height scale:_srSlot.scale
                               tileSize:std::min(128, std::max(width, height)) tta:NO result:&res];
        else
            return nil;
        if (!out || res.errorMessage)
            return nil;
        [samples addObject:@(res.elapsedMs)];
    }
    return samples;
}

@end
