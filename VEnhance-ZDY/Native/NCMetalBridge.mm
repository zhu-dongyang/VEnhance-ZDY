#import "NCMetalBridge.h"

#import <Metal/Metal.h>

#include <chrono>

@implementation NCMetalBridge {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLComputePipelineState> _restorePSO;
    id<MTLComputePipelineState> _upscalePSO;
    id<MTLComputePipelineState> _denoisePSO;
}

+ (BOOL)isMetalAvailable
{
    return MTLCreateSystemDefaultDevice() != nil;
}

+ (NSString *)deviceName
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    return dev ? dev.name : @"No Metal device";
}

- (instancetype)init
{
    self = [super init];
    if (self)
    {
        _device = MTLCreateSystemDefaultDevice();
        if (!_device)
            return self;
        _queue = [_device newCommandQueue];
        NSError* error = nil;
        id<MTLLibrary> library = [_device newDefaultLibrary];
        if (!library)
        {
            NSLog(@"VEnhance-ZDY: Metal default library unavailable");
            return self;
        }
        _restorePSO = [_device newComputePipelineStateWithFunction:[library newFunctionWithName:@"anime4kRestore"]
                                                             error:&error];
        _upscalePSO = [_device newComputePipelineStateWithFunction:[library newFunctionWithName:@"anime4kUpscale2x"]
                                                             error:&error];
        _denoisePSO = [_device newComputePipelineStateWithFunction:[library newFunctionWithName:@"anime4kDenoiseSharpen"]
                                                             error:&error];
        if (error)
            NSLog(@"VEnhance-ZDY: Metal pipeline error: %@", error.localizedDescription);
    }
    return self;
}

- (nullable NSData *)enhanceBGRA:(NSData *)input
                           width:(int)width
                          height:(int)height
                            mode:(NCAnime4KMode)mode
                       elapsedMs:(double *)elapsedMs
{
    if (!_device || !_queue || width <= 0 || height <= 0 ||
        input.length < (NSUInteger)width * height * 4)
        return nil;

    id<MTLComputePipelineState> pso = nil;
    int outW = width;
    int outH = height;
    switch (mode) {
        case NCAnime4KModeRestore:        pso = _restorePSO; break;
        case NCAnime4KModeUpscale2x:      pso = _upscalePSO; outW = width * 2; outH = height * 2; break;
        case NCAnime4KModeDenoiseSharpen: pso = _denoisePSO; break;
    }
    if (!pso)
        return nil;

    const auto start = std::chrono::steady_clock::now();
    id<MTLBuffer> inBuf = [_device newBufferWithBytes:input.bytes
                                               length:(NSUInteger)width * height * 4
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBuf = [_device newBufferWithLength:(NSUInteger)outW * outH * 4
                                                options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cmd = [_queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:inBuf offset:0 atIndex:0];
    [enc setBuffer:outBuf offset:0 atIndex:1];

    struct Params { int inW, inH, outW, outH; } params = { width, height, outW, outH };
    [enc setBytes:&params length:sizeof(params) atIndex:2];

    const MTLSize tg = MTLSizeMake(16, 16, 1);
    const MTLSize grid = MTLSizeMake((outW + 15) / 16, (outH + 15) / 16, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];

    if (cmd.error)
        return nil;
    if (elapsedMs)
        *elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    return [NSData dataWithBytes:outBuf.contents length:outBuf.length];
}

@end
