#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, NCModelKind) {
    NCModelKindNone NS_SWIFT_NAME(none) = 0,
    NCModelKindRIFE NS_SWIFT_NAME(rife) = 1,
    NCModelKindRealESRGAN NS_SWIFT_NAME(realESRGAN) = 2,
    NCModelKindRealCUGAN NS_SWIFT_NAME(realCUGAN) = 3,
};

@interface NCInferenceResult : NSObject
@property (nonatomic, assign) double elapsedMs;
@property (nonatomic, assign) BOOL usedGPU;
@property (nonatomic, copy) NSString *deviceName;
@property (nonatomic, copy) NSString *backend;
@property (nonatomic, assign) int inferenceCalls;
@property (nonatomic, assign) int tileCount;
@property (nonatomic, copy, nullable) NSString *errorMessage;
@end

@interface NCVulkanEngine : NSObject

/// True when ncnn detects a Vulkan device (MoltenVK -> Metal on iOS).
+ (BOOL)isVulkanAvailable;
+ (NSString *)gpuDeviceName;
+ (uint32_t)heapBudgetMB;

/// Loads a serialized MoltenVK pipeline cache to avoid first-frame SPIR-V -> MSL stalls.
+ (BOOL)loadPipelineCacheAtPath:(NSString *)path;
+ (BOOL)savePipelineCacheAtPath:(NSString *)path;

- (instancetype)initWithModelRoot:(NSString *)modelRoot;

- (BOOL)loadRIFEWithName:(NSString *)modelName error:(NSError * _Nullable * _Nullable)error;
- (BOOL)loadRealESRGANWithRelativePath:(NSString *)relativePath error:(NSError * _Nullable * _Nullable)error;
- (BOOL)loadRealCUGANWithRelativePath:(NSString *)relativePath error:(NSError * _Nullable * _Nullable)error;

/// All pixel buffers are tightly packed 32-bit BGRA (kCVPixelFormatType_32BGRA layout).
- (nullable NSData *)interpolateFrameA:(NSData *)frameA
                                frameB:(NSData *)frameB
                                 width:(int)width
                                height:(int)height
                              timestep:(float)timestep
                                result:(NCInferenceResult * _Nullable * _Nullable)result;

- (nullable NSData *)superResolveBGRA:(NSData *)frame
                                width:(int)width
                               height:(int)height
                                scale:(int)scale
                             tileSize:(int)tileSize
                                  tta:(BOOL)tta
                               result:(NCInferenceResult * _Nullable * _Nullable)result;

/// Runs the real loaded model `iterations` times and reports measured latencies.
/// Returns nil if no model is loaded or input is invalid.
- (nullable NSArray<NSNumber *> *)benchmarkWithWidth:(int)width
                                              height:(int)height
                                          iterations:(int)iterations;

@property (nonatomic, readonly) NCModelKind loadedKind;
@property (nonatomic, readonly, copy) NSString *loadedModelName;

@end

NS_ASSUME_NONNULL_END
