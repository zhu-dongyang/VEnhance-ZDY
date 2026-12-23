#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, NCAnime4KMode) {
    NCAnime4KModeRestore = 0,
    NCAnime4KModeUpscale2x = 1,
    NCAnime4KModeDenoiseSharpen = 2,
};

@interface NCMetalBridge : NSObject

+ (BOOL)isMetalAvailable;
+ (NSString *)deviceName;

/// Runs independently written Metal compute shaders on tightly packed BGRA32 pixels.
/// These are original MSL implementations of edge-guided anime enhancement,
/// NOT direct translations of Anime4K GLSL shaders.
- (nullable NSData *)enhanceBGRA:(NSData *)input
                           width:(int)width
                          height:(int)height
                            mode:(NCAnime4KMode)mode
                       elapsedMs:(double * _Nullable)elapsedMs;

@end

NS_ASSUME_NONNULL_END
