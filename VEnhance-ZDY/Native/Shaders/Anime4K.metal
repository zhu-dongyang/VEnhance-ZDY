// Original Metal compute shaders for anime-style edge-guided enhancement.
// Independently written in MSL; NOT a direct port of Anime4K GLSL files.
// Pixel layout: tightly packed 32-bit BGRA (uint8 x 4).

#include <metal_stdlib>
using namespace metal;

struct Params {
    int inW;
    int inH;
    int outW;
    int outH;
};

static inline float luma(float3 bgr) {
    return bgr.z * 0.299f + bgr.y * 0.587f + bgr.x * 0.114f;
}

static inline float3 toFloat3(uchar4 px) {
    return float3(float(px.x), float(px.y), float(px.z));
}

static inline uchar4 toUchar4(float3 bgr) {
    float3 c = clamp(bgr, 0.0f, 255.0f);
    return uchar4(uchar(c.x + 0.5f), uchar(c.y + 0.5f), uchar(c.z + 0.5f), 255);
}

static inline float3 sampleClamped(device const uchar4* buf, int w, int h, int x, int y) {
    int cx = clamp(x, 0, w - 1);
    int cy = clamp(y, 0, h - 1);
    return toFloat3(buf[cy * w + cx]);
}

// Edge-guided restoration: Sobel magnitude controls unsharp strength so flat
// regions stay clean while line art gains crispness.
kernel void anime4kRestore(device const uchar4* inBuf [[buffer(0)]],
                           device uchar4* outBuf [[buffer(1)]],
                           constant Params& p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.inW) || gid.y >= uint(p.inH)) return;
    int x = int(gid.x);
    int y = int(gid.y);

    float3 c  = sampleClamped(inBuf, p.inW, p.inH, x, y);
    float3 l  = sampleClamped(inBuf, p.inW, p.inH, x - 1, y);
    float3 r  = sampleClamped(inBuf, p.inW, p.inH, x + 1, y);
    float3 u  = sampleClamped(inBuf, p.inW, p.inH, x, y - 1);
    float3 d  = sampleClamped(inBuf, p.inW, p.inH, x, y + 1);
    float3 ul = sampleClamped(inBuf, p.inW, p.inH, x - 1, y - 1);
    float3 ur = sampleClamped(inBuf, p.inW, p.inH, x + 1, y - 1);
    float3 dl = sampleClamped(inBuf, p.inW, p.inH, x - 1, y + 1);
    float3 dr = sampleClamped(inBuf, p.inW, p.inH, x + 1, y + 1);

    float gx = -luma(ul) - 2.0f * luma(l) - luma(dl)
               + luma(ur) + 2.0f * luma(r) + luma(dr);
    float gy = -luma(ul) - 2.0f * luma(u) - luma(ur)
               + luma(dl) + 2.0f * luma(d) + luma(dr);
    float edge = sqrt(gx * gx + gy * gy) / 255.0f;
    float strength = clamp(edge * 1.6f, 0.0f, 0.55f);

    float3 avg4 = (l + r + u + d) * 0.25f;
    float3 detail = c - avg4;
    float3 outC = c + detail * strength * 1.8f;
    outBuf[y * p.outW + x] = toUchar4(outC);
}

// Edge-directed 2x upscale: bilinear base plus directional gradient sharpening.
kernel void anime4kUpscale2x(device const uchar4* inBuf [[buffer(0)]],
                             device uchar4* outBuf [[buffer(1)]],
                             constant Params& p [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.outW) || gid.y >= uint(p.outH)) return;
    float fx = (float(gid.x) + 0.5f) * 0.5f - 0.5f;
    float fy = (float(gid.y) + 0.5f) * 0.5f - 0.5f;
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float ax = clamp(fx - float(x0), 0.0f, 1.0f);
    float ay = clamp(fy - float(y0), 0.0f, 1.0f);

    float3 c00 = sampleClamped(inBuf, p.inW, p.inH, x0,     y0);
    float3 c10 = sampleClamped(inBuf, p.inW, p.inH, x0 + 1, y0);
    float3 c01 = sampleClamped(inBuf, p.inW, p.inH, x0,     y0 + 1);
    float3 c11 = sampleClamped(inBuf, p.inW, p.inH, x0 + 1, y0 + 1);
    float3 base = mix(mix(c00, c10, ax), mix(c01, c11, ax), ay);

    float gx = luma(c10) - luma(c00);
    float gy = luma(c01) - luma(c00);
    float edge = sqrt(gx * gx + gy * gy) / 255.0f;
    float boost = clamp(edge * 2.0f, 0.0f, 0.45f);
    float3 lap = (c00 + c10 + c01 + c11) * 0.25f - base;
    outBuf[gid.y * p.outW + gid.x] = toUchar4(base - lap * boost);
}

// Bilateral-style denoise followed by light edge-preserving sharpening.
kernel void anime4kDenoiseSharpen(device const uchar4* inBuf [[buffer(0)]],
                                  device uchar4* outBuf [[buffer(1)]],
                                  constant Params& p [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.inW) || gid.y >= uint(p.inH)) return;
    int x = int(gid.x);
    int y = int(gid.y);
    float3 center = sampleClamped(inBuf, p.inW, p.inH, x, y);
    float lc = luma(center);

    float3 sum = float3(0.0f);
    float wsum = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float3 s = sampleClamped(inBuf, p.inW, p.inH, x + dx, y + dy);
            float diff = luma(s) - lc;
            float spatial = exp(-float(dx * dx + dy * dy) * 0.25f);
            float rangeW = exp(-diff * diff / (2.0f * 22.0f * 22.0f));
            float w = spatial * rangeW;
            sum += s * w;
            wsum += w;
        }
    }
    float3 smooth = sum / max(wsum, 0.0001f);
    float3 sharpened = smooth + (center - smooth) * 0.55f;
    outBuf[y * p.outW + x] = toUchar4(sharpened);
}
