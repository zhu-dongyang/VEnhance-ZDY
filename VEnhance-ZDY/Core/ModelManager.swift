import Foundation

final class ModelManager {
    static let shared = ModelManager()

    let root: URL
    private let cachePath: URL

    init() {
        let bundleRoot = Bundle.main.resourceURL?.appendingPathComponent("Models", isDirectory: true)
        root = bundleRoot ?? FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Models", isDirectory: true)
        cachePath = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("ncnn_pipeline_cache.bin")
    }

    func initialize() {
        _ = NCVulkanEngine.loadPipelineCache(atPath: cachePath.path)
    }

    func saveCache() {
        _ = NCVulkanEngine.savePipelineCache(atPath: cachePath.path)
    }

    var vulkanAvailable: Bool { NCVulkanEngine.isVulkanAvailable() }
    var gpuName: String { NCVulkanEngine.gpuDeviceName() }
    var heapBudgetMB: UInt32 { NCVulkanEngine.heapBudgetMB() }
    var metalAvailable: Bool { NCMetalBridge.isMetalAvailable() }
    var metalName: String { NCMetalBridge.deviceName() }

    func fileExists(_ relativePath: String) -> Bool {
        FileManager.default.fileExists(atPath: root.appendingPathComponent(relativePath).path)
    }

    func fileSize(_ relativePath: String) -> Int64 {
        let attrs = try? FileManager.default.attributesOfItem(
            atPath: root.appendingPathComponent(relativePath).path)
        return (attrs?[.size] as? NSNumber)?.int64Value ?? 0
    }

    var rifeModels: [String] {
        ["rife-v4.26", "rife-v4.25-lite", "rife-v4.25", "rife-v4.6"]
            .filter { fileExists("rife/\($0)/flownet.bin") }
    }

    var srModels: [ModelOption] {
        let esrgan: [ModelOption] = [
            ModelOption(id: "realesr-animevideov3-x2", engine: .realESRGAN,
                        relativePath: "realesr-animevideov3-x2", scale: 2,
                        displayName: "animevideov3 x2",
                        note: "动画专用，轻量快速", sizeBytes: 1_250_541),
            ModelOption(id: "realesr-animevideov3-x3", engine: .realESRGAN,
                        relativePath: "realesr-animevideov3-x3", scale: 3,
                        displayName: "animevideov3 x3",
                        note: "动画专用，3 倍放大", sizeBytes: 1_250_541),
            ModelOption(id: "realesr-animevideov3-x4", engine: .realESRGAN,
                        relativePath: "realesr-animevideov3-x4", scale: 4,
                        displayName: "animevideov3 x4",
                        note: "动画专用，4 倍放大", sizeBytes: 1_250_445),
            ModelOption(id: "realesrgan-plus-x4", engine: .realESRGAN,
                        relativePath: "realesrgan-plus-x4", scale: 4,
                        displayName: "Real-ESRGAN+ x4",
                        note: "真人/通用最高画质，体积较大", sizeBytes: 33_540_549),
            ModelOption(id: "realesrgan-plus-anime-x4", engine: .realESRGAN,
                        relativePath: "realesrgan-plus-anime-x4", scale: 4,
                        displayName: "Real-ESRGAN+ Anime x4",
                        note: "动画高画质", sizeBytes: 8_973_790),
            ModelOption(id: "realesr-generalv3-x4", engine: .realESRGAN,
                        relativePath: "realesr-generalv3-x4", scale: 4,
                        displayName: "generalv3 x4",
                        note: "通用真实感，抑制伪影", sizeBytes: 4_860_472)
        ]
        let cugan: [ModelOption] = [
            ModelOption(id: "models-se/up2x-no-denoise", engine: .realCUGAN,
                        relativePath: "models-se/up2x-no-denoise", scale: 2,
                        displayName: "CUGAN SE 2x 无降噪",
                        note: "动画线条保真", sizeBytes: 2_578_409),
            ModelOption(id: "models-se/up2x-conservative", engine: .realCUGAN,
                        relativePath: "models-se/up2x-conservative", scale: 2,
                        displayName: "CUGAN SE 2x 保守",
                        note: "轻微降噪，保持原画风", sizeBytes: 2_578_409),
            ModelOption(id: "models-se/up2x-denoise3x", engine: .realCUGAN,
                        relativePath: "models-se/up2x-denoise3x", scale: 2,
                        displayName: "CUGAN SE 2x 强降噪",
                        note: "老动画噪点修复", sizeBytes: 2_578_409),
            ModelOption(id: "models-se/up3x-no-denoise", engine: .realCUGAN,
                        relativePath: "models-se/up3x-no-denoise", scale: 3,
                        displayName: "CUGAN SE 3x 无降噪",
                        note: "动画 3 倍放大", sizeBytes: 2_582_865),
            ModelOption(id: "models-se/up4x-no-denoise", engine: .realCUGAN,
                        relativePath: "models-se/up4x-no-denoise", scale: 4,
                        displayName: "CUGAN SE 4x 无降噪",
                        note: "动画 4 倍放大", sizeBytes: 2_823_366),
            ModelOption(id: "models-pro/up2x-no-denoise", engine: .realCUGAN,
                        relativePath: "models-pro/up2x-no-denoise", scale: 2,
                        displayName: "CUGAN Pro 2x 无降噪",
                        note: "Pro 模型族，平衡画质", sizeBytes: 2_578_413),
            ModelOption(id: "models-pro/up3x-no-denoise", engine: .realCUGAN,
                        relativePath: "models-pro/up3x-no-denoise", scale: 3,
                        displayName: "CUGAN Pro 3x 无降噪",
                        note: "Pro 模型族，3 倍放大", sizeBytes: 2_582_869)
        ]
        return (esrgan + cugan).filter {
            fileExists("\($0.engine == .realESRGAN ? "realesrgan" : "realcugan")/\($0.relativePath).bin")
        }
    }

    func option(for id: String) -> ModelOption? {
        srModels.first { $0.id == id }
    }
}
