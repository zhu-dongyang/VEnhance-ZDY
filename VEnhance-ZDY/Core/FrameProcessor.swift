import Foundation

struct FrameOutput {
    let data: Data
    let width: Int
    let height: Int
    let inferenceMs: Double
    let gpuUsed: Bool
    let backend: String
    let calls: Int
}

final class FrameProcessor {
    private let engine: NCVulkanEngine
    private let metal: NCMetalBridge
    private let lock = NSLock()
    private var loadedKey = ""

    init(modelRoot: URL) {
        engine = NCVulkanEngine(modelRoot: modelRoot.path)
        metal = NCMetalBridge()
    }

    var gpuDeviceName: String { NCVulkanEngine.gpuDeviceName() }
    var gpuAvailable: Bool { NCVulkanEngine.isVulkanAvailable() }

    func load(config: ProcessingConfig) throws {
        lock.lock(); defer { lock.unlock() }
        var parts: [String] = []
        if config.enableInterpolation { parts.append("rife:" + config.rifeModel) }
        if config.enableSuperResolution {
            if let opt = ModelManager.shared.option(for: config.srModelID) {
                parts.append("\(opt.engine.rawValue):\(opt.relativePath)")
            } else {
                throw NSError(domain: "VEnhance-ZDY", code: 400,
                    userInfo: [NSLocalizedDescriptionKey: "所选超分模型未安装: \(config.srModelID)"])
            }
        }
        let key = parts.joined(separator: "|")
        if key == loadedKey { return }

        // ncnn::Net is not thread-safe; this engine holds one active model at a time.
        // When both interpolation and SR are enabled, we load the SR model first and
        // switch to RIFE only for interpolation calls via explicit reloadTokens.
        if config.enableSuperResolution, let opt = ModelManager.shared.option(for: config.srModelID) {
            var error: NSError?
            let ok = opt.engine == .realESRGAN
                ? engine.loadRealESRGAN(withRelativePath: opt.relativePath, error: &error)
                : engine.loadRealCUGAN(withRelativePath: opt.relativePath, error: &error)
            if !ok {
                throw error ?? NSError(domain: "VEnhance-ZDY", code: 401,
                    userInfo: [NSLocalizedDescriptionKey: "超分模型加载失败"])
            }
        } else if config.enableInterpolation {
            var error: NSError?
            if !engine.loadRIFE(withName: config.rifeModel, error: &error) {
                throw error ?? NSError(domain: "VEnhance-ZDY", code: 402,
                    userInfo: [NSLocalizedDescriptionKey: "RIFE 模型加载失败"])
            }
        }
        loadedKey = key
    }

    func ensureRIFE(modelName: String) throws {
        lock.lock(); defer { lock.unlock() }
        if engine.loadedKind == .rife && engine.loadedModelName == modelName { return }
        var error: NSError?
        guard engine.loadRIFE(withName: modelName, error: &error) else {
            throw error ?? NSError(domain: "VEnhance-ZDY", code: 403,
                userInfo: [NSLocalizedDescriptionKey: "RIFE 模型加载失败"])
        }
    }

    func ensureSR(option: ModelOption) throws {
        lock.lock(); defer { lock.unlock() }
        let expectedKind: NCModelKind = option.engine == .realESRGAN ? .realESRGAN : .realCUGAN
        if engine.loadedKind == expectedKind && engine.loadedModelName == option.relativePath { return }
        var error: NSError?
        let ok = option.engine == .realESRGAN
            ? engine.loadRealESRGAN(withRelativePath: option.relativePath, error: &error)
            : engine.loadRealCUGAN(withRelativePath: option.relativePath, error: &error)
        guard ok else {
            throw error ?? NSError(domain: "VEnhance-ZDY", code: 404,
                userInfo: [NSLocalizedDescriptionKey: "超分模型加载失败"])
        }
    }

    func interpolate(a: Data, b: Data, width: Int, height: Int,
                     timestep: Float, rifeModel: String) throws -> FrameOutput {
        try ensureRIFE(modelName: rifeModel)
        var result: NCInferenceResult?
        guard let out = engine.interpolateFrameA(a, frameB: b, width: Int32(width),
                                                 height: Int32(height), timestep: timestep,
                                                 result: &result) else {
            throw NSError(domain: "VEnhance-ZDY", code: 405,
                userInfo: [NSLocalizedDescriptionKey: result?.errorMessage ?? "补帧推理失败"])
        }
        return FrameOutput(data: out, width: width, height: height,
                           inferenceMs: result?.elapsedMs ?? 0,
                           gpuUsed: result?.usedGPU ?? false,
                           backend: result?.backend ?? "",
                           calls: Int(result?.inferenceCalls ?? 0))
    }

    func superResolve(frame: Data, width: Int, height: Int, config: ProcessingConfig) throws -> FrameOutput {
        guard let option = ModelManager.shared.option(for: config.srModelID) else {
            throw NSError(domain: "VEnhance-ZDY", code: 406,
                userInfo: [NSLocalizedDescriptionKey: "超分模型不存在"])
        }
        try ensureSR(option: option)
        let safeTile = ThermalMonitor.recommendedTileSize(
            availableMemoryMB: ThermalMonitor.sample().availableMemoryMB,
            requested: config.tileSize)
        var result: NCInferenceResult?
        guard let out = engine.superResolveBGRA(frame, width: Int32(width), height: Int32(height),
                                                scale: Int32(option.scale), tileSize: Int32(safeTile),
                                                tta: config.tta, result: &result) else {
            throw NSError(domain: "VEnhance-ZDY", code: 407,
                userInfo: [NSLocalizedDescriptionKey: result?.errorMessage ?? "超分推理失败"])
        }
        return FrameOutput(data: out,
                           width: width * option.scale,
                           height: height * option.scale,
                           inferenceMs: result?.elapsedMs ?? 0,
                           gpuUsed: result?.usedGPU ?? false,
                           backend: result?.backend ?? "",
                           calls: Int(result?.inferenceCalls ?? 0))
    }

    func animeEnhance(frame: Data, width: Int, height: Int, mode: NCAnime4KMode) -> (Data, Double)? {
        var ms: Double = 0
        guard let out = metal.enhanceBGRA(frame, width: Int32(width), height: Int32(height),
                                          mode: mode, elapsedMs: &ms) else { return nil }
        return (out, ms)
    }

    func benchmark(width: Int, height: Int, iterations: Int) async -> [Double]? {
        await Task.detached(priority: .userInitiated) {
            (self.engine.benchmark(withWidth: Int32(width), height: Int32(height),
                                   iterations: Int32(iterations)) as? [NSNumber])?
                .map { $0.doubleValue }
        }.value
    }

}
