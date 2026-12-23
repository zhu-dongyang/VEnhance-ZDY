import Foundation
import SwiftUI
import Photos

@MainActor
final class MainViewModel: ObservableObject {
    @Published var config = ProcessingConfig()
    @Published var selectedVideo: VideoAssetInfo?
    @Published var selectedURL: URL?
    @Published var isEngineReady = false
    @Published var vulkanAvailable = false
    @Published var metalAvailable = false
    @Published var gpuName = "检测中..."
    @Published var metalName = "检测中..."
    @Published var heapBudgetMB: UInt32 = 0
    @Published var isProcessing = false
    @Published var status = ProcessingStatus()
    @Published var result: ProcessingResult?
    @Published var errorMessage: String?
    @Published var benchmarkSamples: [BenchmarkSample] = []
    @Published var coreMLReports: [CoreMLBenchmarkReport] = []
    @Published var isBenchmarking = false

    private var processingTask: Task<Void, Never>?

    func initializeEngine() {
        ModelManager.shared.initialize()
        vulkanAvailable = ModelManager.shared.vulkanAvailable
        metalAvailable = ModelManager.shared.metalAvailable
        gpuName = ModelManager.shared.gpuName
        metalName = ModelManager.shared.metalName
        heapBudgetMB = ModelManager.shared.heapBudgetMB
        isEngineReady = vulkanAvailable && metalAvailable
        if !vulkanAvailable {
            errorMessage = "未检测到 Vulkan/Metal GPU 设备；为满足 GPU 优先要求，已禁用推理。"
        }
        if ModelManager.shared.rifeModels.isEmpty {
            config.rifeModel = "rife-v4.26"
        } else if !ModelManager.shared.rifeModels.contains(config.rifeModel) {
            config.rifeModel = ModelManager.shared.rifeModels[0]
        }
        if let first = ModelManager.shared.srModels.first {
            config.srModelID = first.id
            config.srEngine = first.engine
        }
    }

    func importVideo(url: URL) async {
        errorMessage = nil
        result = nil
        do {
            let copied = try VideoImportService.temporaryCopy(of: url)
            let info = try await VideoAssetInfo.load(from: copied)
            selectedVideo = info
            selectedURL = copied
        } catch {
            errorMessage = "导入失败: \(error.localizedDescription)"
        }
    }

    func startProcessing() {
        guard let url = selectedURL, !isProcessing else { return }
        guard AuthorizationService.shared.isAuthorized else {
            errorMessage = AuthorizationService.shared.denialMessage
            return
        }
        if !vulkanAvailable {
            errorMessage = "GPU 不可用，拒绝在 CPU 上执行 AI 推理。"
            return
        }
        if config.enableSuperResolution && ModelManager.shared.option(for: config.srModelID) == nil {
            errorMessage = "所选超分模型未打包进 App。"
            return
        }
        errorMessage = nil
        result = nil
        isProcessing = true
        status = ProcessingStatus(phase: "初始化模型", totalFrames: selectedVideo?.estimatedFrameCount ?? 0)

        let pipeline = ProcessingPipeline(inputURL: url, config: config) { [weak self] newStatus in
            self?.status = newStatus
        }
        processingTask = Task.detached(priority: .userInitiated) {
            do {
                let output = try await pipeline.run()
                await MainActor.run {
                    self.result = output
                    self.isProcessing = false
                }
            } catch is CancellationError {
                await MainActor.run {
                    self.errorMessage = "处理已取消"
                    self.isProcessing = false
                }
            } catch {
                await MainActor.run {
                    self.errorMessage = "处理失败: \(error.localizedDescription)"
                    self.isProcessing = false
                }
            }
        }
    }

    func cancelProcessing() {
        processingTask?.cancel()
    }

    func runBenchmark(width: Int = 256, height: Int = 144, iterations: Int = 5) async {
        guard vulkanAvailable, !isBenchmarking else { return }
        guard AuthorizationService.shared.isAuthorized else {
            errorMessage = AuthorizationService.shared.denialMessage
            return
        }
        isBenchmarking = true
        defer { isBenchmarking = false }
        let processor = FrameProcessor(modelRoot: ModelManager.shared.root)

        // RIFE benchmark
        do {
            try processor.ensureRIFE(modelName: config.rifeModel)
            if let samples = await processor.benchmark(width: width, height: height, iterations: iterations) {
                let sorted = samples.sorted()
                benchmarkSamples.append(BenchmarkSample(
                    modelName: config.rifeModel,
                    backend: "ncnn Vulkan (MoltenVK -> Metal)",
                    deviceName: gpuName,
                    usedGPU: true,
                    width: width, height: height,
                    medianMs: sorted[sorted.count / 2],
                    minMs: sorted.first ?? 0,
                    maxMs: sorted.last ?? 0,
                    iterations: iterations,
                    inferenceCalls: 5,
                    note: "每插值帧 5 次 flownet 推理；真实 GPU 计时",
                    timestamp: Date()
                ))
            }
        } catch {
            errorMessage = "RIFE 基准失败: \(error.localizedDescription)"
        }

        // SR benchmark
        if let opt = ModelManager.shared.option(for: config.srModelID) {
            do {
                try processor.ensureSR(option: opt)
                if let samples = await processor.benchmark(width: width, height: height, iterations: iterations) {
                    let sorted = samples.sorted()
                    benchmarkSamples.append(BenchmarkSample(
                        modelName: opt.displayName,
                        backend: "ncnn Vulkan (MoltenVK -> Metal)",
                        deviceName: gpuName,
                        usedGPU: true,
                        width: width, height: height,
                        medianMs: sorted[sorted.count / 2],
                        minMs: sorted.first ?? 0,
                        maxMs: sorted.last ?? 0,
                        iterations: iterations,
                        inferenceCalls: 1,
                        note: "单 tile 128 真实 GPU 计时",
                        timestamp: Date()
                    ))
                }
            } catch {
                errorMessage = "超分基准失败: \(error.localizedDescription)"
            }
        }
        if #available(iOS 17.4, *) {
            coreMLReports = await CoreMLBenchmarkService().inspectAll()
        } else {
            coreMLReports = [CoreMLBenchmarkReport(
                modelName: "Core ML", computeUnits: "—", placements: [],
                allGPUOrANE: false, medianMs: nil,
                note: "MLComputePlan 需要 iOS 17.4 或更高版本",
                timestamp: Date()
            )]
        }
    }

    func saveToPhotos() async {
        guard let url = result?.outputURL else { return }
        do {
            try await PHPhotoLibrary.shared().performChanges {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            }
        } catch {
            errorMessage = "保存到相册失败: \(error.localizedDescription)"
        }
    }
}
