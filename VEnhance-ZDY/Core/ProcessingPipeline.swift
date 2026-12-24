import Foundation
import AVFoundation
import CoreMedia

struct ProcessingStatus {
    var phase: String = "准备中"
    var currentFrame: Int = 0
    var totalFrames: Int = 0
    var progress: Double = 0
    var avgInferenceMs: Double = 0
    var thermalText: String = "正常"
    var availableMemoryMB: UInt64 = 0
    var gpuUsed: Bool = false
    var backend: String = ""
}

struct ProcessingResult {
    let outputURL: URL
    let inputFrames: Int
    let outputFrames: Int
    let outputWidth: Int
    let outputHeight: Int
    let outputFPS: Double
    let elapsedSeconds: Double
    let avgInferenceMs: Double
    let gpuUsed: Bool
    let backend: String
    let thermalText: String
    let fileSizeBytes: Int64
    let note: String
}

final class ProcessingPipeline {
    private let inputURL: URL
    private let config: ProcessingConfig
    private let onUpdate: @MainActor (ProcessingStatus) -> Void

    init(inputURL: URL, config: ProcessingConfig,
         onUpdate: @escaping @MainActor (ProcessingStatus) -> Void) {
        self.inputURL = inputURL
        self.config = config
        self.onUpdate = onUpdate
    }

    private final class Counters {
        var outputFrames = 0
        var inputFrames = 0
        var totalInferenceMs = 0.0
        var inferenceCount = 0
        var gpuUsed = false
        var backend = ""
    }

    func run() async throws -> ProcessingResult {
        let asset = AVURLAsset(url: inputURL)
        let info = try await VideoAssetInfo.load(from: inputURL)
        let reader = try VideoReaderService(asset: asset)
        try reader.start()

        let srOption = ModelManager.shared.option(for: config.srModelID)
        let srScale = config.enableSuperResolution ? (srOption?.scale ?? 1) : 1
        let rawOutWidth = reader.decodedWidth * srScale
        let rawOutHeight = reader.decodedHeight * srScale
        let multiplier = config.enableInterpolation ? config.fpsMultiplier : 1
        let rawOutputFPS = info.fps * Double(multiplier)

        // iPhone 视频编码器的实际能力上限：4K UHD (3840×2160)，HEVC 最高约 60 fps。
        // 例如 1080p 用 x4 超分会产生 7680×4320（8K），H.264/HEVC 都无法编码，
        // 会出现 AVFoundationErrorDomain -11800「The operation could not be completed」。
        // 因此先限定最终编码尺寸与帧率，再配置 AVAssetWriter。
        let maxLongSide = 3840
        let maxPixels = 3840 * 2160
        let geomScale = min(1.0,
                            Double(maxLongSide) / Double(max(rawOutWidth, rawOutHeight)),
                            sqrt(Double(maxPixels) / Double(rawOutWidth * rawOutHeight)))
        let outWidth = max(2, Int((Double(rawOutWidth) * geomScale).rounded(.down) / 2) * 2)
        let outHeight = max(2, Int((Double(rawOutHeight) * geomScale).rounded(.down) / 2) * 2)
        let fpsCap = (outWidth * outHeight > 1920 * 1080) ? 60.0 : 120.0
        let outputFPS = min(rawOutputFPS, fpsCap)
        let dropEvery = max(1.0, rawOutputFPS / max(outputFPS, 1.0))
        let outputTimescale = CMTimeScale(max(1, Int32((outputFPS * 1000.0).rounded())))
        let rawEstimatedFrames = config.enableInterpolation
            ? max(1, (info.estimatedFrameCount - 1) * multiplier + 1)
            : info.estimatedFrameCount
        let estimatedOutputFrames = max(1, Int((Double(rawEstimatedFrames) / dropEvery).rounded(.up)))
        // 超过 4K 的组合不让 RIFE 在 8K 分辨率上做整帧推理，自动改为先补帧再超分。
        let effectiveOrder: PipelineOrder = (config.enableSuperResolution &&
            config.enableInterpolation && rawOutWidth * rawOutHeight > maxPixels)
            ? .rifeThenSR : config.pipelineOrder
        let estimatedBitrate = min(40_000_000,
            max(4_000_000, outWidth * outHeight * Int(outputFPS.rounded()) * 3 / 8))

        let outputDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("VEnhanceZDYOutputs", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        let outputURL = outputDir.appendingPathComponent("enhanced_\(UUID().uuidString).mp4")

        let writer = try VideoWriterService(
            outputURL: outputURL,
            width: outWidth,
            height: outHeight,
            fps: outputFPS,
            transform: reader.sourceTransform,
            hasAudio: config.preserveAudio && info.hasAudio,
            audioFormatHint: reader.audioFormatHint,
            estimatedBitrate: estimatedBitrate
        )
        try writer.start()

        let audioBuffers = config.preserveAudio ? reader.readAllAudioBuffers() : []
        let processor = FrameProcessor(modelRoot: ModelManager.shared.root)
        let counters = Counters()
        let startedAt = Date()
        var succeeded = false

        defer {
            if !succeeded { writer.cancel() }
            reader.cancel()
        }

        func emit(_ frame: Data, srcWidth: Int, srcHeight: Int,
                  counters: Counters, writer: VideoWriterService,
                  status: inout ProcessingStatus,
                  emitCredit: inout Double) throws {
            // 帧率超过设备编码上限时按比例跳帧，保持真实时间线而不是压短时长。
            emitCredit += 1.0
            if emitCredit + 1e-6 < dropEvery { return }
            emitCredit = max(0, emitCredit - dropEvery)

            var finalData = frame
            if srcWidth != writer.width || srcHeight != writer.height {
                guard let resized = VideoWriterService.resizeBGRA(
                    frame, fromWidth: srcWidth, fromHeight: srcHeight,
                    toWidth: writer.width, toHeight: writer.height) else {
                    throw NSError(domain: "VEnhance-ZDY", code: 501,
                        userInfo: [NSLocalizedDescriptionKey: "输出画面缩放失败"])
                }
                finalData = resized
            }
            var finalMs = 0.0
            // Video keeps fixed geometry; 2x MSL upscale mode is image-only.
            let effectiveAnimeMode: NCAnime4KMode = config.animeMode == .upscale2x
                ? .restore : config.animeMode
            if config.enableAnimeEnhance,
               let enhanced = processor.animeEnhance(frame: finalData, width: writer.width,
                                                     height: writer.height, mode: effectiveAnimeMode) {
                finalData = enhanced.0
                finalMs = enhanced.1
                counters.totalInferenceMs += finalMs
                counters.inferenceCount += 1
                counters.gpuUsed = true
                counters.backend = "Metal Compute (Anime4K-style MSL)"
            }
            // 输出时间线：第 n 帧位于 n / outputFPS 秒。
            // outputTimescale = outputFPS × 1000，所以 value 必须按 1000 递增。
            let time = CMTime(value: Int64(counters.outputFrames) * 1000, timescale: outputTimescale)
            guard writer.appendFrame(finalData, at: time) else {
                throw NSError(domain: "VEnhance-ZDY", code: 500,
                    userInfo: [NSLocalizedDescriptionKey:
                        "视频编码写入失败：\(writer.failureReason ?? "未知编码器错误")"])
            }
            counters.outputFrames += 1
            status.currentFrame = counters.outputFrames
            status.avgInferenceMs = counters.inferenceCount > 0
                ? counters.totalInferenceMs / Double(counters.inferenceCount) : 0
            status.gpuUsed = counters.gpuUsed
            status.backend = counters.backend
        }

        var status = ProcessingStatus(phase: "读取视频帧", totalFrames: estimatedOutputFrames)
        await onUpdate(status)

        var previous: Data?
        var previousSR: Data?
        var audioIndex = 0
        var emitCredit = 0.0

        // 画面推进时顺带把同一时间段的音频喂给写入器，保持音视频交错写入，
        // 避免把所有音频积压到结尾一次性写入（长视频下内存/交错都不友好）。
        func feedAudio(upToSeconds t: Double) {
            guard !audioBuffers.isEmpty else { return }
            var slice: [CMSampleBuffer] = []
            while audioIndex < audioBuffers.count {
                let pts = CMSampleBufferGetPresentationTimeStamp(audioBuffers[audioIndex]).seconds
                if pts.isFinite && pts > t + 0.25 { break }
                slice.append(audioBuffers[audioIndex])
                audioIndex += 1
            }
            if !slice.isEmpty { writer.enqueueAudio(slice) }
        }

        while true {
            try Task.checkCancellation()
            guard let next = try reader.readNextBGRAFrame() else { break }
            counters.inputFrames += 1

            guard let prev = previous else {
                previous = next
                continue
            }

            status.phase = (config.enableSuperResolution && config.enableInterpolation)
                ? "AI 超分辨率 + 补帧"
                : (config.enableSuperResolution ? "AI 超分辨率" : "AI 补帧")

            if config.enableSuperResolution, let srOption {
                try processor.ensureSR(option: srOption)
                if effectiveOrder == .srThenRife {
                    let srPrev = try previousSR ?? processor.superResolve(
                        frame: prev, width: reader.decodedWidth, height: reader.decodedHeight,
                        config: config).data
                    let srNext = try processor.superResolve(
                        frame: next, width: reader.decodedWidth, height: reader.decodedHeight,
                        config: config)
                    previousSR = srNext.data
                    counters.totalInferenceMs += srNext.inferenceMs
                    counters.inferenceCount += 1
                    counters.gpuUsed = counters.gpuUsed || srNext.gpuUsed
                    counters.backend = srNext.backend

                    try emit(srPrev, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                             counters: counters, writer: writer, status: &status,
                             emitCredit: &emitCredit)
                    if config.enableInterpolation {
                        for k in 1..<multiplier {
                            try Task.checkCancellation()
                            let t = Float(k) / Float(multiplier)
                            let interp = try processor.interpolate(
                                a: srPrev, b: srNext.data, width: rawOutWidth, height: rawOutHeight,
                                timestep: t, rifeModel: config.rifeModel)
                            counters.totalInferenceMs += interp.inferenceMs
                            counters.inferenceCount += 1
                            counters.gpuUsed = counters.gpuUsed || interp.gpuUsed
                            counters.backend = interp.backend
                            try emit(interp.data, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                                     counters: counters, writer: writer, status: &status,
                                     emitCredit: &emitCredit)
                        }
                    }
                } else {
                    // RIFE -> SR: interpolate at source resolution, then super-resolve every frame.
                    let sr = try processor.superResolve(
                        frame: prev, width: reader.decodedWidth, height: reader.decodedHeight,
                        config: config)
                    counters.totalInferenceMs += sr.inferenceMs
                    counters.inferenceCount += 1
                    counters.gpuUsed = counters.gpuUsed || sr.gpuUsed
                    counters.backend = sr.backend
                    try emit(sr.data, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                             counters: counters, writer: writer, status: &status,
                             emitCredit: &emitCredit)
                    if config.enableInterpolation {
                        for k in 1..<multiplier {
                            try Task.checkCancellation()
                            let t = Float(k) / Float(multiplier)
                            let interp = try processor.interpolate(
                                a: prev, b: next, width: reader.decodedWidth,
                                height: reader.decodedHeight, timestep: t,
                                rifeModel: config.rifeModel)
                            counters.totalInferenceMs += interp.inferenceMs
                            counters.inferenceCount += 1
                            counters.gpuUsed = counters.gpuUsed || interp.gpuUsed
                            counters.backend = interp.backend
                            let sr = try processor.superResolve(
                                frame: interp.data, width: reader.decodedWidth,
                                height: reader.decodedHeight, config: config)
                            counters.totalInferenceMs += sr.inferenceMs
                            counters.inferenceCount += 1
                            try emit(sr.data, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                                     counters: counters, writer: writer, status: &status,
                                     emitCredit: &emitCredit)
                        }
                    }
                    previousSR = nil
                }
            } else {
                try emit(prev, srcWidth: reader.decodedWidth, srcHeight: reader.decodedHeight,
                         counters: counters, writer: writer, status: &status,
                         emitCredit: &emitCredit)
                if config.enableInterpolation {
                    for k in 1..<multiplier {
                        try Task.checkCancellation()
                        let t = Float(k) / Float(multiplier)
                        let interp = try processor.interpolate(
                            a: prev, b: next, width: reader.decodedWidth,
                            height: reader.decodedHeight, timestep: t,
                            rifeModel: config.rifeModel)
                        counters.totalInferenceMs += interp.inferenceMs
                        counters.inferenceCount += 1
                        counters.gpuUsed = counters.gpuUsed || interp.gpuUsed
                        counters.backend = interp.backend
                        try emit(interp.data, srcWidth: reader.decodedWidth,
                                 srcHeight: reader.decodedHeight,
                                 counters: counters, writer: writer, status: &status,
                                 emitCredit: &emitCredit)
                    }
                }
            }

            feedAudio(upToSeconds: Double(counters.outputFrames) / max(outputFPS, 1))

            let sample = ThermalMonitor.sample()
            status.thermalText = sample.thermalText
            status.availableMemoryMB = sample.availableMemoryMB
            status.progress = estimatedOutputFrames > 0
                ? min(1.0, Double(counters.outputFrames) / Double(estimatedOutputFrames)) : 0
            await onUpdate(status)

            previous = next
        }

        if let last = previous {
            if config.enableSuperResolution, let srOption, let srLast = previousSR {
                try emit(srLast, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                         counters: counters, writer: writer, status: &status,
                         emitCredit: &emitCredit)
                _ = srOption
            } else if config.enableSuperResolution {
                let sr = try processor.superResolve(frame: last, width: reader.decodedWidth,
                                                    height: reader.decodedHeight, config: config)
                counters.totalInferenceMs += sr.inferenceMs
                counters.inferenceCount += 1
                try emit(sr.data, srcWidth: rawOutWidth, srcHeight: rawOutHeight,
                         counters: counters, writer: writer, status: &status,
                         emitCredit: &emitCredit)
            } else {
                try emit(last, srcWidth: reader.decodedWidth, srcHeight: reader.decodedHeight,
                         counters: counters, writer: writer, status: &status,
                         emitCredit: &emitCredit)
            }
        }

        if audioIndex < audioBuffers.count {
            writer.enqueueAudio(Array(audioBuffers[audioIndex...]))
            audioIndex = audioBuffers.count
        }
        writer.flushAudio()
        try await writer.finish()
        succeeded = true
        ModelManager.shared.saveCache()

        let finalSample = ThermalMonitor.sample()
        let fileSize = (try? FileManager.default.attributesOfItem(atPath: outputURL.path)[.size] as? NSNumber)?.int64Value ?? 0
        var notes: [String] = []
        if geomScale < 0.999 {
            notes.append("输出超过设备 4K 编码上限，已等比缩放到 \(outWidth)×\(outHeight)")
        }
        if dropEvery > 1.001 {
            notes.append("帧率从 \(String(format: "%.1f", rawOutputFPS)) 限制到 \(String(format: "%.1f", outputFPS)) fps")
        }
        if effectiveOrder != config.pipelineOrder {
            notes.append("已自动改为先补帧再超分以避免超大帧推理")
        }
        notes.append(audioBuffers.isEmpty || !writer.audioWasWritten
                     ? "无音频轨道或音频透传不可用" : "已保留原始音频")
        return ProcessingResult(
            outputURL: outputURL,
            inputFrames: counters.inputFrames,
            outputFrames: counters.outputFrames,
            outputWidth: outWidth,
            outputHeight: outHeight,
            outputFPS: outputFPS,
            elapsedSeconds: Date().timeIntervalSince(startedAt),
            avgInferenceMs: counters.inferenceCount > 0
                ? counters.totalInferenceMs / Double(counters.inferenceCount) : 0,
            gpuUsed: counters.gpuUsed,
            backend: "\(counters.backend) · \(writer.codecDescription) 编码",
            thermalText: finalSample.thermalText,
            fileSizeBytes: fileSize,
            note: notes.joined(separator: "；")
        )
    }
}
