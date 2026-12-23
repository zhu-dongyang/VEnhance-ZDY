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
        let outWidth = reader.decodedWidth * srScale
        let outHeight = reader.decodedHeight * srScale
        let multiplier = config.enableInterpolation ? config.fpsMultiplier : 1
        let outputFPS = info.fps * Double(multiplier)
        let outputTimescale = CMTimeScale(max(1, Int32((outputFPS * 1000.0).rounded())))
        let estimatedOutputFrames = config.enableInterpolation
            ? max(1, (info.estimatedFrameCount - 1) * multiplier + 1)
            : info.estimatedFrameCount
        let estimatedBitrate = min(40_000_000,
            max(4_000_000, outWidth * outHeight * Int(outputFPS) * 3 / 8))

        let outputDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("VEnhanceZDYOutputs", isDirectory: true)
        try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)
        let outputURL = outputDir.appendingPathComponent("enhanced_\(UUID().uuidString).mp4")

        let writer = try VideoWriterService(
            outputURL: outputURL,
            width: outWidth,
            height: outHeight,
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

        func emit(_ frame: Data, width: Int, height: Int,
                  counters: Counters, writer: VideoWriterService,
                  status: inout ProcessingStatus) throws {
            var finalData = frame
            var finalMs = 0.0
            // Video keeps fixed geometry; 2x MSL upscale mode is image-only.
            let effectiveAnimeMode: NCAnime4KMode = config.animeMode == .upscale2x
                ? .restore : config.animeMode
            if config.enableAnimeEnhance,
               let enhanced = processor.animeEnhance(frame: frame, width: width,
                                                     height: height, mode: effectiveAnimeMode) {
                finalData = enhanced.0
                finalMs = enhanced.1
                counters.totalInferenceMs += finalMs
                counters.inferenceCount += 1
                counters.gpuUsed = true
                counters.backend = "Metal Compute (Anime4K-style MSL)"
            }
            // 输出时间线：第 n 帧位于 n / outputFPS 秒。
            // outputTimescale = outputFPS × 1000，所以 value 必须按 1000 递增
            // （之前写成 value = 帧序号，时间戳只前进 1/1000 帧，导致视频轨被压成几毫秒）。
            let time = CMTime(value: Int64(counters.outputFrames) * 1000, timescale: outputTimescale)
            guard writer.appendFrame(finalData, at: time) else {
                throw NSError(domain: "VEnhance-ZDY", code: 500,
                    userInfo: [NSLocalizedDescriptionKey: "视频编码写入失败"])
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
                if config.pipelineOrder == .srThenRife {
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

                    try emit(srPrev, width: outWidth, height: outHeight,
                             counters: counters, writer: writer, status: &status)
                    if config.enableInterpolation {
                        for k in 1..<multiplier {
                            try Task.checkCancellation()
                            let t = Float(k) / Float(multiplier)
                            let interp = try processor.interpolate(
                                a: srPrev, b: srNext.data, width: outWidth, height: outHeight,
                                timestep: t, rifeModel: config.rifeModel)
                            counters.totalInferenceMs += interp.inferenceMs
                            counters.inferenceCount += 1
                            counters.gpuUsed = counters.gpuUsed || interp.gpuUsed
                            counters.backend = interp.backend
                            try emit(interp.data, width: outWidth, height: outHeight,
                                     counters: counters, writer: writer, status: &status)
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
                    try emit(sr.data, width: outWidth, height: outHeight,
                             counters: counters, writer: writer, status: &status)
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
                            try emit(sr.data, width: outWidth, height: outHeight,
                                     counters: counters, writer: writer, status: &status)
                        }
                    }
                    previousSR = nil
                }
            } else {
                try emit(prev, width: reader.decodedWidth, height: reader.decodedHeight,
                         counters: counters, writer: writer, status: &status)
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
                        try emit(interp.data, width: reader.decodedWidth,
                                 height: reader.decodedHeight,
                                 counters: counters, writer: writer, status: &status)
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
                try emit(srLast, width: outWidth, height: outHeight,
                         counters: counters, writer: writer, status: &status)
                _ = srOption
            } else if config.enableSuperResolution {
                let sr = try processor.superResolve(frame: last, width: reader.decodedWidth,
                                                    height: reader.decodedHeight, config: config)
                counters.totalInferenceMs += sr.inferenceMs
                counters.inferenceCount += 1
                try emit(sr.data, width: outWidth, height: outHeight,
                         counters: counters, writer: writer, status: &status)
            } else {
                try emit(last, width: reader.decodedWidth, height: reader.decodedHeight,
                         counters: counters, writer: writer, status: &status)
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
            backend: counters.backend,
            thermalText: finalSample.thermalText,
            fileSizeBytes: fileSize,
            note: audioBuffers.isEmpty || !writer.audioWasWritten ? "无音频轨道或音频透传不可用" : "已保留原始音频"
        )
    }
}
