import Foundation
import AVFoundation
import CoreMedia
import CoreVideo
import Accelerate

final class VideoWriterService {
    private let writer: AVAssetWriter
    private let videoInput: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let audioInput: AVAssetWriterInput?
    private let videoCodec: AVVideoCodecType
    private var started = false

    private var audioFailed = false
    private var pendingAudio: [CMSampleBuffer] = []
    private var audioAppendedCount = 0
    private var lastFailure: String?

    let outputURL: URL
    let width: Int
    let height: Int

    var hasAudioInput: Bool { audioInput != nil }
    /// 是否真的写入了至少一个音频采样（用于结果说明，避免误报“已保留原始音频”）。
    var audioWasWritten: Bool { audioAppendedCount > 0 }
    /// 把 AVFoundation 的真实失败原因透传到界面，而不是笼统的「视频编码写入失败」。
    var failureReason: String? {
        if let error = writer.error {
            let nsError = error as NSError
            var parts = [nsError.localizedDescription]
            if let reason = nsError.localizedFailureReason { parts.append(reason) }
            if let suggestion = nsError.localizedRecoverySuggestion { parts.append(suggestion) }
            if let underlying = nsError.userInfo[NSUnderlyingErrorKey] as? NSError {
                parts.append("(\(underlying.domain) \(underlying.code))")
            }
            return parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return lastFailure
    }

    init(outputURL: URL, width: Int, height: Int, fps: Double, transform: CGAffineTransform,
         hasAudio: Bool, audioFormatHint: CMFormatDescription?,
         estimatedBitrate: Int) throws {
        self.outputURL = outputURL
        self.width = width
        self.height = height
        try? FileManager.default.removeItem(at: outputURL)

        writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)

        // 4K / 高帧率下 H.264 硬件编码器会超出 H.264 level 的宏块速率上限，
        // 报 AVFoundationErrorDomain -11800「The operation could not be completed」。
        // A17 Pro 的 HEVC 硬件编码器覆盖 4K60，优先在高规格时使用 HEVC。
        let preferHEVC = (width * height > 1920 * 1080) || fps > 60.0
        let codecOrder: [AVVideoCodecType] = preferHEVC ? [.hevc, .h264] : [.h264, .hevc]
        let bitrate = min(40_000_000, max(4_000_000, estimatedBitrate))
        var chosenInput: AVAssetWriterInput?
        var chosenCodec: AVVideoCodecType = .h264

        for codec in codecOrder {
            var props: [String: Any] = [
                AVVideoAverageBitRateKey: bitrate,
                AVVideoMaxKeyFrameIntervalKey: 60
            ]
            if codec == .h264 {
                // 使用 Auto Level，让系统按分辨率与帧率自动选择可达的最高 level。
                props[AVVideoProfileLevelKey] = AVVideoProfileLevelH264HighAutoLevel
            }
            let settings: [String: Any] = [
                AVVideoCodecKey: codec,
                AVVideoWidthKey: width,
                AVVideoHeightKey: height,
                AVVideoCompressionPropertiesKey: props
            ]
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
            input.transform = transform
            input.expectsMediaDataInRealTime = false
            if writer.canAdd(input) {
                chosenInput = input
                chosenCodec = codec
                break
            }
        }
        guard let videoInput = chosenInput else {
            throw NSError(domain: "VEnhance-ZDY", code: 301,
                userInfo: [NSLocalizedDescriptionKey:
                    "当前分辨率 \(width)×\(height) @ \(String(format: "%.1f", fps)) fps 不被设备编码器支持（宽高需为偶数）"])
        }
        self.videoInput = videoInput
        self.videoCodec = chosenCodec
        writer.add(videoInput)

        adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height
            ]
        )

        // 音频输入：
        // 1) 优先透传原始压缩音频，但必须带 sourceFormatHint（否则 addInput: 直接抛异常崩溃）；
        // 2) 源格式与 mp4 不兼容（canAdd 为 false）时回退到 AAC 重编码；
        // 3) 都不行则丢弃音轨，仅输出视频，避免异常终止。
        if hasAudio {
            var chosen: AVAssetWriterInput?
            if let hint = audioFormatHint {
                let pass = AVAssetWriterInput(mediaType: .audio, outputSettings: nil,
                                              sourceFormatHint: hint)
                pass.expectsMediaDataInRealTime = false
                if writer.canAdd(pass) { chosen = pass }
            }
            if chosen == nil {
                let aacSettings: [String: Any] = [
                    AVFormatIDKey: kAudioFormatMPEG4AAC,
                    AVSampleRateKey: 44_100,
                    AVNumberOfChannelsKey: 2,
                    AVEncoderBitRateKey: 128_000
                ]
                let encoded = AVAssetWriterInput(mediaType: .audio, outputSettings: aacSettings)
                encoded.expectsMediaDataInRealTime = false
                if writer.canAdd(encoded) { chosen = encoded }
            }
            if let chosen {
                writer.add(chosen)
                audioInput = chosen
            } else {
                audioInput = nil
            }
        } else {
            audioInput = nil
        }
    }

    var codecDescription: String { videoCodec == .hevc ? "HEVC" : "H.264" }

    func start() throws {
        guard !started else { return }
        guard writer.startWriting() else {
            throw writer.error ?? NSError(domain: "VEnhance-ZDY", code: 300,
                userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter 启动失败"])
        }
        writer.startSession(atSourceTime: .zero)
        started = true
    }

    func appendFrame(_ bgra: Data, at time: CMTime) -> Bool {
        guard bgra.count >= width * height * 4 else {
            lastFailure = "帧数据尺寸不足（\(bgra.count) < \(width * height * 4)）"
            return false
        }
        if writer.status == .failed {
            lastFailure = failureReason
            return false
        }
        guard writer.status == .writing else {
            lastFailure = "编码器状态异常（status=\(writer.status.rawValue)）"
            return false
        }
        // 离线写入时编码器可能短暂未就绪（尤其 4K 高码率），有界等待而不是立刻失败。
        var waited = 0
        while !videoInput.isReadyForMoreMediaData && waited < 200 && writer.status == .writing {
            Thread.sleep(forTimeInterval: 0.005)
            waited += 1
        }
        guard writer.status == .writing else {
            lastFailure = failureReason
            return false
        }
        guard videoInput.isReadyForMoreMediaData else {
            lastFailure = "编码器持续忙碌，无法接收新帧（\(codecDescription) \(width)×\(height)）"
            return false
        }
        guard let pb = VideoWriterService.pixelBuffer(from: bgra, width: width, height: height) else {
            lastFailure = "像素缓冲创建失败"
            return false
        }
        let ok = adaptor.append(pb, withPresentationTime: time)
        if !ok {
            lastFailure = failureReason ?? "编码器拒绝写入该帧（分辨率/码率/帧率超出设备能力）"
        }
        return ok
    }

    /// 画面处理过程中增量喂入音频：能写的立刻写，暂时写不进去的留在队列里，
    /// 不会因为音频输入临时未就绪而丢掉整段音轨。
    func enqueueAudio(_ buffers: [CMSampleBuffer]) {
        guard audioInput != nil, !audioFailed else { return }
        pendingAudio.append(contentsOf: buffers)
        drainAudio(maxWaitMs: 0)
    }

    /// 全部画面写完后，把剩余音频写完（此时音频输入通常立即就绪）。
    func flushAudio() {
        guard audioInput != nil, !audioFailed else { return }
        drainAudio(maxWaitMs: 8000)
    }

    private func drainAudio(maxWaitMs: Int) {
        guard let audioInput, !audioFailed else { return }
        var waited = 0
        var index = 0
        while index < pendingAudio.count {
            guard writer.status == .writing else { break }
            guard audioInput.isReadyForMoreMediaData else {
                if waited >= maxWaitMs { break }
                Thread.sleep(forTimeInterval: 0.005)
                waited += 5
                continue
            }
            let buffer = pendingAudio[index]
            let pts = CMSampleBufferGetPresentationTimeStamp(buffer)
            if pts.isValid && pts < .zero {
                // 会话从 0 开始，负时间戳（编码器 priming）样本直接跳过，避免 append 失败。
                index += 1
                continue
            }
            if audioInput.append(buffer) {
                audioAppendedCount += 1
                index += 1
                waited = 0
            } else {
                audioFailed = true
                break
            }
        }
        if index > 0 { pendingAudio.removeFirst(index) }
        if audioFailed { pendingAudio.removeAll() }
    }

    func finish() async throws {
        videoInput.markAsFinished()
        audioInput?.markAsFinished()
        await writer.finishWriting()
        if let error = writer.error {
            throw error
        }
    }

    func cancel() {
        writer.cancelWriting()
        try? FileManager.default.removeItem(at: outputURL)
    }

    static func pixelBuffer(from bgra: Data, width: Int, height: Int) -> CVPixelBuffer? {
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: false,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: false
        ]
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height,
                                         kCVPixelFormatType_32BGRA,
                                         attrs as CFDictionary, &pb)
        guard status == kCVReturnSuccess, let pixelBuffer = pb else { return nil }
        guard CVPixelBufferLockBaseAddress(pixelBuffer, []) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let expected = width * 4
        bgra.withUnsafeBytes { src in
            guard let srcBase = src.baseAddress else { return }
            if bytesPerRow == expected {
                memcpy(base, srcBase, expected * height)
            } else {
                for y in 0..<height {
                    memcpy(base.advanced(by: y * bytesPerRow), srcBase + y * expected, expected)
                }
            }
        }
        return pixelBuffer
    }

    /// 当 AI 推理输出大于设备编码器上限时，用 vImage 高质量重采样缩放到安全尺寸。
    static func resizeBGRA(_ bgra: Data, fromWidth: Int, fromHeight: Int,
                           toWidth: Int, toHeight: Int) -> Data? {
        if fromWidth == toWidth && fromHeight == toHeight { return bgra }
        guard bgra.count >= fromWidth * fromHeight * 4 else { return nil }
        let srcRowBytes = fromWidth * 4
        let dstRowBytes = toWidth * 4
        let byteCount = dstRowBytes * toHeight
        let dstData = UnsafeMutableRawPointer.allocate(byteCount: byteCount, alignment: 16)
        defer { dstData.deallocate() }

        let ok = bgra.withUnsafeBytes { raw -> Bool in
            guard let srcBase = raw.baseAddress else { return false }
            var srcBuffer = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: srcBase),
                                          height: vImagePixelCount(fromHeight),
                                          width: vImagePixelCount(fromWidth),
                                          rowBytes: srcRowBytes)
            var dstBuffer = vImage_Buffer(data: dstData,
                                          height: vImagePixelCount(toHeight),
                                          width: vImagePixelCount(toWidth),
                                          rowBytes: dstRowBytes)
            return vImageScale_ARGB8888(&srcBuffer, &dstBuffer, nil,
                                        vImage_Flags(kvImageHighQualityResampling)) == kvImageNoError
        }
        guard ok else { return nil }
        return Data(bytes: dstData, count: byteCount)
    }
}
