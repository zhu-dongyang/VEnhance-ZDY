import Foundation
import AVFoundation
import CoreMedia
import CoreVideo

final class VideoWriterService {
    private let writer: AVAssetWriter
    private let videoInput: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let audioInput: AVAssetWriterInput?
    private var started = false

    private var audioFailed = false
    private var pendingAudio: [CMSampleBuffer] = []
    private var audioAppendedCount = 0

    let outputURL: URL
    let width: Int
    let height: Int

    var hasAudioInput: Bool { audioInput != nil }
    /// 是否真的写入了至少一个音频采样（用于结果说明，避免误报“已保留原始音频”）。
    var audioWasWritten: Bool { audioAppendedCount > 0 }

    init(outputURL: URL, width: Int, height: Int, transform: CGAffineTransform,
         hasAudio: Bool, audioFormatHint: CMFormatDescription?,
         estimatedBitrate: Int) throws {
        self.outputURL = outputURL
        self.width = width
        self.height = height
        try? FileManager.default.removeItem(at: outputURL)

        writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)

        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: estimatedBitrate,
                AVVideoMaxKeyFrameIntervalKey: 60,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
            ]
        ]
        videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        videoInput.transform = transform
        videoInput.expectsMediaDataInRealTime = false
        guard writer.canAdd(videoInput) else {
            throw NSError(domain: "VEnhance-ZDY", code: 301,
                userInfo: [NSLocalizedDescriptionKey:
                    "当前分辨率 \(width)×\(height) 不被 H.264/MP4 编码器支持（宽高需为偶数）"])
        }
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
        guard bgra.count >= width * height * 4 else { return false }
        // 离线写入时编码器可能短暂未就绪（尤其 4K 高码率），有界等待而不是立刻失败。
        var waited = 0
        while !videoInput.isReadyForMoreMediaData && waited < 400 && writer.status == .writing {
            Thread.sleep(forTimeInterval: 0.005)
            waited += 1
        }
        guard videoInput.isReadyForMoreMediaData else { return false }
        guard let pb = VideoWriterService.pixelBuffer(from: bgra, width: width, height: height) else {
            return false
        }
        return adaptor.append(pb, withPresentationTime: time)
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
}
