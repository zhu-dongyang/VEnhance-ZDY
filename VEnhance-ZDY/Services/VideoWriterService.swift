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
    private var audioPassthroughFailed = false

    let outputURL: URL
    let width: Int
    let height: Int

    var hasAudioInput: Bool { audioInput != nil }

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
        guard videoInput.isReadyForMoreMediaData,
              bgra.count >= width * height * 4 else { return false }
        guard let pb = VideoWriterService.pixelBuffer(from: bgra, width: width, height: height) else {
            return false
        }
        return adaptor.append(pb, withPresentationTime: time)
    }

    func appendAudio(_ buffers: [CMSampleBuffer]) {
        guard let audioInput, audioPassthroughFailed == false else { return }
        for buffer in buffers {
            // 视频轨已写完，音频输入通常在短暂等待后就会 ready；
            // 给有限的等待机会，避免直接丢弃整段音频。
            var waited = 0
            while !audioInput.isReadyForMoreMediaData && waited < 400
                    && writer.status == .writing {
                Thread.sleep(forTimeInterval: 0.005)
                waited += 1
            }
            guard audioInput.isReadyForMoreMediaData else {
                audioPassthroughFailed = true
                break
            }
            if !audioInput.append(buffer) {
                audioPassthroughFailed = true
                break
            }
        }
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
