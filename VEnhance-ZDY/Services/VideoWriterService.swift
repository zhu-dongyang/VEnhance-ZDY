import Foundation
import AVFoundation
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

    init(outputURL: URL, width: Int, height: Int, transform: CGAffineTransform,
         hasAudio: Bool, estimatedBitrate: Int) throws {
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
        writer.add(videoInput)

        adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height
            ]
        )

        if hasAudio {
            audioInput = AVAssetWriterInput(mediaType: .audio, outputSettings: nil)
            audioInput?.expectsMediaDataInRealTime = false
            if let ai = audioInput { writer.add(ai) }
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
            if audioInput.isReadyForMoreMediaData {
                if !audioInput.append(buffer) {
                    audioPassthroughFailed = true
                    break
                }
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
