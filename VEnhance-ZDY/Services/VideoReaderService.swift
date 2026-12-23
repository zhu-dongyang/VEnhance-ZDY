import Foundation
import AVFoundation
import CoreVideo

final class VideoReaderService {
    private let reader: AVAssetReader
    private let videoOutput: AVAssetReaderTrackOutput
    private let audioOutput: AVAssetReaderTrackOutput?
    private var started = false
    private var finishedAudio = false

    let decodedWidth: Int
    let decodedHeight: Int
    let sourceTransform: CGAffineTransform

    init(asset: AVAsset) throws {
        let tracks = try asset.tracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw NSError(domain: "VEnhance-ZDY", code: 201,
                          userInfo: [NSLocalizedDescriptionKey: "找不到视频轨道"])
        }
        let size = videoTrack.naturalSize
        decodedWidth = Int(size.width)
        decodedHeight = Int(size.height)
        sourceTransform = videoTrack.preferredTransform

        reader = try AVAssetReader(asset: asset)
        let videoSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        videoOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: videoSettings)
        videoOutput.alwaysCopiesSampleData = false
        reader.add(videoOutput)

        if let audioTrack = asset.tracks(withMediaType: .audio).first {
            // Pass compressed audio through when possible.
            audioOutput = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
            audioOutput?.alwaysCopiesSampleData = false
            if let ao = audioOutput { reader.add(ao) }
        } else {
            audioOutput = nil
        }
    }

    func start() throws {
        guard !started else { return }
        guard reader.startReading() else {
            throw reader.error ?? NSError(domain: "VEnhance-ZDY", code: 202,
                userInfo: [NSLocalizedDescriptionKey: "AVAssetReader 启动失败"])
        }
        started = true
    }

    func readNextBGRAFrame() -> Data? {
        guard let sample = videoOutput.copyNextSampleBuffer(),
              let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else {
            return nil
        }
        return VideoReaderService.bgraData(from: pixelBuffer)
    }

    func readAllAudioBuffers() -> [CMSampleBuffer] {
        guard !finishedAudio, let audioOutput else { return [] }
        finishedAudio = true
        var buffers: [CMSampleBuffer] = []
        while let sample = audioOutput.copyNextSampleBuffer() {
            buffers.append(sample)
        }
        return buffers
    }

    func cancel() {
        reader.cancelReading()
    }

    static func bgraData(from pixelBuffer: CVPixelBuffer) -> Data? {
        guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let expected = width * 4
        var data = Data(count: expected * height)
        data.withUnsafeMutableBytes { dst in
            guard let dstBase = dst.baseAddress else { return }
            if bytesPerRow == expected {
                memcpy(dstBase, base, expected * height)
            } else {
                for y in 0..<height {
                    memcpy(dstBase + y * expected, base.advanced(by: y * bytesPerRow), expected)
                }
            }
        }
        return data
    }
}
