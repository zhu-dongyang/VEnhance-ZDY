import Foundation
import AVFoundation
import CoreMedia
import CoreVideo

final class VideoReaderService {
    // 视频与音频使用两个独立的 AVAssetReader：
    // 同一个 AVAssetReader 上同时挂视频/音频输出时，若某个输出没有被及时消费，
    // 其内部缓冲队列会被占满，reader 会停止推进（表现为只处理了前几秒、音轨被截断）。
    // 拆成两个单输出 reader 后，两边互不影响。
    private let videoReader: AVAssetReader
    private let videoOutput: AVAssetReaderTrackOutput
    private let audioReader: AVAssetReader?
    private let audioOutput: AVAssetReaderTrackOutput?
    private var videoStarted = false
    private var audioDrained = false

    let decodedWidth: Int
    let decodedHeight: Int
    let sourceTransform: CGAffineTransform
    /// 源音频格式描述。音频透传（outputSettings = nil）写入 mp4 时必须在
    /// AVAssetWriterInput 初始化时提供 sourceFormatHint，否则 addInput: 会抛
    /// NSInvalidArgumentException 导致进程直接崩溃。
    let audioFormatHint: CMFormatDescription?

    init(asset: AVAsset) throws {
        let tracks = try asset.tracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw NSError(domain: "VEnhance-ZDY", code: 201,
                          userInfo: [NSLocalizedDescriptionKey: "找不到视频轨道"])
        }
        let size = videoTrack.naturalSize
        decodedWidth = max(1, Int(size.width))
        decodedHeight = max(1, Int(size.height))
        sourceTransform = videoTrack.preferredTransform

        // --- 视频：独立 reader，只挂视频输出 ---
        videoReader = try AVAssetReader(asset: asset)
        let videoSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        videoOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: videoSettings)
        videoOutput.alwaysCopiesSampleData = false
        guard videoReader.canAdd(videoOutput) else {
            throw NSError(domain: "VEnhance-ZDY", code: 202,
                userInfo: [NSLocalizedDescriptionKey: "无法添加视频输出"])
        }
        videoReader.add(videoOutput)

        // --- 音频：另一个独立 reader，压缩透传（outputSettings = nil） ---
        if let audioTrack = asset.tracks(withMediaType: .audio).first,
           let reader = try? AVAssetReader(asset: asset) {
            let output = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: nil)
            output.alwaysCopiesSampleData = false
            if reader.canAdd(output) {
                reader.add(output)
                audioReader = reader
                audioOutput = output
            } else {
                audioReader = nil
                audioOutput = nil
            }
            if let raw = audioTrack.formatDescriptions.first {
                audioFormatHint = (raw as! CMFormatDescription)
            } else {
                audioFormatHint = nil
            }
        } else {
            audioReader = nil
            audioOutput = nil
            audioFormatHint = nil
        }
    }

    func start() throws {
        guard !videoStarted else { return }
        guard videoReader.startReading() else {
            throw videoReader.error ?? NSError(domain: "VEnhance-ZDY", code: 203,
                userInfo: [NSLocalizedDescriptionKey: "视频读取器启动失败"])
        }
        videoStarted = true
        _ = audioReader?.startReading()
    }

    /// 读取下一帧 BGRA。返回 nil 表示正常读到视频末尾；
    /// 读取器失败时抛出带 AVFoundation 原因的错误，避免静默“提前完成”。
    func readNextBGRAFrame() throws -> Data? {
        guard let sample = videoOutput.copyNextSampleBuffer() else {
            if videoReader.status == .failed {
                throw videoReader.error ?? NSError(domain: "VEnhance-ZDY", code: 204,
                    userInfo: [NSLocalizedDescriptionKey: "视频解码失败"])
            }
            if videoReader.status == .cancelled {
                throw CancellationError()
            }
            return nil
        }
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sample) else {
            throw NSError(domain: "VEnhance-ZDY", code: 205,
                userInfo: [NSLocalizedDescriptionKey: "解码帧缺少像素缓冲"])
        }
        guard let data = VideoReaderService.bgraData(from: pixelBuffer) else {
            throw NSError(domain: "VEnhance-ZDY", code: 206,
                userInfo: [NSLocalizedDescriptionKey: "解码帧像素读取失败"])
        }
        return data
    }

    /// 一次读出整条压缩音轨（独立 reader，不会与视频读取互相阻塞）。
    func readAllAudioBuffers() -> [CMSampleBuffer] {
        guard !audioDrained, let audioOutput else { return [] }
        audioDrained = true
        var buffers: [CMSampleBuffer] = []
        while let sample = audioOutput.copyNextSampleBuffer() {
            buffers.append(sample)
        }
        return buffers
    }

    func cancel() {
        videoReader.cancelReading()
        audioReader?.cancelReading()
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
