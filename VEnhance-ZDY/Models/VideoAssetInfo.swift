import Foundation
import AVFoundation

struct VideoAssetInfo: Equatable {
    let url: URL
    let filename: String
    let durationSeconds: Double
    let width: Int
    let height: Int
    let fps: Double
    let estimatedFrameCount: Int
    let hasAudio: Bool
    let fileSizeBytes: Int64

    var resolutionText: String { "\(width) × \(height)" }
    var fpsText: String { String(format: "%.2f fps", fps) }
    var durationText: String {
        let m = Int(durationSeconds) / 60
        let s = Int(durationSeconds) % 60
        return String(format: "%02d:%02d", m, s)
    }

    static func load(from url: URL) async throws -> VideoAssetInfo {
        let asset = AVURLAsset(url: url)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw NSError(domain: "VEnhance-ZDY", code: 200,
                          userInfo: [NSLocalizedDescriptionKey: "文件中没有视频轨道"])
        }
        let naturalSize = try await videoTrack.load(.naturalSize)
        let nominalFrameRate = try await videoTrack.load(.nominalFrameRate)
        let duration = try await asset.load(.duration)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value ?? 0

        let transform = try await videoTrack.load(.preferredTransform)
        let rotated = abs(transform.b) > 0.5 || abs(transform.c) > 0.5
        let width = rotated ? Int(naturalSize.height) : Int(naturalSize.width)
        let height = rotated ? Int(naturalSize.width) : Int(naturalSize.height)
        let fps = nominalFrameRate > 0 ? Double(nominalFrameRate) : 30.0

        return VideoAssetInfo(
            url: url,
            filename: url.lastPathComponent,
            durationSeconds: duration.seconds,
            width: width,
            height: height,
            fps: fps,
            estimatedFrameCount: Int((duration.seconds * fps).rounded()),
            hasAudio: !audioTracks.isEmpty,
            fileSizeBytes: size
        )
    }
}
