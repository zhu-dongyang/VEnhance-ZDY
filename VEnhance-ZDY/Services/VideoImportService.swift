import Foundation
import SwiftUI
import UniformTypeIdentifiers

struct VideoImportService {
    static func supportedContentTypes() -> [UTType] {
        var types: [UTType] = [.movie, .video, .mpeg4Movie, .quickTimeMovie, .avi]
        if let mkv = UTType(filenameExtension: "mkv") { types.append(mkv) }
        return types
    }

    static func temporaryCopy(of url: URL) throws -> URL {
        let dir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("VEnhanceZDYInputs", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let dest = dir.appendingPathComponent(UUID().uuidString + "." + url.pathExtension)
        if url != dest {
            try FileManager.default.copyItem(at: url, to: dest)
        }
        return dest
    }
}
