import Foundation

enum SREngine: String, CaseIterable, Identifiable {
    case realESRGAN = "Real-ESRGAN"
    case realCUGAN = "Real-CUGAN"

    var id: String { rawValue }
}

enum PipelineOrder: String, CaseIterable, Identifiable {
    case srThenRife = "先超分再补帧"
    case rifeThenSR = "先补帧再超分"

    var id: String { rawValue }
}

struct ModelOption: Identifiable, Hashable {
    let id: String
    let engine: SREngine
    let relativePath: String
    let scale: Int
    let displayName: String
    let note: String
    let sizeBytes: Int64
}

struct ProcessingConfig: Equatable {
    var enableInterpolation = true
    var enableSuperResolution = false
    var enableAnimeEnhance = false

    var rifeModel = "rife-v4.26"
    var fpsMultiplier = 2                 // 2 or 4
    var srEngine: SREngine = .realESRGAN
    var srModelID = "realesr-animevideov3-x2"
    var animeMode: NCAnime4KMode = .restore
    var pipelineOrder: PipelineOrder = .srThenRife

    var tta = false
    var tileSize = 128                    // 0 = process whole frame without tiling
    var preserveAudio = true

    var modeSummary: String {
        switch (enableInterpolation, enableSuperResolution) {
        case (true, false): return "模式 A · 只补帧"
        case (false, true): return "模式 B · 只提高分辨率"
        case (true, true):  return "模式 C · 补帧 + 提高分辨率"
        default:            return "仅 Anime4K 风格增强"
        }
    }
}
