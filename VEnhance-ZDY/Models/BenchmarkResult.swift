import Foundation

struct BenchmarkSample: Identifiable, Codable {
    let id = UUID()
    let modelName: String
    let backend: String
    let deviceName: String
    let usedGPU: Bool
    let width: Int
    let height: Int
    let medianMs: Double
    let minMs: Double
    let maxMs: Double
    let iterations: Int
    let inferenceCalls: Int
    let note: String
    let timestamp: Date
}

struct CoreMLDevicePlacement: Identifiable, Codable {
    let id = UUID()
    let opName: String
    let supportedDevices: [String]
    let preferredDevice: String
}

struct CoreMLBenchmarkReport: Identifiable, Codable {
    let id = UUID()
    let modelName: String
    let computeUnits: String
    let placements: [CoreMLDevicePlacement]
    let allGPUOrANE: Bool
    let medianMs: Double?
    let note: String
    let timestamp: Date
}
