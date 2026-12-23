import Foundation
import CoreML

/// Inspects real Core ML compute placement via MLComputePlan (iOS 17+).
/// Never infers GPU participation from configuration alone.
final class CoreMLBenchmarkService {

    private let units: [(MLComputeUnits, String)] = [
        (.cpuOnly, "cpuOnly"),
        (.cpuAndGPU, "cpuAndGPU"),
        (.cpuAndNeuralEngine, "cpuAndNeuralEngine"),
        (.all, "all")
    ]

    func availableModels() -> [URL] {
        guard let root = Bundle.main.resourceURL?.appendingPathComponent("CoreML", isDirectory: true),
              let files = try? FileManager.default.contentsOfDirectory(
                  at: root, includingPropertiesForKeys: nil) else { return [] }
        return files.filter { $0.pathExtension == "mlmodelc" || $0.pathExtension == "mlpackage" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    func inspectAll() async -> [CoreMLBenchmarkReport] {
        var reports: [CoreMLBenchmarkReport] = []
        for url in availableModels() {
            for (unit, label) in units {
                let config = MLModelConfiguration()
                config.computeUnits = unit
                do {
                    let compiled: URL
                    if url.pathExtension == "mlpackage" {
                        compiled = try await MLModel.compileModel(at: url)
                    } else {
                        compiled = url
                    }
                    let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: config)
                    var placements: [CoreMLDevicePlacement] = []
                    var allGPUOrANE = true
                    if case let .program(program) = plan.modelStructure,
                       let main = program.functions["main"] {
                        for op in main.block.operations {
                            guard let usage = plan.deviceUsage(for: op) else { continue }
                            let preferred = String(describing: usage.preferred)
                            let supported: [String]
                            if #available(iOS 17.4, *) {
                                supported = usage.supported.map { String(describing: $0) }
                            } else {
                                supported = [preferred]
                            }
                            let isGPUorANE = preferred.localizedCaseInsensitiveContains("gpu")
                                || preferred.localizedCaseInsensitiveContains("neural")
                            if !isGPUorANE { allGPUOrANE = false }
                            placements.append(CoreMLDevicePlacement(
                                opName: op.opType,
                                supportedDevices: supported,
                                preferredDevice: preferred
                            ))
                        }
                    }
                    reports.append(CoreMLBenchmarkReport(
                        modelName: url.deletingPathExtension().lastPathComponent,
                        computeUnits: label,
                        placements: placements,
                        allGPUOrANE: allGPUOrANE,
                        medianMs: nil,
                        note: allGPUOrANE
                            ? "MLComputePlan 显示所有算子首选 GPU/ANE；仍需 Core ML Instrument 实测确认"
                            : "MLComputePlan 检测到 CPU 执行算子，该后端不满足 GPU 优先要求",
                        timestamp: Date()
                    ))
                } catch {
                    reports.append(CoreMLBenchmarkReport(
                        modelName: url.deletingPathExtension().lastPathComponent,
                        computeUnits: label,
                        placements: [],
                        allGPUOrANE: false,
                        medianMs: nil,
                        note: "MLComputePlan 加载失败: \(error.localizedDescription)",
                        timestamp: Date()
                    ))
                }
            }
        }
        return reports
    }
}
