import Foundation

struct SystemSample {
    let thermalState: ProcessInfo.ThermalState
    let availableMemoryMB: UInt64

    var thermalText: String {
        switch thermalState {
        case .nominal: return "正常"
        case .fair:    return "轻微发热"
        case .serious: return "明显发热 · 建议降低倍率"
        case .critical: return "严重过热 · 系统可能降频"
        @unknown default: return "未知"
        }
    }
}

enum ThermalMonitor {
    static func sample() -> SystemSample {
        let available = os_proc_available_memory()
        return SystemSample(thermalState: ProcessInfo.processInfo.thermalState,
                            availableMemoryMB: UInt64(available) / (1024 * 1024))
    }

    /// iOS has no public API for reliable per-app GPU utilization; do not fabricate a percentage.
    static func recommendedTileSize(availableMemoryMB: UInt64, requested: Int) -> Int {
        let safe = availableMemoryMB < 900 ? 64 : (availableMemoryMB < 1500 ? 96 : requested)
        return min(requested, safe)
    }
}
