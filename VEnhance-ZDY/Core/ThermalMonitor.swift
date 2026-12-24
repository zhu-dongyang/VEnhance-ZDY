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
    /// requested == 0 表示 UI 上的「自动」，不能真的把整帧一次性送进 GPU：
    /// 单个 tile 的中间特征图会随面积线性放大，1080p 以上会直接耗尽 GPU 显存而闪退。
    static func recommendedTileSize(availableMemoryMB: UInt64, requested: Int) -> Int {
        let memoryCap = availableMemoryMB < 900 ? 64 : (availableMemoryMB < 1500 ? 128 : 200)
        let wanted = requested > 0 ? requested : memoryCap
        return max(32, min(wanted, memoryCap))
    }
}
