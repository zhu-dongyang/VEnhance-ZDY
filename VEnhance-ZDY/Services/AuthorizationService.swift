import Foundation
import UIKit

/// 在线白名单授权。
///
/// 工作方式：
/// 1. App 生成/读取本机「设备码」（优先 `identifierForVendor`，即同一签名证书下的稳定设备标识）。
/// 2. 启动、回到前台或用户点「刷新」时，从 GitHub 上的 `whitelist.json` 拉取白名单
///    （多个镜像按顺序回退），与本地缓存的上一份白名单一起参与判定。
/// 3. 管理员只需在 GitHub 网页端编辑 `whitelist.json`，把设备码填进 `devices[].id` 并提交，
///    App 刷新后即可生效，无需重新打包。
///
/// 隐私：唯一的网络请求是 GET 上述静态 JSON；不上传设备码、视频或任何用户数据。
/// 失败策略：联网失败时沿用上次成功拉取并缓存的名单；从未拉取成功过则拒绝（fail-closed）。
/// 说明：这是客户端软授权门槛，不能抵御改包；需要强授权时应改为服务端校验。
@MainActor
final class AuthorizationService: ObservableObject {
    static let shared = AuthorizationService()

    enum Status: Equatable {
        case checking
        case authorized(expiresAt: Date?)
        case denied(String)
        case unavailable(String)
    }

    /// 管理员可以在 App 外直接编辑的白名单文件（main 分支根目录）。
    static let whitelistEditURL = URL(string: "https://github.com/zhu-dongyang/VEnhance-ZDY/blob/main/whitelist.json")!

    @Published private(set) var status: Status = .checking
    @Published private(set) var lastSyncedAt: Date?
    @Published private(set) var isRefreshing = false

    /// 本机设备码（大写 UUID 形式），显示在首页供用户复制给管理员。
    let deviceCode: String

    private static let cacheKey = "venhance.whitelist.cache"
    private static let cacheTimeKey = "venhance.whitelist.syncedAt"
    private static let fallbackDeviceKey = "venhance.device.fallbackID"

    private let whitelistURLs: [URL] = [
        URL(string: "https://raw.githubusercontent.com/zhu-dongyang/VEnhance-ZDY/main/whitelist.json")!,
        URL(string: "https://cdn.jsdelivr.net/gh/zhu-dongyang/VEnhance-ZDY@main/whitelist.json")!,
        URL(string: "https://fastly.jsdelivr.net/gh/zhu-dongyang/VEnhance-ZDY@main/whitelist.json")!
    ]

    private let session: URLSession

    private init() {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 5
        configuration.timeoutIntervalForResource = 8
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        session = URLSession(configuration: configuration)
        deviceCode = AuthorizationService.resolveDeviceCode()

        // 先用上次缓存的名单做即时判定，避免启动时白屏等待网络。
        if let data = UserDefaults.standard.data(forKey: AuthorizationService.cacheKey),
           let file = try? JSONDecoder().decode(WhitelistFile.self, from: data) {
            lastSyncedAt = UserDefaults.standard.object(forKey: AuthorizationService.cacheTimeKey) as? Date
            status = AuthorizationService.evaluate(file: file, deviceCode: deviceCode)
        }
    }

    var isAuthorized: Bool {
        if case .authorized = status { return true }
        return false
    }

    var denialMessage: String {
        switch status {
        case .checking:
            return "正在校验设备授权，请稍候重试。"
        case .authorized:
            return ""
        case .denied(let reason):
            return "未授权：\(reason)。请把设备码加入白名单后点击「刷新」。"
        case .unavailable(let reason):
            return "未授权：\(reason)"
        }
    }

    var statusText: String {
        switch status {
        case .checking:
            return "正在校验白名单…"
        case .authorized(let expiresAt):
            if let expiresAt {
                let df = DateFormatter()
                df.locale = Locale(identifier: "en_US_POSIX")
                df.dateFormat = "yyyy-MM-dd"
                return "已授权 · 有效期至 \(df.string(from: expiresAt))"
            }
            return "已授权"
        case .denied(let reason):
            return reason
        case .unavailable(let reason):
            return reason
        }
    }

    /// 拉取最新白名单并刷新授权状态。失败时自动回退到缓存名单（若有）。
    func refresh() async {
        guard !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }

        var lastError = "无法连接白名单服务器"

        for base in whitelistURLs {
            guard var components = URLComponents(url: base, resolvingAgainstBaseURL: false) else { continue }
            // 加时间戳参数绕过 CDN/raw 的缓存，保证网页端编辑后尽快生效。
            components.queryItems = [URLQueryItem(name: "t", value: String(Int(Date().timeIntervalSince1970)))]
            guard let url = components.url else { continue }

            do {
                var request = URLRequest(url: url)
                request.cachePolicy = .reloadIgnoringLocalAndRemoteCacheData
                request.setValue("no-cache", forHTTPHeaderField: "Cache-Control")
                let (data, response) = try await session.data(for: request)
                guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                    lastError = "白名单服务器返回异常状态"
                    continue
                }
                let file = try JSONDecoder().decode(WhitelistFile.self, from: data)
                let now = Date()
                UserDefaults.standard.set(data, forKey: AuthorizationService.cacheKey)
                UserDefaults.standard.set(now, forKey: AuthorizationService.cacheTimeKey)
                lastSyncedAt = now
                status = AuthorizationService.evaluate(file: file, deviceCode: deviceCode)
                return
            } catch {
                lastError = error.localizedDescription
                continue
            }
        }

        // 所有镜像都失败：沿用上次缓存名单（若存在且可解析）。
        if let data = UserDefaults.standard.data(forKey: AuthorizationService.cacheKey),
           let file = try? JSONDecoder().decode(WhitelistFile.self, from: data) {
            lastSyncedAt = UserDefaults.standard.object(forKey: AuthorizationService.cacheTimeKey) as? Date
            status = AuthorizationService.evaluate(file: file, deviceCode: deviceCode)
        } else {
            status = .unavailable("无法验证授权（\(lastError)）。请联网后点击「刷新授权」重试。")
        }
    }

    // MARK: - 判定

    private static func evaluate(file: WhitelistFile, deviceCode: String) -> Status {
        if let enabled = file.enabled, enabled == false {
            return .denied(file.message ?? "授权服务已暂停使用")
        }
        let code = normalize(deviceCode)
        let devices = file.devices ?? []
        guard let match = devices.first(where: { normalize($0.id) == code && !code.isEmpty }) else {
            return .denied(file.message ?? "当前设备不在白名单中")
        }
        if let rawExpiry = match.expiresAt, let expiry = parseDate(rawExpiry), expiry < Date() {
            return .denied("该设备的授权已于 \(rawExpiry) 到期")
        }
        return .authorized(expiresAt: match.expiresAt.flatMap { parseDate($0) })
    }

    private static func normalize(_ raw: String) -> String {
        raw.uppercased().filter { $0.isLetter || $0.isNumber }
    }

    private static func parseDate(_ raw: String) -> Date? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        let iso = ISO8601DateFormatter()
        if let d = iso.date(from: trimmed) { return d }
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = iso.date(from: trimmed) { return d }
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "yyyy-MM-dd"
        df.timeZone = .current
        if let d = df.date(from: trimmed) {
            // 只填日期时，视为当天 23:59:59 到期。
            return d.addingTimeInterval(86399)
        }
        return nil
    }

    private static func resolveDeviceCode() -> String {
        if let idfv = UIDevice.current.identifierForVendor?.uuidString, !idfv.isEmpty {
            return idfv.uppercased()
        }
        let defaults = UserDefaults.standard
        if let saved = defaults.string(forKey: fallbackDeviceKey), !saved.isEmpty {
            return saved
        }
        let generated = UUID().uuidString.uppercased()
        defaults.set(generated, forKey: fallbackDeviceKey)
        return generated
    }
}

// MARK: - whitelist.json 数据结构

private struct WhitelistFile: Codable {
    let enabled: Bool?
    let message: String?
    let devices: [WhitelistDevice]?
}

private struct WhitelistDevice: Codable {
    let id: String
    let note: String?
    let expiresAt: String?
}
