import SwiftUI
import PhotosUI
import AVKit
import UniformTypeIdentifiers
import UIKit

struct VideoFileTransferable: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { item in
            SentTransferredFile(item.url)
        } importing: { received in
            let dir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
                .appendingPathComponent("VEnhanceZDYInputs", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let dest = dir.appendingPathComponent(UUID().uuidString + "." + received.file.pathExtension)
            try FileManager.default.copyItem(at: received.file, to: dest)
            return Self(url: dest)
        }
    }
}

struct HomeView: View {
    @EnvironmentObject var vm: MainViewModel
    @EnvironmentObject var auth: AuthorizationService
    @Binding var showProcessing: Bool
    @Binding var showExport: Bool
    @State private var showFileImporter = false
    @State private var showPhotoPicker = false
    @State private var photoItem: PhotosPickerItem?
    @State private var copiedDeviceCode = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    header
                    whitelistSection
                    importSection
                    if let info = vm.selectedVideo {
                        previewSection(info: info)
                        modeSection
                        parameterSection(info: info)
                        startButton
                    }
                    if let r = vm.result {
                        Button {
                            showExport = true
                        } label: {
                            HStack {
                                Image(systemName: "checkmark.circle.fill")
                                Text("查看上次导出结果")
                                Spacer()
                                Image(systemName: "chevron.right")
                            }
                            .padding()
                            .background(Color.green.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
                        }
                        .buttonStyle(.plain)
                    }
                    Spacer(minLength: 30)
                }
                .padding()
            }
            .navigationTitle("VEnhance ZDY")
            .fileImporter(isPresented: $showFileImporter,
                          allowedContentTypes: [.movie, .video, .mpeg4Movie, .quickTimeMovie],
                          allowsMultipleSelection: false) { result in
                if case .success(let urls) = result, let url = urls.first {
                    Task { await vm.importVideo(url: url) }
                }
            }
            .photosPicker(isPresented: $showPhotoPicker, selection: $photoItem, matching: .videos)
            .task(id: photoItem) {
                guard let photoItem else { return }
                if let transferable = try? await photoItem.loadTransferable(type: VideoFileTransferable.self) {
                    await vm.importVideo(url: transferable.url)
                }
                self.photoItem = nil
            }
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: "bolt.horizontal.circle.fill")
                    .font(.system(size: 30))
                    .foregroundStyle(.cyan)
                VStack(alignment: .leading) {
                    Text("本地 AI 视频增强")
                        .font(.title2.bold())
                    Text("本地 Metal GPU 推理 · 仅白名单校验联网 · 不上传视频")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 8) {
                statusChip(text: vm.vulkanAvailable ? "Metal GPU 就绪" : "GPU 不可用",
                           ok: vm.vulkanAvailable)
                statusChip(text: vm.metalAvailable ? "Metal Shader 就绪" : "Metal 不可用",
                           ok: vm.metalAvailable)
            }
            Text(vm.gpuName)
                .font(.caption2.monospaced())
                .foregroundStyle(.cyan.opacity(0.8))
        }
        .padding(16)
        .background(cardBackground, in: RoundedRectangle(cornerRadius: 18))
    }

    private var whitelistSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: auth.isAuthorized ? "checkmark.seal.fill" : "lock.shield")
                    .foregroundStyle(auth.isAuthorized ? .green : .orange)
                Text("设备授权")
                    .font(.headline)
                Spacer()
                Button {
                    Task { await auth.refresh() }
                } label: {
                    HStack(spacing: 5) {
                        if auth.isRefreshing {
                            ProgressView().scaleEffect(0.7)
                        } else {
                            Image(systemName: "arrow.clockwise")
                        }
                        Text(auth.isRefreshing ? "校验中" : "刷新授权")
                    }
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.cyan)
                }
                .buttonStyle(.plain)
                .disabled(auth.isRefreshing)
            }

            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("设备码（发给管理员加入白名单）")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Text(auth.deviceCode)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .lineLimit(1)
                        .minimumScaleFactor(0.55)
                }
                Spacer(minLength: 6)
                Button {
                    UIPasteboard.general.string = auth.deviceCode
                    copiedDeviceCode = true
                    Task {
                        try? await Task.sleep(nanoseconds: 1_500_000_000)
                        copiedDeviceCode = false
                    }
                } label: {
                    Label(copiedDeviceCode ? "已复制" : "复制",
                          systemImage: copiedDeviceCode ? "checkmark" : "doc.on.doc")
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(copiedDeviceCode ? .green : .cyan)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 8)
                        .background(.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 9))
                }
                .buttonStyle(.plain)
            }
            .padding(10)
            .background(.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))

            switch auth.status {
            case .checking:
                statusLine(text: "正在校验白名单…", color: .secondary)
            case .authorized:
                statusLine(text: auth.statusText, color: .green)
            case .denied(let reason):
                VStack(alignment: .leading, spacing: 6) {
                    statusLine(text: reason, color: .orange)
                    Text("请把上方设备码发给管理员：网页端编辑仓库根目录的 whitelist.json，将设备码填入 devices[].id 并提交，再点「刷新授权」即可生效。")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    Link(destination: AuthorizationService.whitelistEditURL) {
                        Label("打开白名单文件（管理员）", systemImage: "safari")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.cyan)
                    }
                }
            case .unavailable(let reason):
                statusLine(text: reason, color: .orange)
            }

            if let synced = auth.lastSyncedAt {
                Text("最近校验：\(synced.formatted(date: .abbreviated, time: .shortened))")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .background(cardBackground, in: RoundedRectangle(cornerRadius: 18))
    }

    private func statusLine(text: String, color: Color) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Circle()
                .fill(color)
                .frame(width: 7, height: 7)
                .padding(.top, 5)
            Text(text)
                .font(.caption)
                .foregroundStyle(color)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var importSection: some View {
        VStack(spacing: 10) {
            HStack(spacing: 12) {
                Button {
                    showFileImporter = true
                } label: {
                    Label("从文件导入", systemImage: "folder.badge.plus")
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(.cyan.opacity(0.16), in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
                Button {
                    showPhotoPicker = true
                } label: {
                    Label("从相册选择", systemImage: "photo.on.rectangle.angled")
                        .frame(maxWidth: .infinity)
                        .padding()
                        .background(.purple.opacity(0.16), in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
            }
            Text("支持 MP4 / MOV / M4V 等系统可解码格式")
                .font(.caption2)
                .foregroundStyle(.secondary)
        }
    }

    private func previewSection(info: VideoAssetInfo) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("源视频").font(.headline)
            VideoPlayer(player: AVPlayer(url: info.url))
                .frame(height: 210)
                .clipShape(RoundedRectangle(cornerRadius: 12))
            HStack {
                Text(info.filename).font(.subheadline.weight(.medium))
                Spacer()
                Button("更换") { showFileImporter = true }
                    .font(.caption)
                    .foregroundStyle(.cyan)
            }
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                infoCell("分辨率", info.resolutionText)
                infoCell("帧率", info.fpsText)
                infoCell("时长", info.durationText)
                infoCell("音频", info.hasAudio ? "有" : "无")
            }
        }
        .padding(16)
        .background(cardBackground, in: RoundedRectangle(cornerRadius: 18))
    }

    private var modeSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(vm.config.modeSummary)
                .font(.headline)
            Toggle("AI 补帧 · RIFE", isOn: $vm.config.enableInterpolation)
            Toggle("AI 超分辨率", isOn: $vm.config.enableSuperResolution)
            Toggle("Anime4K 风格增强 (Metal)", isOn: $vm.config.enableAnimeEnhance)
        }
        .padding(16)
        .background(cardBackground, in: RoundedRectangle(cornerRadius: 18))
    }

    private func parameterSection(info: VideoAssetInfo) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("处理参数").font(.headline)

            if vm.config.enableInterpolation {
                HStack {
                    Text("目标帧率")
                    Spacer()
                    Picker("", selection: $vm.config.fpsMultiplier) {
                        Text("×2  (\(String(format: "%.1f", info.fps * 2)) fps)").tag(2)
                        Text("×4  (\(String(format: "%.1f", info.fps * 4)) fps)").tag(4)
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 220)
                }
                HStack {
                    Text("RIFE 模型")
                    Spacer()
                    Picker("", selection: $vm.config.rifeModel) {
                        ForEach(ModelManager.shared.rifeModels, id: \.self) { Text($0).tag($0) }
                    }
                    .pickerStyle(.menu)
                }
            }

            if vm.config.enableSuperResolution {
                let options = ModelManager.shared.srModels
                HStack {
                    Text("超分模型")
                    Spacer()
                    Picker("", selection: $vm.config.srModelID) {
                        ForEach(options) { opt in
                            Text(opt.displayName).tag(opt.id)
                        }
                    }
                    .pickerStyle(.menu)
                }
                if let selected = ModelManager.shared.option(for: vm.config.srModelID) {
                    Text(selected.note)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    HStack {
                        Text("Tile 分块")
                        Spacer()
                        Picker("", selection: $vm.config.tileSize) {
                            Text("整帧").tag(0)
                            Text("64").tag(64)
                            Text("128").tag(128)
                            Text("200").tag(200)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 220)
                    }
                    Toggle("TTA 八方向增强（画质优先 · 8 倍耗时）", isOn: $vm.config.tta)
                }
            }

            if vm.config.enableInterpolation && vm.config.enableSuperResolution {
                HStack {
                    Text("处理顺序")
                    Spacer()
                    Picker("", selection: $vm.config.pipelineOrder) {
                        ForEach(PipelineOrder.allCases) { Text($0.rawValue).tag($0) }
                    }
                    .pickerStyle(.menu)
                }
            }

            if vm.config.enableAnimeEnhance {
                HStack {
                    Text("Metal 模式")
                    Spacer()
                    Picker("", selection: $vm.config.animeMode) {
                        Text("边缘锐化").tag(NCAnime4KMode.restore)
                        Text("降噪+锐化").tag(NCAnime4KMode.denoiseSharpen)
                        Text("2x 放大(图片)").tag(NCAnime4KMode.upscale2x)
                    }
                    .pickerStyle(.menu)
                }
            }

            Toggle("保留原始音频", isOn: $vm.config.preserveAudio)
        }
        .padding(16)
        .background(cardBackground, in: RoundedRectangle(cornerRadius: 18))
    }

    private var startButton: some View {
        Button {
            vm.startProcessing()
            showProcessing = true
        } label: {
            HStack {
                Image(systemName: auth.isAuthorized ? "play.circle.fill" : "lock.fill")
                Text(auth.isAuthorized ? "开始处理" : "开始处理 · 需设备授权")
                    .font(.headline.bold())
            }
            .frame(maxWidth: .infinity)
            .padding(16)
            .background(LinearGradient(colors: [.cyan, .blue, .purple],
                                       startPoint: .leading, endPoint: .trailing),
                        in: RoundedRectangle(cornerRadius: 16))
            .foregroundStyle(.black)
        }
        .buttonStyle(.plain)
        .disabled(!vm.vulkanAvailable || vm.isProcessing || !auth.isAuthorized)
        .opacity(auth.isAuthorized ? 1 : 0.45)
    }

    private var cardBackground: Color {
        Color(red: 0.07, green: 0.10, blue: 0.16)
    }

    private func infoCell(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.caption2).foregroundStyle(.secondary)
            Text(value).font(.subheadline.monospacedDigit().weight(.semibold))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
    }

    private func statusChip(text: String, ok: Bool) -> some View {
        HStack(spacing: 5) {
            Circle().fill(ok ? .green : .red).frame(width: 7, height: 7)
            Text(text).font(.caption2)
        }
        .padding(.horizontal, 9).padding(.vertical, 5)
        .background(.white.opacity(0.06), in: Capsule())
    }
}
