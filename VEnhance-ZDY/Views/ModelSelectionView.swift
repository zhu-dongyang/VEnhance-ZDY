import SwiftUI

struct ModelSelectionView: View {
    @EnvironmentObject var vm: MainViewModel

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    section(title: "RIFE · AI 补帧", subtitle: "MIT · hzwer/Practical-RIFE",
                            content: rifeList)
                    section(title: "Real-ESRGAN / Real-CUGAN · 超分辨率",
                            subtitle: "BSD-3-Clause / MIT · 权重许可见「许可」页",
                            content: srList)
                    section(title: "Anime4K 风格 Metal 增强",
                            subtitle: "独立 MSL 实现 · 非 GLSL 直译",
                            content: animeList)
                }
                .padding()
            }
            .navigationTitle("模型选择")
        }
    }

    private func section(title: String, subtitle: String, content: some View) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title).font(.headline)
            Text(subtitle).font(.caption2).foregroundStyle(.secondary)
            content
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(Color(red: 0.07, green: 0.10, blue: 0.16), in: RoundedRectangle(cornerRadius: 18))
    }

    private var rifeList: some View {
        VStack(spacing: 8) {
            let models = ModelManager.shared.rifeModels
            if models.isEmpty {
                Text("未找到 RIFE 模型。请先运行 Tools/fetch_models.py --set core")
                    .font(.caption).foregroundStyle(.orange)
            }
            ForEach(models, id: \.self) { name in
                Button {
                    vm.config.rifeModel = name
                    vm.config.enableInterpolation = true
                } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(name).font(.subheadline.weight(.semibold))
                            Text(name.contains("v4.26") ? "最新高精度 · 单 flownet · 5 次推理/插值帧"
                                 : (name.contains("lite") ? "轻量高速 · padding 128" : "v4 系列"))
                                .font(.caption2).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text(String(format: "%.1f MiB",
                                    Double(ModelManager.shared.fileSize("rife/\(name)/flownet.bin")) / 1048576))
                            .font(.caption2.monospaced())
                        if vm.config.rifeModel == name {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.cyan)
                        }
                    }
                    .padding(10)
                    .background(vm.config.rifeModel == name
                                 ? Color.cyan.opacity(0.12) : Color.white.opacity(0.04),
                                 in: RoundedRectangle(cornerRadius: 10))
                }
                .buttonStyle(.plain)
            }
        }
    }

    private var srList: some View {
        VStack(spacing: 8) {
            ForEach(ModelManager.shared.srModels) { opt in
                Button {
                    vm.config.srModelID = opt.id
                    vm.config.srEngine = opt.engine
                    vm.config.enableSuperResolution = true
                } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(opt.displayName).font(.subheadline.weight(.semibold))
                            Text("\(opt.engine.rawValue) · \(opt.note)")
                                .font(.caption2).foregroundStyle(.secondary)
                        }
                        Spacer()
                        Text("\(opt.scale)x · \(String(format: "%.1f MiB", Double(opt.sizeBytes) / 1048576))")
                            .font(.caption2.monospaced())
                        if vm.config.srModelID == opt.id {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.cyan)
                        }
                    }
                    .padding(10)
                    .background(vm.config.srModelID == opt.id
                                 ? Color.cyan.opacity(0.12) : Color.white.opacity(0.04),
                                 in: RoundedRectangle(cornerRadius: 10))
                }
                .buttonStyle(.plain)
            }
        }
    }

    private var animeList: some View {
        VStack(spacing: 8) {
            ForEach([
                (NCAnime4KMode.restore, "边缘引导锐化", "Sobel 梯度控制非锐化掩模强度"),
                (NCAnime4KMode.denoiseSharpen, "双边降噪 + 锐化", "保留线条的同时抑制色块噪点"),
                (NCAnime4KMode.upscale2x, "2x 边缘定向放大", "仅用于单张图片预览，视频模式自动回退锐化")
            ], id: \.0) { mode, title, desc in
                Button {
                    vm.config.animeMode = mode
                    vm.config.enableAnimeEnhance = true
                } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(title).font(.subheadline.weight(.semibold))
                            Text(desc).font(.caption2).foregroundStyle(.secondary)
                        }
                        Spacer()
                        if vm.config.animeMode == mode {
                            Image(systemName: "checkmark.circle.fill").foregroundStyle(.cyan)
                        }
                    }
                    .padding(10)
                    .background(vm.config.animeMode == mode
                                 ? Color.cyan.opacity(0.12) : Color.white.opacity(0.04),
                                 in: RoundedRectangle(cornerRadius: 10))
                }
                .buttonStyle(.plain)
            }
        }
    }
}
