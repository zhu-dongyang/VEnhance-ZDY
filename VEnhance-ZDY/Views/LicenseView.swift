import SwiftUI

struct LicenseView: View {
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    Text("许可证与隐私")
                        .font(.title2.bold())
                    Text("所有视频解码、AI 推理与编码均在本机完成，不联网、不上传用户视频、不调用第三方 AI API。")
                        .font(.subheadline).foregroundStyle(.cyan)

                    group("AGPL 边界") {
                        "本 App 为独立原生 Swift / Objective-C++ / Metal 实现，不复制 k4yt3x/video2x 的 C++ 源码、CMake 工程或 Vulkan shader，因此不构成 Video2X (AGPL-3.0) 的派生作品。模型权重按各自上游来源单独取得。"
                    }
                    group("开源组件") {
                        "ncnn 20261020 — BSD-3-Clause\nMoltenVK v1.4.2 — Apache-2.0\nRIFE (hzwer/Practical-RIFE) — MIT\nReal-ESRGAN (xinntao/Real-ESRGAN) — BSD-3-Clause\nReal-CUGAN (bilibili/ailab) — MIT 代码\nAnime4K (bloc97/Anime4K) — MIT\nXcodeGen — MIT（仅构建时使用）"
                    }
                    group("模型权重说明") {
                        "RIFE v4.26 权重源自 hzwer/Practical-RIFE，上游 README 明确声明与项目同属 MIT 许可。\nReal-CUGAN 权重未随仓库提供独立权重许可证文件，商业分发前请向作者确认授权。\nAnime4K 增强为独立编写的 Metal Shader，非 GLSL 直译。"
                    }
                    group("未引入的依赖") {
                        "不引入 FFmpeg / libplacebo，iOS 端使用 AVFoundation / VideoToolbox 完成解码、编码与音频处理，避免 LGPL / GPL 义务。"
                    }
                }
                .padding()
            }
            .navigationTitle("许可")
        }
    }

    private func group(_ title: String, _ bodyText: String) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title).font(.headline)
            Text(bodyText).font(.footnote).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .background(Color(red: 0.07, green: 0.10, blue: 0.16),
                    in: RoundedRectangle(cornerRadius: 16))
    }
}
