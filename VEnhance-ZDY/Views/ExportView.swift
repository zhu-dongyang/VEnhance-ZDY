import SwiftUI
import AVKit

struct ExportView: View {
    @EnvironmentObject var vm: MainViewModel
    @Binding var isPresented: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    if let result = vm.result {
                        Text("输出视频").font(.title2.bold())
                        VideoPlayer(player: AVPlayer(url: result.outputURL))
                            .frame(height: 230)
                            .clipShape(RoundedRectangle(cornerRadius: 14))

                        if let info = vm.selectedVideo {
                            comparisonCard(info: info, result: result)
                        }

                        HStack(spacing: 12) {
                            Button {
                                Task { await vm.saveToPhotos() }
                            } label: {
                                Label("保存到相册", systemImage: "square.and.arrow.down")
                                    .frame(maxWidth: .infinity).padding()
                                    .background(.cyan.opacity(0.18), in: RoundedRectangle(cornerRadius: 14))
                            }
                            .buttonStyle(.plain)

                            ShareLink(item: result.outputURL) {
                                Label("分享", systemImage: "square.and.arrow.up")
                                    .frame(maxWidth: .infinity).padding()
                                    .background(.purple.opacity(0.18), in: RoundedRectangle(cornerRadius: 14))
                            }
                        }
                        Text("实际推理后端：\(result.backend) · \(result.note)")
                            .font(.caption2).foregroundStyle(.secondary)
                    } else {
                        Text("尚无导出结果")
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity)
                            .padding(40)
                    }
                }
                .padding()
            }
            .navigationTitle("导出")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("关闭") { isPresented = false }
                }
            }
        }
    }

    private func comparisonCard(info: VideoAssetInfo, result: ProcessingResult) -> some View {
        VStack(spacing: 10) {
            HStack {
                Text("").frame(width: 80)
                Text("原始").frame(maxWidth: .infinity)
                Text("输出").frame(maxWidth: .infinity)
                Text("目标").frame(maxWidth: .infinity)
            }
            .font(.caption2).foregroundStyle(.secondary)
            compareRow("分辨率", info.resolutionText,
                       "\(result.outputWidth) × \(result.outputHeight)",
                       targetResolution(info: info))
            compareRow("帧率", info.fpsText,
                       String(format: "%.2f fps", result.outputFPS),
                       targetFPS(info: info))
            compareRow("帧数", "\(info.estimatedFrameCount)",
                       "\(result.outputFrames)", "真实补帧")
            compareRow("体积", formatBytes(info.fileSizeBytes),
                       formatBytes(result.fileSizeBytes), "H.264")
        }
        .padding()
        .background(Color(red: 0.07, green: 0.10, blue: 0.16),
                    in: RoundedRectangle(cornerRadius: 16))
    }

    private func compareRow(_ title: String, _ orig: String, _ out: String, _ target: String) -> some View {
        HStack {
            Text(title).font(.caption2).foregroundStyle(.secondary).frame(width: 80, alignment: .leading)
            Text(orig).font(.caption.monospacedDigit()).frame(maxWidth: .infinity)
            Text(out).font(.caption.monospacedDigit().weight(.semibold)).foregroundStyle(.cyan)
                .frame(maxWidth: .infinity)
            Text(target).font(.caption2).foregroundStyle(.secondary).frame(maxWidth: .infinity)
        }
    }

    private func targetResolution(info: VideoAssetInfo) -> String {
        guard let opt = ModelManager.shared.option(for: vm.config.srModelID),
              vm.config.enableSuperResolution else { return "不变" }
        return "\(info.width * opt.scale) × \(info.height * opt.scale)"
    }

    private func targetFPS(info: VideoAssetInfo) -> String {
        guard vm.config.enableInterpolation else { return "不变" }
        return String(format: "%.1f fps", info.fps * Double(vm.config.fpsMultiplier))
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let mb = Double(bytes) / 1048576
        return String(format: "%.1f MB", mb)
    }
}
