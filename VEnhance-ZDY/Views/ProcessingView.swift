import SwiftUI

struct ProcessingView: View {
    @EnvironmentObject var vm: MainViewModel
    @Binding var isPresented: Bool
    @Binding var showExport: Bool

    var body: some View {
        VStack(spacing: 22) {
            Spacer()
            ZStack {
                Circle()
                    .stroke(Color.white.opacity(0.08), lineWidth: 14)
                    .frame(width: 190, height: 190)
                Circle()
                    .trim(from: 0, to: vm.status.progress)
                    .stroke(LinearGradient(colors: [.cyan, .purple], startPoint: .topLeading,
                                           endPoint: .bottomTrailing),
                            style: StrokeStyle(lineWidth: 14, lineCap: .round))
                    .frame(width: 190, height: 190)
                    .rotationEffect(.degrees(-90))
                    .animation(.easeOut(duration: 0.25), value: vm.status.progress)
                VStack {
                    Text(String(format: "%.0f%%", vm.status.progress * 100))
                        .font(.system(size: 42, weight: .bold, design: .rounded))
                        .monospacedDigit()
                    Text(vm.status.phase)
                        .font(.caption)
                        .foregroundStyle(.cyan)
                }
            }

            VStack(spacing: 10) {
                metricRow("当前帧 / 总帧数", "\(vm.status.currentFrame) / \(vm.status.totalFrames)")
                metricRow("平均推理耗时", String(format: "%.1f ms", vm.status.avgInferenceMs))
                metricRow("GPU 实际参与", vm.status.gpuUsed ? "是" : "等待推理")
                metricRow("推理后端", vm.status.backend.isEmpty ? "—" : vm.status.backend)
                metricRow("设备温度", vm.status.thermalText)
                metricRow("可用内存", "\(vm.status.availableMemoryMB) MB")
                metricRow("GPU 利用率", "iOS 无可靠公开接口，不显示估算值")
            }
            .padding()
            .background(Color(red: 0.07, green: 0.10, blue: 0.16),
                        in: RoundedRectangle(cornerRadius: 16))

            if let result = vm.result {
                Button {
                    isPresented = false
                    showExport = true
                } label: {
                    Text("处理完成 · 查看导出结果")
                        .frame(maxWidth: .infinity)
                        .padding(16)
                        .background(.green.opacity(0.2), in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
                Text("耗时 \(String(format: "%.1f", result.elapsedSeconds)) 秒 · \(result.note)")
                    .font(.caption2).foregroundStyle(.secondary)
            } else if vm.isProcessing {
                Button(role: .destructive) {
                    vm.cancelProcessing()
                } label: {
                    Text("取消处理")
                        .frame(maxWidth: .infinity)
                        .padding(16)
                        .background(.red.opacity(0.16), in: RoundedRectangle(cornerRadius: 14))
                }
                .buttonStyle(.plain)
            } else if let err = vm.errorMessage {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .multilineTextAlignment(.center)
                Button("返回") { isPresented = false }
                    .buttonStyle(.borderedProminent)
            }
            Spacer()
        }
        .padding()
        .background(Color(red: 0.03, green: 0.05, blue: 0.09).ignoresSafeArea())
    }

    private func metricRow(_ title: String, _ value: String) -> some View {
        HStack {
            Text(title).font(.caption).foregroundStyle(.secondary)
            Spacer()
            Text(value).font(.caption.monospacedDigit().weight(.medium))
                .lineLimit(1)
        }
    }
}
