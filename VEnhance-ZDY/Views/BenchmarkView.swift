import SwiftUI

struct BenchmarkView: View {
    @EnvironmentObject var vm: MainViewModel
    @EnvironmentObject var auth: AuthorizationService
    @State private var width = 256
    @State private var height = 144
    @State private var iterations = 5

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("阶段二 · GPU 推理基准")
                            .font(.title2.bold())
                        Text("所有耗时均来自真机当前已加载模型的实际推理，不包含任何模拟数据。")
                            .font(.caption).foregroundStyle(.secondary)
                        HStack {
                            Text("分辨率")
                            Picker("", selection: $width) {
                                Text("256").tag(256)
                                Text("640").tag(640)
                                Text("1280").tag(1280)
                            }
                            .pickerStyle(.segmented)
                            Text("×")
                            Picker("", selection: $height) {
                                Text("144").tag(144)
                                Text("360").tag(360)
                                Text("720").tag(720)
                            }
                            .pickerStyle(.segmented)
                        }
                        HStack {
                            Text("重复次数")
                            Picker("", selection: $iterations) {
                                Text("3").tag(3)
                                Text("5").tag(5)
                                Text("10").tag(10)
                            }
                            .pickerStyle(.segmented)
                        }
                        Button {
                            Task { await vm.runBenchmark(width: width, height: height, iterations: iterations) }
                        } label: {
                            Label(vm.isBenchmarking ? "测试中..." : "运行真实推理基准",
                                  systemImage: "gauge.medium")
                                .frame(maxWidth: .infinity).padding()
                                .background(.cyan.opacity(0.18), in: RoundedRectangle(cornerRadius: 14))
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isBenchmarking || !vm.vulkanAvailable || !auth.isAuthorized)
                        if !auth.isAuthorized {
                            Text("设备未授权：请先在「处理」页完成白名单校验并点「刷新授权」。")
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }
                    }
                    .padding(16)
                    .background(card, in: RoundedRectangle(cornerRadius: 18))

                    VStack(alignment: .leading, spacing: 10) {
                        Text("ncnn Vulkan / MoltenVK 实测")
                            .font(.headline)
                        if vm.benchmarkSamples.isEmpty {
                            Text("尚未运行基准。")
                                .font(.caption).foregroundStyle(.secondary)
                        } else {
                            ForEach(vm.benchmarkSamples) { s in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text(s.modelName).font(.subheadline.weight(.semibold))
                                        Spacer()
                                        Text(String(format: "%.1f ms", s.medianMs))
                                            .foregroundStyle(.cyan).monospacedDigit()
                                    }
                                    Text("\(s.width)×\(s.height) · 最小 \(String(format: "%.1f", s.minMs)) ms / 最大 \(String(format: "%.1f", s.maxMs)) ms · \(s.iterations) 次 · \(s.inferenceCalls) 次 flownet/帧")
                                        .font(.caption2).foregroundStyle(.secondary)
                                    Text(s.note).font(.caption2).foregroundStyle(.secondary)
                                }
                                .padding(10)
                                .background(.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
                            }
                        }
                    }
                    .padding(16)
                    .background(card, in: RoundedRectangle(cornerRadius: 18))

                    VStack(alignment: .leading, spacing: 10) {
                        Text("Core ML MLComputePlan 设备分配")
                            .font(.headline)
                        Text("需将 .mlmodelc 放入 App Resources/CoreML 后运行；CPU 算子会标红。")
                            .font(.caption2).foregroundStyle(.secondary)
                        if vm.coreMLReports.isEmpty {
                            Text("未检测到 Core ML 模型包（可选评估路径）。")
                                .font(.caption).foregroundStyle(.secondary)
                        } else {
                            ForEach(vm.coreMLReports) { r in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        Text("\(r.modelName) · \(r.computeUnits)")
                                            .font(.caption.weight(.semibold))
                                        Spacer()
                                        Text(r.allGPUOrANE ? "GPU/ANE" : "含 CPU")
                                            .font(.caption2)
                                            .foregroundStyle(r.allGPUOrANE ? .green : .red)
                                    }
                                    Text(r.note).font(.caption2).foregroundStyle(.secondary)
                                    ForEach(r.placements.prefix(8)) { p in
                                        Text("\(p.opName) → \(p.preferredDevice)")
                                            .font(.caption2.monospaced())
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .padding(10)
                                .background(.white.opacity(0.04), in: RoundedRectangle(cornerRadius: 10))
                            }
                        }
                    }
                    .padding(16)
                    .background(card, in: RoundedRectangle(cornerRadius: 18))
                }
                .padding()
            }
            .navigationTitle("GPU 基准")
        }
    }

    private var card: Color { Color(red: 0.07, green: 0.10, blue: 0.16) }
}
