import SwiftUI

struct ContentView: View {
    @EnvironmentObject var vm: MainViewModel
    @EnvironmentObject var auth: AuthorizationService
    @Environment(\.scenePhase) private var scenePhase
    @State private var showProcessing = false
    @State private var showExport = false

    var body: some View {
        TabView {
            HomeView(showProcessing: $showProcessing, showExport: $showExport)
                .tabItem {
                    Label("处理", systemImage: "sparkles.rectangle.stack")
                }
            ModelSelectionView()
                .tabItem {
                    Label("模型", systemImage: "cpu")
                }
            BenchmarkView()
                .tabItem {
                    Label("GPU 基准", systemImage: "gauge.with.dots.needle.50percent")
                }
            LicenseView()
                .tabItem {
                    Label("许可", systemImage: "doc.text")
                }
        }
        .tint(.cyan)
        .background(Color(red: 0.03, green: 0.05, blue: 0.09).ignoresSafeArea())
        .fullScreenCover(isPresented: $showProcessing) {
            ProcessingView(isPresented: $showProcessing, showExport: $showExport)
                .environmentObject(vm)
        }
        .fullScreenCover(isPresented: $showExport) {
            ExportView(isPresented: $showExport)
                .environmentObject(vm)
        }
        .alert("提示", isPresented: Binding(
            get: { vm.errorMessage != nil },
            set: { if !$0 { vm.errorMessage = nil } }
        )) {
            Button("确定", role: .cancel) {}
        } message: {
            Text(vm.errorMessage ?? "")
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .active {
                Task { await auth.refresh() }
            }
        }
    }
}
