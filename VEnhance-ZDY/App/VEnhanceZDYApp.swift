import SwiftUI

@main
struct VEnhanceZDYApp: App {
    @StateObject private var viewModel = MainViewModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(viewModel)
                .preferredColorScheme(.dark)
                .task {
                    await viewModel.initializeEngine()
                }
        }
    }
}
