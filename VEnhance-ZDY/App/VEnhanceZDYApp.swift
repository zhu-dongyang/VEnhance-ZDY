import SwiftUI

@main
struct VEnhanceZDYApp: App {
    @StateObject private var viewModel = MainViewModel()
    @StateObject private var authorization = AuthorizationService.shared

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(viewModel)
                .environmentObject(authorization)
                .preferredColorScheme(.dark)
                .task {
                    await viewModel.initializeEngine()
                }
                .task {
                    await authorization.refresh()
                }
        }
    }
}
