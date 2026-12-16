import AppKit
import DustGoneCore
import SwiftUI

@main
enum DustGoneEntryPoint {
    private static let cliSubcommands: Set<String> = [
        "analyze", "mask", "clean", "batch", "profiles", "benchmark", "dump-proposals", "doctor", "mcp", "help", "--help", "-h", "--version"
    ]

    @MainActor
    static func main() {
        let args = CommandLine.arguments
        let invokedName = URL(fileURLWithPath: args.first ?? "").lastPathComponent
        let firstArg = args.count > 1 ? args[1] : ""

        if invokedName == "dustgone" || cliSubcommands.contains(firstArg) {
            let helpersCLI = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/dustgone")
            if FileManager.default.isExecutableFile(atPath: helpersCLI.path) {
                let proc = Process()
                proc.executableURL = helpersCLI
                proc.arguments = Array(args.dropFirst())
                try? proc.run()
                proc.waitUntilExit()
                exit(proc.terminationStatus)
            }
        }

        if let idx = args.firstIndex(of: "--gui-functional-test") {
            let reportPath = (idx + 1 < args.count) ? args[idx + 1] : "/tmp/dustgone_gui_report.json"
            let app = NSApplication.shared
            app.setActivationPolicy(.accessory)
            Task { @MainActor in
                let code = await GUIRunner.runFunctionalTest(reportPath: reportPath)
                exit(code)
            }
            app.run()
        }

        if let idx = args.firstIndex(of: "--capture-ui-screenshots") {
            let outDir = (idx + 1 < args.count) ? args[idx + 1] : "/tmp/dustgone_screenshots"
            let app = NSApplication.shared
            app.setActivationPolicy(.accessory)
            Task { @MainActor in
                let code = await GUIRunner.captureScreenshots(outDirPath: outDir)
                exit(code)
            }
            app.run()
        }

        DustGoneSwiftUIApp.main()
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    weak var viewModel: AppViewModel?
    private var pendingURLs: [URL] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        let args = CommandLine.arguments
        if args.contains("--verify-windowgroup-inspector") {
            NSApp.setActivationPolicy(.accessory)
        } else {
            NSApp.setActivationPolicy(.regular)
        }
        if let openIdx = args.firstIndex(of: "--open"), openIdx + 1 < args.count {
            let url = URL(fileURLWithPath: args[openIdx + 1])
            enqueueOrOpen([url])
        }
        flushPendingURLsIfReady()
    }

    func application(_ sender: NSApplication, openFile filename: String) -> Bool {
        enqueueOrOpen([URL(fileURLWithPath: filename)])
        return true
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        enqueueOrOpen(urls)
    }

    func applicationWillTerminate(_ notification: Notification) {
        viewModel?.cleanupSessionCacheSync()
    }

    func enqueueOrOpen(_ urls: [URL]) {
        if let viewModel {
            viewModel.openURLs(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func attach(viewModel: AppViewModel) {
        self.viewModel = viewModel
        flushPendingURLsIfReady()
    }

    private func flushPendingURLsIfReady() {
        guard let viewModel, !pendingURLs.isEmpty else { return }
        let urls = pendingURLs
        pendingURLs.removeAll()
        viewModel.openURLs(urls)
    }
}

struct DustGoneSwiftUIApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @State private var viewModel = AppViewModel()

    var body: some Scene {
        WindowGroup {
            MainWorkspaceView(viewModel: viewModel)
                .frame(minWidth: 1020, minHeight: 680)
                .onAppear {
                    appDelegate.attach(viewModel: viewModel)
                    let args = CommandLine.arguments
                    if let idx = args.firstIndex(of: "--verify-windowgroup-inspector") {
                        let reportPath = (idx + 1 < args.count) ? args[idx + 1] : "/tmp/dg_windowgroup_report.json"
                        Task { @MainActor in
                            let code = await GUIRunner.runWindowGroupInspectorVerification(
                                viewModel: viewModel,
                                reportPath: reportPath
                            )
                            exit(code)
                        }
                    }
                }
        }
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button(L("menu.open_image")) {
                    viewModel.openPanelForImages()
                }
                .keyboardShortcut("o", modifiers: [.command])

                Button(L("menu.open_folder")) {
                    viewModel.openPanelForFolder()
                }
                .keyboardShortcut("o", modifiers: [.command, .shift])

                Divider()

                Button(L("menu.export")) {
                    viewModel.exportPanel()
                }
                .keyboardShortcut("e", modifiers: [.command])
                .disabled(viewModel.session == nil || viewModel.isBusy)

                Button(L("menu.batch_export")) {
                    viewModel.toggleExportQueue()
                }
                .keyboardShortcut("e", modifiers: [.command, .shift])
                .disabled(viewModel.galleryItems.isEmpty)

                Button(L("menu.batch_export_full_auto")) {
                    viewModel.openFullAutoBatchExport()
                }
                .keyboardShortcut("e", modifiers: [.command, .shift, .option])
                .disabled(viewModel.galleryItems.isEmpty)
            }

            CommandGroup(replacing: .undoRedo) {
                Button(L("menu.undo")) {
                    viewModel.undo()
                }
                .keyboardShortcut("z", modifiers: [.command])
                .disabled(!viewModel.canUndo || viewModel.isBusy)

                Button(L("menu.redo")) {
                    viewModel.redo()
                }
                .keyboardShortcut("z", modifiers: [.command, .shift])
                .disabled(!viewModel.canRedo || viewModel.isBusy)

                Divider()

                Button(L("menu.reset")) {
                    viewModel.resetToOriginal()
                }
                .keyboardShortcut("r", modifiers: [.command])
                .disabled(viewModel.session == nil || viewModel.isBusy)

                Button(L("menu.rerun_clean")) {
                    viewModel.rerunAutoClean()
                }
                .disabled(viewModel.session == nil || viewModel.isBusy)

                Divider()

                Button(L("action.copy_settings")) {
                    viewModel.copyCurrentEditSettings()
                }
                .keyboardShortcut("c", modifiers: [.command, .shift])
                .disabled(viewModel.session == nil)

                Button(L("action.apply_settings")) {
                    viewModel.presentCopyApplySheet()
                }
                .keyboardShortcut("v", modifiers: [.command, .shift])
                .disabled(viewModel.galleryItems.isEmpty)
            }

            CommandMenu("Canvas") {
                Button(L("menu.zoom_fit")) {
                    viewModel.setZoomToFit()
                }
                .keyboardShortcut("0", modifiers: [.command])

                Button(L("menu.zoom_100")) {
                    viewModel.setZoom(1.0)
                }
                .keyboardShortcut("1", modifiers: [.command])

                Button(L("menu.zoom_200")) {
                    viewModel.setZoom(2.0)
                }
                .keyboardShortcut("2", modifiers: [.command])

                Divider()

                Button(L("menu.toggle_before_after")) {
                    viewModel.toggleBeforeAfter()
                }

                Button("\(L("menu.toggle_mask_overlay")) (M)") {
                    viewModel.toggleMaskOverlay()
                }

                Button("\(L("tool.spot_check")) (H)") {
                    viewModel.toggleSpotCheck()
                }
                .disabled(viewModel.session == nil)

                Button(L("inspector.toggle")) {
                    viewModel.isInspectorPresented.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])

                Divider()

                Button(L("zones.select_subject")) {
                    viewModel.selectSubjectAuto()
                }
                .disabled(viewModel.session == nil || viewModel.isBusy)

                Button(L("zones.auto_material")) {
                    viewModel.autoDetectMaterialZones()
                }
                .disabled(viewModel.session == nil || viewModel.isBusy)

                Button("\(L("zones.show_overlay")) (Z)") {
                    viewModel.toggleZoneOverlay()
                }
                .disabled(viewModel.zones.isEmpty)

                Divider()

                Button(L("menu.brush_smaller")) {
                    viewModel.adjustBrushRadius(delta: -2.0)
                }
                Button(L("menu.brush_larger")) {
                    viewModel.adjustBrushRadius(delta: 2.0)
                }
            }
        }
    }
}
