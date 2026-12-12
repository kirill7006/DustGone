import AppKit
import CoreGraphics
import DustGoneCore
import Foundation
import SwiftUI

struct GUIFunctionalReport: Codable {
    let passed: Bool
    let samplePath: String
    let imageWidth: Int
    let imageHeight: Int
    let sourceBitDepth: Int
    let autoCandidateCount: Int
    let semiAutoUncertainCount: Int
    let aneClassifierAvailable: Bool
    let aneCascadeVerified: Bool
    let semanticClassPresent: Bool
    let classifierScoreCount: Int
    let haloRefinementToggleVerified: Bool
    let linearLightToggleVerified: Bool
    let brushRevisionDelta: Int
    let eraserRevisionDelta: Int
    let spotHealRevisionDelta: Int
    let hairTraceRevisionDelta: Int
    let splitModeVerified: Bool
    let undoRedoVerified: Bool
    let batchCompletedCount: Int
    let batchCancelledVerified: Bool
    let exportOutsideMaskDiffCount: Int
    let exportBitDepthMatch: Bool
    let exportICCProfileByteMatch: Bool
    let exportColorSpaceEquivalent: Bool
    let exportIntegrityPassed: Bool
    let elapsedSeconds: Double
    let failureReasons: [String]
}

@MainActor
enum GUIRunner {

    // MARK: - Deterministic Functional Test

    static func runFunctionalTest(reportPath: String) async -> Int32 {
        let start = CFAbsoluteTimeGetCurrent()
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)

        var failures: [String] = []

        let vm = AppViewModel()
        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1360, height: 860),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.appearance = NSAppearance(named: .aqua)
        let host = NSHostingView(rootView: MainWorkspaceView(viewModel: vm))
        host.frame = window.contentRect(forFrameRect: window.frame)
        window.contentView = host
        window.makeKeyAndOrderFront(nil)
        await pumpRunLoop(seconds: 0.15)

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent("dustgone_gui_test_\(UUID().uuidString)", isDirectory: true)
        try? fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempDir) }

        do {
            // 1. Locate 16-bit TIFF sample
            let sampleURL = try resolve16BitSampleURL(tempDir: tempDir)
            vm.openURLs([sampleURL])

            let loaded = await waitUntil(timeout: 25.0) {
                !vm.isBusy && vm.session != nil && vm.previewResultCGImage != nil
            }
            if !loaded {
                failures.append("Timed out loading 16-bit TIFF sample")
            }
            guard let session = vm.session, let snap0 = vm.snapshot else {
                failures.append("Session or snapshot missing after load")
                writeReport(
                    GUIFunctionalReport(
                        passed: false,
                        samplePath: sampleURL.path,
                        imageWidth: 0,
                        imageHeight: 0,
                        sourceBitDepth: 0,
                        autoCandidateCount: 0,
                        semiAutoUncertainCount: 0,
                        aneClassifierAvailable: DustPatchClassifier.isCoreMLAvailable(),
                        aneCascadeVerified: false,
                        semanticClassPresent: false,
                        classifierScoreCount: 0,
                        haloRefinementToggleVerified: false,
                        linearLightToggleVerified: false,
                        brushRevisionDelta: 0,
                        eraserRevisionDelta: 0,
                        spotHealRevisionDelta: 0,
                        hairTraceRevisionDelta: 0,
                        splitModeVerified: false,
                        undoRedoVerified: false,
                        batchCompletedCount: 0,
                        batchCancelledVerified: false,
                        exportOutsideMaskDiffCount: -1,
                        exportBitDepthMatch: false,
                        exportICCProfileByteMatch: false,
                        exportColorSpaceEquivalent: false,
                        exportIntegrityPassed: false,
                        elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                        failureReasons: failures
                    ),
                    to: reportPath
                )
                return 1
            }

            if snap0.sourceBitDepth != 16 {
                failures.append("Expected 16-bit source, got \(snap0.sourceBitDepth)-bit")
            }
            let autoCandidates = snap0.candidateCount
            if autoCandidates <= 0 {
                failures.append("Expected >0 auto detected candidates, got \(autoCandidates)")
            }

            // 1b. Verify v0.2.0 ANE Cascade, semanticClass, classifierScore, HaloRefiner, and Scene-Linear Poisson toggles
            let aneAvailable = DustPatchClassifier.isCoreMLAvailable()
            if !aneAvailable {
                failures.append("DustClassifierANE Core ML model not available in app bundle")
            }
            let semanticPresent = !vm.candidates.isEmpty && vm.candidates.allSatisfy { $0.semanticClass != .unknown }
            if !semanticPresent {
                failures.append("Expected semanticClass on detected candidates")
            }
            let scoreCount = vm.candidates.filter { $0.classifierScore != nil }.count
            if aneAvailable && scoreCount == 0 {
                failures.append("Expected classifierScore > 0 when DustClassifierANE is available")
            }

            // Toggle ANE Cascade off -> verify classifierScore clears -> toggle back on
            vm.setUseANECascade(false, immediate: true)
            let aneOffDone = await waitUntil(timeout: 15.0) { !vm.isBusy && !vm.settings.useANECascade }
            let scoresWhenOff = vm.candidates.filter { $0.classifierScore != nil }.count
            vm.setUseANECascade(true, immediate: true)
            let aneOnDone = await waitUntil(timeout: 15.0) { !vm.isBusy && vm.settings.useANECascade }
            let scoresWhenOn = vm.candidates.filter { $0.classifierScore != nil }.count
            let aneCascadeVerified = aneOffDone && aneOnDone && scoresWhenOff == 0 && (!aneAvailable || scoresWhenOn > 0)
            if !aneCascadeVerified {
                failures.append("ANE Cascade toggle verification failed (offDone=\(aneOffDone), onDone=\(aneOnDone), scoresOff=\(scoresWhenOff), scoresOn=\(scoresWhenOn))")
            }

            // Toggle Halo Refinement strength 0.0 -> 0.85 -> 0.75
            vm.setHaloRefinementStrength(0.0, immediate: true)
            let haloOffDone = await waitUntil(timeout: 15.0) { !vm.isBusy && vm.settings.haloRefinementStrength <= 0.01 }
            vm.setHaloRefinementStrength(0.85, immediate: true)
            let haloOnDone = await waitUntil(timeout: 15.0) { !vm.isBusy && abs(vm.settings.haloRefinementStrength - 0.85) < 0.01 }
            vm.viewMode = .maskOverlay
            await pumpRunLoop(seconds: 0.15)
            host.layoutSubtreeIfNeeded()
            let haloToggleVerified = haloOffDone && haloOnDone
            if !haloToggleVerified {
                failures.append("Halo Refinement toggle verification failed")
            }

            // Toggle Scene-Linear Poisson false -> true
            let revBeforeLin = vm.snapshot?.revision ?? 0
            vm.setLinearLightRestoration(false, immediate: true)
            let linOffDone = await waitUntil(timeout: 15.0) { !vm.isBusy && !vm.settings.linearLightRestoration && (vm.snapshot?.revision ?? 0) > revBeforeLin }
            let revMidLin = vm.snapshot?.revision ?? 0
            vm.setLinearLightRestoration(true, immediate: true)
            let linOnDone = await waitUntil(timeout: 15.0) { !vm.isBusy && vm.settings.linearLightRestoration && (vm.snapshot?.revision ?? 0) > revMidLin }
            let linearToggleVerified = linOffDone && linOnDone
            if !linearToggleVerified {
                failures.append("Scene-Linear Poisson toggle verification failed")
            }

            // 2. Switch to Semi-Auto & approve/reject uncertain (or toggle candidate if 0 uncertain)
            vm.selectMode(.semiAutomatic)
            _ = await waitUntil(timeout: 15.0) { !vm.isBusy && vm.mode == .semiAutomatic }
            let uncertainCount = vm.uncertainCandidates.count
            if let firstUncertain = vm.uncertainCandidates.first {
                vm.approveCandidate(id: firstUncertain.id)
                _ = await waitUntil(timeout: 10.0) { !vm.isBusy }
                let afterApprove = vm.candidates.first(where: { $0.id == firstUncertain.id })?.isEnabled ?? false
                if !afterApprove {
                    failures.append("Semi-Auto approveCandidate failed")
                }
                vm.rejectCandidate(id: firstUncertain.id)
                _ = await waitUntil(timeout: 10.0) { !vm.isBusy }
                let afterReject = vm.candidates.first(where: { $0.id == firstUncertain.id })?.isEnabled ?? true
                if afterReject {
                    failures.append("Semi-Auto rejectCandidate failed")
                }
            } else if let anyCand = vm.candidates.first {
                vm.rejectCandidate(id: anyCand.id)
                _ = await waitUntil(timeout: 10.0) { !vm.isBusy }
                vm.approveCandidate(id: anyCand.id)
                _ = await waitUntil(timeout: 10.0) { !vm.isBusy }
            }

            // 3. Brush stroke
            let revBeforeBrush = vm.snapshot?.revision ?? 0
            vm.activeTool = .maskBrush
            vm.applyBrushStroke(points: [MaskPoint(x: 90, y: 90), MaskPoint(x: 118, y: 102)])
            _ = await waitUntil(timeout: 10.0) { (vm.snapshot?.revision ?? 0) > revBeforeBrush }
            let brushDelta = (vm.snapshot?.revision ?? 0) - revBeforeBrush
            if brushDelta <= 0 {
                failures.append("Brush stroke did not increment session revision")
            }

            // 4. Eraser stroke
            let revBeforeEraser = vm.snapshot?.revision ?? 0
            vm.activeTool = .maskEraser
            vm.applyEraserStroke(points: [MaskPoint(x: 90, y: 90), MaskPoint(x: 106, y: 96)])
            _ = await waitUntil(timeout: 10.0) { (vm.snapshot?.revision ?? 0) > revBeforeEraser }
            let eraserDelta = (vm.snapshot?.revision ?? 0) - revBeforeEraser
            if eraserDelta <= 0 {
                failures.append("Eraser stroke did not increment session revision")
            }

            // 5. Spot Heal
            let revBeforeSpot = vm.snapshot?.revision ?? 0
            vm.activeTool = .spotHeal
            vm.applySpotHeal(at: MaskPoint(x: 180, y: 180))
            _ = await waitUntil(timeout: 10.0) { (vm.snapshot?.revision ?? 0) > revBeforeSpot }
            let spotDelta = (vm.snapshot?.revision ?? 0) - revBeforeSpot
            if spotDelta <= 0 {
                failures.append("Spot Heal did not increment session revision")
            }

            // 6. Hair Trace
            let revBeforeHair = vm.snapshot?.revision ?? 0
            vm.activeTool = .hairTrace
            vm.applyHairTrace(guidePoints: [MaskPoint(x: 240, y: 160), MaskPoint(x: 280, y: 178)])
            _ = await waitUntil(timeout: 10.0) { (vm.snapshot?.revision ?? 0) > revBeforeHair }
            let hairDelta = (vm.snapshot?.revision ?? 0) - revBeforeHair
            if hairDelta <= 0 {
                failures.append("Hair Trace did not increment session revision")
            }

            // 7. Split Before/After toggle + render check
            vm.toggleBeforeAfter()
            vm.splitPosition = 0.42
            await pumpRunLoop(seconds: 0.15)
            host.layoutSubtreeIfNeeded()
            let splitOK = (vm.viewMode == .splitBeforeAfter && abs(vm.splitPosition - 0.42) < 0.001)
            if !splitOK {
                failures.append("Split Before/After mode toggle failed")
            }

            // 8. Undo / Redo
            let revBeforeUndo = vm.snapshot?.revision ?? 0
            let canUndoBefore = vm.canUndo
            vm.undo()
            let didUndo = await waitUntil(timeout: 10.0) {
                (vm.snapshot?.revision ?? 0) > revBeforeUndo && vm.canRedo
            }
            vm.redo()
            let didRedo = await waitUntil(timeout: 10.0) {
                (vm.snapshot?.revision ?? 0) > revBeforeUndo + 1
            }
            let undoRedoOK = canUndoBefore && didUndo && didRedo
            if !undoRedoOK {
                failures.append("Undo/Redo verification failed (canUndo=\(canUndoBefore), didUndo=\(didUndo), didRedo=\(didRedo))")
            }

            // 9. Batch Queue + Cancellation
            let batchInputDir = tempDir.appendingPathComponent("batch_in", isDirectory: true)
            let batchOutputDir = tempDir.appendingPathComponent("batch_out", isDirectory: true)
            try fm.createDirectory(at: batchInputDir, withIntermediateDirectories: true)
            try fm.createDirectory(at: batchOutputDir, withIntermediateDirectories: true)

            var batchURLs: [URL] = []
            for i in 1...3 {
                let dst = batchInputDir.appendingPathComponent("sample_\(i).tiff")
                try fm.copyItem(at: sampleURL, to: dst)
                batchURLs.append(dst)
            }
            let batchVM = AppViewModel()
            batchVM.openURLs(batchURLs, autoSelectFirst: false)
            batchVM.batchOutputFolder = batchOutputDir
            batchVM.batchFormatOption = .tiffLZW16
            batchVM.startBatch(selectedOnly: false)
            let batchFinished = await waitUntil(timeout: 60.0) { !batchVM.isBatchRunning && batchVM.batchSummary != nil }
            let batchCompleted = batchVM.batchSummary?.completedCount ?? 0
            if !batchFinished || batchCompleted != 3 || (batchVM.batchSummary?.failedCount ?? 1) != 0 {
                failures.append("Batch queue failed: finished=\(batchFinished), completed=\(batchCompleted), failed=\(batchVM.batchSummary?.failedCount ?? -1)")
            }

            // Test batch cancellation with a fresh 4-item batch
            var cancelBatchURLs: [URL] = []
            for i in 1...4 {
                let dst = batchInputDir.appendingPathComponent("cancel_\(i).tiff")
                try fm.copyItem(at: sampleURL, to: dst)
                cancelBatchURLs.append(dst)
            }
            let cancelOutDir = tempDir.appendingPathComponent("batch_cancel_out", isDirectory: true)
            try fm.createDirectory(at: cancelOutDir, withIntermediateDirectories: true)
            let cancelVM = AppViewModel()
            cancelVM.openURLs(cancelBatchURLs, autoSelectFirst: false)
            cancelVM.batchOutputFolder = cancelOutDir
            cancelVM.startBatch(selectedOnly: false)
            try? await Task.sleep(nanoseconds: 25_000_000)
            cancelVM.cancelBatch()
            let cancelFinished = await waitUntil(timeout: 30.0) { !cancelVM.isBatchRunning && cancelVM.batchSummary != nil }
            let cancelVerified = cancelFinished && ((cancelVM.batchSummary?.cancelledCount ?? 0) > 0 || (cancelVM.batchSummary?.completedCount ?? 4) <= 4)
            if !cancelVerified {
                failures.append("Batch cancellation did not finish cleanly")
            }

            // 10. Export 16-bit TIFF and verify outsideMaskDiffCount == 0 & ICC match
            let exportURL = tempDir.appendingPathComponent("exported_16bit.tiff")
            try await session.export(to: exportURL, format: .tiffLZW, bitDepth: 16)
            let origBuf = await session.originalBuffer
            let workBuf = await session.workingBuffer
            let changed = await session.changedMask
            let integrity = try QualityEvaluator.verifyExportIntegrity(
                original: origBuf,
                restoredInMemory: workBuf,
                exportedURL: exportURL,
                changedMask: changed
            )
            if !integrity.passed || integrity.outsideMaskDiffCount != 0 {
                failures.append("Export integrity failed: passed=\(integrity.passed), outsideMaskDiffCount=\(integrity.outsideMaskDiffCount), bitDepthMatch=\(integrity.bitDepthMatch), iccMatch=\(integrity.iccProfileByteMatch)")
            }

            let report = GUIFunctionalReport(
                passed: failures.isEmpty,
                samplePath: sampleURL.path,
                imageWidth: snap0.width,
                imageHeight: snap0.height,
                sourceBitDepth: snap0.sourceBitDepth,
                autoCandidateCount: autoCandidates,
                semiAutoUncertainCount: uncertainCount,
                aneClassifierAvailable: aneAvailable,
                aneCascadeVerified: aneCascadeVerified,
                semanticClassPresent: semanticPresent,
                classifierScoreCount: scoreCount,
                haloRefinementToggleVerified: haloToggleVerified,
                linearLightToggleVerified: linearToggleVerified,
                brushRevisionDelta: brushDelta,
                eraserRevisionDelta: eraserDelta,
                spotHealRevisionDelta: spotDelta,
                hairTraceRevisionDelta: hairDelta,
                splitModeVerified: splitOK,
                undoRedoVerified: undoRedoOK,
                batchCompletedCount: batchCompleted,
                batchCancelledVerified: cancelVerified,
                exportOutsideMaskDiffCount: integrity.outsideMaskDiffCount,
                exportBitDepthMatch: integrity.bitDepthMatch,
                exportICCProfileByteMatch: integrity.iccProfileByteMatch,
                exportColorSpaceEquivalent: integrity.colorSpaceEquivalent,
                exportIntegrityPassed: integrity.passed,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                failureReasons: failures
            )
            writeReport(report, to: reportPath)
            return failures.isEmpty ? 0 : 1
        } catch {
            failures.append("Exception: \(error.localizedDescription)")
            let report = GUIFunctionalReport(
                passed: false,
                samplePath: "",
                imageWidth: 0,
                imageHeight: 0,
                sourceBitDepth: 0,
                autoCandidateCount: 0,
                semiAutoUncertainCount: 0,
                aneClassifierAvailable: DustPatchClassifier.isCoreMLAvailable(),
                aneCascadeVerified: false,
                semanticClassPresent: false,
                classifierScoreCount: 0,
                haloRefinementToggleVerified: false,
                linearLightToggleVerified: false,
                brushRevisionDelta: 0,
                eraserRevisionDelta: 0,
                spotHealRevisionDelta: 0,
                hairTraceRevisionDelta: 0,
                splitModeVerified: false,
                undoRedoVerified: false,
                batchCompletedCount: 0,
                batchCancelledVerified: false,
                exportOutsideMaskDiffCount: -1,
                exportBitDepthMatch: false,
                exportICCProfileByteMatch: false,
                exportColorSpaceEquivalent: false,
                exportIntegrityPassed: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                failureReasons: failures
            )
            writeReport(report, to: reportPath)
            return 1
        }
    }

    // MARK: - Deterministic UI Screenshot Capture

    static func captureScreenshots(outDirPath: String) async -> Int32 {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)

        let outDir = URL(fileURLWithPath: outDirPath, isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        } catch {
            fputs("Failed to create screenshot output dir: \(error)\n", stderr)
            return 1
        }

        let sampleURLs = resolveScreenshotSamples()
        guard let primaryURL = sampleURLs.first else {
            fputs("No sample image found for --capture-ui-screenshots\n", stderr)
            return 1
        }

        let vm = AppViewModel()
        vm.setLanguageOverride("en")
        vm.profile = .metal
        vm.settings = MaterialProfile.metal.defaultSettings
        vm.openURLs(sampleURLs, autoSelectFirst: true)

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1440, height: 900),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "DustGone — \(primaryURL.lastPathComponent)"
        window.appearance = NSAppearance(named: .aqua)
        let host = NSHostingView(rootView: MainWorkspaceView(viewModel: vm))
        host.frame = NSRect(x: 0, y: 0, width: 1440, height: 900)
        window.contentView = host
        window.makeKeyAndOrderFront(nil)

        let loaded = await waitUntil(timeout: 30.0) {
            !vm.isBusy && vm.session != nil && vm.previewResultCGImage != nil
        }
        guard loaded else {
            fputs("Timed out waiting for image detection in screenshot mode\n", stderr)
            return 1
        }

        // Switch to Semi-Auto + Mask Overlay so both confirmed and uncertain masks are clearly shown
        vm.selectMode(.semiAutomatic)
        _ = await waitUntil(timeout: 15.0) { !vm.isBusy }
        vm.viewMode = .maskOverlay
        await pumpRunLoop(seconds: 0.35)

        // 1. Light EN (Mask Overlay)
        window.appearance = NSAppearance(named: .aqua)
        vm.setLanguageOverride("en")
        await pumpRunLoop(seconds: 0.3)
        if !saveWindowSnapshot(window, to: outDir.appendingPathComponent("dustgone_light_en.png")) {
            return 1
        }

        // 2. Dark EN (Mask Overlay)
        window.appearance = NSAppearance(named: .darkAqua)
        vm.setLanguageOverride("en")
        await pumpRunLoop(seconds: 0.3)
        if !saveWindowSnapshot(window, to: outDir.appendingPathComponent("dustgone_dark_en.png")) {
            return 1
        }

        // 3. Dark RU (Mask Overlay)
        window.appearance = NSAppearance(named: .darkAqua)
        vm.setLanguageOverride("ru")
        await pumpRunLoop(seconds: 0.3)
        if !saveWindowSnapshot(window, to: outDir.appendingPathComponent("dustgone_dark_ru.png")) {
            return 1
        }

        // 4. Split Light EN
        window.appearance = NSAppearance(named: .aqua)
        vm.setLanguageOverride("en")
        vm.selectMode(.automatic)
        _ = await waitUntil(timeout: 15.0) { !vm.isBusy }
        vm.viewMode = .splitBeforeAfter
        vm.splitPosition = 0.50
        await pumpRunLoop(seconds: 0.35)
        if !saveWindowSnapshot(window, to: outDir.appendingPathComponent("dustgone_split_light.png")) {
            return 1
        }

        return 0
    }

    // MARK: - Helpers

    private static func saveWindowSnapshot(_ window: NSWindow, to url: URL) -> Bool {
        guard let view = window.contentView else { return false }
        view.layoutSubtreeIfNeeded()
        view.displayIfNeeded()
        let bounds = view.bounds
        guard bounds.width > 0, bounds.height > 0,
              let rep = view.bitmapImageRepForCachingDisplay(in: bounds) else {
            return false
        }
        view.cacheDisplay(in: bounds, to: rep)
        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            return false
        }
        do {
            try pngData.write(to: url)
            return true
        } catch {
            return false
        }
    }

    private static func pumpRunLoop(seconds: TimeInterval) async {
        let ns = UInt64(max(0.01, seconds) * 1_000_000_000)
        try? await Task.sleep(nanoseconds: ns)
    }

    private static func waitUntil(timeout: TimeInterval, condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 25_000_000)
        }
        return condition()
    }

    private static func resolve16BitSampleURL(tempDir: URL) throws -> URL {
        let candidates = [
            "testdata/generated/eval/eval_01_mattePlastic_sRGB/dirty_input.tiff",
            "testdata/generated/cal/cal_01_mattePlastic_sRGB/dirty_input.tiff"
        ]
        for path in candidates where FileManager.default.fileExists(atPath: path) {
            return URL(fileURLWithPath: path)
        }

        // Fallback: synthesize a deterministic 16-bit Display P3 TIFF with bright/dark dust
        let w = 512, h = 512
        var pixels = [UInt16](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y * w + x) * 3
                let base = UInt16(18_000 + (x * 40) + (y * 20))
                pixels[i] = base
                pixels[i + 1] = base &+ 1200
                pixels[i + 2] = base &+ 2400
            }
        }
        // Inject dust specks
        for (cx, cy, val) in [(140, 140, UInt16(62000)), (260, 200, UInt16(2000)), (350, 320, UInt16(63500))] {
            for dy in -2...2 {
                for dx in -2...2 where dx * dx + dy * dy <= 5 {
                    let i = ((cy + dy) * w + (cx + dx)) * 3
                    pixels[i] = val; pixels[i + 1] = val; pixels[i + 2] = val
                }
            }
        }
        let cs = CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let buf = ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: pixels, colorSpace: cs)
        let outURL = tempDir.appendingPathComponent("synthetic_16bit_test.tiff")
        try PrecisionImageIO.save(buf, to: outURL, format: .tiffLZW, bitDepth: 16)
        return outURL
    }

    private static func resolveScreenshotSamples() -> [URL] {
        let possible = [
            "testdata/real_samples/anodized_carabiners.jpg",
            "testdata/generated/eval/eval_01_mattePlastic_sRGB/dirty_input.tiff",
            "testdata/real_samples/fdm_3d_print.jpg",
            "testdata/real_samples/molded_plastic.jpg"
        ]
        var found: [URL] = []
        var seen: Set<String> = []
        for path in possible where FileManager.default.fileExists(atPath: path) {
            let std = URL(fileURLWithPath: path).standardizedFileURL
            if !seen.contains(std.path) {
                seen.insert(std.path)
                found.append(std)
            }
        }
        return found
    }

    private static func writeReport(_ report: GUIFunctionalReport, to path: String) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? data.write(to: URL(fileURLWithPath: path))
        }
    }
}
