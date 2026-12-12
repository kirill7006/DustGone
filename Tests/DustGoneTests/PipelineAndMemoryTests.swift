import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class PipelineAndMemoryTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DustGonePipelineTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir, FileManager.default.fileExists(atPath: tempDir.path) {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    private func createDirtyTestTIFF(named filename: String, width: Int = 180, height: Int = 180) throws -> (url: URL, speckCenter: (Int, Int)) {
        var pixels = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let base = 0.35 + 0.15 * Float(x) / Float(width)
                let idx = (y * width + x) * 3
                pixels[idx] = UInt16(base * 65535.0)
                pixels[idx + 1] = UInt16(base * 0.98 * 65535.0)
                pixels[idx + 2] = UInt16(base * 0.94 * 65535.0)
            }
        }

        // Strong bright dust speck at (60, 60)
        let cx = 60, cy = 60
        for y in (cy - 3)...(cy + 3) {
            for x in (cx - 3)...(cx + 3) where hypot(Float(x - cx), Float(y - cy)) <= 3.0 {
                let idx = (y * width + x) * 3
                pixels[idx] = 61000
                pixels[idx + 1] = 61000
                pixels[idx + 2] = 61000
            }
        }

        // Hair line from (110, 40) to (135, 115)
        for s in 0...90 {
            let t = Float(s) / 90.0
            let fx = 110.0 + t * 25.0
            let fy = 40.0 + t * 75.0
            for y in Int(fy - 2)...Int(fy + 2) {
                for x in Int(fx - 2)...Int(fx + 2) where hypot(Float(x) - fx, Float(y) - fy) <= 1.3 {
                    let idx = (y * width + x) * 3
                    pixels[idx] = 6000
                    pixels[idx + 1] = 6000
                    pixels[idx + 2] = 6000
                }
            }
        }

        let buf = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: ColorSpaceManager.displayP3
        )
        let url = tempDir.appendingPathComponent(filename)
        try PrecisionImageIO.save(buf, to: url, format: .tiffLZW)
        return (url, (cx, cy))
    }

    private func findDustGoneCLIBinary() throws -> URL {
        let bundleDir = Bundle(for: PipelineAndMemoryTests.self).bundleURL.deletingLastPathComponent()
        let sibling = bundleDir.appendingPathComponent("dustgone")
        if FileManager.default.isExecutableFile(atPath: sibling.path) {
            return sibling
        }

        // Fallback relative to source file path
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // DustGoneTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
        let candidates = [
            repoRoot.appendingPathComponent(".build/out/Products/Debug/dustgone"),
            repoRoot.appendingPathComponent(".build/out/Products/Release/dustgone"),
            repoRoot.appendingPathComponent(".build/debug/dustgone"),
            repoRoot.appendingPathComponent(".build/release/dustgone")
        ]
        for c in candidates where FileManager.default.isExecutableFile(atPath: c.path) {
            return c
        }
        throw XCTSkip("dustgone CLI executable not built alongside test bundle")
    }

    private func runProcess(executable: URL, arguments: [String], stdinText: String? = nil) throws -> (status: Int32, stdout: String, stderr: String) {
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        if let stdinText {
            let inPipe = Pipe()
            proc.standardInput = inPipe
            try proc.run()
            if let data = stdinText.data(using: .utf8) {
                inPipe.fileHandleForWriting.write(data)
            }
            try inPipe.fileHandleForWriting.close()
        } else {
            try proc.run()
        }

        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()

        return (
            proc.terminationStatus,
            String(data: outData, encoding: .utf8) ?? "",
            String(data: errData, encoding: .utf8) ?? ""
        )
    }

    // MARK: - 1. RetouchSession Full Lifecycle, Triage, Manual Tools & Undo/Redo

    func testRetouchSessionLoadDetectTriageManualToolsUndoRedoAndExport() async throws {
        let (inputURL, speckCenter) = try createDirtyTestTIFF(named: "session_input.tiff")
        let session = try await RetouchSession.load(
            url: inputURL,
            profile: .mattePlastic,
            mode: .semiAutomatic
        )

        let det = try await session.detect(includeProtectionMaps: false)
        XCTAssertGreaterThanOrEqual(det.candidates.count, 2)

        // Triage: reject first candidate, then approve it back, test uncertain triage helpers
        if let first = det.candidates.first {
            await session.rejectCandidate(id: first.id)
            let snapAfterReject = await session.snapshot()
            await session.approveCandidate(id: first.id)
            let snapAfterApprove = await session.snapshot()
            XCTAssertGreaterThanOrEqual(snapAfterApprove.enabledCount, snapAfterReject.enabledCount)
        }
        await session.approveAllUncertain()
        await session.rejectAllUncertain()

        // Full auto restore
        let restRes = try await session.restore(options: RestorationOptions(allowML: false))
        XCTAssertGreaterThan(restRes.appliedDefectCount, 0)
        XCTAssertGreaterThan(restRes.changedMask.setPixelCount, 0)

        let postAutoSnap = await session.snapshot()
        XCTAssertTrue(postAutoSnap.canUndo)

        // Manual Brush Heal
        let brushRect = try await session.applyBrushStroke(
            points: [MaskPoint(x: 25, y: 140), MaskPoint(x: 35, y: 140)],
            radius: 4.0
        )
        XCTAssertFalse(brushRect.isEmpty)

        // Manual Spot Heal
        let spotRect = try await session.applySpotHeal(
            at: MaskPoint(x: Float(speckCenter.0), y: Float(speckCenter.1)),
            searchRadius: 12.0
        )
        XCTAssertNotNil(spotRect)

        // Manual Hair Trace
        let hairRect = try await session.applyHairTrace(
            guidePoints: [MaskPoint(x: 40, y: 155), MaskPoint(x: 75, y: 165)],
            brushWidth: 2.0,
            snapRadius: 4.0
        )
        XCTAssertFalse(hairRect.isEmpty)

        // Manual Eraser over the auto-healed speck center to restore original pixels (triggers real delta & Undo entry)
        let beforeEraseChanged = await session.changedMask.setPixelCount
        let eraserRect = try await session.applyEraserStroke(
            points: [MaskPoint(x: Float(speckCenter.0), y: Float(speckCenter.1))],
            radius: 5.0,
            restoreOriginalPixels: true
        )
        XCTAssertFalse(eraserRect.isEmpty)
        let afterEraseChanged = await session.changedMask.setPixelCount
        XCTAssertLessThan(afterEraseChanged, beforeEraseChanged)

        // Undo & Redo round-trip (undoes Eraser, then redoes Eraser)
        let bufferBeforeUndo = await session.workingBuffer.pixels
        let didUndo = await session.undo()
        XCTAssertTrue(didUndo)
        let bufferAfterUndo = await session.workingBuffer.pixels
        XCTAssertNotEqual(bufferAfterUndo, bufferBeforeUndo)

        let didRedo = await session.redo()
        XCTAssertTrue(didRedo)
        let bufferAfterRedo = await session.workingBuffer.pixels
        XCTAssertEqual(bufferAfterRedo, bufferBeforeUndo)
        _ = await session.undo() // Keep the healed state for export verification

        // Preview rendering & LRU cache check (<= 128 MB)
        let origPreview = try await session.renderPreview(maxDimension: 120, showOriginal: true)
        let restPreview = try await session.renderPreview(maxDimension: 120, showOriginal: false)
        XCTAssertEqual(origPreview.width, 120)
        XCTAssertEqual(restPreview.width, 120)
        let cacheBytes = await session.previewCache.currentByteUsage
        XCTAssertGreaterThan(cacheBytes, 0)
        XCTAssertLessThanOrEqual(cacheBytes, PreviewCache<PreviewCacheKey>.defaultMaxBytes)

        // Non-destructive export & verification
        let exportURL = tempDir.appendingPathComponent("session_cleaned.tiff")
        try await session.export(to: exportURL, format: .tiffLZW)
        let verify = try QualityEvaluator.verifyExportIntegrity(
            original: await session.originalBuffer,
            restoredInMemory: await session.workingBuffer,
            exportedURL: exportURL,
            changedMask: await session.changedMask
        )
        XCTAssertTrue(verify.passed)
        XCTAssertEqual(verify.outsideMaskDiffCount, 0)
        XCTAssertTrue(verify.bitDepthMatch)
        XCTAssertTrue(verify.iccProfileByteMatch)
    }

    // MARK: - 2. BatchQueueManager, ResourceGovernor & Cancellation

    func testBatchQueueManagerAndCancellation() async throws {
        var specs: [BatchItemSpec] = []
        for idx in 0..<4 {
            let (inURL, _) = try createDirtyTestTIFF(named: "batch_in_\(idx).tiff", width: 128, height: 128)
            let outURL = tempDir.appendingPathComponent("batch_out_\(idx).tiff")
            specs.append(BatchItemSpec(inputURL: inURL, outputURL: outURL, format: .tiffLZW))
        }

        let manager = BatchQueueManager()
        final class ProgressTracker: @unchecked Sendable {
            private let lock = NSLock()
            var progressUpdates: [Int] = []
            var completedStatuses: Int = 0
            func recordProgress(_ c: Int) {
                lock.lock(); progressUpdates.append(c); lock.unlock()
            }
            func recordCompleted() {
                lock.lock(); completedStatuses += 1; lock.unlock()
            }
        }
        let tracker = ProgressTracker()

        let summary = await manager.processBatch(
            items: specs,
            profile: .mattePlastic,
            mode: .automatic,
            restorationOptions: RestorationOptions(allowML: false),
            requestedMaxConcurrency: 2,
            onStatus: { _, status, _ in
                if status == .completed {
                    tracker.recordCompleted()
                }
            },
            onProgress: { prog in
                tracker.recordProgress(prog.completedCount)
            }
        )

        XCTAssertEqual(summary.totalCount, 4)
        XCTAssertEqual(summary.completedCount, 4)
        XCTAssertEqual(summary.failedCount, 0)
        XCTAssertEqual(summary.cancelledCount, 0)
        XCTAssertGreaterThan(summary.peakFootprintBytes, 0)
        XCTAssertEqual(tracker.completedStatuses, 4)
        XCTAssertEqual(tracker.progressUpdates.last, 4)

        for spec in specs {
            XCTAssertTrue(FileManager.default.fileExists(atPath: spec.outputURL.path))
        }

        // Verify LaMa is unloaded after batch
        let lamaLoadedAfterBatch = await LaMaInpainter.shared.isLoaded
        XCTAssertFalse(lamaLoadedAfterBatch)

        // Cooperative cancellation test
        var cancelSpecs: [BatchItemSpec] = []
        for idx in 0..<6 {
            let (inURL, _) = try createDirtyTestTIFF(named: "cancel_in_\(idx).tiff", width: 160, height: 160)
            let outURL = tempDir.appendingPathComponent("cancel_out_\(idx).tiff")
            cancelSpecs.append(BatchItemSpec(inputURL: inURL, outputURL: outURL, format: .tiffLZW))
        }

        let cancelManager = BatchQueueManager()
        let cancelTask = Task {
            await cancelManager.processBatch(
                items: cancelSpecs,
                profile: .mattePlastic,
                mode: .automatic,
                requestedMaxConcurrency: 1,
                onProgress: { prog in
                    if prog.completedCount >= 1 {
                        cancelManager.requestCancellation()
                    }
                }
            )
        }
        let cancelSummary = await cancelTask.value
        XCTAssertEqual(cancelSummary.totalCount, 6)
        XCTAssertGreaterThan(cancelSummary.cancelledCount, 0, "Expected remaining batch items to be cancelled")

        // Sanity check ResourceGovernor footprint API
        let govSnap = ResourceGovernor.shared.snapshot()
        XCTAssertGreaterThan(govSnap.physFootprintMB, 0)
        XCTAssertGreaterThanOrEqual(govSnap.recommendedConcurrency, 1)
    }

    // MARK: - 3. DustGoneCLI Subcommands (profiles, doctor, analyze, clean)

    func testDustGoneCLISubcommands() throws {
        let cliURL = try findDustGoneCLIBinary()
        let (inputURL, _) = try createDirtyTestTIFF(named: "cli_in.tiff", width: 160, height: 160)
        let outputURL = tempDir.appendingPathComponent("cli_out.tiff")

        // 1. profiles --json
        let profRes = try runProcess(executable: cliURL, arguments: ["profiles", "--json"])
        XCTAssertEqual(profRes.status, 0, "profiles stderr: \(profRes.stderr)")
        let profJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(profRes.stdout.utf8)) as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(profJSON.count, 6)

        // 2. doctor --json
        let docRes = try runProcess(executable: cliURL, arguments: ["doctor", "--json"])
        XCTAssertEqual(docRes.status, 0, "doctor stderr: \(docRes.stderr)")
        let docJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(docRes.stdout.utf8)) as? [String: Any])
        XCTAssertNotNil(docJSON["osVersion"])
        XCTAssertNotNil(docJSON["metalAvailable"])
        XCTAssertNotNil(docJSON["physFootprintMB"])

        // 3. analyze --json
        let analyzeRes = try runProcess(executable: cliURL, arguments: ["analyze", inputURL.path, "--profile", "mattePlastic", "--json"])
        XCTAssertEqual(analyzeRes.status, 0, "analyze stderr: \(analyzeRes.stderr)")
        let analyzeJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(analyzeRes.stdout.utf8)) as? [String: Any])
        XCTAssertEqual(analyzeJSON["width"] as? Int, 160)
        XCTAssertEqual(analyzeJSON["sourceBitDepth"] as? Int, 16)
        XCTAssertGreaterThan(analyzeJSON["candidateCount"] as? Int ?? 0, 0)

        // 4. clean --json
        let cleanRes = try runProcess(executable: cliURL, arguments: [
            "clean", inputURL.path, "--out", outputURL.path, "--profile", "mattePlastic", "--json"
        ])
        XCTAssertEqual(cleanRes.status, 0, "clean stderr: \(cleanRes.stderr)")
        let cleanJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(cleanRes.stdout.utf8)) as? [String: Any])
        XCTAssertEqual(cleanJSON["dryRun"] as? Bool, false)
        XCTAssertGreaterThan(cleanJSON["changedPixelCount"] as? Int ?? 0, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outputURL.path))
    }

    // MARK: - 4. MCPServer JSON-RPC 2.0 (initialize, tools/list, tools/call)

    func testMCPServerJSONRPCInitializeToolsListAndToolsCall() throws {
        let cliURL = try findDustGoneCLIBinary()
        let (inputURL, _) = try createDirtyTestTIFF(named: "mcp_in.tiff", width: 128, height: 128)
        let outputURL = tempDir.appendingPathComponent("mcp_out.tiff")

        let req1: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": ["protocolVersion": "2024-11-05", "clientInfo": ["name": "xctest", "version": "1.0"]]
        ]
        let req2: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": [:]
        ]
        let req3: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": [
                "name": "dustgone_profiles",
                "arguments": [:]
            ]
        ]
        let req4: [String: Any] = [
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": [
                "name": "dustgone_clean",
                "arguments": [
                    "inputPath": inputURL.path,
                    "outputPath": outputURL.path,
                    "profile": "mattePlastic"
                ]
            ]
        ]

        let lines = try [req1, req2, req3, req4].map { obj -> String in
            let data = try JSONSerialization.data(withJSONObject: obj)
            return String(data: data, encoding: .utf8)!
        }.joined(separator: "\n") + "\n"

        let res = try runProcess(executable: cliURL, arguments: ["mcp"], stdinText: lines)
        XCTAssertEqual(res.status, 0, "mcp stderr: \(res.stderr)")

        let responseLines = res.stdout
            .split(separator: "\n")
            .map(String.init)
            .filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        XCTAssertEqual(responseLines.count, 4, "Expected 4 JSON-RPC responses, got: \(res.stdout)")

        let resp1 = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(responseLines[0].utf8)) as? [String: Any])
        XCTAssertEqual(resp1["id"] as? Int, 1)
        let r1Result = try XCTUnwrap(resp1["result"] as? [String: Any])
        XCTAssertEqual(r1Result["protocolVersion"] as? String, "2024-11-05")

        let resp2 = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(responseLines[1].utf8)) as? [String: Any])
        let r2Result = try XCTUnwrap(resp2["result"] as? [String: Any])
        let tools = try XCTUnwrap(r2Result["tools"] as? [[String: Any]])
        let toolNames = Set(tools.compactMap { $0["name"] as? String })
        XCTAssertTrue(toolNames.contains("dustgone_analyze"))
        XCTAssertTrue(toolNames.contains("dustgone_clean"))
        XCTAssertTrue(toolNames.contains("dustgone_batch"))
        XCTAssertTrue(toolNames.contains("dustgone_profiles"))
        XCTAssertTrue(toolNames.contains("dustgone_verify_16bit"))

        let resp3 = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(responseLines[2].utf8)) as? [String: Any])
        let r3Result = try XCTUnwrap(resp3["result"] as? [String: Any])
        XCTAssertEqual(r3Result["isError"] as? Bool, false)

        let resp4 = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(responseLines[3].utf8)) as? [String: Any])
        let r4Result = try XCTUnwrap(resp4["result"] as? [String: Any])
        XCTAssertEqual(r4Result["isError"] as? Bool, false)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outputURL.path))
    }
}
