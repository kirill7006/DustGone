import CoreGraphics
@testable import DustGoneCore
import Foundation
import XCTest

final class V080HairAndWorkflowTests: XCTestCase {

    // MARK: - 1. Mask-Free Clean Startup Defaults

    func testAllProfilesDefaultToMaskFreeInteractiveStartup() {
        for profile in MaterialProfile.allCases {
            let s = profile.defaultSettings
            XCTAssertFalse(s.autoIsolateOnOpen, "\(profile.rawValue) must not auto-isolate on open")
            XCTAssertFalse(s.autoIsolateSubject, "\(profile.rawValue) must not auto-isolate subject on default open")
            XCTAssertFalse(s.autoDetectMaterialZones, "\(profile.rawValue) must not auto-create material zones on open")
        }
        let bare = RetouchSettings()
        XCTAssertFalse(bare.autoIsolateOnOpen)
        XCTAssertFalse(bare.autoIsolateSubject)
        XCTAssertFalse(bare.autoDetectMaterialZones)
    }

    // MARK: - 2. Zone Kind Switching & Undo/Redo

    func testRetouchSessionSetZoneKindUpdatesMaterialOverrideAndUndoRedo() async throws {
        let w = 64, h = 64
        let pixels = [UInt16](repeating: 32_768, count: w * h * 3)
        let buf = ImageBuffer16(
            width: w,
            height: h,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!
        )
        let session = RetouchSession(buffer: buf, profile: .autoMaterial, mode: .automatic)

        var zoneMask = BitMask(width: 20, height: 20)
        for y in 0..<20 {
            for x in 0..<20 { zoneMask.set(x, y, true) }
        }
        let zone = RetouchZone(
            rect: PixelRect(x: 10, y: 10, width: 20, height: 20),
            mask: zoneMask,
            kind: .manualZone,
            name: "Manual Object",
            materialOverride: nil
        )
        await session.addZone(zone)

        await session.setZoneKind(id: zone.id, kind: .materialFDM)
        let curZones = await session.zones
        XCTAssertEqual(curZones.first?.kind, .materialFDM)
        XCTAssertEqual(curZones.first?.materialOverride, .fdmPrint)

        await session.undo()
        let afterUndo = await session.zones
        XCTAssertEqual(afterUndo.first?.kind, .manualZone)
        XCTAssertNil(afterUndo.first?.materialOverride)

        await session.redo()
        let afterRedo = await session.zones
        XCTAssertEqual(afterRedo.first?.kind, .materialFDM)
        XCTAssertEqual(afterRedo.first?.materialOverride, .fdmPrint)
    }

    // MARK: - 3. HairMaskRefiner Shadow-Skirt Capture & Shield Stop

    func testHairMaskRefinerCapturesParallelDropShadowAndRespectsEdgeShield() {
        let w = 96, h = 96
        let count = w * h
        var r = [Float](repeating: 0.45, count: count)
        var g = [Float](repeating: 0.45, count: count)
        var b = [Float](repeating: 0.45, count: count)
        var targetMask = [Bool](repeating: false, count: count)
        var edgeShield = [Float](repeating: 0.0, count: count)

        // Draw a horizontal bright hair at y = 44 (width ~2 px) and parallel dark drop shadow at y = 47..48,
        // plus a protected structural boundary at x >= 76.
        for x in 16..<86 {
            for y in 44...45 {
                let idx = y * w + x
                r[idx] = 0.90; g[idx] = 0.89; b[idx] = 0.87
                if x < 74 && y == 44 {
                    targetMask[idx] = true
                }
            }
            for y in 47...48 {
                let idx = y * w + x
                r[idx] = 0.16; g[idx] = 0.16; b[idx] = 0.16
            }
        }
        for y in 0..<h {
            for x in 76..<w {
                edgeShield[y * w + x] = 0.92
            }
        }

        let roi = PlanarFloatROI(rect: PixelRect(x: 0, y: 0, width: w, height: h), red: r, green: g, blue: b)
        let refined = HairMaskRefiner.refineHairMask(
            roi: roi,
            targetMask: targetMask,
            edgeShield: edgeShield,
            textShield: [Float](repeating: 0.0, count: count),
            isPeriodicSurface: false
        )

        XCTAssertTrue(refined.hasShadowSkirt, "Expected HairMaskRefiner to detect one-sided dark shadow skirt")
        XCTAssertGreaterThan(refined.addedShadowPixels, 20, "Shadow skirt below bright hair should be captured")
        XCTAssertTrue(refined.coreBoolMask[47 * w + 40], "Shadow pixel beneath hair should be included")
        // Verify edgeShield barrier is never crossed
        for y in 0..<h {
            for x in 76..<w {
                XCTAssertFalse(refined.coreBoolMask[y * w + x], "HairMaskRefiner must not cross strong edgeShield")
            }
        }
    }

    // MARK: - 4. Collinear Hair Fragment Bridging & Shield Guard

    func testBridgeHairFragmentsMergesCollinearAndRefusesBlockedGap() {
        let w = 120, h = 80
        var mA = BitMask(width: 24, height: 3)
        var mB = BitMask(width: 24, height: 3)
        for y in 0..<3 {
            for x in 0..<24 {
                mA.set(x, y, true)
                mB.set(x, y, true)
            }
        }
        let candA = DefectCandidate(
            type: .hairOrLint,
            confidence: 0.85,
            tier: .confirmed,
            bounds: PixelRect(x: 10, y: 38, width: 24, height: 3),
            area: mA.setPixelCount,
            aspectRatio: 8.0,
            meanContrastSigma: 5.0,
            recommendedAlgorithm: .patchTexture,
            localMask: mA
        )
        let candB = DefectCandidate(
            type: .hairOrLint,
            confidence: 0.82,
            tier: .confirmed,
            bounds: PixelRect(x: 42, y: 38, width: 24, height: 3),
            area: mB.setPixelCount,
            aspectRatio: 8.0,
            meanContrastSigma: 4.8,
            recommendedAlgorithm: .patchTexture,
            localMask: mB
        )

        let unblocked = HairMaskRefiner.bridgeHairFragments(
            [candA, candB],
            maxGapPx: 14.0,
            maxAngleDiffDeg: 25.0,
            imageWidth: w,
            imageHeight: h
        )
        XCTAssertEqual(unblocked.count, 1, "Collinear fragments separated by 8 px gap should merge into 1 candidate")
        XCTAssertGreaterThan(unblocked[0].area, candA.area + candB.area)

        var edgeShield = [Float](repeating: 0.0, count: w * h)
        for y in 0..<h {
            for x in 36...39 {
                edgeShield[y * w + x] = 0.85
            }
        }
        let blocked = HairMaskRefiner.bridgeHairFragments(
            [candA, candB],
            maxGapPx: 14.0,
            maxAngleDiffDeg: 25.0,
            imageWidth: w,
            imageHeight: h,
            edgeShield: edgeShield
        )
        XCTAssertEqual(blocked.count, 2, "Fragments separated by strong edgeShield must NOT be bridged")
    }

    // MARK: - 5. RibbonHairInpainter Quality & Zero Outside-Mask Diffs

    func testRibbonHairInpainterRestoresCurvedHairWithShadowCleanly() throws {
        let w = 128, h = 128
        let count = w * h
        var cleanR = [Float](repeating: 0.48, count: count)
        var cleanG = [Float](repeating: 0.47, count: count)
        var cleanB = [Float](repeating: 0.46, count: count)
        for y in 0..<h {
            for x in 0..<w {
                let ramp = 0.08 * Float(x) / Float(w)
                let idx = y * w + x
                cleanR[idx] += ramp
                cleanG[idx] += ramp
                cleanB[idx] += ramp
            }
        }
        var dirtyR = cleanR, dirtyG = cleanG, dirtyB = cleanB
        var hairMask = [Bool](repeating: false, count: count)
        var shadowAndHairMask = [Bool](repeating: false, count: count)

        for x in 20..<108 {
            let cy = 64.0 + 10.0 * sin(Float(x - 20) * 0.05)
            for dy in -1...1 {
                let iy = Int(round(cy)) + dy
                let idx = iy * w + x
                dirtyR[idx] = 0.90; dirtyG[idx] = 0.89; dirtyB[idx] = 0.87
                if dy == 0 { hairMask[idx] = true }
                shadowAndHairMask[idx] = true
            }
            for sdy in 2...4 {
                let sy = Int(round(cy)) + sdy
                let idx = sy * w + x
                dirtyR[idx] *= 0.65; dirtyG[idx] *= 0.65; dirtyB[idx] *= 0.65
                shadowAndHairMask[idx] = true
            }
        }

        let rect = PixelRect(x: 0, y: 0, width: w, height: h)
        let dirtyROI = PlanarFloatROI(rect: rect, red: dirtyR, green: dirtyG, blue: dirtyB)
        let refined = HairMaskRefiner.refineHairMask(roi: dirtyROI, targetMask: hairMask)
        let restoredROI = RibbonHairInpainter.inpaint(roi: dirtyROI, mask: refined.coreBoolMask, profile: .mattePlastic)

        // Verify strict bit-identity outside refined mask
        var outsideDiffs = 0
        for i in 0..<count where !refined.coreBoolMask[i] {
            if restoredROI.red[i] != dirtyROI.red[i] ||
               restoredROI.green[i] != dirtyROI.green[i] ||
               restoredROI.blue[i] != dirtyROI.blue[i] {
                outsideDiffs += 1
            }
        }
        XCTAssertEqual(outsideDiffs, 0, "Pixels outside mask must stay 100% untouched")

        // Verify PSNR over the full hair+shadow defect footprint
        var mse = 0.0
        var n = 0
        for i in 0..<count where shadowAndHairMask[i] {
            let dr = Double(restoredROI.red[i] - cleanR[i])
            let dg = Double(restoredROI.green[i] - cleanG[i])
            let db = Double(restoredROI.blue[i] - cleanB[i])
            mse += (dr * dr + dg * dg + db * db) / 3.0
            n += 1
        }
        mse /= Double(max(1, n))
        let psnr = 10.0 * log10(1.0 / max(1e-12, mse))
        XCTAssertGreaterThanOrEqual(psnr, 35.0, "RibbonHairInpainter + HairMaskRefiner PSNR over hair+shadow too low: \(psnr)")
    }

    // MARK: - 6. Full-Auto Untouched 16-bit Batch Processing

    func testFullAutoMaskFreeBatchProcesses16BitNonDestructively() async throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dustgone_v080_batch_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let inURL = tmpDir.appendingPathComponent("plate_16bit.tiff")
        let outURL = tmpDir.appendingPathComponent("out/plate_16bit_cleaned.tiff")
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)

        let w = 160, h = 160
        var pixels = [UInt16](repeating: 30_000, count: w * h * 3)
        // Paint two crisp bright dust specks inside the image
        for (sx, sy) in [(55, 60), (105, 95)] {
            for dy in -2...2 {
                for dx in -2...2 where dx * dx + dy * dy <= 5 {
                    let base = ((sy + dy) * w + (sx + dx)) * 3
                    pixels[base] = 58_000; pixels[base + 1] = 58_000; pixels[base + 2] = 58_000
                }
            }
        }
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        let srcBuf = ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: pixels, colorSpace: srgb)
        try PrecisionImageIO.save(srcBuf, to: inURL, format: .tiffLZW, sourceURL: nil, bitDepth: 16)

        var batchSettings = MaterialProfile.autoMaterial.defaultSettings
        batchSettings.autoIsolateOnOpen = false
        batchSettings.autoIsolateSubject = false
        batchSettings.autoDetectMaterialZones = false
        batchSettings.useZoneMasking = false
        batchSettings.detectorBackend = .classicalPhysics

        let spec = BatchItemSpec(inputURL: inURL, outputURL: outURL, format: .tiffLZW, bitDepth: 16)
        let manager = BatchQueueManager()
        let summary = await manager.processBatch(
            items: [spec],
            profile: .autoMaterial,
            mode: .automatic,
            settings: batchSettings,
            restorationOptions: RestorationOptions(allowML: false),
            requestedMaxConcurrency: 1
        )

        XCTAssertEqual(summary.completedCount, 1)
        XCTAssertEqual(summary.failedCount, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outURL.path))

        let reloaded = try PrecisionImageIO.load(url: outURL)
        XCTAssertEqual(reloaded.sourceBitDepth, 16)
        XCTAssertEqual(reloaded.width, w)
        XCTAssertEqual(reloaded.height, h)
        // Verify source pixels are untouched and at least one dust speck was cleaned
        let reloadedSrc = try PrecisionImageIO.load(url: inURL)
        XCTAssertEqual(reloadedSrc.pixels, pixels)
        XCTAssertLessThan(reloaded.pixels[(60 * w + 55) * 3], 50_000)
    }
}
