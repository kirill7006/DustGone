import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class V030ZoneAndANETests: XCTestCase {

    // MARK: - Helpers

    private func makeBuffer16(
        width: Int,
        height: Int,
        colorSpace: CGColorSpace = ColorSpaceManager.sRGB,
        generator: (_ x: Int, _ y: Int) -> (Float, Float, Float)
    ) -> ImageBuffer16 {
        var pixels = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let (r, g, b) = generator(x, y)
                let idx = (row + x) * 3
                pixels[idx] = UInt16(min(max(r, 0), 1) * 65535.0 + 0.5)
                pixels[idx + 1] = UInt16(min(max(g, 0), 1) * 65535.0 + 0.5)
                pixels[idx + 2] = UInt16(min(max(b, 0), 1) * 65535.0 + 0.5)
            }
        }
        return ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: colorSpace
        )
    }

    private func makeROI(
        width: Int,
        height: Int,
        generator: (_ x: Int, _ y: Int) -> (Float, Float, Float)
    ) -> PlanarFloatROI {
        let count = width * height
        var r = [Float](repeating: 0, count: count)
        var g = [Float](repeating: 0, count: count)
        var b = [Float](repeating: 0, count: count)
        for y in 0..<height {
            for x in 0..<width {
                let idx = y * width + x
                let rgb = generator(x, y)
                r[idx] = rgb.0
                g[idx] = rgb.1
                b[idx] = rgb.2
            }
        }
        return PlanarFloatROI(
            rect: PixelRect(x: 0, y: 0, width: width, height: height),
            red: r,
            green: g,
            blue: b
        )
    }

    private func psnrInsideMask(restored: PlanarFloatROI, groundTruth: PlanarFloatROI, mask: [Bool]) -> Double {
        var sqErr = 0.0
        var n = 0
        for i in 0..<mask.count where mask[i] {
            let dr = Double(restored.red[i] - groundTruth.red[i])
            let dg = Double(restored.green[i] - groundTruth.green[i])
            let db = Double(restored.blue[i] - groundTruth.blue[i])
            sqErr += dr * dr + dg * dg + db * db
            n += 3
        }
        guard n > 0 else { return 120.0 }
        let mse = sqErr / Double(n)
        return mse > 0 ? 10.0 * log10(1.0 / mse) : 120.0
    }

    private func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    // MARK: - 1. SubjectIsolator (Apple Vision ANE)

    func testSubjectIsolatorReturnsValidSubjectAutoZone() async throws {
        // Test on real macro photo with distinct foreground subject if present, else synthetic gadget-on-wood scene
        let sampleURL = repoRootURL().appendingPathComponent("testdata/real_samples/anodized_carabiners.jpg")
        let buffer: ImageBuffer16
        if FileManager.default.fileExists(atPath: sampleURL.path) {
            buffer = try PrecisionImageIO.load(url: sampleURL)
        } else {
            buffer = makeBuffer16(width: 512, height: 512) { x, y in
                let inObj = x >= 110 && x < 402 && y >= 90 && y < 422
                if inObj {
                    let shade = 0.22 + 0.06 * sinf(Float(y) * 0.45)
                    return (shade, shade, shade * 1.03)
                }
                let wood = 0.58 + 0.06 * sinf(Float(y) * 0.2 + sinf(Float(x) * 0.03) * 2.0)
                return (wood, wood * 0.68, wood * 0.34)
            }
        }

        let zone = try SubjectIsolator.isolateSubject(in: buffer)
        XCTAssertNotNil(zone, "SubjectIsolator should isolate primary foreground object")
        guard let subject = zone else { return }
        XCTAssertEqual(subject.kind, .subjectAuto)
        XCTAssertTrue(subject.enabled)
        XCTAssertFalse(subject.inverted)
        XCTAssertFalse(subject.rect.isEmpty)
        let activePx = subject.activePixelCount(imageSize: PixelSize(width: buffer.width, height: buffer.height))
        XCTAssertGreaterThan(activePx, (buffer.width * buffer.height) / 50)

        // Verify RetouchSession integration + Undo/Redo for zone creation
        let session = RetouchSession(buffer: buffer, profile: .fdmPrint)
        let added = try await session.selectSubjectAuto()
        XCTAssertNotNil(added)
        let snap1 = await session.snapshot()
        XCTAssertEqual(snap1.zoneCount, 1)
        XCTAssertTrue(snap1.canUndo)

        let undone = await session.undo()
        XCTAssertTrue(undone)
        let snap2 = await session.snapshot()
        XCTAssertEqual(snap2.zoneCount, 0)

        let redone = await session.redo()
        XCTAssertTrue(redone)
        let snap3 = await session.snapshot()
        XCTAssertEqual(snap3.zoneCount, 1)
    }

    // MARK: - 2. AutoBrushSelector Edge Snapping & Protect Enforcement

    func testAutoBrushStaysInsideObjectBoundaryAndProtectBlocksRetouching() async throws {
        let w = 320, h = 320
        // Left half: warm wood table (x < 160); Right half: dark matte plastic object (x >= 160)
        // Plus two bright dust specks on the object: one at (220, 120), one at (220, 220)
        let buf = makeBuffer16(width: w, height: h) { x, y in
            if x < 160 {
                let grain = 0.05 * sinf(Float(y) * 0.35 + Float(x) * 0.04)
                return (0.68 + grain, 0.43 + grain * 0.7, 0.19 + grain * 0.4)
            } else {
                let dx1 = Float(x - 220), dy1 = Float(y - 120)
                let dx2 = Float(x - 220), dy2 = Float(y - 220)
                if hypot(dx1, dy1) <= 3.0 || hypot(dx2, dy2) <= 3.0 {
                    return (0.85, 0.85, 0.85)
                }
                return (0.20, 0.21, 0.23)
            }
        }

        // Auto-brush stroke inside the dark plastic object near the high-contrast wood edge
        let autoZone = try AutoBrushSelector.applyStroke(
            in: buf,
            points: [
                MaskPoint(x: 205, y: 120),
                MaskPoint(x: 225, y: 160),
                MaskPoint(x: 215, y: 220)
            ],
            brushRadius: 26.0,
            kind: .autoBrush,
            edgeSensitivity: 0.75,
            colorTolerance: 0.14
        )
        XCTAssertNotNil(autoZone)
        guard let az = autoZone else { return }
        XCTAssertEqual(az.kind, .autoBrush)

        var insideObjectCount = 0
        var leakedWoodCount = 0
        for y in 0..<h {
            for x in 0..<w where az.contains(x: x, y: y) {
                if x >= 160 {
                    insideObjectCount += 1
                } else if x < 156 {
                    leakedWoodCount += 1
                }
            }
        }
        XCTAssertGreaterThan(insideObjectCount, 800, "AutoBrush should cover target plastic region")
        XCTAssertEqual(leakedWoodCount, 0, "AutoBrush must not leak across high-contrast wood/object edge")

        // Now test .protect stroke blocking retouching on the speck at (220, 220)
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.detectorBackend = .classicalPhysics
        settings.useZoneMasking = true

        let session = RetouchSession(buffer: buf, profile: .mattePlastic, settings: settings, zones: [az])
        let protectZone = try await session.applyAutoBrushStroke(
            points: [MaskPoint(x: 220, y: 220)],
            brushRadius: 16.0,
            kind: .protect,
            edgeSensitivity: 0.5,
            colorTolerance: 0.25
        )
        XCTAssertNotNil(protectZone)
        XCTAssertEqual(protectZone?.kind, .protect)

        let det = try await session.detect(includeProtectionMaps: false)
        let candidates = await session.candidates
        XCTAssertFalse(candidates.isEmpty, "Unprotected speck at (220, 120) should be detected")

        let rest = try await session.restore()
        let working = await session.workingBuffer
        let orig = await session.originalBuffer

        // Strictly 0 pixel diffs inside .protect zone and outside changedMask / outside inclusion zone
        for y in 0..<h {
            for x in 0..<w {
                let idx = (y * w + x) * 3
                let changed = working.pixels[idx] != orig.pixels[idx]
                    || working.pixels[idx + 1] != orig.pixels[idx + 1]
                    || working.pixels[idx + 2] != orig.pixels[idx + 2]
                if protectZone?.contains(x: x, y: y) == true {
                    XCTAssertFalse(changed, "Protected pixel (\(x),\(y)) must never be modified")
                }
                if !az.contains(x: x, y: y) {
                    XCTAssertFalse(changed, "Pixel outside AutoBrush inclusion zone (\(x),\(y)) must never be modified")
                }
                if !rest.changedMask[x, y] {
                    XCTAssertFalse(changed, "Pixel outside changedMask must remain bit-for-bit identical")
                }
            }
        }
        _ = det
    }

    // MARK: - 3. MaterialZoneClassifier (FDM + Plastic + Glass + LCD Digit Protect)

    func testMaterialZoneClassifierDetectsFDMPlasticGlassAndLCDDigitProtect() throws {
        let w = 512, h = 512
        let subjectRect = PixelRect(x: 64, y: 64, width: 384, height: 384)
        var subjectMask = BitMask(width: subjectRect.width, height: subjectRect.height)
        for ly in 0..<subjectRect.height {
            for lx in 0..<subjectRect.width {
                subjectMask.set(lx, ly, true)
            }
        }
        let subjectZone = RetouchZone(
            rect: subjectRect,
            mask: subjectMask,
            kind: .subjectAuto,
            name: "Subject"
        )

        // Digit bars inside dark LCD (y in 320..<430, x in 120..<392)
        func isDigitPixel(_ x: Int, _ y: Int) -> Bool {
            let inBar1 = (x >= 165 && x <= 174 && y >= 348 && y <= 402)
            let inBar2 = (x >= 165 && x <= 205 && y >= 348 && y <= 357)
            let inBar3 = (x >= 235 && x <= 275 && y >= 372 && y <= 381)
            let inBar4 = (x >= 295 && x <= 304 && y >= 348 && y <= 402)
            return inBar1 || inBar2 || inBar3 || inBar4
        }

        let buf = makeBuffer16(width: w, height: h) { x, y in
            if !subjectRect.contains(x: x, y: y) {
                let wood = 0.60 + 0.06 * sinf(Float(y) * 0.25)
                return (wood, wood * 0.65, wood * 0.30)
            }
            if y < 210 {
                // Periodic FDM horizontal ridges
                let ridge = 0.45 + 0.045 * sinf(Float(y) * 1.15)
                return (ridge, ridge, ridge)
            } else if y < 310 {
                // Smooth molded plastic bezel
                let v: Float = 0.50 + 0.01 * Float(x - 64) / 384.0
                return (v, v, v)
            } else if x >= 110 && x < 402 && y >= 315 && y < 435 {
                // Dark glass / LCD with bright high-contrast digit strokes
                if isDigitPixel(x, y) {
                    return (0.86, 0.88, 0.84)
                }
                return (0.14, 0.15, 0.16)
            } else {
                // Lower plastic bezel
                return (0.48, 0.48, 0.48)
            }
        }

        let zones = try MaterialZoneClassifier.classifyZones(in: buf, subjectZone: subjectZone)
        let kinds = Set(zones.map(\.kind))
        XCTAssertTrue(kinds.contains(.materialFDM), "Expected .materialFDM zone; got \(kinds)")
        XCTAssertTrue(kinds.contains(.materialPlastic), "Expected .materialPlastic zone; got \(kinds)")
        XCTAssertTrue(kinds.contains(.materialGlass), "Expected .materialGlass zone; got \(kinds)")
        XCTAssertTrue(zones.contains { $0.kind == .protect && $0.name == "Display Digits Protect" },
                      "Expected LCD digit protect zone")

        if let digitProtect = zones.first(where: { $0.kind == .protect }) {
            XCTAssertTrue(digitProtect.contains(x: 170, y: 375), "LCD digit stroke should be covered by protect mask")
            XCTAssertTrue(digitProtect.contains(x: 300, y: 375), "Second LCD digit stroke should be covered by protect mask")
        }

        // Also verify Round 2 passive olive-gray reflective LCD (luma ~ 0.36) + dark digits (luma ~ 0.09)
        let passiveLCDBuf = makeBuffer16(width: w, height: h) { x, y in
            if !subjectRect.contains(x: x, y: y) {
                let wood = 0.60 + 0.06 * sinf(Float(y) * 0.25)
                return (wood, wood * 0.65, wood * 0.30)
            }
            if y < 220 {
                let ridge = 0.25 + 0.035 * sinf(Float(y) * 1.1)
                return (ridge, ridge, ridge)
            } else if x >= 110 && x < 402 && y >= 270 && y < 425 {
                if isDigitPixel(x, y) || (x >= 180 && x <= 189 && y >= 295 && y <= 338) || (x >= 250 && x <= 290 && y >= 300 && y <= 309) {
                    return (0.09, 0.09, 0.09)
                }
                return (0.35, 0.36, 0.33)
            } else {
                return (0.20, 0.20, 0.21)
            }
        }
        let passiveZones = try MaterialZoneClassifier.classifyZones(in: passiveLCDBuf, subjectZone: subjectZone)
        XCTAssertTrue(passiveZones.contains { $0.kind == .materialGlass }, "Passive reflective LCD should be detected as .materialGlass")
        if let pDigit = passiveZones.first(where: { $0.kind == .protect && $0.name == "Display Digits Protect" }) {
            XCTAssertTrue(pDigit.contains(x: 170, y: 375), "Dark passive LCD digit should be protected")
        } else {
            XCTFail("Expected Display Digits Protect on passive reflective LCD")
        }

        // Verify ZoneMaskCombiner clips oversized .materialFDM strictly to enabled .subjectAuto
        let oversizedRect = PixelRect(x: 16, y: 16, width: 480, height: 480)
        var oversizedMask = BitMask(width: oversizedRect.width, height: oversizedRect.height)
        for ly in 0..<oversizedRect.height {
            for lx in 0..<oversizedRect.width { oversizedMask.set(lx, ly, true) }
        }
        let oversizedFDM = RetouchZone(rect: oversizedRect, mask: oversizedMask, kind: .materialFDM, name: "Oversized FDM")
        let clippedAllowed = ZoneMaskCombiner.isPixelAllowed(
            x: 24, y: 24, zones: [subjectZone, oversizedFDM], useZoneMasking: true
        )
        XCTAssertFalse(clippedAllowed, "ZoneMaskCombiner must clip .materialFDM strictly inside enabled .subjectAuto")
    }

    // MARK: - 4. ANEDiagnostics (DustSegANE >= 90% ANE via MLComputePlan)

    func testDustSegANEMLComputePlanUsesNeuralEngineAtLeast90Percent() async throws {
        guard let modelURL = DustSegANEDetector.resolveModelURL() else {
            throw XCTSkip("DustSegANE.mlmodelc not installed; run ./scripts/download_models.sh to enable ANE model tests")
        }
        let report = try await ANEDiagnostics.inspect(modelURL: modelURL, computeUnits: .all)
        XCTAssertTrue(report.isANEActive, "Expected ANE to be active for \(modelURL.lastPathComponent)")
        XCTAssertGreaterThan(report.totalOps, 0)
        let computeOps = report.anePreferredOps + report.gpuPreferredOps + report.cpuPreferredOps
        let computeANEFraction = computeOps > 0 ? Float(report.anePreferredOps) / Float(computeOps) : 0
        print("[ANEDiagnostics] \(report.summaryDescription), computeOpsANE=\(String(format: "%.1f%%", computeANEFraction * 100))")
        XCTAssertGreaterThanOrEqual(
            computeANEFraction,
            0.90,
            "DustSegANE compute ops on ANE must be >= 90% (got \(computeANEFraction * 100)%)"
        )
    }

    // MARK: - 5. SAM2ZoneSegmenter (SAM 2.1 Tiny Inference & Clean Unload)

    func testSAM2ZoneSegmenterSegmentsCenterObjectAndUnloadsCleanly() async throws {
        try XCTSkipUnless(SAM2ZoneSegmenter.isAvailable(), "SAM2_1Tiny models not installed")

        let w = 512, h = 512
        let buf = makeBuffer16(width: w, height: h) { x, y in
            let dx = Float(x - 256)
            let dy = Float(y - 256)
            if hypot(dx, dy) <= 115.0 {
                return (0.20, 0.22, 0.26)
            }
            let bg = 0.72 + 0.04 * sinf(Float(x) * 0.05)
            return (bg, bg * 0.85, bg * 0.65)
        }

        let zone = try await SAM2ZoneSegmenter.shared.segment(
            in: buf,
            points: [SAM2PromptPoint(x: 256, y: 256, isForeground: true)],
            cacheToken: "sam2-unit-test"
        )
        XCTAssertNotNil(zone, "SAM2ZoneSegmenter should segment center circular object")
        if let z = zone {
            XCTAssertFalse(z.rect.isEmpty)
            XCTAssertFalse(z.mask.isEmpty)
            XCTAssertTrue(z.contains(x: 256, y: 256), "Segmented SAM 2 mask should contain the foreground prompt point")
            XCTAssertFalse(z.contains(x: 20, y: 20), "Segmented SAM 2 mask should exclude far background corner")
        }
        await SAM2ZoneSegmenter.shared.unloadModels()
    }

    // MARK: - 6. SpecializedDetectors + DirectionalLayerInpainter

    func testSpecializedDetectorsAndDirectionalLayerInpainterRecallAndZeroProtectDiffs() async throws {
        // 6a. DirectionalLayerInpainter on angled 6.5-deg FDM ridges
        let rw = 72, rh = 72
        let angleDeg: Float = 6.5
        let rad = angleDeg * .pi / 180.0
        let cleanROI = makeROI(width: rw, height: rh) { x, y in
            let vCoord = -Float(x) * sinf(rad) + Float(y) * cosf(rad)
            let ridge = 0.30 + 0.035 * sinf(vCoord * 0.95)
            return (ridge, ridge, ridge * 0.98)
        }
        var hairMask = [Bool](repeating: false, count: rw * rh)
        var dirtyR = cleanROI.red
        var dirtyG = cleanROI.green
        var dirtyB = cleanROI.blue
        for y in 20...52 {
            let cx = 36.0 + Float(y - 36) * 0.25
            for x in max(0, Int(cx - 2))...min(rw - 1, Int(cx + 2)) where abs(Float(x) - cx) <= 1.2 {
                let idx = y * rw + x
                hairMask[idx] = true
                dirtyR[idx] = 0.88
                dirtyG[idx] = 0.88
                dirtyB[idx] = 0.88
            }
        }
        let dirtyROI = PlanarFloatROI(rect: cleanROI.rect, red: dirtyR, green: dirtyG, blue: dirtyB)
        let inpainted = DirectionalLayerInpainter.inpaint(roi: dirtyROI, mask: hairMask, layerAngleDeg: angleDeg)
        let harmonicOut = HarmonicInpainter.inpaint(roi: dirtyROI, mask: hairMask)
        for i in 0..<(rw * rh) where !hairMask[i] {
            XCTAssertEqual(inpainted.red[i], dirtyROI.red[i], "Outside mask must be bit-identical")
        }
        let psnr = psnrInsideMask(restored: inpainted, groundTruth: cleanROI, mask: hairMask)
        let harmPSNR = psnrInsideMask(restored: harmonicOut, groundTruth: cleanROI, mask: hairMask)
        XCTAssertGreaterThanOrEqual(psnr, 25.0, "DirectionalLayerInpainter PSNR on angled FDM ridges too low: \(psnr)")
        XCTAssertGreaterThan(psnr, harmPSNR + 1.0, "DirectionalLayerInpainter (\(psnr) dB) should outperform isotropic Harmonic (\(harmPSNR) dB) on angled FDM ridges")

        // 6b. SpecializedDetectors: FDM bright speck + Plastic faint hair + Glass/LCD digit guard
        let w = 256, h = 256
        var fdmLuma = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let vCoord = -Float(x) * sinf(rad) + Float(y) * cosf(rad)
                fdmLuma[y * w + x] = 0.24 + 0.03 * sinf(vCoord * 0.9)
            }
        }
        // Paint bright speck on FDM surface at (128, 128)
        for y in 126...130 {
            for x in 126...130 where hypot(Float(x - 128), Float(y - 128)) <= 2.4 {
                fdmLuma[y * w + x] += 0.45
            }
        }
        let fdmOut = SpecializedDetectors.detectFDM1DRows(
            luma: fdmLuma,
            width: w,
            height: h,
            config: .darkFDM(sensitivity: 0.70)
        )
        XCTAssertTrue(fdmOut.brightDustMask[128, 128], "FDM 1D detector should recall bright dust on angled FDM ridges")
        XCTAssertLessThan(fdmOut.brightDustMask.setPixelCount, 120, "FDM 1D detector must not false-positive on clean FDM ridges")

        // Plastic smooth surface with faint curved hair (delta ~ 0.05) + bright speck
        var plasticLuma = [Float](repeating: 0.48, count: w * h)
        for s in 0...100 {
            let t = Float(s) / 100.0
            let fx = 70.0 + t * 90.0
            let fy = 90.0 + 18.0 * sinf(t * .pi)
            for y in Int(fy - 2)...Int(fy + 2) {
                for x in Int(fx - 2)...Int(fx + 2) where hypot(Float(x) - fx, Float(y) - fy) <= 1.2 {
                    plasticLuma[y * w + x] = 0.56
                }
            }
        }
        let plasticOut = SpecializedDetectors.detectSmoothPlastic(
            luma: plasticLuma,
            width: w,
            height: h,
            config: .tuned(sensitivity: 0.65, hairSensitivity: 0.75)
        )
        XCTAssertGreaterThan(plasticOut.hairMask.setPixelCount, 15, "Smooth plastic detector should capture faint curved hair")

        // Glass/LCD with dark digit strokes + bright speck
        var glassLuma = [Float](repeating: 0.45, count: w * h)
        for y in 70...140 {
            for x in 80...90 { glassLuma[y * w + x] = 0.08 } // dark digit stroke
        }
        for y in 180...184 {
            for x in 180...184 where hypot(Float(x - 182), Float(y - 182)) <= 2.0 {
                glassLuma[y * w + x] = 0.85
            }
        }
        let glassOut = SpecializedDetectors.detectGlassDisplay(luma: glassLuma, width: w, height: h)
        XCTAssertTrue(glassOut.brightDustMask[182, 182], "Glass detector should recall bright speck away from digits")
        for y in 66...144 {
            for x in 76...94 {
                XCTAssertFalse(glassOut.brightDustMask[x, y], "Glass detector must produce 0 FPs on/near dark LCD digits")
            }
        }
    }

    // MARK: - 7. All Three DetectorBackends Wired Through RetouchSession

    func testAllThreeDetectorBackendsRespectZonesAndProduceZeroOutsideDiffs() async throws {
        let w = 512, h = 512
        let subjectRect = PixelRect(x: 80, y: 80, width: 352, height: 352)
        var subjMask = BitMask(width: subjectRect.width, height: subjectRect.height)
        for ly in 0..<subjectRect.height {
            for lx in 0..<subjectRect.width {
                subjMask.set(lx, ly, true)
            }
        }
        let subjectZone = RetouchZone(rect: subjectRect, mask: subjMask, kind: .subjectAuto, name: "Subject")

        // Protect zone covering top-left of subject where a "protected marker" sits
        let protRect = PixelRect(x: 100, y: 100, width: 80, height: 80)
        var protMask = BitMask(width: protRect.width, height: protRect.height)
        for ly in 0..<protRect.height {
            for lx in 0..<protRect.width {
                protMask.set(lx, ly, true)
            }
        }
        let protectZone = RetouchZone(rect: protRect, mask: protMask, kind: .protect, name: "Protect")

        let buf = makeBuffer16(width: w, height: h) { x, y in
            if !subjectRect.contains(x: x, y: y) {
                // Wood background with strong grain and synthetic dust-like knot (must be 100% ignored!)
                let grain = 0.07 * sinf(Float(y) * 0.4 + Float(x) * 0.05)
                if hypot(Float(x - 40), Float(y - 40)) <= 3.0 {
                    return (0.90, 0.85, 0.75)
                }
                return (0.62 + grain, 0.40 + grain * 0.7, 0.18 + grain * 0.4)
            }
            // Protected high-contrast speck inside protectZone (must be 0 FP!)
            if hypot(Float(x - 140), Float(y - 140)) <= 3.0 {
                return (0.90, 0.90, 0.90)
            }
            // Valid target speck inside unprotected subject at (300, 300)
            if hypot(Float(x - 300), Float(y - 300)) <= 3.0 {
                return (0.88, 0.88, 0.88)
            }
            return (0.28, 0.29, 0.31)
        }

        let backends: [DetectorBackend] = [.classicalPhysics, .denseANE, .hybrid]
        for backend in backends {
            var settings = MaterialProfile.mattePlastic.defaultSettings
            settings.detectorBackend = backend
            settings.useZoneMasking = true

            let session = RetouchSession(
                buffer: buf,
                profile: .mattePlastic,
                settings: settings,
                zones: [subjectZone, protectZone]
            )
            let det = try await session.detect(includeProtectionMaps: false)
            XCTAssertEqual(det.diagnostics?.requestedBackend, backend)
            if DustSegANEDetector.isModelAvailable() {
                XCTAssertEqual(det.diagnostics?.effectiveBackend, backend, "Expected \(backend.rawValue) to be active")
            }

            // Ensure no candidate touches wood background or protectZone
            for c in await session.candidates {
                for ly in 0..<c.localMask.height {
                    for lx in 0..<c.localMask.width where c.localMask[lx, ly] {
                        let gx = c.bounds.x + lx
                        let gy = c.bounds.y + ly
                        XCTAssertTrue(subjectZone.contains(x: gx, y: gy), "[\(backend.rawValue)] Candidate leaked into wood background at (\(gx),\(gy))")
                        XCTAssertFalse(protectZone.contains(x: gx, y: gy), "[\(backend.rawValue)] Candidate leaked into protect zone at (\(gx),\(gy))")
                    }
                }
            }

            let rest = try await session.restore()
            let working = await session.workingBuffer
            let orig = await session.originalBuffer
            for y in 0..<h {
                for x in 0..<w {
                    let idx = (y * w + x) * 3
                    let diff = working.pixels[idx] != orig.pixels[idx]
                        || working.pixels[idx + 1] != orig.pixels[idx + 1]
                        || working.pixels[idx + 2] != orig.pixels[idx + 2]
                    if !rest.changedMask[x, y] {
                        XCTAssertFalse(diff, "[\(backend.rawValue)] Non-zero diff outside changedMask")
                    }
                    if !subjectZone.contains(x: x, y: y) || protectZone.contains(x: x, y: y) {
                        XCTAssertFalse(diff, "[\(backend.rawValue)] Modified pixel outside allowed zones")
                    }
                }
            }
        }
    }
}
