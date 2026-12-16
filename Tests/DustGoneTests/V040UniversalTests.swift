import CoreGraphics
import CoreML
import Foundation
import XCTest
@testable import DustGoneCore

final class V040UniversalTests: XCTestCase {

    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DustGoneV040Tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir, FileManager.default.fileExists(atPath: tempDir.path) {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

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

    private func paintGaussianDisk(
        into buffer: inout ImageBuffer16,
        mask: inout BitMask,
        cx: Float,
        cy: Float,
        sigma: Float,
        deltaRGB: (Float, Float, Float),
        maskSigmaMult: Float = 1.5
    ) -> PixelRect {
        let rad = Int(ceil(sigma * 3.2))
        let minX = max(0, Int(floor(cx)) - rad)
        let maxX = min(buffer.width - 1, Int(ceil(cx)) + rad)
        let minY = max(0, Int(floor(cy)) - rad)
        let maxY = min(buffer.height - 1, Int(ceil(cy)) + rad)
        let inv2S2 = 1.0 / (2.0 * sigma * sigma)

        var px = buffer.pixels
        var rMinX = buffer.width, rMaxX = -1, rMinY = buffer.height, rMaxY = -1
        for y in minY...maxY {
            for x in minX...maxX {
                let d2 = (Float(x) - cx) * (Float(x) - cx) + (Float(y) - cy) * (Float(y) - cy)
                let w = exp(-d2 * inv2S2)
                guard w > 0.01 else { continue }
                let idx = (y * buffer.width + x) * 3
                let r = min(max(Float(px[idx]) / 65535.0 + deltaRGB.0 * w, 0), 1)
                let g = min(max(Float(px[idx + 1]) / 65535.0 + deltaRGB.1 * w, 0), 1)
                let b = min(max(Float(px[idx + 2]) / 65535.0 + deltaRGB.2 * w, 0), 1)
                px[idx] = UInt16(r * 65535.0 + 0.5)
                px[idx + 1] = UInt16(g * 65535.0 + 0.5)
                px[idx + 2] = UInt16(b * 65535.0 + 0.5)
                if sqrt(d2) <= sigma * maskSigmaMult {
                    mask.set(x, y, true)
                    if x < rMinX { rMinX = x }
                    if x > rMaxX { rMaxX = x }
                    if y < rMinY { rMinY = y }
                    if y > rMaxY { rMaxY = y }
                }
            }
        }
        buffer = ImageBuffer16(
            width: buffer.width,
            height: buffer.height,
            sourceBitDepth: buffer.sourceBitDepth,
            pixels: px,
            colorSpace: buffer.colorSpace
        )
        return PixelRect(x: rMinX, y: rMinY, width: max(1, rMaxX - rMinX + 1), height: max(1, rMaxY - rMinY + 1))
    }

    private func assertZeroOutsideMaskDiffs(
        working: ImageBuffer16,
        original: ImageBuffer16,
        changedMask: BitMask,
        context: String
    ) {
        XCTAssertEqual(working.width, original.width)
        XCTAssertEqual(working.height, original.height)
        var outsideDiffs = 0
        let w = working.width
        let h = working.height
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where !changedMask[x, y] {
                let idx = (row + x) * 3
                if working.pixels[idx] != original.pixels[idx]
                    || working.pixels[idx + 1] != original.pixels[idx + 1]
                    || working.pixels[idx + 2] != original.pixels[idx + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0, "\(context): expected strictly 0 pixel diffs outside changedMask")
    }

    private func psnr16ROI(restored: PlanarFloatROI, groundTruth: PlanarFloatROI, mask: [Bool]) -> Double {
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

    // MARK: - 1. Diagonal 35° & Vertical 90° Black FDM Bright-Dust Recall + 0 Ridge/Fillet FPs

    func testDiagonal35AndVertical90BlackFDMBrightDustRecallWithZeroRidgeAndFilletFPs() async throws {
        let angles: [Float] = [35.0, 90.0]
        let w = 256, h = 256

        for angleDeg in angles {
            let rad = angleDeg * Float.pi / 180.0
            let sinA = sinf(rad)
            let cosA = cosf(rad)

            // Clean dark black-FDM surface with periodic ridges + gentle concave fillet specular highlight band
            let cleanFDM = makeBuffer16(width: w, height: h) { x, y in
                let fx = Float(x)
                let fy = Float(y)
                let perpCoord = -fx * sinA + fy * cosA
                let ridge = 0.022 * sinf(2.0 * Float.pi * perpCoord / 7.5)
                // Broad concave fillet highlight along a curved diagonal/vertical trough (must have 0 FPs!)
                let filletDist = abs((fx - 128.0) * cosA + (fy - 128.0) * sinA + 36.0)
                let filletGleam = 0.085 * exp(-(filletDist * filletDist) / (2.0 * 9.0 * 9.0))
                let base = 0.095 + ridge + filletGleam
                return (base, base, base * 1.03)
            }

            // First assert 0 FPs on the clean ridged + concave-fillet dark FDM frame
            let cleanDet = try await DefectDetector.detect(in: cleanFDM, profile: .fdmDark)
            let cleanConfirmed = cleanDet.candidates.filter { $0.tier == .confirmed && $0.isEnabled }
            XCTAssertEqual(
                cleanConfirmed.count,
                0,
                "[\(angleDeg)° black FDM] Expected 0 ridge/concave-fillet FPs on clean surface, got \(cleanConfirmed.count)"
            )

            // Now plant 8 bright dust specks of varying sizes (2..3px) across the 35° / 90° black FDM ridges
            var dirtyFDM = cleanFDM
            var gtMask = BitMask(width: w, height: h)
            var gtObjects: [GroundTruthDefect] = []
            let centers: [(Float, Float, Float)] = [
                (48, 52, 2.0), (105, 68, 2.2), (175, 58, 2.4), (210, 100, 2.1),
                (55, 165, 2.3), (120, 175, 2.5), (185, 185, 2.0), (205, 215, 2.2)
            ]
            for (idx, c) in centers.enumerated() {
                let rect = paintGaussianDisk(
                    into: &dirtyFDM,
                    mask: &gtMask,
                    cx: c.0,
                    cy: c.1,
                    sigma: c.2 * 0.65,
                    deltaRGB: (0.42, 0.42, 0.43),
                    maskSigmaMult: 1.6
                )
                gtObjects.append(GroundTruthDefect(id: idx + 1, type: .brightDust, bounds: rect, area: rect.area))
            }

            let session = RetouchSession(buffer: dirtyFDM, profile: .fdmDark)
            let det = try await session.detect(includeProtectionMaps: false)
            let report = QualityEvaluator.evaluateDetection(
                predictedCandidates: det.candidates,
                predictedMask: det.confirmedMask,
                groundTruthMask: gtMask,
                groundTruthObjects: gtObjects
            )

            XCTAssertGreaterThanOrEqual(
                report.dustRecall,
                0.85,
                "[\(angleDeg)° black FDM] Bright-dust recall must be >= 85% (got \(report.dustRecall))"
            )
            XCTAssertEqual(
                report.objectFP,
                0,
                "[\(angleDeg)° black FDM] Expected 0 ridge/concave-fillet FPs alongside dust, got \(report.objectFP)"
            )

            let rest = try await session.restore()
            let working = await session.workingBuffer
            let orig = await session.originalBuffer
            assertZeroOutsideMaskDiffs(
                working: working,
                original: orig,
                changedMask: rest.changedMask,
                context: "Black FDM \(angleDeg)°"
            )
        }
    }

    // MARK: - 2. Brushed Metal Streak Invariance + Dust Recall

    func testBrushedMetalStreakInvarianceAndDustRecall() async throws {
        let w = 256, h = 256
        // Fine horizontal anisotropic brushed metal streaks + broad metallic sheen gradient
        let cleanMetal = makeBuffer16(width: w, height: h) { x, y in
            let fx = Float(x), fy = Float(y)
            let sheen = 0.42 + 0.14 * sinf(fx / Float(w) * Float.pi)
            // Fine anisotropic streak texture along X (period ~ 2.6..4px along Y, slow drift along X)
            let streak1 = 0.022 * sinf(fy * 1.85 + 0.04 * fx)
            let streak2 = 0.015 * sinf(fy * 3.10 - 0.03 * fx + 1.1)
            let v = sheen + streak1 + streak2
            return (v, v * 1.005, v * 1.015)
        }

        let cleanDet = try await DefectDetector.detect(in: cleanMetal, profile: .brushedMetal)
        XCTAssertEqual(
            cleanDet.confirmedMask.setPixelCount,
            0,
            "Clean brushed metal streaks must yield 0 false positives"
        )

        var dirtyMetal = cleanMetal
        var gtMask = BitMask(width: w, height: h)
        var gtObjects: [GroundTruthDefect] = []
        let specks: [(Float, Float, (Float, Float, Float))] = [
            (72, 76, (0.38, 0.38, 0.38)),
            (165, 92, (-0.30, -0.30, -0.30)),
            (110, 180, (0.36, 0.36, 0.36)),
            (196, 172, (-0.28, -0.28, -0.28))
        ]
        for (idx, s) in specks.enumerated() {
            let rect = paintGaussianDisk(
                into: &dirtyMetal,
                mask: &gtMask,
                cx: s.0,
                cy: s.1,
                sigma: 1.4,
                deltaRGB: s.2,
                maskSigmaMult: 1.6
            )
            gtObjects.append(GroundTruthDefect(id: idx + 1, type: s.2.0 > 0 ? .brightDust : .darkDust, bounds: rect, area: rect.area))
        }

        let session = RetouchSession(buffer: dirtyMetal, profile: .brushedMetal)
        let det = try await session.detect(includeProtectionMaps: false)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: gtObjects
        )

        XCTAssertGreaterThanOrEqual(report.dustRecall, 0.75, "Brushed metal should recall dust specks")
        XCTAssertEqual(report.objectFP, 0, "Brushed metal streaks outside specks must produce 0 FPs")

        let rest = try await session.restore()
        let working = await session.workingBuffer
        let orig = await session.originalBuffer
        assertZeroOutsideMaskDiffs(
            working: working,
            original: orig,
            changedMask: rest.changedMask,
            context: "Brushed Metal"
        )
    }

    // MARK: - 3. Out-of-Focus Bokeh Dust & Wide Hair (sigma = 4..6 px) + Defocus-Adaptive Halo Restoration

    func testOutOfFocusBokehDustAndWideHairDetectionPlusDefocusAdaptiveHaloRestoration() async throws {
        let w = 288, h = 288
        // Smooth bokeh background (broad soft gradient, sigma ~ 5 px)
        var dirty = makeBuffer16(width: w, height: h) { x, y in
            let fx = Float(x) / Float(w)
            let fy = Float(y) / Float(h)
            let softWave = 0.24 + 0.08 * sinf(fx * 2.2) * cosf(fy * 1.9)
            return (softWave, softWave * 0.96, softWave * 0.92)
        }

        // Paint out-of-focus bokeh bright dust blob (sigma = 4.5 px) and wide blurred dark hair (sigma = 4.2 px)
        var gtMask = BitMask(width: w, height: h)
        _ = paintGaussianDisk(
            into: &dirty,
            mask: &gtMask,
            cx: 95,
            cy: 95,
            sigma: 4.5,
            deltaRGB: (0.28, 0.28, 0.28),
            maskSigmaMult: 1.2
        )

        // Wide out-of-focus dark hair (cross-section sigma = 4.4 px)
        var hairPx = dirty.pixels
        for y in 0..<h {
            for x in 0..<w {
                var minDistSq: Float = 1e9
                for s in 0...120 {
                    let t = Float(s) / 120.0
                    let hx = 135.0 + t * 95.0
                    let hy = 155.0 + 32.0 * sinf(t * Float.pi)
                    let d2 = (Float(x) - hx) * (Float(x) - hx) + (Float(y) - hy) * (Float(y) - hy)
                    if d2 < minDistSq { minDistSq = d2 }
                }
                let wgt = exp(-minDistSq / (2.0 * 4.4 * 4.4))
                if wgt > 0.02 {
                    let idx = (y * w + x) * 3
                    let r = max(0.01, Float(hairPx[idx]) / 65535.0 - 0.16 * wgt)
                    let g = max(0.01, Float(hairPx[idx + 1]) / 65535.0 - 0.16 * wgt)
                    let b = max(0.01, Float(hairPx[idx + 2]) / 65535.0 - 0.16 * wgt)
                    hairPx[idx] = UInt16(r * 65535.0 + 0.5)
                    hairPx[idx + 1] = UInt16(g * 65535.0 + 0.5)
                    hairPx[idx + 2] = UInt16(b * 65535.0 + 0.5)
                }
            }
        }
        dirty = ImageBuffer16(
            width: dirty.width,
            height: dirty.height,
            sourceBitDepth: dirty.sourceBitDepth,
            pixels: hairPx,
            colorSpace: dirty.colorSpace
        )

        let roi = dirty.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        let (lStar, aStar, bStar) = LocalTangentField.computeCIELab(roi: roi)
        let luma = MorphologyEngine.extractLuminance(from: roi)
        let defocusMap = DefocusMap.estimateScale(luma: luma, width: w, height: h)
        XCTAssertGreaterThan(defocusMap.medianSigma, 1.8, "Soft bokeh frame must report elevated defocus sigma")
        XCTAssertGreaterThan(defocusMap.defocusedFraction, 0.3, "Soft bokeh frame must classify interior as defocused")

        let bokehOut = SpecializedDetectors.detectDefocusedBokeh(
            lStar: lStar,
            aStar: aStar,
            bStar: bStar,
            defocusMap: defocusMap,
            width: w,
            height: h,
            defocusSensitivity: 0.75
        )
        let detectedBokehTotal = bokehOut.brightDustMask.setPixelCount
            + bokehOut.darkDustMask.setPixelCount
            + bokehOut.hairMask.setPixelCount
            + bokehOut.uncertainMask.setPixelCount
        XCTAssertGreaterThan(detectedBokehTotal, 20, "detectDefocusedBokeh should detect out-of-focus dust/wide hair")

        // Verify HaloRefiner v2 scales halo capture proportionally to localDefocusSigma
        let smallROI = makeROI(width: 64, height: 64) { x, y in
            let d2 = Float((x - 32) * (x - 32) + (y - 32) * (y - 32))
            let bump = 0.45 * exp(-d2 / (2.0 * 4.8 * 4.8))
            let v = 0.15 + bump
            return (v, v, v)
        }
        var coreMask = [Bool](repeating: false, count: 64 * 64)
        for y in 29...35 {
            for x in 29...35 where (x - 32) * (x - 32) + (y - 32) * (y - 32) <= 9 {
                coreMask[y * 64 + x] = true
            }
        }
        let sharpHalo = HaloRefiner.refineCandidateMask(
            roi: smallROI,
            targetMask: coreMask,
            haloRefinementStrength: 0.85,
            featherRadius: 1.75,
            localDefocusSigma: 0.5
        )
        let bokehHalo = HaloRefiner.refineCandidateMask(
            roi: smallROI,
            targetMask: coreMask,
            haloRefinementStrength: 0.85,
            featherRadius: 1.75,
            localDefocusSigma: 5.5
        )
        XCTAssertGreaterThan(
            bokehHalo.coreMask.setPixelCount,
            sharpHalo.coreMask.setPixelCount,
            "Defocus-adaptive HaloRefiner should capture wider soft bokeh halo when localDefocusSigma=5.5"
        )
        XCTAssertGreaterThan(
            bokehHalo.binaryMask.setPixelCount,
            sharpHalo.binaryMask.setPixelCount,
            "Defocus-adaptive feathering should expand smoothly for blurred bokeh"
        )

        // End-to-end RetouchSession on defocused image with 0 outside-mask diffs
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.defocusDustSensitivity = 0.78
        let session = RetouchSession(buffer: dirty, profile: .mattePlastic, mode: .semiAutomatic, settings: settings)
        _ = try await session.detect(includeProtectionMaps: false)
        await session.approveAllUncertain()
        let rest = try await session.restore()
        let working = await session.workingBuffer
        let orig = await session.originalBuffer
        assertZeroOutsideMaskDiffs(
            working: working,
            original: orig,
            changedMask: rest.changedMask,
            context: "Defocused Bokeh Session"
        )
    }

    // MARK: - 4. Geodesic Hair-Tip Tracking, .autoMaterial Routing, sampleDustAtPoint, makeSpotCheckPreview

    func testGeodesicHairTipTrackingAutoMaterialSampleDustAndSpotCheckPreview() async throws {
        // 4a. Geodesic hair-tip tracking along fading hair tip
        let hw = 160, hh = 160
        var residual = [Float](repeating: 0, count: hw * hh)
        let hfMAD = [Float](repeating: 0.008, count: hw * hh)
        var hairMask = BitMask(width: hw, height: hh)

        // Hair runs horizontally/slightly curved from x=30..115 along y ~ 80 + 4*sin(...)
        // Strong body for x=30..92 (seeded in hairMask), fading tip for x=93..108 (not seeded yet)
        for x in 30...110 {
            let t = Float(x - 30) / 80.0
            let cy = 80.0 + 4.0 * sinf(t * 1.4)
            let amp: Float = x <= 92 ? 0.16 : max(0.028, 0.16 * (1.0 - Float(x - 92) / 20.0))
            for dy in -2...2 {
                let y = Int(cy.rounded()) + dy
                guard y >= 0, y < hh else { continue }
                let profileW = exp(-Float(dy * dy) / 1.4)
                residual[y * hw + x] = amp * profileW
                if x <= 92 && dy == 0 {
                    hairMask.set(x, y, true)
                }
            }
        }
        let beforeTipPx = hairMask.setPixelCount
        SpecializedDetectors.extendHairTips(
            hairMask: &hairMask,
            residual: residual,
            hfMAD: hfMAD,
            width: hw,
            height: hh,
            maxExtensionPx: 18
        )
        XCTAssertGreaterThan(hairMask.setPixelCount, beforeTipPx + 4, "Geodesic extendHairTips should trace fading hair tip")

        // 4b. .autoMaterial multi-zone routing (FDM + brushed metal + plastic + LCD glass + digits protect)
        let mw = 512, mh = 512
        let subjectRect = PixelRect(x: 48, y: 48, width: 416, height: 416)
        var subjMask = BitMask(width: subjectRect.width, height: subjectRect.height)
        for ly in 0..<subjectRect.height {
            for lx in 0..<subjectRect.width { subjMask.set(lx, ly, true) }
        }
        let subjectZone = RetouchZone(rect: subjectRect, mask: subjMask, kind: .subjectAuto, name: "Subject")

        func isDigitPixel(_ x: Int, _ y: Int) -> Bool {
            let b1 = (x >= 165 && x <= 174 && y >= 350 && y <= 404)
            let b2 = (x >= 165 && x <= 205 && y >= 350 && y <= 359)
            let b3 = (x >= 240 && x <= 280 && y >= 372 && y <= 381)
            let b4 = (x >= 305 && x <= 314 && y >= 350 && y <= 404)
            return b1 || b2 || b3 || b4
        }

        var multiBuf = makeBuffer16(width: mw, height: mh) { x, y in
            if !subjectRect.contains(x: x, y: y) {
                let wood = 0.62 + 0.05 * sinf(Float(y) * 0.28)
                return (wood, wood * 0.64, wood * 0.30)
            }
            if y < 185 {
                // FDM horizontal ridges
                let r = 0.44 + 0.045 * sinf(Float(y) * 1.1)
                return (r, r, r)
            } else if y < 310 {
                // Smooth plastic bezel
                return (0.48, 0.49, 0.50)
            } else if x >= 110 && x < 402 && y >= 315 && y < 440 {
                if isDigitPixel(x, y) {
                    return (0.88, 0.90, 0.86)
                }
                return (0.14, 0.15, 0.16)
            } else {
                return (0.46, 0.46, 0.46)
            }
        }
        var multiGT = BitMask(width: mw, height: mh)
        _ = paintGaussianDisk(into: &multiBuf, mask: &multiGT, cx: 220, cy: 115, sigma: 1.6, deltaRGB: (0.40, 0.40, 0.40))
        _ = paintGaussianDisk(into: &multiBuf, mask: &multiGT, cx: 240, cy: 245, sigma: 1.6, deltaRGB: (0.38, 0.38, 0.38))
        _ = paintGaussianDisk(into: &multiBuf, mask: &multiGT, cx: 365, cy: 380, sigma: 1.6, deltaRGB: (0.50, 0.50, 0.50))

        let autoSession = RetouchSession(
            buffer: multiBuf,
            profile: .autoMaterial,
            mode: .automatic,
            zones: [subjectZone]
        )
        let autoZones = try await autoSession.autoDetectMaterialZones()
        let zoneKinds = Set(autoZones.map(\.kind))
        XCTAssertTrue(zoneKinds.contains(.materialFDM), "Expected .materialFDM in autoMaterial zones")
        XCTAssertTrue(zoneKinds.contains(.materialPlastic), "Expected .materialPlastic in autoMaterial zones")
        XCTAssertTrue(zoneKinds.contains(.materialGlass), "Expected .materialGlass in autoMaterial zones")
        XCTAssertTrue(zoneKinds.contains(.protect), "Expected .protect digit zone in autoMaterial zones")

        let autoDet = try await autoSession.detect(includeProtectionMaps: false)
        XCTAssertGreaterThan(autoDet.confirmedMask.setPixelCount, 0, ".autoMaterial should detect dust across material zones")
        let autoRest = try await autoSession.restore()
        let autoWork = await autoSession.workingBuffer
        let autoOrig = await autoSession.originalBuffer
        assertZeroOutsideMaskDiffs(
            working: autoWork,
            original: autoOrig,
            changedMask: autoRest.changedMask,
            context: ".autoMaterial multi-zone"
        )
        // Verify LCD digit pixels remain 100% untouched
        for y in 350...404 {
            for x in 165...314 where isDigitPixel(x, y) {
                XCTAssertFalse(autoRest.changedMask[x, y], "Protected LCD digit pixel (\(x),\(y)) must not be modified")
            }
        }

        // 4c. sampleDustAtPoint calibration boost + makeSpotCheckPreview non-destructive check
        var subtleBuf = makeBuffer16(width: 192, height: 192) { _, _ in (0.14, 0.14, 0.15) }
        var subtleMask = BitMask(width: 192, height: 192)
        _ = paintGaussianDisk(into: &subtleBuf, mask: &subtleMask, cx: 96, cy: 96, sigma: 1.5, deltaRGB: (0.08, 0.08, 0.08))

        let calSession = RetouchSession(buffer: subtleBuf, profile: .mattePlastic)
        let sensBefore = await calSession.settings.sensitivity
        let calRes = await calSession.sampleDustAtPoint(MaskPoint(x: 96, y: 96))
        let sensAfter = await calSession.settings.sensitivity
        XCTAssertGreaterThan(calRes.localTangentZ, 1.0, "sampleDustAtPoint should measure non-trivial local tangent Z")
        XCTAssertGreaterThanOrEqual(calRes.recommendedSensitivityBoost, 0.06)
        XCTAssertGreaterThan(sensAfter, sensBefore, "sampleDustAtPoint must boost session sensitivity")

        let spotCG = try await calSession.makeSpotCheckPreview(maxDimension: 256, strength: 1.0, showOriginal: false)
        XCTAssertEqual(spotCG.width, 192)
        XCTAssertEqual(spotCG.height, 192)
        let calWork = await calSession.workingBuffer
        let calOrig = await calSession.originalBuffer
        XCTAssertEqual(calWork.pixels, calOrig.pixels, "makeSpotCheckPreview must be strictly non-destructive")
    }

    // MARK: - 5. ExportRecipe Safety / Templates & BatchQueueManager ImageEditState Replay

    func testExportRecipeCollisionSafetyTemplatesAndBatchImageEditStateReplay() async throws {
        XCTAssertEqual(ExportRecipe.builtInPresets.count, 4)

        let inputRoot = tempDir.appendingPathComponent("Inputs/SubA", isDirectory: true)
        let mirrorOut = tempDir.appendingPathComponent("MirrorOut", isDirectory: true)
        try FileManager.default.createDirectory(at: inputRoot, withIntermediateDirectories: true)
        let sampleIn = inputRoot.appendingPathComponent("IMG_0042.tiff")

        // Template tokens {name}_{profile}_{counter} + mirrorSubfolderTree
        let mirrorRecipe = ExportRecipe(
            name: "Mirror Test",
            format: .tiffLZW,
            bitDepth: 16,
            destinationMode: .mirrorSubfolderTree(baseRoot: tempDir.appendingPathComponent("Inputs"), outputRoot: mirrorOut),
            namingTemplate: "{name}_{profile}_{counter}",
            collisionPolicy: .appendNumericSuffix
        )
        let mirrorRes = try mirrorRecipe.resolveOutputURL(for: sampleIn, profile: .fdmDark, counter: 7)
        XCTAssertEqual(mirrorRes.outputURL.lastPathComponent, "IMG_0042_fdmDark_007.tiff")
        XCTAssertEqual(mirrorRes.outputURL.deletingLastPathComponent().lastPathComponent, "SubA")
        XCTAssertFalse(mirrorRes.shouldSkip)

        // Collision policy: appendNumericSuffix + skipExisting
        let customDir = tempDir.appendingPathComponent("CustomOut", isDirectory: true)
        try FileManager.default.createDirectory(at: customDir, withIntermediateDirectories: true)
        let existingTarget = customDir.appendingPathComponent("IMG_0042.tiff")
        try Data([0x01]).write(to: existingTarget)

        let suffixRecipe = ExportRecipe(
            name: "Suffix",
            format: .tiffLZW,
            destinationMode: .customFolder(customDir),
            namingTemplate: "{name}",
            collisionPolicy: .appendNumericSuffix
        )
        let suffixRes = try suffixRecipe.resolveOutputURL(for: sampleIn)
        XCTAssertEqual(suffixRes.outputURL.lastPathComponent, "IMG_0042_1.tiff")
        XCTAssertFalse(suffixRes.shouldSkip)

        let skipRecipe = ExportRecipe(
            name: "Skip",
            format: .tiffLZW,
            destinationMode: .customFolder(customDir),
            namingTemplate: "{name}",
            collisionPolicy: .skipExisting
        )
        let skipRes = try skipRecipe.resolveOutputURL(for: sampleIn)
        XCTAssertTrue(skipRes.shouldSkip)

        // Strict source overwrite refusal: outputURL == inputURL MUST throw ExportRecipeError.wouldOverwriteSource
        let overwriteSourceRecipe = ExportRecipe(
            name: "Unsafe",
            format: .tiffLZW,
            destinationMode: .customFolder(inputRoot),
            namingTemplate: "{name}",
            collisionPolicy: .overwritePreviousExport
        )
        do {
            _ = try overwriteSourceRecipe.resolveOutputURL(for: sampleIn)
            XCTFail("Expected ExportRecipeError.wouldOverwriteSource when outputURL == inputURL")
        } catch let err as ExportRecipeError {
            guard case .wouldOverwriteSource(let inURL, let outURL) = err else {
                XCTFail("Unexpected ExportRecipeError: \(err)")
                return
            }
            XCTAssertEqual(inURL.standardizedFileURL, sampleIn.standardizedFileURL)
            XCTAssertEqual(outURL.standardizedFileURL, sampleIn.standardizedFileURL)
        }

        // BatchQueueManager ImageEditState replay + Web JPEG sRGB export
        var dirty = makeBuffer16(width: 192, height: 192) { _, _ in (0.35, 0.36, 0.37) }
        var gtMask = BitMask(width: 192, height: 192)
        _ = paintGaussianDisk(into: &dirty, mask: &gtMask, cx: 64, cy: 64, sigma: 1.6, deltaRGB: (0.45, 0.45, 0.45))
        _ = paintGaussianDisk(into: &dirty, mask: &gtMask, cx: 132, cy: 132, sigma: 1.6, deltaRGB: (0.45, 0.45, 0.45))

        let batchInput = tempDir.appendingPathComponent("batch_item.tiff")
        try PrecisionImageIO.save(dirty, to: batchInput, format: .tiffLZW)

        // Build an ImageEditState in an interactive session: disable candidate near (64,64), keep (132,132), and add a spot heal or brush edit
        let interactive = try await RetouchSession.load(url: batchInput, profile: .mattePlastic)
        _ = try await interactive.detect(includeProtectionMaps: false)
        let cands = await interactive.candidates
        XCTAssertGreaterThanOrEqual(cands.count, 2, "Expected at least 2 candidates on batch test image")
        if let firstNear64 = cands.first(where: { abs($0.bounds.x - 64) < 16 && abs($0.bounds.y - 64) < 16 }) {
            await interactive.setCandidateEnabled(id: firstNear64.id, enabled: false)
        }
        let editState = await interactive.exportEditState(maskExpansion: 1, restorationIntensity: 1.0, allowML: false)

        let batchManager = BatchQueueManager()
        let recipe = ExportRecipe(
            name: "Batch Replay",
            format: .tiffLZW,
            bitDepth: 16,
            convertToSRGB: false,
            destinationMode: .subfolderNextToOriginal("Cleaned_Batch"),
            namingTemplate: "{name}_replayed",
            collisionPolicy: .overwritePreviousExport
        )
        let summary = await batchManager.processBatch(
            items: [(inputURL: batchInput, editState: editState)],
            recipe: recipe,
            profile: .mattePlastic,
            mode: .automatic
        )
        XCTAssertEqual(summary.completedCount, 1)
        XCTAssertEqual(summary.failedCount, 0)
        let outPath = try XCTUnwrap(summary.items.first?.outputPath)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outPath))

        let loadedOut = try PrecisionImageIO.load(url: URL(fileURLWithPath: outPath))
        // Candidate near (64,64) was disabled in ImageEditState -> center pixel remains bright!
        let px64 = Float(loadedOut.pixels[(64 * 192 + 64) * 3]) / 65535.0
        // Candidate near (132,132) remained enabled -> center pixel restored close to 0.35!
        let px132 = Float(loadedOut.pixels[(132 * 192 + 132) * 3]) / 65535.0
        XCTAssertGreaterThan(px64, 0.65, "Disabled candidate from ImageEditState should remain un-retouched in batch replay")
        XCTAssertLessThan(px132, 0.45, "Enabled candidate from ImageEditState should be restored in batch replay")

        let microLoaded = await MicroInpaintInpainter.shared.isLoaded
        XCTAssertFalse(microLoaded, "MicroInpaintInpainter should unload cleanly after BatchQueueManager completion")
    }

    // MARK: - 6. MLComputePlan ANE >= 90% for BOTH DustSegANE v2 and MicroInpaintANE

    func testDustSegANEV2AndMicroInpaintANEMLComputePlanAtLeast90PercentANE() async throws {
        guard let segURL = DustSegANEDetector.resolveModelURL() else {
            throw XCTSkip("DustSegANE.mlmodelc not installed; run ./scripts/download_models.sh to enable ANE model tests")
        }
        let segReport = try await ANEDiagnostics.inspect(modelURL: segURL, computeUnits: .all)
        let segComputeOps = segReport.anePreferredOps + segReport.gpuPreferredOps + segReport.cpuPreferredOps
        let segANEFrac = segComputeOps > 0 ? Float(segReport.anePreferredOps) / Float(segComputeOps) : 0
        print("[V040 ANE] DustSegANE: \(segReport.summaryDescription), computeOpsANE=\(String(format: "%.1f%%", segANEFrac * 100))")
        XCTAssertTrue(segReport.isANEActive)
        XCTAssertGreaterThanOrEqual(segANEFrac, 0.90, "DustSegANE v2 must dispatch >= 90% compute ops on ANE")

        if let microURL = MicroInpaintInpainter.resolveModelURL() {
            let microReport = try await ANEDiagnostics.inspect(modelURL: microURL, computeUnits: .all)
            let microComputeOps = microReport.anePreferredOps + microReport.gpuPreferredOps + microReport.cpuPreferredOps
            let microANEFrac = microComputeOps > 0 ? Float(microReport.anePreferredOps) / Float(microComputeOps) : 0
            print("[V040 ANE] MicroInpaintANE: \(microReport.summaryDescription), computeOpsANE=\(String(format: "%.1f%%", microANEFrac * 100))")
            XCTAssertTrue(microReport.isANEActive)
            XCTAssertGreaterThanOrEqual(microANEFrac, 0.90, "MicroInpaintANE must dispatch >= 90% compute ops on ANE")
        } else {
            print("[V040 ANE] MicroInpaintANE not installed (optional, unbundled per A/B)")
        }
    }

    // MARK: - 7. MicroInpaintANE vs PatchMatch v2 Restoration + Strictly Zero Outside-Mask Diffs

    func testMicroInpaintANEAndPatchMatchV2ZeroOutsideMaskDiffs() async throws {
        let w = 160, h = 160
        let clean = makeBuffer16(width: w, height: h) { x, y in
            let fx = Float(x) / Float(w)
            let fy = Float(y) / Float(h)
            let grain = 0.015 * sinf(Float(x) * 0.7 + Float(y) * 0.35)
            let base = 0.25 + 0.20 * fx + 0.10 * fy + grain
            return (base, base * 0.95, base * 0.90)
        }

        var dirty = clean
        var gtMask = BitMask(width: w, height: h)
        _ = paintGaussianDisk(into: &dirty, mask: &gtMask, cx: 80, cy: 80, sigma: 2.2, deltaRGB: (0.45, 0.45, 0.45))

        let cleanROI = clean.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))

        // Path A: PatchMatch v2 (allowMicroInpaint = false)
        let pmSession = RetouchSession(buffer: dirty, profile: .mattePlastic)
        _ = try await pmSession.detect(includeProtectionMaps: false)
        let pmRest = try await pmSession.restore(options: RestorationOptions(allowMicroInpaint: false))
        let pmWork = await pmSession.workingBuffer
        let pmOrig = await pmSession.originalBuffer
        assertZeroOutsideMaskDiffs(working: pmWork, original: pmOrig, changedMask: pmRest.changedMask, context: "PatchMatch v2")
        let pmROI = pmWork.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        let pmMaskBool = (0..<(w * h)).map { gtMask[$0 % w, $0 / w] }
        let pmPSNR = psnr16ROI(restored: pmROI, groundTruth: cleanROI, mask: pmMaskBool)
        XCTAssertGreaterThanOrEqual(pmPSNR, 22.0, "PatchMatch v2 should restore smoothly")

        // Path B: MicroInpaintANE (allowMicroInpaint = true, when optional model is installed)
        if MicroInpaintInpainter.isModelAvailable() {
            let miSession = RetouchSession(buffer: dirty, profile: .mattePlastic)
            _ = try await miSession.detect(includeProtectionMaps: false)
            let miRest = try await miSession.restore(options: RestorationOptions(allowMicroInpaint: true))
            let miWork = await miSession.workingBuffer
            let miOrig = await miSession.originalBuffer
            assertZeroOutsideMaskDiffs(working: miWork, original: miOrig, changedMask: miRest.changedMask, context: "MicroInpaintANE")
            let miROI = miWork.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
            let miPSNR = psnr16ROI(restored: miROI, groundTruth: cleanROI, mask: pmMaskBool)
            print(String(format: "[V040 A/B] PatchMatch v2 PSNR16=%.2f dB, MicroInpaintANE PSNR16=%.2f dB", pmPSNR, miPSNR))
            XCTAssertGreaterThanOrEqual(miPSNR, 22.0, "MicroInpaintANE should restore smoothly")
            await MicroInpaintInpainter.shared.unload()
        } else {
            print(String(format: "[V040 A/B] PatchMatch v2 PSNR16=%.2f dB (MicroInpaintANE not installed)", pmPSNR))
        }

        let loaded = await MicroInpaintInpainter.shared.isLoaded
        XCTAssertFalse(loaded)
    }
}
