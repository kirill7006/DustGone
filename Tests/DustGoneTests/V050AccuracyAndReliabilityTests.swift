import CoreGraphics
import CoreML
import Foundation
import XCTest
@testable import DustGoneCore

final class V050AccuracyAndReliabilityTests: XCTestCase {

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

    private func countOutsideMaskDiffs(
        working: ImageBuffer16,
        original: ImageBuffer16,
        changedMask: BitMask
    ) -> Int {
        guard working.width == original.width, working.height == original.height else { return -1 }
        var diffs = 0
        let w = working.width
        let h = working.height
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where !changedMask[x, y] {
                let idx = (row + x) * 3
                if working.pixels[idx] != original.pixels[idx]
                    || working.pixels[idx + 1] != original.pixels[idx + 1]
                    || working.pixels[idx + 2] != original.pixels[idx + 2] {
                    diffs += 1
                }
            }
        }
        return diffs
    }

    private func extractRGBA8Bytes(from image: CGImage) -> [UInt8] {
        let w = image.width
        let h = image.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let cs = image.colorSpace ?? ColorSpaceManager.sRGB
        if let ctx = CGContext(
            data: &bytes,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) {
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return bytes
    }

    // MARK: - 1. ANEDiagnostics >= 93% ANE (MLComputePlan)

    func testDustSegANEMLComputePlanAtLeast93PercentANE() async throws {
        guard let segURL = DustSegANEDetector.resolveModelURL() else {
            throw XCTSkip("DustSegANE.mlmodelc not installed; run ./scripts/download_models.sh to enable ANE model tests")
        }
        let report = try await ANEDiagnostics.inspect(modelURL: segURL, computeUnits: .all)
        let computeOps = report.anePreferredOps + report.gpuPreferredOps + report.cpuPreferredOps
        let computeANEFrac = computeOps > 0 ? Float(report.anePreferredOps) / Float(computeOps) : 0
        print("[V050 ANE] DustSegANE: \(report.summaryDescription), computeOpsANE=\(String(format: "%.1f%%", computeANEFrac * 100))")
        XCTAssertTrue(report.isANEActive, "DustSegANE must be active on Apple Neural Engine")
        XCTAssertGreaterThan(computeOps, 0)
        XCTAssertGreaterThanOrEqual(
            computeANEFrac,
            0.93,
            "DustSegANE v0.5.0 must dispatch >= 93% compute ops on ANE (got \(computeANEFrac * 100)%)"
        )
        XCTAssertEqual(report.cpuPreferredOps, 0, "Expected 0 CPU-fallback compute ops in DustSegANE")
    }

    // MARK: - 2. Dual-Scale (1.0x + 0.5x) Context Veto & Recall Lift

    func testDualScaleContextVetoAndRecallLiftOnRealSizedSyntheticImage() async throws {
        try XCTSkipUnless(DustSegANEDetector.isModelAvailable(), "DustSegANE model not available")

        let w = 960, h = 720
        var buf = makeBuffer16(width: w, height: h) { x, y in
            // Left wood-grain background (x < 240)
            if x < 240 {
                let grain = 0.08 * sinf(Float(y) * 0.22 + sinf(Float(x) * 0.06) * 2.5)
                    + 0.04 * cosf(Float(y) * 0.51 + Float(x) * 0.12)
                return (0.58 + grain, 0.36 + grain * 0.68, 0.16 + grain * 0.32)
            }
            // Smooth matte gray subject on right (x >= 240)
            let grad = 0.32 + 0.06 * Float(x - 240) / Float(w - 240)
            return (grad, grad * 0.99, grad * 0.97)
        }

        var gtMask = BitMask(width: w, height: h)
        // Broad out-of-focus bokeh bright dust blob (sigma = 5.5 px) inside subject
        let bokehRect = paintGaussianDisk(
            into: &buf,
            mask: &gtMask,
            cx: 520,
            cy: 300,
            sigma: 5.5,
            deltaRGB: (0.26, 0.26, 0.26),
            maskSigmaMult: 1.2
        )
        // Crisp dust speck inside subject
        let speckRect = paintGaussianDisk(
            into: &buf,
            mask: &gtMask,
            cx: 740,
            cy: 420,
            sigma: 1.8,
            deltaRGB: (0.38, 0.38, 0.38),
            maskSigmaMult: 1.5
        )

        let fullRect = PixelRect(x: 0, y: 0, width: w, height: h)
        let ctxMaps = try DustSegANEDetector.shared.predictContextMaps(in: buf, activeRect: fullRect)
        let unwrappedCtx = try XCTUnwrap(ctxMaps, "Expected non-nil 0.5x DualScaleContextMaps on 960x720 canvas")
        XCTAssertLessThanOrEqual(unwrappedCtx.width, 512)
        XCTAssertLessThanOrEqual(unwrappedCtx.height, 512)
        XCTAssertGreaterThanOrEqual(unwrappedCtx.tileCount, 1)

        let nativeOnly = try XCTUnwrap(
            DustSegANEDetector.shared.predictMaps(
                in: buf,
                roiRect: fullRect,
                enableDualScaleContext: false
            )
        )
        let dualScale = try XCTUnwrap(
            DustSegANEDetector.shared.predictMaps(
                in: buf,
                roiRect: fullRect,
                contextMaps: unwrappedCtx,
                enableDualScaleContext: true
            )
        )

        // Verify 0.5x context veto preserves/strengthens wood-grain protection while damping wood defect probs
        var woodProtectNativeSum: Double = 0
        var woodProtectDualSum: Double = 0
        var woodCount = 0
        for y in stride(from: 32, to: h - 32, by: 4) {
            for x in stride(from: 24, to: 216, by: 4) {
                let idx = y * w + x
                woodProtectNativeSum += Double(nativeOnly.protect[idx])
                woodProtectDualSum += Double(dualScale.protect[idx])
                woodCount += 1
                XCTAssertGreaterThanOrEqual(
                    dualScale.protect[idx] + 1e-5,
                    nativeOnly.protect[idx],
                    "Dual-scale context fusion must never weaken protect map"
                )
            }
        }
        XCTAssertGreaterThanOrEqual(woodProtectDualSum / Double(woodCount), woodProtectNativeSum / Double(woodCount))

        // Verify bokeh region peak probability is lifted or strongly recalled in dual-scale
        var bokehMaxNative: Float = 0
        var bokehMaxDual: Float = 0
        for y in max(0, bokehRect.y - 4)..<min(h, bokehRect.maxY + 4) {
            for x in max(0, bokehRect.x - 4)..<min(w, bokehRect.maxX + 4) {
                let idx = y * w + x
                bokehMaxNative = max(bokehMaxNative, nativeOnly.brightDust[idx])
                bokehMaxDual = max(bokehMaxDual, dualScale.brightDust[idx])
            }
        }
        print(String(format: "[V050 DualScale] bokehMax: native=%.3f dual=%.3f | ctxMs=%.2f", bokehMaxNative, bokehMaxDual, unwrappedCtx.elapsedMs))
        XCTAssertGreaterThanOrEqual(bokehMaxDual, min(0.25, bokehMaxNative), "Dual-scale must preserve/lift broad bokeh signal")

        // End-to-end .hybrid detection + restoration with subject zone protecting wood border
        let subjectRect = PixelRect(x: 240, y: 0, width: w - 240, height: h)
        var subjMask = BitMask(width: subjectRect.width, height: subjectRect.height)
        for ly in 0..<subjectRect.height {
            for lx in 0..<subjectRect.width { subjMask.set(lx, ly, true) }
        }
        let subjectZone = RetouchZone(rect: subjectRect, mask: subjMask, kind: .subjectAuto, name: "Subject")
        let session = RetouchSession(buffer: buf, profile: .mattePlastic, zones: [subjectZone])
        let det = try await session.detect(includeProtectionMaps: false)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: [
                GroundTruthDefect(id: 1, type: .brightDust, bounds: bokehRect, area: bokehRect.area),
                GroundTruthDefect(id: 2, type: .brightDust, bounds: speckRect, area: speckRect.area)
            ]
        )
        XCTAssertGreaterThanOrEqual(report.dustRecall, 0.5, "Dual-scale hybrid session must recall dust inside subject")
        let rest = try await session.restore()
        let work = await session.workingBuffer
        let orig = await session.originalBuffer
        XCTAssertEqual(countOutsideMaskDiffs(working: work, original: orig, changedMask: rest.changedMask), 0)
    }

    // MARK: - 3. Monotonic Sensitivity Progression (0.30 <= 0.60 <= 0.90)

    func testMonotonicSensitivityProgressionOnMatteAndFDMDust() async throws {
        let w = 320, h = 320
        let specs: [(Float, Float, Float, Float)] = [
            (60, 65, 1.5, 0.44),
            (150, 75, 1.5, 0.30),
            (240, 85, 1.5, 0.20),
            (75, 185, 1.5, 0.14),
            (165, 195, 1.5, 0.10),
            (250, 205, 1.4, 0.075)
        ]

        // 3a. Matte Plastic
        var matteBuf = makeBuffer16(width: w, height: h) { _, _ in (0.30, 0.30, 0.31) }
        var matteMask = BitMask(width: w, height: h)
        for s in specs {
            _ = paintGaussianDisk(into: &matteBuf, mask: &matteMask, cx: s.0, cy: s.1, sigma: s.2, deltaRGB: (s.3, s.3, s.3))
        }

        var matteCounts: [Int] = []
        var mattePixels: [Int] = []
        for sens: Float in [0.30, 0.60, 0.90] {
            var settings = MaterialProfile.mattePlastic.defaultSettings
            settings.sensitivity = sens
            let det = try await DefectDetector.detect(in: matteBuf, profile: .mattePlastic, settings: settings)
            matteCounts.append(det.candidates.filter { $0.tier == .confirmed }.count)
            mattePixels.append(det.confirmedMask.setPixelCount)
        }
        print("[V050 Sensitivity] matte confirmed=\(matteCounts) pixels=\(mattePixels)")
        XCTAssertLessThanOrEqual(matteCounts[0], matteCounts[1])
        XCTAssertLessThanOrEqual(matteCounts[1], matteCounts[2])
        XCTAssertLessThanOrEqual(mattePixels[0], mattePixels[1])
        XCTAssertLessThanOrEqual(mattePixels[1], mattePixels[2])
        XCTAssertGreaterThan(matteCounts[2], 0)

        // 3b. Dark FDM Print
        var fdmBuf = makeBuffer16(width: w, height: h) { x, y in
            let ridge = 0.020 * sinf(2.0 * Float.pi * Float(y) / 8.0 + Float(x) * 0.02)
            let base = 0.12 + ridge
            return (base, base, base * 1.02)
        }
        var fdmMask = BitMask(width: w, height: h)
        for s in specs {
            _ = paintGaussianDisk(into: &fdmBuf, mask: &fdmMask, cx: s.0, cy: s.1, sigma: s.2, deltaRGB: (s.3, s.3, s.3))
        }

        var fdmCounts: [Int] = []
        var fdmPixels: [Int] = []
        for sens: Float in [0.30, 0.60, 0.90] {
            var settings = MaterialProfile.fdmDark.defaultSettings
            settings.sensitivity = sens
            let det = try await DefectDetector.detect(in: fdmBuf, profile: .fdmDark, settings: settings)
            fdmCounts.append(det.candidates.filter { $0.tier == .confirmed }.count)
            fdmPixels.append(det.confirmedMask.setPixelCount)
        }
        print("[V050 Sensitivity] fdmDark confirmed=\(fdmCounts) pixels=\(fdmPixels)")
        XCTAssertLessThanOrEqual(fdmCounts[0], fdmCounts[1])
        XCTAssertLessThanOrEqual(fdmCounts[1], fdmCounts[2])
        XCTAssertLessThanOrEqual(fdmPixels[0], fdmPixels[1])
        XCTAssertLessThanOrEqual(fdmPixels[1], fdmPixels[2])
        XCTAssertGreaterThan(fdmCounts[2], 0)
    }

    // MARK: - 4. Cached Dirty-Rect RetouchSession Preview < 30 ms & Bit-Exact

    func testCachedDirtyRectPreviewMatchesFullBufferBitForBitUnder30Ms() async throws {
        let w = 3840, h = 2560
        var buf = makeBuffer16(width: w, height: h) { x, y in
            let fx = Float(x) / Float(w)
            let fy = Float(y) / Float(h)
            let r = 0.25 + 0.30 * fx
            let g = 0.28 + 0.25 * fy
            let b = 0.32 + 0.20 * (1.0 - fx)
            return (r, g, b)
        }
        var gtMask = BitMask(width: w, height: h)
        _ = paintGaussianDisk(into: &buf, mask: &gtMask, cx: 1920, cy: 1280, sigma: 3.0, deltaRGB: (0.48, 0.48, 0.48))

        let session = RetouchSession(buffer: buf, profile: .mattePlastic)
        // Warm up cachedDisplayPreview
        _ = try await session.renderPreview(maxDimension: 1600, showOriginal: false)

        // Apply localized Spot Heal edit -> incremental updateDisplayPreview(in:)
        _ = try await session.applySpotHeal(at: MaskPoint(x: 1920, y: 1280), searchRadius: 20.0)

        let t0 = CFAbsoluteTimeGetCurrent()
        let incrementalCG = try await session.renderPreview(maxDimension: 1600, showOriginal: false)
        let renderMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        print(String(format: "[V050 Preview] 3840x2560 dirty-rect renderPreview=%.2f ms", renderMs))
        XCTAssertLessThan(renderMs, 30.0, "Cached dirty-rect preview render on 10 MP canvas must be < 30 ms (got \(renderMs) ms)")

        // Compare bit-for-bit against a fresh full-buffer preview rebuild
        let workingAfterHeal = await session.workingBuffer
        let freshSession = RetouchSession(buffer: workingAfterHeal, profile: .mattePlastic)
        let fullCG = try await freshSession.renderPreview(maxDimension: 1600, showOriginal: false)

        XCTAssertEqual(incrementalCG.width, fullCG.width)
        XCTAssertEqual(incrementalCG.height, fullCG.height)
        XCTAssertEqual(
            extractRGBA8Bytes(from: incrementalCG),
            extractRGBA8Bytes(from: fullCG),
            "Incremental dirty-rect preview must match full-buffer preview bit-for-bit"
        )

        // Verify undo + redo incremental preview also match full-buffer bit-for-bit in < 30 ms
        let didUndo = await session.undo()
        XCTAssertTrue(didUndo)
        let tUndo = CFAbsoluteTimeGetCurrent()
        let undoCG = try await session.renderPreview(maxDimension: 1600, showOriginal: false)
        let undoMs = (CFAbsoluteTimeGetCurrent() - tUndo) * 1000.0
        XCTAssertLessThan(undoMs, 30.0, "Undo dirty-rect preview must be < 30 ms")
        let freshOrigSession = RetouchSession(buffer: await session.workingBuffer, profile: .mattePlastic)
        let fullUndoCG = try await freshOrigSession.renderPreview(maxDimension: 1600, showOriginal: false)
        XCTAssertEqual(extractRGBA8Bytes(from: undoCG), extractRGBA8Bytes(from: fullUndoCG))
    }

    // MARK: - 5. Multi-Material (Diagonal FDM, Glossy, Matte, Brushed Metal, Defocused) Recall + Zero Outside Diffs

    func testMultiMaterialDiagonalFDMGlossyMatteMetalDefocusedRecallAndZeroOutsideDiffs() async throws {
        let w = 256, h = 256

        struct MaterialScenario {
            let name: String
            let profile: MaterialProfile
            let defocusSens: Float
            let base: (Int, Int) -> (Float, Float, Float)
            let specks: [(Float, Float, Float, (Float, Float, Float), DefectType)]
        }

        let angleRad: Float = 40.0 * .pi / 180.0
        let sinA = sinf(angleRad)
        let cosA = cosf(angleRad)

        let scenarios: [MaterialScenario] = [
            MaterialScenario(
                name: "Diagonal 40° FDM",
                profile: .fdmDark,
                defocusSens: 0.55,
                base: { x, y in
                    let p = -Float(x) * sinA + Float(y) * cosA
                    let ridge = 0.022 * sinf(2.0 * Float.pi * p / 7.5)
                    let v = 0.11 + ridge
                    return (v, v, v * 1.03)
                },
                specks: [
                    (64, 68, 1.7, (0.42, 0.42, 0.42), .brightDust),
                    (176, 84, 1.8, (0.40, 0.40, 0.40), .brightDust),
                    (96, 176, 1.7, (0.42, 0.42, 0.42), .brightDust),
                    (188, 188, 1.8, (0.38, 0.38, 0.38), .brightDust)
                ]
            ),
            MaterialScenario(
                name: "Glossy Plastic",
                profile: .glossyPlastic,
                defocusSens: 0.60,
                base: { x, y in
                    let dSpec = hypot(Float(x - 190), Float(y - 70))
                    let spec = 0.42 * exp(-(dSpec * dSpec) / (2.0 * 14.0 * 14.0))
                    let v = min(1.0, 0.48 + spec)
                    return (v, v, v)
                },
                specks: [
                    (65, 75, 1.7, (0.36, 0.36, 0.36), .brightDust),
                    (75, 185, 1.8, (-0.28, -0.28, -0.28), .darkDust),
                    (180, 190, 1.7, (-0.28, -0.28, -0.28), .darkDust)
                ]
            ),
            MaterialScenario(
                name: "Matte Plastic",
                profile: .mattePlastic,
                defocusSens: 0.60,
                base: { x, y in
                    let v = 0.36 + 0.10 * Float(x) / Float(w) + 0.06 * Float(y) / Float(h)
                    return (v, v * 0.98, v * 0.95)
                },
                specks: [
                    (64, 72, 1.7, (0.36, 0.36, 0.36), .brightDust),
                    (184, 88, 1.8, (-0.26, -0.26, -0.26), .darkDust),
                    (110, 185, 1.8, (0.34, 0.34, 0.34), .brightDust),
                    (192, 188, 1.7, (-0.26, -0.26, -0.26), .darkDust)
                ]
            ),
            MaterialScenario(
                name: "Brushed Metal",
                profile: .brushedMetal,
                defocusSens: 0.55,
                base: { x, y in
                    let fx = Float(x), fy = Float(y)
                    let sheen = 0.42 + 0.12 * sinf(fx / Float(w) * .pi)
                    let streak = 0.020 * sinf(fy * 1.85 + 0.04 * fx) + 0.014 * sinf(fy * 3.1 - 0.03 * fx)
                    let v = sheen + streak
                    return (v, v * 1.005, v * 1.015)
                },
                specks: [
                    (72, 76, 1.5, (0.38, 0.38, 0.38), .brightDust),
                    (172, 88, 1.5, (-0.30, -0.30, -0.30), .darkDust),
                    (112, 180, 1.5, (0.36, 0.36, 0.36), .brightDust),
                    (192, 176, 1.5, (-0.28, -0.28, -0.28), .darkDust)
                ]
            ),
            MaterialScenario(
                name: "Defocused Bokeh Dust",
                profile: .mattePlastic,
                defocusSens: 0.78,
                base: { x, y in
                    let fx = Float(x) / Float(w)
                    let fy = Float(y) / Float(h)
                    let v = 0.22 + 0.06 * sinf(fx * 2.0) * cosf(fy * 2.0)
                    return (v, v * 0.96, v * 0.92)
                },
                specks: [
                    (96, 100, 4.2, (0.30, 0.30, 0.30), .brightDust),
                    (172, 168, 3.8, (0.28, 0.28, 0.28), .brightDust)
                ]
            )
        ]

        for sc in scenarios {
            var buf = makeBuffer16(width: w, height: h, generator: sc.base)
            var gtMask = BitMask(width: w, height: h)
            var gtObjs: [GroundTruthDefect] = []
            for (i, sp) in sc.specks.enumerated() {
                let rect = paintGaussianDisk(
                    into: &buf,
                    mask: &gtMask,
                    cx: sp.0,
                    cy: sp.1,
                    sigma: sp.2,
                    deltaRGB: sp.3,
                    maskSigmaMult: 1.4
                )
                gtObjs.append(GroundTruthDefect(id: i + 1, type: sp.4, bounds: rect, area: rect.area))
            }

            var settings = sc.profile.defaultSettings
            settings.defocusDustSensitivity = sc.defocusSens
            let session = RetouchSession(buffer: buf, profile: sc.profile, mode: .automatic, settings: settings)
            let det = try await session.detect(includeProtectionMaps: false)
            let eval = QualityEvaluator.evaluateDetection(
                predictedCandidates: det.candidates,
                predictedMask: det.confirmedMask,
                groundTruthMask: gtMask,
                groundTruthObjects: gtObjs
            )
            XCTAssertGreaterThanOrEqual(
                eval.dustRecall,
                0.75,
                "[\(sc.name)] Expected >= 75% dust recall (got \(eval.dustRecall))"
            )

            let rest = try await session.restore()
            let work = await session.workingBuffer
            let orig = await session.originalBuffer
            XCTAssertEqual(
                countOutsideMaskDiffs(working: work, original: orig, changedMask: rest.changedMask),
                0,
                "[\(sc.name)] Expected strictly 0 outside-mask pixel diffs"
            )
        }
    }

    // MARK: - 6. Dark Black FDM Under .autoMaterial Must Not Trigger "Display Digits Protect"

    func testDarkBlackFDMWithBrightSpecksNotSwallowedByDisplayDigitsProtectUnderAutoMaterial() async throws {
        let w = 320, h = 320
        // Textured dark black FDM surface (meanL ~ 0.12, periodic ridges + subtle micro-texture)
        var buf = makeBuffer16(width: w, height: h) { x, y in
            let ridge = 0.032 * sinf(Float(y) * 0.95 + Float(x) * 0.12)
            let grain = 0.012 * cosf(Float(x) * 1.4 - Float(y) * 0.7)
            let v = max(0.03, 0.12 + ridge + grain)
            return (v, v, v * 1.03)
        }

        var gtMask = BitMask(width: w, height: h)
        var gtObjs: [GroundTruthDefect] = []
        let specks: [(Float, Float)] = [(90, 95), (220, 105), (120, 215), (235, 225)]
        for (i, sp) in specks.enumerated() {
            let rect = paintGaussianDisk(
                into: &buf,
                mask: &gtMask,
                cx: sp.0,
                cy: sp.1,
                sigma: 1.5,
                deltaRGB: (0.45, 0.45, 0.46),
                maskSigmaMult: 1.5
            )
            gtObjs.append(GroundTruthDefect(id: i + 1, type: .brightDust, bounds: rect, area: rect.area))
        }

        let zones = try MaterialZoneClassifier.classifyZones(in: buf, subjectZone: nil)
        let digitProtectZones = zones.filter { $0.kind == .protect && $0.name == "Display Digits Protect" }
        for pz in digitProtectZones {
            for sp in specks {
                XCTAssertFalse(
                    pz.contains(x: Int(sp.0), y: Int(sp.1)),
                    "Bright speck at (\(sp.0),\(sp.1)) on dark black FDM must not be swallowed by Display Digits Protect"
                )
            }
        }
        XCTAssertTrue(digitProtectZones.isEmpty, "Dark black FDM must not produce Display Digits Protect zones")

        let session = RetouchSession(buffer: buf, profile: .autoMaterial, mode: .automatic)
        let det = try await session.detect(includeProtectionMaps: false)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: gtObjs
        )
        XCTAssertGreaterThanOrEqual(report.dustRecall, 0.75, "Dark black FDM under .autoMaterial should recall bright specks")

        let rest = try await session.restore()
        let work = await session.workingBuffer
        let orig = await session.originalBuffer
        XCTAssertEqual(
            countOutsideMaskDiffs(working: work, original: orig, changedMask: rest.changedMask),
            0,
            "Dark black FDM .autoMaterial must have 0 outside-mask diffs"
        )

        // Also verify dim passive reflective LCD (luma ~ 0.22) still triggers Display Digits Protect,
        // while dark black FDM (luma ~ 0.06..0.10) does not.
        let dimLCDBuf = makeBuffer16(width: w, height: h) { x, y in
            if x >= 70 && x < 250 && y >= 70 && y < 230 {
                let inStroke = (x >= 105 && x <= 114 && y >= 110 && y <= 170)
                    || (x >= 145 && x <= 185 && y >= 135 && y <= 145)
                    || (x >= 200 && x <= 209 && y >= 110 && y <= 170)
                if inStroke {
                    return (0.07, 0.07, 0.07)
                }
                return (0.22, 0.22, 0.22)
            }
            let rib = 0.015 * sinf(Float(y) * 1.1)
            let v = max(0.03, 0.08 + rib)
            return (v, v, v)
        }
        let dimLCDZone = try MaterialZoneClassifier.detectPassiveLCDDigitProtectZone(in: dimLCDBuf)
        XCTAssertNotNil(dimLCDZone, "Dim (luma ~ 0.22) passive reflective LCD should produce Display Digits Protect")
        if let dp = dimLCDZone {
            XCTAssertTrue(dp.contains(x: 109, y: 140), "Dim passive LCD digit stroke must be covered")
        }

        let veryDarkFDMBuf = makeBuffer16(width: w, height: h) { x, y in
            let rib = 0.015 * sinf(Float(y) * 1.1)
            let v = max(0.03, 0.08 + rib)
            return (v, v, v)
        }
        let darkFDMDigitZone = try MaterialZoneClassifier.detectPassiveLCDDigitProtectZone(in: veryDarkFDMBuf)
        XCTAssertNil(darkFDMDigitZone, "Dark black FDM (luma ~ 0.06..0.10) must not produce Display Digits Protect")
    }

    func testDarkMatteNotClassifiedAsGlassAndRimPreserved() throws {
        let w = 512, h = 512
        let subjectRect = PixelRect(x: 64, y: 64, width: 384, height: 384)
        var subjectMask = BitMask(width: subjectRect.width, height: subjectRect.height)
        for ly in 0..<subjectRect.height {
            for lx in 0..<subjectRect.width {
                subjectMask.set(lx, ly, true)
            }
        }
        let subjectZone = RetouchZone(rect: subjectRect, mask: subjectMask, kind: .subjectAuto, name: "Subject")

        // Dark matte plastic + subtle dark FDM ribbing without any LCD digit strokes
        let buf = makeBuffer16(width: w, height: h) { x, y in
            if !subjectRect.contains(x: x, y: y) {
                return (0.72, 0.56, 0.36)
            }
            let base: Float = y < 256 ? 0.14 : (0.12 + 0.015 * sinf(Float(y) * 1.1))
            return (base, base, base + 0.005)
        }

        let zones = try MaterialZoneClassifier.classifyZones(in: buf, subjectZone: subjectZone)
        XCTAssertFalse(
            zones.contains { $0.kind == .materialGlass },
            "Dark matte plastic/FDM without display digits must not be classified as .materialGlass; got \(zones.map(\.name))"
        )
        XCTAssertFalse(
            zones.contains { $0.kind == .protect && $0.name == "Display Digits Protect" },
            "Dark matte plastic/FDM must not emit Display Digits Protect"
        )

        // Material zones must extend close to subject perimeter (not eroded by 14 px)
        let matZones = zones.filter { $0.kind != .protect }
        XCTAssertFalse(matZones.isEmpty, "Expected material zones inside dark subject")
        XCTAssertTrue(
            matZones.contains { $0.contains(x: subjectRect.x + 5, y: 180) },
            "Near-perimeter pixels (5 px inside subject boundary) must stay covered by material zones"
        )
    }
}
