import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class DetectionTests: XCTestCase {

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

    private func paintDisk(
        into buffer: inout ImageBuffer16,
        mask: inout BitMask,
        cx: Int,
        cy: Int,
        radius: Float,
        deltaRGB: (Float, Float, Float)
    ) -> PixelRect {
        let rCeil = Int(ceil(radius)) + 1
        var minX = buffer.width, maxX = -1, minY = buffer.height, maxY = -1
        var px = buffer.pixels
        let w = buffer.width
        let h = buffer.height

        for y in max(0, cy - rCeil)...min(h - 1, cy + rCeil) {
            for x in max(0, cx - rCeil)...min(w - 1, cx + rCeil) {
                let d = hypot(Float(x - cx), Float(y - cy))
                if d <= radius {
                    let weight = max(0.0, 1.0 - (d / (radius + 0.5)) * 0.25)
                    let idx = (y * w + x) * 3
                    let r = Float(px[idx]) / 65535.0 + deltaRGB.0 * weight
                    let g = Float(px[idx + 1]) / 65535.0 + deltaRGB.1 * weight
                    let b = Float(px[idx + 2]) / 65535.0 + deltaRGB.2 * weight
                    px[idx] = UInt16(min(max(r, 0), 1) * 65535.0 + 0.5)
                    px[idx + 1] = UInt16(min(max(g, 0), 1) * 65535.0 + 0.5)
                    px[idx + 2] = UInt16(min(max(b, 0), 1) * 65535.0 + 0.5)
                    mask.set(x, y, true)
                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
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
        guard maxX >= minX, maxY >= minY else { return .zero }
        return PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    private func paintCurvedHair(
        into buffer: inout ImageBuffer16,
        mask: inout BitMask,
        start: (Float, Float),
        control: (Float, Float),
        end: (Float, Float),
        halfWidth: Float,
        deltaLuma: Float
    ) -> PixelRect {
        let steps = 220
        var px = buffer.pixels
        let w = buffer.width
        let h = buffer.height
        var painted = Set<Int>()
        var minX = w, maxX = -1, minY = h, maxY = -1

        for s in 0...steps {
            let t = Float(s) / Float(steps)
            let omt = 1.0 - t
            let fx = omt * omt * start.0 + 2 * omt * t * control.0 + t * t * end.0
            let fy = omt * omt * start.1 + 2 * omt * t * control.1 + t * t * end.1
            let x0 = max(0, Int(floor(fx - halfWidth - 1)))
            let x1 = min(w - 1, Int(ceil(fx + halfWidth + 1)))
            let y0 = max(0, Int(floor(fy - halfWidth - 1)))
            let y1 = min(h - 1, Int(ceil(fy + halfWidth + 1)))

            for y in y0...y1 {
                for x in x0...x1 {
                    let d = hypot(Float(x) - fx, Float(y) - fy)
                    if d <= halfWidth {
                        let key = y * w + x
                        if painted.insert(key).inserted {
                            let idx = key * 3
                            let r = Float(px[idx]) / 65535.0 + deltaLuma
                            let g = Float(px[idx + 1]) / 65535.0 + deltaLuma
                            let b = Float(px[idx + 2]) / 65535.0 + deltaLuma
                            px[idx] = UInt16(min(max(r, 0), 1) * 65535.0 + 0.5)
                            px[idx + 1] = UInt16(min(max(g, 0), 1) * 65535.0 + 0.5)
                            px[idx + 2] = UInt16(min(max(b, 0), 1) * 65535.0 + 0.5)
                            mask.set(x, y, true)
                            minX = min(minX, x)
                            maxX = max(maxX, x)
                            minY = min(minY, y)
                            maxY = max(maxY, y)
                        }
                    }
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
        guard maxX >= minX, maxY >= minY else { return .zero }
        return PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    // MARK: - 1. Dust Recall & Precision

    func testBrightAndDarkDustRecallAndPrecisionOnMatteSurface() async throws {
        let w = 256, h = 256
        var buffer = makeBuffer16(width: w, height: h) { x, y in
            let base = 0.36 + 0.14 * Float(x) / Float(w) + 0.08 * Float(y) / Float(h)
            return (base, base * 0.98, base * 0.95)
        }

        var gtMask = BitMask(width: w, height: h)
        var gtObjects: [GroundTruthDefect] = []

        let specks: [(Int, Int, Float, DefectType, Float)] = [
            (55, 60, 2.5, .brightDust, 0.30),
            (130, 75, 3.2, .brightDust, 0.28),
            (195, 110, 2.2, .darkDust, -0.24),
            (85, 175, 3.5, .darkDust, -0.26),
            (175, 195, 2.8, .brightDust, 0.26)
        ]

        for (i, s) in specks.enumerated() {
            let rect = paintDisk(into: &buffer, mask: &gtMask, cx: s.0, cy: s.1, radius: s.2, deltaRGB: (s.4, s.4, s.4))
            gtObjects.append(GroundTruthDefect(id: i + 1, type: s.3, bounds: rect, area: rect.area))
        }

        let det = try await DefectDetector.detect(
            in: buffer,
            profile: .mattePlastic,
            includeProtectionMaps: true
        )
        let shields = det.protectionMaps.map { ProtectionShieldMasks(from: $0) }
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: gtObjects,
            shields: shields
        )

        XCTAssertGreaterThanOrEqual(report.dustRecall, 0.99, "All 5 matte dust specks should be recalled")
        XCTAssertGreaterThanOrEqual(report.objectPrecision, 0.95, "Expected >=95% object precision on matte surface")
        XCTAssertGreaterThanOrEqual(report.pixelPrecision, 0.70, "Expected high pixel precision")
        XCTAssertEqual(report.objectFP, 0, "Expected 0 false-positive objects on clean matte gradient")
    }

    // MARK: - 2. Hair & Lint Curvilinear Recall

    func testCurvilinearHairRecallOnGradientSurface() async throws {
        let w = 320, h = 320
        var buffer = makeBuffer16(width: w, height: h) { x, y in
            let l = 0.42 + 0.16 * Float(x) / Float(w) - 0.08 * Float(y) / Float(h)
            return (l, l, l * 0.97)
        }

        var gtMask = BitMask(width: w, height: h)
        let h1 = paintCurvedHair(
            into: &buffer,
            mask: &gtMask,
            start: (50, 70),
            control: (110, 125),
            end: (145, 190),
            halfWidth: 1.35,
            deltaLuma: -0.22
        )
        let h2 = paintCurvedHair(
            into: &buffer,
            mask: &gtMask,
            start: (190, 90),
            control: (235, 160),
            end: (265, 240),
            halfWidth: 1.35,
            deltaLuma: 0.25
        )

        let gtObjects = [
            GroundTruthDefect(id: 1, type: .hairOrLint, bounds: h1, area: max(1, h1.area / 3)),
            GroundTruthDefect(id: 2, type: .hairOrLint, bounds: h2, area: max(1, h2.area / 3))
        ]

        let det = try await DefectDetector.detect(in: buffer, profile: .mattePlastic)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: gtObjects
        )

        XCTAssertGreaterThanOrEqual(report.hairRecall, 0.99, "Both curved hairs should be recalled")
        XCTAssertGreaterThanOrEqual(report.objectPrecision, 0.95)
        XCTAssertTrue(det.candidates.contains { $0.type == .hairOrLint }, "Expected at least one candidate classified as hairOrLint")
    }

    // MARK: - 3. Zero False Positives on Clean Text / Logos

    func testZeroFalsePositivesOnCleanTextAndLogoMarkings() async throws {
        let w = 320, h = 320
        let gray: UInt8 = 72
        var rgba = [UInt8](repeating: gray, count: w * h * 4)
        for i in 0..<(w * h) { rgba[i * 4 + 3] = 255 }

        guard let ctx = CGContext(
            data: &rgba,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: w * 4,
            space: ColorSpaceManager.sRGB,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            XCTFail("Failed to create CGContext")
            return
        }

        // Draw crisp dense high-contrast logo / barcode-like / block-letter markings
        ctx.setFillColor(red: 0.88, green: 0.88, blue: 0.88, alpha: 1.0)
        // Block letter strokes + grid logo marks
        for idx in 0..<7 {
            let x0 = 60 + idx * 28
            ctx.fill(CGRect(x: x0, y: 100, width: 6, height: 52))
            ctx.fill(CGRect(x: x0, y: 100, width: 18, height: 6))
            ctx.fill(CGRect(x: x0, y: 123, width: 15, height: 5))
            ctx.fill(CGRect(x: x0 + 12, y: 123, width: 6, height: 29))
        }
        // Dense serial barcode-like ticks
        for k in 0..<18 {
            let x0 = 60 + k * 11
            ctx.fill(CGRect(x: x0, y: 185, width: (k % 2 == 0) ? 4 : 6, height: 34))
        }

        var pixels16 = [UInt16](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            pixels16[i * 3] = UInt16(rgba[i * 4]) * 257
            pixels16[i * 3 + 1] = UInt16(rgba[i * 4 + 1]) * 257
            pixels16[i * 3 + 2] = UInt16(rgba[i * 4 + 2]) * 257
        }
        let buffer = ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: pixels16, colorSpace: ColorSpaceManager.sRGB)

        let det = try await DefectDetector.detect(
            in: buffer,
            profile: .mattePlastic,
            includeProtectionMaps: true
        )

        let maps = try XCTUnwrap(det.protectionMaps)
        XCTAssertGreaterThan(maps.textShieldMask(threshold: 0.45).setPixelCount, 100, "Text shield should engage on markings")
        XCTAssertEqual(det.confirmedMask.setPixelCount, 0, "Expected 0 confirmed false-positive pixels on clean text/logo markings")
        XCTAssertTrue(det.candidates.filter { $0.tier == .confirmed }.isEmpty)
    }

    // MARK: - 4. Edge & Specular Highlight Protection Shields

    func testEdgeAndSpecularHighlightProtectionShields() async throws {
        let w = 256, h = 256
        var buffer = makeBuffer16(width: w, height: h) { x, y in
            // Sharp structural step edge along x = 90 (2px bevel)
            let stepBase: Float
            if x < 89 {
                stepBase = 0.16
            } else if x <= 91 {
                stepBase = 0.16 + 0.42 * Float(x - 88) / 3.0
            } else {
                stepBase = 0.58
            }
            // Smooth optical specular highlight centered at (185, 128) peaking at 0.992
            let dSpec = hypot(Float(x - 185), Float(y - 128))
            let specBump = 0.415 * exp(-(dSpec * dSpec) / (2.0 * 14.0 * 14.0))
            let v = min(1.0, stepBase + specBump)
            return (v, v, v)
        }

        // Plant one genuine dark dust speck far from both edge and highlight
        var gtMask = BitMask(width: w, height: h)
        let speckRect = paintDisk(into: &buffer, mask: &gtMask, cx: 135, cy: 205, radius: 2.8, deltaRGB: (-0.28, -0.28, -0.28))

        let det = try await DefectDetector.detect(
            in: buffer,
            profile: .glossyPlastic,
            includeProtectionMaps: true
        )
        let maps = try XCTUnwrap(det.protectionMaps)

        // Verify edgeShield is strong at x = 90, y = 128
        XCTAssertGreaterThan(maps.edgeShield[128 * w + 90], 0.5, "Edge shield must trigger on structural step edge")
        // Verify specularShield is strong at highlight peak (185, 128)
        XCTAssertGreaterThan(maps.specularShield[128 * w + 185], 0.5, "Specular shield must trigger on optical highlight")

        // Verify the real speck is detected while edge and specular highlight produce 0 false positives
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: [GroundTruthDefect(id: 1, type: .darkDust, bounds: speckRect, area: speckRect.area)],
            shields: ProtectionShieldMasks(from: maps)
        )
        XCTAssertEqual(report.dustRecall, 1.0)
        XCTAssertEqual(report.objectFP, 0, "Neither structural edge nor specular highlight should create false-positive candidates")
    }

    // MARK: - 5. FDM Layer Ridge Protection & Cross-Ridge Hair Detection

    func testFDMLayerRidgeProtectionAndCrossRidgeHairDetection() async throws {
        let w = 280, h = 280
        let cleanFDM = makeBuffer16(width: w, height: h) { x, y in
            // Periodic horizontal FDM layer lines (period 8px)
            let ridge = 0.055 * sin(2.0 * Float.pi * Float(y) / 8.0)
            let shading = 0.44 + 0.05 * Float(x) / Float(w)
            let v = shading + ridge
            return (v, v * 0.99, v * 0.96)
        }

        let cleanDet = try await DefectDetector.detect(
            in: cleanFDM,
            profile: .fdmPrint,
            includeProtectionMaps: true
        )
        let cleanMaps = try XCTUnwrap(cleanDet.protectionMaps)
        XCTAssertGreaterThan(cleanMaps.textureShieldMask(threshold: 0.35).setPixelCount, w * h / 3,
                             "FDM horizontal layer ridges should activate textureShield")
        XCTAssertEqual(cleanDet.confirmedMask.setPixelCount, 0,
                       "Clean periodic FDM layer ridges should yield 0 confirmed false positives")

        // Now add a steep cross-ridge dark hair + dust speck
        var dirtyFDM = cleanFDM
        var gtMask = BitMask(width: w, height: h)
        let hairRect = paintCurvedHair(
            into: &dirtyFDM,
            mask: &gtMask,
            start: (110, 60),
            control: (132, 130),
            end: (148, 210),
            halfWidth: 1.5,
            deltaLuma: -0.26
        )

        let dirtyDet = try await DefectDetector.detect(in: dirtyFDM, profile: .fdmPrint)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: dirtyDet.candidates,
            predictedMask: dirtyDet.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: [GroundTruthDefect(id: 1, type: .hairOrLint, bounds: hairRect, area: max(1, hairRect.area / 4))]
        )
        XCTAssertGreaterThanOrEqual(report.hairRecall, 0.99, "Cross-ridge hair on FDM print must still be detected")
        XCTAssertEqual(report.objectFP, 0, "FDM layer lines outside the hair should produce 0 false positives")
    }

    // MARK: - 6. Semi-Automatic Uncertain Tiering & Cancellation

    func testSemiAutomaticUncertainTiering() async throws {
        let w = 220, h = 220
        var buffer = makeBuffer16(width: w, height: h) { _, _ in (0.45, 0.45, 0.45) }
        var gtMask = BitMask(width: w, height: h)

        // Strong defect (confirmed) + faint tiny defect (uncertain under elevated auto threshold)
        _ = paintDisk(into: &buffer, mask: &gtMask, cx: 70, cy: 80, radius: 3.2, deltaRGB: (0.35, 0.35, 0.35))
        _ = paintDisk(into: &buffer, mask: &gtMask, cx: 155, cy: 145, radius: 1.8, deltaRGB: (0.045, 0.045, 0.045))

        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.confidenceAutoThreshold = 0.86

        let det = try await DefectDetector.detect(in: buffer, profile: .mattePlastic, settings: settings)
        let confirmed = det.candidates.filter { $0.tier == .confirmed }
        let uncertain = det.candidates.filter { $0.tier == .uncertain }

        XCTAssertFalse(confirmed.isEmpty, "High-contrast defect should be .confirmed")
        XCTAssertFalse(uncertain.isEmpty, "Low-contrast subtle speck should be tiered as .uncertain")
        XCTAssertGreaterThan(det.confirmedMask.setPixelCount, 0)
        XCTAssertGreaterThan(det.uncertainMask.setPixelCount, 0)
    }

    func testComplexTexturePrecisionAndCooperativeCancellation() async throws {
        let w = 256, h = 256
        var buffer = makeBuffer16(width: w, height: h) { x, y in
            // Subtle woven diagonal texture + smooth illumination
            let weave = 0.028 * sin(Float(x + y) * 0.55) * cos(Float(x - y) * 0.55)
            let v = 0.40 + weave
            return (v, v, v)
        }
        var gtMask = BitMask(width: w, height: h)
        let r = paintDisk(into: &buffer, mask: &gtMask, cx: 128, cy: 128, radius: 3.5, deltaRGB: (0.32, 0.32, 0.32))

        let det = try await DefectDetector.detect(in: buffer, profile: .complexTexture)
        let report = QualityEvaluator.evaluateDetection(
            predictedCandidates: det.candidates,
            predictedMask: det.confirmedMask,
            groundTruthMask: gtMask,
            groundTruthObjects: [GroundTruthDefect(id: 1, type: .brightDust, bounds: r, area: r.area)]
        )
        XCTAssertEqual(report.dustRecall, 1.0)
        XCTAssertEqual(report.objectFP, 0, "Clean diagonal weave should not trigger false positives under complexTexture profile")

        // Cooperative cancellation check
        let task = Task {
            try await DefectDetector.detect(in: buffer, profile: .mattePlastic)
        }
        task.cancel()
        do {
            _ = try await task.value
        } catch is CancellationError {
            // Expected cancellation path
        }
    }
}
