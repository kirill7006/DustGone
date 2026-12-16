import CoreGraphics
@testable import DustGoneCore
import Foundation
import XCTest

final class V120HairsDefocusAndUXTests: XCTestCase {

    private func makeROI(
        width: Int,
        height: Int,
        generator: (Int, Int) -> (Float, Float, Float)
    ) -> PlanarFloatROI {
        var r = [Float](repeating: 0, count: width * height)
        var g = [Float](repeating: 0, count: width * height)
        var b = [Float](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                let (rv, gv, bv) = generator(x, y)
                let i = y * width + x
                r[i] = rv; g[i] = gv; b[i] = bv
            }
        }
        return PlanarFloatROI(rect: PixelRect(x: 0, y: 0, width: width, height: height), red: r, green: g, blue: b)
    }

    private func makeBuffer16(from roi: PlanarFloatROI, colorSpace: CGColorSpace = ColorSpaceManager.sRGB) -> ImageBuffer16 {
        let w = roi.rect.width, h = roi.rect.height
        var u16 = [UInt16](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            u16[i * 3] = UInt16((min(max(roi.red[i], 0), 1) * 65535.0).rounded())
            u16[i * 3 + 1] = UInt16((min(max(roi.green[i], 0), 1) * 65535.0).rounded())
            u16[i * 3 + 2] = UInt16((min(max(roi.blue[i], 0), 1) * 65535.0).rounded())
        }
        return ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: u16, colorSpace: colorSpace)
    }

    private func maskPSNR(_ a: PlanarFloatROI, _ b: PlanarFloatROI, mask: [Bool]) -> Double {
        var sq = 0.0
        var n = 0
        for i in mask.indices where mask[i] {
            let dr = Double(a.red[i] - b.red[i])
            let dg = Double(a.green[i] - b.green[i])
            let db = Double(a.blue[i] - b.blue[i])
            sq += dr * dr + dg * dg + db * db
            n += 3
        }
        guard n > 0 else { return 99.0 }
        let mse = sq / Double(n)
        guard mse > 1e-12 else { return 99.0 }
        return 10.0 * log10(1.0 / mse)
    }

    private func countOutsideDiffs(work: ImageBuffer16, orig: ImageBuffer16, changedMask: BitMask) -> Int {
        var diffs = 0
        for y in 0..<work.height {
            for x in 0..<work.width where !changedMask[x, y] {
                let p = (y * work.width + x) * 3
                if work.pixels[p] != orig.pixels[p] ||
                   work.pixels[p + 1] != orig.pixels[p + 1] ||
                   work.pixels[p + 2] != orig.pixels[p + 2] {
                    diffs += 1
                }
            }
        }
        return diffs
    }

    func testParallelSpecializedDetectorsAreBitExactDeterministic() {
        let w = 420
        let h = 340
        let roi = makeROI(width: w, height: h) { x, y in
            var v: Float = 0.56 + 0.04 * sinf(Float(x) * 0.015)
            // Periodic horizontal strip in bottom half
            if y > 220 {
                v += 0.04 * sinf(Float(y) * 0.85)
            }
            // Bright dust speck
            let dx1 = Float(x - 110), dy1 = Float(y - 90)
            if dx1 * dx1 + dy1 * dy1 <= 7.0 {
                v += 0.25
            }
            // Dark dust speck
            let dx2 = Float(x - 290), dy2 = Float(y - 130)
            if dx2 * dx2 + dy2 * dy2 <= 6.0 {
                v -= 0.22
            }
            // Curved hair
            if x >= 70 && x <= 260 {
                let fx = Float(x - 165)
                let yCurve = 120.0 + 0.0028 * fx * fx
                let dy = abs(Float(y) - yCurve)
                if dy <= 1.2 {
                    v -= 0.24 * expf(-0.5 * dy * dy)
                }
            }
            return (v, v * 0.99, v * 0.98)
        }

        let lStar = LocalTangentField.computeCIELStar(roi: roi)
        let tf = LocalTangentField.compute(lStar: lStar, width: w, height: h)

        let tan1 = SpecializedDetectors.detectAllAngleTangent1D(
            lStar: lStar, tangentField: tf, width: w, height: h, sensitivity: 0.60, hairSensitivity: 0.72
        )
        let tan2 = SpecializedDetectors.detectAllAngleTangent1D(
            lStar: lStar, tangentField: tf, width: w, height: h, sensitivity: 0.60, hairSensitivity: 0.72
        )

        XCTAssertEqual(tan1.brightDustMask, tan2.brightDustMask)
        XCTAssertEqual(tan1.darkDustMask, tan2.darkDustMask)
        XCTAssertEqual(tan1.hairMask, tan2.hairMask)
        XCTAssertEqual(tan1.protectMask, tan2.protectMask)
        XCTAssertEqual(tan1.compactTangentVerifiedMask, tan2.compactTangentVerifiedMask)
        XCTAssertEqual(tan1.tangentZMap, tan2.tangentZMap)

        let log1 = SpecializedDetectors.detectTextureAwareLoGMAD(
            lStar: lStar, tangentField: tf, width: w, height: h,
            isAnodizedMetal: false, isComplexTexture: false, sensitivity: 0.60, hairSensitivity: 0.72
        )
        let log2 = SpecializedDetectors.detectTextureAwareLoGMAD(
            lStar: lStar, tangentField: tf, width: w, height: h,
            isAnodizedMetal: false, isComplexTexture: false, sensitivity: 0.60, hairSensitivity: 0.72
        )

        XCTAssertEqual(log1.brightDustMask, log2.brightDustMask)
        XCTAssertEqual(log1.darkDustMask, log2.darkDustMask)
        XCTAssertEqual(log1.hairMask, log2.hairMask)
        XCTAssertEqual(log1.protectMask, log2.protectMask)
        XCTAssertEqual(log1.tangentZMap, log2.tangentZMap)
    }

    func testTextureShieldIsolatesCurvedHairAndRejectsRulerStraightDarkSeam() async throws {
        // 1) Combined scene: isolated curved dark hair (top half) vs periodic FDM ridges (bottom half)
        let w = 320
        let h = 256
        var hairPts: [(Int, Int)] = []
        let combinedROI = makeROI(width: w, height: h) { x, y in
            var v: Float = 0.68
            if y >= 150 && y <= 235 && x >= 24 && x <= 296 {
                // Periodic FDM-like layer lines
                v += 0.042 * sinf(2.0 * Float.pi * Float(y) / 8.0)
            } else if x >= 60 && x <= 260 {
                let fx = Float(x - 160)
                let yCurve = 74.0 + 0.0022 * fx * fx - 0.14 * fx
                let d = abs(Float(y) - yCurve)
                if d <= 1.2 {
                    v -= 0.28 * expf(-0.4 * d * d)
                }
            }
            return (v, v, v)
        }
        for x in 80...240 {
            let fx = Float(x - 160)
            let yCenter = Int((74.0 + 0.0022 * fx * fx - 0.14 * fx).rounded())
            if yCenter >= 20 && yCenter < 130 {
                hairPts.append((x, yCenter))
            }
        }
        let combinedBuf = makeBuffer16(from: combinedROI)
        var settings = MaterialProfile.autoMaterial.defaultSettings
        settings.useANECascade = false
        let maps = ProtectionMaps.compute(from: combinedBuf, settings: settings)

        let hairShieldMean = hairPts.map { maps.textureShield[$0.1 * w + $0.0] }.reduce(0, +) / Float(max(1, hairPts.count))
        var ridgeVals: [Float] = []
        for y in 165...215 {
            for x in 60...260 {
                ridgeVals.append(maps.textureShield[y * w + x])
            }
        }
        let ridgeShieldMean = ridgeVals.reduce(0, +) / Float(max(1, ridgeVals.count))

        XCTAssertLessThan(hairShieldMean, 0.05, "Isolated curved hair on smooth surface must not be flagged as periodic texture")
        XCTAssertGreaterThan(ridgeShieldMean, 0.80, "Periodic FDM ridges must stay strongly shielded")

        // 2) Full classicalPhysics detect + restore on clean surface with a curved dark hair
        let cleanROI = makeROI(width: w, height: h) { _, _ in (0.68, 0.68, 0.68) }
        var hairGT = [Bool](repeating: false, count: w * h)
        let dirtyHairROI = makeROI(width: w, height: h) { x, y in
            var v: Float = 0.68
            if x >= 60 && x <= 260 {
                let fx = Float(x - 160)
                let yCurve = 126.0 + 0.0024 * fx * fx
                let d = abs(Float(y) - yCurve)
                if d <= 1.3 {
                    v -= 0.30 * expf(-0.45 * d * d)
                    hairGT[y * w + x] = true
                }
            }
            return (v, v, v)
        }
        let hairBuf = makeBuffer16(from: dirtyHairROI)
        var smoothSettings = MaterialProfile.mattePlastic.defaultSettings
        smoothSettings.useANECascade = false
        smoothSettings.detectorBackend = .classicalPhysics
        smoothSettings.sensitivity = 0.65
        smoothSettings.hairSensitivity = 0.72

        let hairSession = RetouchSession(buffer: hairBuf, profile: .mattePlastic, mode: .automatic, settings: smoothSettings)
        let detHair = try await hairSession.detect(includeProtectionMaps: false)
        XCTAssertGreaterThanOrEqual(detHair.candidates.filter { $0.isEnabled }.count, 1, "Curved dark hair must be detected classically")
        let restHair = try await hairSession.restore()
        let workHair = await hairSession.workingBuffer
        let origHair = await hairSession.originalBuffer
        XCTAssertEqual(countOutsideDiffs(work: workHair, orig: origHair, changedMask: restHair.changedMask), 0)
        let restoredHairROI = workHair.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        XCTAssertGreaterThan(maskPSNR(restoredHairROI, cleanROI, mask: hairGT), 32.0)

        // 3) Ruler-straight high-contrast dark seam must yield 0 false-positive candidates
        let seamROI = makeROI(width: w, height: h) { x, y in
            var v: Float = 0.72
            if y >= 24 && y <= h - 24 && abs(x - 160) <= 1 {
                v = 0.18
            }
            return (v, v, v)
        }
        let seamBuf = makeBuffer16(from: seamROI)
        let detSeam = try await DefectDetector.detect(in: seamBuf, profile: .mattePlastic, settings: smoothSettings)
        XCTAssertEqual(detSeam.candidates.filter { $0.isEnabled }.count, 0, "Ruler-straight dark structural seam must produce 0 FPs")
    }

    func testSmartSmudgeSpotHealAndUndoAreBitExactOutsideAndZeroDiff() async throws {
        let w = 256
        let h = 256
        var smudgeGT = [Bool](repeating: false, count: w * h)
        let cleanROI = makeROI(width: w, height: h) { x, y in
            let v: Float = 0.62 + 0.03 * Float(x) / Float(w) + 0.02 * Float(y) / Float(h)
            return (v, v * 0.98, v * 0.96)
        }
        let dirtyROI = makeROI(width: w, height: h) { x, y in
            let v0: Float = 0.62 + 0.03 * Float(x) / Float(w) + 0.02 * Float(y) / Float(h)
            let dx = Float(x - 128)
            let dy = Float(y - 128)
            let r2 = dx * dx + dy * dy
            let atten = 0.16 * expf(-r2 / (2.0 * 9.5 * 9.5))
            if r2 <= 22.0 * 22.0 {
                smudgeGT[y * w + x] = true
            }
            return (max(0, v0 - atten), max(0, v0 * 0.98 - atten * 0.92), max(0, v0 * 0.96 - atten * 0.85))
        }

        let buf = makeBuffer16(from: dirtyROI)
        let center = MaskPoint(x: 128, y: 128)
        let (previewRect, previewMask) = MaskProcessor.smartSmudgeSpotMask(in: buf, center: center, radius: 28.0)
        XCTAssertFalse(previewRect.isEmpty)
        XCTAssertGreaterThan(previewMask.setPixelCount, 40)

        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.useANECascade = false
        let session = RetouchSession(buffer: buf, profile: .mattePlastic, mode: .manual, settings: settings)
        let editedRect = try await session.applySmartSmudgeSpot(at: center, radius: 28.0)
        XCTAssertFalse(editedRect.isEmpty)

        let work = await session.workingBuffer
        let orig = await session.originalBuffer
        let changed = await session.changedMask
        XCTAssertGreaterThan(changed.setPixelCount, 40)
        XCTAssertEqual(countOutsideDiffs(work: work, orig: orig, changedMask: changed), 0)

        let dirtyPSNR = maskPSNR(dirtyROI, cleanROI, mask: smudgeGT)
        let workROI = work.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        let healedPSNR = maskPSNR(workROI, cleanROI, mask: smudgeGT)
        XCTAssertGreaterThan(healedPSNR, dirtyPSNR + 4.0, "Smart smudge heal must materially restore the stain")

        let undone = await session.undo()
        XCTAssertTrue(undone)
        let afterUndo = await session.workingBuffer
        let afterChanged = await session.changedMask
        XCTAssertEqual(afterChanged.setPixelCount, 0)
        XCTAssertEqual(afterUndo.pixels, orig.pixels, "Undo after smart smudge spot must restore exact original 16-bit pixels")
    }
}
