import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class V070RestorationPrecisionTests: XCTestCase {

    private func makeROI(width: Int, height: Int, generator: (Int, Int) -> (Float, Float, Float)) -> PlanarFloatROI {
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

    private func makeBuffer16(from roi: PlanarFloatROI) -> ImageBuffer16 {
        let w = roi.rect.width, h = roi.rect.height
        var u16 = [UInt16](repeating: 0, count: w * h * 3)
        for i in 0..<(w * h) {
            u16[i * 3] = UInt16((min(max(roi.red[i], 0), 1) * 65535.0).rounded())
            u16[i * 3 + 1] = UInt16((min(max(roi.green[i], 0), 1) * 65535.0).rounded())
            u16[i * 3 + 2] = UInt16((min(max(roi.blue[i], 0), 1) * 65535.0).rounded())
        }
        return ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: u16, colorSpace: ColorSpaceManager.sRGB)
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
        return mse > 1e-12 ? 10.0 * log10(1.0 / mse) : 99.0
    }

    func testFrequencySelectiveInpainterPeriodicRidgeAndBitExactOutsideMask() {
        let w = 64, h = 64
        let angle: Float = 35.0 * .pi / 180.0
        let ca = cosf(angle), sa = sinf(angle)
        let clean = makeROI(width: w, height: h) { x, y in
            let coord = Float(x) * (-sa) + Float(y) * ca
            let ridge = 0.065 * sinf(coord / 5.5 * 2.0 * .pi)
            let v = 0.28 + 0.08 * (Float(x + y) / Float(w + h)) + ridge
            return (v, v * 0.99, v * 0.97)
        }

        var dirty = clean
        var mask = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                if hypotf(Float(x) - 32.0, Float(y) - 32.0) <= 3.8 {
                    let i = y * w + x
                    mask[i] = true
                    dirty.red[i] = 0.92; dirty.green[i] = 0.91; dirty.blue[i] = 0.90
                }
            }
        }

        let out = FrequencySelectiveInpainter.inpaint(roi: dirty, mask: mask)
        for i in 0..<(w * h) where !mask[i] {
            XCTAssertEqual(out.red[i], dirty.red[i], accuracy: 0.0)
            XCTAssertEqual(out.green[i], dirty.green[i], accuracy: 0.0)
            XCTAssertEqual(out.blue[i], dirty.blue[i], accuracy: 0.0)
        }
        let psnr = maskPSNR(out, clean, mask: mask)
        XCTAssertGreaterThan(psnr, 32.0, "FSR should reconstruct 35-deg periodic FDM ridges accurately (got \(psnr) dB)")
    }

    func testFrequencySelectiveNearEdgeGeodesicBarrierPreventsCrossBleed() {
        let w = 64, h = 64
        let clean = makeROI(width: w, height: h) { x, _ in
            if x < 32 { return (0.72, 0.66, 0.56) } // Bright beige side
            return (0.08, 0.085, 0.095)            // Crisp dark border side
        }
        var dirty = clean
        var mask = [Bool](repeating: false, count: w * h)
        var edgeShield = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            edgeShield[y * w + 31] = 0.9
            edgeShield[y * w + 32] = 0.9
            for x in 0..<w {
                if hypotf(Float(x) - 35.5, Float(y) - 32.0) <= 2.3 {
                    let i = y * w + x
                    mask[i] = true
                    dirty.red[i] = 0.90; dirty.green[i] = 0.90; dirty.blue[i] = 0.90
                }
            }
        }

        let out = FrequencySelectiveInpainter.inpaint(roi: dirty, mask: mask, edgeShield: edgeShield)
        let psnr = maskPSNR(out, clean, mask: mask)
        XCTAssertGreaterThan(psnr, 36.0, "Geodesic edge barrier should prevent bright side bleed into dark side (got \(psnr) dB)")
    }

    func testPoissonBlenderSeamlessHealToneMatchingAndDirichletBoundary() {
        let w = 48, h = 48
        let target = makeROI(width: w, height: h) { x, y in
            let v = 0.30 + 0.20 * Float(x) / Float(w) + 0.04 * sinf(Float(y) * 0.4)
            return (v, v * 0.98, v * 0.95)
        }
        // Donor carries the exact target surface gradients uniformly shifted by +0.18 exposure offset
        var donor = target
        for i in 0..<(w * h) {
            donor.red[i] += 0.18
            donor.green[i] += 0.18
            donor.blue[i] += 0.18
        }
        var coreMask = [Bool](repeating: false, count: w * h)
        for y in 16..<32 {
            for x in 16..<32 {
                coreMask[y * w + x] = true
            }
        }

        let healed = PoissonBlender.seamlessHeal(donor: donor, target: target, coreMask: coreMask)
        for i in 0..<(w * h) where !coreMask[i] {
            XCTAssertEqual(healed.red[i], target.red[i], accuracy: 0.0)
            XCTAssertEqual(healed.green[i], target.green[i], accuracy: 0.0)
            XCTAssertEqual(healed.blue[i], target.blue[i], accuracy: 0.0)
        }
        let psnr = maskPSNR(healed, target, mask: coreMask)
        XCTAssertGreaterThan(psnr, 40.0, "Dirichlet Poisson heal should eliminate constant donor exposure offset (got \(psnr) dB)")
    }

    func testIsHaloRefinedPreventsDoubleExpansionAndZeroCleanNeighborCollateral() async throws {
        let w = 96, h = 96
        let cleanROI = makeROI(width: w, height: h) { x, y in
            let v = 0.35 + 0.35 * Float(x + y) / Float(w + h)
            return (v, v * 0.99, v * 0.97)
        }
        var dirtyROI = cleanROI
        var mask = BitMask(width: w, height: h)
        for y in 44...52 {
            for x in 44...52 {
                if hypotf(Float(x) - 48, Float(y) - 48) <= 3.2 {
                    mask.set(x, y, true)
                    let i = y * w + x
                    dirtyROI.red[i] = 0.92; dirtyROI.green[i] = 0.91; dirtyROI.blue[i] = 0.90
                }
            }
        }
        let b = mask.boundingRect()!
        var local = BitMask(width: b.width, height: b.height)
        for y in 0..<b.height {
            for x in 0..<b.width where mask[b.x + x, b.y + y] {
                local.set(x, y, true)
            }
        }
        let candidate = DefectCandidate(
            type: .brightDust,
            confidence: 0.96,
            tier: .confirmed,
            bounds: b,
            area: local.setPixelCount,
            aspectRatio: 1.0,
            meanContrastSigma: 8.0,
            recommendedAlgorithm: .adaptive,
            isEnabled: true,
            localMask: local,
            isHaloRefined: true
        )

        var workBuf = makeBuffer16(from: dirtyROI)
        let dirtyBuf = workBuf
        let cleanBuf = makeBuffer16(from: cleanROI)
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.haloRefinementStrength = 0.85

        let res = try await RestorationRouter().restore(
            buffer: &workBuf,
            candidates: [candidate],
            settings: settings,
            profile: .mattePlastic
        )

        // When isHaloRefined == true, changedMask must strictly match candidate.localMask (0 outer collateral bloat)
        XCTAssertEqual(res.changedMask.setPixelCount, local.setPixelCount)
        let eval = try QualityEvaluator.evaluateRestoration(
            dirtyInput: dirtyBuf,
            restored: workBuf,
            cleanGroundTruth: cleanBuf,
            evaluationMask: mask,
            changedMask: res.changedMask
        )
        XCTAssertEqual(eval.outsideMaskDiffCount, 0)
        XCTAssertGreaterThan(eval.psnr16Bit, 48.0)
    }

    func testDirectionalLayerInpainterZeroFakeGrainOnNoiseFreeGradient() {
        let w = 64, h = 64
        let clean = makeROI(width: w, height: h) { x, y in
            let ridge = 0.055 * sinf(Float(y) / 5.5 * 2.0 * .pi)
            let v = 0.25 + 0.18 * (Float(x) / Float(w)) + ridge
            return (v, v, v)
        }
        var dirty = clean
        var mask = [Bool](repeating: false, count: w * h)
        for y in 28...36 {
            for x in 28...36 {
                if hypotf(Float(x) - 32.0, Float(y) - 32.0) <= 3.0 {
                    let i = y * w + x
                    mask[i] = true
                    dirty.red[i] = 0.90; dirty.green[i] = 0.90; dirty.blue[i] = 0.90
                }
            }
        }
        let out = DirectionalLayerInpainter.inpaint(roi: dirty, mask: mask, layerAngleDeg: 0.0)
        let psnr = maskPSNR(out, clean, mask: mask)
        XCTAssertGreaterThan(psnr, 44.0, "Noise-free 0-deg ridge interpolation should exceed 44 dB without fake grain (got \(psnr) dB)")
    }

    func testSceneLinearFractionalBlendingMatchesPhysicalLinearExpectation() async throws {
        let w = 48, h = 48
        let cleanROI = makeROI(width: w, height: h) { _, _ in (0.5, 0.5, 0.5) }
        var dirtyROI = cleanROI
        var manual = BitMask(width: w, height: h)
        for y in 22...26 {
            for x in 22...26 {
                manual.set(x, y, true)
                let i = y * w + x
                dirtyROI.red[i] = 0.0; dirtyROI.green[i] = 0.0; dirtyROI.blue[i] = 0.0
            }
        }
        var workLin = makeBuffer16(from: dirtyROI)
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.linearLightRestoration = true
        settings.featherRadius = 0.0
        _ = try await RestorationRouter().restore(
            buffer: &workLin,
            candidates: [],
            manualMask: manual,
            settings: settings,
            profile: .mattePlastic,
            options: RestorationOptions(algorithmOverride: .harmonic, restorationIntensity: 0.5)
        )
        // Center pixel: 50% linear blend between black (lin 0.0) and grey (sRGB 0.5 -> lin 0.214041) = lin 0.10702 -> sRGB ~ 0.362
        let centerIdx = (24 * w + 24) * 3
        let outSRGB = Float(workLin.pixels[centerIdx]) / 65535.0
        XCTAssertEqual(outSRGB, 0.362, accuracy: 0.03, "Linear-light 50% blend should land near sRGB 0.362, not gamma 0.25")
    }
}
