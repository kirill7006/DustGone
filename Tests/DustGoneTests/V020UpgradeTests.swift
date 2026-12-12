import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class V020UpgradeTests: XCTestCase {

    // MARK: - Helpers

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

    // MARK: - 1. DustPatchClassifier

    func testDustPatchClassifierDualScaleMedoidAndFallbackGuards() {
        XCTAssertEqual(ProposalFeatureVector.featureCount, 16)
        XCTAssertEqual(ProposalFeatureVector.featureNames.count, 16)

        // Build a C-shaped curved hair in a 220x220 buffer whose bounding-box center is empty background
        let w = 220, h = 220
        var buf = makeBuffer16(width: w, height: h) { x, y in
            let v = 0.42 + 0.05 * Float(x) / Float(w)
            return (v, v, v)
        }
        var px = buf.pixels
        let bounds = PixelRect(x: 80, y: 80, width: 44, height: 44)
        var localMask = BitMask(width: bounds.width, height: bounds.height)
        for deg in stride(from: -110.0, through: 110.0, by: 2.0) {
            let rad = Float(deg * .pi / 180.0)
            let cx = 22.0 + 18.0 * cosf(rad)
            let cy = 22.0 + 18.0 * sinf(rad)
            for dy in -1...1 {
                for dx in -1...1 {
                    let lx = Int(roundf(cx)) + dx
                    let ly = Int(roundf(cy)) + dy
                    if lx >= 0, lx < bounds.width, ly >= 0, ly < bounds.height {
                        localMask.set(lx, ly, true)
                        let gx = bounds.x + lx
                        let gy = bounds.y + ly
                        let idx = (gy * w + gx) * 3
                        px[idx] = 60000
                        px[idx + 1] = 60000
                        px[idx + 2] = 60000
                    }
                }
            }
        }
        buf = ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: px, colorSpace: ColorSpaceManager.sRGB)

        let patch = DustPatchClassifier.extractDualScalePatch(from: buf, bounds: bounds, localMask: localMask)
        XCTAssertEqual(patch.count, 8 * 64 * 64)
        XCTAssertTrue(patch.allSatisfy { $0.isFinite })

        // Verify medoid centering placed foreground mask pixels at patch center (32, 32)
        let plane = 64 * 64
        let centerMaskVal = patch[3 * plane + 32 * 64 + 32]
        XCTAssertGreaterThan(centerMaskVal, 0.5, "Medoid centering must snap curved hair center onto foreground pixel")

        // Verify channel 7 (3x Scharr gradient) and 1x residual (channels 0..2) are active
        let maxAbsRes = (0..<plane).map { abs(patch[$0]) }.max() ?? 0
        XCTAssertGreaterThan(maxAbsRes, 0.15)
        let maxGrad3x = (0..<plane).map { patch[7 * plane + $0] }.max() ?? 0
        XCTAssertGreaterThan(maxGrad3x, 0.01)

        // Fallback classifier semantic rejection on hard negative feature vectors
        let textFeats = ProposalFeatureVector(
            logArea: 0.4, aspectRatio: 0.5, circularity: 0.3, skeletonLength: 0.4, meanWidth: 0.1,
            zScore: 0.5, rawContrast: 0.25, chromaContrast: 0.0, bilateralSymmetry: 0.2,
            edgeOverlap: 0.1, textOverlap: 0.72, textureCoherence: 0.1, textureAlignmentCos: 0.1,
            specularOverlap: 0.0, edgeBandOverlap: 0.1, localNoise: 0.1
        ).values
        let textProp = ProposalDumpItem(
            candidateIndex: 0, bounds: PixelRect(x: 10, y: 10, width: 12, height: 12), area: 35,
            stage1Type: .brightDust, features: textFeats, patch8x64x64: patch,
            stage1Confidence: 0.65, stage1SemanticGuess: .brightDust
        )
        let textPred = DustPatchClassifier.fallbackClassify(proposal: textProp, settings: MaterialProfile.mattePlastic.defaultSettings)
        XCTAssertFalse(textPred.isDefect)
        XCTAssertEqual(textPred.semanticClass, .textLogoOrBarcode)

        let edgeFeats = ProposalFeatureVector(
            logArea: 0.5, aspectRatio: 0.6, circularity: 0.2, skeletonLength: 0.5, meanWidth: 0.12,
            zScore: 0.6, rawContrast: 0.15, chromaContrast: 0.0, bilateralSymmetry: 0.1,
            edgeOverlap: 0.65, textOverlap: 0.0, textureCoherence: 0.1, textureAlignmentCos: 0.1,
            specularOverlap: 0.0, edgeBandOverlap: 0.8, localNoise: 0.1
        ).values
        let edgeProp = ProposalDumpItem(
            candidateIndex: 1, bounds: PixelRect(x: 10, y: 10, width: 30, height: 4), area: 60,
            stage1Type: .brightDust, features: edgeFeats, patch8x64x64: patch,
            stage1Confidence: 0.65, stage1SemanticGuess: .brightDust
        )
        let edgePred = DustPatchClassifier.fallbackClassify(proposal: edgeProp, settings: MaterialProfile.glossyPlastic.defaultSettings)
        XCTAssertFalse(edgePred.isDefect)
        XCTAssertEqual(edgePred.semanticClass, .structuralEdgeOrBevel)

        // Core ML batched classification check (if model is present)
        if DustPatchClassifier.isCoreMLAvailable() {
            let dustFeats = ProposalFeatureVector(
                logArea: 0.45, aspectRatio: 0.35, circularity: 0.6, skeletonLength: 0.45, meanWidth: 0.1,
                zScore: 0.75, rawContrast: 0.35, chromaContrast: 0.02, bilateralSymmetry: 0.6,
                edgeOverlap: 0.02, textOverlap: 0.0, textureCoherence: 0.05, textureAlignmentCos: 0.1,
                specularOverlap: 0.0, edgeBandOverlap: 0.05, localNoise: 0.08
            ).values
            let hairProp = ProposalDumpItem(
                candidateIndex: 2, bounds: bounds, area: localMask.setPixelCount,
                stage1Type: .hairOrLint, features: dustFeats, patch8x64x64: patch,
                stage1Confidence: 0.90, stage1SemanticGuess: .hairOrLint
            )
            let preds = DustPatchClassifier.shared.classify(proposals: [hairProp], settings: MaterialProfile.mattePlastic.defaultSettings)
            XCTAssertEqual(preds.count, 1)
            XCTAssertTrue(preds[0].usedCoreML)
            XCTAssertEqual(preds[0].classProbabilities.count, 8)
            let probSum = preds[0].classProbabilities.reduce(0, +)
            XCTAssertEqual(probSum, 1.0, accuracy: 0.02)
            XCTAssertTrue(preds[0].isDefect)
        }
    }

    // MARK: - 2. HaloRefiner (Optical + USM Halo Capture + Edge/Text Stop)

    func testHaloRefinerCapturesOpticalAndUSMHaloWhileStoppingAtEdgeAndTextShields() {
        let w = 64, h = 64
        let cx: Float = 32, cy: Float = 32
        var targetMask = [Bool](repeating: false, count: w * h)
        var edgeShield = [Float](repeating: 0, count: w * h)
        var textShield = [Float](repeating: 0, count: w * h)

        let roi = makeROI(width: w, height: h) { x, y in
            let bg = 0.40 + 0.06 * Float(x) / Float(w)
            let d = hypot(Float(x) - cx, Float(y) - cy)
            // Bright dust core + decaying Gaussian optical PSF halo + opposite-polarity USM ring at r in [3.2, 5.2]
            let psf = 0.34 * exp(-(d * d) / (2.0 * 2.1 * 2.1))
            let usmRing: Float = (d >= 3.2 && d <= 5.2) ? -0.045 * exp(-powf(d - 4.0, 2) / 0.6) : 0.0
            let v = min(max(bg + psf + usmRing, 0), 1)
            return (v, v, v)
        }

        // Seed only tight inner core r <= 2.0, and place edgeShield at x >= 36, textShield at y <= 28
        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                if hypot(Float(x) - cx, Float(y) - cy) <= 2.0 {
                    targetMask[idx] = true
                }
                if x >= 36 { edgeShield[idx] = 0.90 }
                if y <= 28 { textShield[idx] = 0.90 }
            }
        }

        let refined = HaloRefiner.refineCandidateMask(
            roi: roi,
            targetMask: targetMask,
            edgeShield: edgeShield,
            textShield: textShield,
            haloRefinementStrength: 0.85,
            featherRadius: 1.75
        )

        XCTAssertGreaterThan(refined.addedHaloPixelCount, 0, "HaloRefiner should capture decaying PSF halo and USM ring pixels")
        for y in 0..<h {
            for x in 0..<w {
                let idx = y * w + x
                if x >= 36 || y <= 28 {
                    XCTAssertFalse(refined.coreBoolMask[idx], "HaloRefiner must strictly stop at edge/text shields")
                    XCTAssertEqual(refined.featherAlpha[idx], 0.0, accuracy: 1e-6, "Feather alpha must not bleed across shields")
                }
                if targetMask[idx] {
                    XCTAssertEqual(refined.featherAlpha[idx], 1.0, accuracy: 1e-6)
                }
            }
        }
    }

    // MARK: - 3. ColorSpaceManager Analytical Linearize / Delinearize

    func testColorSpaceManagerAnalyticalLinearizeDelinearizeRoundTripAndPhysicalCurves() {
        let spaces: [(CGColorSpace, Float, Float)] = [
            (ColorSpaceManager.sRGB, 0.5, 0.21404114),
            (ColorSpaceManager.displayP3, 0.5, 0.21404114),
            (ColorSpaceManager.adobeRGB1998, 0.5, powf(0.5, 563.0 / 256.0)),
            (ColorSpaceManager.proPhotoRGB, 0.5, powf(0.5, 1.8))
        ]

        for (cs, testVal, expectedLin) in spaces {
            let samples: [Float] = [-0.08, 0.0, 0.015, 0.04, testVal, 0.85, 1.0, 1.15]
            let roi = PlanarFloatROI(
                rect: PixelRect(x: 0, y: 0, width: samples.count, height: 1),
                red: samples,
                green: samples.map { $0 * 0.9 },
                blue: samples.map { $0 * 0.8 }
            )

            let lin = ColorSpaceManager.linearizeROI(roi, colorSpace: cs)
            XCTAssertEqual(lin.red[4], expectedLin, accuracy: 1e-5, "Physical linear curve mismatch for \(cs)")

            let roundTrip = ColorSpaceManager.delinearizeROI(lin, colorSpace: cs)
            for i in 0..<samples.count {
                XCTAssertEqual(roundTrip.red[i], roi.red[i], accuracy: 1e-5)
                XCTAssertEqual(roundTrip.green[i], roi.green[i], accuracy: 1e-5)
                XCTAssertEqual(roundTrip.blue[i], roi.blue[i], accuracy: 1e-5)
            }

            // In-place variant must match value-returning variant
            var inPlace = roi
            ColorSpaceManager.linearizeInPlace(&inPlace, colorSpace: cs)
            for i in 0..<samples.count {
                XCTAssertEqual(inPlace.red[i], lin.red[i], accuracy: 1e-6)
            }
            ColorSpaceManager.delinearizeInPlace(&inPlace, colorSpace: cs)
            for i in 0..<samples.count {
                XCTAssertEqual(inPlace.red[i], roi.red[i], accuracy: 1e-5)
            }
        }
    }

    // MARK: - 4. PoissonBlender (Ramp Continuity & Separated Blend)

    func testPoissonBlenderGradientDomainBlendAndBitExactBoundary() {
        let w = 48, h = 48
        var mask = [Bool](repeating: false, count: w * h)
        for y in 16..<32 {
            for x in 16..<32 {
                mask[y * w + x] = true
            }
        }

        // Clean steep illumination ramp + high-frequency grain
        let clean = makeROI(width: w, height: h) { x, y in
            let ramp = 0.25 + 0.50 * Float(x) / Float(w) + 0.15 * Float(y) / Float(h)
            let hf = 0.015 * sinf(Float(x) * 1.1) * cosf(Float(y) * 1.1)
            let v = ramp + hf
            return (v, v * 0.98, v * 0.95)
        }

        // Smooth base matches clean ramp; hfDetail carries clean HF + a +0.14 interior DC bias that blendSeparated must eliminate
        let smoothBase = makeROI(width: w, height: h) { x, y in
            let ramp = 0.25 + 0.50 * Float(x) / Float(w) + 0.15 * Float(y) / Float(h)
            return (ramp, ramp * 0.98, ramp * 0.95)
        }

        let hfDetail = makeROI(width: w, height: h) { x, y in
            let idx = y * w + x
            let hf = 0.015 * sinf(Float(x) * 1.1) * cosf(Float(y) * 1.1)
            let bias: Float = mask[idx] ? 0.14 : 0.0
            return (hf + bias, (hf + bias) * 0.98, (hf + bias) * 0.95)
        }

        let blended = PoissonBlender.blend(base: smoothBase, hfDetail: hfDetail, coreMask: mask)
        let sepBlended = PoissonBlender.blendSeparated(
            smoothBase: smoothBase,
            hfDetail: hfDetail,
            boundaryROI: clean,
            coreMask: mask,
            lambda: 0.01
        )

        // Exact invariance outside coreMask
        for i in 0..<(w * h) where !mask[i] {
            XCTAssertEqual(blended.red[i], smoothBase.red[i])
            XCTAssertEqual(sepBlended.red[i], clean.red[i])
        }

        // Screened Poisson zero-means interior HF bias and matches clean ramp + HF smoothly
        let psnrSep = psnrInsideMask(restored: sepBlended, groundTruth: clean, mask: mask)
        XCTAssertGreaterThanOrEqual(psnrSep, 34.0, "blendSeparated should remove interior DC bias via Dirichlet boundary")
    }

    // MARK: - 5. SensorNoiseModel

    func testSensorNoiseModelFitAndVarianceCappedSynthesis() {
        let w = 80, h = 80
        var mask = [Bool](repeating: false, count: w * h)
        for y in 28..<52 {
            for x in 28..<52 {
                mask[y * w + x] = true
            }
        }

        // Synthesize intensity ramp with deterministic Poisson-Gaussian noise (a = 0.0005, b = 0.00005)
        let aTrue: Float = 0.0005
        let bTrue: Float = 0.00005
        let noisy = makeROI(width: w, height: h) { x, y in
            let base = 0.10 + 0.75 * Float(x) / Float(w)
            let sd = sqrtf(aTrue * base + bTrue)
            let hVal = sinf(Float(x * 13 + y * 37)) * 43758.5453
            let u1 = max(1e-5, abs(hVal - floorf(hVal)))
            let hVal2 = sinf(Float(x * 29 + y * 17 + 7)) * 24634.6345
            let u2 = abs(hVal2 - floorf(hVal2))
            let gauss = sqrtf(-2.0 * logf(u1)) * cosf(2.0 * .pi * u2)
            let v = min(max(base + sd * gauss, 0), 1)
            return (v, v, v)
        }

        let params = SensorNoiseModel.fit(roi: noisy, mask: mask)
        XCTAssertGreaterThan(params.sampleCount, 100)
        XCTAssertGreaterThan(params.stdDev(atIntensity: 0.75), 0.005)
        XCTAssertGreaterThanOrEqual(params.stdDev(atIntensity: 0.80), params.stdDev(atIntensity: 0.15))

        // Build smooth noiseless interior inside mask, then synthesize deficit noise
        let smoothFilled = makeROI(width: w, height: h) { x, y in
            let idx = y * w + x
            if mask[idx] {
                let base = 0.10 + 0.75 * Float(x) / Float(w)
                return (base, base, base)
            }
            return (noisy.red[idx], noisy.green[idx], noisy.blue[idx])
        }

        let renoised = SensorNoiseModel.synthesizeDeficitNoise(
            restored: smoothFilled,
            mask: mask,
            model: params,
            seed: 4242
        )

        var interiorDiffSum: Float = 0
        for i in 0..<(w * h) {
            if !mask[i] {
                XCTAssertEqual(renoised.red[i], smoothFilled.red[i])
            } else {
                interiorDiffSum += fabsf(renoised.red[i] - smoothFilled.red[i])
            }
        }
        XCTAssertGreaterThan(interiorDiffSum, 0.1, "synthesizeDeficitNoise should restore sensor grain inside smooth mask")

        // Noiseless synthetic gradients (zero noise parameters) must return unchanged
        let zeroModel = SensorNoiseModel.NoiseParameters(shotGainA: 0, readFloorB: 0)
        let unchanged = SensorNoiseModel.synthesizeDeficitNoise(restored: smoothFilled, mask: mask, model: zeroModel, seed: 1)
        XCTAssertEqual(unchanged.red, smoothFilled.red)
    }

    // MARK: - 6. Curved-Edge DirectionalInpainter

    func testDirectionalInpainterTracksCurvedConcentricArcs() {
        let w = 80, h = 80
        let clean = makeROI(width: w, height: h) { x, y in
            let r = hypot(Float(x) + 12.0, Float(y) + 12.0)
            let arc = 0.095 * sinf(r * 0.85)
            let v = 0.48 + 0.08 * Float(x) / Float(w) + arc
            return (v, v * 0.99, v * 0.97)
        }

        // Wider hair crossing curved concentric ridges (~7.4px period) where isotropic fill blurs ridges
        var mask = [Bool](repeating: false, count: w * h)
        var dirtyR = clean.red
        var dirtyG = clean.green
        var dirtyB = clean.blue
        for s in 0...90 {
            let t = Float(s) / 90.0
            let fx = 22.0 + t * 34.0
            let fy = 54.0 - t * 30.0
            for y in max(0, Int(fy - 3))...min(h - 1, Int(fy + 3)) {
                for x in max(0, Int(fx - 3))...min(w - 1, Int(fx + 3)) {
                    if hypot(Float(x) - fx, Float(y) - fy) <= 2.3 {
                        let idx = y * w + x
                        mask[idx] = true
                        dirtyR[idx] = 0.92
                        dirtyG[idx] = 0.92
                        dirtyB[idx] = 0.92
                    }
                }
            }
        }
        let dirty = PlanarFloatROI(rect: clean.rect, red: dirtyR, green: dirtyG, blue: dirtyB)

        let dirOut = DirectionalInpainter.inpaint(roi: dirty, mask: mask)
        let harmOut = HarmonicInpainter.inpaint(roi: dirty, mask: mask)

        for i in 0..<(w * h) where !mask[i] {
            XCTAssertEqual(dirOut.red[i], dirty.red[i])
        }

        let dirPSNR = psnrInsideMask(restored: dirOut, groundTruth: clean, mask: mask)
        let harmPSNR = psnrInsideMask(restored: harmOut, groundTruth: clean, mask: mask)
        XCTAssertGreaterThanOrEqual(dirPSNR, 26.0, "DirectionalInpainter curved streamline PSNR too low: \(dirPSNR)")
        XCTAssertGreaterThan(dirPSNR, harmPSNR + 1.5, "Curved-edge DirectionalInpainter (\(dirPSNR) dB) should beat isotropic Harmonic (\(harmPSNR) dB)")
    }
}
