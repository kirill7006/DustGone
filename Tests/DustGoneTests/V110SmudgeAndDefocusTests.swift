import CoreGraphics
@testable import DustGoneCore
import Foundation
import XCTest

final class V110SmudgeAndDefocusTests: XCTestCase {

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
        return mse > 1e-12 ? 10.0 * log10(1.0 / mse) : 99.0
    }

    // MARK: - 1. Quadrant-Uniformity Defocus Sigma & Skirt Refinement

    func testEstimateEffectiveDefocusSigmaDistinguishesIsotropicBlurFromCrispAndAsymmetricEdges() {
        let w = 64, h = 64, cx = 32, cy = 32

        // 1a. Isotropic defocused bright speck (effSigma ~ 2.6)
        var defTarget = [Bool](repeating: false, count: w * h)
        let defROI = makeROI(width: w, height: h) { x, y in
            let d2 = Float((x - cx) * (x - cx) + (y - cy) * (y - cy))
            let a = 0.72 * expf(-0.5 * d2 / (2.6 * 2.6))
            if d2 <= 9.0 { defTarget[y * w + x] = true }
            let bg: Float = 0.25 + 0.001 * Float(x)
            let v = bg * (1.0 - a) + 0.90 * a
            return (v, v, v)
        }
        let defSigma = HaloRefiner.estimateEffectiveDefocusSigma(roi: defROI, targetMask: defTarget)
        XCTAssertGreaterThan(defSigma, 1.45, "Isotropic defocused speck should report effective sigma > 1.45")

        let refined = HaloRefiner.refineCandidateMask(
            roi: defROI,
            targetMask: defTarget,
            haloRefinementStrength: 0.85,
            featherRadius: 0.0,
            localDefocusSigma: defSigma,
            defectType: .brightDust
        )
        XCTAssertGreaterThan(refined.addedHaloPixelCount, 12, "Soft defocus refinement should capture PSF skirt pixels")

        // 1b. Crisp sharp speck (no optical skirt)
        var sharpTarget = [Bool](repeating: false, count: w * h)
        let sharpROI = makeROI(width: w, height: h) { x, y in
            let d2 = Float((x - cx) * (x - cx) + (y - cy) * (y - cy))
            if d2 <= 9.0 {
                sharpTarget[y * w + x] = true
                return (0.88, 0.88, 0.88)
            }
            return (0.28, 0.28, 0.28)
        }
        let sharpSigma = HaloRefiner.estimateEffectiveDefocusSigma(roi: sharpROI, targetMask: sharpTarget)
        XCTAssertLessThanOrEqual(sharpSigma, 1.05, "Crisp step speck must stay at <= 1.05 sigma")

        // 1c. Asymmetric 1-sided chamfer ramp adjacent to core must be rejected by 4-quadrant check
        var asymTarget = [Bool](repeating: false, count: w * h)
        let asymROI = makeROI(width: w, height: h) { x, y in
            let d2 = Float((x - cx) * (x - cx) + (y - cy) * (y - cy))
            if d2 <= 9.0 {
                asymTarget[y * w + x] = true
                return (0.86, 0.86, 0.86)
            }
            // Bright glow only on +x right quadrant, flat on left/top/bottom
            if x > cx && d2 <= 64.0 {
                let fall = expf(-0.3 * Float(x - cx))
                let v = 0.28 + 0.45 * fall
                return (v, v, v)
            }
            return (0.28, 0.28, 0.28)
        }
        let asymSigma = HaloRefiner.estimateEffectiveDefocusSigma(roi: asymROI, targetMask: asymTarget)
        XCTAssertLessThanOrEqual(asymSigma, 1.05, "One-sided chamfer glare must not mimic 2D PSF defocus")
    }

    // MARK: - 2. SmudgeInpainter Zero-Dome Laplace, Texture Preservation & Opaque Fallback

    func testSmudgeInpainterZeroDomeOvershootTextureRetentionAndOpaqueFallback() {
        let w = 88, h = 84, cx = 44, cy = 42

        // 2a. Large semi-transparent bright smudge whose mask stops partway down the skirt (no biharmonic dome!)
        var maskPartial = [Bool](repeating: false, count: w * h)
        let cleanSmooth = makeROI(width: w, height: h) { x, y in
            let base = 0.22 + 0.14 * Float(x) / Float(w) + 0.04 * Float(y) / Float(h)
            return (base, base, base)
        }
        let dirtySmooth = makeROI(width: w, height: h) { x, y in
            let base = cleanSmooth.red[y * w + x]
            let dx = Float(x - cx) / 18.0
            let dy = Float(y - cy) / 15.0
            let r2 = dx * dx + dy * dy
            let alpha = 0.22 * expf(-1.35 * r2)
            if r2 <= 0.65 { maskPartial[y * w + x] = true }
            let v = base * (1.0 - alpha) + 0.90 * alpha
            return (v, v, v)
        }
        let healedSmooth = SmudgeInpainter.inpaint(roi: dirtySmooth, mask: maskPartial)

        var maxBoundaryLuma: Float = 0
        var maxInteriorLuma: Float = 0
        var outsideDiffs = 0
        for i in 0..<(w * h) {
            if maskPartial[i] {
                if healedSmooth.red[i] > maxInteriorLuma { maxInteriorLuma = healedSmooth.red[i] }
            } else {
                if dirtySmooth.red[i] > maxBoundaryLuma { maxBoundaryLuma = dirtySmooth.red[i] }
                if healedSmooth.red[i] != dirtySmooth.red[i] ||
                   healedSmooth.green[i] != dirtySmooth.green[i] ||
                   healedSmooth.blue[i] != dirtySmooth.blue[i] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0, "SmudgeInpainter must leave !mask pixels bit-identical")
        XCTAssertLessThanOrEqual(
            maxInteriorLuma,
            maxBoundaryLuma + 0.012,
            "Pure-Laplace smudge restoration must obey Maximum Principle with zero interior dome overshoot"
        )
        XCTAssertGreaterThan(
            maskPSNR(healedSmooth, cleanSmooth, mask: maskPartial),
            maskPSNR(dirtySmooth, cleanSmooth, mask: maskPartial) + 5.0,
            "Even when mask stops partway down the smudge skirt, Laplace must improve PSNR by > +5 dB without interior dome overshoot"
        )

        var maskFull = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let dx = Float(x - cx) / 18.0
                let dy = Float(y - cy) / 15.0
                if dx * dx + dy * dy <= 2.2 { maskFull[y * w + x] = true }
            }
        }
        let healedFull = SmudgeInpainter.inpaint(roi: dirtySmooth, mask: maskFull)
        XCTAssertGreaterThan(maskPSNR(healedFull, cleanSmooth, mask: maskFull), 44.0, "Full smudge mask must restore > 44 dB")

        // 2b. Semi-transparent dark oil smudge over textured micro-pattern preserves surface ripples
        var maskTex = [Bool](repeating: false, count: w * h)
        let cleanTex = makeROI(width: w, height: h) { x, y in
            let tex = 0.022 * sinf(Float(x) * 0.75) * cosf(Float(y) * 0.72)
            let v = 0.48 + 0.06 * Float(x) / Float(w) + tex
            return (v, v, v)
        }
        let dirtyTex = makeROI(width: w, height: h) { x, y in
            let base = cleanTex.red[y * w + x]
            let dx = Float(x - cx) / 17.0
            let dy = Float(y - cy) / 14.0
            let r2 = dx * dx + dy * dy
            let alpha = 0.16 * expf(-1.35 * r2)
            if r2 <= 0.85 { maskTex[y * w + x] = true }
            let v = base * (1.0 - alpha) + 0.05 * alpha
            return (v, v, v)
        }
        let healedTex = SmudgeInpainter.inpaint(roi: dirtyTex, mask: maskTex)
        var cleanMean = 0.0, healedMean = 0.0
        var nTex = 0
        for i in 0..<(w * h) where maskTex[i] {
            cleanMean += Double(cleanTex.red[i])
            healedMean += Double(healedTex.red[i])
            nTex += 1
        }
        cleanMean /= Double(max(1, nTex))
        healedMean /= Double(max(1, nTex))
        var num = 0.0, denC = 0.0, denH = 0.0
        for i in 0..<(w * h) where maskTex[i] {
            let dc = Double(cleanTex.red[i]) - cleanMean
            let dh = Double(healedTex.red[i]) - healedMean
            num += dc * dh
            denC += dc * dc
            denH += dh * dh
        }
        let corr = num / sqrt(max(1e-12, denC * denH))
        XCTAssertGreaterThan(corr, 0.75, "Semi-transparent SmudgeInpainter must preserve underlying micro-texture")

        // 2c. Opaque blotch triggers PatchTexture fallback and clears foreign blotch cleanly
        var maskOpaque = [Bool](repeating: false, count: w * h)
        let dirtyOpaque = makeROI(width: w, height: h) { x, y in
            let d2 = Float((x - cx) * (x - cx) + (y - cy) * (y - cy))
            if d2 <= 100.0 {
                maskOpaque[y * w + x] = true
                return (0.04, 0.04, 0.04)
            }
            return (cleanTex.red[y * w + x], cleanTex.green[y * w + x], cleanTex.blue[y * w + x])
        }
        let healedOpaque = SmudgeInpainter.inpaint(roi: dirtyOpaque, mask: maskOpaque)
        XCTAssertGreaterThan(
            maskPSNR(healedOpaque, cleanTex, mask: maskOpaque),
            maskPSNR(dirtyOpaque, cleanTex, mask: maskOpaque) + 10.0,
            "Opaque fallback must erase high-contrast foreign blotch"
        )
    }

    // MARK: - 3. Compact Defocused Specks Classification & End-to-End 16-Bit Pipeline

    func testDefocusedSpeckClassifiedAsDustNotHairAndRestoredWithZeroOutsideDiffs() async throws {
        let w = 256, h = 256
        let cleanROI = makeROI(width: w, height: h) { x, y in
            let v = 0.25 + 0.12 * Float(x) / Float(w) + 0.05 * Float(y) / Float(h)
            return (v, v * 0.99, v * 0.97)
        }
        let cx: Float = 128, cy: Float = 128
        let effSig: Float = 2.35
        var gtMask = [Bool](repeating: false, count: w * h)
        let dirtyROI = makeROI(width: w, height: h) { x, y in
            let dx = Float(x) - cx
            let dy = Float(y) - cy
            let d2 = dx * dx + dy * dy
            let a = 0.72 * expf(-0.5 * d2 / (effSig * effSig))
            if a >= 0.04 { gtMask[y * w + x] = true }
            let idx = y * w + x
            return (
                cleanROI.red[idx] * (1.0 - a) + 0.92 * a,
                cleanROI.green[idx] * (1.0 - a) + 0.91 * a,
                cleanROI.blue[idx] * (1.0 - a) + 0.89 * a
            )
        }

        let p3 = CGColorSpace(name: CGColorSpace.displayP3) ?? ColorSpaceManager.sRGB
        let buf = makeBuffer16(from: dirtyROI, colorSpace: p3)
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.detectorBackend = .classicalPhysics
        settings.autoIsolateSubject = false
        settings.autoDetectMaterialZones = false
        settings.smartAutoForeground = false

        let session = RetouchSession(buffer: buf, profile: .mattePlastic, mode: .automatic, settings: settings)
        let det = try await session.detect(includeProtectionMaps: false)
        XCTAssertEqual(det.candidates.count, 1)
        XCTAssertEqual(det.candidates.first?.type, .brightDust, "Compact round defocused speck must classify as .brightDust, not .hairOrLint")

        let rest = try await session.restore()
        let work = await session.workingBuffer
        let orig = await session.originalBuffer
        XCTAssertEqual(work.colorSpace.name, p3.name)

        var outsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !rest.changedMask[x, y] {
                let p = (y * w + x) * 3
                if work.pixels[p] != orig.pixels[p] ||
                   work.pixels[p + 1] != orig.pixels[p + 1] ||
                   work.pixels[p + 2] != orig.pixels[p + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0)

        let restoredROI = work.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        XCTAssertGreaterThan(maskPSNR(restoredROI, cleanROI, mask: gtMask), 42.0)
    }

    // MARK: - 4. Smudge End-to-End Toggle & Clutter Veto Hard-Negative Safety

    func testSmudgeDetectionEndToEndToggleAndClutterVetoZeroFP() async throws {
        let w = 256, h = 256
        let cleanROI = makeROI(width: w, height: h) { x, y in
            let v = 0.56 + 0.08 * Float(x) / Float(w) - 0.04 * Float(y) / Float(h)
            return (v, v, v)
        }
        let cx: Float = 128, cy: Float = 128
        var gtMask = [Bool](repeating: false, count: w * h)
        let dirtyROI = makeROI(width: w, height: h) { x, y in
            let u = (Float(x) - cx) / 18.0
            let v = (Float(y) - cy) / 14.0
            let a = 0.14 * expf(-1.35 * (u * u + v * v))
            let i = y * w + x
            if a >= 0.012 { gtMask[i] = true }
            let lum = cleanROI.red[i] * (1.0 - a) + 0.06 * a
            return (lum, lum, lum)
        }

        let buf = makeBuffer16(from: dirtyROI)
        var enabledSettings = MaterialProfile.autoMaterial.defaultSettings
        enabledSettings.detectorBackend = .classicalPhysics
        enabledSettings.smudgeSensitivity = 0.65
        enabledSettings.smartAutoForeground = false
        let s1 = RetouchSession(buffer: buf, profile: .autoMaterial, mode: .automatic, settings: enabledSettings)
        let det1 = try await s1.detect(includeProtectionMaps: false)
        XCTAssertGreaterThanOrEqual(det1.candidates.count, 1, "Semi-transparent dark oil smudge must be detected")

        let rest1 = try await s1.restore()
        let work1 = await s1.workingBuffer
        let orig1 = await s1.originalBuffer
        var outsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !rest1.changedMask[x, y] {
                let p = (y * w + x) * 3
                if work1.pixels[p] != orig1.pixels[p] ||
                   work1.pixels[p + 1] != orig1.pixels[p + 1] ||
                   work1.pixels[p + 2] != orig1.pixels[p + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0)
        let restoredROI = work1.extractFloat32ROI(rect: PixelRect(x: 0, y: 0, width: w, height: h))
        XCTAssertGreaterThan(maskPSNR(restoredROI, cleanROI, mask: gtMask), 40.0)

        // Setting smudgeSensitivity = 0 disables smudge specialized detection
        var disabledSettings = enabledSettings
        disabledSettings.smudgeSensitivity = 0.0
        let count = w * h
        let lStar = [Float](repeating: 0.55, count: count)
        let zeroAB = [Float](repeating: 0.0, count: count)
        let zeroSmudgeOut = SpecializedDetectors.detectSmudges(
            lStar: lStar, aStar: zeroAB, bStar: zeroAB, width: w, height: h, smudgeSensitivity: disabledSettings.smudgeSensitivity
        )
        XCTAssertEqual(zeroSmudgeOut.smudgeMask.setPixelCount, 0)
        XCTAssertEqual(zeroSmudgeOut.smudgeUncertainMask.setPixelCount, 0)

        // Clean specular dome & cluttered grid must produce 0 smudge FPs
        var domeL = [Float](repeating: 0, count: count)
        for y in 0..<h {
            for x in 0..<w {
                let dx = (Float(x) - 128.0) / 55.0
                let dy = (Float(y) - 128.0) / 55.0
                domeL[y * w + x] = 0.30 + 0.38 * expf(-(dx * dx + dy * dy))
            }
        }
        let domeOut = SpecializedDetectors.detectSmudges(
            lStar: domeL, aStar: zeroAB, bStar: zeroAB, width: w, height: h, smudgeSensitivity: 0.65
        )
        XCTAssertEqual(domeOut.smudgeMask.setPixelCount, 0, "Clean smooth specular dome must produce 0 smudge FPs")
        XCTAssertEqual(domeOut.smudgeUncertainMask.setPixelCount, 0)

        // Cluttered grid (> 6 multi-blob waves) discarded cleanly by per-tile clutter veto
        var clutterL = [Float](repeating: 0, count: count)
        for y in 0..<h {
            for x in 0..<w {
                clutterL[y * w + x] = 0.50 + 0.07 * sinf(Float(x) * 0.14) * sinf(Float(y) * 0.14)
            }
        }
        let clutterOut = SpecializedDetectors.detectSmudges(
            lStar: clutterL, aStar: zeroAB, bStar: zeroAB, width: w, height: h, smudgeSensitivity: 0.65
        )
        XCTAssertEqual(clutterOut.smudgeMask.setPixelCount, 0, "Dense multi-blob wood/wave clutter must trigger tile veto")
    }
}
