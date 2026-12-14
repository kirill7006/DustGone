import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class RestorationTests: XCTestCase {

    // MARK: - Helpers

    private func makeCleanBuffer(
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

    private func stampDefectDisk(
        clean: ImageBuffer16,
        cx: Int,
        cy: Int,
        radius: Float,
        defectRGB: (Float, Float, Float)
    ) -> (dirty: ImageBuffer16, mask: BitMask, candidate: DefectCandidate) {
        let w = clean.width
        let h = clean.height
        var px = clean.pixels
        var mask = BitMask(width: w, height: h)
        let rCeil = Int(ceil(radius)) + 1
        var minX = w, maxX = -1, minY = h, maxY = -1

        for y in max(0, cy - rCeil)...min(h - 1, cy + rCeil) {
            for x in max(0, cx - rCeil)...min(w - 1, cx + rCeil) {
                let d = hypot(Float(x - cx), Float(y - cy))
                if d <= radius {
                    let idx = (y * w + x) * 3
                    px[idx] = UInt16(min(max(defectRGB.0, 0), 1) * 65535.0 + 0.5)
                    px[idx + 1] = UInt16(min(max(defectRGB.1, 0), 1) * 65535.0 + 0.5)
                    px[idx + 2] = UInt16(min(max(defectRGB.2, 0), 1) * 65535.0 + 0.5)
                    mask.set(x, y, true)
                    minX = min(minX, x)
                    maxX = max(maxX, x)
                    minY = min(minY, y)
                    maxY = max(maxY, y)
                }
            }
        }

        let bounds = PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
        var localMask = BitMask(width: bounds.width, height: bounds.height)
        for y in bounds.y..<bounds.maxY {
            for x in bounds.x..<bounds.maxX where mask[x, y] {
                localMask.set(x - bounds.x, y - bounds.y, true)
            }
        }

        let candidate = DefectCandidate(
            type: .brightDust,
            confidence: 0.95,
            tier: .confirmed,
            bounds: bounds,
            area: mask.setPixelCount,
            aspectRatio: 1.0,
            meanContrastSigma: 8.0,
            recommendedAlgorithm: .adaptive,
            isEnabled: true,
            localMask: localMask
        )

        let dirty = ImageBuffer16(
            width: w,
            height: h,
            sourceBitDepth: 16,
            pixels: px,
            colorSpace: clean.colorSpace,
            iccProfileData: clean.iccProfileData
        )
        return (dirty, mask, candidate)
    }

    private func stampHairLine(
        clean: ImageBuffer16,
        x0: Int, y0: Int,
        x1: Int, y1: Int,
        halfWidth: Float,
        defectRGB: (Float, Float, Float)
    ) -> (dirty: ImageBuffer16, mask: BitMask, candidate: DefectCandidate) {
        let w = clean.width
        let h = clean.height
        var px = clean.pixels
        var mask = BitMask(width: w, height: h)
        var minX = w, maxX = -1, minY = h, maxY = -1

        let steps = 160
        for s in 0...steps {
            let t = Float(s) / Float(steps)
            let fx = Float(x0) + t * Float(x1 - x0)
            let fy = Float(y0) + t * Float(y1 - y0)
            for y in max(0, Int(floor(fy - halfWidth - 1)))...min(h - 1, Int(ceil(fy + halfWidth + 1))) {
                for x in max(0, Int(floor(fx - halfWidth - 1)))...min(w - 1, Int(ceil(fx + halfWidth + 1))) {
                    if hypot(Float(x) - fx, Float(y) - fy) <= halfWidth {
                        let idx = (y * w + x) * 3
                        px[idx] = UInt16(min(max(defectRGB.0, 0), 1) * 65535.0 + 0.5)
                        px[idx + 1] = UInt16(min(max(defectRGB.1, 0), 1) * 65535.0 + 0.5)
                        px[idx + 2] = UInt16(min(max(defectRGB.2, 0), 1) * 65535.0 + 0.5)
                        mask.set(x, y, true)
                        minX = min(minX, x)
                        maxX = max(maxX, x)
                        minY = min(minY, y)
                        maxY = max(maxY, y)
                    }
                }
            }
        }

        let bounds = PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
        var localMask = BitMask(width: bounds.width, height: bounds.height)
        for y in bounds.y..<bounds.maxY {
            for x in bounds.x..<bounds.maxX where mask[x, y] {
                localMask.set(x - bounds.x, y - bounds.y, true)
            }
        }

        let longSide = Float(max(bounds.width, bounds.height))
        let shortSide = Float(max(1, min(bounds.width, bounds.height)))
        let candidate = DefectCandidate(
            type: .hairOrLint,
            confidence: 0.94,
            tier: .confirmed,
            bounds: bounds,
            area: mask.setPixelCount,
            aspectRatio: longSide / shortSide,
            meanContrastSigma: 7.5,
            recommendedAlgorithm: .directional,
            isEnabled: true,
            localMask: localMask
        )
        let dirty = ImageBuffer16(
            width: w,
            height: h,
            sourceBitDepth: 16,
            pixels: px,
            colorSpace: clean.colorSpace,
            iccProfileData: clean.iccProfileData
        )
        return (dirty, mask, candidate)
    }

    // MARK: - 1. Classical Algorithms on 16-Bit Smooth Gradients

    func testHarmonicTeleaNavierStokesDirectionalPatchOn16BitGradient() async throws {
        let w = 128, h = 128
        let clean = makeCleanBuffer(width: w, height: h, colorSpace: ColorSpaceManager.displayP3) { x, y in
            let r = 0.20 + 0.55 * Float(x) / Float(w)
            let g = 0.30 + 0.40 * Float(y) / Float(h)
            let b = 0.65 - 0.30 * Float(x) / Float(w)
            return (r, g, b)
        }

        let (dirty, gtMask, candidate) = stampDefectDisk(
            clean: clean,
            cx: 64,
            cy: 64,
            radius: 4.5,
            defectRGB: (0.98, 0.98, 0.98)
        )

        let algorithms: [RestorationAlgorithm] = [
            .harmonic,
            .directional,
            .frequencySelective,
            .telea,
            .navierStokes,
            .patchTexture,
            .adaptive
        ]

        let router = RestorationRouter()
        for algo in algorithms {
            var restored = dirty
            let res = try await router.restore(
                buffer: &restored,
                candidates: [candidate],
                settings: MaterialProfile.mattePlastic.defaultSettings,
                profile: .mattePlastic,
                options: RestorationOptions(allowML: false, algorithmOverride: algo == .adaptive ? nil : algo)
            )

            let report = try QualityEvaluator.evaluateRestoration(
                dirtyInput: dirty,
                restored: restored,
                cleanGroundTruth: clean,
                evaluationMask: gtMask,
                changedMask: res.changedMask
            )

            XCTAssertEqual(report.outsideMaskDiffCount, 0, "Bit-exact outside-mask invariance violated for \(algo)")
            XCTAssertTrue(report.isBitExactOutsideMask, "isBitExactOutsideMask must be true for \(algo)")
            XCTAssertTrue(report.bitDepthMatch, "16-bit depth must be preserved for \(algo)")
            XCTAssertTrue(report.iccProfileByteMatch, "Display P3 ICC bytes must be preserved for \(algo)")
            XCTAssertGreaterThanOrEqual(report.psnr16Bit, 36.0, "Low PSNR for \(algo): \(report.psnr16Bit)")
            XCTAssertGreaterThanOrEqual(report.ssimLocal, 0.94, "Low SSIM for \(algo): \(report.ssimLocal)")
            XCTAssertLessThanOrEqual(report.deltaE2000Mean, 2.0, "High Delta E 2000 for \(algo): \(report.deltaE2000Mean)")
        }
    }

    // MARK: - 2. Deep Shadows & Bright Highlights (16-bit precision)

    func testShadowAndHighlight16BitRestorationWithoutQuantizationOrClipping() async throws {
        let w = 160, h = 160
        // Top half: deep shadow [0.015 .. 0.045]; Bottom half: bright highlight [0.91 .. 0.97]
        let clean = makeCleanBuffer(width: w, height: h, colorSpace: ColorSpaceManager.adobeRGB1998) { x, y in
            if y < 80 {
                let s = 0.018 + 0.024 * Float(x) / Float(w) + 0.008 * Float(y) / 80.0
                return (s, s * 0.96, s * 1.04)
            } else {
                let hi = 0.915 + 0.045 * Float(x) / Float(w) + 0.015 * Float(y - 80) / 80.0
                return (hi, hi * 0.995, hi * 0.99)
            }
        }

        // Bright dust in deep shadow + dark dust in bright highlight
        let shadowStamp = stampDefectDisk(clean: clean, cx: 80, cy: 40, radius: 4.0, defectRGB: (0.45, 0.45, 0.45))
        let bothStamp = stampDefectDisk(clean: shadowStamp.dirty, cx: 80, cy: 120, radius: 4.0, defectRGB: (0.20, 0.20, 0.20))

        var combinedMask = shadowStamp.mask
        combinedMask.union(bothStamp.mask)

        var c1 = shadowStamp.candidate
        c1.recommendedAlgorithm = .harmonic
        var c2 = bothStamp.candidate
        c2.type = .darkDust
        c2.recommendedAlgorithm = .harmonic

        var restored = bothStamp.dirty
        let router = RestorationRouter()
        let res = try await router.restore(
            buffer: &restored,
            candidates: [c1, c2],
            settings: MaterialProfile.glossyPlastic.defaultSettings,
            profile: .glossyPlastic,
            options: RestorationOptions(allowML: false)
        )

        let report = try QualityEvaluator.evaluateRestoration(
            dirtyInput: bothStamp.dirty,
            restored: restored,
            cleanGroundTruth: clean,
            evaluationMask: combinedMask,
            changedMask: res.changedMask
        )

        XCTAssertEqual(report.outsideMaskDiffCount, 0)
        XCTAssertTrue(report.iccProfileByteMatch)
        XCTAssertGreaterThanOrEqual(report.psnr16Bit, 38.0, "Shadow/highlight 16-bit PSNR too low: \(report.psnr16Bit)")
        XCTAssertLessThanOrEqual(report.deltaE2000Mean, 1.5, "Shadow/highlight Delta E 2000 too high: \(report.deltaE2000Mean)")
    }

    // MARK: - 3. Directional Hair Restoration Across FDM Ridges

    func testDirectionalRestorationOnFDMLayerRidgesAndHair() async throws {
        let w = 160, h = 160
        let cleanFDM = makeCleanBuffer(width: w, height: h) { x, y in
            let ridge = 0.06 * sin(2.0 * Float.pi * Float(y) / 8.0)
            let base = 0.45 + 0.06 * Float(x) / Float(w) + ridge
            return (base, base * 0.98, base * 0.95)
        }

        let (dirty, gtMask, hairCandidate) = stampHairLine(
            clean: cleanFDM,
            x0: 68, y0: 36,
            x1: 92, y1: 124,
            halfWidth: 1.5,
            defectRGB: (0.10, 0.10, 0.10)
        )

        var restored = dirty
        let router = RestorationRouter()
        let res = try await router.restore(
            buffer: &restored,
            candidates: [hairCandidate],
            settings: MaterialProfile.fdmPrint.defaultSettings,
            profile: .fdmPrint,
            options: RestorationOptions(allowML: false)
        )

        XCTAssertEqual(res.algorithmsUsed[hairCandidate.id], .directional, "Hair on FDM surface must route to .directional")

        let report = try QualityEvaluator.evaluateRestoration(
            dirtyInput: dirty,
            restored: restored,
            cleanGroundTruth: cleanFDM,
            evaluationMask: gtMask,
            changedMask: res.changedMask
        )

        XCTAssertEqual(report.outsideMaskDiffCount, 0)
        XCTAssertGreaterThanOrEqual(report.psnr16Bit, 30.0, "Directional FDM hair PSNR too low: \(report.psnr16Bit)")
        XCTAssertGreaterThanOrEqual(report.ssimLocal, 0.85)
        XCTAssertLessThanOrEqual(report.deltaE2000Mean, 3.0)
    }

    // MARK: - 4. PatchTexture & Direct Inpainter API + Zero-Error ROI Invariance

    func testDirectInpaintersAndAdaptiveRoutingLargeDefectWithLaMaIfAvailable() async throws {
        let w = 160, h = 160
        let clean = makeCleanBuffer(width: w, height: h) { x, y in
            let grain = 0.015 * sin(Float(x) * 0.9) * cos(Float(y) * 0.85)
            let base = 0.50 + 0.10 * Float(x) / Float(w) + grain
            return (base, base * 0.97, base * 0.93)
        }

        let (dirty, gtMask, smallCandidate) = stampDefectDisk(
            clean: clean,
            cx: 80,
            cy: 80,
            radius: 3.5,
            defectRGB: (0.95, 0.95, 0.95)
        )

        // Direct ROI tests for all 5 classical inpainters
        let roiRect = PixelRect(x: 56, y: 56, width: 48, height: 48)
        let roi = dirty.extractFloat32ROI(rect: roiRect)
        var boolMask = [Bool](repeating: false, count: roiRect.area)
        for ly in 0..<roiRect.height {
            for lx in 0..<roiRect.width where gtMask[roiRect.x + lx, roiRect.y + ly] {
                boolMask[ly * roiRect.width + lx] = true
            }
        }

        let directResults: [PlanarFloatROI] = [
            HarmonicInpainter.inpaint(roi: roi, mask: boolMask),
            DirectionalInpainter.inpaint(roi: roi, mask: boolMask),
            TeleaInpainter.inpaint(roi: roi, mask: boolMask),
            NavierStokesInpainter.inpaint(roi: roi, mask: boolMask),
            PatchTextureInpainter.inpaint(roi: roi, mask: boolMask)
        ]

        for out in directResults {
            XCTAssertEqual(out.rect, roiRect)
            for i in 0..<roiRect.area where !boolMask[i] {
                XCTAssertEqual(out.red[i], roi.red[i], accuracy: 1e-6)
                XCTAssertEqual(out.green[i], roi.green[i], accuracy: 1e-6)
                XCTAssertEqual(out.blue[i], roi.blue[i], accuracy: 1e-6)
            }
        }

        // Verify adaptive routing picks .harmonic for micro-speck (area <= 36) or .telea for medium
        let router = RestorationRouter()
        var restoredClassical = dirty
        let resClassical = try await router.restore(
            buffer: &restoredClassical,
            candidates: [smallCandidate],
            settings: MaterialProfile.mattePlastic.defaultSettings,
            profile: .mattePlastic,
            options: RestorationOptions(allowML: false)
        )
        XCTAssertFalse(resClassical.usedLaMa)

        let reportClassical = try QualityEvaluator.evaluateRestoration(
            dirtyInput: dirty,
            restored: restoredClassical,
            cleanGroundTruth: clean,
            evaluationMask: gtMask,
            changedMask: resClassical.changedMask
        )
        XCTAssertEqual(reportClassical.outsideMaskDiffCount, 0)
        XCTAssertGreaterThanOrEqual(reportClassical.psnr16Bit, 32.0)

        // Optional Core ML LaMaFP32 check on large defect when model is present
        if LaMaInpainter.isModelAvailable() {
            let (dirtyLarge, largeMask, largeCandidate) = stampDefectDisk(
                clean: clean,
                cx: 80,
                cy: 80,
                radius: 19.0,
                defectRGB: (0.95, 0.95, 0.95)
            )
            var restoredML = dirtyLarge
            let resML = try await router.restore(
                buffer: &restoredML,
                candidates: [largeCandidate],
                settings: MaterialProfile.mattePlastic.defaultSettings,
                profile: .mattePlastic,
                options: RestorationOptions(allowML: true)
            )
            XCTAssertTrue(resML.usedLaMa, "Large defect (>900 px) with allowML=true should route to .lamaCoreML")
            let reportML = try QualityEvaluator.evaluateRestoration(
                dirtyInput: dirtyLarge,
                restored: restoredML,
                cleanGroundTruth: clean,
                evaluationMask: largeMask,
                changedMask: resML.changedMask
            )
            XCTAssertEqual(reportML.outsideMaskDiffCount, 0)
            XCTAssertGreaterThanOrEqual(reportML.psnr16Bit, 28.0)
            await LaMaInpainter.shared.unload()
        }
    }
}
