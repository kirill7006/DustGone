import Accelerate
import Foundation

/// Frequency-separated, texture-preserving Float32 inpainter for semi-transparent smudges,
/// finger oil, and soft haze spots in scene-linear space.
///
/// Reconstructs the clean low-frequency surface from stain-free `!mask` pixels using
/// `normalizedGaussianBlur` + `Telea` warm-start + Biharmonic PDE, extracts zero-dome
/// interior high-frequency micro-texture when underlying surface detail survives (`ratioHF`),
/// and finishes with `PoissonBlender.seamlessHeal`. Opaque blotches fall back to `PatchTexture`.
public enum SmudgeInpainter {

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        nearProtectedEdge: Bool = false,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h
        guard w >= 7, h >= 7, count > 0 else {
            return HarmonicInpainter.inpaint(roi: roi, mask: mask, useBiharmonicRefinement: true)
        }

        var maskCount = 0
        for v in mask where v { maskCount += 1 }
        guard maskCount > 0 else { return roi }

        let rEq = sqrtf(Float(maskCount) / Float.pi)
        let sigmaLF: Float = 2.4

        // 1. Stain-free low-pass base on known (`!mask`) pixels for Dirichlet boundaries.
        let lowKnownR = ROIOps.normalizedGaussianBlur(roi.red, mask: mask, width: w, height: h, sigma: sigmaLF)
        let lowKnownG = ROIOps.normalizedGaussianBlur(roi.green, mask: mask, width: w, height: h, sigma: sigmaLF)
        let lowKnownB = ROIOps.normalizedGaussianBlur(roi.blue, mask: mask, width: w, height: h, sigma: sigmaLF)

        // 2. Band-limited HF detail everywhere (small sigma keeps wide smudge domes small in `hf*`).
        let sigmaDetail: Float = 2.2
        let lowFullR = MorphologyEngine.gaussianBlur(roi.red, width: w, height: h, sigma: sigmaDetail)
        let lowFullG = MorphologyEngine.gaussianBlur(roi.green, width: w, height: h, sigma: sigmaDetail)
        let lowFullB = MorphologyEngine.gaussianBlur(roi.blue, width: w, height: h, sigma: sigmaDetail)

        var hfRawR = [Float](repeating: 0, count: count)
        var hfRawG = [Float](repeating: 0, count: count)
        var hfRawB = [Float](repeating: 0, count: count)
        for i in 0..<count {
            hfRawR[i] = roi.red[i] - lowFullR[i]
            hfRawG[i] = roi.green[i] - lowFullG[i]
            hfRawB[i] = roi.blue[i] - lowFullB[i]
        }

        // Subtract any leftover slow smudge dome inside `mask` by low-pass filtering `hfRaw` strictly over `mask` pixels.
        let notMask = mask.map { !$0 }
        let domeSigma: Float = min(7.0, max(4.5, 0.35 * rEq))
        let domeR = ROIOps.normalizedGaussianBlur(hfRawR, mask: notMask, width: w, height: h, sigma: domeSigma)
        let domeG = ROIOps.normalizedGaussianBlur(hfRawG, mask: notMask, width: w, height: h, sigma: domeSigma)
        let domeB = ROIOps.normalizedGaussianBlur(hfRawB, mask: notMask, width: w, height: h, sigma: domeSigma)

        var hfInR = [Float](repeating: 0, count: count)
        var hfInG = [Float](repeating: 0, count: count)
        var hfInB = [Float](repeating: 0, count: count)
        var hfOutR = [Float](repeating: 0, count: count)
        var hfOutG = [Float](repeating: 0, count: count)
        var hfOutB = [Float](repeating: 0, count: count)

        for i in 0..<count {
            if mask[i] {
                hfInR[i] = hfRawR[i] - domeR[i]
                hfInG[i] = hfRawG[i] - domeG[i]
                hfInB[i] = hfRawB[i] - domeB[i]
            } else {
                hfOutR[i] = roi.red[i] - lowKnownR[i]
                hfOutG[i] = roi.green[i] - lowKnownG[i]
                hfOutB[i] = roi.blue[i] - lowKnownB[i]
            }
        }

        // Measure HF micro-texture energy in clean annulus vs deep smudge interior
        let distOut = ROIOps.distanceToDefect(mask: mask, width: w, height: h)
        let distIn = ROIOps.distanceToKnown(mask: mask, width: w, height: h)
        let annulusOuter = min(Float(max(w, h)), max(12.0, rEq + 6.0))

        var outSqSum: Double = 0
        var outCnt = 0
        var inSqSum: Double = 0
        var inCnt = 0
        var allInSqSum: Double = 0
        var allInCnt = 0

        for i in 0..<count {
            if !mask[i] {
                if distOut[i] >= 1.5 && distOut[i] <= annulusOuter {
                    let hl = 0.2126 * hfOutR[i] + 0.7152 * hfOutG[i] + 0.0722 * hfOutB[i]
                    outSqSum += Double(hl * hl)
                    outCnt += 1
                }
            } else {
                let hl = 0.2126 * hfInR[i] + 0.7152 * hfInG[i] + 0.0722 * hfInB[i]
                allInSqSum += Double(hl * hl)
                allInCnt += 1
                if distIn[i] >= 1.8 {
                    inSqSum += Double(hl * hl)
                    inCnt += 1
                }
            }
        }

        let stdOut = outCnt > 0 ? sqrtf(Float(outSqSum / Double(outCnt))) : 0.0
        let stdIn = inCnt >= 12
            ? sqrtf(Float(inSqSum / Double(inCnt)))
            : (allInCnt > 0 ? sqrtf(Float(allInSqSum / Double(allInCnt))) : 0.0)
        let ratioHF = stdIn / max(stdOut, 1e-4)

        // Opaque or high-contrast foreign blotch inside mask: fall back to PatchTexture
        let isOpaqueForeign = (stdOut > 0.0022 && (ratioHF < 0.35 || stdIn > 1.85 * stdOut + 0.008))
            || (stdOut <= 0.0022 && stdIn > 0.015)
        if isOpaqueForeign {
            return PatchTextureInpainter.inpaint(
                roi: roi,
                mask: mask,
                patchRadius: 4,
                lowFreqSigma: 2.6,
                multiScale: true
            )
        }

        // 3. Smooth low-frequency restoration seeded by Telea + Biharmonic PDE (fast ramp convergence)
        let lowInput = PlanarFloatROI(rect: roi.rect, red: lowKnownR, green: lowKnownG, blue: lowKnownB)
        let lowRestored: PlanarFloatROI
        if nearProtectedEdge {
            lowRestored = FrequencySelectiveInpainter.inpaint(
                roi: lowInput,
                mask: mask,
                edgeShield: edgeShield,
                textShield: textShield
            )
        } else {
            lowRestored = HarmonicInpainter.inpaint(
                roi: lowInput,
                mask: mask,
                maxIterations: 420,
                tolerance: 3e-6,
                useBiharmonicRefinement: false
            )
        }

        // Smooth interior gain compensation when semi-transparent haze slightly attenuated underlying grain
        let extraGain = stdOut > 0.0022
            ? min(0.32, max(0.0, (1.0 / max(ratioHF, 0.72)) - 1.0))
            : 0.0

        var donorR = roi.red
        var donorG = roi.green
        var donorB = roi.blue
        for i in 0..<count where mask[i] {
            let d = distIn[i]
            let taper = min(1.0, max(0.0, (d - 0.5) / 2.5))
            let g = 1.0 + taper * extraGain
            donorR[i] = min(max(lowRestored.red[i] + g * hfInR[i], 0.0), 1.0)
            donorG[i] = min(max(lowRestored.green[i] + g * hfInG[i], 0.0), 1.0)
            donorB[i] = min(max(lowRestored.blue[i] + g * hfInB[i], 0.0), 1.0)
        }

        let donorROI = PlanarFloatROI(rect: roi.rect, red: donorR, green: donorG, blue: donorB)
        var healed = PoissonBlender.seamlessHeal(
            donor: donorROI,
            target: roi,
            coreMask: mask,
            mixedGradients: false,
            lambda: 0.012,
            maxIterations: 340,
            tolerance: 1e-5,
            clampMargin: 0.05
        )

        for i in 0..<count where !mask[i] {
            healed.red[i] = roi.red[i]
            healed.green[i] = roi.green[i]
            healed.blue[i] = roi.blue[i]
        }
        return healed
    }
}
