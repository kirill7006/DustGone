import Accelerate
import Foundation

/// Frequency-separated multi-scale patch synthesis inpainter in Float32 (v2).
/// Decomposes the clean ROI annulus into a smooth low-frequency base (restored via
/// Directional or multi-scale coarse-guided Harmonic PDE for seam-free 16-bit shading)
/// and high-frequency micro-texture (`I - G_sigma * I`, synthesized via gradient- and
/// phase-aligned `vDSP_distancesq` patch matching, Screened Poisson gradient-domain
/// blending via `PoissonBlender`, and Poisson-Gaussian deficit noise synthesis via
/// `SensorNoiseModel`).
public struct PatchTextureInpainter: Sendable {
    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        patchRadius: Int = 4,
        lowFreqSigma: Float = 2.6,
        multiScale: Bool = true
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        guard width >= 5, height >= 5 else {
            return TeleaInpainter.inpaint(roi: roi, mask: mask)
        }

        // Compute mask bounding box to decide whether 2-level coarse-to-fine pyramid helps.
        var minX = width, maxX = -1, minY = height, maxY = -1
        var maskCount = 0
        for y in 0..<height {
            let row = y * width
            for x in 0..<width where mask[row + x] {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
                maskCount += 1
            }
        }
        guard maskCount > 0 else { return roi }

        let maskW = maxX - minX + 1
        let maskH = maxY - minY + 1

        // Multi-scale coarse guidance for medium-to-large defects (>= 24 px in either dimension).
        var coarseGuidance: PlanarFloatROI?
        if multiScale && (maskW >= 24 || maskH >= 24) && width >= 28 && height >= 28 {
            coarseGuidance = computeCoarseGuidance(roi: roi, mask: mask, patchRadius: max(2, patchRadius - 1))
        }

        return inpaintSingleScale(
            roi: roi,
            coarseGuidance: coarseGuidance,
            mask: mask,
            patchRadius: patchRadius,
            lowFreqSigma: lowFreqSigma
        )
    }

    /// Synthesizes calibrated micro-texture from the clean annulus onto a pre-restored smooth
    /// base using Screened Poisson gradient blending and Poisson-Gaussian deficit noise.
    internal static func transferMicroTexture(
        baseRestored: PlanarFloatROI,
        originalROI: PlanarFloatROI,
        mask: [Bool],
        patchRadius: Int = 3,
        sigma: Float = 2.0
    ) -> PlanarFloatROI {
        let w = originalROI.rect.width
        let h = originalROI.rect.height
        let count = w * h
        guard w >= 9, h >= 9 else { return baseRestored }

        let stats = ROIOps.analyzeAnnulus(roi: originalROI, mask: mask, annulusRadius: 10)
        guard stats.highFreqStdDev > 3e-4 else {
            return baseRestored
        }

        let lowR = ROIOps.normalizedGaussianBlur(originalROI.red, mask: mask, width: w, height: h, sigma: sigma)
        let lowG = ROIOps.normalizedGaussianBlur(originalROI.green, mask: mask, width: w, height: h, sigma: sigma)
        let lowB = ROIOps.normalizedGaussianBlur(originalROI.blue, mask: mask, width: w, height: h, sigma: sigma)

        var hfR = [Float](repeating: 0, count: count)
        var hfG = [Float](repeating: 0, count: count)
        var hfB = [Float](repeating: 0, count: count)
        for i in 0..<count where !mask[i] {
            hfR[i] = originalROI.red[i] - lowR[i]
            hfG[i] = originalROI.green[i] - lowG[i]
            hfB[i] = originalROI.blue[i] - lowB[i]
        }

        let seed = UInt64(abs(originalROI.rect.x &* 73856093 ^ originalROI.rect.y &* 19349663))
        let (synthR, synthG, synthB) = synthesizeHighFrequencyPatches(
            hfR: hfR,
            hfG: hfG,
            hfB: hfB,
            mask: mask,
            width: w,
            height: h,
            patchRadius: patchRadius,
            seed: seed
        )

        var donorR = originalROI.red
        var donorG = originalROI.green
        var donorB = originalROI.blue
        for i in 0..<count where mask[i] {
            donorR[i] = baseRestored.red[i] + synthR[i]
            donorG[i] = baseRestored.green[i] + synthG[i]
            donorB[i] = baseRestored.blue[i] + synthB[i]
        }
        let donorROI = PlanarFloatROI(rect: originalROI.rect, red: donorR, green: donorG, blue: donorB)

        let poissonBlended = PoissonBlender.seamlessHeal(
            donor: donorROI,
            target: originalROI,
            coreMask: mask,
            mixedGradients: false,
            lambda: 0.022
        )

        let noiseParams = SensorNoiseModel.fit(roi: originalROI, mask: mask, annulusRadius: 12)
        var finalROI: PlanarFloatROI
        if noiseParams.stdDev(atIntensity: 0.5) > 0.0012 {
            finalROI = SensorNoiseModel.synthesizeDeficitNoise(
                restored: poissonBlended,
                mask: mask,
                model: noiseParams,
                seed: seed ^ 0x517CC1B727220A95
            )
        } else {
            finalROI = poissonBlended
        }

        for i in 0..<count where !mask[i] {
            finalROI.red[i] = originalROI.red[i]
            finalROI.green[i] = originalROI.green[i]
            finalROI.blue[i] = originalROI.blue[i]
        }
        return finalROI
    }

    // MARK: - Single-Scale Frequency-Separated Synthesis

    private static func inpaintSingleScale(
        roi: PlanarFloatROI,
        coarseGuidance: PlanarFloatROI?,
        mask: [Bool],
        patchRadius: Int,
        lowFreqSigma: Float
    ) -> PlanarFloatROI {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        // 1. Decompose clean pixels into smooth low-frequency base and zero-mean HF texture.
        let lowR = ROIOps.normalizedGaussianBlur(roi.red, mask: mask, width: w, height: h, sigma: lowFreqSigma)
        let lowG = ROIOps.normalizedGaussianBlur(roi.green, mask: mask, width: w, height: h, sigma: lowFreqSigma)
        let lowB = ROIOps.normalizedGaussianBlur(roi.blue, mask: mask, width: w, height: h, sigma: lowFreqSigma)

        var hfR = [Float](repeating: 0, count: count)
        var hfG = [Float](repeating: 0, count: count)
        var hfB = [Float](repeating: 0, count: count)
        for i in 0..<count where !mask[i] {
            hfR[i] = roi.red[i] - lowR[i]
            hfG[i] = roi.green[i] - lowG[i]
            hfB[i] = roi.blue[i] - lowB[i]
        }

        // 2. Restore low-frequency base in Float32 (warm-started from coarse pyramid when available).
        let lowInput = PlanarFloatROI(rect: roi.rect, red: lowR, green: lowG, blue: lowB)
        let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 12)

        let lowRestored: PlanarFloatROI
        if annulusStats.coherence > 0.42 {
            lowRestored = DirectionalInpainter.inpaint(
                roi: lowInput,
                mask: mask,
                overrideTheta: annulusStats.theta,
                anisotropicSmoothingPasses: 2
            )
        } else {
            let teleaBase = coarseGuidance ?? TeleaInpainter.inpaint(roi: lowInput, mask: mask, radius: 4)
            var harmInput = teleaBase
            for i in 0..<count where !mask[i] {
                harmInput.red[i] = lowR[i]
                harmInput.green[i] = lowG[i]
                harmInput.blue[i] = lowB[i]
            }
            lowRestored = HarmonicInpainter.inpaint(
                roi: harmInput,
                mask: mask,
                maxIterations: 180,
                tolerance: 5e-6,
                useBiharmonicRefinement: true
            )
        }

        // Keep smoothBase low-pass values intact inside mask; clean pixels outside mask come directly from roi.
        // If clean annulus has negligible high-frequency texture, keep smooth base + exact clean borders.
        let seed = UInt64(abs(roi.rect.x &* 73856093 ^ roi.rect.y &* 19349663 ^ count))
        if annulusStats.highFreqStdDev <= 4e-5 {
            var outR = lowRestored.red
            var outG = lowRestored.green
            var outB = lowRestored.blue
            for i in 0..<count where !mask[i] {
                outR[i] = roi.red[i]
                outG[i] = roi.green[i]
                outB[i] = roi.blue[i]
            }
            return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
        }

        // Extract optional coarse high-frequency phase hint inside mask for multi-scale continuity.
        var coarseHFR: [Float]?
        var coarseHFG: [Float]?
        var coarseHFB: [Float]?
        if let coarse = coarseGuidance {
            let cLowR = ROIOps.gaussianBlur(coarse.red, width: w, height: h, sigma: lowFreqSigma)
            let cLowG = ROIOps.gaussianBlur(coarse.green, width: w, height: h, sigma: lowFreqSigma)
            let cLowB = ROIOps.gaussianBlur(coarse.blue, width: w, height: h, sigma: lowFreqSigma)
            var cr = [Float](repeating: 0, count: count)
            var cg = [Float](repeating: 0, count: count)
            var cb = [Float](repeating: 0, count: count)
            for i in 0..<count where mask[i] {
                cr[i] = coarse.red[i] - cLowR[i]
                cg[i] = coarse.green[i] - cLowG[i]
                cb[i] = coarse.blue[i] - cLowB[i]
            }
            coarseHFR = cr
            coarseHFG = cg
            coarseHFB = cb
        }

        // 3. Synthesize high-frequency texture via gradient- & phase-aligned vDSP_distancesq patch matching.
        let effectiveRadius = min(patchRadius, max(2, min(w, h) / 6))
        let (synthHFR, synthHFG, synthHFB) = synthesizeHighFrequencyPatches(
            hfR: hfR,
            hfG: hfG,
            hfB: hfB,
            coarseHFR: coarseHFR,
            coarseHFG: coarseHFG,
            coarseHFB: coarseHFB,
            mask: mask,
            width: w,
            height: h,
            patchRadius: effectiveRadius,
            seed: seed
        )

        // 4. Georgiev / Perez Dirichlet gradient-domain heal eliminates seam steps cleanly against roi.
        var donorR = roi.red
        var donorG = roi.green
        var donorB = roi.blue
        for i in 0..<count where mask[i] {
            donorR[i] = lowRestored.red[i] + synthHFR[i]
            donorG[i] = lowRestored.green[i] + synthHFG[i]
            donorB[i] = lowRestored.blue[i] + synthHFB[i]
        }
        let donorROI = PlanarFloatROI(rect: roi.rect, red: donorR, green: donorG, blue: donorB)
        let blended = PoissonBlender.seamlessHeal(
            donor: donorROI,
            target: roi,
            coreMask: mask,
            mixedGradients: false,
            lambda: 0.012
        )

        // 5. Match any remaining Poisson-Gaussian shot/read HF variance deficit inside core when real noise exists.
        let noiseParams = SensorNoiseModel.fit(roi: roi, mask: mask, annulusRadius: 14)
        var finalROI: PlanarFloatROI
        if noiseParams.stdDev(atIntensity: 0.5) > 0.0012 {
            finalROI = SensorNoiseModel.synthesizeDeficitNoise(
                restored: blended,
                mask: mask,
                model: noiseParams,
                seed: seed ^ 0x9E3779B97F4A7C15
            )
        } else {
            finalROI = blended
        }

        for i in 0..<count where !mask[i] {
            finalROI.red[i] = roi.red[i]
            finalROI.green[i] = roi.green[i]
            finalROI.blue[i] = roi.blue[i]
        }
        return finalROI
    }

    // MARK: - Coarse-to-Fine 2x Pyramid Guidance

    private static func computeCoarseGuidance(
        roi: PlanarFloatROI,
        mask: [Bool],
        patchRadius: Int
    ) -> PlanarFloatROI {
        let w = roi.rect.width
        let h = roi.rect.height
        let cw = max(8, w / 2)
        let ch = max(8, h / 2)
        let cCount = cw * ch

        var cR = [Float](repeating: 0, count: cCount)
        var cG = [Float](repeating: 0, count: cCount)
        var cB = [Float](repeating: 0, count: cCount)
        var cMask = [Bool](repeating: false, count: cCount)

        for cy in 0..<ch {
            let sy0 = min(h - 1, cy * 2)
            let sy1 = min(h - 1, sy0 + 1)
            for cx in 0..<cw {
                let sx0 = min(w - 1, cx * 2)
                let sx1 = min(w - 1, sx0 + 1)
                let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)]

                var cleanR: Float = 0, cleanG: Float = 0, cleanB: Float = 0
                var cleanCount: Float = 0
                for (px, py) in coords {
                    let idx = py * w + px
                    if !mask[idx] {
                        cleanR += roi.red[idx]
                        cleanG += roi.green[idx]
                        cleanB += roi.blue[idx]
                        cleanCount += 1
                    }
                }
                let cIdx = cy * cw + cx
                if cleanCount > 0 {
                    cR[cIdx] = cleanR / cleanCount
                    cG[cIdx] = cleanG / cleanCount
                    cB[cIdx] = cleanB / cleanCount
                    cMask[cIdx] = false
                } else {
                    cMask[cIdx] = true
                }
            }
        }

        let coarseROI = PlanarFloatROI(
            rect: PixelRect(x: 0, y: 0, width: cw, height: ch),
            red: cR,
            green: cG,
            blue: cB
        )
        let coarseInpainted = inpaintSingleScale(
            roi: coarseROI,
            coarseGuidance: nil,
            mask: cMask,
            patchRadius: patchRadius,
            lowFreqSigma: 2.0
        )

        var upR = [Float](repeating: 0, count: w * h)
        var upG = [Float](repeating: 0, count: w * h)
        var upB = [Float](repeating: 0, count: w * h)
        let scaleX = Float(cw - 1) / Float(max(1, w - 1))
        let scaleY = Float(ch - 1) / Float(max(1, h - 1))

        for y in 0..<h {
            let fy = Float(y) * scaleY
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                if mask[idx] {
                    let fx = Float(x) * scaleX
                    upR[idx] = ROIOps.sampleBilinear(coarseInpainted.red, width: cw, height: ch, x: fx, y: fy)
                    upG[idx] = ROIOps.sampleBilinear(coarseInpainted.green, width: cw, height: ch, x: fx, y: fy)
                    upB[idx] = ROIOps.sampleBilinear(coarseInpainted.blue, width: cw, height: ch, x: fx, y: fy)
                } else {
                    upR[idx] = roi.red[idx]
                    upG[idx] = roi.green[idx]
                    upB[idx] = roi.blue[idx]
                }
            }
        }
        return PlanarFloatROI(rect: roi.rect, red: upR, green: upG, blue: upB)
    }

    // MARK: - vDSP_distancesq Gradient & Phase-Aligned High-Frequency Patch Synthesis

    private struct DonorPatch {
        let x: Int
        let y: Int
        let rgbValues: [Float]     // length = patchSide * patchSide * 3
        let featureValues: [Float] // length = patchSide * patchSide * 5 ([R, G, B, wGrad*gx, wGrad*gy])
    }

    private static func synthesizeHighFrequencyPatches(
        hfR: [Float],
        hfG: [Float],
        hfB: [Float],
        coarseHFR: [Float]? = nil,
        coarseHFG: [Float]? = nil,
        coarseHFB: [Float]? = nil,
        mask: [Bool],
        width: Int,
        height: Int,
        patchRadius r: Int,
        seed: UInt64
    ) -> ([Float], [Float], [Float]) {
        let count = width * height
        let side = r * 2 + 1
        let patchPixels = side * side
        let featureDim = patchPixels * 5
        let gradWeight: Float = 0.55

        // Precompute clean HF luminance gradients for phase/slope alignment
        var hfLuma = [Float](repeating: 0, count: count)
        for i in 0..<count where !mask[i] {
            hfLuma[i] = 0.2126 * hfR[i] + 0.7152 * hfG[i] + 0.0722 * hfB[i]
        }
        var gxMap = [Float](repeating: 0, count: count)
        var gyMap = [Float](repeating: 0, count: count)
        computeCleanCentralGradients(hfLuma, valid: mask.map { !$0 }, width: width, height: height, gxOut: &gxMap, gyOut: &gyMap)

        // 1. Collect completely clean donor patches inside [r ..< width - r, r ..< height - r].
        var cleanPatchMask = [Bool](repeating: false, count: count)
        var donorCoords: [(x: Int, y: Int)] = []
        donorCoords.reserveCapacity(count / 4)
        for y in r..<(height - r) {
            for x in r..<(width - r) {
                var allClean = true
                outer: for dy in -r...r {
                    let row = (y + dy) * width
                    for dx in -r...r {
                        if mask[row + x + dx] {
                            allClean = false
                            break outer
                        }
                    }
                }
                if allClean {
                    cleanPatchMask[y * width + x] = true
                    donorCoords.append((x, y))
                }
            }
        }

        // Fallback if ROI has no full clean (2r+1)x(2r+1) patches.
        if donorCoords.isEmpty {
            return synthesizeMatchedMicroGrain(
                hfR: hfR,
                hfG: hfG,
                hfB: hfB,
                mask: mask,
                count: count,
                seed: seed
            )
        }

        // Subsample donor pool deterministically to bound worst-case latency.
        let maxDonors = 560
        if donorCoords.count > maxDonors {
            var sampled: [(x: Int, y: Int)] = []
            sampled.reserveCapacity(maxDonors)
            let strideStep = Double(donorCoords.count) / Double(maxDonors)
            var pos = 0.0
            while Int(pos) < donorCoords.count && sampled.count < maxDonors {
                sampled.append(donorCoords[Int(pos)])
                pos += strideStep
            }
            donorCoords = sampled
        }

        var donors: [DonorPatch] = []
        donors.reserveCapacity(donorCoords.count)
        for coord in donorCoords {
            donors.append(makeDonorPatch(
                x: coord.x,
                y: coord.y,
                r: r,
                width: width,
                hfR: hfR,
                hfG: hfG,
                hfB: hfB,
                gxMap: gxMap,
                gyMap: gyMap,
                gradWeight: gradWeight
            ))
        }

        // 2. Smooth 2D raised-cosine spatial blending kernel over the patch.
        var blendWindow = [Float](repeating: 0, count: patchPixels)
        let denom = Float(r + 1)
        for dy in -r...r {
            let wy = 0.5 * (1.0 + cosf(.pi * Float(dy) / denom))
            for dx in -r...r {
                let wx = 0.5 * (1.0 + cosf(.pi * Float(dx) / denom))
                blendWindow[(dy + r) * side + (dx + r)] = max(0.05, wx * wy)
            }
        }

        // 3. Order target patches by Criminisi confidence x isophote priority (strong structures close first).
        let dist = ROIOps.distanceToKnown(mask: mask, width: width, height: height)
        var targetCenters: [(x: Int, y: Int, dist: Float, priority: Float)] = []
        let centerStep = max(2, r - 1)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width where mask[row + x] {
                if (x % centerStep == 0 && y % centerStep == 0) || dist[row + x] <= 1.5 {
                    var knownCnt = 0
                    var patchTot = 0
                    var maxIso: Float = 0.01
                    let pr = min(2, r)
                    for dy in -pr...pr {
                        let py = y + dy
                        guard py >= 0, py < height else { continue }
                        for dx in -pr...pr {
                            let px = x + dx
                            guard px >= 0, px < width else { continue }
                            patchTot += 1
                            let pIdx = py * width + px
                            if !mask[pIdx] {
                                knownCnt += 1
                                let iso = hypotf(gxMap[pIdx], gyMap[pIdx])
                                if iso > maxIso { maxIso = iso }
                            }
                        }
                    }
                    let conf = Float(knownCnt) / Float(max(1, patchTot))
                    let prio = conf * (0.1 + maxIso)
                    targetCenters.append((x, y, dist[row + x], prio))
                }
            }
        }
        targetCenters.sort { a, b in
            let ringA = Int(floorf(a.dist))
            let ringB = Int(floorf(b.dist))
            if ringA != ringB { return ringA < ringB }
            return a.priority > b.priority
        }

        var synthR = hfR
        var synthG = hfG
        var synthB = hfB
        var known = mask.map { !$0 }
        var synthLuma = hfLuma
        var synthGx = gxMap
        var synthGy = gyMap

        var accumR = [Float](repeating: 0, count: count)
        var accumG = [Float](repeating: 0, count: count)
        var accumB = [Float](repeating: 0, count: count)
        var accumW = [Float](repeating: 0, count: count)

        var targetVec = [Float](repeating: 0, count: featureDim)
        var validFloatMask = [Float](repeating: 0, count: featureDim)
        var maskedDonorScratch = [Float](repeating: 0, count: featureDim)
        let hasCoarse = (coarseHFR != nil && coarseHFG != nil && coarseHFB != nil)

        // Process in distance-ring batches so outer synthesized rings inform inner rings.
        var ringThreshold: Float = 2.0
        for target in targetCenters {
            if target.dist > ringThreshold {
                var updatedAny = false
                for i in 0..<count where mask[i] && accumW[i] > 1e-6 {
                    synthR[i] = accumR[i] / accumW[i]
                    synthG[i] = accumG[i] / accumW[i]
                    synthB[i] = accumB[i] / accumW[i]
                    synthLuma[i] = 0.2126 * synthR[i] + 0.7152 * synthG[i] + 0.0722 * synthB[i]
                    known[i] = true
                    updatedAny = true
                }
                if updatedAny {
                    computeCleanCentralGradients(synthLuma, valid: known, width: width, height: height, gxOut: &synthGx, gyOut: &synthGy)
                }
                ringThreshold += Float(max(1, r - 1))
            }

            var validCount = 0
            var p = 0
            for dy in -r...r {
                let py = target.y + dy
                for dx in -r...r {
                    let px = target.x + dx
                    if px >= 0, px < width, py >= 0, py < height {
                        let idx = py * width + px
                        if known[idx] {
                            targetVec[p] = synthR[idx]
                            targetVec[p + 1] = synthG[idx]
                            targetVec[p + 2] = synthB[idx]
                            targetVec[p + 3] = gradWeight * synthGx[idx]
                            targetVec[p + 4] = gradWeight * synthGy[idx]
                            validFloatMask[p] = 1.0
                            validFloatMask[p + 1] = 1.0
                            validFloatMask[p + 2] = 1.0
                            validFloatMask[p + 3] = 1.0
                            validFloatMask[p + 4] = 1.0
                            validCount += 5
                        } else if hasCoarse {
                            // Soft multi-scale coarse HF phase hint inside unfilled mask
                            targetVec[p] = coarseHFR![idx] * 0.35
                            targetVec[p + 1] = coarseHFG![idx] * 0.35
                            targetVec[p + 2] = coarseHFB![idx] * 0.35
                            targetVec[p + 3] = 0
                            targetVec[p + 4] = 0
                            validFloatMask[p] = 0.35
                            validFloatMask[p + 1] = 0.35
                            validFloatMask[p + 2] = 0.35
                            validFloatMask[p + 3] = 0
                            validFloatMask[p + 4] = 0
                            validCount += 1
                        } else {
                            targetVec[p] = 0
                            targetVec[p + 1] = 0
                            targetVec[p + 2] = 0
                            targetVec[p + 3] = 0
                            targetVec[p + 4] = 0
                            validFloatMask[p] = 0
                            validFloatMask[p + 1] = 0
                            validFloatMask[p + 2] = 0
                            validFloatMask[p + 3] = 0
                            validFloatMask[p + 4] = 0
                        }
                    } else {
                        targetVec[p] = 0
                        targetVec[p + 1] = 0
                        targetVec[p + 2] = 0
                        targetVec[p + 3] = 0
                        targetVec[p + 4] = 0
                        validFloatMask[p] = 0
                        validFloatMask[p + 1] = 0
                        validFloatMask[p + 2] = 0
                        validFloatMask[p + 3] = 0
                        validFloatMask[p + 4] = 0
                    }
                    p += 5
                }
            }

            // Maintain Top-3 Boltzmann-weighted donors to suppress single-patch block seams
            var topDonors: [(score: Float, donor: DonorPatch)] = []
            if validCount == 0 {
                topDonors = [(0.0, donors[0])]
            } else {
                var top3: [(score: Float, idx: Int)] = []
                let len = vDSP_Length(featureDim)

                targetVec.withUnsafeBufferPointer { tBuf in
                    validFloatMask.withUnsafeBufferPointer { mBuf in
                        maskedDonorScratch.withUnsafeMutableBufferPointer { sBuf in
                            let tPtr = tBuf.baseAddress!
                            let mPtr = mBuf.baseAddress!
                            let sPtr = sBuf.baseAddress!

                            for (dIdx, donor) in donors.enumerated() {
                                donor.featureValues.withUnsafeBufferPointer { dBuf in
                                    vDSP_vmul(dBuf.baseAddress!, 1, mPtr, 1, sPtr, 1, len)
                                }
                                var ssd: Float = 0
                                vDSP_distancesq(tPtr, 1, sPtr, 1, &ssd, len)
                                let spatialDistSq = Float((target.x - donor.x) * (target.x - donor.x) +
                                                          (target.y - donor.y) * (target.y - donor.y))
                                let score = ssd + 1e-7 * spatialDistSq
                                if top3.count < 3 || score < top3.last!.score {
                                    top3.append((score, dIdx))
                                    top3.sort { $0.score < $1.score }
                                    if top3.count > 3 { top3.removeLast() }
                                }
                            }
                        }
                    }
                }
                var bestScore = top3[0].score
                var bestDonor = donors[top3[0].idx]

                // Local +-1 px phase-alignment refinement around the winning donor
                let baseDx = bestDonor.x
                let baseDy = bestDonor.y
                for oy in -1...1 {
                    let cy = baseDy + oy
                    guard cy >= r, cy < height - r else { continue }
                    for ox in -1...1 where !(ox == 0 && oy == 0) {
                        let cx = baseDx + ox
                        guard cx >= r, cx < width - r, cleanPatchMask[cy * width + cx] else { continue }
                        let candidate = makeDonorPatch(
                            x: cx,
                            y: cy,
                            r: r,
                            width: width,
                            hfR: hfR,
                            hfG: hfG,
                            hfB: hfB,
                            gxMap: gxMap,
                            gyMap: gyMap,
                            gradWeight: gradWeight
                        )
                        var ssd: Float = 0
                        let len5 = vDSP_Length(featureDim)
                        targetVec.withUnsafeBufferPointer { tBuf in
                            validFloatMask.withUnsafeBufferPointer { mBuf in
                                candidate.featureValues.withUnsafeBufferPointer { dBuf in
                                    maskedDonorScratch.withUnsafeMutableBufferPointer { sBuf in
                                        vDSP_vmul(dBuf.baseAddress!, 1, mBuf.baseAddress!, 1, sBuf.baseAddress!, 1, len5)
                                        vDSP_distancesq(tBuf.baseAddress!, 1, sBuf.baseAddress!, 1, &ssd, len5)
                                    }
                                }
                            }
                        }
                        let spatialDistSq = Float((target.x - cx) * (target.x - cx) + (target.y - cy) * (target.y - cy))
                        let score = ssd + 1e-7 * spatialDistSq
                        if score < bestScore {
                            bestScore = score
                            bestDonor = candidate
                        }
                    }
                }
                topDonors.append((bestScore, bestDonor))
                for kIdx in 1..<top3.count {
                    topDonors.append((top3[kIdx].score, donors[top3[kIdx].idx]))
                }
            }

            let minScore = topDonors[0].score
            let boltzTemp = max(1e-5, minScore * 0.35 + 1e-5)
            var donorWeights = [Float](repeating: 0, count: topDonors.count)
            var dWSum: Float = 0
            for m in 0..<topDonors.count {
                let bw = expf(-(topDonors[m].score - minScore) / boltzTemp)
                donorWeights[m] = bw
                dWSum += bw
            }
            let invDW = 1.0 / max(1e-6, dWSum)

            var k = 0
            for dy in -r...r {
                let py = target.y + dy
                guard py >= 0, py < height else {
                    k += side
                    continue
                }
                let row = py * width
                for dx in -r...r {
                    let px = target.x + dx
                    if px >= 0, px < width {
                        let idx = row + px
                        if mask[idx] {
                            let w = blendWindow[k]
                            let p3 = k * 3
                            var bR: Float = 0, bG: Float = 0, bB: Float = 0
                            for m in 0..<topDonors.count {
                                let dw = donorWeights[m] * invDW
                                bR += dw * topDonors[m].donor.rgbValues[p3]
                                bG += dw * topDonors[m].donor.rgbValues[p3 + 1]
                                bB += dw * topDonors[m].donor.rgbValues[p3 + 2]
                            }
                            accumR[idx] += w * bR
                            accumG[idx] += w * bG
                            accumB[idx] += w * bB
                            accumW[idx] += w
                        }
                    }
                    k += 1
                }
            }
        }

        for i in 0..<count where mask[i] {
            if accumW[i] > 1e-6 {
                synthR[i] = accumR[i] / accumW[i]
                synthG[i] = accumG[i] / accumW[i]
                synthB[i] = accumB[i] / accumW[i]
            } else {
                synthR[i] = 0
                synthG[i] = 0
                synthB[i] = 0
            }
        }

        // Preserve donor patch variance and crispness cleanly before Poisson blending + SensorNoiseModel.
        calibratePatchVariance(
            synthR: &synthR,
            synthG: &synthG,
            synthB: &synthB,
            cleanHFR: hfR,
            cleanHFG: hfG,
            cleanHFB: hfB,
            mask: mask,
            width: width,
            height: height
        )

        return (synthR, synthG, synthB)
    }

    private static func makeDonorPatch(
        x: Int,
        y: Int,
        r: Int,
        width: Int,
        hfR: [Float],
        hfG: [Float],
        hfB: [Float],
        gxMap: [Float],
        gyMap: [Float],
        gradWeight: Float
    ) -> DonorPatch {
        let side = r * 2 + 1
        let patchPixels = side * side
        var rgb = [Float](repeating: 0, count: patchPixels * 3)
        var feat = [Float](repeating: 0, count: patchPixels * 5)
        var p3 = 0
        var p5 = 0
        for dy in -r...r {
            let row = (y + dy) * width
            for dx in -r...r {
                let idx = row + x + dx
                let rv = hfR[idx]
                let gv = hfG[idx]
                let bv = hfB[idx]
                rgb[p3] = rv
                rgb[p3 + 1] = gv
                rgb[p3 + 2] = bv
                feat[p5] = rv
                feat[p5 + 1] = gv
                feat[p5 + 2] = bv
                feat[p5 + 3] = gradWeight * gxMap[idx]
                feat[p5 + 4] = gradWeight * gyMap[idx]
                p3 += 3
                p5 += 5
            }
        }
        return DonorPatch(x: x, y: y, rgbValues: rgb, featureValues: feat)
    }

    private static func computeCleanCentralGradients(
        _ luma: [Float],
        valid: [Bool],
        width: Int,
        height: Int,
        gxOut: inout [Float],
        gyOut: inout [Float]
    ) {
        for y in 0..<height {
            let ym = max(0, y - 1)
            let yp = min(height - 1, y + 1)
            let row = y * width
            let rowM = ym * width
            let rowP = yp * width
            for x in 0..<width {
                let idx = row + x
                guard valid[idx] else {
                    gxOut[idx] = 0
                    gyOut[idx] = 0
                    continue
                }
                let xm = max(0, x - 1)
                let xp = min(width - 1, x + 1)
                let gx = (valid[row + xm] && valid[row + xp]) ? 0.5 * (luma[row + xp] - luma[row + xm]) : 0.0
                let gy = (valid[rowM + x] && valid[rowP + x]) ? 0.5 * (luma[rowP + x] - luma[rowM + x]) : 0.0
                gxOut[idx] = gx
                gyOut[idx] = gy
            }
        }
    }

    private static func synthesizeMatchedMicroGrain(
        hfR: [Float],
        hfG: [Float],
        hfB: [Float],
        mask: [Bool],
        count: Int,
        seed: UInt64
    ) -> ([Float], [Float], [Float]) {
        var outR = hfR
        var outG = hfG
        var outB = hfB
        for i in 0..<count where mask[i] {
            outR[i] = 0
            outG[i] = 0
            outB[i] = 0
        }
        let targetStdR = stdDev(hfR, mask: mask, includeMask: false, count: count)
        let targetStdG = stdDev(hfG, mask: mask, includeMask: false, count: count)
        let targetStdB = stdDev(hfB, mask: mask, includeMask: false, count: count)

        var rng = ROIOps.SplitMix64(seed: seed)
        for i in 0..<count where mask[i] {
            let (nLuma, nChroma) = rng.nextGaussianPair()
            let (_, nChroma2) = rng.nextGaussianPair()
            outR[i] = targetStdR > 3e-4 ? targetStdR * (0.8 * nLuma + 0.2 * nChroma) : 0
            outG[i] = targetStdG > 3e-4 ? targetStdG * (0.85 * nLuma + 0.15 * nChroma2) : 0
            outB[i] = targetStdB > 3e-4 ? targetStdB * (0.8 * nLuma - 0.2 * nChroma) : 0
        }
        return (outR, outG, outB)
    }

    private static func calibratePatchVariance(
        synthR: inout [Float],
        synthG: inout [Float],
        synthB: inout [Float],
        cleanHFR: [Float],
        cleanHFG: [Float],
        cleanHFB: [Float],
        mask: [Bool],
        width: Int,
        height: Int
    ) {
        let count = width * height
        let targetStdR = stdDev(cleanHFR, mask: mask, includeMask: false, count: count)
        let targetStdG = stdDev(cleanHFG, mask: mask, includeMask: false, count: count)
        let targetStdB = stdDev(cleanHFB, mask: mask, includeMask: false, count: count)

        let curStdR = stdDev(synthR, mask: mask, includeMask: true, count: count)
        let curStdG = stdDev(synthG, mask: mask, includeMask: true, count: count)
        let curStdB = stdDev(synthB, mask: mask, includeMask: true, count: count)

        let gainR: Float = curStdR > 1e-6 ? min(max(targetStdR / curStdR, 0.85), 1.35) : 1.0
        let gainG: Float = curStdG > 1e-6 ? min(max(targetStdG / curStdG, 0.85), 1.35) : 1.0
        let gainB: Float = curStdB > 1e-6 ? min(max(targetStdB / curStdB, 0.85), 1.35) : 1.0

        for i in 0..<count where mask[i] {
            synthR[i] *= gainR
            synthG[i] *= gainG
            synthB[i] *= gainB
        }

        // Compensate high-frequency overlap damping from `blendWindow` by matching
        // the clean annulus's 4-neighbor Laplacian crispness via gentle unsharp boost.
        restorePatchCrispness(&synthR, cleanHF: cleanHFR, mask: mask, width: width, height: height)
        restorePatchCrispness(&synthG, cleanHF: cleanHFG, mask: mask, width: width, height: height)
        restorePatchCrispness(&synthB, cleanHF: cleanHFB, mask: mask, width: width, height: height)
    }

    private static func restorePatchCrispness(
        _ synth: inout [Float],
        cleanHF: [Float],
        mask: [Bool],
        width: Int,
        height: Int
    ) {
        guard width >= 5, height >= 5 else { return }
        let targetLap = lap4StdDev(cleanHF, mask: mask, includeMask: false, width: width, height: height)
        let curLap = lap4StdDev(synth, mask: mask, includeMask: true, width: width, height: height)
        guard targetLap > 1e-5, curLap > 1e-6, curLap < targetLap * 0.94 else { return }

        // Compute gentle high-pass detail `synth - G_0.75(synth)` inside mask to recover overlap-blurred edges/weave.
        let blurred = ROIOps.gaussianBlur(synth, width: width, height: hOrW(height), sigma: 0.75)
        var detail = [Float](repeating: 0, count: synth.count)
        for i in 0..<synth.count where mask[i] {
            detail[i] = synth[i] - blurred[i]
        }
        let detailLap = lap4StdDev(detail, mask: mask, includeMask: true, width: width, height: height)
        guard detailLap > 1e-6 else { return }

        let k = min(max((targetLap - curLap) / detailLap, 0.0), 0.35)
        guard k > 0.02 else { return }
        for i in 0..<synth.count where mask[i] {
            synth[i] += k * detail[i]
        }
    }

    @inline(__always)
    private static func hOrW(_ v: Int) -> Int { v }

    private static func lap4StdDev(
        _ buf: [Float],
        mask: [Bool],
        includeMask: Bool,
        width: Int,
        height: Int
    ) -> Float {
        var sqSum: Double = 0
        var n = 0
        for y in 1..<(height - 1) {
            let row = y * width
            for x in 1..<(width - 1) {
                let i = row + x
                guard mask[i] == includeMask else { continue }
                if !includeMask {
                    // Require clean 4-neighbors when measuring clean annulus
                    if mask[i - 1] || mask[i + 1] || mask[i - width] || mask[i + width] { continue }
                }
                let l4 = Double(4.0 * buf[i] - buf[i - 1] - buf[i + 1] - buf[i - width] - buf[i + width])
                sqSum += l4 * l4
                n += 1
            }
        }
        guard n > 4 else { return 0 }
        return Float(sqrt(sqSum / Double(n)))
    }

    private static func stdDev(
        _ values: [Float],
        mask: [Bool],
        includeMask: Bool,
        count: Int
    ) -> Float {
        var sum: Double = 0
        var sqSum: Double = 0
        var n = 0
        for i in 0..<count where mask[i] == includeMask {
            let v = Double(values[i])
            sum += v
            sqSum += v * v
            n += 1
        }
        guard n > 4 else { return 0 }
        let mean = sum / Double(n)
        return Float(sqrt(max(0.0, sqSum / Double(n) - mean * mean)))
    }
}
