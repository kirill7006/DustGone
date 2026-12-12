import Accelerate
import Foundation

/// Frequency-separated patch synthesis inpainter in Float32 `[0, 1]`.
/// Decomposes the clean ROI annulus into a smooth low-frequency base (restored via
/// Directional or Telea+Harmonic for seam-free 16-bit shading) and high-frequency
/// micro-texture (`I - G_sigma * I`, synthesized via `vDSP_distancesq` best-SSD patch
/// matching with smooth cosine boundary blending and calibrated micro-grain variance).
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
        let count = width * height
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

        // Multi-scale coarse guidance for large defects (>= 48 px in either dimension).
        var workingROI = roi
        if multiScale && (maskW >= 48 || maskH >= 48) && width >= 32 && height >= 32 {
            let coarseGuidance = computeCoarseGuidance(roi: roi, mask: mask, patchRadius: max(2, patchRadius - 1))
            // Seed mask pixels with coarse structure before frequency separation;
            // clean pixels remain untouched.
            var seededR = roi.red
            var seededG = roi.green
            var seededB = roi.blue
            for i in 0..<count where mask[i] {
                seededR[i] = coarseGuidance.red[i]
                seededG[i] = coarseGuidance.green[i]
                seededB[i] = coarseGuidance.blue[i]
            }
            workingROI = PlanarFloatROI(rect: roi.rect, red: seededR, green: seededG, blue: seededB)
        }

        return inpaintSingleScale(
            roi: workingROI,
            originalCleanROI: roi,
            mask: mask,
            patchRadius: patchRadius,
            lowFreqSigma: lowFreqSigma
        )
    }

    /// Synthesizes calibrated micro-texture from the clean annulus onto a pre-restored smooth
    /// base (used by `RestorationRouter` for micro-specks and medium dust on textured surfaces).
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

        let (synthR, synthG, synthB) = synthesizeHighFrequencyPatches(
            hfR: hfR,
            hfG: hfG,
            hfB: hfB,
            mask: mask,
            width: w,
            height: h,
            patchRadius: patchRadius,
            seed: UInt64(abs(originalROI.rect.x &* 73856093 ^ originalROI.rect.y &* 19349663))
        )

        var outR = baseRestored.red
        var outG = baseRestored.green
        var outB = baseRestored.blue
        for i in 0..<count {
            if mask[i] {
                outR[i] = min(max(outR[i] + synthR[i], 0.0), 1.0)
                outG[i] = min(max(outG[i] + synthG[i], 0.0), 1.0)
                outB[i] = min(max(outB[i] + synthB[i], 0.0), 1.0)
            } else {
                outR[i] = originalROI.red[i]
                outG[i] = originalROI.green[i]
                outB[i] = originalROI.blue[i]
            }
        }
        return PlanarFloatROI(rect: originalROI.rect, red: outR, green: outG, blue: outB)
    }

    // MARK: - Single-Scale Frequency-Separated Synthesis

    private static func inpaintSingleScale(
        roi: PlanarFloatROI,
        originalCleanROI: PlanarFloatROI,
        mask: [Bool],
        patchRadius: Int,
        lowFreqSigma: Float
    ) -> PlanarFloatROI {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        // 1. Decompose clean pixels into smooth low-frequency base and zero-mean HF texture.
        let lowR = ROIOps.normalizedGaussianBlur(originalCleanROI.red, mask: mask, width: w, height: h, sigma: lowFreqSigma)
        let lowG = ROIOps.normalizedGaussianBlur(originalCleanROI.green, mask: mask, width: w, height: h, sigma: lowFreqSigma)
        let lowB = ROIOps.normalizedGaussianBlur(originalCleanROI.blue, mask: mask, width: w, height: h, sigma: lowFreqSigma)

        var hfR = [Float](repeating: 0, count: count)
        var hfG = [Float](repeating: 0, count: count)
        var hfB = [Float](repeating: 0, count: count)
        for i in 0..<count where !mask[i] {
            hfR[i] = originalCleanROI.red[i] - lowR[i]
            hfG[i] = originalCleanROI.green[i] - lowG[i]
            hfB[i] = originalCleanROI.blue[i] - lowB[i]
        }

        // 2. Restore low-frequency base in Float32 without uint8 quantization.
        let lowInput = PlanarFloatROI(rect: roi.rect, red: lowR, green: lowG, blue: lowB)
        let annulusStats = ROIOps.analyzeAnnulus(roi: originalCleanROI, mask: mask, annulusRadius: 12)

        let lowRestored: PlanarFloatROI
        if annulusStats.coherence > 0.42 {
            lowRestored = DirectionalInpainter.inpaint(
                roi: lowInput,
                mask: mask,
                overrideTheta: annulusStats.theta,
                anisotropicSmoothingPasses: 2
            )
        } else {
            let teleaBase = TeleaInpainter.inpaint(roi: lowInput, mask: mask, radius: 4)
            // Gentle harmonic relaxation smooths any FMM step discontinuities across 16-bit gradients.
            var harmInput = teleaBase
            for i in 0..<count where !mask[i] {
                harmInput.red[i] = lowR[i]
                harmInput.green[i] = lowG[i]
                harmInput.blue[i] = lowB[i]
            }
            lowRestored = HarmonicInpainter.inpaint(
                roi: harmInput,
                mask: mask,
                maxIterations: 160,
                tolerance: 5e-6,
                useBiharmonicRefinement: true
            )
        }

        // If clean annulus has negligible high-frequency texture, keep pure smooth 16-bit base.
        guard annulusStats.highFreqStdDev > 2.5e-4 else {
            var outR = lowRestored.red
            var outG = lowRestored.green
            var outB = lowRestored.blue
            for i in 0..<count where !mask[i] {
                outR[i] = originalCleanROI.red[i]
                outG[i] = originalCleanROI.green[i]
                outB[i] = originalCleanROI.blue[i]
            }
            return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
        }

        // 3. Synthesize high-frequency texture via vDSP_distancesq best-SSD patch matching.
        let effectiveRadius = min(patchRadius, max(2, min(w, h) / 6))
        let (synthHFR, synthHFG, synthHFB) = synthesizeHighFrequencyPatches(
            hfR: hfR,
            hfG: hfG,
            hfB: hfB,
            mask: mask,
            width: w,
            height: h,
            patchRadius: effectiveRadius,
            seed: UInt64(abs(roi.rect.x &* 73856093 ^ roi.rect.y &* 19349663 ^ count))
        )

        // 4. Recombine smooth 16-bit base + synthesized high-frequency micro-texture.
        var finalR = [Float](repeating: 0, count: count)
        var finalG = [Float](repeating: 0, count: count)
        var finalB = [Float](repeating: 0, count: count)
        for i in 0..<count {
            if mask[i] {
                finalR[i] = min(max(lowRestored.red[i] + synthHFR[i], 0.0), 1.0)
                finalG[i] = min(max(lowRestored.green[i] + synthHFG[i], 0.0), 1.0)
                finalB[i] = min(max(lowRestored.blue[i] + synthHFB[i], 0.0), 1.0)
            } else {
                finalR[i] = originalCleanROI.red[i]
                finalG[i] = originalCleanROI.green[i]
                finalB[i] = originalCleanROI.blue[i]
            }
        }
        return PlanarFloatROI(rect: roi.rect, red: finalR, green: finalG, blue: finalB)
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
            originalCleanROI: coarseROI,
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

    // MARK: - vDSP_distancesq High-Frequency Patch Synthesis

    private struct DonorPatch {
        let x: Int
        let y: Int
        let values: [Float] // length = patchSide * patchSide * 3
    }

    private static func synthesizeHighFrequencyPatches(
        hfR: [Float],
        hfG: [Float],
        hfB: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        patchRadius r: Int,
        seed: UInt64
    ) -> ([Float], [Float], [Float]) {
        let count = width * height
        let side = r * 2 + 1
        let patchPixels = side * side
        let patchDim = patchPixels * 3

        // 1. Collect completely clean donor patches inside [r ..< width - r, r ..< height - r].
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
        let maxDonors = 450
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
            var vec = [Float](repeating: 0, count: patchDim)
            var p = 0
            for dy in -r...r {
                let row = (coord.y + dy) * width
                for dx in -r...r {
                    let idx = row + coord.x + dx
                    vec[p] = hfR[idx]
                    vec[p + 1] = hfG[idx]
                    vec[p + 2] = hfB[idx]
                    p += 3
                }
            }
            donors.append(DonorPatch(x: coord.x, y: coord.y, values: vec))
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

        // 3. Order masked pixels by Euclidean distance from the clean boundary (onion-peel inward).
        let dist = ROIOps.distanceToKnown(mask: mask, width: width, height: height)
        var targetCenters: [(x: Int, y: Int, dist: Float)] = []
        let centerStep = max(2, r - 1)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width where mask[row + x] {
                if (x % centerStep == 0 && y % centerStep == 0) || dist[row + x] <= 1.5 {
                    targetCenters.append((x, y, dist[row + x]))
                }
            }
        }
        targetCenters.sort { $0.dist < $1.dist }

        var synthR = hfR
        var synthG = hfG
        var synthB = hfB
        var known = mask.map { !$0 }

        var accumR = [Float](repeating: 0, count: count)
        var accumG = [Float](repeating: 0, count: count)
        var accumB = [Float](repeating: 0, count: count)
        var accumW = [Float](repeating: 0, count: count)

        var targetVec = [Float](repeating: 0, count: patchDim)
        var validFloatMask = [Float](repeating: 0, count: patchDim)
        var maskedDonorScratch = [Float](repeating: 0, count: patchDim)

        // Process in distance-ring batches so outer synthesized rings inform inner rings.
        var ringThreshold: Float = 2.0
        for target in targetCenters {
            if target.dist > ringThreshold {
                // Commit accumulated values from previous ring into known set before advancing inward.
                for i in 0..<count where mask[i] && accumW[i] > 1e-6 {
                    synthR[i] = accumR[i] / accumW[i]
                    synthG[i] = accumG[i] / accumW[i]
                    synthB[i] = accumB[i] / accumW[i]
                    known[i] = true
                }
                ringThreshold += Float(max(1, r - 1))
            }

            // Build target vector and valid float mask.
            var validCount = 0
            var p = 0
            for dy in -r...r {
                let py = target.y + dy
                for dx in -r...r {
                    let px = target.x + dx
                    if px >= 0, px < width, py >= 0, py < height, known[py * width + px] {
                        let idx = py * width + px
                        targetVec[p] = synthR[idx]
                        targetVec[p + 1] = synthG[idx]
                        targetVec[p + 2] = synthB[idx]
                        validFloatMask[p] = 1.0
                        validFloatMask[p + 1] = 1.0
                        validFloatMask[p + 2] = 1.0
                        validCount += 3
                    } else {
                        targetVec[p] = 0
                        targetVec[p + 1] = 0
                        targetVec[p + 2] = 0
                        validFloatMask[p] = 0
                        validFloatMask[p + 1] = 0
                        validFloatMask[p + 2] = 0
                    }
                    p += 3
                }
            }

            let bestDonor: DonorPatch
            if validCount == 0 {
                bestDonor = donors[0]
            } else {
                var bestScore = Float.greatestFiniteMagnitude
                var bestIdx = 0
                let len = vDSP_Length(patchDim)

                targetVec.withUnsafeBufferPointer { tBuf in
                    validFloatMask.withUnsafeBufferPointer { mBuf in
                        maskedDonorScratch.withUnsafeMutableBufferPointer { sBuf in
                            let tPtr = tBuf.baseAddress!
                            let mPtr = mBuf.baseAddress!
                            let sPtr = sBuf.baseAddress!

                            for (dIdx, donor) in donors.enumerated() {
                                donor.values.withUnsafeBufferPointer { dBuf in
                                    vDSP_vmul(dBuf.baseAddress!, 1, mPtr, 1, sPtr, 1, len)
                                }
                                var ssd: Float = 0
                                vDSP_distancesq(tPtr, 1, sPtr, 1, &ssd, len)
                                let spatialDistSq = Float((target.x - donor.x) * (target.x - donor.x) +
                                                          (target.y - donor.y) * (target.y - donor.y))
                                let score = ssd + 1e-7 * spatialDistSq
                                if score < bestScore {
                                    bestScore = score
                                    bestIdx = dIdx
                                }
                            }
                        }
                    }
                }
                bestDonor = donors[bestIdx]
            }

            // Smoothly accumulate winning donor patch into masked pixels.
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
                            accumR[idx] += w * bestDonor.values[p3]
                            accumG[idx] += w * bestDonor.values[p3 + 1]
                            accumB[idx] += w * bestDonor.values[p3 + 2]
                            accumW[idx] += w
                        }
                    }
                    k += 1
                }
            }
        }

        // Finalize any remaining masked pixels (fallback to nearest annulus grain if uncovered).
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

        // 4. Calibrated micro-grain variance preservation against the clean annulus.
        calibrateVariance(
            synthR: &synthR,
            synthG: &synthG,
            synthB: &synthB,
            cleanHFR: hfR,
            cleanHFG: hfG,
            cleanHFB: hfB,
            mask: mask,
            count: count,
            seed: seed
        )

        return (synthR, synthG, synthB)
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
        calibrateVariance(
            synthR: &outR,
            synthG: &outG,
            synthB: &outB,
            cleanHFR: hfR,
            cleanHFG: hfG,
            cleanHFB: hfB,
            mask: mask,
            count: count,
            seed: seed
        )
        return (outR, outG, outB)
    }

    private static func calibrateVariance(
        synthR: inout [Float],
        synthG: inout [Float],
        synthB: inout [Float],
        cleanHFR: [Float],
        cleanHFG: [Float],
        cleanHFB: [Float],
        mask: [Bool],
        count: Int,
        seed: UInt64
    ) {
        let targetStdR = stdDev(cleanHFR, mask: mask, includeMask: false, count: count)
        let targetStdG = stdDev(cleanHFG, mask: mask, includeMask: false, count: count)
        let targetStdB = stdDev(cleanHFB, mask: mask, includeMask: false, count: count)

        let curStdR = stdDev(synthR, mask: mask, includeMask: true, count: count)
        let curStdG = stdDev(synthG, mask: mask, includeMask: true, count: count)
        let curStdB = stdDev(synthB, mask: mask, includeMask: true, count: count)

        let gainR: Float = curStdR > 1e-6 ? min(max(targetStdR / curStdR, 0.85), 1.35) : 1.0
        let gainG: Float = curStdG > 1e-6 ? min(max(targetStdG / curStdG, 0.85), 1.35) : 1.0
        let gainB: Float = curStdB > 1e-6 ? min(max(targetStdB / curStdB, 0.85), 1.35) : 1.0

        let remR = sqrtf(max(0.0, targetStdR * targetStdR - (curStdR * gainR) * (curStdR * gainR)))
        let remG = sqrtf(max(0.0, targetStdG * targetStdG - (curStdG * gainG) * (curStdG * gainG)))
        let remB = sqrtf(max(0.0, targetStdB * targetStdB - (curStdB * gainB) * (curStdB * gainB)))

        // Estimate inter-channel correlation (grayscale sensor grain vs chroma grain)
        var rng = ROIOps.SplitMix64(seed: seed)
        for i in 0..<count where mask[i] {
            let (nLuma, nChroma) = rng.nextGaussianPair()
            let (_, nChroma2) = rng.nextGaussianPair()
            let addR = remR > 3e-4 ? remR * (0.8 * nLuma + 0.2 * nChroma) : 0
            let addG = remG > 3e-4 ? remG * (0.85 * nLuma + 0.15 * nChroma2) : 0
            let addB = remB > 3e-4 ? remB * (0.8 * nLuma - 0.2 * nChroma) : 0

            synthR[i] = synthR[i] * gainR + addR
            synthG[i] = synthG[i] * gainG + addG
            synthB[i] = synthB[i] * gainB + addB
        }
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
