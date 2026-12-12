import Accelerate
import Foundation

/// Signal-dependent Poisson-Gaussian sensor noise estimator and weakly-correlated
/// spatial noise synthesizer (`sigma^2(I) = max(0, a * I + b)`), with 4-neighbor
/// Laplacian variance matching so restored regions match sensor grain without over-sharpening.
public struct SensorNoiseModel: Sendable {
    public struct NoiseParameters: Equatable, Sendable {
        public let shotGainA: Float
        public let readFloorB: Float
        public let chromaRatio: Float
        public let targetLap4Variance: Float
        public let sampleCount: Int

        public init(
            shotGainA: Float,
            readFloorB: Float,
            chromaRatio: Float = 0.35,
            targetLap4Variance: Float = 0.0,
            sampleCount: Int = 0
        ) {
            self.shotGainA = max(0.0, shotGainA)
            self.readFloorB = max(0.0, readFloorB)
            self.chromaRatio = min(max(chromaRatio, 0.0), 1.0)
            self.targetLap4Variance = max(0.0, targetLap4Variance)
            self.sampleCount = sampleCount
        }

        @inline(__always)
        public func variance(atIntensity intensity: Float) -> Float {
            max(0.0, shotGainA * max(0.0, intensity) + readFloorB)
        }

        @inline(__always)
        public func stdDev(atIntensity intensity: Float) -> Float {
            sqrtf(variance(atIntensity: intensity))
        }
    }

    public init() {}

    /// Fits `sigma^2(I) = max(0, a * I + b)` across clean-annulus luminance bins using
    /// edge-excluded robust MAD residuals, and records the clean annulus 4-neighbor Laplacian variance.
    public static func fit(
        roi: PlanarFloatROI,
        mask: [Bool],
        edgeShield: [Float]? = nil,
        annulusRadius: Int = 14
    ) -> NoiseParameters {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h
        guard w >= 5, h >= 5, count > 0 else {
            return NoiseParameters(shotGainA: 0, readFloorB: 0, chromaRatio: 0.3, targetLap4Variance: 0, sampleCount: 0)
        }

        let luma = ROIOps.luminance(roi: roi)
        let lowLuma = ROIOps.normalizedGaussianBlur(luma, mask: mask, width: w, height: h, sigma: 1.6)
        let dist = ROIOps.distanceToDefect(mask: mask, width: w, height: h)
        let maxDist = Float(max(3, annulusRadius))

        struct Sample {
            let intensity: Float
            let hfResidual: Float
            let lap4: Float
            let gradMag: Float
            let chromaHF: Float
        }

        var candidates: [Sample] = []
        candidates.reserveCapacity(count / 2)

        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let idx = row + x
                guard !mask[idx], dist[idx] <= maxDist else { continue }
                if let edgeShield, edgeShield.count == count, edgeShield[idx] > 0.35 {
                    continue
                }
                let centerLuma = luma[idx]
                // Exclude clipped highlights / crushed shadows from noise regression
                guard centerLuma > 0.012 && centerLuma < 0.975 else { continue }

                var clean3x3 = true
                for dy in -1...1 {
                    let r = (y + dy) * w
                    if mask[r + x - 1] || mask[r + x] || mask[r + x + 1] {
                        clean3x3 = false
                        break
                    }
                }
                guard clean3x3 else { continue }

                let gx = 0.5 * (lowLuma[row + x + 1] - lowLuma[row + x - 1])
                let gy = 0.5 * (lowLuma[(y + 1) * w + x] - lowLuma[(y - 1) * w + x])
                let gradMag = hypotf(gx, gy)

                let hf = luma[idx] - lowLuma[idx]
                let lap4 = 4.0 * luma[idx] - luma[row + x - 1] - luma[row + x + 1] - luma[(y - 1) * w + x] - luma[(y + 1) * w + x]

                let rlCenter = roi.red[idx] - luma[idx]
                let blCenter = roi.blue[idx] - luma[idx]
                var rlSum: Float = 0
                var blSum: Float = 0
                for dy in -1...1 {
                    let r = (y + dy) * w
                    for dx in -1...1 {
                        let k = r + x + dx
                        rlSum += roi.red[k] - luma[k]
                        blSum += roi.blue[k] - luma[k]
                    }
                }
                let chromaHF = 0.5 * (fabsf(rlCenter - rlSum / 9.0) + fabsf(blCenter - blSum / 9.0))

                candidates.append(Sample(
                    intensity: max(0.0, lowLuma[idx]),
                    hfResidual: hf,
                    lap4: lap4,
                    gradMag: gradMag,
                    chromaHF: chromaHF
                ))
            }
        }

        guard candidates.count >= 12 else {
            return NoiseParameters(shotGainA: 0, readFloorB: 0, chromaRatio: 0.3, targetLap4Variance: 0, sampleCount: candidates.count)
        }

        // Scale-invariant edge exclusion: keep the lowest 65% gradient magnitudes in the annulus
        let sortedGrads = candidates.map(\.gradMag).sorted()
        let gradCutoff = sortedGrads[Int(Float(sortedGrads.count - 1) * 0.65)] + 1e-7
        let flatSamples = candidates.filter { $0.gradMag <= gradCutoff }
        let samples = flatSamples.count >= 8 ? flatSamples : candidates

        var minI = Float.greatestFiniteMagnitude
        var maxI = -Float.greatestFiniteMagnitude
        for s in samples {
            if s.intensity < minI { minI = s.intensity }
            if s.intensity > maxI { maxI = s.intensity }
        }

        // Convert 4-neighbor Laplacian MAD to equivalent white-noise sigma (4*c - L - R - U - D has std = sqrt(20)*sigma)
        let lapSigma = robustMADSigma(samples.map(\.lap4)) / sqrtf(20.0)
        let lap4Sigma = robustMADSigma(samples.map(\.lap4))
        let targetLap4Var = lap4Sigma * lap4Sigma

        let hpSigma = robustMADSigma(samples.map(\.hfResidual)) / 0.952
        // Cap noise sigma tightly to lapSigma (1.05x) so smooth surface texture/curvature
        // never inflates the pixel-scale noise estimate into SharpRatio > 1.15.
        let overallSigma = min(hpSigma, max(lapSigma * 1.05, 1e-6))
        let overallVar = overallSigma * overallSigma

        let chromaSigma = robustMADSigma(samples.map(\.chromaHF)) / 0.943
        let chromaRatio: Float = overallSigma > 1e-6
            ? min(max(chromaSigma / overallSigma, 0.05), 0.85)
            : 0.30

        let span = maxI - minI
        if span < 0.015 || samples.count < 24 {
            let meanI = samples.reduce(0.0) { $0 + Double($1.intensity) } / Double(samples.count)
            let readFrac: Float = meanI > 0.05 ? 0.25 : 1.0
            let readB = overallVar * readFrac
            let gainA = meanI > 0.02 ? max(0.0, (overallVar - readB) / Float(meanI)) : 0.0
            return NoiseParameters(
                shotGainA: gainA,
                readFloorB: readB,
                chromaRatio: chromaRatio,
                targetLap4Variance: targetLap4Var,
                sampleCount: samples.count
            )
        }

        let binCount = 6
        var bins = [[Sample]](repeating: [], count: binCount)
        for s in samples {
            let norm = min(max((s.intensity - minI) / span, 0.0), 0.9999)
            let bIdx = min(binCount - 1, max(0, Int(norm * Float(binCount))))
            bins[bIdx].append(s)
        }

        var binMeans: [Double] = []
        var binVars: [Double] = []
        var binWeights: [Double] = []

        for bin in bins where bin.count >= 6 {
            let binLapS = robustMADSigma(bin.map(\.lap4)) / sqrtf(20.0)
            let binHPS = robustMADSigma(bin.map(\.hfResidual)) / 0.952
            let sigma = Double(min(binHPS, max(binLapS * 1.05, 1e-6)))
            let meanI = bin.reduce(0.0) { $0 + Double($1.intensity) } / Double(bin.count)
            binMeans.append(meanI)
            binVars.append(sigma * sigma)
            binWeights.append(Double(bin.count))
        }

        guard binMeans.count >= 2 else {
            return NoiseParameters(
                shotGainA: 0.0,
                readFloorB: overallVar,
                chromaRatio: chromaRatio,
                targetLap4Variance: targetLap4Var,
                sampleCount: samples.count
            )
        }

        var sumW = 0.0, sumWI = 0.0, sumWV = 0.0, sumWII = 0.0, sumWIV = 0.0
        for k in 0..<binMeans.count {
            let wgt = binWeights[k]
            let x = binMeans[k]
            let y = binVars[k]
            sumW += wgt
            sumWI += wgt * x
            sumWV += wgt * y
            sumWII += wgt * x * x
            sumWIV += wgt * x * y
        }

        let det = sumW * sumWII - sumWI * sumWI
        var a = 0.0
        var b = sumWV / max(1.0, sumW)
        if det > 1e-12 {
            a = (sumW * sumWIV - sumWI * sumWV) / det
            b = (sumWV - a * sumWI) / sumW
        }

        if a < 0.0 {
            let meanI = sumWI / max(1.0, sumW)
            let meanV = max(0.0, sumWV / max(1.0, sumW))
            let minBinV = binVars.min() ?? meanV
            b = min(minBinV, meanV * 0.25)
            a = meanI > 0.02 ? max(0.0, (meanV - b) / meanI) : 0.0
        } else if b < 0.0 {
            b = 0.0
            a = sumWII > 1e-12 ? max(0.0, sumWIV / sumWII) : 0.0
        }

        return NoiseParameters(
            shotGainA: Float(a),
            readFloorB: Float(b),
            chromaRatio: chromaRatio,
            targetLap4Variance: targetLap4Var,
            sampleCount: samples.count
        )
    }

    /// Synthesizes weakly-correlated (`sigma_spatial ~ 0.45 px`) deterministic noise matching
    /// any HF / Laplacian variance deficit inside `mask`. Pixels outside `mask` stay bit-exact.
    public static func synthesizeDeficitNoise(
        restored: PlanarFloatROI,
        mask: [Bool],
        model: NoiseParameters,
        seed: UInt64,
        spatialSigma: Float = 0.45
    ) -> PlanarFloatROI {
        precondition(mask.count == restored.rect.area, "mask count must equal roi.rect.area")
        let w = restored.rect.width
        let h = restored.rect.height
        let count = w * h
        guard w >= 3, h >= 3, count > 0 else { return restored }
        guard model.shotGainA > 0.0 || model.readFloorB > 0.0 else { return restored }

        let luma = ROIOps.luminance(roi: restored)
        let smoothLuma = ROIOps.gaussianBlur(luma, width: w, height: h, sigma: 1.6)

        var maskCount = 0
        var curSqSum: Double = 0.0
        var curLap4SqSum: Double = 0.0
        var lapCount = 0
        var meanIntensity: Double = 0.0

        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let i = row + x
                guard mask[i] else { continue }
                let d = Double(luma[i] - smoothLuma[i])
                curSqSum += d * d
                meanIntensity += Double(max(0.0, smoothLuma[i]))
                maskCount += 1

                if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                    let lap4 = Double(4.0 * luma[i] - luma[i - 1] - luma[i + 1] - luma[i - w] - luma[i + w])
                    curLap4SqSum += lap4 * lap4
                    lapCount += 1
                }
            }
        }
        guard maskCount > 0 else { return restored }

        // Skip truly noiseless synthetic images (e.g. noiseless test gradients)
        let avgTargetStd = model.stdDev(atIntensity: Float(meanIntensity / Double(maskCount)))
        guard avgTargetStd >= 2.5e-5 else { return restored }

        let curVar = Float((curSqSum / Double(maskCount)) / 0.907)
        let curLap4Var = lapCount > 0 ? Float(curLap4SqSum / Double(lapCount)) : 0.0

        // Cap added noise variance strictly by both HF variance deficit AND Laplacian variance deficit
        let lap4Budget = max(0.0, model.targetLap4Variance - curLap4Var)
        // L4 variance of sigma=0.45 px correlated noise is ~16.2 * var
        let maxSafeVarFromLap4 = model.targetLap4Variance > 0.0 ? (lap4Budget / 16.2) : Float.greatestFiniteMagnitude
        if maxSafeVarFromLap4 <= 1e-10 {
            return restored
        }

        var maxDeficitStd: Float = 0.0
        var deficitStd = [Float](repeating: 0.0, count: count)
        for i in 0..<count where mask[i] {
            let lum = smoothLuma[i]
            // Real sensors clip/compress noise in crushed shadows and saturated specular highlights
            guard lum > 0.005 && lum < 0.965 else { continue }
            let hiFade = lum > 0.90 ? max(0.0, (0.965 - lum) / 0.065) : 1.0
            let loFade = lum < 0.025 ? max(0.0, (lum - 0.005) / 0.020) : 1.0
            let clipWeight = hiFade * loFade

            let targetVar = model.variance(atIntensity: lum)
            let hfDeficit = max(0.0, targetVar - curVar)
            let boundedDeficit = min(hfDeficit, maxSafeVarFromLap4) * clipWeight * clipWeight
            if boundedDeficit > 0.0 {
                let sd = sqrtf(boundedDeficit)
                deficitStd[i] = sd
                if sd > maxDeficitStd { maxDeficitStd = sd }
            }
        }
        guard maxDeficitStd >= 2.0e-5 else { return restored }

        var rng = ROIOps.SplitMix64(seed: seed)
        var whiteLuma = [Float](repeating: 0.0, count: count)
        var whiteChroma1 = [Float](repeating: 0.0, count: count)
        var whiteChroma2 = [Float](repeating: 0.0, count: count)
        for i in 0..<count {
            let (g0, g1) = rng.nextGaussianPair()
            let (g2, _) = rng.nextGaussianPair()
            whiteLuma[i] = g0
            whiteChroma1[i] = g1
            whiteChroma2[i] = g2
        }

        let corrLuma = correlateSpatiallyUnitVariance(whiteLuma, width: w, height: h, sigma: spatialSigma)
        let corrC1 = correlateSpatiallyUnitVariance(whiteChroma1, width: w, height: h, sigma: spatialSigma)
        let corrC2 = correlateSpatiallyUnitVariance(whiteChroma2, width: w, height: h, sigma: spatialSigma)

        var minR = Float.greatestFiniteMagnitude, maxR = -Float.greatestFiniteMagnitude
        var minG = Float.greatestFiniteMagnitude, maxG = -Float.greatestFiniteMagnitude
        var minB = Float.greatestFiniteMagnitude, maxB = -Float.greatestFiniteMagnitude
        var hasKnown = false
        for i in 0..<count where !mask[i] {
            hasKnown = true
            if restored.red[i] < minR { minR = restored.red[i] }
            if restored.red[i] > maxR { maxR = restored.red[i] }
            if restored.green[i] < minG { minG = restored.green[i] }
            if restored.green[i] > maxG { maxG = restored.green[i] }
            if restored.blue[i] < minB { minB = restored.blue[i] }
            if restored.blue[i] > maxB { maxB = restored.blue[i] }
        }
        if !hasKnown {
            minR = 0; maxR = 1; minG = 0; maxG = 1; minB = 0; maxB = 1
        }
        let lowR = min(0.0, minR), highR = max(1.0, maxR)
        let lowG = min(0.0, minG), highG = max(1.0, maxG)
        let lowB = min(0.0, minB), highB = max(1.0, maxB)

        let cRatio = model.chromaRatio
        var outR = restored.red
        var outG = restored.green
        var outB = restored.blue

        for i in 0..<count where mask[i] {
            let sd = deficitStd[i]
            guard sd > 0.0 else { continue }
            let nL = corrLuma[i]
            let n1 = corrC1[i]
            let n2 = corrC2[i]

            let addR = sd * (nL + cRatio * 0.45 * n1)
            let addG = sd * (nL - cRatio * 0.22 * n1 + cRatio * 0.22 * n2)
            let addB = sd * (nL - cRatio * 0.45 * n2)

            outR[i] = min(max(outR[i] + addR, lowR), highR)
            outG[i] = min(max(outG[i] + addG, lowG), highG)
            outB[i] = min(max(outB[i] + addB, lowB), highB)
        }

        return PlanarFloatROI(rect: restored.rect, red: outR, green: outG, blue: outB)
    }

    // MARK: - Helpers

    private static func robustMADSigma(_ values: [Float]) -> Float {
        guard values.count >= 4 else { return 0.0 }
        let sorted = values.sorted()
        let mid = sorted[sorted.count / 2]
        var absDevs = [Float](repeating: 0.0, count: sorted.count)
        for i in 0..<sorted.count {
            absDevs[i] = fabsf(sorted[i] - mid)
        }
        absDevs.sort()
        let mad = absDevs[absDevs.count / 2]
        return mad * 1.4826
    }

    private static func correlateSpatiallyUnitVariance(
        _ src: [Float],
        width: Int,
        height: Int,
        sigma: Float
    ) -> [Float] {
        guard sigma > 0.08, width >= 3, height >= 3 else { return src }
        let s2 = 2.0 * sigma * sigma
        let w1 = expf(-1.0 / s2)
        let w0: Float = 1.0
        let l2Norm1D = sqrtf(w0 * w0 + 2.0 * w1 * w1)
        let k0 = w0 / l2Norm1D
        let k1 = w1 / l2Norm1D

        var tmp = [Float](repeating: 0.0, count: width * height)
        var dst = [Float](repeating: 0.0, count: width * height)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let xm = x > 0 ? x - 1 : 0
                let xp = x + 1 < width ? x + 1 : width - 1
                tmp[row + x] = k1 * src[row + xm] + k0 * src[row + x] + k1 * src[row + xp]
            }
        }
        for y in 0..<height {
            let ym = y > 0 ? y - 1 : 0
            let yp = y + 1 < height ? y + 1 : height - 1
            let row = y * width
            let rowM = ym * width
            let rowP = yp * width
            for x in 0..<width {
                dst[row + x] = k1 * tmp[rowM + x] + k0 * tmp[row + x] + k1 * tmp[rowP + x]
            }
        }
        return dst
    }
}
