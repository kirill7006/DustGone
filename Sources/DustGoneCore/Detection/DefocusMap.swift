import Accelerate
import Foundation

/// Fast multi-scale local sharpness / out-of-focus blur estimator over an active ROI.
/// Estimates per-pixel optical blur `sigmaBlur` (`0.5` sharp .. `10.0` soft bokeh) and
/// identifies defocused interior regions (`sigmaBlur >= 1.8`, eroded away from subject silhouette).
public enum DefocusMap: Sendable {

    /// Estimates local blur `sigmaBlur` (`0.5..10.0`) and `isDefocusedMask` for `luma` (`[0, 1]`).
    /// Also used by `HaloRefiner v2` to scale halo capture and feathering proportionally to `sigmaBlur`.
    public static func estimateScale(
        luma: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        rect: PixelRect? = nil,
        defocusedThreshold: Float = 2.2,
        silhouetteErodePx: Int = 14
    ) -> DefocusMapResult {
        let fullRect = rect ?? PixelRect(x: 0, y: 0, width: width, height: height)
        let count = width * height
        guard width >= 12, height >= 12, luma.count >= count else {
            return DefocusMapResult(
                rect: fullRect,
                sigmaBlur: [Float](repeating: 0.5, count: max(0, count)),
                isDefocusedMask: [UInt8](repeating: 0, count: max(0, count)),
                medianSigma: 0.5,
                p90Sigma: 0.5,
                defocusedFraction: 0.0
            )
        }

        // Downsample 2x when larger than 384px for O(1) ~3-6ms estimation, keeping sharp/bokeh scale intact.
        let useDown2x = max(width, height) > 384
        let workLuma: [Float]
        let ww: Int
        let wh: Int
        let scaleFactor: Float
        if useDown2x {
            let down = MorphologyEngine.downsample2xMean(luma, width: width, height: height)
            workLuma = down.data
            ww = down.width
            wh = down.height
            scaleFactor = 2.0
        } else {
            workLuma = luma
            ww = width
            wh = height
            scaleFactor = 1.0
        }

        let wCount = ww * wh
        let g0 = workLuma
        let gProbe1 = MorphologyEngine.gaussianBlur(workLuma, width: ww, height: wh, sigma: 1.5)
        let gProbe2 = MorphologyEngine.gaussianBlur(workLuma, width: ww, height: wh, sigma: 3.2)

        let mag0 = gradientMagnitude(g0, width: ww, height: wh)
        let mag1 = gradientMagnitude(gProbe1, width: ww, height: wh)
        let mag2 = gradientMagnitude(gProbe2, width: ww, height: wh)

        // Smooth local peak gradient energy (boxFilter over 9x9 on working grid) so thin edges
        // and smooth areas around them share stable gradient-energy ratios.
        let peak0 = MorphologyEngine.boxFilter(mag0, width: ww, height: wh, radius: 5)
        let peak1 = MorphologyEngine.boxFilter(mag1, width: ww, height: wh, radius: 5)
        let peak2 = MorphologyEngine.boxFilter(mag2, width: ww, height: wh, radius: 5)

        // Estimate background sensor noise floor from fine-scale high-pass MAD
        var fineDiff = [Float](repeating: 0, count: wCount)
        for i in 0..<wCount {
            fineDiff[i] = abs(g0[i] - gProbe1[i])
        }
        let localNoise = MorphologyEngine.boxFilter(fineDiff, width: ww, height: wh, radius: 6)

        // Compute scale-space sigma estimate at informative pixels where gradient exceeds noise
        var rawSigma = [Float](repeating: 0, count: wCount)
        var weight = [Float](repeating: 0, count: wCount)
        var weightedSigmaSum: Double = 0
        var totalWeight: Double = 0

        let s1: Float = 1.5
        let s2: Float = 3.2
        for i in 0..<wCount {
            let m0 = peak0[i]
            let m1 = peak1[i]
            let m2 = peak2[i]
            let noiseFloor = max(0.0025, 1.8 * localNoise[i])
            guard m0 > noiseFloor && m2 > 0.001 else { continue }

            // Ratio R = |∇I_0| / |∇I_probe| = sqrt(sigma^2 + s_probe^2) / sigma
            let r1 = max(1.015, m0 / max(m1, 1e-5))
            let r2 = max(1.015, m0 / max(m2, 1e-5))

            let sig1 = s1 / sqrtf(max(0.025, r1 * r1 - 1.0))
            let sig2 = s2 / sqrtf(max(0.025, r2 * r2 - 1.0))
            let combined = (0.55 * sig1 + 0.45 * sig2) * scaleFactor
            let clampedSig = min(max(combined, 0.5), 10.0)

            let w = min(max((m0 - noiseFloor) / 0.015, 0.05), 1.0)
            rawSigma[i] = clampedSig * w
            weight[i] = w
            weightedSigmaSum += Double(clampedSig * w)
            totalWeight += Double(w)
        }

        let fallbackSigma: Float = totalWeight > 1e-4 ? Float(weightedSigmaSum / totalWeight) : 0.5

        // Diffuse sigma smoothly across flat interior zones via weighted Gaussian propagation
        let spreadSigma: Float = useDown2x ? 6.0 : 12.0
        let num = MorphologyEngine.gaussianBlur(rawSigma, width: ww, height: wh, sigma: spreadSigma)
        let den = MorphologyEngine.gaussianBlur(weight, width: ww, height: wh, sigma: spreadSigma)
        var workSigma = [Float](repeating: fallbackSigma, count: wCount)
        for i in 0..<wCount {
            if den[i] > 0.012 {
                workSigma[i] = min(max(num[i] / den[i], 0.5), 10.0)
            } else {
                workSigma[i] = fallbackSigma
            }
        }

        let fullSigma: [Float]
        let fullFineNoise: [Float]
        if useDown2x {
            fullSigma = MorphologyEngine.upsampleBilinear(workSigma, srcWidth: ww, srcHeight: wh, dstWidth: width, dstHeight: height)
            fullFineNoise = MorphologyEngine.upsampleBilinear(localNoise, srcWidth: ww, srcHeight: wh, dstWidth: width, dstHeight: height)
        } else {
            fullSigma = workSigma
            fullFineNoise = localNoise
        }

        // Build non-silhouette interior mask for defocused detection
        let interiorMask: [UInt8]
        if let inc = inclusionMask, inc.count >= count {
            let safeErode = min(silhouetteErodePx, max(1, min(width, height) / 14))
            interiorMask = SpecializedDetectors.erodeMaskBytes(inc, width: width, height: height, radius: safeErode)
        } else {
            interiorMask = [UInt8](repeating: 1, count: count)
        }

        var defocusedMask = [UInt8](repeating: 0, count: count)
        var defocusedCount = 0
        var activeCount = 0
        var sampleSigmas: [Float] = []
        let strideStep = max(1, count / 8192)
        sampleSigmas.reserveCapacity(min(8192, count))

        for i in 0..<count {
            let s = fullSigma[i]
            if i % strideStep == 0 && (inclusionMask == nil || inclusionMask![i] != 0) {
                sampleSigmas.append(s)
            }
            if interiorMask[i] != 0 {
                activeCount += 1
                // Require BOTH soft defocus blur (sigma >= 2.2) AND low fine-grain noise floor
                // so pebbled matte plastic grain never enters isDefocusedMask.
                if s >= defocusedThreshold && fullFineNoise[i] < 0.011 {
                    defocusedMask[i] = 1
                    defocusedCount += 1
                }
            }
        }

        let medSig: Float
        let p90Sig: Float
        if !sampleSigmas.isEmpty {
            sampleSigmas.sort()
            medSig = sampleSigmas[sampleSigmas.count / 2]
            p90Sig = sampleSigmas[min(sampleSigmas.count - 1, Int(Float(sampleSigmas.count - 1) * 0.90))]
        } else {
            medSig = fallbackSigma
            p90Sig = fallbackSigma
        }

        let defFrac = activeCount > 0 ? Float(defocusedCount) / Float(activeCount) : 0.0

        return DefocusMapResult(
            rect: fullRect,
            sigmaBlur: fullSigma,
            isDefocusedMask: defocusedMask,
            medianSigma: medSig,
            p90Sigma: p90Sig,
            defocusedFraction: defFrac
        )
    }

    private static func gradientMagnitude(_ src: [Float], width: Int, height: Int) -> [Float] {
        let count = width * height
        var mag = [Float](repeating: 0, count: count)
        guard width >= 3, height >= 3 else { return mag }
        src.withUnsafeBufferPointer { sPtr in
            mag.withUnsafeMutableBufferPointer { mPtr in
                guard let s = sPtr.baseAddress, let m = mPtr.baseAddress else { return }
                for y in 1..<(height - 1) {
                    let ym = (y - 1) * width
                    let yc = y * width
                    let yp = (y + 1) * width
                    for x in 1..<(width - 1) {
                        let gx = ((s[ym + x + 1] - s[ym + x - 1])
                            + 2.0 * (s[yc + x + 1] - s[yc + x - 1])
                            + (s[yp + x + 1] - s[yp + x - 1])) * 0.25
                        let gy = ((s[yp + x - 1] - s[ym + x - 1])
                            + 2.0 * (s[yp + x] - s[ym + x])
                            + (s[yp + x + 1] - s[ym + x + 1])) * 0.25
                        m[yc + x] = hypotf(gx, gy)
                    }
                }
            }
        }
        return mag
    }
}
