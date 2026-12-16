import Accelerate
import Foundation

/// Result of specialized 16-bit Float32 material-specific defect detectors.
public struct SpecializedDetectionOutput: Sendable {
    public let width: Int
    public let height: Int
    public let brightDustMask: BitMask
    public let darkDustMask: BitMask
    public let hairMask: BitMask
    public let protectMask: BitMask
    public let uncertainMask: BitMask
    public let smudgeMask: BitMask
    public let smudgeUncertainMask: BitMask
    public let smudgeIsBrightMask: BitMask
    public let compactTangentVerifiedMask: BitMask
    public let tangentZMap: [Float]
    public let estimatedLayerAngleDeg: Float
    public let layerCoherence: Float

    public init(
        width: Int,
        height: Int,
        brightDustMask: BitMask,
        darkDustMask: BitMask,
        hairMask: BitMask,
        protectMask: BitMask,
        uncertainMask: BitMask? = nil,
        smudgeMask: BitMask? = nil,
        smudgeUncertainMask: BitMask? = nil,
        smudgeIsBrightMask: BitMask? = nil,
        compactTangentVerifiedMask: BitMask? = nil,
        tangentZMap: [Float] = [],
        estimatedLayerAngleDeg: Float = 0,
        layerCoherence: Float = 0
    ) {
        self.width = width
        self.height = height
        self.brightDustMask = brightDustMask
        self.darkDustMask = darkDustMask
        self.hairMask = hairMask
        self.protectMask = protectMask
        self.uncertainMask = uncertainMask ?? BitMask(width: width, height: height)
        self.smudgeMask = smudgeMask ?? BitMask(width: width, height: height)
        self.smudgeUncertainMask = smudgeUncertainMask ?? BitMask(width: width, height: height)
        self.smudgeIsBrightMask = smudgeIsBrightMask ?? BitMask(width: width, height: height)
        self.compactTangentVerifiedMask = compactTangentVerifiedMask ?? BitMask(width: width, height: height)
        self.tangentZMap = tangentZMap
        self.estimatedLayerAngleDeg = estimatedLayerAngleDeg
        self.layerCoherence = layerCoherence
    }
}

/// High-precision 16-bit Float32 native implementations and upgrades of specialized
/// physical detectors for FDM 3D-printed layers, smooth molded plastics, and glass/LCD displays.
/// All thresholds and filtering operate natively in Float32 `[0, 1]` without 8-bit quantization.
public enum SpecializedDetectors: Sendable {

    // MARK: - 1. FDM 1D Row-Median & Layer-Angle Detector

    public struct FDMRowConfig: Sendable {
        public var detectBright: Bool
        public var detectDark: Bool
        public var brightThreshold: Float
        public var darkThreshold: Float
        public var rowHalfWindow: Int
        public var edgeErodePx: Int
        public var maxBrightBgLuma: Float
        public var minDarkBgLuma: Float
        public var maxRowMAD: Float
        public var maxStepDiff: Float
        public var maxLocalDensity: Int
        public var dilatePx: Int
        public var estimateLayerAngle: Bool
        public var maxLayerAngleDeg: Float

        public init(
            detectBright: Bool = true,
            detectDark: Bool = true,
            brightThreshold: Float = 24.0 / 255.0,
            darkThreshold: Float = 13.0 / 255.0,
            rowHalfWindow: Int = 9,
            edgeErodePx: Int = 9,
            maxBrightBgLuma: Float = 0.85,
            minDarkBgLuma: Float = 0.18,
            maxRowMAD: Float = 7.5 / 255.0,
            maxStepDiff: Float = 16.0 / 255.0,
            maxLocalDensity: Int = 45,
            dilatePx: Int = 2,
            estimateLayerAngle: Bool = true,
            maxLayerAngleDeg: Float = 18.0
        ) {
            self.detectBright = detectBright
            self.detectDark = detectDark
            self.brightThreshold = brightThreshold
            self.darkThreshold = darkThreshold
            self.rowHalfWindow = max(4, min(16, rowHalfWindow))
            self.edgeErodePx = max(0, edgeErodePx)
            self.maxBrightBgLuma = maxBrightBgLuma
            self.minDarkBgLuma = minDarkBgLuma
            self.maxRowMAD = maxRowMAD
            self.maxStepDiff = maxStepDiff
            self.maxLocalDensity = maxLocalDensity
            self.dilatePx = max(0, dilatePx)
            self.estimateLayerAngle = estimateLayerAngle
            self.maxLayerAngleDeg = maxLayerAngleDeg
        }

        public static func darkFDM(sensitivity: Float = 0.60) -> FDMRowConfig {
            let s = min(max(sensitivity, 0.0), 1.0)
            let bThresh = (28.0 - 9.0 * s) / 255.0
            let dThresh = (17.0 - 5.0 * s) / 255.0
            return FDMRowConfig(
                detectBright: true,
                detectDark: false,
                brightThreshold: bThresh,
                darkThreshold: dThresh,
                rowHalfWindow: 9,
                edgeErodePx: 9,
                maxBrightBgLuma: 78.0 / 255.0 + 0.10 * s,
                minDarkBgLuma: 0.25,
                maxRowMAD: (7.5 + 1.5 * s) / 255.0,
                maxStepDiff: 16.0 / 255.0,
                maxLocalDensity: 45,
                dilatePx: 2
            )
        }

        public static func lightFDM(sensitivity: Float = 0.60) -> FDMRowConfig {
            let s = min(max(sensitivity, 0.0), 1.0)
            let bThresh = (22.0 - 6.0 * s) / 255.0
            let dThresh = (14.5 - 4.5 * s) / 255.0
            return FDMRowConfig(
                detectBright: true,
                detectDark: true,
                brightThreshold: bThresh,
                darkThreshold: dThresh,
                rowHalfWindow: 10,
                edgeErodePx: 9,
                maxBrightBgLuma: 0.92,
                minDarkBgLuma: 0.28,
                maxRowMAD: (7.5 + 1.5 * s) / 255.0,
                maxStepDiff: 16.0 / 255.0,
                maxLocalDensity: 45,
                dilatePx: 2
            )
        }
    }

    /// Estimates the dominant near-horizontal FDM layer line angle in `[-maxAngleDeg, +maxAngleDeg]`
    /// using gradient orientation accumulation on non-edge interior pixels.
    public static func estimateDominantLayerAngleDegrees(
        luma: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        maxAngleDeg: Float = 18.0
    ) -> (angleDeg: Float, coherence: Float) {
        guard width >= 9, height >= 9, luma.count >= width * height else {
            return (0, 0)
        }

        let smoothed = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 0.85)
        let binCount = 73 // 0.5 deg per bin over [-18, +18]
        let binStep = (2.0 * maxAngleDeg) / Float(binCount - 1)
        var histogram = [Double](repeating: 0, count: binCount)

        var jxx: Double = 0
        var jxy: Double = 0
        var jyy: Double = 0
        var totalEnergy: Double = 0

        let step = max(1, min(width, height) / 384)
        smoothed.withUnsafeBufferPointer { sPtr in
            guard let s = sPtr.baseAddress else { return }
            var y = 2
            while y < height - 2 {
                let rowM = (y - 1) * width
                let row = y * width
                let rowP = (y + 1) * width
                var x = 2
                while x < width - 2 {
                    let idx = row + x
                    if let inc = inclusionMask, inc[idx] == 0 {
                        x += step
                        continue
                    }

                    let gx = Double((3.0 * (s[rowM + x + 1] - s[rowM + x - 1])
                        + 10.0 * (s[row + x + 1] - s[row + x - 1])
                        + 3.0 * (s[rowP + x + 1] - s[rowP + x - 1])) / 32.0)
                    let gy = Double((3.0 * (s[rowP + x - 1] - s[rowM + x - 1])
                        + 10.0 * (s[rowP + x] - s[rowM + x])
                        + 3.0 * (s[rowP + x + 1] - s[rowM + x + 1])) / 32.0)

                    let gSq = gx * gx + gy * gy
                    // Reject flat noise and sharp structural step edges/digits
                    if gSq > 1.6e-5 && gSq < 0.0064 {
                        // Layer tangent is perpendicular to gradient: (-gy, gx) or (gy, -gx)
                        var tx = -gy
                        var ty = gx
                        if tx < 0 {
                            tx = -tx
                            ty = -ty
                        }
                        let deg = Float(atan2(ty, tx) * (180.0 / Double.pi))
                        if abs(deg) <= maxAngleDeg {
                            let w = sqrt(gSq)
                            let bin = min(binCount - 1, max(0, Int(((deg + maxAngleDeg) / binStep).rounded())))
                            histogram[bin] += w
                            jxx += gx * gx
                            jxy += gx * gy
                            jyy += gy * gy
                            totalEnergy += gSq
                        }
                    }
                    x += step
                }
                y += step
            }
        }

        guard totalEnergy > 1e-8 else { return (0, 0) }

        // Smooth histogram slightly (3-tap) and find dominant peak
        var bestBin = binCount / 2
        var bestVal: Double = -1
        for i in 0..<binCount {
            let left = i > 0 ? histogram[i - 1] : histogram[i]
            let right = i + 1 < binCount ? histogram[i + 1] : histogram[i]
            let v = 0.25 * left + 0.5 * histogram[i] + 0.25 * right
            if v > bestVal {
                bestVal = v
                bestBin = i
            }
        }

        // Refine peak angle with local parabolic/centroid interpolation around bestBin
        var weightedSum: Double = 0
        var weightSum: Double = 0
        let lo = max(0, bestBin - 2)
        let hi = min(binCount - 1, bestBin + 2)
        for b in lo...hi {
            let deg = Double(-maxAngleDeg) + Double(b) * Double(binStep)
            weightedSum += deg * histogram[b]
            weightSum += histogram[b]
        }
        let refinedDeg = weightSum > 1e-10 ? Float(weightedSum / weightSum) : 0.0

        let trace = jxx + jyy
        let diff = jxx - jyy
        let disc = sqrt(diff * diff + 4.0 * jxy * jxy)
        let lPlus = 0.5 * (trace + disc)
        let lMinus = 0.5 * (trace - disc)
        let coh = trace > 1e-9 ? Float(pow((lPlus - lMinus) / trace, 2.0)) : 0.0

        return (refinedDeg, min(max(coh, 0), 1))
    }

    /// Detects bright dust fibers and/or dark specks along 1D FDM layer lines while guarding
    /// geometric step edges, sharp printed text/bezels, specular highlights, and burst bands.
    public static func detectFDM1DRows(
        luma: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        config: FDMRowConfig = FDMRowConfig()
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        let emptyHair = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)

        guard width >= 12, height >= 12, luma.count >= count else {
            return SpecializedDetectionOutput(
                width: width,
                height: height,
                brightDustMask: brightMask,
                darkDustMask: darkMask,
                hairMask: emptyHair,
                protectMask: guardMask
            )
        }

        let baseInclusion: [UInt8]
        if let inclusionMask, inclusionMask.count >= count {
            baseInclusion = inclusionMask
        } else {
            baseInclusion = [UInt8](repeating: 1, count: count)
        }

        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: config.edgeErodePx)
        var innerSum = 0
        for v in innerMask where v != 0 { innerSum += 1 }
        guard innerSum > 100 else {
            return SpecializedDetectionOutput(
                width: width,
                height: height,
                brightDustMask: brightMask,
                darkDustMask: darkMask,
                hairMask: emptyHair,
                protectMask: guardMask
            )
        }

        let effectiveProtect: [UInt8]
        if let protectMask, protectMask.count >= count {
            effectiveProtect = dilateMaskBytes(protectMask, width: width, height: height, radius: 2)
        } else {
            effectiveProtect = [UInt8](repeating: 0, count: count)
        }

        // Estimate dominant layer angle if enabled
        var angleDeg: Float = 0
        var coh: Float = 0
        if config.estimateLayerAngle {
            let est = estimateDominantLayerAngleDegrees(
                luma: luma,
                width: width,
                height: height,
                inclusionMask: innerMask,
                maxAngleDeg: config.maxLayerAngleDeg
            )
            angleDeg = est.angleDeg
            coh = est.coherence
        }

        let useAngledSampling = abs(angleDeg) >= 0.65 && coh >= 0.25
        let rad = angleDeg * Float.pi / 180.0
        let dirX = cosf(rad)
        let dirY = sinf(rad)

        // Sharp printed-text / bezel step guard: high-contrast 2D local step energy
        let smoothed2D = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 0.7)
        let sharpStepGuard = computeBevelAndTextGuard(smoothed2D, width: width, height: height, textShield: textShield)

        let hpad = config.rowHalfWindow
        let winLen = 2 * hpad + 1
        var rowMed = [Float](repeating: 0, count: count)
        var rowMad = [Float](repeating: 0, count: count)

        luma.withUnsafeBufferPointer { lPtr in
            rowMed.withUnsafeMutableBufferPointer { medPtr in
                rowMad.withUnsafeMutableBufferPointer { madPtr in
                    guard let l = lPtr.baseAddress,
                          let medOut = medPtr.baseAddress,
                          let madOut = madPtr.baseAddress else { return }

                    var window = [Float](repeating: 0, count: winLen)
                    var devs = [Float](repeating: 0, count: winLen)

                    for y in 0..<height {
                        let row = y * width
                        for x in 0..<width {
                            let idx = row + x
                            if innerMask[idx] == 0 || effectiveProtect[idx] != 0 || sharpStepGuard[idx] != 0 {
                                medOut[idx] = l[idx]
                                madOut[idx] = 1.0
                                continue
                            }

                            if !useAngledSampling {
                                for k in -hpad...hpad {
                                    let sx = min(max(x + k, 0), width - 1)
                                    window[k + hpad] = l[row + sx]
                                }
                            } else {
                                let fx = Float(x)
                                let fy = Float(y)
                                for k in -hpad...hpad {
                                    let fk = Float(k)
                                    window[k + hpad] = sampleBilinearClamped(
                                        l,
                                        width: width,
                                        height: height,
                                        x: fx + fk * dirX,
                                        y: fy + fk * dirY
                                    )
                                }
                            }

                            let m = medianOfSmallBuffer(&window, count: winLen)
                            medOut[idx] = m
                            for k in 0..<winLen {
                                devs[k] = abs(window[k] - m)
                            }
                            madOut[idx] = medianOfSmallBuffer(&devs, count: winLen)
                        }
                    }
                }
            }
        }

        var rawBright = [UInt8](repeating: 0, count: count)
        var rawDark = [UInt8](repeating: 0, count: count)
        var anyBright = false
        var anyDark = false

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                if sharpStepGuard[idx] != 0 || effectiveProtect[idx] != 0 {
                    guardMask.set(x, y, true)
                    continue
                }
                guard innerMask[idx] != 0 else { continue }
                guard rowMad[idx] < config.maxRowMAD else { continue }

                // Step-edge guard along layer direction
                let leftVal: Float
                let rightVal: Float
                if !useAngledSampling {
                    let lx = max(0, x - hpad)
                    let rx = min(width - 1, x + hpad)
                    leftVal = rowMed[row + lx]
                    rightVal = rowMed[row + rx]
                } else {
                    let lx = min(max(Int((Float(x) - Float(hpad) * dirX).rounded()), 0), width - 1)
                    let ly = min(max(Int((Float(y) - Float(hpad) * dirY).rounded()), 0), height - 1)
                    let rx = min(max(Int((Float(x) + Float(hpad) * dirX).rounded()), 0), width - 1)
                    let ry = min(max(Int((Float(y) + Float(hpad) * dirY).rounded()), 0), height - 1)
                    leftVal = rowMed[ly * width + lx]
                    rightVal = rowMed[ry * width + rx]
                }
                guard abs(leftVal - rightVal) < config.maxStepDiff else { continue }

                // Perpendicular bilateral donor-symmetry guard: rejects horizontal rims/chamfers
                // and 45-degree corner bevel seams where opposite normal sides differ by > 0.08.
                let perpX = -dirY
                let perpY = dirX
                let med = rowMed[idx]
                let diff = luma[idx] - med
                let effBrightThresh = max(config.brightThreshold, 3.6 * rowMad[idx])
                let effDarkThresh = max(config.darkThreshold, 3.6 * rowMad[idx])

                if config.detectBright && med < config.maxBrightBgLuma && diff > effBrightThresh {
                    if passesPerpBilateralCheck(luma: luma, width: width, height: height, x: x, y: y, nx: perpX, ny: perpY, isBright: true, minContrast: effBrightThresh * 0.45) {
                        rawBright[idx] = 1
                        anyBright = true
                    }
                } else if config.detectDark && med >= config.minDarkBgLuma && -diff > effDarkThresh {
                    if passesPerpBilateralCheck(luma: luma, width: width, height: height, x: x, y: y, nx: perpX, ny: perpY, isBright: false, minContrast: effDarkThresh * 0.45) {
                        rawDark[idx] = 1
                        anyDark = true
                    }
                }
            }
        }

        if anyBright {
            let dens = boxSumBytes(rawBright, width: width, height: height, radius: 18)
            var filtered = [UInt8](repeating: 0, count: count)
            var kept = false
            for i in 0..<count where rawBright[i] != 0 && dens[i] <= config.maxLocalDensity {
                filtered[i] = 1
                kept = true
            }
            if kept {
                let finalBytes = config.dilatePx > 0
                    ? dilateMaskBytes(filtered, width: width, height: height, radius: config.dilatePx)
                    : filtered
                for y in 0..<height {
                    let row = y * width
                    for x in 0..<width {
                        let i = row + x
                        if finalBytes[i] != 0 && innerMask[i] != 0 && effectiveProtect[i] == 0 && sharpStepGuard[i] == 0 {
                            brightMask.set(x, y, true)
                        }
                    }
                }
            }
        }

        if anyDark {
            let dens = boxSumBytes(rawDark, width: width, height: height, radius: 18)
            var filtered = [UInt8](repeating: 0, count: count)
            var kept = false
            for i in 0..<count where rawDark[i] != 0 && dens[i] <= config.maxLocalDensity {
                filtered[i] = 1
                kept = true
            }
            if kept {
                let finalBytes = config.dilatePx > 0
                    ? dilateMaskBytes(filtered, width: width, height: height, radius: config.dilatePx)
                    : filtered
                for y in 0..<height {
                    let row = y * width
                    for x in 0..<width {
                        let i = row + x
                        if finalBytes[i] != 0 && innerMask[i] != 0 && effectiveProtect[i] == 0 && sharpStepGuard[i] == 0 {
                            darkMask.set(x, y, true)
                        }
                    }
                }
            }
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: emptyHair,
            protectMask: guardMask,
            estimatedLayerAngleDeg: angleDeg,
            layerCoherence: coh
        )
    }

    // MARK: - 2. Smooth Molded Plastic 2D Detector (Specks + Faint Curved Hair)

    public struct SmoothPlasticConfig: Sendable {
        public var detectBright: Bool
        public var detectDark: Bool
        public var detectFaintHairs: Bool
        public var darkThreshold: Float
        public var brightThreshold: Float
        public var medianRadius: Int
        public var edgeErodePx: Int
        public var maxLocalGrad: Float
        public var minDarkBgLuma: Float
        public var maxBrightBgLuma: Float
        public var maxClusterDensity: Int?
        public var minHairDelta: Float
        public var maxHairDelta: Float
        public var dilatePx: Int

        public init(
            detectBright: Bool = true,
            detectDark: Bool = true,
            detectFaintHairs: Bool = true,
            darkThreshold: Float = 11.0 / 255.0,
            brightThreshold: Float = 14.0 / 255.0,
            medianRadius: Int = 7,
            edgeErodePx: Int = 8,
            maxLocalGrad: Float = 6.0 / 255.0,
            minDarkBgLuma: Float = 0.0,
            maxBrightBgLuma: Float = 0.94,
            maxClusterDensity: Int? = 85,
            minHairDelta: Float = 4.0 / 255.0,
            maxHairDelta: Float = 24.0 / 255.0,
            dilatePx: Int = 2
        ) {
            self.detectBright = detectBright
            self.detectDark = detectDark
            self.detectFaintHairs = detectFaintHairs
            self.darkThreshold = darkThreshold
            self.brightThreshold = brightThreshold
            self.medianRadius = max(2, min(12, medianRadius))
            self.edgeErodePx = max(0, edgeErodePx)
            self.maxLocalGrad = maxLocalGrad
            self.minDarkBgLuma = minDarkBgLuma
            self.maxBrightBgLuma = maxBrightBgLuma
            self.maxClusterDensity = maxClusterDensity
            self.minHairDelta = minHairDelta
            self.maxHairDelta = maxHairDelta
            self.dilatePx = max(0, dilatePx)
        }

        public static func tuned(sensitivity: Float = 0.60, hairSensitivity: Float = 0.65) -> SmoothPlasticConfig {
            let s = min(max(sensitivity, 0.0), 1.0)
            let hs = min(max(hairSensitivity, 0.0), 1.0)
            return SmoothPlasticConfig(
                darkThreshold: (13.0 - 4.0 * s) / 255.0,
                brightThreshold: (16.0 - 4.0 * s) / 255.0,
                minHairDelta: (5.2 - 2.0 * hs) / 255.0,
                maxHairDelta: 24.0 / 255.0
            )
        }
    }

    /// Detects dark & bright dust specks + faint low-contrast curved fibers on smooth molded plastic.
    public static func detectSmoothPlastic(
        luma: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        config: SmoothPlasticConfig = SmoothPlasticConfig()
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        var hairMask = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)

        guard width >= 12, height >= 12, luma.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        let baseInclusion = (inclusionMask != nil && inclusionMask!.count >= count)
            ? inclusionMask!
            : [UInt8](repeating: 1, count: count)
        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: config.edgeErodePx)
        let softInnerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: max(1, config.edgeErodePx / 2))

        let effectiveProtect: [UInt8]
        if let protectMask, protectMask.count >= count {
            effectiveProtect = dilateMaskBytes(protectMask, width: width, height: height, radius: 2)
        } else {
            effectiveProtect = [UInt8](repeating: 0, count: count)
        }

        // 15x15 (radius=7) fast 12-bit Huang sliding median in Float32 + local HF MAD noise estimate
        let med = median2D12Bit(luma, width: width, height: height, radius: config.medianRadius)
        let medBlur = MorphologyEngine.boxFilter(med, width: width, height: height, radius: 3)
        let hfMAD = estimateLocalHighFreqMAD(luma: luma, width: width, height: height, radius: 10)

        var smoothArea = [Bool](repeating: false, count: count)
        for i in 0..<count {
            let localGrad = abs(med[i] - medBlur[i])
            let textBlocked = (textShield != nil && i < textShield!.count) ? textShield![i] >= 0.45 : false
            smoothArea[i] = localGrad < config.maxLocalGrad && !textBlocked && effectiveProtect[i] == 0
            if !smoothArea[i] || effectiveProtect[i] != 0 {
                guardMask.set(i % width, i / width, true)
            }
        }

        var rawBright = [UInt8](repeating: 0, count: count)
        var rawDark = [UInt8](repeating: 0, count: count)
        var anyBright = false
        var anyDark = false

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                guard innerMask[i] != 0, smoothArea[i] else { continue }
                let m = med[i]
                let g = luma[i]
                let noiseFloor = 3.8 * hfMAD[i]
                let effDark = max(config.darkThreshold, noiseFloor)
                let effBright = max(config.brightThreshold, noiseFloor)
                if config.detectDark && m >= config.minDarkBgLuma && (m - g) > effDark {
                    if passes4AxisBilateralCheck(luma: luma, width: width, height: height, x: x, y: y, isBright: false, minContrast: effDark * 0.45) {
                        rawDark[i] = 1
                        anyDark = true
                    }
                } else if config.detectBright && m <= config.maxBrightBgLuma && (g - m) > effBright {
                    if passes4AxisBilateralCheck(luma: luma, width: width, height: height, x: x, y: y, isBright: true, minContrast: effBright * 0.45) {
                        rawBright[i] = 1
                        anyBright = true
                    }
                }
            }
        }

        let outerSafe = erodeMaskBytes(baseInclusion, width: width, height: height, radius: 1)

        if anyDark {
            if let maxDens = config.maxClusterDensity {
                let dens = boxSumBytes(rawDark, width: width, height: height, radius: 18)
                for i in 0..<count where rawDark[i] != 0 && dens[i] > maxDens {
                    rawDark[i] = 0
                }
            }
            let finalDark = config.dilatePx > 0
                ? dilateMaskBytes(rawDark, width: width, height: height, radius: config.dilatePx)
                : rawDark
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    if finalDark[i] != 0 && outerSafe[i] != 0 && effectiveProtect[i] == 0 {
                        darkMask.set(x, y, true)
                    }
                }
            }
        }

        if anyBright {
            if let maxDens = config.maxClusterDensity {
                let dens = boxSumBytes(rawBright, width: width, height: height, radius: 18)
                for i in 0..<count where rawBright[i] != 0 && dens[i] > maxDens {
                    rawBright[i] = 0
                }
            }
            let finalBright = config.dilatePx > 0
                ? dilateMaskBytes(rawBright, width: width, height: height, radius: config.dilatePx)
                : rawBright
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    if finalBright[i] != 0 && outerSafe[i] != 0 && effectiveProtect[i] == 0 {
                        brightMask.set(x, y, true)
                    }
                }
            }
        }

        // Faint curved hair multiscale matched filter (4..18/255 delta, ridge-continuity verified)
        if config.detectFaintHairs {
            hairMask = detectFaintCurvedHairs(
                luma: luma,
                medianBG: med,
                width: width,
                height: height,
                validMask: softInnerMask,
                smoothArea: smoothArea,
                protectMask: effectiveProtect,
                minDelta: config.minHairDelta,
                maxDelta: config.maxHairDelta
            )
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: hairMask,
            protectMask: guardMask
        )
    }

    // MARK: - 3. Glass / LCD Dark-Digit Guard & Bright Speck Detector

    public struct GlassDisplayConfig: Sendable {
        public var speckThreshold: Float
        public var medianRadius: Int
        public var edgeErodePx: Int
        public var darkFeatureCeiling: Float
        public var darkFeatureMargin: Float
        public var darkFeatureBufferPx: Int
        public var dilatePx: Int

        public init(
            speckThreshold: Float = 18.0 / 255.0,
            medianRadius: Int = 4,
            edgeErodePx: Int = 7,
            darkFeatureCeiling: Float = 88.0 / 255.0,
            darkFeatureMargin: Float = 18.0 / 255.0,
            darkFeatureBufferPx: Int = 6,
            dilatePx: Int = 2
        ) {
            self.speckThreshold = speckThreshold
            self.medianRadius = max(2, min(8, medianRadius))
            self.edgeErodePx = max(0, edgeErodePx)
            self.darkFeatureCeiling = darkFeatureCeiling
            self.darkFeatureMargin = darkFeatureMargin
            self.darkFeatureBufferPx = max(1, darkFeatureBufferPx)
            self.dilatePx = max(0, dilatePx)
        }

        public static func tuned(sensitivity: Float = 0.60) -> GlassDisplayConfig {
            let s = min(max(sensitivity, 0.0), 1.0)
            return GlassDisplayConfig(
                speckThreshold: (20.0 - 4.0 * s) / 255.0,
                medianRadius: 4,
                edgeErodePx: 7,
                darkFeatureCeiling: 88.0 / 255.0,
                darkFeatureMargin: 18.0 / 255.0,
                darkFeatureBufferPx: 6,
                dilatePx: 2
            )
        }
    }

    /// Detects bright dust specks on glass / LCD displays while automatically masking dark
    /// high-contrast digits, icons, and text (`darkThreshold = min(88/255, p75 - margin)`,
    /// dilated by `5..7 px`) so display readouts (`22.5°C`, icons) receive 0 false positives.
    public static func detectGlassDisplay(
        luma: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        config: GlassDisplayConfig = GlassDisplayConfig()
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        let emptyDark = BitMask(width: width, height: height)
        let emptyHair = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)

        guard width >= 9, height >= 9, luma.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: emptyDark,
                hairMask: emptyHair, protectMask: guardMask
            )
        }

        let baseInclusion = (inclusionMask != nil && inclusionMask!.count >= count)
            ? inclusionMask!
            : [UInt8](repeating: 1, count: count)
        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: config.edgeErodePx)

        // Compute 75th percentile of interior luminance via 4096-bin histogram
        var hist = [Int](repeating: 0, count: 4096)
        var innerCount = 0
        for i in 0..<count where innerMask[i] != 0 {
            let bin = min(4095, max(0, Int(luma[i] * 4095.0 + 0.5)))
            hist[bin] += 1
            innerCount += 1
        }
        guard innerCount > 100 else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: emptyDark,
                hairMask: emptyHair, protectMask: guardMask
            )
        }

        let targetRank = Int((Double(innerCount) * 0.75).rounded())
        var cum = 0
        var p75Bin = 2048
        for b in 0..<4096 {
            cum += hist[b]
            if cum >= targetRank {
                p75Bin = b
                break
            }
        }
        let bgP75 = Float(p75Bin) / 4095.0
        let darkThreshold = min(config.darkFeatureCeiling, bgP75 - config.darkFeatureMargin)

        // Build dilated dark digit/icon protection mask (excluding tiny isolated compact spots and >42% tile over-masks) + caller protectMask
        var darkFeatureRaw = [UInt8](repeating: 0, count: count)
        for i in 0..<count where luma[i] < darkThreshold {
            darkFeatureRaw[i] = 1
        }
        var darkProtected = buildFilteredGlassDigitProtect(
            rawDigits: &darkFeatureRaw,
            baseInclusion: baseInclusion,
            width: width,
            height: height,
            dilateRadius: config.darkFeatureBufferPx
        )

        // Also guard high-contrast digit/icon boundary halos where darkProtected meets bright bezel
        if let protectMask, protectMask.count >= count {
            for i in 0..<count where protectMask[i] != 0 {
                darkProtected[i] = 1
            }
        }

        for y in 0..<height {
            let row = y * width
            for x in 0..<width where darkProtected[row + x] != 0 {
                guardMask.set(x, y, true)
            }
        }

        // 9x9 (radius=4) fast 12-bit 2D median + local HF MAD noise floor
        let med = median2D12Bit(luma, width: width, height: height, radius: config.medianRadius)
        let hfMAD = estimateLocalHighFreqMAD(luma: luma, width: width, height: height, radius: 10)

        var rawSpecks = [UInt8](repeating: 0, count: count)
        var anySpeck = false
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                guard innerMask[i] != 0, darkProtected[i] == 0 else { continue }
                let effThresh = max(config.speckThreshold, 3.8 * hfMAD[i])
                if (luma[i] - med[i]) > effThresh {
                    if passes4AxisBilateralCheck(luma: luma, width: width, height: height, x: x, y: y, isBright: true, minContrast: effThresh * 0.45) {
                        rawSpecks[i] = 1
                        anySpeck = true
                    }
                }
            }
        }

        if anySpeck {
            let finalBytes = config.dilatePx > 0
                ? dilateMaskBytes(rawSpecks, width: width, height: height, radius: config.dilatePx)
                : rawSpecks
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    if finalBytes[i] != 0 && innerMask[i] != 0 && darkProtected[i] == 0 {
                        brightMask.set(x, y, true)
                    }
                }
            }
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: emptyDark,
            hairMask: emptyHair,
            protectMask: guardMask
        )
    }

    // MARK: - Faint Curved Hair Multiscale Matched Filter

    /// Multi-scale Steger/Hessian + matched-profile ridge continuity detector for faint
    /// curved fibers (4..18/255 luma delta) on smooth surfaces.
    private static func detectFaintCurvedHairs(
        luma: [Float],
        medianBG: [Float],
        width: Int,
        height: Int,
        validMask: [UInt8],
        smoothArea: [Bool],
        protectMask: [UInt8],
        minDelta: Float,
        maxDelta: Float
    ) -> BitMask {
        let count = width * height
        var outMask = BitMask(width: width, height: height)
        guard width >= 9, height >= 9 else { return outMask }

        // High-pass residual relative to smooth 2D median keeps faint curved fibers crisp
        var residual = [Float](repeating: 0, count: count)
        for i in 0..<count {
            residual[i] = luma[i] - medianBG[i]
        }

        let scales: [Float] = [1.0, 1.8, 2.6]
        var bestScore = [Float](repeating: 0, count: count)
        var bestPolarity = [Int8](repeating: 0, count: count)
        var bestTx = [Float](repeating: 0, count: count)
        var bestTy = [Float](repeating: 0, count: count)

        for sigma in scales {
            let sm = MorphologyEngine.gaussianBlur(residual, width: width, height: height, sigma: sigma)
            let s2 = sigma * sigma
            let dSide = max(2.2, 2.0 * sigma)

            sm.withUnsafeBufferPointer { smPtr in
                residual.withUnsafeBufferPointer { resPtr in
                    guard let s = smPtr.baseAddress, let r = resPtr.baseAddress else { return }
                    for y in 2..<(height - 2) {
                        let rowM = (y - 1) * width
                        let row = y * width
                        let rowP = (y + 1) * width
                        for x in 2..<(width - 2) {
                            let idx = row + x
                            guard validMask[idx] != 0, smoothArea[idx], protectMask[idx] == 0 else { continue }

                            let centerRes = r[idx]
                            let absCenter = abs(centerRes)
                            guard absCenter >= minDelta * 0.65 && absCenter <= maxDelta * 1.6 else { continue }

                            let c = s[idx]
                            let lx1 = 0.5 * (s[row + x + 1] - s[row + x - 1])
                            let ly1 = 0.5 * (s[rowP + x] - s[rowM + x])
                            let lxx = s2 * (s[row + x - 1] - 2.0 * c + s[row + x + 1])
                            let lyy = s2 * (s[rowM + x] - 2.0 * c + s[rowP + x])
                            let lxy = s2 * 0.25 * (
                                s[rowP + x + 1] - s[rowP + x - 1]
                                - s[rowM + x + 1] + s[rowM + x - 1]
                            )

                            let trace = lxx + lyy
                            let diff = lxx - lyy
                            let disc = sqrtf(diff * diff + 4.0 * lxy * lxy)
                            let eigA = 0.5 * (trace + disc)
                            let eigB = 0.5 * (trace - disc)
                            let (lambda1, lambda2) = abs(eigA) <= abs(eigB) ? (eigA, eigB) : (eigB, eigA)
                            let absL2 = abs(lambda2)
                            guard absL2 > 0.004 else { continue }

                            // Curvilinear anisotropy (suppresses compact circular specks)
                            let rb = abs(lambda1) / absL2
                            let anisotropy = expf(-(rb * rb) / 0.55)
                            guard anisotropy > 0.24 else { continue }

                            // Principal normal
                            let v1x = lxy, v1y = lambda2 - lxx
                            let v2x = lambda2 - lyy, v2y = lxy
                            let n1Sq = v1x * v1x + v1y * v1y
                            let n2Sq = v2x * v2x + v2y * v2y
                            let nx: Float
                            let ny: Float
                            if n1Sq >= n2Sq && n1Sq > 1e-12 {
                                let inv = 1.0 / sqrtf(n1Sq)
                                nx = v1x * inv
                                ny = v1y * inv
                            } else if n2Sq > 1e-12 {
                                let inv = 1.0 / sqrtf(n2Sq)
                                nx = v2x * inv
                                ny = v2y * inv
                            } else {
                                continue
                            }

                            // Steger centerline subpixel check
                            let gradN = lx1 * nx + ly1 * ny
                            let subpixelOff = abs(gradN) / max(absL2 / s2, 1e-6)
                            guard subpixelOff <= 0.95 else { continue }

                            // Bilateral symmetry on residual along normal
                            let fx = Float(x), fy = Float(y)
                            let rPlus = sampleBilinearClamped(r, width: width, height: height, x: fx + dSide * nx, y: fy + dSide * ny)
                            let rMinus = sampleBilinearClamped(r, width: width, height: height, x: fx - dSide * nx, y: fy - dSide * ny)
                            let isBright = lambda2 < 0
                            let pPlus = isBright ? (centerRes - rPlus) : (rPlus - centerRes)
                            let pMinus = isBright ? (centerRes - rMinus) : (rMinus - centerRes)
                            let minP = min(pPlus, pMinus)
                            let maxP = max(pPlus, pMinus)
                            guard minP >= minDelta, maxP > 1e-5 else { continue }
                            let sym = minP / maxP
                            guard sym >= 0.35 else { continue }

                            let score = (minP / max(minDelta, 1e-4)) * anisotropy * sqrtf(sym)
                            if score > bestScore[idx] {
                                bestScore[idx] = score
                                bestPolarity[idx] = isBright ? 1 : -1
                                bestTx[idx] = -ny
                                bestTy[idx] = nx
                            }
                        }
                    }
                }
            }
        }

        // Tangent-aligned hysteresis linking requiring curved fiber continuity (min 7 px & span >= 6)
        var visited = [UInt8](repeating: 0, count: count)
        var queue = [Int]()
        var comp = [Int]()
        let tHigh: Float = 1.15
        let tLow: Float = 0.55

        for idx in 0..<count {
            guard visited[idx] == 0, bestScore[idx] >= tHigh, bestPolarity[idx] != 0 else { continue }
            let targetPol = bestPolarity[idx]
            visited[idx] = 1
            queue.removeAll(keepingCapacity: true)
            comp.removeAll(keepingCapacity: true)
            queue.append(idx)
            var head = 0

            while head < queue.count {
                let cur = queue[head]
                head += 1
                comp.append(cur)
                let cx = cur % width
                let cy = cur / width
                let ctx = bestTx[cur]
                let cty = bestTy[cur]

                for dy in -1...1 {
                    let ny = cy + dy
                    guard ny >= 0, ny < height else { continue }
                    for dx in -1...1 where (dx != 0 || dy != 0) {
                        let nx = cx + dx
                        guard nx >= 0, nx < width else { continue }
                        let nIdx = ny * width + nx
                        guard visited[nIdx] == 0, bestPolarity[nIdx] == targetPol, bestScore[nIdx] >= tLow else { continue }
                        let dot = abs(ctx * bestTx[nIdx] + cty * bestTy[nIdx])
                        if bestScore[nIdx] >= tHigh || dot >= 0.58 {
                            visited[nIdx] = 1
                            queue.append(nIdx)
                        }
                    }
                }
            }

            if comp.count >= 7 {
                var minX = width, maxX = -1, minY = height, maxY = -1
                for p in comp {
                    let px = p % width
                    let py = p / width
                    if px < minX { minX = px }
                    if px > maxX { maxX = px }
                    if py < minY { minY = py }
                    if py > maxY { maxY = py }
                }
                if max(maxX - minX + 1, maxY - minY + 1) >= 6 {
                    for p in comp {
                        outMask.set(p % width, p / width, true)
                    }
                }
            }
        }

        return outMask
    }

    // MARK: - Bilateral Donor-Symmetry & Local Noise Helpers

    /// Estimates local high-frequency sensor/surface grain MAD (`1.2533 * E[|L - box3(L)|]`)
    /// eroded gently so dust peaks don't inflate their own surround.
    private static func estimateLocalHighFreqMAD(
        luma: [Float],
        width: Int,
        height: Int,
        radius: Int
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let smooth = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 1.0)
        var absDiff = [Float](repeating: 0, count: count)
        for i in 0..<count {
            absDiff[i] = abs(luma[i] - smooth[i])
        }
        var mad = MorphologyEngine.boxFilter(absDiff, width: width, height: height, radius: radius)
        var scale: Float = 1.45
        mad.withUnsafeMutableBufferPointer { mPtr in
            vDSP_vsmul(mPtr.baseAddress!, 1, &scale, mPtr.baseAddress!, 1, vDSP_Length(count))
        }
        return MorphologyEngine.erode(mad, width: width, height: height, radius: max(4, radius / 2), usePyramidForLargeRadii: false)
    }

    /// Verifies that opposite sides along perpendicular normal `(nx, ny)` have similar background
    /// luma (`|L_pos - L_neg| <= 0.085` on sustained step) and both stand out from the defect,
    /// rejecting chamfer rims and 45-degree corner bevel seams.
    @inline(__always)
    private static func passesPerpBilateralCheck(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        nx: Float,
        ny: Float,
        isBright: Bool,
        minContrast: Float
    ) -> Bool {
        let fx = Float(x)
        let fy = Float(y)
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0

        return luma.withUnsafeBufferPointer { lPtr -> Bool in
            guard let l = lPtr.baseAddress else { return false }
            let p6 = sampleBilinearClamped(l, width: width, height: height, x: fx + 6.0 * nx, y: fy + 6.0 * ny)
            let m6 = sampleBilinearClamped(l, width: width, height: height, x: fx - 6.0 * nx, y: fy - 6.0 * ny)
            let p10 = sampleBilinearClamped(l, width: width, height: height, x: fx + 10.0 * nx, y: fy + 10.0 * ny)
            let m10 = sampleBilinearClamped(l, width: width, height: height, x: fx - 10.0 * nx, y: fy - 10.0 * ny)

            // Reject sustained step across normal (bevel/chamfer/edge)
            let d6 = p6 - m6
            let d10 = p10 - m10
            if (d6 * d10 > 0) && abs(d6) > 0.085 && abs(d10) > 0.085 {
                return false
            }

            // Must stand out on both sides at either d=6 or d=10
            let ok6 = (sign * (center - p6) >= minContrast) && (sign * (center - m6) >= minContrast)
            let ok10 = (sign * (center - p10) >= minContrast) && (sign * (center - m10) >= minContrast)
            return ok6 || ok10
        }
    }

    @inline(__always)
    private static func passes4AxisBilateralCheck(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        isBright: Bool,
        minContrast: Float,
        distances: (Float, Float) = (6.0, 11.0),
        maxStepAsymmetry: Float = 0.085
    ) -> Bool {
        let fx = Float(x)
        let fy = Float(y)
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0
        let dirs: [(Float, Float)] = [(1, 0), (0, 1), (0.70710677, 0.70710677), (-0.70710677, 0.70710677)]
        let dNear = distances.0
        let dFar = distances.1

        return luma.withUnsafeBufferPointer { lPtr -> Bool in
            guard let l = lPtr.baseAddress else { return false }
            var goodAxes = 0
            for (ux, uy) in dirs {
                let p6 = sampleBilinearClamped(l, width: width, height: height, x: fx + dNear * ux, y: fy + dNear * uy)
                let m6 = sampleBilinearClamped(l, width: width, height: height, x: fx - dNear * ux, y: fy - dNear * uy)
                let p11 = sampleBilinearClamped(l, width: width, height: height, x: fx + dFar * ux, y: fy + dFar * uy)
                let m11 = sampleBilinearClamped(l, width: width, height: height, x: fx - dFar * ux, y: fy - dFar * uy)

                let step6 = p6 - m6
                let step11 = p11 - m11
                if (step6 * step11 > 0) && abs(step6) > maxStepAsymmetry && abs(step11) > maxStepAsymmetry {
                    continue
                }
                let ok6 = (sign * (center - p6) >= minContrast) && (sign * (center - m6) >= minContrast)
                let ok11 = (sign * (center - p11) >= minContrast) && (sign * (center - m11) >= minContrast)
                if ok6 || ok11 {
                    goodAxes += 1
                }
            }
            return goodAxes >= 3
        }
    }

    // MARK: - Sharp Printed Text & Bevel Step Guard

    private static func computeBevelAndTextGuard(
        _ smoothed: [Float],
        width: Int,
        height: Int,
        textShield: [Float]?
    ) -> [UInt8] {
        let count = width * height
        var rawEdge = [UInt8](repeating: 0, count: count)
        var stepEdgeMask = [UInt8](repeating: 0, count: count)

        smoothed.withUnsafeBufferPointer { sPtr in
            guard let s = sPtr.baseAddress else { return }
            for y in 1..<(height - 1) {
                let rowM = (y - 1) * width
                let row = y * width
                let rowP = (y + 1) * width
                for x in 1..<(width - 1) {
                    let idx = row + x
                    let gx = (s[rowM + x + 1] - s[rowM + x - 1]
                        + 2.0 * (s[row + x + 1] - s[row + x - 1])
                        + s[rowP + x + 1] - s[rowP + x - 1]) * 0.125
                    let gy = (s[rowP + x - 1] - s[rowM + x - 1]
                        + 2.0 * (s[rowP + x] - s[rowM + x])
                        + s[rowP + x + 1] - s[rowM + x + 1]) * 0.125
                    let mag = hypotf(gx, gy)
                    if mag > 0.08 {
                        rawEdge[idx] = 1
                        // Distinguish structural bezel step edges (sustained jump across +-10px normal)
                        // from isolated dust specks (which return to the same background on both sides).
                        let nx = gx / mag
                        let ny = gy / mag
                        let fx = Float(x)
                        let fy = Float(y)
                        let lPlus = sampleBilinearClamped(s, width: width, height: height, x: fx + 10.0 * nx, y: fy + 10.0 * ny)
                        let lMinus = sampleBilinearClamped(s, width: width, height: height, x: fx - 10.0 * nx, y: fy - 10.0 * ny)
                        let c = s[idx]
                        let dPlus = lPlus - c
                        let dMinus = c - lMinus
                        if abs(lPlus - lMinus) >= 0.10 && (dPlus * dMinus) >= 0 {
                            stepEdgeMask[idx] = 1
                        }
                    }
                }
            }
        }

        // Guard multi-character printed text/digits over a 33x33 (radius=16) neighborhood
        // so isolated specks (even crisp r=2..5 dust) never trigger the text-cluster guard.
        let dens33 = boxSumBytes(rawEdge, width: width, height: height, radius: 16)
        let stepDens9 = boxSumBytes(stepEdgeMask, width: width, height: height, radius: 4)
        var denseMask = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            if let ts = textShield, i < ts.count, ts[i] >= 0.52 {
                denseMask[i] = 1
            } else if rawEdge[i] != 0 && dens33[i] >= 55 {
                denseMask[i] = 1
            } else if stepEdgeMask[i] != 0 && stepDens9[i] >= 5 {
                denseMask[i] = 1
            }
        }
        return dilateMaskBytes(denseMask, width: width, height: height, radius: 2)
    }

    // MARK: - Fast Float32 Primitives (Exact Small Median, 12-bit Huang 2D Median, O(HW) Mask Ops)

    /// Exact in-place median on a small scratch buffer using insertion sort (fastest for N <= 29).
    @inline(__always)
    private static func medianOfSmallBuffer(_ buf: inout [Float], count n: Int) -> Float {
        var i = 1
        while i < n {
            let key = buf[i]
            var j = i - 1
            while j >= 0 && buf[j] > key {
                buf[j + 1] = buf[j]
                j -= 1
            }
            buf[j + 1] = key
            i += 1
        }
        return buf[n >> 1]
    }

    /// Fast O(r * H * W) 12-bit (4096-level, 16x finer than 8-bit) 2D sliding median filter
    /// using a 64x64 two-level coarse/fine histogram.
    public static func median2D12Bit(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int
    ) -> [Float] {
        let count = width * height
        guard width > 0, height > 0, src.count >= count else { return [] }
        guard radius > 0 else { return Array(src.prefix(count)) }

        var q = [UInt16](repeating: 0, count: count)
        src.withUnsafeBufferPointer { sPtr in
            q.withUnsafeMutableBufferPointer { qPtr in
                guard let s = sPtr.baseAddress, let qp = qPtr.baseAddress else { return }
                for i in 0..<count {
                    let v = min(max(s[i], 0.0), 1.0)
                    qp[i] = UInt16(v * 4095.0 + 0.5)
                }
            }
        }

        var out = [Float](repeating: 0, count: count)
        let k = 2 * radius + 1
        let targetRank = (k * k) >> 1
        let inv4095: Float = 1.0 / 4095.0

        struct ConstU16Box: @unchecked Sendable { let ptr: UnsafePointer<UInt16> }
        struct MutFloatBox: @unchecked Sendable { let ptr: UnsafeMutablePointer<Float> }

        let chunkRows = (count >= 16384 && height >= 64) ? max(32, (height + 3) / 4) : height
        let numChunks = max(1, (height + chunkRows - 1) / chunkRows)

        q.withUnsafeBufferPointer { qPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                guard let qb = qPtr.baseAddress, let ob = oPtr.baseAddress else { return }
                let qBox = ConstU16Box(ptr: qb)
                let oBox = MutFloatBox(ptr: ob)

                let processRows: @Sendable (Int, Int) -> Void = { yStart, yEnd in
                    let qp = qBox.ptr
                    let op = oBox.ptr
                    var fineHist = [Int32](repeating: 0, count: 4096)
                    var coarseHist = [Int32](repeating: 0, count: 64)
                    fineHist.withUnsafeMutableBufferPointer { fPtr in
                        coarseHist.withUnsafeMutableBufferPointer { cPtr in
                            guard let fh = fPtr.baseAddress, let ch = cPtr.baseAddress else { return }

                            @inline(__always)
                            func addBin(_ bin: Int) {
                                fh[bin] &+= 1
                                ch[bin >> 6] &+= 1
                            }

                            @inline(__always)
                            func remBin(_ bin: Int) {
                                fh[bin] &-= 1
                                ch[bin >> 6] &-= 1
                            }

                            @inline(__always)
                            func findMedianBin() -> Int {
                                var cum: Int32 = 0
                                var cIdx = 0
                                let target = Int32(targetRank)
                                while cIdx < 63 && cum + ch[cIdx] <= target {
                                    cum += ch[cIdx]
                                    cIdx += 1
                                }
                                var fIdx = cIdx << 6
                                let fEnd = fIdx + 64
                                while fIdx < fEnd - 1 && cum + fh[fIdx] <= target {
                                    cum += fh[fIdx]
                                    fIdx += 1
                                }
                                return fIdx
                            }

                            for y in yStart..<yEnd {
                                memset(fh, 0, 4096 * MemoryLayout<Int32>.stride)
                                memset(ch, 0, 64 * MemoryLayout<Int32>.stride)

                                for dy in -radius...radius {
                                    let sy = min(max(y + dy, 0), height - 1)
                                    let row = sy * width
                                    for dx in -radius...radius {
                                        let sx = min(max(dx, 0), width - 1)
                                        addBin(Int(qp[row + sx]))
                                    }
                                }

                                let dstRow = y * width
                                op[dstRow] = Float(findMedianBin()) * inv4095

                                if width > 1 {
                                    for x in 1..<width {
                                        let remX = max(0, x - radius - 1)
                                        let addX = min(width - 1, x + radius)
                                        for dy in -radius...radius {
                                            let sy = min(max(y + dy, 0), height - 1)
                                            let row = sy * width
                                            remBin(Int(qp[row + remX]))
                                            addBin(Int(qp[row + addX]))
                                        }
                                        op[dstRow + x] = Float(findMedianBin()) * inv4095
                                    }
                                }
                            }
                        }
                    }
                }

                if numChunks > 1 {
                    DispatchQueue.concurrentPerform(iterations: numChunks) { chunk in
                        let y0 = chunk * chunkRows
                        let y1 = min(height, y0 + chunkRows)
                        processRows(y0, y1)
                    }
                } else {
                    processRows(0, height)
                }
            }
        }

        return out
    }

    /// Exact O(H * W) 2D box sum of a binary `[UInt8]` (0/1) mask using Int32 prefix sums.
    public static func boxSumBytes(
        _ mask: [UInt8],
        width: Int,
        height: Int,
        radius: Int
    ) -> [Int] {
        let count = width * height
        guard width > 0, height > 0, mask.count >= count else { return [] }
        if radius <= 0 {
            return mask.prefix(count).map { $0 != 0 ? 1 : 0 }
        }

        var horiz = [Int](repeating: 0, count: count)
        mask.withUnsafeBufferPointer { mPtr in
            horiz.withUnsafeMutableBufferPointer { hPtr in
                guard let m = mPtr.baseAddress, let h = hPtr.baseAddress else { return }
                for y in 0..<height {
                    let row = y * width
                    var sum = 0
                    for dx in -radius...radius {
                        let sx = min(max(dx, 0), width - 1)
                        sum += m[row + sx] != 0 ? 1 : 0
                    }
                    h[row] = sum
                    for x in 1..<width {
                        let addX = min(width - 1, x + radius)
                        let remX = max(0, x - radius - 1)
                        sum += (m[row + addX] != 0 ? 1 : 0) - (m[row + remX] != 0 ? 1 : 0)
                        h[row + x] = sum
                    }
                }
            }
        }

        var out = [Int](repeating: 0, count: count)
        var colSum = [Int](repeating: 0, count: width)
        horiz.withUnsafeBufferPointer { hPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                colSum.withUnsafeMutableBufferPointer { cPtr in
                    guard let h = hPtr.baseAddress, let o = oPtr.baseAddress, let c = cPtr.baseAddress else { return }
                    for dy in -radius...radius {
                        let sy = min(max(dy, 0), height - 1)
                        let row = sy * width
                        for x in 0..<width {
                            c[x] += h[row + x]
                        }
                    }
                    o.update(from: c, count: width)
                    for y in 1..<height {
                        let addRow = min(height - 1, y + radius) * width
                        let remRow = max(0, y - radius - 1) * width
                        let dstRow = y * width
                        for x in 0..<width {
                            let v = c[x] + h[addRow + x] - h[remRow + x]
                            c[x] = v
                            o[dstRow + x] = v
                        }
                    }
                }
            }
        }

        return out
    }

    /// O(H * W) binary mask erosion independent of radius.
    public static func erodeMaskBytes(
        _ mask: [UInt8],
        width: Int,
        height: Int,
        radius: Int
    ) -> [UInt8] {
        guard radius > 0 else { return mask }
        let area = (2 * radius + 1) * (2 * radius + 1)
        let sums = boxSumBytes(mask, width: width, height: height, radius: radius)
        var out = [UInt8](repeating: 0, count: width * height)
        for i in 0..<sums.count where sums[i] == area {
            out[i] = 1
        }
        return out
    }

    /// O(H * W) binary mask dilation independent of radius.
    public static func dilateMaskBytes(
        _ mask: [UInt8],
        width: Int,
        height: Int,
        radius: Int
    ) -> [UInt8] {
        guard radius > 0 else { return mask }
        let sums = boxSumBytes(mask, width: width, height: height, radius: radius)
        var out = [UInt8](repeating: 0, count: width * height)
        for i in 0..<sums.count where sums[i] > 0 {
            out[i] = 1
        }
        return out
    }

    @inline(__always)
    private static func sampleBilinearClamped(
        _ ptr: UnsafePointer<Float>,
        width: Int,
        height: Int,
        x: Float,
        y: Float
    ) -> Float {
        LocalTangentField.sampleBilinearClamped(ptr, width: width, height: height, x: x, y: y)
    }

    // MARK: - 4. All-Angle 0°…180° Tangent 1D Median (CIE L*) for FDM & Brushed Metal

    /// Detects bright/dark dust specks and cross-ridge hairs across arbitrary `0°…180°`
    /// iso-luminance ridge/brush directions in perceptual `CIE L*`, while suppressing
    /// extended specular gleams running along concave fillets (`alongTangentRunLength >= 10`).
    public static func detectAllAngleTangent1D(
        lStar: [Float],
        tangentField: LocalTangentFieldResult,
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        edgeShield: [Float]? = nil,
        detectBright: Bool = true,
        detectDark: Bool = true,
        sensitivity: Float = 0.56,
        hairSensitivity: Float = 0.72,
        halfWindow: Int = 9,
        edgeErodePx: Int = 12,
        isBrushedMetal: Bool = false,
        tangentFilterEnabled: Bool = true,
        enableHairTipTracking: Bool = true
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        var hairMask = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)
        var compactVerifiedMask = BitMask(width: width, height: height)
        var tangentZMap = [Float](repeating: 0, count: count)

        guard width >= 12, height >= 12, lStar.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        let baseInclusion = (inclusionMask != nil && inclusionMask!.count >= count)
            ? inclusionMask!
            : [UInt8](repeating: 1, count: count)
        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: max(1, edgeErodePx))
        let softInnerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: max(1, edgeErodePx / 2))
        guard innerMask.contains(where: { $0 != 0 }) || softInnerMask.contains(where: { $0 != 0 }) else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        let effectiveProtect: [UInt8]
        if let protectMask, protectMask.count >= count {
            effectiveProtect = dilateMaskBytes(protectMask, width: width, height: height, radius: 2)
        } else {
            effectiveProtect = [UInt8](repeating: 0, count: count)
        }

        let smoothed2D = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 0.7)
        let sharpStepGuard = computeBevelAndTextGuard(smoothed2D, width: width, height: height, textShield: textShield)
        let hfMAD = estimateLocalHighFreqMAD(luma: lStar, width: width, height: height, radius: 10)

        var activeForTangent = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            if innerMask[i] != 0 && effectiveProtect[i] == 0 && sharpStepGuard[i] == 0 {
                activeForTangent[i] = 1
            } else if effectiveProtect[i] != 0 || sharpStepGuard[i] != 0 {
                guardMask.set(i % width, i / width, true)
            }
        }

        let s = min(max(sensitivity, 0.0), 1.0)
        // Perceptual CIE L* thresholds (Weber's law on dark & light substrates)
        let brightThresh: Float = (isBrushedMetal ? 0.052 : 0.058) - 0.018 * s
        let darkThresh: Float = (isBrushedMetal ? 0.044 : 0.048) - 0.014 * s
        let minPreRes = min(brightThresh, darkThresh) * 0.65
        let tStats: (median: [Float], residual: [Float], mad: [Float])
        if tangentFilterEnabled {
            tStats = LocalTangentField.tangent1DMedianStats(
                field: tangentField,
                halfWindow: halfWindow,
                activeMask: activeForTangent,
                minResidualForMAD: minPreRes
            )
        } else {
            let med2D = median2D12Bit(lStar, width: width, height: height, radius: 6)
            var res = [Float](repeating: 0, count: count)
            for i in 0..<count { res[i] = lStar[i] - med2D[i] }
            tStats = (med2D, res, hfMAD)
        }

        let maxTangentMAD: Float = isBrushedMetal ? 0.042 : 0.046
        let maxStepDiff: Float = 0.060
        let hpad = max(4, min(14, halfWindow))

        var rawBright = [UInt8](repeating: 0, count: count)
        var rawDark = [UInt8](repeating: 0, count: count)
        var anyBright = false
        var anyDark = false

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                guard activeForTangent[idx] != 0 else { continue }
                let res = tStats.residual[idx]
                guard abs(res) >= minPreRes else { continue }
                if let es = edgeShield, idx < es.count, es[idx] >= 0.35 {
                    continue
                }

                let tMed = tStats.median[idx]
                let tMAD = tStats.mad[idx]
                let noiseFloor = max(0.005, max(tMAD, hfMAD[idx]))
                let tz = abs(res) / noiseFloor
                tangentZMap[idx] = tz

                guard tMAD < maxTangentMAD else { continue }

                let ux = tangentField.tx[idx]
                let uy = tangentField.ty[idx]

                // Step-edge guard along tangent direction
                let lx = min(max(Int((Float(x) - Float(hpad) * ux).rounded()), 0), width - 1)
                let ly = min(max(Int((Float(y) - Float(hpad) * uy).rounded()), 0), height - 1)
                let rx = min(max(Int((Float(x) + Float(hpad) * ux).rounded()), 0), width - 1)
                let ry = min(max(Int((Float(y) + Float(hpad) * uy).rounded()), 0), height - 1)
                let stepDiff = abs(tStats.median[ly * width + lx] - tStats.median[ry * width + rx])
                guard stepDiff < maxStepDiff else { continue }

                let perpX = -uy
                let perpY = ux
                let effBright = max(brightThresh, 3.6 * noiseFloor)
                let effDark = max(darkThresh, 3.6 * noiseFloor)

                // Extended specular gleams running along concave fillets or brush streaks have run >= 10 px
                let runGate = max(0.014, 0.42 * (res >= 0 ? effBright : effDark))
                let alongRun = tangentFilterEnabled
                    ? LocalTangentField.alongTangentHighResidualRunLength(
                        residual: tStats.residual,
                        tx: ux,
                        ty: uy,
                        width: width,
                        height: height,
                        x: x,
                        y: y,
                        threshold: runGate,
                        maxHalfSteps: 11
                    )
                    : 0
                guard alongRun < 10 else { continue }

                // Compact tangent-verified pinpoint flag for hybrid ANE rescue
                let textClean = (textShield == nil || idx >= textShield!.count || textShield![idx] < 0.20)
                let edgeClean = (edgeShield == nil || idx >= edgeShield!.count || edgeShield![idx] < 0.18)
                let isCompactPinpoint = tz >= 4.2 && alongRun <= 8 && textClean && edgeClean

                if detectBright && tMed < 0.92 && res > effBright {
                    if passesPerpBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, nx: perpX, ny: perpY,
                        isBright: true, minContrast: effBright * 0.40
                    ) && passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: true, minContrast: effBright * 0.35,
                        maxStepAsymmetry: 0.068
                    ) {
                        rawBright[idx] = 1
                        anyBright = true
                        if isCompactPinpoint {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                } else if detectDark && tMed >= 0.16 && -res > effDark {
                    if passesPerpBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, nx: perpX, ny: perpY,
                        isBright: false, minContrast: effDark * 0.40
                    ) && passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: false, minContrast: effDark * 0.35,
                        maxStepAsymmetry: 0.068
                    ) {
                        rawDark[idx] = 1
                        anyDark = true
                        if isCompactPinpoint {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                }
            }
        }

        if anyBright {
            let dens = boxSumBytes(rawBright, width: width, height: height, radius: 18)
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    if rawBright[i] != 0 && dens[i] <= 55 {
                        brightMask.set(x, y, true)
                    }
                }
            }
        }
        if anyDark {
            let dens = boxSumBytes(rawDark, width: width, height: height, radius: 18)
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let i = row + x
                    if rawDark[i] != 0 && dens[i] <= 55 {
                        darkMask.set(x, y, true)
                    }
                }
            }
        }

        // Cross-ridge faint hair detection in CIE L*
        var smoothArea = [Bool](repeating: false, count: count)
        for i in 0..<count {
            let edgeOK = (edgeShield == nil || i >= edgeShield!.count || edgeShield![i] < 0.35)
            let textOK = (textShield == nil || i >= textShield!.count || textShield![i] < 0.45)
            smoothArea[i] = effectiveProtect[i] == 0 && sharpStepGuard[i] == 0 && edgeOK && textOK
        }
        let hs = min(max(hairSensitivity, 0.0), 1.0)
        hairMask = detectFaintCurvedHairs(
            luma: lStar,
            medianBG: tStats.median,
            width: width,
            height: height,
            validMask: softInnerMask,
            smoothArea: smoothArea,
            protectMask: effectiveProtect,
            minDelta: 0.032 - 0.012 * hs,
            maxDelta: 0.22
        )
        if enableHairTipTracking {
            extendHairTips(
                hairMask: &hairMask,
                residual: tStats.residual,
                hfMAD: hfMAD,
                width: width,
                height: height,
                inclusionMask: softInnerMask,
                protectMask: effectiveProtect,
                edgeShield: edgeShield
            )
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: hairMask,
            protectMask: guardMask,
            compactTangentVerifiedMask: compactVerifiedMask,
            tangentZMap: tangentZMap
        )
    }

    // MARK: - 5. Glossy Plastic & Glass/LCD v2 (Highlight vs Dust + Haze Specks)

    /// Detects crisp dust, low-contrast haze specks, and faint hairs on glossy plastic
    /// and glass/LCD displays in perceptual `CIE L*`, separating compact specks from
    /// smooth specular highlights and protecting dark LCD digits/icons.
    public static func detectGlossyPlasticAndGlassV2(
        lStar: [Float],
        tangentField: LocalTangentFieldResult,
        width: Int,
        height: Int,
        isGlassDisplay: Bool,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        edgeShield: [Float]? = nil,
        detectBright: Bool = true,
        detectDark: Bool = true,
        sensitivity: Float = 0.58,
        hairSensitivity: Float = 0.70,
        enableHairTipTracking: Bool = true
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        var hairMask = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)
        var compactVerifiedMask = BitMask(width: width, height: height)
        var tangentZMap = [Float](repeating: 0, count: count)

        guard width >= 12, height >= 12, lStar.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        let baseInclusion = (inclusionMask != nil && inclusionMask!.count >= count)
            ? inclusionMask!
            : [UInt8](repeating: 1, count: count)
        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: 6)
        let softInnerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: 3)
        guard innerMask.contains(where: { $0 != 0 }) || softInnerMask.contains(where: { $0 != 0 }) else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        var darkProtected = [UInt8](repeating: 0, count: count)
        if isGlassDisplay {
            // Dark digit/icon guard in CIE L*
            var hist = [Int](repeating: 0, count: 4096)
            var innerCount = 0
            for i in 0..<count where innerMask[i] != 0 {
                let bin = min(4095, max(0, Int(lStar[i] * 4095.0 + 0.5)))
                hist[bin] += 1
                innerCount += 1
            }
            if innerCount > 100 {
                let targetRank = Int((Double(innerCount) * 0.75).rounded())
                var cum = 0
                var p75Bin = 2048
                for b in 0..<4096 {
                    cum += hist[b]
                    if cum >= targetRank { p75Bin = b; break }
                }
                let bgP75 = Float(p75Bin) / 4095.0
                let darkCeiling = min(0.65, bgP75 - 0.075)
                var rawDarkDigits = [UInt8](repeating: 0, count: count)
                for i in 0..<count where lStar[i] < darkCeiling {
                    rawDarkDigits[i] = 1
                }
                darkProtected = buildFilteredGlassDigitProtect(
                    rawDigits: &rawDarkDigits,
                    baseInclusion: baseInclusion,
                    width: width,
                    height: height,
                    dilateRadius: 7
                )
            }
        }
        if let protectMask, protectMask.count >= count {
            let dilP = dilateMaskBytes(protectMask, width: width, height: height, radius: 2)
            for i in 0..<count where dilP[i] != 0 {
                darkProtected[i] = 1
            }
        }
        for y in 0..<height {
            let row = y * width
            for x in 0..<width where darkProtected[row + x] != 0 {
                guardMask.set(x, y, true)
            }
        }

        let smoothed2D = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 0.7)
        let sharpStepGuard = computeBevelAndTextGuard(smoothed2D, width: width, height: height, textShield: textShield)

        let med = median2D12Bit(lStar, width: width, height: height, radius: 6)
        let medBlur = MorphologyEngine.boxFilter(med, width: width, height: height, radius: 3)
        let hfMAD = estimateLocalHighFreqMAD(luma: lStar, width: width, height: height, radius: 10)

        var residual = [Float](repeating: 0, count: count)
        for i in 0..<count {
            residual[i] = lStar[i] - med[i]
        }

        let s = min(max(sensitivity, 0.0), 1.0)
        let brightBase: Float = 0.046 - 0.015 * s
        let darkBase: Float = 0.044 - 0.014 * s
        let hazeFloor: Float = 0.024 - 0.004 * s

        var smoothArea = [Bool](repeating: false, count: count)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                let localGrad = abs(med[i] - medBlur[i])
                let textBlocked = (textShield != nil && i < textShield!.count) ? textShield![i] >= 0.35 : false
                let edgeBlocked = (edgeShield != nil && i < edgeShield!.count) ? edgeShield![i] >= 0.34 : false
                let specPlateauBlocked = med[i] >= 0.82 || lStar[i] >= 0.88
                smoothArea[i] = localGrad < 0.024 && !textBlocked && !edgeBlocked && !specPlateauBlocked && darkProtected[i] == 0 && sharpStepGuard[i] == 0
                if !smoothArea[i] {
                    continue
                }
                guard innerMask[i] != 0 else { continue }

                let m = med[i]
                let g = lStar[i]
                let res = g - m
                guard abs(res) >= min(hazeFloor, min(brightBase, darkBase)) * 0.70 else { continue }
                let noise = max(0.004, hfMAD[i])
                tangentZMap[i] = abs(res) / noise

                // Highlight vs dust separator: reject extended specular gleams or saturated plateaus/domes
                let isSpecularPlateau = (m >= 0.85 && tangentField.sobelGradMag[i] < 0.05) || (m >= 0.84 && g >= 0.90)
                if isSpecularPlateau { continue }

                let alongRun = LocalTangentField.alongTangentHighResidualRunLength(
                    residual: residual,
                    tx: tangentField.tx[i],
                    ty: tangentField.ty[i],
                    width: width,
                    height: height,
                    x: x,
                    y: y,
                    threshold: 0.016,
                    maxHalfSteps: 11
                )
                guard alongRun < 10 else { continue }

                let isVeryClean = hfMAD[i] < 0.0045
                let effBright = isVeryClean ? max(hazeFloor, 3.6 * noise) : max(brightBase, 3.8 * noise)
                let effDark = isVeryClean ? max(hazeFloor, 3.6 * noise) : max(darkBase, 3.8 * noise)
                let textClean = (textShield == nil || i >= textShield!.count || textShield![i] < 0.20)
                let edgeClean = (edgeShield == nil || i >= edgeShield!.count || edgeShield![i] < 0.22)

                if detectBright && m <= 0.92 && res > effBright {
                    if passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: true, minContrast: effBright * 0.42
                    ) {
                        brightMask.set(x, y, true)
                        if tangentZMap[i] >= 4.5 && alongRun <= 8 && textClean && edgeClean {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                } else if detectDark && !isGlassDisplay && m >= 0.10 && -res > effDark {
                    if passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: false, minContrast: effDark * 0.42
                    ) {
                        darkMask.set(x, y, true)
                        if tangentZMap[i] >= 4.5 && alongRun <= 8 && textClean && edgeClean {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                }
            }
        }

        let hs = min(max(hairSensitivity, 0.0), 1.0)
        hairMask = detectFaintCurvedHairs(
            luma: lStar,
            medianBG: med,
            width: width,
            height: height,
            validMask: softInnerMask,
            smoothArea: smoothArea,
            protectMask: darkProtected,
            minDelta: 0.028 - 0.010 * hs,
            maxDelta: 0.22
        )
        if enableHairTipTracking {
            extendHairTips(
                hairMask: &hairMask,
                residual: residual,
                hfMAD: hfMAD,
                width: width,
                height: height,
                inclusionMask: softInnerMask,
                protectMask: darkProtected,
                edgeShield: edgeShield
            )
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: hairMask,
            protectMask: guardMask,
            compactTangentVerifiedMask: compactVerifiedMask,
            tangentZMap: tangentZMap
        )
    }

    // MARK: - 6. Anodized Metal & Complex Texture (LoG/DoG + Local MAD in CIE L*)

    /// Multi-scale `CIE L*` LoG/DoG detector normalized by local MAD for anodized metal,
    /// matte plastic, fabric, leather, and complex textured surfaces.
    public static func detectTextureAwareLoGMAD(
        lStar: [Float],
        tangentField: LocalTangentFieldResult,
        width: Int,
        height: Int,
        isAnodizedMetal: Bool,
        isComplexTexture: Bool,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        edgeShield: [Float]? = nil,
        detectBright: Bool = true,
        detectDark: Bool = true,
        sensitivity: Float = 0.56,
        hairSensitivity: Float = 0.68,
        enableHairTipTracking: Bool = true,
        detectHairs: Bool = true
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        var hairMask = BitMask(width: width, height: height)
        var guardMask = BitMask(width: width, height: height)
        var compactVerifiedMask = BitMask(width: width, height: height)
        var tangentZMap = [Float](repeating: 0, count: count)

        guard width >= 12, height >= 12, lStar.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }

        let baseInclusion = (inclusionMask != nil && inclusionMask!.count >= count)
            ? inclusionMask!
            : [UInt8](repeating: 1, count: count)
        let innerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: 6)
        let softInnerMask = erodeMaskBytes(baseInclusion, width: width, height: height, radius: 3)
        guard innerMask.contains(where: { $0 != 0 }) || softInnerMask.contains(where: { $0 != 0 }) else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask
            )
        }
        let effectiveProtect: [UInt8] = (protectMask != nil && protectMask!.count >= count)
            ? dilateMaskBytes(protectMask!, width: width, height: height, radius: 2)
            : [UInt8](repeating: 0, count: count)

        final class BlurSlot: @unchecked Sendable { var value: [Float] = [] }
        let smoothed2D: [Float]
        let g1: [Float]
        let g2: [Float]
        let g3: [Float]
        let gBg: [Float]
        if count >= 65_536 {
            let slots = (0..<5).map { _ in BlurSlot() }
            DispatchQueue.concurrentPerform(iterations: 5) { idx in
                switch idx {
                case 0: slots[0].value = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 0.7)
                case 1: slots[1].value = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 1.0)
                case 2: slots[2].value = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 2.2)
                case 3: slots[3].value = MorphologyEngine.gaussianBlurFast(lStar, width: width, height: height, sigma: 4.5)
                default: slots[4].value = MorphologyEngine.gaussianBlurFast(lStar, width: width, height: height, sigma: 9.0)
                }
            }
            smoothed2D = slots[0].value
            g1 = slots[1].value
            g2 = slots[2].value
            g3 = slots[3].value
            gBg = slots[4].value
        } else {
            smoothed2D = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 0.7)
            g1 = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 1.0)
            g2 = MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: 2.2)
            g3 = MorphologyEngine.gaussianBlurFast(lStar, width: width, height: height, sigma: 4.5)
            gBg = MorphologyEngine.gaussianBlurFast(lStar, width: width, height: height, sigma: 9.0)
        }
        let sharpStepGuard = computeBevelAndTextGuard(smoothed2D, width: width, height: height, textShield: textShield)
        let gBgBlur = MorphologyEngine.boxFilter(gBg, width: width, height: height, radius: 3)

        var dogResp = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let d1 = lStar[i] - g2[i]
            let d2 = g1[i] - g3[i]
            let d3 = g2[i] - gBg[i]
            let bestPos = max(d1, max(d2, d3))
            let bestNeg = min(d1, min(d2, d3))
            dogResp[i] = abs(bestPos) >= abs(bestNeg) ? bestPos : bestNeg
        }

        let hfMAD = estimateLocalHighFreqMAD(luma: lStar, width: width, height: height, radius: 10)
        var absDog = [Float](repeating: 0, count: count)
        for i in 0..<count { absDog[i] = abs(dogResp[i]) }
        let (_, localDogMAD) = MorphologyEngine.localMeanAndMAD(absDog, width: width, height: height, windowRadius: isComplexTexture ? 18 : 14)

        let s = min(max(sensitivity, 0.0), 1.0)
        let zGate: Float = (isComplexTexture ? 4.4 : (isAnodizedMetal ? 3.9 : 3.6)) - 0.8 * s
        let minAmpFloor: Float = (isComplexTexture ? 0.048 : 0.034) - 0.010 * s
        let noiseFloorScale: Float = isAnodizedMetal ? 3.9 : (isComplexTexture ? 4.1 : 3.6)

        var smoothArea = [Bool](repeating: false, count: count)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let i = row + x
                let textBlocked = (textShield != nil && i < textShield!.count) ? textShield![i] >= 0.35 : false
                let edgeBlocked = (edgeShield != nil && i < edgeShield!.count) ? edgeShield![i] >= 0.34 : false
                let stepBlocked = sharpStepGuard[i] != 0
                let bgGradBlocked = (!isComplexTexture && !isAnodizedMetal) && abs(gBg[i] - gBgBlur[i]) >= 0.030
                if effectiveProtect[i] != 0 || textBlocked || edgeBlocked || stepBlocked || bgGradBlocked {
                    guardMask.set(x, y, true)
                    continue
                }
                smoothArea[i] = true
                guard innerMask[i] != 0 else { continue }

                let localNoise = max(0.005, max(hfMAD[i], localDogMAD[i]))
                let d = dogResp[i]
                let z = abs(d) / localNoise
                tangentZMap[i] = z
                guard z >= zGate else { continue }

                // Specular highlight / fillet gleam suppression along local tangent
                let alongRun = LocalTangentField.alongTangentHighResidualRunLength(
                    residual: dogResp,
                    tx: tangentField.tx[i],
                    ty: tangentField.ty[i],
                    width: width,
                    height: height,
                    x: x,
                    y: y,
                    threshold: max(0.016, 0.45 * abs(d)),
                    maxHalfSteps: 11
                )
                guard alongRun < 10 else { continue }

                let effAmp = max(minAmpFloor, noiseFloorScale * hfMAD[i])
                let textClean = (textShield == nil || i >= textShield!.count || textShield![i] < 0.20)
                let edgeClean = (edgeShield == nil || i >= edgeShield!.count || edgeShield![i] < 0.24)
                if detectBright && d >= effAmp && gBg[i] < 0.92 {
                    if passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: true, minContrast: effAmp * 0.40
                    ) {
                        brightMask.set(x, y, true)
                        if z >= 4.5 && alongRun <= 8 && textClean && edgeClean {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                } else if detectDark && -d >= effAmp && gBg[i] > 0.08 {
                    if passes4AxisBilateralCheck(
                        luma: lStar, width: width, height: height,
                        x: x, y: y, isBright: false, minContrast: effAmp * 0.40
                    ) {
                        darkMask.set(x, y, true)
                        if z >= 4.5 && alongRun <= 8 && textClean && edgeClean {
                            compactVerifiedMask.set(x, y, true)
                        }
                    }
                }
            }
        }

        if detectHairs {
            let hs = min(max(hairSensitivity, 0.0), 1.0)
            hairMask = detectFaintCurvedHairs(
                luma: lStar,
                medianBG: gBg,
                width: width,
                height: height,
                validMask: softInnerMask,
                smoothArea: smoothArea,
                protectMask: effectiveProtect,
                minDelta: (isComplexTexture ? 0.044 : 0.030) - 0.012 * hs,
                maxDelta: 0.25
            )
            if enableHairTipTracking {
                var hairProtect = effectiveProtect
                if let ts = textShield {
                    for i in 0..<min(count, ts.count) where ts[i] >= 0.15 {
                        hairProtect[i] = 1
                    }
                }
                for i in 0..<count where sharpStepGuard[i] != 0 {
                    hairProtect[i] = 1
                }
                extendHairTips(
                    hairMask: &hairMask,
                    residual: dogResp,
                    hfMAD: hfMAD,
                    width: width,
                    height: height,
                    inclusionMask: softInnerMask,
                    protectMask: hairProtect,
                    edgeShield: edgeShield
                )
            }
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: hairMask,
            protectMask: guardMask,
            compactTangentVerifiedMask: compactVerifiedMask,
            tangentZMap: tangentZMap
        )
    }

    /// Removes isolated tiny compact spots (`area < 16` & `aspectRatio < 2.2`) from raw glass digit
    /// masks before dilation and clears the mask if dilated protection exceeds 42% of glass pixels.
    private static func buildFilteredGlassDigitProtect(
        rawDigits: inout [UInt8],
        baseInclusion: [UInt8],
        width: Int,
        height: Int,
        dilateRadius: Int
    ) -> [UInt8] {
        let count = width * height
        var visited = [UInt8](repeating: 0, count: count)
        var queue: [Int] = []
        var comp: [Int] = []
        for start in 0..<count where rawDigits[start] != 0 && visited[start] == 0 {
            visited[start] = 1
            queue.removeAll(keepingCapacity: true)
            comp.removeAll(keepingCapacity: true)
            queue.append(start)
            var head = 0
            var minX = width, maxX = -1, minY = height, maxY = -1
            while head < queue.count {
                let cur = queue[head]
                head += 1
                comp.append(cur)
                let cx = cur % width
                let cy = cur / width
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }
                if cx > 0 && rawDigits[cur - 1] != 0 && visited[cur - 1] == 0 { visited[cur - 1] = 1; queue.append(cur - 1) }
                if cx + 1 < width && rawDigits[cur + 1] != 0 && visited[cur + 1] == 0 { visited[cur + 1] = 1; queue.append(cur + 1) }
                if cy > 0 && rawDigits[cur - width] != 0 && visited[cur - width] == 0 { visited[cur - width] = 1; queue.append(cur - width) }
                if cy + 1 < height && rawDigits[cur + width] != 0 && visited[cur + width] == 0 { visited[cur + width] = 1; queue.append(cur + width) }
            }
            let bw = maxX - minX + 1
            let bh = maxY - minY + 1
            let aspect = Float(max(bw, bh)) / Float(max(1, min(bw, bh)))
            if comp.count < 16 && aspect < 2.2 {
                for p in comp { rawDigits[p] = 0 }
            }
        }

        var dilated = dilateMaskBytes(rawDigits, width: width, height: height, radius: dilateRadius)
        var glassTotal = 0
        var protTotal = 0
        for i in 0..<count where baseInclusion[i] != 0 {
            glassTotal += 1
            if dilated[i] != 0 { protTotal += 1 }
        }
        if glassTotal > 0 && Float(protTotal) / Float(glassTotal) > 0.42 {
            for i in 0..<count { dilated[i] = 0 }
        }
        return dilated
    }

    // MARK: - 7. Out-of-Focus Bokeh Dust & Wide-Hair Detector

    /// Detects soft out-of-focus bokeh dust blobs (`sigma = 3, 6, 10 px` in `CIE L*` + `Δa*/Δb*`)
    /// and wide faint hairs (`4..12 px`) inside `DefocusMap` soft interior regions (`sigmaBlur >= 1.8`),
    /// subtracting local planar illumination trends over a `26..38 px` annulus and routing
    /// borderline hits cleanly to `uncertainMask`.
    public static func detectDefocusedBokeh(
        lStar: [Float],
        aStar: [Float],
        bStar: [Float],
        defocusMap: DefocusMapResult,
        width: Int,
        height: Int,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        edgeShield: [Float]? = nil,
        detectBright: Bool = true,
        detectDark: Bool = true,
        defocusSensitivity: Float = 0.55
    ) -> SpecializedDetectionOutput {
        let count = width * height
        var brightMask = BitMask(width: width, height: height)
        var darkMask = BitMask(width: width, height: height)
        var hairMask = BitMask(width: width, height: height)
        var uncertainMask = BitMask(width: width, height: height)
        let guardMask = BitMask(width: width, height: height)

        let ds = min(max(defocusSensitivity, 0.0), 1.0)
        guard ds > 0.02,
              width >= 64,
              height >= 64,
              lStar.count >= count,
              defocusMap.isDefocusedMask.count >= count,
              defocusMap.defocusedFraction >= 0.03 else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask,
                uncertainMask: uncertainMask
            )
        }

        let effectiveProtect: [UInt8] = (protectMask != nil && protectMask!.count >= count)
            ? dilateMaskBytes(protectMask!, width: width, height: height, radius: 4)
            : [UInt8](repeating: 0, count: count)

        // Work at 2x downsampled scale for fast wide-sigma bokeh filtering (sigma = 3, 6, 10 px full-res)
        let dL = MorphologyEngine.downsample2xMean(lStar, width: width, height: height)
        let dA = MorphologyEngine.downsample2xMean(aStar, width: width, height: height)
        let dB = MorphologyEngine.downsample2xMean(bStar, width: width, height: height)
        let dw = dL.width
        let dh = dL.height
        let dCount = dw * dh
        guard dw >= 24, dh >= 24 else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: brightMask, darkDustMask: darkMask,
                hairMask: hairMask, protectMask: guardMask,
                uncertainMask: uncertainMask
            )
        }

        // Band-pass responses at sigma = 3, 6, 10 px full-res (= 1.5, 3.0, 5.0 @ 2x) vs wide background (14.0 @ 2x)
        let lS3 = MorphologyEngine.gaussianBlur(dL.data, width: dw, height: dh, sigma: 1.5)
        let lS6 = MorphologyEngine.gaussianBlur(dL.data, width: dw, height: dh, sigma: 3.0)
        let lS10 = MorphologyEngine.gaussianBlurFast(dL.data, width: dw, height: dh, sigma: 5.0)
        let lBgWide = MorphologyEngine.gaussianBlurFast(dL.data, width: dw, height: dh, sigma: 14.0)
        let sharpStep2x = computeBevelAndTextGuard(lS3, width: dw, height: dh, textShield: nil)

        let aS6 = MorphologyEngine.gaussianBlur(dA.data, width: dw, height: dh, sigma: 3.0)
        let aBg = MorphologyEngine.gaussianBlurFast(dA.data, width: dw, height: dh, sigma: 14.0)
        let bS6 = MorphologyEngine.gaussianBlur(dB.data, width: dw, height: dh, sigma: 3.0)
        let bBg = MorphologyEngine.gaussianBlurFast(dB.data, width: dw, height: dh, sigma: 14.0)

        var lBand = [Float](repeating: 0, count: dCount)
        var cBand = [Float](repeating: 0, count: dCount)
        var absL = [Float](repeating: 0, count: dCount)
        for i in 0..<dCount {
            let b3 = lS3[i] - lBgWide[i]
            let b6 = lS6[i] - lBgWide[i]
            let b10 = lS10[i] - lBgWide[i]
            let bestPos = max(b3, max(b6, b10))
            let bestNeg = min(b3, min(b6, b10))
            let val = abs(bestPos) >= abs(bestNeg) ? bestPos : bestNeg
            lBand[i] = val
            absL[i] = abs(val)
            let da = aS6[i] - aBg[i]
            let db = bS6[i] - bBg[i]
            cBand[i] = hypotf(da, db)
        }

        let (_, madL) = MorphologyEngine.localMeanAndMAD(absL, width: dw, height: dh, windowRadius: 20)
        let (_, madC) = MorphologyEngine.localMeanAndMAD(cBand, width: dw, height: dh, windowRadius: 20)

        let confirmZ: Float = 6.0 - 0.8 * ds
        let uncertainZ: Float = max(4.2, 4.6 - 0.5 * ds)
        let minLContrast: Float = 0.028 - 0.008 * ds
        let minCContrast: Float = 0.036 - 0.010 * ds

        // Annular planar illumination fit at radius ~34 full-res px (17 px @ 2x)
        let annOffsets: [(Float, Float)] = {
            var pts: [(Float, Float)] = []
            for k in 0..<8 {
                let ang = Float(k) * (Float.pi / 4.0)
                pts.append((17.0 * cosf(ang), 17.0 * sinf(ang)))
            }
            return pts
        }()

        // Collect candidate pixel grids + per-pixel Z before strict component geometry/flatness filtering
        var rawPolarity = [Int8](repeating: 0, count: count) // 1=bright, -1=dark
        var rawZMap = [Float](repeating: 0, count: count)
        var anyRaw = false

        for y in 4..<(height - 4) {
            let dy = min(y >> 1, dh - 1)
            let row = y * width
            let dRow = dy * dw
            for x in 4..<(width - 4) {
                let idx = row + x
                guard defocusMap.isDefocusedMask[idx] != 0,
                      defocusMap.sigmaBlur[idx] >= 2.2,
                      effectiveProtect[idx] == 0 else { continue }
                if let es = edgeShield, idx < es.count, es[idx] >= 0.20 { continue }
                if let ts = textShield, idx < ts.count, ts[idx] >= 0.25 { continue }

                let dx = min(x >> 1, dw - 1)
                let di = dRow + dx
                if sharpStep2x[di] != 0 { continue }
                if dL.data[di] >= 0.86 || lS3[di] >= 0.88 { continue }

                let lv = lBand[di]
                let cv = cBand[di]
                let zL = abs(lv) / max(0.006, madL[di])
                let zC = cv / max(0.008, madC[di])
                let zCombined = max(zL, 0.90 * zC)
                guard zCombined >= uncertainZ else { continue }

                let isBright = lv >= 0
                if isBright && !detectBright && zC < uncertainZ { continue }
                if !isBright && !detectDark && zC < uncertainZ { continue }

                var sumL: Float = 0
                var sumA: Float = 0
                var sumB: Float = 0
                for (ox, oy) in annOffsets {
                    let sx = min(max(Int((Float(dx) + ox).rounded()), 0), dw - 1)
                    let sy = min(max(Int((Float(dy) + oy).rounded()), 0), dh - 1)
                    let si = sy * dw + sx
                    sumL += dL.data[si]
                    sumA += dA.data[si]
                    sumB += dB.data[si]
                }
                let inv8: Float = 0.125
                let planeDiffL = lS3[di] - sumL * inv8
                let planeDiffC = hypotf(aS6[di] - sumA * inv8, bS6[di] - sumB * inv8)
                guard abs(planeDiffL) >= minLContrast || planeDiffC >= minCContrast else { continue }

                let symOK = passes4AxisBilateralCheck(
                    luma: lS3,
                    width: dw,
                    height: dh,
                    x: dx,
                    y: dy,
                    isBright: planeDiffL >= 0,
                    minContrast: max(0.010, minLContrast * 0.45),
                    distances: (6.0, 12.0),
                    maxStepAsymmetry: 0.045
                )
                guard symOK || planeDiffC >= minCContrast * 1.25 else { continue }

                rawPolarity[idx] = planeDiffL >= 0 ? 1 : -1
                rawZMap[idx] = zCombined
                anyRaw = true
            }
        }

        // Strict CCL filtering: area in 12...450, circularity >= 0.25, peakZ >= 4.2,
        // sharpStepGuard == false, and 4-axis perpendicular bilateral flatness (|L_pos - L_neg| <= 0.045).
        if anyRaw {
            var visited = [UInt8](repeating: 0, count: count)
            var queue = [Int]()
            var comp = [Int]()

            lStar.withUnsafeBufferPointer { lPtr in
                guard let lBase = lPtr.baseAddress else { return }
                for start in 0..<count where visited[start] == 0 && rawPolarity[start] != 0 {
                    let pol = rawPolarity[start]
                    visited[start] = 1
                    queue.removeAll(keepingCapacity: true)
                    comp.removeAll(keepingCapacity: true)
                    queue.append(start)
                    var head = 0
                    var peakZ: Float = 0
                    var sumX = 0
                    var sumY = 0
                    var minX = width, maxX = -1, minY = height, maxY = -1
                    var perim = 0

                    while head < queue.count {
                        let cur = queue[head]
                        head += 1
                        comp.append(cur)
                        if rawZMap[cur] > peakZ { peakZ = rawZMap[cur] }
                        let cx = cur % width
                        let cy = cur / width
                        sumX += cx
                        sumY += cy
                        if cx < minX { minX = cx }
                        if cx > maxX { maxX = cx }
                        if cy < minY { minY = cy }
                        if cy > maxY { maxY = cy }

                        var isBorder = false
                        if cx == 0 || rawPolarity[cur - 1] != pol { isBorder = true }
                        if cx + 1 == width || rawPolarity[cur + 1] != pol { isBorder = true }
                        if cy == 0 || rawPolarity[cur - width] != pol { isBorder = true }
                        if cy + 1 == height || rawPolarity[cur + width] != pol { isBorder = true }
                        if isBorder { perim += 1 }

                        for dy in -1...1 {
                            let ny = cy + dy
                            guard ny >= 0, ny < height else { continue }
                            for dx in -1...1 where (dx != 0 || dy != 0) {
                                let nx = cx + dx
                                guard nx >= 0, nx < width else { continue }
                                let nIdx = ny * width + nx
                                if visited[nIdx] == 0 && rawPolarity[nIdx] == pol {
                                    visited[nIdx] = 1
                                    queue.append(nIdx)
                                }
                            }
                        }
                    }

                    let area = comp.count
                    guard area >= 12 && area <= 450, peakZ >= 4.2 else { continue }
                    let pSq = Float(max(1, perim * perim))
                    let circularity = (4.0 * Float.pi * Float(area)) / pSq
                    guard circularity >= 0.25 else { continue }

                    // 4-axis perpendicular bilateral flatness outside the blob
                    let centX = Float(sumX) / Float(area)
                    let centY = Float(sumY) / Float(area)
                    let span = max(maxX - minX + 1, maxY - minY + 1)
                    let dOut = max(14.0, min(28.0, Float(span) * 0.65 + 8.0))
                    let lR = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX + dOut, y: centY)
                    let lL = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX - dOut, y: centY)
                    let lD = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX, y: centY + dOut)
                    let lU = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX, y: centY - dOut)
                    guard abs(lR - lL) <= 0.045 && abs(lD - lU) <= 0.045 else { continue }

                    let dDiag = dOut * 0.70710677
                    let lDR = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX + dDiag, y: centY + dDiag)
                    let lUL = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX - dDiag, y: centY - dDiag)
                    let lDL = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX - dDiag, y: centY + dDiag)
                    let lUR = LocalTangentField.sampleBilinearClamped(lBase, width: width, height: height, x: centX + dDiag, y: centY - dDiag)
                    guard abs(lDR - lUL) <= 0.055 && abs(lDL - lUR) <= 0.055 else { continue }

                    let isStrongConfirmed = peakZ >= confirmZ && area <= 260
                    for p in comp {
                        let px = p % width
                        let py = p / width
                        if isStrongConfirmed {
                            if pol > 0 {
                                brightMask.set(px, py, true)
                            } else {
                                darkMask.set(px, py, true)
                            }
                        } else {
                            uncertainMask.set(px, py, true)
                        }
                    }
                }
            }
        }

        // Wide faint out-of-focus hairs (width 4..12 px): run matched ridge filter at 2x downsampled scale
        var valid2x = [UInt8](repeating: 0, count: dCount)
        var smooth2x = [Bool](repeating: false, count: dCount)
        var prot2x = [UInt8](repeating: 0, count: dCount)
        for dy in 0..<dh {
            let fy = min(dy * 2, height - 1)
            let fRow = fy * width
            let dRow = dy * dw
            for dx in 0..<dw {
                let fx = min(dx * 2, width - 1)
                let fIdx = fRow + fx
                let dIdx = dRow + dx
                if defocusMap.isDefocusedMask[fIdx] != 0 && sharpStep2x[dIdx] == 0 {
                    valid2x[dIdx] = 1
                    smooth2x[dIdx] = true
                }
                if effectiveProtect[fIdx] != 0 || sharpStep2x[dIdx] != 0 {
                    prot2x[dIdx] = 1
                }
            }
        }
        let wideHair2x = detectFaintCurvedHairs(
            luma: lS3,
            medianBG: lBgWide,
            width: dw,
            height: dh,
            validMask: valid2x,
            smoothArea: smooth2x,
            protectMask: prot2x,
            minDelta: max(0.015, 0.026 - 0.010 * ds),
            maxDelta: 0.20
        )
        // Filter wideHair2x components to <= 140 2x-px (<= 560 full-res px) & bilateral flatness <= 0.065
        var hVisited = [UInt8](repeating: 0, count: dCount)
        var hQueue = [Int]()
        var hComp = [Int]()
        for start in 0..<dCount {
            let sx = start % dw
            let sy = start / dw
            guard hVisited[start] == 0 && wideHair2x[sx, sy] else { continue }
            hVisited[start] = 1
            hQueue.removeAll(keepingCapacity: true)
            hComp.removeAll(keepingCapacity: true)
            hQueue.append(start)
            var head = 0
            var sumX = 0
            var sumY = 0
            while head < hQueue.count {
                let cur = hQueue[head]
                head += 1
                hComp.append(cur)
                let cx = cur % dw
                let cy = cur / dw
                sumX += cx
                sumY += cy
                for oy in -1...1 {
                    let ny = cy + oy
                    guard ny >= 0, ny < dh else { continue }
                    for ox in -1...1 where (ox != 0 || oy != 0) {
                        let nx = cx + ox
                        guard nx >= 0, nx < dw else { continue }
                        let nIdx = ny * dw + nx
                        if hVisited[nIdx] == 0 && wideHair2x[nx, ny] {
                            hVisited[nIdx] = 1
                            hQueue.append(nIdx)
                        }
                    }
                }
            }
            guard hComp.count >= 6 && hComp.count <= 140 else { continue }
            let cx = Float(sumX) / Float(hComp.count)
            let cy = Float(sumY) / Float(hComp.count)
            let lOk = lS3.withUnsafeBufferPointer { ptr -> Bool in
                guard let b = ptr.baseAddress else { return false }
                let lr = LocalTangentField.sampleBilinearClamped(b, width: dw, height: dh, x: cx + 10, y: cy)
                let ll = LocalTangentField.sampleBilinearClamped(b, width: dw, height: dh, x: cx - 10, y: cy)
                let ld = LocalTangentField.sampleBilinearClamped(b, width: dw, height: dh, x: cx, y: cy + 10)
                let lu = LocalTangentField.sampleBilinearClamped(b, width: dw, height: dh, x: cx, y: cy - 10)
                return abs(lr - ll) <= 0.065 && abs(ld - lu) <= 0.065
            }
            guard lOk else { continue }
            for p in hComp {
                let dx = p % dw
                let dy = p / dw
                let y0 = dy * 2
                let x0 = dx * 2
                for oy in 0...1 {
                    let py = y0 + oy
                    guard py < height else { continue }
                    for ox in 0...1 {
                        let px = x0 + ox
                        if px < width && effectiveProtect[py * width + px] == 0 {
                            hairMask.set(px, py, true)
                        }
                    }
                }
            }
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: brightMask,
            darkDustMask: darkMask,
            hairMask: hairMask,
            protectMask: guardMask,
            uncertainMask: uncertainMask
        )
    }

    // MARK: - 7B. Multi-Scale Semi-Transparent Smudge Detector (CIE L* + Δa*/Δb*)

    /// Detects semi-transparent stains, finger smudges, and soft haze spots at 2× downsampled
    /// resolution in `CIE L*` + `(a*, b*)`, protected by 6 strict FP vetoes (structural shields,
    /// 4-axis symmetry, 8-direction annular flatness, interior smoothness, and compact geometry).
    public static func detectSmudges(
        lStar: [Float],
        aStar: [Float],
        bStar: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        textShield: [Float]? = nil,
        edgeShield: [Float]? = nil,
        edgeBand16: [Float]? = nil,
        specularShield: [Float]? = nil,
        textureShield: [Float]? = nil,
        detectBright: Bool = true,
        detectDark: Bool = true,
        smudgeSensitivity: Float = 0.55
    ) -> SpecializedDetectionOutput {
        let count = width * height
        let emptyMask = BitMask(width: width, height: height)
        var smudgeConfirmed = BitMask(width: width, height: height)
        var smudgeUncertain = BitMask(width: width, height: height)
        var smudgeIsBright = BitMask(width: width, height: height)

        let ss = min(max(smudgeSensitivity, 0.0), 1.0)
        guard ss > 0.05,
              width >= 64,
              height >= 64,
              lStar.count >= count,
              aStar.count >= count,
              bStar.count >= count else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: emptyMask, darkDustMask: emptyMask,
                hairMask: emptyMask, protectMask: emptyMask,
                smudgeMask: smudgeConfirmed, smudgeUncertainMask: smudgeUncertain, smudgeIsBrightMask: smudgeIsBright
            )
        }

        let effectiveProtect: [UInt8] = (protectMask != nil && protectMask!.count >= count)
            ? dilateMaskBytes(protectMask!, width: width, height: height, radius: 4)
            : [UInt8](repeating: 0, count: count)

        let dL = MorphologyEngine.downsample2xMean(lStar, width: width, height: height)
        let dA = MorphologyEngine.downsample2xMean(aStar, width: width, height: height)
        let dB = MorphologyEngine.downsample2xMean(bStar, width: width, height: height)
        let dw = dL.width
        let dh = dL.height
        let dCount = dw * dh
        guard dw >= 24, dh >= 24 else {
            return SpecializedDetectionOutput(
                width: width, height: height,
                brightDustMask: emptyMask, darkDustMask: emptyMask,
                hairMask: emptyMask, protectMask: emptyMask,
                smudgeMask: smudgeConfirmed, smudgeUncertainMask: smudgeUncertain, smudgeIsBrightMask: smudgeIsBright
            )
        }

        // Fast 2x band-pass (3, 6, 10 @ 2x) against 4x wide illumination (sigma 9 @ 4x = 18 @ 2x)
        let lS3 = MorphologyEngine.gaussianBlur(dL.data, width: dw, height: dh, sigma: 3.0)
        let lS6 = MorphologyEngine.gaussianBlur(dL.data, width: dw, height: dh, sigma: 6.0)
        let lS10 = MorphologyEngine.gaussianBlur(dL.data, width: dw, height: dh, sigma: 10.0)
        let qL = MorphologyEngine.downsample2xMean(dL.data, width: dw, height: dh)
        let lBgMid4 = MorphologyEngine.gaussianBlur(qL.data, width: qL.width, height: qL.height, sigma: 7.0)
        let lBgWide4 = MorphologyEngine.gaussianBlur(qL.data, width: qL.width, height: qL.height, sigma: 9.0)
        let lBgMid = MorphologyEngine.upsampleBilinear(lBgMid4, srcWidth: qL.width, srcHeight: qL.height, dstWidth: dw, dstHeight: dh)
        let lBgWide = MorphologyEngine.upsampleBilinear(lBgWide4, srcWidth: qL.width, srcHeight: qL.height, dstWidth: dw, dstHeight: dh)
        let sharpStep2x = computeBevelAndTextGuard(lS3, width: dw, height: dh, textShield: nil)

        var grad2x = [Float](repeating: 0, count: dCount)
        for y in 1..<(dh - 1) {
            let ym = (y - 1) * dw, yc = y * dw, yp = (y + 1) * dw
            for x in 1..<(dw - 1) {
                let gx = (dL.data[ym + x + 1] - dL.data[ym + x - 1] + 2.0 * (dL.data[yc + x + 1] - dL.data[yc + x - 1]) + dL.data[yp + x + 1] - dL.data[yp + x - 1]) * 0.25
                let gy = (dL.data[yp + x - 1] - dL.data[ym + x - 1] + 2.0 * (dL.data[yp + x] - dL.data[ym + x]) + dL.data[yp + x + 1] - dL.data[ym + x + 1]) * 0.25
                grad2x[yc + x] = hypotf(gx, gy)
            }
        }

        let aS6 = MorphologyEngine.gaussianBlur(dA.data, width: dw, height: dh, sigma: 5.0)
        let qA = MorphologyEngine.downsample2xMean(dA.data, width: dw, height: dh)
        let aBg = MorphologyEngine.upsampleBilinear(MorphologyEngine.gaussianBlur(qA.data, width: qA.width, height: qA.height, sigma: 9.0), srcWidth: qA.width, srcHeight: qA.height, dstWidth: dw, dstHeight: dh)
        let bS6 = MorphologyEngine.gaussianBlur(dB.data, width: dw, height: dh, sigma: 5.0)
        let qB = MorphologyEngine.downsample2xMean(dB.data, width: dw, height: dh)
        let bBg = MorphologyEngine.upsampleBilinear(MorphologyEngine.gaussianBlur(qB.data, width: qB.width, height: qB.height, sigma: 9.0), srcWidth: qB.width, srcHeight: qB.height, dstWidth: dw, dstHeight: dh)

        var lBand = [Float](repeating: 0, count: dCount)
        var cBand = [Float](repeating: 0, count: dCount)
        var absL = [Float](repeating: 0, count: dCount)
        for i in 0..<dCount {
            let b3 = lS3[i] - lBgMid[i]
            let b6 = lS6[i] - lBgWide[i]
            let b10 = lS10[i] - lBgWide[i]
            let bestPos = max(b3, max(b6, b10))
            let bestNeg = min(b3, min(b6, b10))
            let val = abs(bestPos) >= abs(bestNeg) ? bestPos : bestNeg
            lBand[i] = val
            absL[i] = abs(val)
            cBand[i] = hypotf(aS6[i] - aBg[i], bS6[i] - bBg[i])
        }

        let (_, madL) = MorphologyEngine.localMeanAndMAD(absL, width: dw, height: dh, windowRadius: 22)
        let (_, madC) = MorphologyEngine.localMeanAndMAD(cBand, width: dw, height: dh, windowRadius: 22)

        let confirmZ: Float = 5.4 - 0.8 * ss
        let uncertainZ: Float = max(3.6, 4.1 - 0.5 * ss)
        let minLContrast: Float = 0.022 - 0.006 * ss
        let minCContrast: Float = 0.026 - 0.008 * ss

        var rawPolarity2x = [Int8](repeating: 0, count: dCount)
        var rawZMap2x = [Float](repeating: 0, count: dCount)
        var rawAbsL2x = [Float](repeating: 0, count: dCount)
        var rawAbsC2x = [Float](repeating: 0, count: dCount)
        var cellEdge = [Float](repeating: 0, count: dCount)
        var cellText = [Float](repeating: 0, count: dCount)
        var cellSpec = [Float](repeating: 0, count: dCount)
        var cellTex = [Float](repeating: 0, count: dCount)
        var anyRaw = false

        for dy in 3..<(dh - 3) {
            let dRow = dy * dw
            let y0 = dy * 2
            let y1 = min(height, y0 + 2)
            for dx in 3..<(dw - 3) {
                let di = dRow + dx
                if sharpStep2x[di] != 0 { continue }
                if dL.data[di] <= 0.07 || dL.data[di] >= 0.87 { continue }

                let x0 = dx * 2
                let x1 = min(width, x0 + 2)
                var blocked = false
                var sumE: Float = 0
                var sumT: Float = 0
                var sumS: Float = 0
                var sumX: Float = 0
                var nPix: Float = 0
                for py in y0..<y1 {
                    let row = py * width
                    for px in x0..<x1 {
                        let idx = row + px
                        if let inc = inclusionMask, idx < inc.count, inc[idx] == 0 { blocked = true; break }
                        if effectiveProtect[idx] != 0 { blocked = true; break }
                        let es = (edgeShield != nil && idx < edgeShield!.count) ? edgeShield![idx] : 0.0
                        if es >= 0.14 { blocked = true; break }
                        let eb = (edgeBand16 != nil && idx < edgeBand16!.count) ? edgeBand16![idx] : 0.0
                        if eb >= 0.18 { blocked = true; break }
                        let ts = (textShield != nil && idx < textShield!.count) ? textShield![idx] : 0.0
                        if ts >= 0.14 { blocked = true; break }
                        let sp = (specularShield != nil && idx < specularShield!.count) ? specularShield![idx] : 0.0
                        if sp >= 0.18 { blocked = true; break }
                        let tx = (textureShield != nil && idx < textureShield!.count) ? textureShield![idx] : 0.0
                        sumE += es
                        sumT += ts
                        sumS += sp
                        sumX += tx
                        nPix += 1.0
                    }
                    if blocked { break }
                }
                if blocked || nPix <= 0 { continue }

                let lv = lBand[di]
                let cv = cBand[di]
                let zL = abs(lv) / max(0.0055, madL[di])
                let zC = cv / max(0.0070, madC[di])
                let zCombined = max(zL, 0.95 * zC)
                guard zCombined >= uncertainZ else { continue }

                let isBright = lv >= 0
                if isBright && !detectBright && zC < uncertainZ { continue }
                if !isBright && !detectDark && zC < uncertainZ { continue }

                let lMag = abs(lv)
                guard (lMag >= minLContrast && lMag <= 0.24) || (cv >= minCContrast && cv <= 0.30) else { continue }

                let symL = lMag >= minLContrast && passes4AxisBilateralCheck(
                    luma: lS6,
                    width: dw,
                    height: dh,
                    x: dx,
                    y: dy,
                    isBright: isBright,
                    minContrast: max(0.008, minLContrast * 0.42),
                    distances: (10.0, 18.0),
                    maxStepAsymmetry: 0.050
                )
                let symC = cv >= minCContrast && passes4AxisBilateralCheck(
                    luma: cBand,
                    width: dw,
                    height: dh,
                    x: dx,
                    y: dy,
                    isBright: true,
                    minContrast: max(0.010, minCContrast * 0.40),
                    distances: (10.0, 18.0),
                    maxStepAsymmetry: 0.055
                )
                guard symL || symC else { continue }

                let invN = 1.0 / nPix
                cellEdge[di] = sumE * invN
                cellText[di] = sumT * invN
                cellSpec[di] = sumS * invN
                cellTex[di] = sumX * invN
                rawPolarity2x[di] = isBright ? 1 : -1
                rawZMap2x[di] = zCombined
                rawAbsL2x[di] = lMag
                rawAbsC2x[di] = cv
                anyRaw = true
            }
        }

        if anyRaw {
            struct SmudgeComp2x {
                let cells: [Int]
                let pol: Int8
                let isStrongConfirmed: Bool
            }

            var visited = [UInt8](repeating: 0, count: dCount)
            var queue = [Int]()
            var comp = [Int]()
            var acceptedComps = [SmudgeComp2x]()
            var totalAcceptedCells = 0

            lS3.withUnsafeBufferPointer { lsPtr in
                guard let lsBase = lsPtr.baseAddress else { return }
                for start in 0..<dCount where visited[start] == 0 && rawPolarity2x[start] != 0 {
                    let pol = rawPolarity2x[start]
                    visited[start] = 1
                    queue.removeAll(keepingCapacity: true)
                    comp.removeAll(keepingCapacity: true)
                    queue.append(start)
                    var head = 0
                    var peakZ: Float = 0
                    var peakL: Float = 0
                    var peakC: Float = 0
                    var sumX = 0
                    var sumY = 0
                    var minX = dw, maxX = -1, minY = dh, maxY = -1
                    var perim = 0
                    var sumGradIn: Float = 0
                    var sumEdge: Float = 0
                    var sumText: Float = 0
                    var sumSpec: Float = 0
                    var sumTex: Float = 0

                    while head < queue.count {
                        let cur = queue[head]
                        head += 1
                        comp.append(cur)
                        if rawZMap2x[cur] > peakZ { peakZ = rawZMap2x[cur] }
                        if rawAbsL2x[cur] > peakL { peakL = rawAbsL2x[cur] }
                        if rawAbsC2x[cur] > peakC { peakC = rawAbsC2x[cur] }
                        let cx = cur % dw
                        let cy = cur / dw
                        sumX += cx
                        sumY += cy
                        if cx < minX { minX = cx }
                        if cx > maxX { maxX = cx }
                        if cy < minY { minY = cy }
                        if cy > maxY { maxY = cy }

                        sumGradIn += grad2x[cur]
                        sumEdge += cellEdge[cur]
                        sumText += cellText[cur]
                        sumSpec += cellSpec[cur]
                        sumTex += cellTex[cur]

                        var isBorder = false
                        if cx == 0 || rawPolarity2x[cur - 1] != pol { isBorder = true }
                        if cx + 1 == dw || rawPolarity2x[cur + 1] != pol { isBorder = true }
                        if cy == 0 || rawPolarity2x[cur - dw] != pol { isBorder = true }
                        if cy + 1 == dh || rawPolarity2x[cur + dw] != pol { isBorder = true }
                        if isBorder { perim += 1 }

                        for dy in -1...1 {
                            let ny = cy + dy
                            guard ny >= 0, ny < dh else { continue }
                            for dx in -1...1 where (dx != 0 || dy != 0) {
                                let nx = cx + dx
                                guard nx >= 0, nx < dw else { continue }
                                let nIdx = ny * dw + nx
                                if visited[nIdx] == 0 && rawPolarity2x[nIdx] == pol {
                                    visited[nIdx] = 1
                                    queue.append(nIdx)
                                }
                            }
                        }
                    }

                    let area2x = comp.count
                    guard area2x >= 22 && area2x <= 1650, peakZ >= uncertainZ else { continue }
                    let pSq = Float(max(1, perim * perim))
                    let circularity = (4.0 * Float.pi * Float(area2x)) / pSq
                    guard circularity >= 0.22 else { continue }

                    let bw = Float(max(1, maxX - minX + 1))
                    let bh = Float(max(1, maxY - minY + 1))
                    let aspect = max(bw, bh) / min(bw, bh)
                    guard aspect <= 3.2 else { continue }

                    let fArea = Float(area2x)
                    guard (sumEdge / fArea) < 0.10,
                          (sumText / fArea) < 0.10,
                          (sumSpec / fArea) < 0.14,
                          (sumTex / fArea) < 0.16 else { continue }

                    // 8-direction annular planar flatness on smoothed 2x L* (lS3)
                    let cent2X = Float(sumX) / fArea
                    let cent2Y = Float(sumY) / fArea
                    let span2 = max(bw, bh)
                    let dOut2 = max(12.0, min(32.0, span2 * 0.65 + 8.0))
                    let lR = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X + dOut2, y: cent2Y)
                    let lL = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X - dOut2, y: cent2Y)
                    let lD = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X, y: cent2Y + dOut2)
                    let lU = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X, y: cent2Y - dOut2)
                    guard abs(lR - lL) <= 0.050 && abs(lD - lU) <= 0.050 else { continue }

                    let dDiag2 = dOut2 * 0.70710677
                    let lDR = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X + dDiag2, y: cent2Y + dDiag2)
                    let lUL = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X - dDiag2, y: cent2Y - dDiag2)
                    let lDL = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X - dDiag2, y: cent2Y + dDiag2)
                    let lUR = LocalTangentField.sampleBilinearClamped(lsBase, width: dw, height: dh, x: cent2X + dDiag2, y: cent2Y - dDiag2)
                    guard abs(lDR - lUL) <= 0.060 && abs(lDL - lUR) <= 0.060 else { continue }

                    // Interior low-roughness check vs clean outer annulus gradient
                    let meanGradIn = sumGradIn / fArea
                    var gradOutSum: Float = 0
                    let annPts: [(Float, Float)] = [
                        (dOut2, 0), (-dOut2, 0), (0, dOut2), (0, -dOut2),
                        (dDiag2, dDiag2), (-dDiag2, -dDiag2), (-dDiag2, dDiag2), (dDiag2, -dDiag2)
                    ]
                    for (ox, oy) in annPts {
                        let gx = min(max(Int((cent2X + ox).rounded()), 0), dw - 1)
                        let gy = min(max(Int((cent2Y + oy).rounded()), 0), dh - 1)
                        gradOutSum += grad2x[gy * dw + gx]
                    }
                    let meanGradOut = gradOutSum * 0.125
                    guard meanGradOut <= 0.015 && meanGradIn <= 1.35 * meanGradOut + 0.014 else { continue }

                    let isStrongConfirmed = peakZ >= confirmZ && (peakL >= 0.024 || peakC >= 0.036)
                    acceptedComps.append(SmudgeComp2x(cells: comp, pol: pol, isStrongConfirmed: isStrongConfirmed))
                    totalAcceptedCells += area2x
                }
            }

            // Per-tile clutter veto: real smudges are sparse; dense wood grain / bokeh clutter discards all in tile
            if acceptedComps.count <= 6 && Float(totalAcceptedCells) <= 0.04 * Float(dCount) {
                for sc in acceptedComps {
                    for cell in sc.cells {
                        let dx = cell % dw
                        let dy = cell / dw
                        let y0 = dy * 2
                        let y1 = min(height, y0 + 2)
                        let x0 = dx * 2
                        let x1 = min(width, x0 + 2)
                        for py in y0..<y1 {
                            let row = py * width
                            for px in x0..<x1 {
                                let idx = row + px
                                if let inc = inclusionMask, idx < inc.count, inc[idx] == 0 { continue }
                                if effectiveProtect[idx] != 0 { continue }
                                if let es = edgeShield, idx < es.count, es[idx] >= 0.14 { continue }
                                if let eb = edgeBand16, idx < eb.count, eb[idx] >= 0.18 { continue }
                                if let ts = textShield, idx < ts.count, ts[idx] >= 0.14 { continue }
                                if let sp = specularShield, idx < sp.count, sp[idx] >= 0.18 { continue }
                                if sc.pol > 0 {
                                    smudgeIsBright.set(px, py, true)
                                }
                                if sc.isStrongConfirmed {
                                    smudgeConfirmed.set(px, py, true)
                                } else {
                                    smudgeUncertain.set(px, py, true)
                                }
                            }
                        }
                    }
                }
            }
        }

        return SpecializedDetectionOutput(
            width: width,
            height: height,
            brightDustMask: emptyMask,
            darkDustMask: emptyMask,
            hairMask: emptyMask,
            protectMask: emptyMask,
            smudgeMask: smudgeConfirmed,
            smudgeUncertainMask: smudgeUncertain,
            smudgeIsBrightMask: smudgeIsBright
        )
    }

    // MARK: - 8. Geodesic Hair-Tip Extension

    /// Extends detected hair endpoints along local curvature tangent (`5..20 px`) down to the
    /// fading noise floor so long hairs disappear end-to-end without leaving stubs.
    public static func extendHairTips(
        hairMask: inout BitMask,
        residual: [Float],
        hfMAD: [Float],
        width: Int,
        height: Int,
        inclusionMask: [UInt8]? = nil,
        protectMask: [UInt8]? = nil,
        edgeShield: [Float]? = nil,
        maxExtensionPx: Int = 18
    ) {
        let count = width * height
        guard width >= 12, height >= 12, residual.count >= count, maxExtensionPx > 0 else { return }

        // Find endpoints of hairMask: pixels with 1 or 2 neighbors that point in a consistent direction
        var endpoints: [(x: Int, y: Int, dirX: Float, dirY: Float, isBright: Bool)] = []
        for y in 2..<(height - 2) {
            for x in 2..<(width - 2) {
                guard hairMask[x, y] else { continue }
                var sumNx: Float = 0
                var sumNy: Float = 0
                var nCount = 0
                for dy in -1...1 {
                    for dx in -1...1 where (dx != 0 || dy != 0) {
                        if hairMask[x + dx, y + dy] {
                            sumNx += Float(dx)
                            sumNy += Float(dy)
                            nCount += 1
                        }
                    }
                }
                guard nCount >= 1 && nCount <= 2 else { continue }
                // Look back up to 3px along hair body to get a smoother outgoing tip tangent
                var backX: Float = 0
                var backY: Float = 0
                var backCount = 0
                for dy in -3...3 {
                    let py = y + dy
                    guard py >= 0, py < height else { continue }
                    for dx in -3...3 where (dx != 0 || dy != 0) {
                        let px = x + dx
                        guard px >= 0, px < width else { continue }
                        if hairMask[px, py] {
                            let invD = 1.0 / max(1.0, hypotf(Float(dx), Float(dy)))
                            backX += Float(dx) * invD
                            backY += Float(dy) * invD
                            backCount += 1
                        }
                    }
                }
                let vx = backCount > 0 ? -backX : -sumNx
                let vy = backCount > 0 ? -backY : -sumNy
                let vLen = hypotf(vx, vy)
                guard vLen > 1e-4 else { continue }
                let idx = y * width + x
                endpoints.append((x, y, vx / vLen, vy / vLen, residual[idx] >= 0))
            }
        }
        guard !endpoints.isEmpty else { return }

        let cosSteer = cosf(22.0 * Float.pi / 180.0)
        let sinSteer = sinf(22.0 * Float.pi / 180.0)

        residual.withUnsafeBufferPointer { rPtr in
            guard let r = rPtr.baseAddress else { return }
            for ep in endpoints {
                var cx = Float(ep.x)
                var cy = Float(ep.y)
                var tx = ep.dirX
                var ty = ep.dirY
                let polSign: Float = ep.isBright ? 1.0 : -1.0

                for step in 1...maxExtensionPx {
                    // Fan 3 candidate angles (-22 deg, 0 deg, +22 deg) and pick highest same-polarity residual
                    let candidates: [(Float, Float)] = [
                        (tx, ty),
                        (tx * cosSteer - ty * sinSteer, tx * sinSteer + ty * cosSteer),
                        (tx * cosSteer + ty * sinSteer, -tx * sinSteer + ty * cosSteer)
                    ]
                    var bestScore: Float = -Float.greatestFiniteMagnitude
                    var bestX = cx + tx
                    var bestY = cy + ty
                    var bestTx = tx
                    var bestTy = ty

                    for (ux, uy) in candidates {
                        let nx = cx + ux
                        let ny = cy + uy
                        guard nx >= 2, nx < Float(width - 2), ny >= 2, ny < Float(height - 2) else { continue }
                        let val = polSign * LocalTangentField.sampleBilinearClamped(r, width: width, height: height, x: nx, y: ny)
                        // Small preference for straight continuation
                        let straightBias: Float = (ux == tx && uy == ty) ? 1.05 : 1.0
                        if val * straightBias > bestScore {
                            bestScore = val * straightBias
                            bestX = nx
                            bestY = ny
                            bestTx = ux
                            bestTy = uy
                        }
                    }

                    let ix = min(max(Int(bestX.rounded()), 0), width - 1)
                    let iy = min(max(Int(bestY.rounded()), 0), height - 1)
                    let idx = iy * width + ix
                    if let inc = inclusionMask, idx < inc.count, inc[idx] == 0 { break }
                    if let prot = protectMask, idx < prot.count, prot[idx] != 0 { break }
                    if let es = edgeShield, idx < es.count, es[idx] >= 0.45 { break }

                    let madFloor = idx < hfMAD.count ? hfMAD[idx] : 0.005
                    let stopFloor = max(0.008, 1.55 * madFloor)
                    let rawVal = polSign * r[idx]
                    guard rawVal >= stopFloor else { break }

                    // Stop if we merged into another already-detected hair pixel after step >= 2
                    if step >= 2 && hairMask[ix, iy] { break }

                    hairMask.set(ix, iy, true)
                    cx = bestX
                    cy = bestY
                    tx = bestTx
                    ty = bestTy
                }
            }
        }
    }
}
