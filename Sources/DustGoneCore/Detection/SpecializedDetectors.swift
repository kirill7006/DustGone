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
    public let estimatedLayerAngleDeg: Float
    public let layerCoherence: Float

    public init(
        width: Int,
        height: Int,
        brightDustMask: BitMask,
        darkDustMask: BitMask,
        hairMask: BitMask,
        protectMask: BitMask,
        estimatedLayerAngleDeg: Float = 0,
        layerCoherence: Float = 0
    ) {
        self.width = width
        self.height = height
        self.brightDustMask = brightDustMask
        self.darkDustMask = darkDustMask
        self.hairMask = hairMask
        self.protectMask = protectMask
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

        // Build dilated dark digit/icon protection mask + caller protectMask
        var darkFeatureRaw = [UInt8](repeating: 0, count: count)
        for i in 0..<count where luma[i] < darkThreshold {
            darkFeatureRaw[i] = 1
        }
        var darkProtected = dilateMaskBytes(darkFeatureRaw, width: width, height: height, radius: config.darkFeatureBufferPx)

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
        minContrast: Float
    ) -> Bool {
        let fx = Float(x)
        let fy = Float(y)
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0
        let dirs: [(Float, Float)] = [(1, 0), (0, 1), (0.70710677, 0.70710677), (-0.70710677, 0.70710677)]

        return luma.withUnsafeBufferPointer { lPtr -> Bool in
            guard let l = lPtr.baseAddress else { return false }
            var goodAxes = 0
            for (ux, uy) in dirs {
                let p6 = sampleBilinearClamped(l, width: width, height: height, x: fx + 6.0 * ux, y: fy + 6.0 * uy)
                let m6 = sampleBilinearClamped(l, width: width, height: height, x: fx - 6.0 * ux, y: fy - 6.0 * uy)
                let p11 = sampleBilinearClamped(l, width: width, height: height, x: fx + 11.0 * ux, y: fy + 11.0 * uy)
                let m11 = sampleBilinearClamped(l, width: width, height: height, x: fx - 11.0 * ux, y: fy - 11.0 * uy)

                let step6 = p6 - m6
                let step11 = p11 - m11
                if (step6 * step11 > 0) && abs(step6) > 0.085 && abs(step11) > 0.085 {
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

        var fineHist = [Int32](repeating: 0, count: 4096)
        var coarseHist = [Int32](repeating: 0, count: 64)

        q.withUnsafeBufferPointer { qPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                fineHist.withUnsafeMutableBufferPointer { fPtr in
                    coarseHist.withUnsafeMutableBufferPointer { cPtr in
                        guard let qb = qPtr.baseAddress,
                              let ob = oPtr.baseAddress,
                              let fh = fPtr.baseAddress,
                              let ch = cPtr.baseAddress else { return }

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

                        for y in 0..<height {
                            memset(fh, 0, 4096 * MemoryLayout<Int32>.stride)
                            memset(ch, 0, 64 * MemoryLayout<Int32>.stride)

                            // Initialize window for x = 0
                            for dy in -radius...radius {
                                let sy = min(max(y + dy, 0), height - 1)
                                let row = sy * width
                                for dx in -radius...radius {
                                    let sx = min(max(dx, 0), width - 1)
                                    addBin(Int(qb[row + sx]))
                                }
                            }

                            let dstRow = y * width
                            ob[dstRow] = Float(findMedianBin()) * inv4095

                            if width > 1 {
                                for x in 1..<width {
                                    let remX = max(0, x - radius - 1)
                                    let addX = min(width - 1, x + radius)
                                    for dy in -radius...radius {
                                        let sy = min(max(y + dy, 0), height - 1)
                                        let row = sy * width
                                        remBin(Int(qb[row + remX]))
                                        addBin(Int(qb[row + addX]))
                                    }
                                    ob[dstRow + x] = Float(findMedianBin()) * inv4095
                                }
                            }
                        }
                    }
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
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let x0 = Int(floorf(cx))
        let y0 = Int(floorf(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let fx = cx - Float(x0)
        let fy = cy - Float(y0)
        let r0 = y0 * width
        let r1 = y1 * width
        let top = ptr[r0 + x0] + fx * (ptr[r0 + x1] - ptr[r0 + x0])
        let bot = ptr[r1 + x0] + fx * (ptr[r1 + x1] - ptr[r1 + x0])
        return top + fy * (bot - top)
    }
}
