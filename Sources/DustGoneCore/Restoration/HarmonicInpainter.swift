import Accelerate
import Foundation

// MARK: - Shared Internal ROI Float32 Utilities

internal enum ROIOps {
    /// Converts `BitMask` region matching `rect` into a compact row-major `[Bool]` mask.
    static func extractLocalMask(from bitMask: BitMask, rect: PixelRect) -> [Bool] {
        var mask = [Bool](repeating: false, count: rect.area)
        for ly in 0..<rect.height {
            let gy = rect.y + ly
            let rowBase = ly * rect.width
            for lx in 0..<rect.width {
                if bitMask[rect.x + lx, gy] {
                    mask[rowBase + lx] = true
                }
            }
        }
        return mask
    }

    /// Computes exact Euclidean distance (squared, then sqrt) from the nearest `false` (known) pixel
    /// for every pixel in `mask` using Felzenszwalb-Huttenlocher 1D distance transform in O(N).
    static func distanceToKnown(mask: [Bool], width: Int, height: Int) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let inf: Float = 1e12
        var f = [Float](repeating: inf, count: count)
        for i in 0..<count where !mask[i] {
            f[i] = 0
        }

        // 1D squared distance transform along columns
        var g = [Float](repeating: 0, count: count)
        var v = [Int](repeating: 0, count: max(width, height))
        var z = [Float](repeating: 0, count: max(width, height) + 1)

        for x in 0..<width {
            var k = 0
            v[0] = 0
            z[0] = -inf
            z[1] = inf
            for q in 1..<height {
                let fq = f[q * width + x]
                var s: Float = 0
                while true {
                    let r = v[k]
                    let fr = f[r * width + x]
                    if fq >= inf * 0.5 && fr >= inf * 0.5 {
                        s = inf
                    } else if fq >= inf * 0.5 {
                        s = inf
                    } else if fr >= inf * 0.5 {
                        s = -inf
                    } else {
                        s = ((fq + Float(q * q)) - (fr + Float(r * r))) / Float(2 * (q - r))
                    }
                    if s <= z[k] {
                        k -= 1
                        if k < 0 {
                            k = 0
                            break
                        }
                    } else {
                        break
                    }
                }
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = inf
            }

            k = 0
            for q in 0..<height {
                while z[k + 1] < Float(q) {
                    k += 1
                }
                let r = v[k]
                let dq = Float(q - r)
                g[q * width + x] = min(inf, dq * dq + f[r * width + x])
            }
        }

        // 1D squared distance transform along rows
        var dist = [Float](repeating: 0, count: count)
        for y in 0..<height {
            let row = y * width
            var k = 0
            v[0] = 0
            z[0] = -inf
            z[1] = inf
            for q in 1..<width {
                let gq = g[row + q]
                var s: Float = 0
                while true {
                    let r = v[k]
                    let gr = g[row + r]
                    if gq >= inf * 0.5 && gr >= inf * 0.5 {
                        s = inf
                    } else if gq >= inf * 0.5 {
                        s = inf
                    } else if gr >= inf * 0.5 {
                        s = -inf
                    } else {
                        s = ((gq + Float(q * q)) - (gr + Float(r * r))) / Float(2 * (q - r))
                    }
                    if s <= z[k] {
                        k -= 1
                        if k < 0 {
                            k = 0
                            break
                        }
                    } else {
                        break
                    }
                }
                k += 1
                v[k] = q
                z[k] = s
                z[k + 1] = inf
            }

            k = 0
            for q in 0..<width {
                while z[k + 1] < Float(q) {
                    k += 1
                }
                let r = v[k]
                let dq = Float(q - r)
                let d2 = dq * dq + g[row + r]
                dist[row + q] = d2 >= inf * 0.5 ? Float(max(width, height)) : sqrtf(d2)
            }
        }
        return dist
    }

    /// Computes distance from the nearest `true` (defect) pixel for every `false` pixel.
    static func distanceToDefect(mask: [Bool], width: Int, height: Int) -> [Float] {
        let inverted = mask.map { !$0 }
        return distanceToKnown(mask: inverted, width: width, height: height)
    }

    /// Builds a smooth cosine-feathered alpha mask in [0, 1] inside `roi.rect`.
    /// Pixels inside `defectMask` have alpha = 1.0, pixels within `featherRadius` outside
    /// roll off smoothly with raised cosine `(0.5 * (1 + cos(pi * d / R)))`, and pixels
    /// beyond `featherRadius` have exact `0.0` (guaranteeing bit-identical preservation).
    static func buildFeatheredAlpha(
        defectMask: [Bool],
        width: Int,
        height: Int,
        featherRadius: Float,
        intensity: Float = 1.0
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let clampedIntensity = min(max(intensity, 0.0), 1.0)
        if clampedIntensity <= 0.0 {
            return [Float](repeating: 0.0, count: count)
        }

        if featherRadius <= 0.05 {
            var alpha = [Float](repeating: 0.0, count: count)
            for i in 0..<count where defectMask[i] {
                alpha[i] = clampedIntensity
            }
            return alpha
        }

        let distOut = distanceToDefect(mask: defectMask, width: width, height: height)
        var alpha = [Float](repeating: 0.0, count: count)
        let invR = 1.0 / featherRadius
        for i in 0..<count {
            if defectMask[i] {
                alpha[i] = clampedIntensity
            } else {
                let d = distOut[i]
                if d < featherRadius {
                    let t = d * invR
                    let w = 0.5 * (1.0 + cosf(.pi * t))
                    alpha[i] = w > 1e-5 ? w * clampedIntensity : 0.0
                }
            }
        }
        return alpha
    }

    /// Computes luminance `0.2126*R + 0.7152*G + 0.0722*B` in Float32 via vDSP.
    static func luminance(roi: PlanarFloatROI) -> [Float] {
        let n = vDSP_Length(roi.rect.area)
        guard n > 0 else { return [] }
        var luma = [Float](repeating: 0, count: roi.rect.area)
        var wr: Float = 0.2126
        var wg: Float = 0.7152
        var wb: Float = 0.0722
        roi.red.withUnsafeBufferPointer { r in
            roi.green.withUnsafeBufferPointer { g in
                roi.blue.withUnsafeBufferPointer { b in
                    luma.withUnsafeMutableBufferPointer { dst in
                        vDSP_vsmul(r.baseAddress!, 1, &wr, dst.baseAddress!, 1, n)
                        vDSP_vsma(g.baseAddress!, 1, &wg, dst.baseAddress!, 1, dst.baseAddress!, 1, n)
                        vDSP_vsma(b.baseAddress!, 1, &wb, dst.baseAddress!, 1, dst.baseAddress!, 1, n)
                    }
                }
            }
        }
        return luma
    }

    /// Separable Gaussian blur on a Float32 buffer using reflect-101 border clamping.
    static func gaussianBlur(_ src: [Float], width: Int, height: Int, sigma: Float) -> [Float] {
        guard width > 0, height > 0, sigma > 0.1 else { return src }
        let radius = max(1, Int(ceilf(sigma * 3.0)))
        let kSize = radius * 2 + 1
        var kernel = [Float](repeating: 0, count: kSize)
        let invTwoSigma2 = 1.0 / (2.0 * sigma * sigma)
        var sum: Float = 0
        for i in 0..<kSize {
            let d = Float(i - radius)
            let w = expf(-d * d * invTwoSigma2)
            kernel[i] = w
            sum += w
        }
        let invSum = 1.0 / max(sum, 1e-12)
        for i in 0..<kSize { kernel[i] *= invSum }

        var temp = [Float](repeating: 0, count: width * height)
        var dst = [Float](repeating: 0, count: width * height)

        // Horizontal pass
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                var acc: Float = 0
                for k in -radius...radius {
                    let sx = clampCoord(x + k, limit: width)
                    acc += src[row + sx] * kernel[k + radius]
                }
                temp[row + x] = acc
            }
        }

        // Vertical pass
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                var acc: Float = 0
                for k in -radius...radius {
                    let sy = clampCoord(y + k, limit: height)
                    acc += temp[sy * width + x] * kernel[k + radius]
                }
                dst[row + x] = acc
            }
        }
        return dst
    }

    /// Normalized Gaussian convolution over known (`!mask`) pixels only, preventing defect pixels
    /// from contaminating the low-frequency background surface estimate.
    static func normalizedGaussianBlur(
        _ src: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        sigma: Float
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        var weightedSrc = [Float](repeating: 0, count: count)
        var weightMask = [Float](repeating: 0, count: count)
        for i in 0..<count where !mask[i] {
            weightedSrc[i] = src[i]
            weightMask[i] = 1.0
        }
        let num = gaussianBlur(weightedSrc, width: width, height: height, sigma: sigma)
        let den = gaussianBlur(weightMask, width: width, height: height, sigma: sigma)
        var out = [Float](repeating: 0, count: count)
        for i in 0..<count {
            if den[i] > 1e-4 {
                out[i] = num[i] / den[i]
            } else {
                out[i] = src[i]
            }
        }
        return out
    }

    @inline(__always)
    static func clampCoord(_ v: Int, limit: Int) -> Int {
        if v < 0 { return 0 }
        if v >= limit { return limit - 1 }
        return v
    }

    @inline(__always)
    static func sampleBilinear(_ data: [Float], width: Int, height: Int, x: Float, y: Float) -> Float {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let x0 = Int(floorf(cx))
        let y0 = Int(floorf(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let fx = cx - Float(x0)
        let fy = cy - Float(y0)

        let v00 = data[y0 * width + x0]
        let v10 = data[y0 * width + x1]
        let v01 = data[y1 * width + x0]
        let v11 = data[y1 * width + x1]
        let top = v00 + fx * (v10 - v00)
        let bot = v01 + fx * (v11 - v01)
        return top + fy * (bot - top)
    }

    /// Estimates clean-annulus dominant gradient/isophote structure tensor and micro-texture std dev.
    static func analyzeAnnulus(
        roi: PlanarFloatROI,
        mask: [Bool],
        annulusRadius: Int = 12
    ) -> (theta: Float, coherence: Float, highFreqStdDev: Float) {
        let w = roi.rect.width
        let h = roi.rect.height
        guard w >= 3, h >= 3 else { return (0, 0, 0) }

        let luma = luminance(roi: roi)
        let dist = distanceToDefect(mask: mask, width: w, height: h)
        let maxDist = Float(max(2, annulusRadius))

        var jxx: Double = 0
        var jxy: Double = 0
        var jyy: Double = 0
        var weightSum: Double = 0

        let lowLuma = normalizedGaussianBlur(luma, mask: mask, width: w, height: h, sigma: 2.2)
        var hfSum: Double = 0
        var hfSqSum: Double = 0
        var hfCount: Int = 0

        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let idx = row + x
                guard !mask[idx], dist[idx] <= maxDist else { continue }

                // High-frequency residual variance in annulus
                let hf = Double(luma[idx] - lowLuma[idx])
                hfSum += hf
                hfSqSum += hf * hf
                hfCount += 1

                // Require clean 3x3 neighborhood for uncontaminated Scharr gradient
                var clean3x3 = true
                for dy in -1...1 {
                    let r = (y + dy) * w
                    if mask[r + x - 1] || mask[r + x] || mask[r + x + 1] {
                        clean3x3 = false
                        break
                    }
                }
                guard clean3x3 else { continue }

                let p00 = luma[(y - 1) * w + (x - 1)]
                let p01 = luma[(y - 1) * w + x]
                let p02 = luma[(y - 1) * w + (x + 1)]
                let p10 = luma[row + (x - 1)]
                let p12 = luma[row + (x + 1)]
                let p20 = luma[(y + 1) * w + (x - 1)]
                let p21 = luma[(y + 1) * w + x]
                let p22 = luma[(y + 1) * w + (x + 1)]

                // Normalized Scharr operator (sum of positive weights = 16 -> divide by 32)
                let gx = Double((3 * (p02 - p00) + 10 * (p12 - p10) + 3 * (p22 - p20))) / 32.0
                let gy = Double((3 * (p20 - p00) + 10 * (p21 - p01) + 3 * (p22 - p02))) / 32.0

                let weight = 1.0 / (1.0 + Double(dist[idx]) * 0.25)
                jxx += weight * gx * gx
                jxy += weight * gx * gy
                jyy += weight * gy * gy
                weightSum += weight
            }
        }

        let hfStd: Float
        if hfCount > 4 {
            let mean = hfSum / Double(hfCount)
            let varVal = max(0.0, hfSqSum / Double(hfCount) - mean * mean)
            hfStd = Float(sqrt(varVal))
        } else {
            hfStd = 0
        }

        guard weightSum > 0 else { return (0, 0, hfStd) }

        let trace = jxx + jyy
        let diff = jxx - jyy
        let disc = sqrt(diff * diff + 4.0 * jxy * jxy)
        let lambdaPlus = 0.5 * (trace + disc)
        let lambdaMinus = 0.5 * (trace - disc)
        let denom = lambdaPlus + lambdaMinus + 1e-12
        let coherence = Float(pow((lambdaPlus - lambdaMinus) / denom, 2.0))

        // Gradient angle phi -> isophote tangent angle theta = phi + pi/2
        let phi = 0.5 * atan2(2.0 * jxy, diff)
        let theta = Float(phi + Double.pi * 0.5)
        return (theta, min(max(coherence, 0), 1), hfStd)
    }

    /// Deterministic SplitMix64 PRNG for repeatable Float32 micro-grain synthesis.
    struct SplitMix64 {
        private var state: UInt64

        init(seed: UInt64) {
            self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
        }

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }

        mutating func nextUnitFloat() -> Float {
            let v = nextUInt64() >> 40
            return Float(v) / Float(1 << 24)
        }

        mutating func nextGaussianPair() -> (Float, Float) {
            let u1 = max(nextUnitFloat(), 1e-7)
            let u2 = nextUnitFloat()
            let mag = sqrtf(-2.0 * logf(u1))
            let ang = 2.0 * Float.pi * u2
            return (mag * cosf(ang), mag * sinf(ang))
        }
    }
}

// MARK: - Harmonic & Biharmonic Float32 Inpainter

/// Iterative Red-Black SOR Laplace / Biharmonic PDE solver in Float32 `[0, 1]`
/// designed for micro-specks (`area <= 36` px) and smooth 16-bit gradients,
/// preserving surface ramps to sub-LSB precision (`< 1e-5`).
public struct HarmonicInpainter: Sendable {
    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        maxIterations: Int = 600,
        tolerance: Float = 1e-6,
        useBiharmonicRefinement: Bool = true
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        guard width > 0, height > 0 else { return roi }

        var redCoords: [(x: Int, y: Int, idx: Int)] = []
        var blackCoords: [(x: Int, y: Int, idx: Int)] = []
        redCoords.reserveCapacity(roi.rect.area / 4)
        blackCoords.reserveCapacity(roi.rect.area / 4)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                if mask[idx] {
                    if ((x + y) & 1) == 0 {
                        redCoords.append((x, y, idx))
                    } else {
                        blackCoords.append((x, y, idx))
                    }
                }
            }
        }

        if redCoords.isEmpty && blackCoords.isEmpty {
            return roi
        }

        let rOut = inpaintChannel(
            roi.red,
            mask: mask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            maxIterations: maxIterations,
            tolerance: tolerance,
            useBiharmonicRefinement: useBiharmonicRefinement
        )
        let gOut = inpaintChannel(
            roi.green,
            mask: mask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            maxIterations: maxIterations,
            tolerance: tolerance,
            useBiharmonicRefinement: useBiharmonicRefinement
        )
        let bOut = inpaintChannel(
            roi.blue,
            mask: mask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            maxIterations: maxIterations,
            tolerance: tolerance,
            useBiharmonicRefinement: useBiharmonicRefinement
        )

        return PlanarFloatROI(rect: roi.rect, red: rOut, green: gOut, blue: bOut)
    }

    private static func inpaintChannel(
        _ input: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        redCoords: [(x: Int, y: Int, idx: Int)],
        blackCoords: [(x: Int, y: Int, idx: Int)],
        maxIterations: Int,
        tolerance: Float,
        useBiharmonicRefinement: Bool
    ) -> [Float] {
        var u = input

        // Compute clean boundary bounds to safeguard biharmonic overshoot near hard edges.
        var minKnown: Float = 1.0
        var maxKnown: Float = 0.0
        var hasKnown = false
        for i in 0..<u.count where !mask[i] {
            let v = u[i]
            if v < minKnown { minKnown = v }
            if v > maxKnown { maxKnown = v }
            hasKnown = true
        }
        guard hasKnown else { return u }

        // Fast boundary-seeded initialization: nearest known pixel value
        let meanKnown: Float = {
            var s: Double = 0
            var c = 0
            for i in 0..<u.count where !mask[i] {
                s += Double(u[i])
                c += 1
            }
            return c > 0 ? Float(s / Double(c)) : 0.5
        }()

        // Seed masked pixels with known-neighbor diffusion passes so SOR starts close to harmonic.
        for c in redCoords { u[c.idx] = meanKnown }
        for c in blackCoords { u[c.idx] = meanKnown }

        var valid = mask.map { !$0 }
        let allCoords = redCoords + blackCoords
        for _ in 0..<max(width, height) {
            var anyUpdated = false
            for c in allCoords where !valid[c.idx] {
                var sum: Float = 0
                var cnt: Float = 0
                if c.x > 0 && valid[c.idx - 1] { sum += u[c.idx - 1]; cnt += 1 }
                if c.x + 1 < width && valid[c.idx + 1] { sum += u[c.idx + 1]; cnt += 1 }
                if c.y > 0 && valid[c.idx - width] { sum += u[c.idx - width]; cnt += 1 }
                if c.y + 1 < height && valid[c.idx + width] { sum += u[c.idx + width]; cnt += 1 }
                if cnt > 0 {
                    u[c.idx] = sum / cnt
                    valid[c.idx] = true
                    anyUpdated = true
                }
            }
            if !anyUpdated { break }
        }

        // Phase 1: Red-Black SOR on 8-neighbor isotropic Laplace stencil (O(h^4) for harmonic fields).
        let omegaLaplace: Float = 1.82
        u.withUnsafeMutableBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            for iter in 0..<maxIterations {
                var maxDelta: Float = 0.0

                @inline(__always)
                func relax(_ c: (x: Int, y: Int, idx: Int)) {
                    let xm = c.x > 0 ? c.x - 1 : 0
                    let xp = c.x + 1 < width ? c.x + 1 : width - 1
                    let ym = c.y > 0 ? c.y - 1 : 0
                    let yp = c.y + 1 < height ? c.y + 1 : height - 1

                    let rowM = ym * width
                    let row0 = c.y * width
                    let rowP = yp * width

                    let axial = ptr[row0 + xm] + ptr[row0 + xp] + ptr[rowM + c.x] + ptr[rowP + c.x]
                    let diag = ptr[rowM + xm] + ptr[rowM + xp] + ptr[rowP + xm] + ptr[rowP + xp]
                    let target = (4.0 * axial + diag) * 0.05

                    let oldVal = ptr[c.idx]
                    let nextVal = oldVal + omegaLaplace * (target - oldVal)
                    ptr[c.idx] = nextVal
                    let delta = fabsf(nextVal - oldVal)
                    if delta > maxDelta { maxDelta = delta }
                }

                for c in redCoords { relax(c) }
                for c in blackCoords { relax(c) }

                if (iter & 15) == 15 && maxDelta < tolerance {
                    break
                }
            }
        }

        // Phase 2: 13-point Biharmonic refinement (Delta^2 u = 0) with clean-filtered outer ring
        // so single-pixel residual halo skirts or sensor noise on `!mask` never inject an inward curvature bowl.
        if useBiharmonicRefinement && width >= 5 && height >= 5 {
            var filteredBoundary = u
            for y in 0..<height {
                let row = y * width
                for x in 0..<width where !mask[row + x] {
                    // Check if any 4-neighbor is inside `mask` (immediate perimeter pixel)
                    let adjMask = (x > 0 && mask[row + x - 1])
                        || (x + 1 < width && mask[row + x + 1])
                        || (y > 0 && mask[row + x - width])
                        || (y + 1 < height && mask[row + x + width])
                    if adjMask {
                        var sum: Float = 0
                        var wSum: Float = 0
                        for dy in -1...1 {
                            let ny = y + dy
                            guard ny >= 0, ny < height else { continue }
                            for dx in -1...1 {
                                let nx = x + dx
                                guard nx >= 0, nx < width else { continue }
                                let nIdx = ny * width + nx
                                guard !mask[nIdx] else { continue }
                                let wt: Float = (dx == 0 && dy == 0) ? 1.0 : 1.5
                                sum += wt * u[nIdx]
                                wSum += wt
                            }
                        }
                        if wSum > 0 {
                            filteredBoundary[row + x] = sum / wSum
                        }
                    }
                }
            }
            for c in allCoords { filteredBoundary[c.idx] = u[c.idx] }
            u = filteredBoundary

            let biIterations = min(max(120, allCoords.count * 3), 320)
            let omegaBi: Float = 0.85
            let span = maxKnown - minKnown
            let lowBound = max(0.0, minKnown - span * 0.12)
            let highBound = min(1.0, maxKnown + span * 0.12)

            u.withUnsafeMutableBufferPointer { buf in
                guard let ptr = buf.baseAddress else { return }
                for iter in 0..<biIterations {
                    var maxDelta: Float = 0.0

                    @inline(__always)
                    func relaxBi(_ c: (x: Int, y: Int, idx: Int)) {
                        let xm1 = max(0, c.x - 1)
                        let xp1 = min(width - 1, c.x + 1)
                        let xm2 = max(0, c.x - 2)
                        let xp2 = min(width - 1, c.x + 2)
                        let ym1 = max(0, c.y - 1)
                        let yp1 = min(height - 1, c.y + 1)
                        let ym2 = max(0, c.y - 2)
                        let yp2 = min(height - 1, c.y + 2)

                        let rM2 = ym2 * width
                        let rM1 = ym1 * width
                        let r0 = c.y * width
                        let rP1 = yp1 * width
                        let rP2 = yp2 * width

                        let axial1 = ptr[r0 + xm1] + ptr[r0 + xp1] + ptr[rM1 + c.x] + ptr[rP1 + c.x]
                        let diag1 = ptr[rM1 + xm1] + ptr[rM1 + xp1] + ptr[rP1 + xm1] + ptr[rP1 + xp1]
                        let axial2 = ptr[r0 + xm2] + ptr[r0 + xp2] + ptr[rM2 + c.x] + ptr[rP2 + c.x]

                        let target = (8.0 * axial1 - 2.0 * diag1 - axial2) * 0.05
                        let oldVal = ptr[c.idx]
                        let nextVal = min(max(oldVal + omegaBi * (target - oldVal), lowBound), highBound)
                        ptr[c.idx] = nextVal
                        let delta = fabsf(nextVal - oldVal)
                        if delta > maxDelta { maxDelta = delta }
                    }

                    for c in redCoords { relaxBi(c) }
                    for c in blackCoords { relaxBi(c) }

                    if (iter & 15) == 15 && maxDelta < tolerance {
                        break
                    }
                }
            }
            for i in 0..<u.count where !mask[i] {
                u[i] = input[i]
            }
        }

        // Strict guarantee: known pixels remain exact and output is clamped [0, 1].
        for c in allCoords {
            u[c.idx] = min(max(u[c.idx], 0.0), 1.0)
        }
        return u
    }
}
