import Accelerate
import Foundation

/// 16-bit Float32 all-angle (`0°…180°`) directional layer-line & brushed-streak inpainter.
///
/// Estimates the dominant local surface tangent angle across the full `0°…180°` (`(-90°, +90]`)
/// range using perceptual `CIE L*` Scharr structure tensors in the clean ROI annulus (or uses an
/// explicit override), rotates the ROI by `-layerAngleDeg` via strictly clean-donor Catmull-Rom
/// bicubic / normalized bilinear resampling (`0` bleed from masked dust pixels, with exact
/// zero-loss fast paths at `0°/180°` and `90°`), interpolates each masked run along the layer
/// direction with matched micro-texture noise, rotates back, and preserves all pixels outside
/// `mask` 100% bit-for-bit identical.
public struct DirectionalLayerInpainter: Sendable {
    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        layerAngleDeg: Float? = nil,
        defectID: UUID? = nil
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        let count = width * height
        guard width >= 3, height >= 3 else {
            return TeleaInpainter.inpaint(roi: roi, mask: mask)
        }

        var hasMask = false
        for m in mask where m {
            hasMask = true
            break
        }
        guard hasMask else { return roi }

        let seed = deterministicSeed(roi: roi, defectID: defectID)
        var angleDeg: Float
        if let explicit = layerAngleDeg {
            angleDeg = explicit
        } else {
            angleDeg = estimateLocalLayerAngleDegrees(roi: roi, mask: mask)
        }
        angleDeg = wrapAngleToHalfCircle(angleDeg)

        // Physical ROI channel bounds and clean mean fallback (prevents any masked pixel bleed).
        let boundsR = knownChannelStats(roi.red, mask: mask)
        let boundsG = knownChannelStats(roi.green, mask: mask)
        let boundsB = knownChannelStats(roi.blue, mask: mask)

        var outR: [Float]
        var outG: [Float]
        var outB: [Float]

        if abs(angleDeg) < 0.5 {
            var r = roi.red
            var g = roi.green
            var b = roi.blue
            let valid = [Bool](repeating: true, count: count)
            interpolateHorizontalRuns(
                red: &r,
                green: &g,
                blue: &b,
                mask: mask,
                valid: valid,
                width: width,
                height: height,
                boundsR: (boundsR.low, boundsR.high),
                boundsG: (boundsG.low, boundsG.high),
                boundsB: (boundsB.low, boundsB.high),
                seed: seed
            )
            outR = r
            outG = g
            outB = b
        } else if abs(abs(angleDeg) - 90.0) < 0.5 {
            // Exact 90° vertical layer/streak fast path via lossless transpose (no bicubic blur).
            var trR = [Float](repeating: 0, count: count)
            var trG = [Float](repeating: 0, count: count)
            var trB = [Float](repeating: 0, count: count)
            var trMask = [Bool](repeating: false, count: count)
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let sIdx = row + x
                    let dIdx = x * height + y
                    trR[dIdx] = roi.red[sIdx]
                    trG[dIdx] = roi.green[sIdx]
                    trB[dIdx] = roi.blue[sIdx]
                    trMask[dIdx] = mask[sIdx]
                }
            }
            let trValid = [Bool](repeating: true, count: count)
            interpolateHorizontalRuns(
                red: &trR,
                green: &trG,
                blue: &trB,
                mask: trMask,
                valid: trValid,
                width: height,
                height: width,
                boundsR: (boundsR.low, boundsR.high),
                boundsG: (boundsG.low, boundsG.high),
                boundsB: (boundsB.low, boundsB.high),
                seed: seed
            )
            outR = roi.red
            outG = roi.green
            outB = roi.blue
            for y in 0..<height {
                let row = y * width
                for x in 0..<width {
                    let idx = row + x
                    if mask[idx] {
                        let sIdx = x * height + y
                        outR[idx] = trR[sIdx]
                        outG[idx] = trG[sIdx]
                        outB[idx] = trB[sIdx]
                    }
                }
            }
        } else {
            let rad = angleDeg * Float.pi / 180.0
            let cosA = cosf(rad)
            let sinA = sinf(rad)

            // Expanded rotated canvas dimensions so no clean annulus pixel clips at any 0°…180° angle
            let rotW = Int(ceilf(Float(width) * abs(cosA) + Float(height) * abs(sinA))) + 4
            let rotH = Int(ceilf(Float(width) * abs(sinA) + Float(height) * abs(cosA))) + 4
            let rotCount = rotW * rotH

            let srcCx = Float(width - 1) * 0.5
            let srcCy = Float(height - 1) * 0.5
            let dstCx = Float(rotW - 1) * 0.5
            let dstCy = Float(rotH - 1) * 0.5

            var rotR = [Float](repeating: 0, count: rotCount)
            var rotG = [Float](repeating: 0, count: rotCount)
            var rotB = [Float](repeating: 0, count: rotCount)
            var rotMask = [Bool](repeating: false, count: rotCount)
            var rotValid = [Bool](repeating: false, count: rotCount)

            // Moving +1 along rotated horizontal dx steps (+cosA, +sinA) in source,
            // aligning rotated scanlines directly with the local layer/streak tangent.
            roi.red.withUnsafeBufferPointer { rSrc in
                roi.green.withUnsafeBufferPointer { gSrc in
                    roi.blue.withUnsafeBufferPointer { bSrc in
                        guard let rs = rSrc.baseAddress,
                              let gs = gSrc.baseAddress,
                              let bs = bSrc.baseAddress else { return }

                        for ry in 0..<rotH {
                            let dy = Float(ry) - dstCy
                            let rRow = ry * rotW
                            for rx in 0..<rotW {
                                let dx = Float(rx) - dstCx
                                let sx = srcCx + dx * cosA - dy * sinA
                                let sy = srcCy + dx * sinA + dy * cosA
                                let rIdx = rRow + rx

                                let inBounds = sx >= -0.5 && sx <= Float(width) - 0.5 && sy >= -0.5 && sy <= Float(height) - 0.5
                                if inBounds {
                                    rotValid[rIdx] = true
                                    rotMask[rIdx] = hasMaskedNeighbor2x2(mask: mask, width: width, height: height, x: sx, y: sy)
                                } else {
                                    rotValid[rIdx] = false
                                    rotMask[rIdx] = false
                                }

                                rotR[rIdx] = sampleCleanCatmullRomOrBilinear(
                                    rs, mask: mask, width: width, height: height, x: sx, y: sy,
                                    low: boundsR.low, high: boundsR.high, cleanFallback: boundsR.mean
                                )
                                rotG[rIdx] = sampleCleanCatmullRomOrBilinear(
                                    gs, mask: mask, width: width, height: height, x: sx, y: sy,
                                    low: boundsG.low, high: boundsG.high, cleanFallback: boundsG.mean
                                )
                                rotB[rIdx] = sampleCleanCatmullRomOrBilinear(
                                    bs, mask: mask, width: width, height: height, x: sx, y: sy,
                                    low: boundsB.low, high: boundsB.high, cleanFallback: boundsB.mean
                                )
                            }
                        }
                    }
                }
            }

            interpolateHorizontalRuns(
                red: &rotR,
                green: &rotG,
                blue: &rotB,
                mask: rotMask,
                valid: rotValid,
                width: rotW,
                height: rotH,
                boundsR: (boundsR.low, boundsR.high),
                boundsG: (boundsG.low, boundsG.high),
                boundsB: (boundsB.low, boundsB.high),
                seed: seed
            )

            // Rotate back by +angleDeg and composite strictly inside `mask`
            outR = roi.red
            outG = roi.green
            outB = roi.blue

            rotR.withUnsafeBufferPointer { rrPtr in
                rotG.withUnsafeBufferPointer { rgPtr in
                    rotB.withUnsafeBufferPointer { rbPtr in
                        guard let rr = rrPtr.baseAddress,
                              let rg = rgPtr.baseAddress,
                              let rb = rbPtr.baseAddress else { return }

                        for y in 0..<height {
                            let sy = Float(y) - srcCy
                            let row = y * width
                            for x in 0..<width {
                                let idx = row + x
                                guard mask[idx] else { continue }
                                let sx = Float(x) - srcCx
                                let rx = dstCx + sx * cosA + sy * sinA
                                let ry = dstCy - sx * sinA + sy * cosA
                                outR[idx] = sampleValidCatmullRomOrBilinear(
                                    rr, valid: rotValid, width: rotW, height: rotH, x: rx, y: ry,
                                    low: boundsR.low, high: boundsR.high, fallback: boundsR.mean
                                )
                                outG[idx] = sampleValidCatmullRomOrBilinear(
                                    rg, valid: rotValid, width: rotW, height: rotH, x: rx, y: ry,
                                    low: boundsG.low, high: boundsG.high, fallback: boundsG.mean
                                )
                                outB[idx] = sampleValidCatmullRomOrBilinear(
                                    rb, valid: rotValid, width: rotW, height: rotH, x: rx, y: ry,
                                    low: boundsB.low, high: boundsB.high, fallback: boundsB.mean
                                )
                            }
                        }
                    }
                }
            }
        }

        // Strict guarantee: pixels outside `mask` stay 100% bit-for-bit identical
        for i in 0..<count where !mask[i] {
            outR[i] = roi.red[i]
            outG[i] = roi.green[i]
            outB[i] = roi.blue[i]
        }

        return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
    }

    // MARK: - Local Layer Angle Estimation (0°…180° via CIE L* Structure Tensor)

    /// Estimates the dominant surface layer-line / streak tangent angle in degrees `(-90, +90]`
    /// covering the full `0°…180°` orientation circle from clean `CIE L*` Scharr gradient tensors
    /// weighted toward the defect annulus.
    public static func estimateLocalLayerAngleDegrees(
        roi: PlanarFloatROI,
        mask: [Bool]
    ) -> Float {
        let w = roi.rect.width
        let h = roi.rect.height
        guard w >= 5, h >= 5 else { return 0.0 }

        let luma = ROIOps.luminance(roi: roi)
        var lStar = [Float](repeating: 0, count: luma.count)
        for i in 0..<luma.count {
            let y = max(0.0, luma[i])
            let fy = y > 0.008856 ? cbrtf(y) : (7.787 * y + 16.0 / 116.0)
            lStar[i] = min(max((116.0 * fy - 16.0) * 0.01, 0.0), 1.0)
        }

        let dist = ROIOps.distanceToDefect(mask: mask, width: w, height: h)
        var jxx: Double = 0
        var jxy: Double = 0
        var jyy: Double = 0
        var weightSum: Double = 0

        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                var clean3x3 = true
                for dy in -1...1 {
                    let r = (y + dy) * w
                    if mask[r + x - 1] || mask[r + x] || mask[r + x + 1] {
                        clean3x3 = false
                        break
                    }
                }
                guard clean3x3 else { continue }

                let p00 = lStar[(y - 1) * w + (x - 1)]
                let p01 = lStar[(y - 1) * w + x]
                let p02 = lStar[(y - 1) * w + (x + 1)]
                let p10 = lStar[row + (x - 1)]
                let p12 = lStar[row + (x + 1)]
                let p20 = lStar[(y + 1) * w + (x - 1)]
                let p21 = lStar[(y + 1) * w + x]
                let p22 = lStar[(y + 1) * w + (x + 1)]

                let gx = Double(3 * (p02 - p00) + 10 * (p12 - p10) + 3 * (p22 - p20)) / 32.0
                let gy = Double(3 * (p20 - p00) + 10 * (p21 - p01) + 3 * (p22 - p02)) / 32.0
                let mag2 = gx * gx + gy * gy
                // Accept subtle dark-FDM / brushed-metal ridges in CIE L* while rejecting hard macro silhouettes
                guard mag2 > 2e-6 && mag2 < 0.16 else { continue }

                let d = Double(dist[row + x])
                let wt = 1.0 / (1.0 + 0.06 * d)
                jxx += wt * gx * gx
                jxy += wt * gx * gy
                jyy += wt * gy * gy
                weightSum += wt
            }
        }

        guard weightSum > 3.0 else { return 0.0 }

        let trace = jxx + jyy
        let diff = jxx - jyy
        let disc = sqrt(diff * diff + 4.0 * jxy * jxy)
        let lPlus = 0.5 * (trace + disc)
        let lMinus = 0.5 * (trace - disc)
        let coh = trace > 1e-10 ? pow((lPlus - lMinus) / trace, 2.0) : 0.0
        guard coh >= 0.14 else { return 0.0 }

        // Dominant gradient angle phi -> isophote/layer tangent angle = phi + pi/2 wrapped to (-90, +90]
        let phi = 0.5 * atan2(2.0 * jxy, diff)
        let deg = Float((phi + Double.pi * 0.5) * (180.0 / Double.pi))
        return wrapAngleToHalfCircle(deg)
    }

    @inline(__always)
    private static func wrapAngleToHalfCircle(_ angleDeg: Float) -> Float {
        var deg = angleDeg
        while deg <= -90.0 { deg += 180.0 }
        while deg > 90.0 { deg -= 180.0 }
        return deg
    }

    // MARK: - 1D Row Run Interpolation + Monotonic Hermite & Along-Ridge Micro-Texture

    private static func interpolateHorizontalRuns(
        red: inout [Float],
        green: inout [Float],
        blue: inout [Float],
        mask: [Bool],
        valid: [Bool],
        width: Int,
        height: Int,
        boundsR: (low: Float, high: Float),
        boundsG: (low: Float, high: Float),
        boundsB: (low: Float, high: Float),
        seed: UInt64
    ) {
        var rng = ROIOps.SplitMix64(seed: seed)

        for y in 0..<height {
            let row = y * width
            var x = 0
            while x < width {
                if !mask[row + x] || !valid[row + x] {
                    x += 1
                    continue
                }
                let s = x
                while x < width && mask[row + x] && valid[row + x] {
                    x += 1
                }
                let e = x

                // Collect up to 6 clean in-bounds pixels on the left and 6 on the right (nearest first)
                var lR = [Float](), lG = [Float](), lB = [Float]()
                lR.reserveCapacity(6); lG.reserveCapacity(6); lB.reserveCapacity(6)
                var lx = s - 1
                while lx >= 0 && lR.count < 6 {
                    let idx = row + lx
                    if valid[idx] && !mask[idx] {
                        lR.append(red[idx])
                        lG.append(green[idx])
                        lB.append(blue[idx])
                    }
                    lx -= 1
                }

                var rR = [Float](), rG = [Float](), rB = [Float]()
                rR.reserveCapacity(6); rG.reserveCapacity(6); rB.reserveCapacity(6)
                var rx = e
                while rx < width && rR.count < 6 {
                    let idx = row + rx
                    if valid[idx] && !mask[idx] {
                        rR.append(red[idx])
                        rG.append(green[idx])
                        rB.append(blue[idx])
                    }
                    rx += 1
                }

                if lR.isEmpty && rR.isEmpty {
                    let mid = (s + e) / 2
                    for dy in [-1, 1, -2, 2] {
                        let ny = y + dy
                        guard ny >= 0, ny < height else { continue }
                        let idx = ny * width + mid
                        if valid[idx] && !mask[idx] {
                            lR.append(red[idx])
                            lG.append(green[idx])
                            lB.append(blue[idx])
                            break
                        }
                    }
                    if lR.isEmpty { continue }
                }

                let effLeftR = lR.isEmpty ? rR : lR
                let effLeftG = lG.isEmpty ? rG : lG
                let effLeftB = lB.isEmpty ? rB : lB
                let effRightR = rR.isEmpty ? lR : rR
                let effRightG = rG.isEmpty ? lG : rG
                let effRightB = rB.isEmpty ? lB : rB

                let runLen = e - s
                let span = Float(runLen + 1)

                // Guard endpoints against faint 1-px outer PSF dust skirts while locking tightly to clean ridge tones,
                // using monotonic slope interpolation only when interior clean taps agree smoothly.
                let y0R = robustEndpoint(effLeftR), y1R = robustEndpoint(effRightR)
                let y0G = robustEndpoint(effLeftG), y1G = robustEndpoint(effRightG)
                let y0B = robustEndpoint(effLeftB), y1B = robustEndpoint(effRightB)
                let hR = hermiteParams(left: effLeftR, right: effRightR, y0: y0R, y1: y1R, runSpan: span, hasBothSides: !lR.isEmpty && !rR.isEmpty)
                let hG = hermiteParams(left: effLeftG, right: effRightG, y0: y0G, y1: y1G, runSpan: span, hasBothSides: !lG.isEmpty && !rG.isEmpty)
                let hB = hermiteParams(left: effLeftB, right: effRightB, y0: y0B, y1: y1B, runSpan: span, hasBothSides: !lB.isEmpty && !rB.isEmpty)

                // Estimate true along-ridge high-frequency micro-residual from second differences of clean pixels
                let hfStdR = ridgeHFStdDev(left: effLeftR, right: effRightR)
                let hfStdG = ridgeHFStdDev(left: effLeftG, right: effRightG)
                let hfStdB = ridgeHFStdDev(left: effLeftB, right: effRightB)
                let maxHF = max(hfStdR, max(hfStdG, hfStdB))
                let addMicroHF = maxHF > 0.0008

                for k in 0..<runLen {
                    let t = Float(k + 1) / span
                    var baseR = evalHermite(hR, t: t)
                    var baseG = evalHermite(hG, t: t)
                    var baseB = evalHermite(hB, t: t)

                    if addMicroHF {
                        let (n1, n2) = rng.nextGaussianPair()
                        let (n3, _) = rng.nextGaussianPair()
                        baseR += (0.82 * n1 + 0.18 * n2) * min(hfStdR * 0.45, 0.005)
                        baseG += (0.85 * n1 + 0.15 * n3) * min(hfStdG * 0.45, 0.005)
                        baseB += (0.82 * n1 - 0.18 * n2) * min(hfStdB * 0.45, 0.005)
                    }

                    let px = row + s + k
                    red[px] = min(max(baseR, boundsR.low), boundsR.high)
                    green[px] = min(max(baseG, boundsG.low), boundsG.high)
                    blue[px] = min(max(baseB, boundsB.low), boundsB.high)
                }
            }
        }
    }

    private static func robustEndpoint(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        guard values.count >= 3 else { return weightedEndpointMean(values) }
        // Compare immediate 1-px pixel values[0] against interior reference values[1], values[2]
        // so residual 1-px PSF dust tails cannot bias the entire ridge run.
        let innerRef = 0.55 * values[1] + 0.45 * values[2]
        if abs(values[0] - innerRef) > 0.015 {
            return 0.15 * values[0] + 0.48 * values[1] + 0.25 * values[2] + 0.12 * (values.count > 3 ? values[3] : values[2])
        }
        return weightedEndpointMean(values)
    }

    private static func hermiteParams(
        left: [Float],
        right: [Float],
        y0: Float,
        y1: Float,
        runSpan: Float,
        hasBothSides: Bool
    ) -> (y0: Float, y1: Float, m0: Float, m1: Float) {
        guard hasBothSides, left.count >= 4, right.count >= 4 else {
            return (y0, y1, 0, 0)
        }
        // Use clean interior taps [1..3] (skipping immediate [0] pixel that may touch faint optical halo)
        let sLeft = (left[1] - left[3]) * 0.5
        let sRight = (right[3] - right[1]) * 0.5

        let secant = y1 - y0
        var m0 = sLeft * runSpan * 0.75
        var m1 = sRight * runSpan * 0.75
        if abs(secant) < 1e-6 {
            return (y0, y1, 0, 0)
        }
        if m0 * secant < 0 { m0 = 0 }
        if m1 * secant < 0 { m1 = 0 }
        let alpha = m0 / secant
        let beta = m1 / secant
        let normSq = alpha * alpha + beta * beta
        if normSq > 9.0 {
            let tau = 3.0 / sqrtf(normSq)
            m0 *= tau
            m1 *= tau
        }
        return (y0, y1, m0, m1)
    }

    @inline(__always)
    private static func evalHermite(_ p: (y0: Float, y1: Float, m0: Float, m1: Float), t: Float) -> Float {
        let t2 = t * t
        let t3 = t2 * t
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        let h10 = t3 - 2.0 * t2 + t
        let h01 = -2.0 * t3 + 3.0 * t2
        let h11 = t3 - t2
        return h00 * p.y0 + h10 * p.m0 + h01 * p.y1 + h11 * p.m1
    }

    private static func ridgeHFStdDev(left: [Float], right: [Float]) -> Float {
        var sq: Float = 0
        var cnt = 0
        for arr in [left, right] where arr.count >= 3 {
            for i in 1..<(arr.count - 1) {
                let d2 = arr[i] - 0.5 * (arr[i - 1] + arr[i + 1])
                sq += d2 * d2
                cnt += 1
            }
        }
        return cnt > 0 ? sqrtf(sq / Float(cnt)) : 0.0
    }

    // MARK: - Catmull-Rom Bicubic & Clean-Only Resampling

    @inline(__always)
    private static func hasMaskedNeighbor2x2(
        mask: [Bool],
        width: Int,
        height: Int,
        x: Float,
        y: Float
    ) -> Bool {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let x0 = Int(floorf(cx))
        let y0 = Int(floorf(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        return mask[y0 * width + x0]
            || mask[y0 * width + x1]
            || mask[y1 * width + x0]
            || mask[y1 * width + x1]
    }

    @inline(__always)
    private static func sampleCleanCatmullRomOrBilinear(
        _ ptr: UnsafePointer<Float>,
        mask: [Bool],
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        low: Float,
        high: Float,
        cleanFallback: Float
    ) -> Float {
        sampleGuardedCatmullRomOrBilinear(
            ptr,
            flags: mask,
            allowTrue: false,
            width: width,
            height: height,
            x: x,
            y: y,
            low: low,
            high: high,
            fallback: cleanFallback
        )
    }

    @inline(__always)
    private static func sampleValidCatmullRomOrBilinear(
        _ ptr: UnsafePointer<Float>,
        valid: [Bool],
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        low: Float,
        high: Float,
        fallback: Float
    ) -> Float {
        sampleGuardedCatmullRomOrBilinear(
            ptr,
            flags: valid,
            allowTrue: true,
            width: width,
            height: height,
            x: x,
            y: y,
            low: low,
            high: high,
            fallback: fallback
        )
    }

    @inline(__always)
    private static func sampleGuardedCatmullRomOrBilinear(
        _ ptr: UnsafePointer<Float>,
        flags: [Bool],
        allowTrue: Bool,
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        low: Float,
        high: Float,
        fallback: Float
    ) -> Float {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let ix = Int(floorf(cx))
        let iy = Int(floorf(cy))

        // Check if entire 4x4 Catmull-Rom stencil is strictly allowed
        var allAllowed4x4 = true
        outer: for dy in -1...2 {
            let sy = min(max(iy + dy, 0), height - 1) * width
            for dx in -1...2 {
                let sx = min(max(ix + dx, 0), width - 1)
                if flags[sy + sx] != allowTrue {
                    allAllowed4x4 = false
                    break outer
                }
            }
        }
        if allAllowed4x4 {
            return sampleCatmullRomClamped(ptr, width: width, height: height, x: cx, y: cy, low: low, high: high)
        }

        // Otherwise normalized bilinear strictly over allowed 2x2 neighbors (0 bleed from disallowed pixels)
        let x1 = min(ix + 1, width - 1)
        let y1 = min(iy + 1, height - 1)
        let fx = cx - Float(ix)
        let fy = cy - Float(iy)
        let weights: [(Int, Int, Float)] = [
            (ix, iy, (1.0 - fx) * (1.0 - fy)),
            (x1, iy, fx * (1.0 - fy)),
            (ix, y1, (1.0 - fx) * fy),
            (x1, y1, fx * fy)
        ]
        var sum: Float = 0
        var wSum: Float = 0
        for (px, py, w) in weights {
            let idx = py * width + px
            if flags[idx] == allowTrue {
                sum += w * ptr[idx]
                wSum += w
            }
        }
        if wSum > 1e-6 {
            return min(max(sum / wSum, low), high)
        }
        return min(max(fallback, low), high)
    }

    @inline(__always)
    private static func catmullRomWeights(_ t: Float) -> (Float, Float, Float, Float) {
        let t2 = t * t
        let t3 = t2 * t
        let w0 = -0.5 * t3 + t2 - 0.5 * t
        let w1 = 1.5 * t3 - 2.5 * t2 + 1.0
        let w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        let w3 = 0.5 * t3 - 0.5 * t2
        return (w0, w1, w2, w3)
    }

    @inline(__always)
    private static func sampleCatmullRomClamped(
        _ ptr: UnsafePointer<Float>,
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        low: Float,
        high: Float
    ) -> Float {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let ix = Int(floorf(cx))
        let iy = Int(floorf(cy))
        let fx = cx - Float(ix)
        let fy = cy - Float(iy)

        let (wx0, wx1, wx2, wx3) = catmullRomWeights(fx)
        let (wy0, wy1, wy2, wy3) = catmullRomWeights(fy)

        let x0 = max(0, ix - 1)
        let x1 = min(max(0, ix), width - 1)
        let x2 = min(width - 1, ix + 1)
        let x3 = min(width - 1, ix + 2)

        @inline(__always)
        func sampleRow(_ sy: Int) -> Float {
            let r = min(max(sy, 0), height - 1) * width
            return ptr[r + x0] * wx0 + ptr[r + x1] * wx1 + ptr[r + x2] * wx2 + ptr[r + x3] * wx3
        }

        let v = sampleRow(iy - 1) * wy0
            + sampleRow(iy) * wy1
            + sampleRow(iy + 1) * wy2
            + sampleRow(iy + 2) * wy3
        return min(max(v, low), high)
    }

    private static func knownChannelStats(_ channel: [Float], mask: [Bool]) -> (low: Float, high: Float, mean: Float) {
        var minV = Float.greatestFiniteMagnitude
        var maxV = -Float.greatestFiniteMagnitude
        var sum: Double = 0
        var count = 0
        for i in 0..<channel.count where !mask[i] {
            let v = channel[i]
            if v < minV { minV = v }
            if v > maxV { maxV = v }
            sum += Double(v)
            count += 1
        }
        guard count > 0 else { return (0.0, 1.0, 0.5) }
        return (min(0.0, minV), max(1.0, maxV), Float(sum / Double(count)))
    }

    @inline(__always)
    private static func weightedEndpointMean(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let weights: [Float] = [0.42, 0.28, 0.18, 0.12]
        var num: Float = 0
        var den: Float = 0
        for (i, v) in values.enumerated() {
            let w = i < weights.count ? weights[i] : 0.10
            num += w * v
            den += w
        }
        return num / max(den, 1e-6)
    }

    @inline(__always)
    private static func mean(_ values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        var sum: Float = 0
        for v in values { sum += v }
        return sum / Float(values.count)
    }

    @inline(__always)
    private static func stdDev(_ values: [Float]) -> Float {
        guard values.count >= 2 else { return 0 }
        let m = mean(values)
        var sq: Float = 0
        for v in values {
            let d = v - m
            sq += d * d
        }
        return sqrtf(sq / Float(values.count))
    }

    private static func deterministicSeed(roi: PlanarFloatROI, defectID: UUID?) -> UInt64 {
        var h: UInt64 = UInt64(abs(roi.rect.x &* 73856093 ^ roi.rect.y &* 19349663 ^ roi.rect.area))
        if let id = defectID {
            let u = id.uuid
            let lo = UInt64(u.0)
                | (UInt64(u.1) << 8)
                | (UInt64(u.2) << 16)
                | (UInt64(u.3) << 24)
                | (UInt64(u.4) << 32)
                | (UInt64(u.5) << 40)
                | (UInt64(u.6) << 48)
                | (UInt64(u.7) << 56)
            let hi = UInt64(u.8)
                | (UInt64(u.9) << 8)
                | (UInt64(u.10) << 16)
                | (UInt64(u.11) << 24)
                | (UInt64(u.12) << 32)
                | (UInt64(u.13) << 40)
                | (UInt64(u.14) << 48)
                | (UInt64(u.15) << 56)
            h ^= lo &* 0x9E3779B97F4A7C15 ^ hi
        }
        return h == 0 ? 123456789 : h
    }
}
