import Accelerate
import Foundation

/// 16-bit Float32 1D directional FDM layer-line inpainter.
///
/// Estimates the dominant local FDM layer-line angle in the clean ROI annulus (or uses an
/// explicit override), rotates the ROI by `-layerAngleDeg` via Catmull-Rom bicubic interpolation
/// when `|angle| >= 0.5°`, interpolates each masked horizontal run `[s, e)` from up to 4 clean
/// pixels on the left and 4 on the right plus matched `std * 0.45` directional micro-texture
/// (seeded deterministically per defect ID), rotates back, and preserves all pixels outside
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
        let angleDeg: Float
        if let explicit = layerAngleDeg {
            angleDeg = explicit
        } else {
            angleDeg = estimateLocalLayerAngleDegrees(roi: roi, mask: mask)
        }

        // Physical ROI channel bounds to handle both [0, 1] sRGB and extended linear light cleanly
        let boundsR = knownChannelBounds(roi.red, mask: mask)
        let boundsG = knownChannelBounds(roi.green, mask: mask)
        let boundsB = knownChannelBounds(roi.blue, mask: mask)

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
                boundsR: boundsR,
                boundsG: boundsG,
                boundsB: boundsB,
                seed: seed
            )
            outR = r
            outG = g
            outB = b
        } else {
            let rad = angleDeg * Float.pi / 180.0
            let cosA = cosf(rad)
            let sinA = sinf(rad)

            // Expanded rotated canvas dimensions so no clean annulus pixel clips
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

            // Forward transform of rotated canvas (rotated by -angleDeg):
            // x_src = srcCx + dx * cos(-angle) + dy * sin(-angle) -> wait:
            // Rotating image by -angleDeg means pixel at (dx, dy) in rotated frame comes from
            // rotation by +angleDeg of (dx, dy) in source frame:
            // sx = srcCx + dx * cosA - dy * sinA
            // sy = srcCy + dx * sinA + dy * cosA
            // Check: a horizontal line y = y0 rotated by -angle has direction (cosA, -sinA),
            // Wait: if layer line in source has slope dy/dx = tan(+angle), i.e. direction (cosA, sinA),
            // then moving along rotated horizontal +dx moves source by (cosA, sinA)!
            // Yes: sx = srcCx + dx * cosA - dy * sinA, sy = srcCy + dx * sinA + dy * cosA!
            // Let's verify: increasing dx by +1 changes (sx, sy) by (+cosA, +sinA), which is exact layer direction!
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

                                rotR[rIdx] = sampleCleanCatmullRomOrBilinear(rs, mask: mask, width: width, height: height, x: sx, y: sy, low: boundsR.low, high: boundsR.high)
                                rotG[rIdx] = sampleCleanCatmullRomOrBilinear(gs, mask: mask, width: width, height: height, x: sx, y: sy, low: boundsG.low, high: boundsG.high)
                                rotB[rIdx] = sampleCleanCatmullRomOrBilinear(bs, mask: mask, width: width, height: height, x: sx, y: sy, low: boundsB.low, high: boundsB.high)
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
                boundsR: boundsR,
                boundsG: boundsG,
                boundsB: boundsB,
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
                                // Inverse of (sx = dx*cosA - dy*sinA, sy = dx*sinA + dy*cosA)
                                let rx = dstCx + sx * cosA + sy * sinA
                                let ry = dstCy - sx * sinA + sy * cosA
                                outR[idx] = sampleCatmullRomClamped(rr, width: rotW, height: rotH, x: rx, y: ry, low: boundsR.low, high: boundsR.high)
                                outG[idx] = sampleCatmullRomClamped(rg, width: rotW, height: rotH, x: rx, y: ry, low: boundsG.low, high: boundsG.high)
                                outB[idx] = sampleCatmullRomClamped(rb, width: rotW, height: rotH, x: rx, y: ry, low: boundsB.low, high: boundsB.high)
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

    // MARK: - Local Layer Angle Estimation

    /// Estimates the dominant surface layer-line angle in degrees `(-90, +90]` around the defect
    /// from clean Scharr gradient tensors in the surrounding annulus.
    public static func estimateLocalLayerAngleDegrees(
        roi: PlanarFloatROI,
        mask: [Bool]
    ) -> Float {
        let w = roi.rect.width
        let h = roi.rect.height
        guard w >= 5, h >= 5 else { return 0.0 }

        let luma = ROIOps.luminance(roi: roi)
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

                let p00 = luma[(y - 1) * w + (x - 1)]
                let p01 = luma[(y - 1) * w + x]
                let p02 = luma[(y - 1) * w + (x + 1)]
                let p10 = luma[row + (x - 1)]
                let p12 = luma[row + (x + 1)]
                let p20 = luma[(y + 1) * w + (x - 1)]
                let p21 = luma[(y + 1) * w + x]
                let p22 = luma[(y + 1) * w + (x + 1)]

                let gx = Double(3 * (p02 - p00) + 10 * (p12 - p10) + 3 * (p22 - p20)) / 32.0
                let gy = Double(3 * (p20 - p00) + 10 * (p21 - p01) + 3 * (p22 - p02)) / 32.0
                let mag2 = gx * gx + gy * gy
                guard mag2 > 1e-7 && mag2 < 0.04 else { continue }

                jxx += gx * gx
                jxy += gx * gy
                jyy += gy * gy
                weightSum += 1.0
            }
        }

        guard weightSum > 4.0 else { return 0.0 }

        let trace = jxx + jyy
        let diff = jxx - jyy
        let disc = sqrt(diff * diff + 4.0 * jxy * jxy)
        let lPlus = 0.5 * (trace + disc)
        let lMinus = 0.5 * (trace - disc)
        let coh = trace > 1e-10 ? pow((lPlus - lMinus) / trace, 2.0) : 0.0
        guard coh >= 0.18 else { return 0.0 }

        // Dominant gradient angle phi -> isophote/layer tangent angle = phi + pi/2 wrapped to (-90, +90]
        let phi = 0.5 * atan2(2.0 * jxy, diff)
        var deg = Float((phi + Double.pi * 0.5) * (180.0 / Double.pi))
        while deg <= -90.0 { deg += 180.0 }
        while deg > 90.0 { deg -= 180.0 }
        return deg
    }

    // MARK: - 1D Row Run Interpolation + Matched Directional Micro-Texture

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
        let minNoise: Float = 0.4 / 255.0
        let maxNoise: Float = 2.2 / 255.0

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

                // Collect up to 4 clean in-bounds pixels on the left and 4 on the right
                var lR = [Float](), lG = [Float](), lB = [Float]()
                lR.reserveCapacity(4); lG.reserveCapacity(4); lB.reserveCapacity(4)
                var lx = s - 1
                while lx >= 0 && lR.count < 4 {
                    let idx = row + lx
                    if valid[idx] && !mask[idx] {
                        lR.append(red[idx])
                        lG.append(green[idx])
                        lB.append(blue[idx])
                    }
                    lx -= 1
                }

                var rR = [Float](), rG = [Float](), rB = [Float]()
                rR.reserveCapacity(4); rG.reserveCapacity(4); rB.reserveCapacity(4)
                var rx = e
                while rx < width && rR.count < 4 {
                    let idx = row + rx
                    if valid[idx] && !mask[idx] {
                        rR.append(red[idx])
                        rG.append(green[idx])
                        rB.append(blue[idx])
                    }
                    rx += 1
                }

                // Fallback to vertical neighbors if a run reaches the ROI border on both sides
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

                let leftMeanR = mean(effLeftR)
                let leftMeanG = mean(effLeftG)
                let leftMeanB = mean(effLeftB)
                let rightMeanR = mean(effRightR)
                let rightMeanG = mean(effRightG)
                let rightMeanB = mean(effRightB)

                let allR = effLeftR + effRightR
                let allG = effLeftG + effRightG
                let allB = effLeftB + effRightB
                let rawStdR = stdDev(allR)
                let rawStdG = stdDev(allG)
                let rawStdB = stdDev(allB)

                let stdR: Float = rawStdR > 1e-6 ? min(max(rawStdR * 0.45, minNoise), maxNoise) : 0.0
                let stdG: Float = rawStdG > 1e-6 ? min(max(rawStdG * 0.45, minNoise), maxNoise) : 0.0
                let stdB: Float = rawStdB > 1e-6 ? min(max(rawStdB * 0.45, minNoise), maxNoise) : 0.0

                let runLen = e - s
                let denom = Float(runLen + 1)
                for k in 0..<runLen {
                    let t = Float(k + 1) / denom
                    let (n1, n2) = rng.nextGaussianPair()
                    let (n3, _) = rng.nextGaussianPair()
                    // Mildly correlate RGB grain with luma dominance + channel variation
                    let gR = 0.80 * n1 + 0.20 * n2
                    let gG = 0.85 * n1 + 0.15 * n3
                    let gB = 0.80 * n1 - 0.20 * n2

                    let baseR = (1.0 - t) * leftMeanR + t * rightMeanR + gR * stdR
                    let baseG = (1.0 - t) * leftMeanG + t * rightMeanG + gG * stdG
                    let baseB = (1.0 - t) * leftMeanB + t * rightMeanB + gB * stdB

                    let px = row + s + k
                    red[px] = min(max(baseR, boundsR.low), boundsR.high)
                    green[px] = min(max(baseG, boundsG.low), boundsG.high)
                    blue[px] = min(max(baseB, boundsB.low), boundsB.high)
                }
            }
        }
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
        high: Float
    ) -> Float {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let ix = Int(floorf(cx))
        let iy = Int(floorf(cy))

        // Check if entire 4x4 Catmull-Rom stencil is clean
        var allClean4x4 = true
        outer: for dy in -1...2 {
            let sy = min(max(iy + dy, 0), height - 1) * width
            for dx in -1...2 {
                let sx = min(max(ix + dx, 0), width - 1)
                if mask[sy + sx] {
                    allClean4x4 = false
                    break outer
                }
            }
        }
        if allClean4x4 {
            return sampleCatmullRomClamped(ptr, width: width, height: height, x: cx, y: cy, low: low, high: high)
        }

        // Otherwise normalized bilinear strictly over clean (!mask) 2x2 neighbors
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
            if !mask[idx] {
                sum += w * ptr[idx]
                wSum += w
            }
        }
        if wSum > 1e-6 {
            return min(max(sum / wSum, low), high)
        }
        return min(max(ptr[iy * width + ix], low), high)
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

    private static func knownChannelBounds(_ channel: [Float], mask: [Bool]) -> (low: Float, high: Float) {
        var minV = Float.greatestFiniteMagnitude
        var maxV = -Float.greatestFiniteMagnitude
        var hasKnown = false
        for i in 0..<channel.count where !mask[i] {
            let v = channel[i]
            if v < minV { minV = v }
            if v > maxV { maxV = v }
            hasKnown = true
        }
        guard hasKnown else { return (0.0, 1.0) }
        return (min(0.0, minV), max(1.0, maxV))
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
