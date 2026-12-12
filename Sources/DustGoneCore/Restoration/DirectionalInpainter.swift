import Accelerate
import Foundation

/// Anisotropic Structure-Tensor-guided inpainter combining local isophote orientation
/// estimation, cross-defect cubic Hermite interpolation, directional high-frequency
/// donor transfer, and tangential anisotropic smoothing in Float32 `[0, 1]`.
/// Ideal for hairs/lint crossing FDM layer lines, brushed metal striations, and sharp edges.
public struct DirectionalInpainter: Sendable {
    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        overrideTheta: Float? = nil,
        anisotropicSmoothingPasses: Int = 3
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

        // 1. Compute global clean-annulus orientation and baseline Telea fill.
        let globalStats = ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 14)
        let baseline = TeleaInpainter.inpaint(roi: roi, mask: mask, radius: 4)

        // 2. Build dense double-angle structure tensor field (cos 2θ, sin 2θ) over clean pixels
        // and diffuse smoothly into the defect mask.
        let (fieldTheta, fieldCoherence) = computeOrientationField(
            roi: roi,
            mask: mask,
            fallbackTheta: overrideTheta ?? globalStats.theta,
            fallbackCoherence: globalStats.coherence,
            overrideTheta: overrideTheta
        )

        var outR = baseline.red
        var outG = baseline.green
        var outB = baseline.blue

        // Precompute 1D directional HF residual on clean pixels for wide-gap transfer.
        let maxSearch = min(max(width, height), 96)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                guard mask[idx] else { continue }

                let theta = fieldTheta[idx]
                let coherence = fieldCoherence[idx]
                let tx = cosf(theta)
                let ty = sinf(theta)

                // Raycast in -t and +t to locate clean anchors on both sides.
                let negHit = raycastToClean(
                    startX: Float(x),
                    startY: Float(y),
                    dirX: -tx,
                    dirY: -ty,
                    mask: mask,
                    width: width,
                    height: height,
                    maxDistance: Float(maxSearch)
                )
                let posHit = raycastToClean(
                    startX: Float(x),
                    startY: Float(y),
                    dirX: tx,
                    dirY: ty,
                    mask: mask,
                    width: width,
                    height: height,
                    maxDistance: Float(maxSearch)
                )

                guard let neg = negHit, let pos = posHit else {
                    continue
                }

                let totalSpan = neg.dist + pos.dist
                guard totalSpan > 0.25 else { continue }
                let u = neg.dist / totalSpan

                // Sample two points on each clean side for monotonic cubic Hermite interpolation.
                let step: Float = 1.5
                let p0x = neg.x
                let p0y = neg.y
                let pm1x = neg.x - tx * step
                let pm1y = neg.y - ty * step

                let p1x = pos.x
                let p1y = pos.y
                let p2x = pos.x + tx * step
                let p2y = pos.y + ty * step

                let hR = hermiteChannel(roi.red, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: p0x, p0y: p0y,
                                        p1x: p1x, p1y: p1y, p2x: p2x, p2y: p2y)
                let hG = hermiteChannel(roi.green, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: p0x, p0y: p0y,
                                        p1x: p1x, p1y: p1y, p2x: p2x, p2y: p2y)
                let hB = hermiteChannel(roi.blue, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: p0x, p0y: p0y,
                                        p1x: p1x, p1y: p1y, p2x: p2x, p2y: p2y)

                // Directional high-frequency donor transfer along the isophote ray for wider spans
                var hfR: Float = 0
                var hfG: Float = 0
                var hfB: Float = 0
                if totalSpan > 5.0 && coherence > 0.25 {
                    let windowEnvelope = sinf(.pi * u) * min(1.0, (totalSpan - 5.0) / 10.0) * coherence
                    let donorDist = min(neg.dist, pos.dist) + 2.0
                    let useNeg = neg.dist <= pos.dist
                    let donorX = useNeg ? (neg.x - tx * donorDist) : (pos.x + tx * donorDist)
                    let donorY = useNeg ? (neg.y - ty * donorDist) : (pos.y + ty * donorDist)

                    if isCleanPoint(x: donorX, y: donorY, mask: mask, width: width, height: height) {
                        hfR = directionalHighFreq(roi.red, x: donorX, y: donorY, tx: tx, ty: ty, mask: mask, width: width, height: height) * windowEnvelope
                        hfG = directionalHighFreq(roi.green, x: donorX, y: donorY, tx: tx, ty: ty, mask: mask, width: width, height: height) * windowEnvelope
                        hfB = directionalHighFreq(roi.blue, x: donorX, y: donorY, tx: tx, ty: ty, mask: mask, width: width, height: height) * windowEnvelope
                    }
                }

                let dirR = min(max(hR + hfR, 0.0), 1.0)
                let dirG = min(max(hG + hfG, 0.0), 1.0)
                let dirB = min(max(hB + hfB, 0.0), 1.0)

                // Confidence weight favors directional interpolation when span is compact or coherence is high.
                let spanReliability = expf(-max(0.0, totalSpan - 28.0) / 36.0)
                let alpha = min(max(0.25 + 0.75 * max(coherence, spanReliability * 0.85), 0.0), 1.0) * spanReliability
                outR[idx] = outR[idx] + alpha * (dirR - outR[idx])
                outG[idx] = outG[idx] + alpha * (dirG - outG[idx])
                outB[idx] = outB[idx] + alpha * (dirB - outB[idx])
            }
        }

        // 3. Tangential anisotropic diffusion passes (smooth strictly along isophote tangent t,
        // preserving cross-ridge sharpness on FDM layer lines and object edges).
        if anisotropicSmoothingPasses > 0 {
            for _ in 0..<anisotropicSmoothingPasses {
                outR = tangentialSmoothPass(outR, mask: mask, thetaField: fieldTheta, coherenceField: fieldCoherence, width: width, height: height)
                outG = tangentialSmoothPass(outG, mask: mask, thetaField: fieldTheta, coherenceField: fieldCoherence, width: width, height: height)
                outB = tangentialSmoothPass(outB, mask: mask, thetaField: fieldTheta, coherenceField: fieldCoherence, width: width, height: height)
            }
        }

        // Preserve known pixels verbatim.
        for i in 0..<count where !mask[i] {
            outR[i] = roi.red[i]
            outG[i] = roi.green[i]
            outB[i] = roi.blue[i]
        }

        return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
    }

    // MARK: - Orientation Field & Tensor Diffusion

    private static func computeOrientationField(
        roi: PlanarFloatROI,
        mask: [Bool],
        fallbackTheta: Float,
        fallbackCoherence: Float,
        overrideTheta: Float?
    ) -> (theta: [Float], coherence: [Float]) {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        if let fixed = overrideTheta {
            return (
                [Float](repeating: fixed, count: count),
                [Float](repeating: max(fallbackCoherence, 0.85), count: count)
            )
        }

        let luma = ROIOps.luminance(roi: roi)
        var c2 = [Float](repeating: 0, count: count)
        var s2 = [Float](repeating: 0, count: count)
        var coh = [Float](repeating: 0, count: count)
        var valid = [Bool](repeating: false, count: count)

        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let idx = row + x
                var clean = true
                for dy in -1...1 {
                    let r = (y + dy) * w
                    if mask[r + x - 1] || mask[r + x] || mask[r + x + 1] {
                        clean = false
                        break
                    }
                }
                guard clean else { continue }

                let p00 = luma[(y - 1) * w + (x - 1)]
                let p01 = luma[(y - 1) * w + x]
                let p02 = luma[(y - 1) * w + (x + 1)]
                let p10 = luma[row + (x - 1)]
                let p12 = luma[row + (x + 1)]
                let p20 = luma[(y + 1) * w + (x - 1)]
                let p21 = luma[(y + 1) * w + x]
                let p22 = luma[(y + 1) * w + (x + 1)]

                let gx = (3 * (p02 - p00) + 10 * (p12 - p10) + 3 * (p22 - p20)) / 32.0
                let gy = (3 * (p20 - p00) + 10 * (p21 - p01) + 3 * (p22 - p02)) / 32.0
                let mag2 = gx * gx + gy * gy
                guard mag2 > 1e-8 else { continue }

                // Tensor orientation: Jxx - Jyy = gx^2 - gy^2, 2*Jxy = 2*gx*gy
                // Isophote angle theta = phi + pi/2 => 2*theta = 2*phi + pi => negate double-angle vector
                let jDiff = gx * gx - gy * gy
                let jCross = 2.0 * gx * gy
                c2[idx] = -jDiff
                s2[idx] = -jCross
                coh[idx] = mag2
                valid[idx] = true
            }
        }

        // Smooth double-angle tensor over clean pixels, then diffuse into mask
        var weightMask = [Bool](repeating: true, count: count)
        for i in 0..<count where !valid[i] {
            weightMask[i] = false
        }
        let sc2 = ROIOps.normalizedGaussianBlur(c2, mask: weightMask.map { !$0 }, width: w, height: h, sigma: 2.5)
        let ss2 = ROIOps.normalizedGaussianBlur(s2, mask: weightMask.map { !$0 }, width: w, height: h, sigma: 2.5)

        // Compute global fallback double-angle vector
        let globalC2 = cosf(2.0 * fallbackTheta)
        let globalS2 = sinf(2.0 * fallbackTheta)

        var outTheta = [Float](repeating: fallbackTheta, count: count)
        var outCoh = [Float](repeating: fallbackCoherence, count: count)
        for i in 0..<count {
            let lx = sc2[i]
            let ly = ss2[i]
            let mag = hypotf(lx, ly)
            if mag > 1e-7 {
                // Blend local tensor with global annulus tensor when local energy is modest
                let blend = min(1.0, mag * 2500.0)
                let bx = blend * (lx / mag) + (1.0 - blend) * globalC2
                let by = blend * (ly / mag) + (1.0 - blend) * globalS2
                outTheta[i] = 0.5 * atan2f(by, bx)
                outCoh[i] = max(fallbackCoherence * 0.7, min(1.0, mag * 1500.0))
            }
        }
        return (outTheta, outCoh)
    }

    // MARK: - Raycasting & Cubic Hermite

    private static func raycastToClean(
        startX: Float,
        startY: Float,
        dirX: Float,
        dirY: Float,
        mask: [Bool],
        width: Int,
        height: Int,
        maxDistance: Float
    ) -> (x: Float, y: Float, dist: Float)? {
        let step: Float = 0.5
        var t: Float = 0.5
        while t <= maxDistance {
            let px = startX + dirX * t
            let py = startY + dirY * t
            if px < 0 || px >= Float(width) || py < 0 || py >= Float(height) {
                return nil
            }
            if hasCleanBilinearFootprint(x: px, y: py, mask: mask, width: width, height: height) {
                return (px, py, t)
            }
            t += step
        }
        return nil
    }

    @inline(__always)
    private static func hasCleanBilinearFootprint(
        x: Float,
        y: Float,
        mask: [Bool],
        width: Int,
        height: Int
    ) -> Bool {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let x0 = Int(floorf(cx))
        let y0 = Int(floorf(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        return !mask[y0 * width + x0] &&
               !mask[y0 * width + x1] &&
               !mask[y1 * width + x0] &&
               !mask[y1 * width + x1]
    }

    @inline(__always)
    private static func isCleanPoint(
        x: Float,
        y: Float,
        mask: [Bool],
        width: Int,
        height: Int
    ) -> Bool {
        guard x >= 0.5, x <= Float(width) - 1.5, y >= 0.5, y <= Float(height) - 1.5 else { return false }
        return hasCleanBilinearFootprint(x: x, y: y, mask: mask, width: width, height: height)
    }

    @inline(__always)
    private static func sampleCleanBilinear(
        _ data: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        x: Float,
        y: Float,
        fallback: Float
    ) -> Float {
        let cx = min(max(x, 0.0), Float(width - 1))
        let cy = min(max(y, 0.0), Float(height - 1))
        let x0 = Int(floorf(cx))
        let y0 = Int(floorf(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let fx = cx - Float(x0)
        let fy = cy - Float(y0)

        let w00 = (1.0 - fx) * (1.0 - fy)
        let w10 = fx * (1.0 - fy)
        let w01 = (1.0 - fx) * fy
        let w11 = fx * fy

        let i00 = y0 * width + x0
        let i10 = y0 * width + x1
        let i01 = y1 * width + x0
        let i11 = y1 * width + x1

        var sum: Float = 0
        var wSum: Float = 0
        if !mask[i00] { sum += w00 * data[i00]; wSum += w00 }
        if !mask[i10] { sum += w10 * data[i10]; wSum += w10 }
        if !mask[i01] { sum += w01 * data[i01]; wSum += w01 }
        if !mask[i11] { sum += w11 * data[i11]; wSum += w11 }
        return wSum > 1e-6 ? (sum / wSum) : fallback
    }

    @inline(__always)
    private static func hermiteChannel(
        _ channel: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        u: Float,
        span: Float,
        step: Float,
        pm1x: Float, pm1y: Float,
        p0x: Float, p0y: Float,
        p1x: Float, p1y: Float,
        p2x: Float, p2y: Float
    ) -> Float {
        let v0 = sampleCleanBilinear(channel, mask: mask, width: width, height: height, x: p0x, y: p0y, fallback: 0.5)
        let v1 = sampleCleanBilinear(channel, mask: mask, width: width, height: height, x: p1x, y: p1y, fallback: v0)
        let vm1 = sampleCleanBilinear(channel, mask: mask, width: width, height: height, x: pm1x, y: pm1y, fallback: v0)
        let v2 = sampleCleanBilinear(channel, mask: mask, width: width, height: height, x: p2x, y: p2y, fallback: v1)

        // Tangent slopes wrt normalized parameter u in [0, 1]
        let scale = min(span / max(step, 1e-4), 32.0)
        var m0 = (v0 - vm1) * scale
        var m1 = (v2 - v1) * scale

        // Fritsch-Carlson monotonic limiter prevents Hermite overshoot on steep transitions
        let delta = v1 - v0
        if fabsf(delta) < 1e-6 {
            m0 = 0
            m1 = 0
        } else {
            if m0 * delta <= 0 { m0 = 0 }
            if m1 * delta <= 0 { m1 = 0 }
            let a = m0 / delta
            let b = m1 / delta
            let r2 = a * a + b * b
            if r2 > 9.0 {
                let tau = 3.0 / sqrtf(r2)
                m0 = tau * a * delta
                m1 = tau * b * delta
            }
        }

        let u2 = u * u
        let u3 = u2 * u
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0
        let h10 = u3 - 2.0 * u2 + u
        let h01 = -2.0 * u3 + 3.0 * u2
        let h11 = u3 - u2
        let val = h00 * v0 + h10 * m0 + h01 * v1 + h11 * m1
        return min(max(val, 0.0), 1.0)
    }

    @inline(__always)
    private static func directionalHighFreq(
        _ channel: [Float],
        x: Float,
        y: Float,
        tx: Float,
        ty: Float,
        mask: [Bool],
        width: Int,
        height: Int
    ) -> Float {
        let center = ROIOps.sampleBilinear(channel, width: width, height: height, x: x, y: y)
        var sum: Float = center
        var weight: Float = 1.0
        for d in [-2.0 as Float, -1.0, 1.0, 2.0] {
            let sx = x + tx * d
            let sy = y + ty * d
            if isCleanPoint(x: sx, y: sy, mask: mask, width: width, height: height) {
                sum += ROIOps.sampleBilinear(channel, width: width, height: height, x: sx, y: sy)
                weight += 1.0
            }
        }
        return center - sum / weight
    }

    private static func tangentialSmoothPass(
        _ src: [Float],
        mask: [Bool],
        thetaField: [Float],
        coherenceField: [Float],
        width: Int,
        height: Int
    ) -> [Float] {
        var dst = src
        for y in 1..<(height - 1) {
            let row = y * width
            for x in 1..<(width - 1) {
                let idx = row + x
                guard mask[idx] else { continue }
                let theta = thetaField[idx]
                let coh = coherenceField[idx]
                let tx = cosf(theta)
                let ty = sinf(theta)
                let vPrev = ROIOps.sampleBilinear(src, width: width, height: height, x: Float(x) - tx, y: Float(y) - ty)
                let vNext = ROIOps.sampleBilinear(src, width: width, height: height, x: Float(x) + tx, y: Float(y) + ty)
                let smoothed = 0.25 * (vPrev + vNext) + 0.5 * src[idx]
                let blend = 0.35 + 0.45 * coh
                dst[idx] = src[idx] + blend * (smoothed - src[idx])
            }
        }
        return dst
    }
}
