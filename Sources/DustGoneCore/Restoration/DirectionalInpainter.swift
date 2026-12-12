import Accelerate
import Foundation

/// Curve-Aligned Tensor Streamline inpainter combining harmonic double-angle orientation
/// diffusion `(cos 2θ, sin 2θ)`, forward/backward RK2 streamline tracing along the smooth
/// tangent field, cross-stream monotonic cubic Hermite interpolation, streamline-curved HF
/// donor transfer, and tangential anisotropic smoothing in Float32.
/// Ideal for hairs/lint crossing curved bevels, FDM layer lines, and brushed metal striations.
public struct DirectionalInpainter: Sendable {
    public init() {}

    private struct StreamlineHit {
        let x: Float
        let y: Float
        let dist: Float
        let dirX: Float
        let dirY: Float
    }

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

        // Physical ROI envelope for safe clamping (supports both [0, 1] and extended linear light)
        let boundsR = knownChannelBounds(roi.red, mask: mask)
        let boundsG = knownChannelBounds(roi.green, mask: mask)
        let boundsB = knownChannelBounds(roi.blue, mask: mask)

        // 1. Compute global clean-annulus orientation and smooth Biharmonic baseline fill.
        let globalStats = ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 14)
        let baseline = HarmonicInpainter.inpaint(
            roi: roi,
            mask: mask,
            maxIterations: 160,
            tolerance: 5e-6,
            useBiharmonicRefinement: true
        )

        // 2. Harmonically diffuse clean-annulus double-angle orientation (cos 2θ, sin 2θ) across mask.
        let field = computeHarmonicOrientationField(
            roi: roi,
            mask: mask,
            fallbackTheta: overrideTheta ?? globalStats.theta,
            fallbackCoherence: globalStats.coherence,
            overrideTheta: overrideTheta
        )

        var outR = baseline.red
        var outG = baseline.green
        var outB = baseline.blue

        let maxSearch = Float(min(max(width, height) * 3 / 2, 110))

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                guard mask[idx] else { continue }

                let theta = field.theta[idx]
                let coherence = field.coherence[idx]
                let tx = cosf(theta)
                let ty = sinf(theta)

                // Forward and backward RK2 streamline traces to clean footprints on both sides.
                let negHit = traceStreamlineRK2(
                    startX: Float(x),
                    startY: Float(y),
                    initDirX: -tx,
                    initDirY: -ty,
                    c2: field.c2,
                    s2: field.s2,
                    mask: mask,
                    width: width,
                    height: height,
                    maxDistance: maxSearch
                )
                let posHit = traceStreamlineRK2(
                    startX: Float(x),
                    startY: Float(y),
                    initDirX: tx,
                    initDirY: ty,
                    c2: field.c2,
                    s2: field.s2,
                    mask: mask,
                    width: width,
                    height: height,
                    maxDistance: maxSearch
                )

                guard let neg = negHit, let pos = posHit else {
                    continue
                }

                let totalSpan = neg.dist + pos.dist
                guard totalSpan > 0.25 else { continue }
                let u = neg.dist / totalSpan

                // Advance along the curved streamline into clean territory on both sides for cubic Hermite
                let step: Float = 1.5
                let (pm1x, pm1y) = stepAlongCleanStreamline(
                    fromX: neg.x, fromY: neg.y,
                    dirX: neg.dirX, dirY: neg.dirY,
                    distance: step,
                    c2: field.c2, s2: field.s2,
                    mask: mask, width: width, height: height
                )
                let (p2x, p2y) = stepAlongCleanStreamline(
                    fromX: pos.x, fromY: pos.y,
                    dirX: pos.dirX, dirY: pos.dirY,
                    distance: step,
                    c2: field.c2, s2: field.s2,
                    mask: mask, width: width, height: height
                )

                let hR = hermiteChannel(roi.red, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: neg.x, p0y: neg.y,
                                        p1x: pos.x, p1y: pos.y, p2x: p2x, p2y: p2y,
                                        minBound: boundsR.low, maxBound: boundsR.high)
                let hG = hermiteChannel(roi.green, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: neg.x, p0y: neg.y,
                                        p1x: pos.x, p1y: pos.y, p2x: p2x, p2y: p2y,
                                        minBound: boundsG.low, maxBound: boundsG.high)
                let hB = hermiteChannel(roi.blue, mask: mask, width: width, height: height, u: u, span: totalSpan, step: step,
                                        pm1x: pm1x, pm1y: pm1y, p0x: neg.x, p0y: neg.y,
                                        p1x: pos.x, p1y: pos.y, p2x: p2x, p2y: p2y,
                                        minBound: boundsB.low, maxBound: boundsB.high)

                // Streamline-curved high-frequency donor transfer for wider spans
                var hfR: Float = 0
                var hfG: Float = 0
                var hfB: Float = 0
                if totalSpan > 4.0 && coherence > 0.22 {
                    let windowEnvelope = sinf(.pi * u) * min(1.0, (totalSpan - 4.0) / 8.0) * coherence
                    let donorArc = min(neg.dist, pos.dist) + 2.0
                    let useNeg = neg.dist <= pos.dist
                    let anchor = useNeg ? neg : pos
                    let (donorX, donorY, donorTx, donorTy) = advanceCleanDonorRK2(
                        fromX: anchor.x,
                        fromY: anchor.y,
                        dirX: anchor.dirX,
                        dirY: anchor.dirY,
                        distance: donorArc,
                        c2: field.c2,
                        s2: field.s2,
                        mask: mask,
                        width: width,
                        height: height
                    )

                    if isCleanPoint(x: donorX, y: donorY, mask: mask, width: width, height: height) {
                        hfR = curvedDirectionalHighFreq(roi.red, x: donorX, y: donorY, tx: donorTx, ty: donorTy,
                                                        c2: field.c2, s2: field.s2, mask: mask, width: width, height: height) * windowEnvelope
                        hfG = curvedDirectionalHighFreq(roi.green, x: donorX, y: donorY, tx: donorTx, ty: donorTy,
                                                        c2: field.c2, s2: field.s2, mask: mask, width: width, height: height) * windowEnvelope
                        hfB = curvedDirectionalHighFreq(roi.blue, x: donorX, y: donorY, tx: donorTx, ty: donorTy,
                                                        c2: field.c2, s2: field.s2, mask: mask, width: width, height: height) * windowEnvelope
                    }
                }

                let dirR = min(max(hR + hfR, boundsR.low), boundsR.high)
                let dirG = min(max(hG + hfG, boundsG.low), boundsG.high)
                let dirB = min(max(hB + hfB, boundsB.low), boundsB.high)

                let spanReliability = expf(-max(0.0, totalSpan - 32.0) / 42.0)
                let alpha = min(max(0.30 + 0.70 * max(coherence, spanReliability * 0.85), 0.0), 1.0) * spanReliability
                outR[idx] = outR[idx] + alpha * (dirR - outR[idx])
                outG[idx] = outG[idx] + alpha * (dirG - outG[idx])
                outB[idx] = outB[idx] + alpha * (dirB - outB[idx])
            }
        }

        // 3. Gentle tangential anisotropic diffusion passes along the smooth curved tangent field.
        let passes = min(anisotropicSmoothingPasses, 2)
        if passes > 0 {
            for _ in 0..<passes {
                outR = tangentialSmoothPass(outR, mask: mask, thetaField: field.theta, coherenceField: field.coherence, width: width, height: height)
                outG = tangentialSmoothPass(outG, mask: mask, thetaField: field.theta, coherenceField: field.coherence, width: width, height: height)
                outB = tangentialSmoothPass(outB, mask: mask, thetaField: field.theta, coherenceField: field.coherence, width: width, height: height)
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

    // MARK: - Harmonic Double-Angle Orientation Diffusion

    private struct OrientationField {
        let theta: [Float]
        let coherence: [Float]
        let c2: [Float]
        let s2: [Float]
    }

    private static func computeHarmonicOrientationField(
        roi: PlanarFloatROI,
        mask: [Bool],
        fallbackTheta: Float,
        fallbackCoherence: Float,
        overrideTheta: Float?
    ) -> OrientationField {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        if let fixed = overrideTheta {
            let coh = max(fallbackCoherence, 0.85)
            return OrientationField(
                theta: [Float](repeating: fixed, count: count),
                coherence: [Float](repeating: coh, count: count),
                c2: [Float](repeating: cosf(2.0 * fixed) * coh, count: count),
                s2: [Float](repeating: sinf(2.0 * fixed) * coh, count: count)
            )
        }

        let luma = ROIOps.luminance(roi: roi)
        var rawC2 = [Float](repeating: 0, count: count)
        var rawS2 = [Float](repeating: 0, count: count)
        var validTensor = [Bool](repeating: false, count: count)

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

                // Isophote double-angle vector (cos 2θ, sin 2θ) scaled by gradient energy
                rawC2[idx] = -(gx * gx - gy * gy)
                rawS2[idx] = -(2.0 * gx * gy)
                validTensor[idx] = true
            }
        }

        // Smooth structure tensor strictly over valid clean annulus pixels before harmonic diffusion
        let invalidMask = validTensor.map { !$0 }
        let smoothC2 = ROIOps.normalizedGaussianBlur(rawC2, mask: invalidMask, width: w, height: h, sigma: 2.0)
        let smoothS2 = ROIOps.normalizedGaussianBlur(rawS2, mask: invalidMask, width: w, height: h, sigma: 2.0)

        let globalC2 = cosf(2.0 * fallbackTheta)
        let globalS2 = sinf(2.0 * fallbackTheta)

        // Prepare Dirichlet boundary values on !mask pixels (normalized double-angle vectors weighted by confidence)
        var c2 = [Float](repeating: globalC2 * fallbackCoherence, count: count)
        var s2 = [Float](repeating: globalS2 * fallbackCoherence, count: count)
        for i in 0..<count where !mask[i] {
            let lx = smoothC2[i]
            let ly = smoothS2[i]
            let mag = hypotf(lx, ly)
            if mag > 1e-7 {
                let blend = min(1.0, mag * 2500.0)
                let ux = lx / mag
                let uy = ly / mag
                c2[i] = blend * ux + (1.0 - blend) * globalC2 * fallbackCoherence
                s2[i] = blend * uy + (1.0 - blend) * globalS2 * fallbackCoherence
            }
        }

        // Harmonic Laplace diffusion (Red-Black SOR) of (cos 2θ, sin 2θ) across masked pixels
        var redCoords: [Int] = []
        var blackCoords: [Int] = []
        redCoords.reserveCapacity(count / 4)
        blackCoords.reserveCapacity(count / 4)
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                if mask[idx] {
                    if ((x + y) & 1) == 0 {
                        redCoords.append(idx)
                    } else {
                        blackCoords.append(idx)
                    }
                }
            }
        }

        if !redCoords.isEmpty || !blackCoords.isEmpty {
            diffuseHarmonicScalar(&c2, width: w, height: h, redCoords: redCoords, blackCoords: blackCoords, iterations: 100)
            diffuseHarmonicScalar(&s2, width: w, height: h, redCoords: redCoords, blackCoords: blackCoords, iterations: 100)
        }

        var outTheta = [Float](repeating: fallbackTheta, count: count)
        var outCoh = [Float](repeating: fallbackCoherence, count: count)
        for i in 0..<count {
            let mag = hypotf(c2[i], s2[i])
            if mag > 1e-6 {
                outTheta[i] = 0.5 * atan2f(s2[i], c2[i])
                outCoh[i] = max(fallbackCoherence * 0.5, min(1.0, mag))
            }
        }

        return OrientationField(theta: outTheta, coherence: outCoh, c2: c2, s2: s2)
    }

    private static func diffuseHarmonicScalar(
        _ field: inout [Float],
        width: Int,
        height: Int,
        redCoords: [Int],
        blackCoords: [Int],
        iterations: Int
    ) {
        let omega: Float = 1.75
        field.withUnsafeMutableBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }

            @inline(__always)
            func relax(_ idx: Int) -> Float {
                let y = idx / width
                let x = idx - y * width
                let xm = x > 0 ? x - 1 : 0
                let xp = x + 1 < width ? x + 1 : width - 1
                let ym = y > 0 ? y - 1 : 0
                let yp = y + 1 < height ? y + 1 : height - 1
                let target = 0.25 * (
                    ptr[y * width + xm] +
                    ptr[y * width + xp] +
                    ptr[ym * width + x] +
                    ptr[yp * width + x]
                )
                let oldVal = ptr[idx]
                let nextVal = oldVal + omega * (target - oldVal)
                ptr[idx] = nextVal
                return fabsf(nextVal - oldVal)
            }

            for iter in 0..<iterations {
                var maxDelta: Float = 0.0
                for idx in redCoords {
                    let d = relax(idx)
                    if d > maxDelta { maxDelta = d }
                }
                for idx in blackCoords {
                    let d = relax(idx)
                    if d > maxDelta { maxDelta = d }
                }
                if (iter & 7) == 7 && maxDelta < 1e-4 {
                    break
                }
            }
        }
    }

    // MARK: - RK2 Streamline Tracing

    @inline(__always)
    private static func sampleAlignedTangent(
        x: Float,
        y: Float,
        refDirX: Float,
        refDirY: Float,
        c2: [Float],
        s2: [Float],
        width: Int,
        height: Int
    ) -> (tx: Float, ty: Float) {
        let vC2 = ROIOps.sampleBilinear(c2, width: width, height: height, x: x, y: y)
        let vS2 = ROIOps.sampleBilinear(s2, width: width, height: height, x: x, y: y)
        let mag = hypotf(vC2, vS2)
        guard mag > 1e-6 else { return (refDirX, refDirY) }
        let angle = 0.5 * atan2f(vS2, vC2)
        var tx = cosf(angle)
        var ty = sinf(angle)
        if tx * refDirX + ty * refDirY < 0.0 {
            tx = -tx
            ty = -ty
        }
        return (tx, ty)
    }

    private static func traceStreamlineRK2(
        startX: Float,
        startY: Float,
        initDirX: Float,
        initDirY: Float,
        c2: [Float],
        s2: [Float],
        mask: [Bool],
        width: Int,
        height: Int,
        maxDistance: Float
    ) -> StreamlineHit? {
        let step: Float = 0.75
        var px = startX
        var py = startY
        var vx = initDirX
        var vy = initDirY
        var arc: Float = 0.0

        while arc < maxDistance {
            let (k1x, k1y) = sampleAlignedTangent(x: px, y: py, refDirX: vx, refDirY: vy, c2: c2, s2: s2, width: width, height: height)
            let mx = px + 0.5 * step * k1x
            let my = py + 0.5 * step * k1y
            guard mx >= 0, mx < Float(width), my >= 0, my < Float(height) else {
                return nil
            }
            let (k2x, k2y) = sampleAlignedTangent(x: mx, y: my, refDirX: k1x, refDirY: k1y, c2: c2, s2: s2, width: width, height: height)

            let nx = px + step * k2x
            let ny = py + step * k2y
            arc += step
            if nx < 0 || nx >= Float(width) || ny < 0 || ny >= Float(height) {
                return nil
            }
            if hasCleanBilinearFootprint(x: nx, y: ny, mask: mask, width: width, height: height) {
                return StreamlineHit(x: nx, y: ny, dist: arc, dirX: k2x, dirY: k2y)
            }
            px = nx
            py = ny
            vx = k2x
            vy = k2y
        }
        return nil
    }

    private static func stepAlongCleanStreamline(
        fromX: Float,
        fromY: Float,
        dirX: Float,
        dirY: Float,
        distance: Float,
        c2: [Float],
        s2: [Float],
        mask: [Bool],
        width: Int,
        height: Int
    ) -> (Float, Float) {
        let (k1x, k1y) = sampleAlignedTangent(x: fromX, y: fromY, refDirX: dirX, refDirY: dirY, c2: c2, s2: s2, width: width, height: height)
        let mx = fromX + 0.5 * distance * k1x
        let my = fromY + 0.5 * distance * k1y
        let (k2x, k2y) = sampleAlignedTangent(x: mx, y: my, refDirX: k1x, refDirY: k1y, c2: c2, s2: s2, width: width, height: height)
        let nx = fromX + distance * k2x
        let ny = fromY + distance * k2y
        if isCleanPoint(x: nx, y: ny, mask: mask, width: width, height: height) {
            return (nx, ny)
        }
        let fx = fromX + dirX * distance
        let fy = fromY + dirY * distance
        if isCleanPoint(x: fx, y: fy, mask: mask, width: width, height: height) {
            return (fx, fy)
        }
        return (fromX, fromY)
    }

    private static func advanceCleanDonorRK2(
        fromX: Float,
        fromY: Float,
        dirX: Float,
        dirY: Float,
        distance: Float,
        c2: [Float],
        s2: [Float],
        mask: [Bool],
        width: Int,
        height: Int
    ) -> (x: Float, y: Float, tx: Float, ty: Float) {
        let subStep: Float = 1.0
        var px = fromX
        var py = fromY
        var vx = dirX
        var vy = dirY
        var traveled: Float = 0.0

        while traveled < distance {
            let h = min(subStep, distance - traveled)
            let (k1x, k1y) = sampleAlignedTangent(x: px, y: py, refDirX: vx, refDirY: vy, c2: c2, s2: s2, width: width, height: height)
            let (k2x, k2y) = sampleAlignedTangent(x: px + 0.5 * h * k1x, y: py + 0.5 * h * k1y,
                                                  refDirX: k1x, refDirY: k1y, c2: c2, s2: s2, width: width, height: height)
            let nx = px + h * k2x
            let ny = py + h * k2y
            guard isCleanPoint(x: nx, y: ny, mask: mask, width: width, height: height) else {
                break
            }
            px = nx
            py = ny
            vx = k2x
            vy = k2y
            traveled += h
        }
        return (px, py, vx, vy)
    }

    // MARK: - Helpers & Cubic Hermite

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
        p2x: Float, p2y: Float,
        minBound: Float,
        maxBound: Float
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
        return min(max(val, minBound), maxBound)
    }

    @inline(__always)
    private static func curvedDirectionalHighFreq(
        _ channel: [Float],
        x: Float,
        y: Float,
        tx: Float,
        ty: Float,
        c2: [Float],
        s2: [Float],
        mask: [Bool],
        width: Int,
        height: Int
    ) -> Float {
        let center = ROIOps.sampleBilinear(channel, width: width, height: height, x: x, y: y)
        var sum: Float = center
        var weight: Float = 1.0

        for sign in [-1.0 as Float, 1.0] {
            var px = x
            var py = y
            var vx = tx * sign
            var vy = ty * sign
            for _ in 0..<2 {
                let (kx, ky) = sampleAlignedTangent(x: px, y: py, refDirX: vx, refDirY: vy, c2: c2, s2: s2, width: width, height: height)
                px += kx
                py += ky
                vx = kx
                vy = ky
                if isCleanPoint(x: px, y: py, mask: mask, width: width, height: height) {
                    sum += ROIOps.sampleBilinear(channel, width: width, height: height, x: px, y: py)
                    weight += 1.0
                } else {
                    break
                }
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
                let blend = 0.18 + 0.24 * coh
                dst[idx] = src[idx] + blend * (smoothed - src[idx])
            }
        }
        return dst
    }
}
