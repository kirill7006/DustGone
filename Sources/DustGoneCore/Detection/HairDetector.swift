import Accelerate
import Foundation

public struct HairDetectionResult: Sendable {
    public let width: Int
    public let height: Int
    public let brightHairMask: BitMask
    public let darkHairMask: BitMask
    /// Local-noise-normalized symmetry-gated multi-scale curvilinear ridgeness (>= 0).
    public let ridgeStrength: [Float]
    /// +1 for bright ridge, -1 for dark ridge, 0 for none.
    public let polarity: [Int8]
    /// Unit tangent vector X along the ridge.
    public let orientationX: [Float]
    /// Unit tangent vector Y along the ridge.
    public let orientationY: [Float]
    /// Winning Hessian scale sigma* at each pixel.
    public let estimatedScale: [Float]
}

/// Multi-scale Hessian Frangi/Steger curvilinear hair & lint detector with
/// Steger subpixel centerline gating, Bilateral Background Symmetry verification,
/// and tangent-guided hysteresis linking.
public enum HairDetector: Sendable {
    public static let standardScales: [Float] = [1.0, 2.0, 3.2]
    public static let extendedScales: [Float] = [1.0, 2.0, 3.2, 4.5]

    private struct ScaleEvalResult: Sendable {
        let sigma: Float
        let strength: [Float]
        let polarity: [Int8]
        let tx: [Float]
        let ty: [Float]
    }

    private final class ScaleSlot: @unchecked Sendable {
        var value: ScaleEvalResult?
    }

    public static func detect(
        luma: [Float],
        width: Int,
        height: Int,
        scales: [Float] = HairDetector.standardScales,
        sensitivity: Float = 0.65,
        localNoiseSigma: [Float]? = nil,
        highRecall: Bool = false
    ) -> HairDetectionResult {
        let count = width * height
        guard width >= 5, height >= 5, luma.count >= count else {
            return HairDetectionResult(
                width: max(0, width),
                height: max(0, height),
                brightHairMask: BitMask(width: max(0, width), height: max(0, height)),
                darkHairMask: BitMask(width: max(0, width), height: max(0, height)),
                ridgeStrength: [Float](repeating: 0, count: max(0, count)),
                polarity: [Int8](repeating: 0, count: max(0, count)),
                orientationX: [Float](repeating: 0, count: max(0, count)),
                orientationY: [Float](repeating: 0, count: max(0, count)),
                estimatedScale: [Float](repeating: 0, count: max(0, count))
            )
        }

        // Lightly denoised reference image for bilateral side sampling
        let refLuma = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 0.55)

        // Estimate local high-frequency noise floor (immune to ramps & broad waves) if not provided
        let noiseFloor: [Float]
        if let localNoiseSigma, localNoiseSigma.count >= count {
            noiseFloor = localNoiseSigma
        } else {
            noiseFloor = estimateHighFreqNoise(luma: luma, width: width, height: height)
        }

        var bestStrength = [Float](repeating: 0, count: count)
        var bestPolarity = [Int8](repeating: 0, count: count)
        var bestTx = [Float](repeating: 0, count: count)
        var bestTy = [Float](repeating: 0, count: count)
        var bestScale = [Float](repeating: 0, count: count)

        let betaSq2: Float = 2.0 * 0.55 * 0.55
        let minNoise: Float = highRecall ? 0.0038 : 0.004
        let maxSubpixelOffset: Float = highRecall ? 0.98 : 0.95
        let minSymRatio: Float = highRecall ? 0.34 : 0.36
        let minSideBalance: Float = highRecall ? 0.21 : 0.22
        let minPromAbs: Float = highRecall ? 0.0085 : 0.010
        let minPromSig: Float = highRecall ? 1.0 : 1.1
        let minRawAbs: Float = highRecall ? 0.0042 : 0.005
        let minRawSig: Float = highRecall ? 0.46 : 0.5

        @Sendable func evalSingleScale(_ sigma: Float) -> ScaleEvalResult {
            let smoothed = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: sigma)
            let s2 = sigma * sigma
            let d1 = max(2.2, (highRecall && sigma >= 3.0 ? 2.15 : 2.0) * sigma)
            let d2 = d1 + 1.5

            var sStrength = [Float](repeating: 0, count: count)
            var sPolarity = [Int8](repeating: 0, count: count)
            var sTx = [Float](repeating: 0, count: count)
            var sTy = [Float](repeating: 0, count: count)

            smoothed.withUnsafeBufferPointer { smPtr in
                refLuma.withUnsafeBufferPointer { refPtr in
                    luma.withUnsafeBufferPointer { rawPtr in
                        noiseFloor.withUnsafeBufferPointer { nfPtr in
                            sStrength.withUnsafeMutableBufferPointer { stPtr in
                                sPolarity.withUnsafeMutableBufferPointer { poPtr in
                                    sTx.withUnsafeMutableBufferPointer { txPtr in
                                        sTy.withUnsafeMutableBufferPointer { tyPtr in
                                            guard let sm = smPtr.baseAddress,
                                                  let rf = refPtr.baseAddress,
                                                  let raw = rawPtr.baseAddress,
                                                  let nf = nfPtr.baseAddress,
                                                  let outStr = stPtr.baseAddress,
                                                  let outPol = poPtr.baseAddress,
                                                  let outTx = txPtr.baseAddress,
                                                  let outTy = tyPtr.baseAddress else { return }

                                            for y in 1..<(height - 1) {
                                                let rowM = (y - 1) * width
                                                let row = y * width
                                                let rowP = (y + 1) * width

                                                for x in 1..<(width - 1) {
                                                    let idx = row + x
                                                    let c = sm[idx]
                                                    let lx1 = 0.5 * (sm[row + x + 1] - sm[row + x - 1])
                                                    let ly1 = 0.5 * (sm[rowP + x] - sm[rowM + x])
                                                    let lxx = s2 * (sm[row + x - 1] - 2.0 * c + sm[row + x + 1])
                                                    let lyy = s2 * (sm[rowM + x] - 2.0 * c + sm[rowP + x])
                                                    let lxy = s2 * 0.25 * (
                                                        sm[rowP + x + 1] - sm[rowP + x - 1]
                                                        - sm[rowM + x + 1] + sm[rowM + x - 1]
                                                    )
                                                    guard abs(lxx) + abs(lyy) + 2.0 * abs(lxy) > 2e-5 else { continue }

                                                    let trace = lxx + lyy
                                                    let diff = lxx - lyy
                                                    let disc = sqrt(diff * diff + 4.0 * lxy * lxy)
                                                    let eigA = 0.5 * (trace + disc)
                                                    let eigB = 0.5 * (trace - disc)

                                                    let lambda1: Float
                                                    let lambda2: Float
                                                    if abs(eigA) <= abs(eigB) {
                                                        lambda1 = eigA
                                                        lambda2 = eigB
                                                    } else {
                                                        lambda1 = eigB
                                                        lambda2 = eigA
                                                    }

                                                    let absL2 = abs(lambda2)
                                                    guard absL2 > 1e-5 else { continue }

                                                    // Frangi blobness suppression R_B = |lambda1| / |lambda2|
                                                    let rb = abs(lambda1) / absL2
                                                    let anisotropy = exp(-(rb * rb) / betaSq2)
                                                    guard anisotropy > 0.16 else { continue }

                                                    // Principal normal n for eigenvalue lambda2
                                                    let v1x = lxy
                                                    let v1y = lambda2 - lxx
                                                    let v2x = lambda2 - lyy
                                                    let v2y = lxy
                                                    let n1Sq = v1x * v1x + v1y * v1y
                                                    let n2Sq = v2x * v2x + v2y * v2y
                                                    let nx: Float
                                                    let ny: Float
                                                    if n1Sq >= n2Sq && n1Sq > 1e-14 {
                                                        let inv = 1.0 / sqrt(n1Sq)
                                                        nx = v1x * inv
                                                        ny = v1y * inv
                                                    } else if n2Sq > 1e-14 {
                                                        let inv = 1.0 / sqrt(n2Sq)
                                                        nx = v2x * inv
                                                        ny = v2y * inv
                                                    } else {
                                                        nx = 1.0
                                                        ny = 0.0
                                                    }

                                                    // Steger subpixel ridge-centerline gate
                                                    let gradN = lx1 * nx + ly1 * ny
                                                    let unscaledL2 = absL2 / s2
                                                    let subpixelOffset = abs(gradN) / max(unscaledL2, 1e-6)
                                                    guard subpixelOffset <= maxSubpixelOffset else { continue }

                                                    // Bilateral Background Symmetry Check along principal normal n:
                                                    // Verify both raw luma and lightly smoothed luma stand out on BOTH sides.
                                                    let fx = Float(x)
                                                    let fy = Float(y)
                                                    let lCenter = rf[idx]
                                                    let lRaw = raw[idx]
                                                    let lPlus = 0.5 * (
                                                        sampleBilinear(rf, width: width, height: height, x: fx + d1 * nx, y: fy + d1 * ny)
                                                        + sampleBilinear(rf, width: width, height: height, x: fx + d2 * nx, y: fy + d2 * ny)
                                                    )
                                                    let lMinus = 0.5 * (
                                                        sampleBilinear(rf, width: width, height: height, x: fx - d1 * nx, y: fy - d1 * ny)
                                                        + sampleBilinear(rf, width: width, height: height, x: fx - d2 * nx, y: fy - d2 * ny)
                                                    )

                                                    let isBright = lambda2 < 0
                                                    let promPlus = isBright ? (lCenter - lPlus) : (lPlus - lCenter)
                                                    let promMinus = isBright ? (lCenter - lMinus) : (lMinus - lCenter)
                                                    let rawPromPlus = isBright ? (lRaw - lPlus) : (lPlus - lRaw)
                                                    let rawPromMinus = isBright ? (lRaw - lMinus) : (lMinus - lRaw)

                                                    let minProm = min(promPlus, promMinus)
                                                    let maxProm = max(promPlus, promMinus)
                                                    let minRawProm = min(rawPromPlus, rawPromMinus)
                                                    let sigmaLoc = max(nf[idx], minNoise)
                                                    guard minProm > max(minPromAbs, minPromSig * sigmaLoc),
                                                          minRawProm > max(minRawAbs, minRawSig * sigmaLoc),
                                                          maxProm > 1e-5 else { continue }

                                                    let sideDiff = abs(lPlus - lMinus)
                                                    let symRatio = minProm / maxProm
                                                    guard symRatio >= minSymRatio else { continue }

                                                    let totalProm = promPlus + promMinus
                                                    let sideBalance = max(0.0, 1.0 - sideDiff / max(1.10 * totalProm, 1e-5))
                                                    guard sideBalance >= minSideBalance else { continue }

                                                    let bilateralWeight = pow(symRatio, 0.70) * sideBalance
                                                    let rawRidge = absL2 * anisotropy * bilateralWeight
                                                    outStr[idx] = rawRidge / sigmaLoc
                                                    outPol[idx] = isBright ? 1 : -1
                                                    outTx[idx] = -ny
                                                    outTy[idx] = nx
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            return ScaleEvalResult(sigma: sigma, strength: sStrength, polarity: sPolarity, tx: sTx, ty: sTy)
        }

        let scaleResults: [ScaleEvalResult]
        if scales.count > 1 && count >= 65_536 {
            let slots = (0..<scales.count).map { _ in ScaleSlot() }
            DispatchQueue.concurrentPerform(iterations: scales.count) { sIdx in
                slots[sIdx].value = evalSingleScale(scales[sIdx])
            }
            scaleResults = slots.compactMap(\.value)
        } else {
            scaleResults = scales.map { evalSingleScale($0) }
        }

        // Reduce in ascending scale order preserving exact strict '>' tie-breaking.
        for res in scaleResults {
            let sig = res.sigma
            res.strength.withUnsafeBufferPointer { stPtr in
                res.polarity.withUnsafeBufferPointer { poPtr in
                    res.tx.withUnsafeBufferPointer { txPtr in
                        res.ty.withUnsafeBufferPointer { tyPtr in
                            guard let st = stPtr.baseAddress,
                                  let po = poPtr.baseAddress,
                                  let tx = txPtr.baseAddress,
                                  let ty = tyPtr.baseAddress else { return }
                            for idx in 0..<count {
                                let normStrength = st[idx]
                                if normStrength > bestStrength[idx] {
                                    bestStrength[idx] = normStrength
                                    bestPolarity[idx] = po[idx]
                                    bestTx[idx] = tx[idx]
                                    bestTy[idx] = ty[idx]
                                    bestScale[idx] = sig
                                }
                            }
                        }
                    }
                }
            }
        }

        // Tangent-guided hysteresis linking
        let clampedSens = min(max(sensitivity, 0.0), 1.0)
        let tHigh: Float = highRecall ? (3.25 - 1.6 * clampedSens) : (3.5 - 1.7 * clampedSens)
        let tLow: Float = 0.42 * tHigh

        var brightMask = hysteresisLink(
            width: width,
            height: height,
            strength: bestStrength,
            polarity: bestPolarity,
            targetPolarity: 1,
            tx: bestTx,
            ty: bestTy,
            tHigh: tHigh,
            tLow: tLow,
            minComponentPixels: 5
        )
        var darkMask = hysteresisLink(
            width: width,
            height: height,
            strength: bestStrength,
            polarity: bestPolarity,
            targetPolarity: -1,
            tx: bestTx,
            ty: bestTy,
            tHigh: tHigh,
            tLow: tLow,
            minComponentPixels: 5
        )

        // Contrast-consistent cross-section expansion along normal for thick (2.5-5 px) hairs
        expandHairWidth(
            mask: &brightMask,
            ridgeStrength: &bestStrength,
            orientationX: &bestTx,
            orientationY: &bestTy,
            luma: refLuma,
            estimatedScale: bestScale,
            isBright: true,
            width: width,
            height: height,
            noiseFloor: noiseFloor
        )
        expandHairWidth(
            mask: &darkMask,
            ridgeStrength: &bestStrength,
            orientationX: &bestTx,
            orientationY: &bestTy,
            luma: refLuma,
            estimatedScale: bestScale,
            isBright: false,
            width: width,
            height: height,
            noiseFloor: noiseFloor
        )

        return HairDetectionResult(
            width: width,
            height: height,
            brightHairMask: brightMask,
            darkHairMask: darkMask,
            ridgeStrength: bestStrength,
            polarity: bestPolarity,
            orientationX: bestTx,
            orientationY: bestTy,
            estimatedScale: bestScale
        )
    }

    /// Estimates local random-grain noise from high-pass residual `|L - G_1.0(L)|`
    /// so smooth shading ramps do not inflate the noise floor.
    public static func estimateHighFreqNoise(luma: [Float], width: Int, height: Int) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let smooth = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 1.0)
        var absDiff = [Float](repeating: 0, count: count)
        luma.withUnsafeBufferPointer { lPtr in
            smooth.withUnsafeBufferPointer { sPtr in
                absDiff.withUnsafeMutableBufferPointer { dPtr in
                    vDSP_vsub(sPtr.baseAddress!, 1, lPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                    vDSP_vabs(dPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                }
            }
        }
        var hf = MorphologyEngine.boxFilter(absDiff, width: width, height: height, radius: 14)
        var scale: Float = 1.45
        hf.withUnsafeMutableBufferPointer { hPtr in
            vDSP_vsmul(hPtr.baseAddress!, 1, &scale, hPtr.baseAddress!, 1, vDSP_Length(count))
        }
        return hf
    }

    private static func expandHairWidth(
        mask: inout BitMask,
        ridgeStrength: inout [Float],
        orientationX: inout [Float],
        orientationY: inout [Float],
        luma: [Float],
        estimatedScale: [Float],
        isBright: Bool,
        width: Int,
        height: Int,
        noiseFloor: [Float]
    ) {
        let seeds = mask
        let neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for y in 2..<(height - 2) {
            let row = y * width
            for x in 2..<(width - 2) where seeds[x, y] {
                let idx = row + x
                let sigma = estimatedScale[idx]
                guard sigma >= 1.5 else { continue }
                let centerL = luma[idx]
                let nFloor = max(noiseFloor[idx], 0.004)
                for (dx, dy) in neighbors {
                    let nx = x + dx
                    let ny = y + dy
                    guard !mask[nx, ny] else { continue }
                    let nIdx = ny * width + nx
                    let nL = luma[nIdx]
                    // Only absorb immediate shoulder pixel if it shares at least half the peak's contrast
                    let diffFromCenter = abs(nL - centerL)
                    let outerX = min(max(nx + dx * 2, 0), width - 1)
                    let outerY = min(max(ny + dy * 2, 0), height - 1)
                    let outerL = luma[outerY * width + outerX]
                    let promCenter = isBright ? (centerL - outerL) : (outerL - centerL)
                    let promNeighbor = isBright ? (nL - outerL) : (outerL - nL)
                    if promCenter > max(0.015, 2.0 * nFloor)
                        && promNeighbor >= 0.45 * promCenter
                        && diffFromCenter <= 0.55 * promCenter
                    {
                        mask.set(nx, ny, true)
                        orientationX[nIdx] = orientationX[idx]
                        orientationY[nIdx] = orientationY[idx]
                        let propagated = ridgeStrength[idx] * 0.85
                        if propagated > ridgeStrength[nIdx] {
                            ridgeStrength[nIdx] = propagated
                        }
                    }
                }
            }
        }
    }

    @inline(__always)
    private static func sampleBilinear(
        _ ptr: UnsafePointer<Float>,
        width: Int,
        height: Int,
        x: Float,
        y: Float
    ) -> Float {
        let cx = min(max(x, 0), Float(width - 1))
        let cy = min(max(y, 0), Float(height - 1))
        let x0 = Int(floor(cx))
        let y0 = Int(floor(cy))
        let x1 = min(x0 + 1, width - 1)
        let y1 = min(y0 + 1, height - 1)
        let wx = cx - Float(x0)
        let wy = cy - Float(y0)
        let r0 = y0 * width
        let r1 = y1 * width
        let v00 = ptr[r0 + x0]
        let v10 = ptr[r0 + x1]
        let v01 = ptr[r1 + x0]
        let v11 = ptr[r1 + x1]
        return (v00 + wx * (v10 - v00)) * (1.0 - wy) + (v01 + wx * (v11 - v01)) * wy
    }

    private static func hysteresisLink(
        width: Int,
        height: Int,
        strength: [Float],
        polarity: [Int8],
        targetPolarity: Int8,
        tx: [Float],
        ty: [Float],
        tHigh: Float,
        tLow: Float,
        minComponentPixels: Int
    ) -> BitMask {
        let count = width * height
        var visited = [UInt8](repeating: 0, count: count)
        var mask = BitMask(width: width, height: height)
        var queue = [Int]()
        var component = [Int]()

        let neighborOffsets: [(dx: Int, dy: Int, ux: Float, uy: Float)] = [
            (-1, -1, -0.70710677, -0.70710677),
            ( 0, -1,  0.0,        -1.0),
            ( 1, -1,  0.70710677, -0.70710677),
            (-1,  0, -1.0,         0.0),
            ( 1,  0,  1.0,         0.0),
            (-1,  1, -0.70710677,  0.70710677),
            ( 0,  1,  0.0,         1.0),
            ( 1,  1,  0.70710677,  0.70710677),
        ]

        for idx in 0..<count {
            guard visited[idx] == 0,
                  polarity[idx] == targetPolarity,
                  strength[idx] >= tHigh else { continue }

            visited[idx] = 1
            queue.removeAll(keepingCapacity: true)
            component.removeAll(keepingCapacity: true)
            queue.append(idx)
            var head = 0

            while head < queue.count {
                let cur = queue[head]
                head += 1
                component.append(cur)

                let cx = cur % width
                let cy = cur / width
                let ctx = tx[cur]
                let cty = ty[cur]

                for nb in neighborOffsets {
                    let nx = cx + nb.dx
                    let ny = cy + nb.dy
                    guard nx >= 0, nx < width, ny >= 0, ny < height else { continue }
                    let nIdx = ny * width + nx
                    guard visited[nIdx] == 0,
                          polarity[nIdx] == targetPolarity,
                          strength[nIdx] >= tLow else { continue }

                    if strength[nIdx] >= tHigh {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                        continue
                    }

                    let tangentDot = abs(ctx * tx[nIdx] + cty * ty[nIdx])
                    let stepDot = abs(ctx * nb.ux + cty * nb.uy)
                    if tangentDot >= 0.62 && stepDot >= 0.42 {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                    }
                }

                // Bridge up to 2-4 pixels along tangent over faint gaps or intersections
                for stepDist: Float in [2.0, 3.0, 4.0] {
                    for sign: Float in [-1.0, 1.0] {
                        let bx = cx + Int((sign * stepDist * ctx).rounded())
                        let by = cy + Int((sign * stepDist * cty).rounded())
                        guard bx >= 0, bx < width, by >= 0, by < height else { continue }
                        let bIdx = by * width + bx
                        guard visited[bIdx] == 0,
                              polarity[bIdx] == targetPolarity,
                              strength[bIdx] >= tLow else { continue }
                        let tangentDot = abs(ctx * tx[bIdx] + cty * ty[bIdx])
                        if tangentDot >= 0.70 {
                            visited[bIdx] = 1
                            queue.append(bIdx)
                        }
                    }
                }
            }

            if component.count >= minComponentPixels {
                var minX = width, maxX = -1, minY = height, maxY = -1
                for p in component {
                    let px = p % width
                    let py = p / width
                    if px < minX { minX = px }
                    if px > maxX { maxX = px }
                    if py < minY { minY = py }
                    if py > maxY { maxY = py }
                }
                if (maxX - minX + 1) >= 8 || (maxY - minY + 1) >= 8 {
                    for p in component {
                        let px = p % width
                        let py = p / width
                        mask.set(px, py, true)
                    }
                }
            }
        }

        return mask
    }
}
