import Accelerate
import Foundation

/// Frequency Selective Reconstruction (Seiler & Kaup, IEEE TIP 2015) executed via
/// Apple Accelerate 2D FFT (`vDSP_fft2d_zop`) in 16-bit scene-linear Float32 space.
///
/// Excels at periodic structures (FDM layer ridges, brushed metal, woven textiles)
/// and crisp near-boundary transitions while keeping non-masked pixels untouched.
public enum FrequencySelectiveInpainter {

    private final class FFTSetupBox: @unchecked Sendable {
        static let shared = FFTSetupBox()
        let setup5: FFTSetup
        let setup6: FFTSetup

        private init() {
            guard let s5 = vDSP_create_fftsetup(5, FFTRadix(kFFTRadix2)),
                  let s6 = vDSP_create_fftsetup(6, FFTRadix(kFFTRadix2)) else {
                fatalError("Unable to initialize vDSP 2D FFT setup for FrequencySelectiveInpainter")
            }
            self.setup5 = s5
            self.setup6 = s6
        }

        deinit {
            vDSP_destroy_fftsetup(setup5)
            vDSP_destroy_fftsetup(setup6)
        }

        func setup(log2N: vDSP_Length) -> FFTSetup {
            switch log2N {
            case 5: return setup5
            case 6: return setup6
            default:
                return setup6
            }
        }
    }

    /// Reconstructs masked pixels in `roi` using Frequency Selective Reconstruction.
    /// Pixels outside `mask` are never modified.
    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil,
        orthogonalityCorrection: Float = 0.68,
        maxIterations: Int? = nil
    ) -> PlanarFloatROI {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h
        guard count > 0, mask.count == count else { return roi }

        var minX = w, maxX = -1, minY = h, maxY = -1
        var maskCount = 0
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where mask[row + x] {
                maskCount += 1
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }
        guard maskCount > 0, maxX >= minX, maxY >= minY else { return roi }

        let bboxW = maxX - minX + 1
        let bboxH = maxY - minY + 1
        let maxDim = max(bboxW, bboxH)

        var outR = roi.red
        var outG = roi.green
        var outB = roi.blue

        if maxDim <= 18 {
            reconstructSingleBlock(
                r: &outR, g: &outG, b: &outB,
                roiW: w, roiH: h,
                mask: mask,
                edgeShield: edgeShield,
                textShield: textShield,
                centerX: (minX + maxX) / 2,
                centerY: (minY + maxY) / 2,
                log2N: 5,
                orthogonalityCorrection: orthogonalityCorrection,
                maxIterations: maxIterations ?? 64
            )
        } else if maxDim <= 46 && w >= 40 && h >= 40 {
            reconstructSingleBlock(
                r: &outR, g: &outG, b: &outB,
                roiW: w, roiH: h,
                mask: mask,
                edgeShield: edgeShield,
                textShield: textShield,
                centerX: (minX + maxX) / 2,
                centerY: (minY + maxY) / 2,
                log2N: 6,
                orthogonalityCorrection: orthogonalityCorrection,
                maxIterations: maxIterations ?? 88
            )
        } else {
            reconstructTiled(
                r: &outR, g: &outG, b: &outB,
                roiW: w, roiH: h,
                mask: mask,
                edgeShield: edgeShield,
                textShield: textShield,
                bbox: PixelRect(x: minX, y: minY, width: bboxW, height: bboxH),
                orthogonalityCorrection: orthogonalityCorrection,
                maxIterations: maxIterations ?? 44
            )
        }

        return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
    }

    // MARK: - Single Centered Power-of-2 Block

    private static func reconstructSingleBlock(
        r: inout [Float],
        g: inout [Float],
        b: inout [Float],
        roiW: Int,
        roiH: Int,
        mask: [Bool],
        edgeShield: [Float]?,
        textShield: [Float]?,
        centerX: Int,
        centerY: Int,
        log2N: vDSP_Length,
        orthogonalityCorrection: Float,
        maxIterations: Int
    ) {
        let N = 1 << Int(log2N)
        let originX = centerX - N / 2
        let originY = centerY - N / 2

        let (weights, knownConfidence) = buildBlockWeights(
            r: r, g: g, b: b,
            roiW: roiW,
            roiH: roiH,
            originX: originX,
            originY: originY,
            blockSize: N,
            mask: mask,
            progressiveKnown: nil,
            edgeShield: edgeShield,
            textShield: textShield
        )

        var sumW: Float = 0
        vDSP_sve(weights, 1, &sumW, vDSP_Length(N * N))
        guard sumW > 1e-4 else { return }

        let modelChannels = solveBlockRGB(
            r: r, g: g, b: b,
            roiW: roiW, roiH: roiH,
            originX: originX, originY: originY,
            blockSize: N, log2N: log2N,
            weights: weights,
            knownConfidence: knownConfidence,
            orthogonalityCorrection: orthogonalityCorrection,
            maxIterations: maxIterations
        )

        for by in 0..<N {
            let gy = originY + by
            guard gy >= 0, gy < roiH else { continue }
            for bx in 0..<N {
                let gx = originX + bx
                guard gx >= 0, gx < roiW else { continue }
                let gIdx = gy * roiW + gx
                guard mask[gIdx] else { continue }
                let bIdx = by * N + bx
                r[gIdx] = modelChannels.r[bIdx]
                g[gIdx] = modelChannels.g[bIdx]
                b[gIdx] = modelChannels.b[bIdx]
            }
        }
    }

    // MARK: - Overlapping Progressive Tiled Reconstruction (Large / Curved Hair Defects)

    private static func reconstructTiled(
        r: inout [Float],
        g: inout [Float],
        b: inout [Float],
        roiW: Int,
        roiH: Int,
        mask: [Bool],
        edgeShield: [Float]?,
        textShield: [Float]?,
        bbox: PixelRect,
        orthogonalityCorrection: Float,
        maxIterations: Int
    ) {
        let N = 32
        let log2N: vDSP_Length = 5
        let strideStep = 14

        var remaining = mask
        var accumR = [Float](repeating: 0, count: roiW * roiH)
        var accumG = [Float](repeating: 0, count: roiW * roiH)
        var accumB = [Float](repeating: 0, count: roiW * roiH)
        var accumW = [Float](repeating: 0, count: roiW * roiH)

        // Generate candidate overlapping tile centers over defect bounding box
        var centers: [(cx: Int, cy: Int)] = []
        var cy = bbox.y + strideStep / 2
        while cy < bbox.maxY + strideStep {
            var cx = bbox.x + strideStep / 2
            while cx < bbox.maxX + strideStep {
                let cxc = min(max(0, cx), max(0, roiW - 1))
                let cyc = min(max(0, cy), max(0, roiH - 1))
                // Include only if tile's central 20x20 contains at least one masked pixel
                var hasMask = false
                for dy in -10...10 where !hasMask {
                    let y = cyc + dy
                    guard y >= 0, y < roiH else { continue }
                    for dx in -10...10 {
                        let x = cxc + dx
                        if x >= 0, x < roiW, mask[y * roiW + x] {
                            hasMask = true
                            break
                        }
                    }
                }
                if hasMask {
                    centers.append((cxc, cyc))
                }
                cx += strideStep
            }
            cy += strideStep
        }

        if centers.isEmpty {
            centers.append((bbox.x + bbox.width / 2, bbox.y + bbox.height / 2))
        }

        // Iterative greedy tile ordering by known support ratio (progressive confidence fill)
        var processed = [Bool](repeating: false, count: centers.count)
        let half = N / 2
        var cosineWin = [Float](repeating: 0, count: N * N)
        for by in 0..<N {
            let wy = 0.5 - 0.5 * cosf(2.0 * .pi * Float(by + 1) / Float(N + 1))
            for bx in 0..<N {
                let wx = 0.5 - 0.5 * cosf(2.0 * .pi * Float(bx + 1) / Float(N + 1))
                cosineWin[by * N + bx] = max(0.02, wx * wy)
            }
        }

        for _ in 0..<centers.count {
            var bestTile = -1
            var bestScore: Float = -1
            for (tIdx, c) in centers.enumerated() where !processed[tIdx] {
                let ox = c.cx - half
                let oy = c.cy - half
                var known = 0
                var needed = 0
                for by in 0..<N {
                    let gy = oy + by
                    guard gy >= 0, gy < roiH else { continue }
                    for bx in 0..<N {
                        let gx = ox + bx
                        guard gx >= 0, gx < roiW else { continue }
                        let idx = gy * roiW + gx
                        if remaining[idx] { needed += 1 }
                        else { known += 1 }
                    }
                }
                let score = needed > 0 ? Float(known) / Float(max(1, known + needed)) : Float(known) * 0.001
                if score > bestScore {
                    bestScore = score
                    bestTile = tIdx
                }
            }
            guard bestTile >= 0 else { break }
            processed[bestTile] = true

            let c = centers[bestTile]
            let ox = c.cx - half
            let oy = c.cy - half
            let (weights, knownConfidence) = buildBlockWeights(
                r: r, g: g, b: b,
                roiW: roiW, roiH: roiH,
                originX: ox, originY: oy,
                blockSize: N,
                mask: remaining,
                progressiveKnown: mask,
                edgeShield: edgeShield,
                textShield: textShield
            )
            var sumW: Float = 0
            vDSP_sve(weights, 1, &sumW, vDSP_Length(N * N))
            guard sumW > 1e-4 else { continue }

            let model = solveBlockRGB(
                r: r, g: g, b: b,
                roiW: roiW, roiH: roiH,
                originX: ox, originY: oy,
                blockSize: N, log2N: log2N,
                weights: weights,
                knownConfidence: knownConfidence,
                orthogonalityCorrection: orthogonalityCorrection,
                maxIterations: maxIterations
            )

            for by in 0..<N {
                let gy = oy + by
                guard gy >= 0, gy < roiH else { continue }
                for bx in 0..<N {
                    let gx = ox + bx
                    guard gx >= 0, gx < roiW else { continue }
                    let gIdx = gy * roiW + gx
                    guard mask[gIdx] else { continue }
                    let bIdx = by * N + bx
                    let wBlend = cosineWin[bIdx]
                    accumR[gIdx] += model.r[bIdx] * wBlend
                    accumG[gIdx] += model.g[bIdx] * wBlend
                    accumB[gIdx] += model.b[bIdx] * wBlend
                    accumW[gIdx] += wBlend
                    if wBlend > 0.15 && remaining[gIdx] {
                        r[gIdx] = model.r[bIdx]
                        g[gIdx] = model.g[bIdx]
                        b[gIdx] = model.b[bIdx]
                        remaining[gIdx] = false
                    }
                }
            }
        }

        for i in 0..<(roiW * roiH) where mask[i] && accumW[i] > 1e-6 {
            let inv = 1.0 / accumW[i]
            r[i] = min(max(accumR[i] * inv, 0.0), 1.0)
            g[i] = min(max(accumG[i] * inv, 0.0), 1.0)
            b[i] = min(max(accumB[i] * inv, 0.0), 1.0)
        }
    }

    // MARK: - Spatial Weights & Core Seiler-Kaup Solver

    private static func buildBlockWeights(
        r: [Float],
        g: [Float],
        b: [Float],
        roiW: Int,
        roiH: Int,
        originX: Int,
        originY: Int,
        blockSize N: Int,
        mask: [Bool],
        progressiveKnown: [Bool]?,
        edgeShield: [Float]?,
        textShield: [Float]?
    ) -> (weights: [Float], hasKnown: [Bool]) {
        let total = N * N
        var weights = [Float](repeating: 0, count: total)
        var hasKnown = [Bool](repeating: false, count: total)
        let center = Float(N - 1) * 0.5
        let invTwoSigmaSq: Float = 1.0 / (2.0 * powf(0.36 * Float(N), 2.0))

        // Lightweight BFS/SPFA edge-barrier distance from known pixels adjacent to mask
        // so high-contrast studio edges stop across-border bleeding or Gibbs ringing.
        var barrierCost = [Float](repeating: 1e6, count: total)
        var queue: [Int] = []
        queue.reserveCapacity(total / 2)

        for by in 0..<N {
            let gy = originY + by
            guard gy >= 0, gy < roiH else { continue }
            for bx in 0..<N {
                let gx = originX + bx
                guard gx >= 0, gx < roiW else { continue }
                let gIdx = gy * roiW + gx
                let bIdx = by * N + bx
                guard !mask[gIdx] else { continue }
                hasKnown[bIdx] = true

                var touchesMask = false
                if gx > 0 && mask[gIdx - 1] { touchesMask = true }
                else if gx + 1 < roiW && mask[gIdx + 1] { touchesMask = true }
                else if gy > 0 && mask[gIdx - roiW] { touchesMask = true }
                else if gy + 1 < roiH && mask[gIdx + roiW] { touchesMask = true }
                if touchesMask {
                    // If the touching pixel itself sits on an antialiased studio border / steep jump vs known neighbors,
                    // start it with a barrier penalty instead of anchoring to the mixed edge pixel.
                    var localJump: Float = 0.0
                    let nbrs: [(Int, Int)] = [(bx - 1, by), (bx + 1, by), (bx, by - 1), (bx, by + 1)]
                    for (nbx, nby) in nbrs {
                        let ngx = originX + nbx
                        let ngy = originY + nby
                        guard ngx >= 0, ngx < roiW, ngy >= 0, ngy < roiH else { continue }
                        let ngIdx = ngy * roiW + ngx
                        guard !mask[ngIdx] else { continue }
                        let j = max(abs(r[ngIdx] - r[gIdx]), max(abs(g[ngIdx] - g[gIdx]), abs(b[ngIdx] - b[gIdx])))
                        if j > localJump { localJump = j }
                    }
                    let shieldPenalty: Float = {
                        let eVal = edgeShield?[gIdx] ?? 0
                        let tVal = textShield?[gIdx] ?? 0
                        let s = max(eVal, tVal)
                        return s > 0.35 ? (s - 0.35) * 1.5 : 0.0
                    }()
                    let jumpPenalty = localJump > 0.10 ? (localJump - 0.10) * 2.5 : 0.0
                    barrierCost[bIdx] = shieldPenalty + jumpPenalty
                    queue.append(bIdx)
                }
            }
        }

        if !queue.isEmpty {
            var qHead = 0
            while qHead < queue.count {
                let curB = queue[qHead]
                qHead += 1
                let bx = curB % N
                let by = curB / N
                let gx = originX + bx
                let gy = originY + by
                let curG = gy * roiW + gx
                let curCost = barrierCost[curB]
                if curCost >= 1.5 { continue }

                let neighbors: [(Int, Int)] = [(bx - 1, by), (bx + 1, by), (bx, by - 1), (bx, by + 1)]
                for (nbx, nby) in neighbors {
                    guard nbx >= 0, nbx < N, nby >= 0, nby < N else { continue }
                    let nbIdx = nby * N + nbx
                    guard hasKnown[nbIdx] else { continue }
                    let ngx = originX + nbx
                    let ngy = originY + nby
                    let ngIdx = ngy * roiW + ngx

                    var stepCost: Float = 0.0
                    let dr = abs(r[ngIdx] - r[curG])
                    let dg = abs(g[ngIdx] - g[curG])
                    let db = abs(b[ngIdx] - b[curG])
                    let rgbJump = max(dr, max(dg, db))
                    if rgbJump > 0.08 {
                        stepCost += (rgbJump - 0.08) * 3.0
                    }
                    if let e = edgeShield, e[ngIdx] > 0.35 {
                        stepCost += (e[ngIdx] - 0.35) * 1.5
                    }
                    if let t = textShield, t[ngIdx] > 0.35 {
                        stepCost += (t[ngIdx] - 0.35) * 1.5
                    }
                    let nextCost = curCost + stepCost
                    if nextCost + 1e-4 < barrierCost[nbIdx] {
                        barrierCost[nbIdx] = nextCost
                        queue.append(nbIdx)
                    }
                }
            }
        } else {
            for i in 0..<total where hasKnown[i] { barrierCost[i] = 0.0 }
        }

        for by in 0..<N {
            let gy = originY + by
            guard gy >= 0, gy < roiH else { continue }
            for bx in 0..<N {
                let gx = originX + bx
                guard gx >= 0, gx < roiW else { continue }
                let gIdx = gy * roiW + gx
                let bIdx = by * N + bx
                guard hasKnown[bIdx] else { continue }

                let dx = Float(bx) - center
                let dy = Float(by) - center
                var w = expf(-(dx * dx + dy * dy) * invTwoSigmaSq)
                if barrierCost[bIdx] > 0 {
                    w *= expf(-barrierCost[bIdx] * 8.0)
                }

                var touchesMask = false
                if gx > 0 && mask[gIdx - 1] { touchesMask = true }
                else if gx + 1 < roiW && mask[gIdx + 1] { touchesMask = true }
                else if gy > 0 && mask[gIdx - roiW] { touchesMask = true }
                else if gy + 1 < roiH && mask[gIdx + roiW] { touchesMask = true }
                if touchesMask { w *= 1.35 }

                if let origMask = progressiveKnown, origMask[gIdx] {
                    w *= 0.45
                }
                if let e = edgeShield, e[gIdx] > 0.35 {
                    w *= max(0.05, 1.0 - (e[gIdx] - 0.35) * 1.4)
                }
                if let t = textShield, t[gIdx] > 0.35 {
                    w *= max(0.05, 1.0 - (t[gIdx] - 0.35) * 1.4)
                }

                weights[bIdx] = max(0.0, w)
            }
        }
        return (weights, hasKnown)
    }

    private static func frequencyWeights(blockSize N: Int) -> [Float] {
        var wf = [Float](repeating: 0, count: N * N)
        let half = Float(N) * 0.5
        for v in 0..<N {
            let dv = v <= N / 2 ? Float(v) : Float(N - v)
            for u in 0..<N {
                let du = u <= N / 2 ? Float(u) : Float(N - u)
                let r = sqrtf(du * du + dv * dv) / (half * 1.41421356)
                // Isotropic smooth frequency decay matching Seiler & Kaup IEEE TIP 2015
                wf[v * N + u] = powf(max(0.05, 1.0 - 0.85 * r), 1.5)
            }
        }
        return wf
    }

    private static func solveBlockRGB(
        r: [Float],
        g: [Float],
        b: [Float],
        roiW: Int,
        roiH: Int,
        originX: Int,
        originY: Int,
        blockSize N: Int,
        log2N: vDSP_Length,
        weights: [Float],
        knownConfidence: [Bool],
        orthogonalityCorrection: Float,
        maxIterations: Int
    ) -> (r: [Float], g: [Float], b: [Float]) {
        let total = N * N
        let setup = FFTSetupBox.shared.setup(log2N: log2N)

        // Precompute FFT2(weights) once for R, G, and B
        var wRe = weights
        var wIm = [Float](repeating: 0, count: total)
        var specWRe = [Float](repeating: 0, count: total)
        var specWIm = [Float](repeating: 0, count: total)
        wRe.withUnsafeMutableBufferPointer { wrp in
            wIm.withUnsafeMutableBufferPointer { wip in
                specWRe.withUnsafeMutableBufferPointer { swr in
                    specWIm.withUnsafeMutableBufferPointer { swi in
                        var inC = DSPSplitComplex(realp: wrp.baseAddress!, imagp: wip.baseAddress!)
                        var outC = DSPSplitComplex(realp: swr.baseAddress!, imagp: swi.baseAddress!)
                        vDSP_fft2d_zop(setup, &inC, 1, 0, &outC, 1, 0, log2N, log2N, FFTDirection(FFT_FORWARD))
                    }
                }
            }
        }

        let freqPrior = frequencyWeights(blockSize: N)
        let channels = [r, g, b]
        var outputs = [[Float]](repeating: [Float](repeating: 0, count: total), count: 3)

        var sumW: Float = 0
        vDSP_sve(weights, 1, &sumW, vDSP_Length(total))
        guard sumW > 1e-6 else {
            return (outputs[0], outputs[1], outputs[2])
        }

        for ch in 0..<3 {
            let src = channels[ch]
            var blockVals = [Float](repeating: 0, count: total)
            var minKnown: Float = 1.0
            var maxKnown: Float = 0.0
            var weightedSum: Float = 0.0

            for by in 0..<N {
                let gy = originY + by
                guard gy >= 0, gy < roiH else { continue }
                for bx in 0..<N {
                    let gx = originX + bx
                    guard gx >= 0, gx < roiW else { continue }
                    let bIdx = by * N + bx
                    guard knownConfidence[bIdx] else { continue }
                    let val = src[gy * roiW + gx]
                    blockVals[bIdx] = val
                    let wt = weights[bIdx]
                    if wt > 0 {
                        weightedSum += val * wt
                        if val < minKnown { minKnown = val }
                        if val > maxKnown { maxKnown = val }
                    }
                }
            }

            let meanVal = weightedSum / sumW
            var rwInRe = [Float](repeating: 0, count: total)
            var rwInIm = [Float](repeating: 0, count: total)
            for i in 0..<total {
                rwInRe[i] = weights[i] * (blockVals[i] - meanVal)
            }

            var rwRe = [Float](repeating: 0, count: total)
            var rwIm = [Float](repeating: 0, count: total)
            rwInRe.withUnsafeMutableBufferPointer { irp in
                rwInIm.withUnsafeMutableBufferPointer { iip in
                    rwRe.withUnsafeMutableBufferPointer { rrp in
                        rwIm.withUnsafeMutableBufferPointer { rip in
                            var inC = DSPSplitComplex(realp: irp.baseAddress!, imagp: iip.baseAddress!)
                            var outC = DSPSplitComplex(realp: rrp.baseAddress!, imagp: rip.baseAddress!)
                            vDSP_fft2d_zop(setup, &inC, 1, 0, &outC, 1, 0, log2N, log2N, FFTDirection(FFT_FORWARD))
                        }
                    }
                }
            }

            var coeffRe = [Float](repeating: 0, count: total)
            var coeffIm = [Float](repeating: 0, count: total)
            let w0 = max(1e-6, specWRe[0])
            let w0Sq = w0 * w0
            let nTotalFloat = Float(total)
            let initEnergy = computeInitialEnergy(rwRe: rwRe, rwIm: rwIm, count: total)
            let stopThreshold = initEnergy * 1e-4
            let halfN = N / 2

            for iter in 0..<maxIterations {
                // Pick frequency (u, v) in unique half-plane maximizing prior * |Rw|^2
                var bestIdx = 0
                var bestU = 0
                var bestV = 0
                var bestObj: Float = -1.0

                for v in 0..<N {
                    let row = v * N
                    for u in 0...halfN {
                        if (u == 0 || u == halfN) && v > halfN { continue }
                        let idx = row + u
                        let re = rwRe[idx]
                        let im = rwIm[idx]
                        let magSq = re * re + im * im
                        let isSelfConj = (u == 0 || u == halfN) && (v == 0 || v == halfN)
                        let pairScale: Float = isSelfConj ? 1.0 : 2.0
                        let obj = pairScale * freqPrior[idx] * magSq
                        if obj > bestObj {
                            bestObj = obj
                            bestU = u
                            bestV = v
                            bestIdx = idx
                        }
                    }
                }

                if bestObj <= 1e-12 || (iter > 8 && bestObj < stopThreshold * 0.02) {
                    break
                }

                let isSelfConjugate = (bestU == 0 || bestU == halfN) && (bestV == 0 || bestV == halfN)
                let aRe = rwRe[bestIdx]
                let aIm = rwIm[bestIdx]

                if isSelfConjugate {
                    let delta = orthogonalityCorrection * (aRe / w0)
                    coeffRe[bestIdx] += nTotalFloat * delta
                    // Rw(u, v) -= delta * W(u - bestU, v - bestV)
                    subtractShiftedSpectrum(
                        rwRe: &rwRe, rwIm: &rwIm,
                        wRe: specWRe, wIm: specWIm,
                        N: N,
                        shiftU: bestU, shiftV: bestV,
                        deltaRe: delta, deltaIm: 0
                    )
                } else {
                    // Solve 2x2 Hermitian Gram matrix for conjugate pair (k, -k)
                    let u2 = (2 * bestU) & (N - 1)
                    let v2 = (2 * bestV) & (N - 1)
                    let idx2 = v2 * N + u2
                    let bRe = specWRe[idx2]
                    let bIm = specWIm[idx2]
                    let bMagSq = bRe * bRe + bIm * bIm
                    let denom = w0Sq - bMagSq

                    var dRe: Float
                    var dIm: Float
                    if denom > 1e-4 * w0Sq {
                        // delta = (w0 * a - b * conj(a)) / denom
                        let numRe = w0 * aRe - (bRe * aRe + bIm * aIm)
                        let numIm = w0 * aIm - (bIm * aRe - bRe * aIm)
                        dRe = orthogonalityCorrection * (numRe / denom)
                        dIm = orthogonalityCorrection * (numIm / denom)
                    } else {
                        dRe = orthogonalityCorrection * (aRe / w0) * 0.5
                        dIm = orthogonalityCorrection * (aIm / w0) * 0.5
                    }

                    let conjU = (N - bestU) & (N - 1)
                    let conjV = (N - bestV) & (N - 1)
                    let conjIdx = conjV * N + conjU

                    coeffRe[bestIdx] += nTotalFloat * dRe
                    coeffIm[bestIdx] += nTotalFloat * dIm
                    coeffRe[conjIdx] += nTotalFloat * dRe
                    coeffIm[conjIdx] -= nTotalFloat * dIm

                    subtractShiftedConjugatePair(
                        rwRe: &rwRe, rwIm: &rwIm,
                        wRe: specWRe, wIm: specWIm,
                        N: N,
                        u: bestU, v: bestV,
                        conjU: conjU, conjV: conjV,
                        dRe: dRe, dIm: dIm
                    )
                }
            }

            // Inverse 2D FFT -> spatial delta + meanVal
            var spatRe = [Float](repeating: 0, count: total)
            var spatIm = [Float](repeating: 0, count: total)
            coeffRe.withUnsafeMutableBufferPointer { crp in
                coeffIm.withUnsafeMutableBufferPointer { cip in
                    spatRe.withUnsafeMutableBufferPointer { srp in
                        spatIm.withUnsafeMutableBufferPointer { sip in
                            var inC = DSPSplitComplex(realp: crp.baseAddress!, imagp: cip.baseAddress!)
                            var outC = DSPSplitComplex(realp: srp.baseAddress!, imagp: sip.baseAddress!)
                            vDSP_fft2d_zop(setup, &inC, 1, 0, &outC, 1, 0, log2N, log2N, FFTDirection(FFT_INVERSE))
                        }
                    }
                }
            }

            let invTotal = 1.0 / nTotalFloat
            let knownSpan = max(0.02, maxKnown - minKnown)
            let clampLo = max(0.0, minKnown - 0.12 * knownSpan)
            let clampHi = min(1.0, maxKnown + 0.12 * knownSpan)
            var recon = [Float](repeating: 0, count: total)
            for i in 0..<total {
                let v = meanVal + spatRe[i] * invTotal
                recon[i] = min(max(v, clampLo), clampHi)
            }
            outputs[ch] = recon
        }

        return (outputs[0], outputs[1], outputs[2])
    }

    private static func computeInitialEnergy(rwRe: [Float], rwIm: [Float], count: Int) -> Float {
        var e: Float = 0
        for i in 0..<count {
            let v = rwRe[i] * rwRe[i] + rwIm[i] * rwIm[i]
            if v > e { e = v }
        }
        return e
    }

    private static func subtractShiftedSpectrum(
        rwRe: inout [Float],
        rwIm: inout [Float],
        wRe: [Float],
        wIm: [Float],
        N: Int,
        shiftU: Int,
        shiftV: Int,
        deltaRe: Float,
        deltaIm: Float
    ) {
        let maskN = N - 1
        for v in 0..<N {
            let sv = ((v - shiftV) & maskN) * N
            let row = v * N
            for u in 0..<N {
                let wIdx = sv + ((u - shiftU) & maskN)
                let wr = wRe[wIdx], wi = wIm[wIdx]
                let rIdx = row + u
                rwRe[rIdx] -= deltaRe * wr - deltaIm * wi
                rwIm[rIdx] -= deltaRe * wi + deltaIm * wr
            }
        }
    }

    private static func subtractShiftedConjugatePair(
        rwRe: inout [Float],
        rwIm: inout [Float],
        wRe: [Float],
        wIm: [Float],
        N: Int,
        u shiftU: Int,
        v shiftV: Int,
        conjU: Int,
        conjV: Int,
        dRe: Float,
        dIm: Float
    ) {
        let maskN = N - 1
        let cRe = dRe
        let cIm = -dIm
        for v in 0..<N {
            let sv1 = ((v - shiftV) & maskN) * N
            let sv2 = ((v - conjV) & maskN) * N
            let row = v * N
            for u in 0..<N {
                let w1 = sv1 + ((u - shiftU) & maskN)
                let w2 = sv2 + ((u - conjU) & maskN)
                let wr1 = wRe[w1], wi1 = wIm[w1]
                let wr2 = wRe[w2], wi2 = wIm[w2]
                let rIdx = row + u
                rwRe[rIdx] -= (dRe * wr1 - dIm * wi1) + (cRe * wr2 - cIm * wi2)
                rwIm[rIdx] -= (dRe * wi1 + dIm * wr1) + (cRe * wi2 + cIm * wr2)
            }
        }
    }
}
