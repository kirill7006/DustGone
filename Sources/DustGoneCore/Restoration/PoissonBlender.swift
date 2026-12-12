import Accelerate
import Foundation

/// Fast Float32 Red-Black SOR Screened Poisson Gradient-Domain solver on `PlanarFloatROI`.
/// Solves `(Delta - lambda) u = div(grad(base) + grad(hfDetail)) - lambda * base`
/// with Dirichlet boundary conditions on `!coreMask` and physical ROI envelope clamping.
/// Eliminates tonal steps across steep metal/plastic lighting ramps while preserving crisp HF detail.
public struct PoissonBlender: Sendable {
    public init() {}

    /// Blends `hfDetail` onto `base` inside `coreMask` in the gradient domain.
    /// Pixels outside `coreMask` remain bit-identical to `base`.
    public static func blend(
        base: PlanarFloatROI,
        hfDetail: PlanarFloatROI,
        coreMask: [Bool],
        lambda: Float = 0.015,
        maxIterations: Int = 220,
        tolerance: Float = 1e-6,
        clampMargin: Float = 0.04
    ) -> PlanarFloatROI {
        precondition(base.rect == hfDetail.rect, "base and hfDetail rects must match")
        precondition(coreMask.count == base.rect.area, "coreMask count must equal roi.rect.area")

        let width = base.rect.width
        let height = base.rect.height
        guard width > 0, height > 0 else { return base }

        var redCoords: [(x: Int, y: Int, idx: Int)] = []
        var blackCoords: [(x: Int, y: Int, idx: Int)] = []
        redCoords.reserveCapacity(base.rect.area / 4)
        blackCoords.reserveCapacity(base.rect.area / 4)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                if coreMask[idx] {
                    if ((x + y) & 1) == 0 {
                        redCoords.append((x, y, idx))
                    } else {
                        blackCoords.append((x, y, idx))
                    }
                }
            }
        }

        if redCoords.isEmpty && blackCoords.isEmpty {
            return base
        }

        let safeLambda = max(0.0, lambda)
        let rOut = solveChannel(
            base: base.red,
            hf: hfDetail.red,
            boundary: base.red,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )
        let gOut = solveChannel(
            base: base.green,
            hf: hfDetail.green,
            boundary: base.green,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )
        let bOut = solveChannel(
            base: base.blue,
            hf: hfDetail.blue,
            boundary: base.blue,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )

        return PlanarFloatROI(rect: base.rect, red: rOut, green: gOut, blue: bOut)
    }

    /// Frequency-separated Screened Poisson blend where `smoothBase` is smooth across the
    /// mask boundary (e.g., low-pass clean background outside `coreMask` + harmonic/directional
    /// fill inside `coreMask`), `hfDetail` holds clean HF outside `coreMask` and synthesized
    /// donor HF inside `coreMask`, and `boundaryROI` provides exact Dirichlet boundary pixels
    /// outside `coreMask` (`smoothBase + hfDetail` = original clean ROI).
    public static func blendSeparated(
        smoothBase: PlanarFloatROI,
        hfDetail: PlanarFloatROI,
        boundaryROI: PlanarFloatROI,
        coreMask: [Bool],
        lambda: Float = 0.02,
        maxIterations: Int = 220,
        tolerance: Float = 1e-6,
        clampMargin: Float = 0.04
    ) -> PlanarFloatROI {
        precondition(smoothBase.rect == hfDetail.rect && smoothBase.rect == boundaryROI.rect,
                     "ROI rects must match")
        precondition(coreMask.count == smoothBase.rect.area, "coreMask count must equal roi.rect.area")

        let width = smoothBase.rect.width
        let height = smoothBase.rect.height
        guard width > 0, height > 0 else { return boundaryROI }

        var redCoords: [(x: Int, y: Int, idx: Int)] = []
        var blackCoords: [(x: Int, y: Int, idx: Int)] = []
        redCoords.reserveCapacity(smoothBase.rect.area / 4)
        blackCoords.reserveCapacity(smoothBase.rect.area / 4)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                if coreMask[idx] {
                    if ((x + y) & 1) == 0 {
                        redCoords.append((x, y, idx))
                    } else {
                        blackCoords.append((x, y, idx))
                    }
                }
            }
        }

        if redCoords.isEmpty && blackCoords.isEmpty {
            return boundaryROI
        }

        let safeLambda = max(0.0, lambda)
        let rOut = solveChannel(
            base: smoothBase.red,
            hf: hfDetail.red,
            boundary: boundaryROI.red,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )
        let gOut = solveChannel(
            base: smoothBase.green,
            hf: hfDetail.green,
            boundary: boundaryROI.green,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )
        let bOut = solveChannel(
            base: smoothBase.blue,
            hf: hfDetail.blue,
            boundary: boundaryROI.blue,
            coreMask: coreMask,
            width: width,
            height: height,
            redCoords: redCoords,
            blackCoords: blackCoords,
            lambda: safeLambda,
            maxIterations: maxIterations,
            tolerance: tolerance,
            clampMargin: clampMargin
        )

        return PlanarFloatROI(rect: boundaryROI.rect, red: rOut, green: gOut, blue: bOut)
    }

    private static func solveChannel(
        base: [Float],
        hf: [Float],
        boundary: [Float],
        coreMask: [Bool],
        width: Int,
        height: Int,
        redCoords: [(x: Int, y: Int, idx: Int)],
        blackCoords: [(x: Int, y: Int, idx: Int)],
        lambda: Float,
        maxIterations: Int,
        tolerance: Float,
        clampMargin: Float
    ) -> [Float] {
        let count = width * height
        var minKnown = Float.greatestFiniteMagnitude
        var maxKnown = -Float.greatestFiniteMagnitude
        var hasKnown = false
        for i in 0..<count where !coreMask[i] {
            let v = boundary[i]
            if v < minKnown { minKnown = v }
            if v > maxKnown { maxKnown = v }
            hasKnown = true
        }
        guard hasKnown else { return boundary }

        let floorLimit = min(0.0, minKnown)
        let ceilLimit = max(1.0, maxKnown)
        let span = max(0.0, maxKnown - minKnown)
        let slack = max(clampMargin, 0.12 * span + 0.015)
        let lowBound = max(floorLimit, minKnown - slack)
        let highBound = min(ceilLimit, maxKnown + slack)

        // Zero-mean synthesized HF inside coreMask so local DC offsets never create seam steps,
        // while allowing boundary HF continuity across `!coreMask` when `hf` holds clean HF outside.
        var hfZeroMean = hf
        var hfSum: Double = 0.0
        var hfCount = 0
        for c in redCoords { hfSum += Double(hf[c.idx]); hfCount += 1 }
        for c in blackCoords { hfSum += Double(hf[c.idx]); hfCount += 1 }
        if hfCount > 0 {
            let hfMean = Float(hfSum / Double(hfCount))
            for c in redCoords { hfZeroMean[c.idx] -= hfMean }
            for c in blackCoords { hfZeroMean[c.idx] -= hfMean }
        }

        // Precompute RHS = div(grad(base) + grad(hf)) - lambda * base
        var rhs = [Float](repeating: 0, count: count)
        var neighborCounts = [Float](repeating: 4.0, count: count)

        base.withUnsafeBufferPointer { bBuf in
            hfZeroMean.withUnsafeBufferPointer { hBuf in
                guard let bPtr = bBuf.baseAddress, let hPtr = hBuf.baseAddress else { return }

                @inline(__always)
                func computeRHS(_ c: (x: Int, y: Int, idx: Int)) {
                    let i = c.idx
                    let bCenter = bPtr[i]
                    let hCenter = hPtr[i]
                    var divGrad: Float = 0.0
                    var nCount: Float = 0.0

                    if c.x > 0 {
                        let q = i - 1
                        divGrad += bPtr[q] - bCenter
                        let dh = hPtr[q] - hCenter
                        if coreMask[q] {
                            divGrad += dh
                        } else if fabsf(dh) <= 0.04 {
                            divGrad += 0.25 * dh
                        }
                        nCount += 1.0
                    }
                    if c.x + 1 < width {
                        let q = i + 1
                        divGrad += bPtr[q] - bCenter
                        let dh = hPtr[q] - hCenter
                        if coreMask[q] {
                            divGrad += dh
                        } else if fabsf(dh) <= 0.04 {
                            divGrad += 0.25 * dh
                        }
                        nCount += 1.0
                    }
                    if c.y > 0 {
                        let q = i - width
                        divGrad += bPtr[q] - bCenter
                        let dh = hPtr[q] - hCenter
                        if coreMask[q] {
                            divGrad += dh
                        } else if fabsf(dh) <= 0.04 {
                            divGrad += 0.25 * dh
                        }
                        nCount += 1.0
                    }
                    if c.y + 1 < height {
                        let q = i + width
                        divGrad += bPtr[q] - bCenter
                        let dh = hPtr[q] - hCenter
                        if coreMask[q] {
                            divGrad += dh
                        } else if fabsf(dh) <= 0.04 {
                            divGrad += 0.25 * dh
                        }
                        nCount += 1.0
                    }

                    rhs[i] = divGrad - lambda * bCenter
                    neighborCounts[i] = max(1.0, nCount)
                }

                for c in redCoords { computeRHS(c) }
                for c in blackCoords { computeRHS(c) }
            }
        }

        // Warm-start interior at base + hfZeroMean, and set exterior to exact Dirichlet boundary
        var u = boundary
        for c in redCoords {
            u[c.idx] = min(max(base[c.idx] + hfZeroMean[c.idx], lowBound), highBound)
        }
        for c in blackCoords {
            u[c.idx] = min(max(base[c.idx] + hfZeroMean[c.idx], lowBound), highBound)
        }

        let omega: Float = lambda > 0.05 ? 1.68 : 1.78
        u.withUnsafeMutableBufferPointer { uBuf in
            rhs.withUnsafeBufferPointer { rhsBuf in
                neighborCounts.withUnsafeBufferPointer { nBuf in
                    guard let uPtr = uBuf.baseAddress,
                          let rhsPtr = rhsBuf.baseAddress,
                          let nPtr = nBuf.baseAddress else { return }

                    @inline(__always)
                    func relax(_ c: (x: Int, y: Int, idx: Int)) -> Float {
                        let i = c.idx
                        var sumNeighbors: Float = 0.0
                        if c.x > 0 { sumNeighbors += uPtr[i - 1] }
                        if c.x + 1 < width { sumNeighbors += uPtr[i + 1] }
                        if c.y > 0 { sumNeighbors += uPtr[i - width] }
                        if c.y + 1 < height { sumNeighbors += uPtr[i + width] }

                        let denom = nPtr[i] + lambda
                        let target = (sumNeighbors - rhsPtr[i]) / denom
                        let oldVal = uPtr[i]
                        let nextVal = min(max(oldVal + omega * (target - oldVal), lowBound), highBound)
                        uPtr[i] = nextVal
                        return fabsf(nextVal - oldVal)
                    }

                    for iter in 0..<maxIterations {
                        var maxDelta: Float = 0.0
                        for c in redCoords {
                            let d = relax(c)
                            if d > maxDelta { maxDelta = d }
                        }
                        for c in blackCoords {
                            let d = relax(c)
                            if d > maxDelta { maxDelta = d }
                        }
                        if (iter & 7) == 7 && maxDelta < tolerance {
                            break
                        }
                    }
                }
            }
        }

        for i in 0..<count where !coreMask[i] {
            u[i] = boundary[i]
        }
        return u
    }
}
