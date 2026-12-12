import Foundation

/// Native Swift Float32 Navier-Stokes / Bertalmio (2001) isophote continuation PDE solver.
/// Initializes the defect interior via Float32 Telea FMM and evolves smoothness transport
/// along isophote lines interleaved with edge-preserving anisotropic diffusion.
public struct NavierStokesInpainter: Sendable {
    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        iterations: Int = 80,
        timeStep: Float = 0.08,
        anisotropicDiffusionK: Float = 0.04
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        let count = width * height
        guard width >= 5, height >= 5 else {
            return TeleaInpainter.inpaint(roi: roi, mask: mask)
        }

        // Collect masked indices inside a 2-pixel safe margin (or handle clamping at ROI borders).
        var maskedIndices: [Int] = []
        maskedIndices.reserveCapacity(count / 4)
        for i in 0..<count where mask[i] {
            maskedIndices.append(i)
        }
        guard !maskedIndices.isEmpty else { return roi }

        // Warm-start with Float32 Telea FMM for clean initial isophote geometry.
        let seed = TeleaInpainter.inpaint(roi: roi, mask: mask, radius: 4)

        let rOut = evolveChannel(
            seed.red,
            original: roi.red,
            mask: mask,
            maskedIndices: maskedIndices,
            width: width,
            height: height,
            iterations: iterations,
            timeStep: timeStep,
            diffusionK: anisotropicDiffusionK
        )
        let gOut = evolveChannel(
            seed.green,
            original: roi.green,
            mask: mask,
            maskedIndices: maskedIndices,
            width: width,
            height: height,
            iterations: iterations,
            timeStep: timeStep,
            diffusionK: anisotropicDiffusionK
        )
        let bOut = evolveChannel(
            seed.blue,
            original: roi.blue,
            mask: mask,
            maskedIndices: maskedIndices,
            width: width,
            height: height,
            iterations: iterations,
            timeStep: timeStep,
            diffusionK: anisotropicDiffusionK
        )

        return PlanarFloatROI(rect: roi.rect, red: rOut, green: gOut, blue: bOut)
    }

    private static func evolveChannel(
        _ seeded: [Float],
        original: [Float],
        mask: [Bool],
        maskedIndices: [Int],
        width: Int,
        height: Int,
        iterations: Int,
        timeStep: Float,
        diffusionK: Float
    ) -> [Float] {
        var u = seeded
        let count = width * height
        var lap = [Float](repeating: 0, count: count)
        var nextU = u

        // Compute known annulus range for safe clamping
        var minKnown: Float = 1.0
        var maxKnown: Float = 0.0
        for i in 0..<count where !mask[i] {
            let v = original[i]
            if v < minKnown { minKnown = v }
            if v > maxKnown { maxKnown = v }
        }
        let slack = 0.05 * (maxKnown - minKnown) + 1e-4
        let lowBound = max(0.0, minKnown - slack)
        let highBound = min(1.0, maxKnown + slack)

        // Dilate active update set by 1 pixel inside mask only (we never modify known pixels).
        let k2 = max(diffusionK * diffusionK, 1e-6)

        for iter in 0..<iterations {
            // 1. Compute discrete Laplacian L = Delta(u) over the ROI (needed at 1-ring around masked pixels)
            for y in 0..<height {
                let ym = y > 0 ? y - 1 : 0
                let yp = y + 1 < height ? y + 1 : height - 1
                let r0 = y * width
                let rM = ym * width
                let rP = yp * width
                for x in 0..<width {
                    let xm = x > 0 ? x - 1 : 0
                    let xp = x + 1 < width ? x + 1 : width - 1
                    let idx = r0 + x
                    lap[idx] = u[r0 + xm] + u[r0 + xp] + u[rM + x] + u[rP + x] - 4.0 * u[idx]
                }
            }

            // 2. Bertalmio transport step: du/dt = (grad(L) . N) * |grad(u)|_upwind
            for idx in maskedIndices {
                let y = idx / width
                let x = idx - y * width
                let xm = x > 0 ? x - 1 : 0
                let xp = x + 1 < width ? x + 1 : width - 1
                let ym = y > 0 ? y - 1 : 0
                let yp = y + 1 < height ? y + 1 : height - 1

                let r0 = y * width
                let rM = ym * width
                let rP = yp * width

                let center = u[idx]
                let ux = 0.5 * (u[r0 + xp] - u[r0 + xm])
                let uy = 0.5 * (u[rP + x] - u[rM + x])
                let gradMag = hypotf(ux, uy)
                guard gradMag > 1e-7 else {
                    nextU[idx] = center
                    continue
                }

                // Normalized isophote direction N = (-uy, ux) / |grad u|
                let nx = -uy / gradMag
                let ny = ux / gradMag

                let lx = 0.5 * (lap[r0 + xp] - lap[r0 + xm])
                let ly = 0.5 * (lap[rP + x] - lap[rM + x])
                let beta = lx * nx + ly * ny

                // Upwind gradient magnitude
                let uxBack = center - u[r0 + xm]
                let uxFwd = u[r0 + xp] - center
                let uyBack = center - u[rM + x]
                let uyFwd = u[rP + x] - center

                let upwindSq: Float
                if beta > 0 {
                    let a = max(uxBack, 0)
                    let b = min(uxFwd, 0)
                    let c = max(uyBack, 0)
                    let d = min(uyFwd, 0)
                    upwindSq = a * a + b * b + c * c + d * d
                } else {
                    let a = min(uxBack, 0)
                    let b = max(uxFwd, 0)
                    let c = min(uyBack, 0)
                    let d = max(uyFwd, 0)
                    upwindSq = a * a + b * b + c * c + d * d
                }

                let slope = sqrtf(upwindSq)
                // Soft limiter on update magnitude prevents high-frequency PDE oscillation
                let rawDelta = timeStep * beta * slope
                let clampedDelta = min(max(rawDelta, -0.025), 0.025)
                nextU[idx] = min(max(center + clampedDelta, lowBound), highBound)
            }
            u = nextU

            // 3. Every 4 iterations, perform 2 steps of Perona-Malik anisotropic diffusion
            // to regularize isophotes without blurring edges.
            if (iter & 3) == 3 {
                for _ in 0..<2 {
                    for idx in maskedIndices {
                        let y = idx / width
                        let x = idx - y * width
                        let xm = x > 0 ? x - 1 : 0
                        let xp = x + 1 < width ? x + 1 : width - 1
                        let ym = y > 0 ? y - 1 : 0
                        let yp = y + 1 < height ? y + 1 : height - 1

                        let cVal = u[idx]
                        let dW = u[y * width + xm] - cVal
                        let dE = u[y * width + xp] - cVal
                        let dN = u[ym * width + x] - cVal
                        let dS = u[yp * width + x] - cVal

                        let gW = 1.0 / (1.0 + (dW * dW) / k2)
                        let gE = 1.0 / (1.0 + (dE * dE) / k2)
                        let gN = 1.0 / (1.0 + (dN * dN) / k2)
                        let gS = 1.0 / (1.0 + (dS * dS) / k2)

                        let diffUpdate = 0.15 * (gW * dW + gE * dE + gN * dN + gS * dS)
                        nextU[idx] = min(max(cVal + diffUpdate, lowBound), highBound)
                    }
                    u = nextU
                }
            }
        }

        // Strict guarantee: known pixels remain bit-identical to input.
        for i in 0..<count where !mask[i] {
            u[i] = original[i]
        }
        return u
    }
}
