import Accelerate
import Foundation

/// Per-pixel perceptual CIE L* and 0°…180° structure-tensor tangent field.
public struct LocalTangentFieldResult: Sendable {
    public let width: Int
    public let height: Int
    /// Perceptual CIE L* normalized to `[0, 1]` (scaled from `L* in [0, 100]`).
    public let lStar: [Float]
    /// Unit tangent X along iso-luminance ridges/striations (`0°…180°`).
    public let tx: [Float]
    /// Unit tangent Y along iso-luminance ridges/striations (`0°…180°`).
    public let ty: [Float]
    /// Local orientation coherence `((lambda+ - lambda-) / (lambda+ + lambda-))^2` in `[0, 1]`.
    public let coherence: [Float]
    /// Dominant local tangent angle in degrees `[0, 180)`.
    public let thetaDeg: [Float]
    /// Sobel gradient magnitude on `lStar`.
    public let sobelGradMag: [Float]

    public init(
        width: Int,
        height: Int,
        lStar: [Float],
        tx: [Float],
        ty: [Float],
        coherence: [Float],
        thetaDeg: [Float],
        sobelGradMag: [Float]
    ) {
        self.width = width
        self.height = height
        self.lStar = lStar
        self.tx = tx
        self.ty = ty
        self.coherence = coherence
        self.thetaDeg = thetaDeg
        self.sobelGradMag = sobelGradMag
    }
}

/// Computes perceptual CIE L* (`[0, 1]`), full `0°…180°` structure-tensor tangent vectors,
/// orientation coherence, and all-angle 1D tangent median residuals.
public enum LocalTangentField: Sendable {

    private final class ConcurrentArrayBox: @unchecked Sendable {
        var value: [Float]?
    }

    // MARK: - sRGB -> CIE L* / Lab (IEC 61966-2-1 + D65)

    private static let srgbLinearLUT: [Float] = {
        let count = 4096
        var lut = [Float](repeating: 0, count: count)
        let inv = 1.0 / Float(count - 1)
        for i in 0..<count {
            let c = Float(i) * inv
            lut[i] = c <= 0.04045 ? (c / 12.92) : powf((c + 0.055) / 1.055, 2.4)
        }
        return lut
    }()

    private static let labFLUT: [Float] = {
        let count = 8192
        var lut = [Float](repeating: 0, count: count)
        let inv = 1.0 / Float(count - 1)
        let eps: Float = 216.0 / 24389.0
        let kappa: Float = 24389.0 / 27.0
        for i in 0..<count {
            let t = Float(i) * inv
            lut[i] = t > eps ? cbrtf(t) : (kappa * t + 16.0) / 116.0
        }
        return lut
    }()

    @inline(__always)
    private static func srgbToLinearFast(_ c: Float, lut: UnsafePointer<Float>) -> Float {
        let clamped = min(max(c, 0.0), 1.0)
        let idx = Int(clamped * 4095.0 + 0.5)
        return lut[idx]
    }

    @inline(__always)
    private static func labFFast(_ t: Float, lut: UnsafePointer<Float>) -> Float {
        if t <= 1.0 {
            let clamped = max(t, 0.0)
            return lut[Int(clamped * 8191.0 + 0.5)]
        }
        return cbrtf(t)
    }

    /// Converts planar sRGB `[0, 1]` ROI into perceptual CIE L* normalized to `[0, 1]`
    /// (`L* / 100`), matching `DustSegANE v2` Python preprocessing.
    public static func computeCIELStar(roi: PlanarFloatROI) -> [Float] {
        let count = roi.rect.area
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        roi.red.withUnsafeBufferPointer { rPtr in
            roi.green.withUnsafeBufferPointer { gPtr in
                roi.blue.withUnsafeBufferPointer { bPtr in
                    srgbLinearLUT.withUnsafeBufferPointer { sLut in
                        labFLUT.withUnsafeBufferPointer { fLut in
                            out.withUnsafeMutableBufferPointer { oPtr in
                                guard let r = rPtr.baseAddress,
                                      let g = gPtr.baseAddress,
                                      let b = bPtr.baseAddress,
                                      let sl = sLut.baseAddress,
                                      let fl = fLut.baseAddress,
                                      let o = oPtr.baseAddress else { return }
                                for i in 0..<count {
                                    let rLin = srgbToLinearFast(r[i], lut: sl)
                                    let gLin = srgbToLinearFast(g[i], lut: sl)
                                    let bLin = srgbToLinearFast(b[i], lut: sl)
                                    let y = max(0.0 as Float, 0.2126729 * rLin + 0.7151522 * gLin + 0.0721750 * bLin)
                                    let fy = labFFast(y, lut: fl)
                                    o[i] = min(max((116.0 * fy - 16.0) * 0.01, 0.0), 1.0)
                                }
                            }
                        }
                    }
                }
            }
        }
        return out
    }

    /// Converts planar sRGB `[0, 1]` ROI into normalized CIE `L*` (`[0, 1]`) and `a*`, `b*`
    /// (`a*/100`, `b*/100`) for perceptual luminance and chroma anomaly detection.
    public static func computeCIELab(roi: PlanarFloatROI) -> (lStar: [Float], aStar: [Float], bStar: [Float]) {
        let count = roi.rect.area
        guard count > 0 else { return ([], [], []) }
        var lOut = [Float](repeating: 0, count: count)
        var aOut = [Float](repeating: 0, count: count)
        var bOut = [Float](repeating: 0, count: count)
        let invXn: Float = 1.0 / 0.95047
        let invZn: Float = 1.0 / 1.08883

        roi.red.withUnsafeBufferPointer { rPtr in
            roi.green.withUnsafeBufferPointer { gPtr in
                roi.blue.withUnsafeBufferPointer { bPtr in
                    srgbLinearLUT.withUnsafeBufferPointer { sLut in
                        labFLUT.withUnsafeBufferPointer { fLut in
                            lOut.withUnsafeMutableBufferPointer { lPtr in
                                aOut.withUnsafeMutableBufferPointer { aPtr in
                                    bOut.withUnsafeMutableBufferPointer { bOutPtr in
                                        guard let r = rPtr.baseAddress,
                                              let g = gPtr.baseAddress,
                                              let b = bPtr.baseAddress,
                                              let sl = sLut.baseAddress,
                                              let fl = fLut.baseAddress,
                                              let lP = lPtr.baseAddress,
                                              let aP = aPtr.baseAddress,
                                              let bP = bOutPtr.baseAddress else { return }
                                        for i in 0..<count {
                                            let rl = srgbToLinearFast(r[i], lut: sl)
                                            let gl = srgbToLinearFast(g[i], lut: sl)
                                            let bl = srgbToLinearFast(b[i], lut: sl)
                                            let x = max(0.0 as Float, 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl)
                                            let y = max(0.0 as Float, 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl)
                                            let z = max(0.0 as Float, 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl)
                                            let fx = labFFast(x * invXn, lut: fl)
                                            let fy = labFFast(y, lut: fl)
                                            let fz = labFFast(z * invZn, lut: fl)
                                            lP[i] = min(max((116.0 * fy - 16.0) * 0.01, 0.0), 1.0)
                                            aP[i] = 5.0 * (fx - fy)
                                            bP[i] = 2.0 * (fy - fz)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (lOut, aOut, bOut)
    }

    // MARK: - Structure Tensor & 0°…180° Tangent Field

    /// Computes full `0°…180°` structure-tensor tangent field on `lStar` (`[0, 1]`).
    public static func compute(
        lStar: [Float],
        width: Int,
        height: Int,
        sigmaGrad: Float = 0.9,
        sigmaInt: Float = 2.2,
        suppressStepEdges: Bool = true
    ) -> LocalTangentFieldResult {
        let count = width * height
        guard width >= 3, height >= 3, lStar.count >= count else {
            return LocalTangentFieldResult(
                width: width,
                height: height,
                lStar: lStar,
                tx: [Float](repeating: 1, count: count),
                ty: [Float](repeating: 0, count: count),
                coherence: [Float](repeating: 0, count: count),
                thetaDeg: [Float](repeating: 0, count: count),
                sobelGradMag: [Float](repeating: 0, count: count)
            )
        }

        let smoothed = sigmaGrad > 0.15
            ? MorphologyEngine.gaussianBlur(lStar, width: width, height: height, sigma: sigmaGrad)
            : lStar

        let (gx, gy, mag) = sobelGradients(smoothed, width: width, height: height)

        var jxxRaw = [Float](repeating: 0, count: count)
        var jxyRaw = [Float](repeating: 0, count: count)
        var jyyRaw = [Float](repeating: 0, count: count)

        for i in 0..<count {
            let dx = gx[i]
            let dy = gy[i]
            let g2 = dx * dx + dy * dy
            // Downweight hard structural step edges so they don't dominate neighboring texture orientation.
            let w: Float = (suppressStepEdges && g2 > 0.018) ? 0.05 : 1.0
            jxxRaw[i] = dx * dx * w
            jxyRaw[i] = dx * dy * w
            jyyRaw[i] = dy * dy * w
        }

        let jxx = MorphologyEngine.gaussianBlur(jxxRaw, width: width, height: height, sigma: sigmaInt)
        let jxy = MorphologyEngine.gaussianBlur(jxyRaw, width: width, height: height, sigma: sigmaInt)
        let jyy = MorphologyEngine.gaussianBlur(jyyRaw, width: width, height: height, sigma: sigmaInt)

        return extractFieldFromTensor(
            lStar: lStar,
            jxx: jxx,
            jxy: jxy,
            jyy: jyy,
            sobelMag: mag,
            width: width,
            height: height
        )
    }

    /// Exact `DustSegANE v2` tensor computation matching Python `[v4-dustseg-spec]`:
    /// `gx, gy = Sobel_3x3(lStar) * 0.25`, `Jxx/Jxy/Jyy = 9x9 Gaussian(sigma=2.0, radius=4)`.
    public static func computeForDustSegANE(
        lStar: [Float],
        width: Int,
        height: Int
    ) -> LocalTangentFieldResult {
        let count = width * height
        guard width >= 3, height >= 3, lStar.count >= count else {
            return LocalTangentFieldResult(
                width: width,
                height: height,
                lStar: lStar,
                tx: [Float](repeating: 1, count: count),
                ty: [Float](repeating: 0, count: count),
                coherence: [Float](repeating: 0, count: count),
                thetaDeg: [Float](repeating: 0, count: count),
                sobelGradMag: [Float](repeating: 0, count: count)
            )
        }

        let (gx, gy, mag) = sobelGradients(lStar, width: width, height: height)
        var jxxRaw = [Float](repeating: 0, count: count)
        var jxyRaw = [Float](repeating: 0, count: count)
        var jyyRaw = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let dx = gx[i]
            let dy = gy[i]
            jxxRaw[i] = dx * dx
            jxyRaw[i] = dx * dy
            jyyRaw[i] = dy * dy
        }

        let jxx: [Float]
        let jxy: [Float]
        let jyy: [Float]
        if count >= 65_536 {
            let jxxIn = jxxRaw
            let jxyIn = jxyRaw
            let jyyIn = jyyRaw
            let b0 = ConcurrentArrayBox()
            let b1 = ConcurrentArrayBox()
            let b2 = ConcurrentArrayBox()
            DispatchQueue.concurrentPerform(iterations: 3) { idx in
                switch idx {
                case 0: b0.value = gaussianBlurFixedRadius(jxxIn, width: width, height: height, sigma: 2.0, radius: 4)
                case 1: b1.value = gaussianBlurFixedRadius(jxyIn, width: width, height: height, sigma: 2.0, radius: 4)
                default: b2.value = gaussianBlurFixedRadius(jyyIn, width: width, height: height, sigma: 2.0, radius: 4)
                }
            }
            jxx = b0.value!
            jxy = b1.value!
            jyy = b2.value!
        } else {
            jxx = gaussianBlurFixedRadius(jxxRaw, width: width, height: height, sigma: 2.0, radius: 4)
            jxy = gaussianBlurFixedRadius(jxyRaw, width: width, height: height, sigma: 2.0, radius: 4)
            jyy = gaussianBlurFixedRadius(jyyRaw, width: width, height: height, sigma: 2.0, radius: 4)
        }

        return extractFieldFromTensor(
            lStar: lStar,
            jxx: jxx,
            jxy: jxy,
            jyy: jyy,
            sobelMag: mag,
            width: width,
            height: height
        )
    }

    private static func extractFieldFromTensor(
        lStar: [Float],
        jxx: [Float],
        jxy: [Float],
        jyy: [Float],
        sobelMag: [Float],
        width: Int,
        height: Int
    ) -> LocalTangentFieldResult {
        let count = width * height
        var tx = [Float](repeating: 1, count: count)
        var ty = [Float](repeating: 0, count: count)
        var coherence = [Float](repeating: 0, count: count)
        var thetaDeg = [Float](repeating: 0, count: count)

        let radToDeg: Float = 180.0 / Float.pi
        let halfPi: Float = 0.5 * Float.pi

        for i in 0..<count {
            let a = jxx[i]
            let b = jxy[i]
            let c = jyy[i]
            let trace = a + c
            let diff = a - c
            let disc = hypotf(diff, 2.0 * b)

            if trace < 1e-8 || disc < 1e-10 {
                tx[i] = 1.0
                ty[i] = 0.0
                coherence[i] = 0.0
                thetaDeg[i] = 0.0
                continue
            }

            let lPlus = 0.5 * (trace + disc)
            let lMinus = 0.5 * (trace - disc)
            let ratio = (lPlus - lMinus) / trace
            coherence[i] = min(max(ratio * ratio, 0.0), 1.0)

            let thetaT = 0.5 * atan2f(2.0 * b, diff) + halfPi
            var ux = cosf(thetaT)
            var uy = sinf(thetaT)
            // Canonicalize tangent vector into [0°, 180°) upper half-plane.
            if uy < 0.0 || (uy == 0.0 && ux < 0.0) {
                ux = -ux
                uy = -uy
            }
            tx[i] = ux
            ty[i] = uy

            var deg = atan2f(uy, ux) * radToDeg
            if deg < 0.0 { deg += 180.0 }
            if deg >= 180.0 { deg -= 180.0 }
            thetaDeg[i] = deg
        }

        return LocalTangentFieldResult(
            width: width,
            height: height,
            lStar: lStar,
            tx: tx,
            ty: ty,
            coherence: coherence,
            thetaDeg: thetaDeg,
            sobelGradMag: sobelMag
        )
    }

    // MARK: - All-Angle 1D Tangent Median & Along-Tangent Run Suppression

    private struct ConstPtrBox<T>: @unchecked Sendable {
        let ptr: UnsafePointer<T>
    }

    private struct MutPtrBox<T>: @unchecked Sendable {
        let ptr: UnsafeMutablePointer<T>
    }

    /// Computes exact 1D along-tangent median `tMed`, signed residual `lStar - tMed`,
    /// and local tangent MAD along `t(x,y) = (tx, ty)` via bilinear Float32 interpolation.
    /// Parallelized across row chunks and skips full MAD sorting when `|res| < minResidualForMAD`.
    public static func tangent1DMedianStats(
        field: LocalTangentFieldResult,
        halfWindow: Int = 9,
        activeMask: [UInt8]? = nil,
        minResidualForMAD: Float = 0.010
    ) -> (median: [Float], residual: [Float], mad: [Float]) {
        let w = field.width
        let h = field.height
        let count = w * h
        let hpad = max(2, min(16, halfWindow))
        let winLen = 2 * hpad + 1

        var medOut = field.lStar
        var resOut = [Float](repeating: 0, count: count)
        var madOut = [Float](repeating: 0.005, count: count)
        guard w >= 3, h >= 3, field.lStar.count >= count else {
            return (medOut, resOut, madOut)
        }

        let hasMask = activeMask != nil && activeMask!.count >= count
        let maskBuf = activeMask ?? []

        field.lStar.withUnsafeBufferPointer { lPtr in
            field.tx.withUnsafeBufferPointer { txPtr in
                field.ty.withUnsafeBufferPointer { tyPtr in
                    maskBuf.withUnsafeBufferPointer { mPtr in
                        medOut.withUnsafeMutableBufferPointer { medPtr in
                            resOut.withUnsafeMutableBufferPointer { resPtr in
                                madOut.withUnsafeMutableBufferPointer { madPtr in
                                    guard let l = lPtr.baseAddress,
                                          let txB = txPtr.baseAddress,
                                          let tyB = tyPtr.baseAddress,
                                          let medO = medPtr.baseAddress,
                                          let resO = resPtr.baseAddress,
                                          let madO = madPtr.baseAddress else { return }

                                    let lBox = ConstPtrBox(ptr: l)
                                    let txBox = ConstPtrBox(ptr: txB)
                                    let tyBox = ConstPtrBox(ptr: tyB)
                                    let maskBox = hasMask ? ConstPtrBox(ptr: mPtr.baseAddress!) : nil
                                    let medBox = MutPtrBox(ptr: medO)
                                    let resBox = MutPtrBox(ptr: resO)
                                    let madBox = MutPtrBox(ptr: madO)

                                    let chunkRows = 32
                                    let numChunks = max(1, (h + chunkRows - 1) / chunkRows)

                                    let processRows: @Sendable (Int, Int) -> Void = { yStart, yEnd in
                                        withUnsafeTemporaryAllocation(of: Float.self, capacity: winLen * 2) { tmp in
                                            guard let buf = tmp.baseAddress else { return }
                                            let win = buf
                                            let devs = buf.advanced(by: winLen)
                                            let lP = lBox.ptr
                                            let txP = txBox.ptr
                                            let tyP = tyBox.ptr
                                            let mP = maskBox?.ptr
                                            let medP = medBox.ptr
                                            let resP = resBox.ptr
                                            let madP = madBox.ptr

                                            for y in yStart..<yEnd {
                                                let row = y * w
                                                let fy = Float(y)
                                                for x in 0..<w {
                                                    let idx = row + x
                                                    if let m = mP, m[idx] == 0 {
                                                        continue
                                                    }
                                                    let ux = txP[idx]
                                                    let uy = tyP[idx]
                                                    let fx = Float(x)
                                                    for k in -hpad...hpad {
                                                        let fk = Float(k)
                                                        win[k + hpad] = sampleBilinearClamped(
                                                            lP,
                                                            width: w,
                                                            height: h,
                                                            x: fx + fk * ux,
                                                            y: fy + fk * uy
                                                        )
                                                    }
                                                    let mVal = medianOfUnsafeBuffer(win, count: winLen)
                                                    medP[idx] = mVal
                                                    let rVal = lP[idx] - mVal
                                                    resP[idx] = rVal
                                                    if abs(rVal) >= minResidualForMAD {
                                                        for k in 0..<winLen {
                                                            devs[k] = abs(win[k] - mVal)
                                                        }
                                                        madP[idx] = medianOfUnsafeBuffer(devs, count: winLen)
                                                    } else {
                                                        madP[idx] = 0.005
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    if numChunks > 1 {
                                        DispatchQueue.concurrentPerform(iterations: numChunks) { chunk in
                                            let y0 = chunk * chunkRows
                                            let y1 = min(h, y0 + chunkRows)
                                            processRows(y0, y1)
                                        }
                                    } else {
                                        processRows(0, h)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return (medOut, resOut, madOut)
    }

    /// Computes `tangent1DMedian` only (multi-threaded, stack-allocated scratch, zero per-pixel heap allocs).
    public static func tangent1DMedian(
        values: [Float],
        tx: [Float],
        ty: [Float],
        width: Int,
        height: Int,
        halfWindow: Int = 9
    ) -> [Float] {
        let count = width * height
        guard width >= 3, height >= 3, values.count >= count else { return values }
        let hpad = max(2, min(16, halfWindow))
        let winLen = 2 * hpad + 1
        var out = values

        values.withUnsafeBufferPointer { vPtr in
            tx.withUnsafeBufferPointer { txPtr in
                ty.withUnsafeBufferPointer { tyPtr in
                    out.withUnsafeMutableBufferPointer { oPtr in
                        guard let v = vPtr.baseAddress,
                              let txB = txPtr.baseAddress,
                              let tyB = tyPtr.baseAddress,
                              let o = oPtr.baseAddress else { return }

                        let vBox = ConstPtrBox(ptr: v)
                        let txBox = ConstPtrBox(ptr: txB)
                        let tyBox = ConstPtrBox(ptr: tyB)
                        let oBox = MutPtrBox(ptr: o)

                        let chunkRows = 32
                        let numChunks = max(1, (height + chunkRows - 1) / chunkRows)

                        let processRows: @Sendable (Int, Int) -> Void = { yStart, yEnd in
                            withUnsafeTemporaryAllocation(of: Float.self, capacity: winLen) { tmp in
                                guard let win = tmp.baseAddress else { return }
                                let vP = vBox.ptr
                                let txP = txBox.ptr
                                let tyP = tyBox.ptr
                                let oP = oBox.ptr
                                for y in yStart..<yEnd {
                                    let row = y * width
                                    let fy = Float(y)
                                    for x in 0..<width {
                                        let idx = row + x
                                        let ux = txP[idx]
                                        let uy = tyP[idx]
                                        let fx = Float(x)
                                        for k in -hpad...hpad {
                                            let fk = Float(k)
                                            win[k + hpad] = sampleBilinearClamped(
                                                vP,
                                                width: width,
                                                height: height,
                                                x: fx + fk * ux,
                                                y: fy + fk * uy
                                            )
                                        }
                                        oP[idx] = medianOfUnsafeBuffer(win, count: winLen)
                                    }
                                }
                            }
                        }

                        if numChunks > 1 {
                            DispatchQueue.concurrentPerform(iterations: numChunks) { chunk in
                                let y0 = chunk * chunkRows
                                let y1 = min(height, y0 + chunkRows)
                                processRows(y0, y1)
                            }
                        } else {
                            processRows(0, height)
                        }
                    }
                }
            }
        }
        return out
    }

    @inline(__always)
    private static func medianOfUnsafeBuffer(_ buf: UnsafeMutablePointer<Float>, count n: Int) -> Float {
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

    /// Measures how many consecutive pixels along `±t(x, y)` retain high same-sign residual
    /// (`>= threshold`), distinguishing compact specks (`<= 8 px`) from extended specular gleams
    /// running along concave fillets (`>= 10 px`).
    public static func alongTangentHighResidualRunLength(
        residual: [Float],
        tx: Float,
        ty: Float,
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        threshold: Float,
        maxHalfSteps: Int = 12
    ) -> Int {
        let idx = y * width + x
        guard idx >= 0, idx < residual.count else { return 0 }
        let centerVal = residual[idx]
        guard abs(centerVal) >= threshold else { return 0 }
        let sign: Float = centerVal >= 0 ? 1.0 : -1.0

        return residual.withUnsafeBufferPointer { rPtr -> Int in
            guard let r = rPtr.baseAddress else { return 0 }
            let fx = Float(x)
            let fy = Float(y)
            var run = 1

            for step in 1...maxHalfSteps {
                let fs = Float(step)
                let v = sampleBilinearClamped(r, width: width, height: height, x: fx + fs * tx, y: fy + fs * ty)
                if sign * v >= threshold {
                    run += 1
                } else {
                    break
                }
            }
            for step in 1...maxHalfSteps {
                let fs = Float(step)
                let v = sampleBilinearClamped(r, width: width, height: height, x: fx - fs * tx, y: fy - fs * ty)
                if sign * v >= threshold {
                    run += 1
                } else {
                    break
                }
            }
            return run
        }
    }

    // MARK: - Helpers

    private static func sobelGradients(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (gx: [Float], gy: [Float], mag: [Float]) {
        let count = width * height
        var gx = [Float](repeating: 0, count: count)
        var gy = [Float](repeating: 0, count: count)
        var mag = [Float](repeating: 0, count: count)
        guard width >= 2, height >= 2 else { return (gx, gy, mag) }

        src.withUnsafeBufferPointer { sPtr in
            gx.withUnsafeMutableBufferPointer { gxPtr in
                gy.withUnsafeMutableBufferPointer { gyPtr in
                    mag.withUnsafeMutableBufferPointer { mPtr in
                        guard let s = sPtr.baseAddress,
                              let gxB = gxPtr.baseAddress,
                              let gyB = gyPtr.baseAddress,
                              let mB = mPtr.baseAddress else { return }

                        for y in 0..<height {
                            let ym = max(0, y - 1) * width
                            let yc = y * width
                            let yp = min(height - 1, y + 1) * width
                            for x in 0..<width {
                                let xm = max(0, x - 1)
                                let xp = min(width - 1, x + 1)
                                let dx = ((s[ym + xp] - s[ym + xm])
                                    + 2.0 * (s[yc + xp] - s[yc + xm])
                                    + (s[yp + xp] - s[yp + xm])) * 0.25
                                let dy = ((s[yp + xm] - s[ym + xm])
                                    + 2.0 * (s[yp + x] - s[ym + x])
                                    + (s[yp + xp] - s[ym + xp])) * 0.25
                                let idx = yc + x
                                gxB[idx] = dx
                                gyB[idx] = dy
                                mB[idx] = hypotf(dx, dy)
                            }
                        }
                    }
                }
            }
        }
        return (gx, gy, mag)
    }

    private static func gaussianBlurFixedRadius(
        _ src: [Float],
        width: Int,
        height: Int,
        sigma: Float,
        radius: Int
    ) -> [Float] {
        let count = width * height
        guard width > 0, height > 0, radius > 0, src.count >= count else { return src }

        let kLen = 2 * radius + 1
        var kernel = [Float](repeating: 0, count: kLen)
        let inv2s2 = 1.0 / (2.0 * sigma * sigma)
        var sum: Float = 0
        for i in -radius...radius {
            let w = expf(-Float(i * i) * inv2s2)
            kernel[i + radius] = w
            sum += w
        }
        let invSum = 1.0 / sum
        for i in 0..<kLen { kernel[i] *= invSum }

        var horiz = [Float](repeating: 0, count: count)
        var rowPad = [Float](repeating: 0, count: width + 2 * radius)

        src.withUnsafeBufferPointer { sPtr in
            horiz.withUnsafeMutableBufferPointer { hPtr in
                rowPad.withUnsafeMutableBufferPointer { pPtr in
                    kernel.withUnsafeBufferPointer { wPtr in
                        guard let sBase = sPtr.baseAddress,
                              let hBase = hPtr.baseAddress,
                              let pBase = pPtr.baseAddress,
                              let wBase = wPtr.baseAddress else { return }
                        let wCount = vDSP_Length(width)
                        let kCount = vDSP_Length(kLen)
                        for y in 0..<height {
                            let rowIn = sBase.advanced(by: y * width)
                            let rowOut = hBase.advanced(by: y * width)
                            let firstVal = rowIn[0]
                            let lastVal = rowIn[width - 1]
                            for i in 0..<radius { pBase[i] = firstVal }
                            pBase.advanced(by: radius).update(from: rowIn, count: width)
                            for i in (radius + width)..<(width + 2 * radius) { pBase[i] = lastVal }
                            vDSP_conv(pBase, 1, wBase, 1, rowOut, 1, wCount, kCount)
                        }
                    }
                }
            }
        }

        var out = [Float](repeating: 0, count: count)
        let wLen = vDSP_Length(width)
        horiz.withUnsafeBufferPointer { hPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                guard let hBase = hPtr.baseAddress, let oBase = oPtr.baseAddress else { return }
                for y in 0..<height {
                    let dstRow = oBase.advanced(by: y * width)
                    for k in -radius...radius {
                        let sy = min(max(y + k, 0), height - 1)
                        let srcRow = hBase.advanced(by: sy * width)
                        var weight = kernel[k + radius]
                        vDSP_vsma(srcRow, 1, &weight, dstRow, 1, dstRow, 1, wLen)
                    }
                }
            }
        }
        return out
    }

    @inline(__always)
    public static func sampleBilinearClamped(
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

    @inline(__always)
    public static func medianOfSmallBuffer(_ buf: inout [Float], count n: Int) -> Float {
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
}
