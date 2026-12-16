import Accelerate
import Foundation

/// Precision-first structural protection maps used to suppress false positives on
/// object edges, engraved/printed markings, periodic/anisotropic surface textures,
/// and optical specular highlights.
public struct ProtectionMapSet: Sendable {
    public let width: Int
    public let height: Int
    /// Coarse-scale (sigma = 3.5) Scharr structural boundary band in [0, 1].
    public let edgeShield: [Float]
    /// 61x61 Sobel stroke-density + Harris corner-density marking/logo shield in [0, 1].
    public let textShield: [Float]
    /// Structure tensor coherence `c = ((l+ - l-) / (l+ + l-))^2` in [0, 1].
    public let textureCoherence: [Float]
    /// Unit tangent X along dominant texture striation / layer ridge.
    public let textureTangentX: [Float]
    /// Unit tangent Y along dominant texture striation / layer ridge.
    public let textureTangentY: [Float]
    /// High-pass directional residual `|L - L_along|` along texture tangent.
    public let directionalResidual: [Float]
    /// Combined coherent anisotropic texture shield in [0, 1].
    public let textureShield: [Float]
    /// Optical specular highlight shield (`L > 0.96`, low chroma, smooth halo roll-off) in [0, 1].
    public let specularShield: [Float]
    /// Extended 16px structural bevel band around strong step edges in [0, 1].
    public let edgeBand16: [Float]
    /// Unit tangent X along nearby structural edge.
    public let edgeTangentX: [Float]
    /// Unit tangent Y along nearby structural edge.
    public let edgeTangentY: [Float]

    public init(
        width: Int,
        height: Int,
        edgeShield: [Float],
        textShield: [Float],
        textureCoherence: [Float],
        textureTangentX: [Float],
        textureTangentY: [Float],
        directionalResidual: [Float],
        textureShield: [Float],
        specularShield: [Float],
        edgeBand16: [Float] = [],
        edgeTangentX: [Float] = [],
        edgeTangentY: [Float] = []
    ) {
        self.width = width
        self.height = height
        self.edgeShield = edgeShield
        self.textShield = textShield
        self.textureCoherence = textureCoherence
        self.textureTangentX = textureTangentX
        self.textureTangentY = textureTangentY
        self.directionalResidual = directionalResidual
        self.textureShield = textureShield
        self.specularShield = specularShield
        self.edgeBand16 = edgeBand16
        self.edgeTangentX = edgeTangentX
        self.edgeTangentY = edgeTangentY
    }

    public func edgeShieldMask(threshold: Float = 0.45) -> BitMask {
        thresholdMask(edgeShield, threshold: threshold)
    }

    public func textShieldMask(threshold: Float = 0.45) -> BitMask {
        thresholdMask(textShield, threshold: threshold)
    }

    public func textureShieldMask(threshold: Float = 0.45) -> BitMask {
        thresholdMask(textureShield, threshold: threshold)
    }

    public func specularShieldMask(threshold: Float = 0.45) -> BitMask {
        thresholdMask(specularShield, threshold: threshold)
    }

    /// Returns true if a ridge with tangent `(tx, ty)` is aligned within `+-toleranceDegrees`
    /// of coherent periodic/anisotropic surface texture at `index`.
    @inline(__always)
    public func isAlignedWithTexture(
        tx: Float,
        ty: Float,
        at index: Int,
        toleranceDegrees: Float = 15.0,
        minTextureShield: Float = 0.35
    ) -> Bool {
        guard index >= 0, index < width * height else { return false }
        guard textureShield[index] >= minTextureShield else { return false }
        let ttx = textureTangentX[index]
        let tty = textureTangentY[index]
        let tLen = hypot(tx, ty)
        let texLen = hypot(ttx, tty)
        guard tLen > 1e-5, texLen > 1e-5 else { return false }
        let cosThresh = cos(toleranceDegrees * Float.pi / 180.0)
        let dot = abs((tx * ttx + ty * tty) / (tLen * texLen))
        return dot >= cosThresh
    }

    /// Returns true if a ridge with tangent `(tx, ty)` lies inside `edgeBand16` and runs
    /// parallel within `+-toleranceDegrees` of the product edge/bevel tangent.
    @inline(__always)
    public func isAlignedWithEdge(
        tx: Float,
        ty: Float,
        at index: Int,
        toleranceDegrees: Float = 24.0,
        minEdgeBand: Float = 0.15
    ) -> Bool {
        guard index >= 0, index < width * height else { return false }
        guard index < edgeBand16.count, index < edgeTangentX.count, index < edgeTangentY.count else { return false }
        guard edgeBand16[index] >= minEdgeBand else { return false }
        let etx = edgeTangentX[index]
        let ety = edgeTangentY[index]
        let tLen = hypot(tx, ty)
        let eLen = hypot(etx, ety)
        guard tLen > 1e-5, eLen > 1e-5 else { return false }
        let cosThresh = cos(toleranceDegrees * Float.pi / 180.0)
        let dot = abs((tx * etx + ty * ety) / (tLen * eLen))
        return dot >= cosThresh
    }

    private func thresholdMask(_ values: [Float], threshold: Float) -> BitMask {
        var mask = BitMask(width: width, height: height)
        let count = width * height
        guard values.count >= count else { return mask }
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                if values[row + x] >= threshold {
                    mask.set(x, y, true)
                }
            }
        }
        return mask
    }
}

public enum ProtectionMaps: Sendable {

    private final class ConcurrentSlot<T>: @unchecked Sendable {
        var value: T?
    }

    public static func compute(
        from buffer: ImageBuffer16,
        rect: PixelRect? = nil,
        settings: RetouchSettings
    ) -> ProtectionMapSet {
        let targetRect = (rect ?? PixelRect(x: 0, y: 0, width: buffer.width, height: buffer.height))
            .clamped(toWidth: buffer.width, height: buffer.height)
        let (luma, chroma) = MorphologyEngine.extractLuminanceAndChroma(from: buffer, rect: targetRect)
        return compute(
            luma: luma,
            chroma: chroma,
            width: targetRect.width,
            height: targetRect.height,
            settings: settings
        )
    }

    public static func compute(
        luma: [Float],
        chroma: [Float],
        width: Int,
        height: Int,
        settings: RetouchSettings
    ) -> ProtectionMapSet {
        let count = width * height
        guard width >= 3, height >= 3, luma.count >= count else {
            return ProtectionMapSet(
                width: max(0, width),
                height: max(0, height),
                edgeShield: [Float](repeating: 0, count: max(0, count)),
                textShield: [Float](repeating: 0, count: max(0, count)),
                textureCoherence: [Float](repeating: 0, count: max(0, count)),
                textureTangentX: [Float](repeating: 1, count: max(0, count)),
                textureTangentY: [Float](repeating: 0, count: max(0, count)),
                directionalResidual: [Float](repeating: 0, count: max(0, count)),
                textureShield: [Float](repeating: 0, count: max(0, count)),
                specularShield: [Float](repeating: 0, count: max(0, count))
            )
        }

        let edgeInfo: (shield: [Float], band16: [Float], tangentX: [Float], tangentY: [Float])
        let textShield: [Float]
        let tex: (coherence: [Float], tangentX: [Float], tangentY: [Float], directionalResidual: [Float], shield: [Float])
        let specularShield: [Float]

        if count >= 65_536 {
            let edgeSlot = ConcurrentSlot<(shield: [Float], band16: [Float], tangentX: [Float], tangentY: [Float])>()
            let textSlot = ConcurrentSlot<[Float]>()
            let texSlot = ConcurrentSlot<(coherence: [Float], tangentX: [Float], tangentY: [Float], directionalResidual: [Float], shield: [Float])>()
            let specSlot = ConcurrentSlot<[Float]>()

            DispatchQueue.concurrentPerform(iterations: 4) { idx in
                switch idx {
                case 0:
                    edgeSlot.value = computeEdgeShield(luma: luma, width: width, height: height)
                case 1:
                    textSlot.value = computeTextShield(luma: luma, width: width, height: height)
                case 2:
                    texSlot.value = computeTextureShield(luma: luma, width: width, height: height, settings: settings)
                default:
                    specSlot.value = computeSpecularShield(luma: luma, chroma: chroma, width: width, height: height)
                }
            }
            edgeInfo = edgeSlot.value!
            textShield = textSlot.value!
            tex = texSlot.value!
            specularShield = specSlot.value!
        } else {
            // 1. Edge Shield: coarse-scale (sigma = 3.5) Scharr gradient magnitude structural boundary band
            edgeInfo = computeEdgeShield(luma: luma, width: width, height: height)

            // 2. Text / Logo / Engraving Shield: 61x61 Sobel stroke-density + shape corner-density
            textShield = computeTextShield(luma: luma, width: width, height: height)

            // 3. Periodic & Anisotropic Surface Texture Shield (Structure Tensor J_rho + directional residual)
            tex = computeTextureShield(luma: luma, width: width, height: height, settings: settings)

            // 4. Specular Highlight Shield (L > 0.96, low chroma, smooth halo roll-off)
            specularShield = computeSpecularShield(luma: luma, chroma: chroma, width: width, height: height)
        }

        return ProtectionMapSet(
            width: width,
            height: height,
            edgeShield: edgeInfo.shield,
            textShield: textShield,
            textureCoherence: tex.coherence,
            textureTangentX: tex.tangentX,
            textureTangentY: tex.tangentY,
            directionalResidual: tex.directionalResidual,
            textureShield: tex.shield,
            specularShield: specularShield,
            edgeBand16: edgeInfo.band16,
            edgeTangentX: edgeInfo.tangentX,
            edgeTangentY: edgeInfo.tangentY
        )
    }

    // MARK: - 1. Edge Shield (Coarse sigma=3.5 Scharr)

    private static func computeEdgeShield(
        luma: [Float],
        width: Int,
        height: Int
    ) -> (shield: [Float], band16: [Float], tangentX: [Float], tangentY: [Float]) {
        let count = width * height
        let coarse = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 3.5)
        let (gx, gy) = scharrGradientsXY(coarse, width: width, height: height)
        let veryCoarse = MorphologyEngine.gaussianBlurFast(luma, width: width, height: height, sigma: 5.5)
        let (_, mag55) = scharrGradients(veryCoarse, width: width, height: height)

        // Coarse-scale structure tensor coherence: sigma=12.0 suppresses compact <=40px dust specks
        // while sigma=5.5 preserves rounded product corners when gated near confirmed sigma=12 edges.
        var gxx = [Float](repeating: 0, count: count)
        var gxy = [Float](repeating: 0, count: count)
        var gyy = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let dx = gx[i]
            let dy = gy[i]
            gxx[i] = dx * dx
            gxy[i] = dx * dy
            gyy[i] = dy * dy
        }
        let j12xx = MorphologyEngine.gaussianBlurFast(gxx, width: width, height: height, sigma: 12.0)
        let j12xy = MorphologyEngine.gaussianBlurFast(gxy, width: width, height: height, sigma: 12.0)
        let j12yy = MorphologyEngine.gaussianBlurFast(gyy, width: width, height: height, sigma: 12.0)
        let j5xx = MorphologyEngine.gaussianBlurFast(gxx, width: width, height: height, sigma: 5.5)
        let j5xy = MorphologyEngine.gaussianBlurFast(gxy, width: width, height: height, sigma: 5.5)
        let j5yy = MorphologyEngine.gaussianBlurFast(gyy, width: width, height: height, sigma: 5.5)

        @inline(__always)
        func tensorCoherence(_ a: Float, _ b: Float, _ d: Float) -> Float {
            let tr = a + d
            guard tr > 1e-6 else { return 0 }
            let diff = a - d
            let disc = sqrt(diff * diff + 4.0 * b * b)
            let lPlus = 0.5 * (tr + disc)
            let lMinus = 0.5 * (tr - disc)
            let ratio = (lPlus - lMinus) / tr
            return ratio * ratio
        }

        var edgeCore12 = [Float](repeating: 0, count: count)
        var edgeCand5 = [Float](repeating: 0, count: count)
        coarse.withUnsafeBufferPointer { cPtr in
            guard let c = cPtr.baseAddress else { return }
            for y in 0..<height {
                let fy = Float(y)
                let row = y * width
                for x in 0..<width {
                    let idx = row + x
                    let gate12 = smoothstep(0.45, 0.78, tensorCoherence(j12xx[idx], j12xy[idx], j12yy[idx]))
                    let gate5 = smoothstep(0.55, 0.85, tensorCoherence(j5xx[idx], j5xy[idx], j5yy[idx]))
                    guard gate12 > 0.02 || gate5 > 0.02 else { continue }

                    let mag = hypot(gx[idx], gy[idx])
                    let m55 = mag55[idx]
                    var score: Float = 0
                    if mag > 0.009 {
                        let nx = gx[idx] / mag
                        let ny = gy[idx] / mag
                        let fx = Float(x)
                        let c0 = c[idx]
                        let cM3 = sampleBilinear(c, width: width, height: height, x: fx - 3.0 * nx, y: fy - 3.0 * ny)
                        let cP3 = sampleBilinear(c, width: width, height: height, x: fx + 3.0 * nx, y: fy + 3.0 * ny)
                        let cM6 = sampleBilinear(c, width: width, height: height, x: fx - 6.0 * nx, y: fy - 6.0 * ny)
                        let cP6 = sampleBilinear(c, width: width, height: height, x: fx + 6.0 * nx, y: fy + 6.0 * ny)

                        let cP10 = sampleBilinear(c, width: width, height: height, x: fx + 10.0 * nx, y: fy + 10.0 * ny)
                        let cM10 = sampleBilinear(c, width: width, height: height, x: fx - 10.0 * nx, y: fy - 10.0 * ny)
                        let jump10 = abs(cP10 - cM10)
                        let mid10 = 0.5 * (cP10 + cM10)
                        let d10a = cP10 - c0
                        let d10b = c0 - cM10
                        // Must be a monotonic step across +-10n AND persist across +-18n (40px span)
                        // so thin hairs & their 7-10px flanks never spoof structural product edges.
                        let mono10 = (d10a * d10b > 0) && min(abs(d10a), abs(d10b)) >= 0.06 * jump10
                        let ridge10 = max(
                            abs(c0 - mid10),
                            max(max(abs(cM3 - mid10), abs(cP3 - mid10)), max(abs(cM6 - mid10), abs(cP6 - mid10)))
                        )

                        let cP18 = sampleBilinear(c, width: width, height: height, x: fx + 18.0 * nx, y: fy + 18.0 * ny)
                        let cM18 = sampleBilinear(c, width: width, height: height, x: fx - 18.0 * nx, y: fy - 18.0 * ny)
                        let jump18 = abs(cP18 - cM18)
                        let mid18 = 0.5 * (cP18 + cM18)
                        let ridge18 = max(
                            abs(c0 - mid18),
                            max(max(abs(cM3 - mid18), abs(cP3 - mid18)), max(abs(cM6 - mid18), abs(cP6 - mid18)))
                        )

                        // Require sustained jump across +-18n (40px span) so thin hairs & flanks stay 0,
                        // while bevel catchlights / drop-shadow dips with asymmetric +-18n step remain shielded.
                        let j10Valid: Float = (jump18 >= 0.045 && mono10 && jump10 >= 0.90 * ridge10) ? jump10 : 0.0
                        let j18Valid: Float = (jump18 >= 0.045 && jump18 >= 0.60 * ridge18) ? jump18 : 0.0
                        let stepJump = max(j10Valid, j18Valid)
                        let stepGate = smoothstep(0.048, 0.098, stepJump)
                        score = max(mag, m55 * 1.4) * stepGate
                    }
                    edgeCore12[idx] = score * gate12
                    edgeCand5[idx] = score * gate5
                }
            }
        }

        // Only allow the finer sigma=5.5 edge score within 28px of a confirmed long sigma=12 edge
        // so product corners stay covered without flagging isolated 25-38px dust specks.
        let nearLongEdge = MorphologyEngine.dilate(edgeCore12, width: width, height: height, radius: 28, usePyramidForLargeRadii: false)
        var edgeCore = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let cornerBridge = smoothstep(0.008, 0.022, nearLongEdge[i])
            edgeCore[i] = max(edgeCore12[i], edgeCand5[i] * cornerBridge)
        }

        let band = MorphologyEngine.dilate(edgeCore, width: width, height: height, radius: 10, usePyramidForLargeRadii: false)
        let wideBand = MorphologyEngine.dilate(edgeCore, width: width, height: height, radius: 22, usePyramidForLargeRadii: false)
        var shield = [Float](repeating: 0, count: count)
        var band16 = [Float](repeating: 0, count: count)
        for i in 0..<count {
            shield[i] = smoothstep(0.008, 0.022, band[i])
            band16[i] = smoothstep(0.006, 0.018, wideBand[i])
        }

        // Compute edge tangent strictly from edgeCore-weighted gradients (never texture/FDM ridges inside the surface)
        // blurred out across the 22px bevel zone so interior bevel creases inherit the exact product edge tangent.
        var exx = [Float](repeating: 0, count: count)
        var exy = [Float](repeating: 0, count: count)
        var eyy = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let w = edgeCore[i] > 0.004 ? 1.0 : Float(0.0)
            exx[i] = gxx[i] * w
            exy[i] = gxy[i] * w
            eyy[i] = gyy[i] * w
        }
        let jeXX = MorphologyEngine.gaussianBlurFast(exx, width: width, height: height, sigma: 9.0)
        let jeXY = MorphologyEngine.gaussianBlurFast(exy, width: width, height: height, sigma: 9.0)
        let jeYY = MorphologyEngine.gaussianBlurFast(eyy, width: width, height: height, sigma: 9.0)
        var edgeTanX = [Float](repeating: 1, count: count)
        var edgeTanY = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let diff = jeXX[i] - jeYY[i]
            let thetaGrad = 0.5 * atan2(2.0 * jeXY[i], diff)
            edgeTanX[i] = -sin(thetaGrad)
            edgeTanY[i] = cos(thetaGrad)
        }
        return (shield, band16, edgeTanX, edgeTanY)
    }

    // MARK: - 2. Text / Logo / Engraving Shield (61x61 Sobel + Harris)

    private static func computeTextShield(
        luma: [Float],
        width: Int,
        height: Int
    ) -> [Float] {
        let count = width * height
        let fine = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 0.75)
        let (gx, gy, gMag) = sobelGradients(fine, width: width, height: height)

        // Stroke indicator + vertical barcode stroke indicator + Harris corner indicator
        var strokeInd = [Float](repeating: 0, count: count)
        var vertInd = [Float](repeating: 0, count: count)
        var ixx = [Float](repeating: 0, count: count)
        var ixy = [Float](repeating: 0, count: count)
        var iyy = [Float](repeating: 0, count: count)

        for i in 0..<count {
            let g = gMag[i]
            strokeInd[i] = smoothstep(0.042, 0.095, g)
            let dx = gx[i]
            let dy = gy[i]
            vertInd[i] = (abs(dx) > 0.042 && abs(dx) > 1.8 * abs(dy)) ? 1.0 : 0.0
            ixx[i] = dx * dx
            ixy[i] = dx * dy
            iyy[i] = dy * dy
        }

        let sxx = MorphologyEngine.gaussianBlur(ixx, width: width, height: height, sigma: 1.4)
        let sxy = MorphologyEngine.gaussianBlur(ixy, width: width, height: height, sigma: 1.4)
        let syy = MorphologyEngine.gaussianBlur(iyy, width: width, height: height, sigma: 1.4)

        var cornerInd = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let a = sxx[i]
            let b = sxy[i]
            let c = syy[i]
            let det = a * c - b * b
            let tr = a + c
            // Scale-invariant shape cornerness gated on stroke gradient energy separates dense
            // multi-character text/engraving (even faint on brushed metal) from single dust specks and FDM ridges.
            let shapeCorner = (4.0 * det) / (tr * tr + 1e-8)
            cornerInd[i] = (tr > 0.0020 && shapeCorner > 0.35) ? 1.0 : 0.0
        }

        // 45x45 density separates multi-character text & barcodes from isolated dust blobs,
        // while a 13x13 (r=6) stroke gate + r=6 dilation keeps letters & barcodes covered without bleeding 30px out.
        let s22 = MorphologyEngine.boxFilter(strokeInd, width: width, height: height, radius: 22)
        let c22 = MorphologyEngine.boxFilter(cornerInd, width: width, height: height, radius: 22)
        let s6 = MorphologyEngine.boxFilter(strokeInd, width: width, height: height, radius: 6)
        let v16 = MorphologyEngine.boxFilter(vertInd, width: width, height: height, radius: 16)

        var shieldCore = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let textScore = smoothstep(0.100, 0.148, s22[i])
                * smoothstep(0.040, 0.070, c22[i])
                * smoothstep(0.040, 0.120, s6[i])
            let barcodeScore = smoothstep(0.115, 0.180, v16[i])
                * smoothstep(0.100, 0.162, s22[i])
                * smoothstep(0.010, 0.045, s6[i])
            shieldCore[i] = max(textScore, barcodeScore)
        }
        let dilated = MorphologyEngine.dilate(shieldCore, width: width, height: height, radius: 6, usePyramidForLargeRadii: false)
        var shield = [Float](repeating: 0, count: count)
        for i in 0..<count {
            shield[i] = min(1.0, max(shieldCore[i], dilated[i] * smoothstep(0.010, 0.045, s6[i])))
        }
        return shield
    }

    // MARK: - 3. Periodic & Anisotropic Surface Texture Shield (Structure Tensor J_rho)

    private static func computeTextureShield(
        luma: [Float],
        width: Int,
        height: Int,
        settings: RetouchSettings
    ) -> (
        coherence: [Float],
        tangentX: [Float],
        tangentY: [Float],
        directionalResidual: [Float],
        shield: [Float]
    ) {
        let count = width * height
        let pre = MorphologyEngine.gaussianBlur(luma, width: width, height: height, sigma: 0.6)
        let (ix, iy) = scharrGradientsXY(pre, width: width, height: height)

        var ixx = [Float](repeating: 0, count: count)
        var ixy = [Float](repeating: 0, count: count)
        var iyy = [Float](repeating: 0, count: count)
        var weights = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let gx = ix[i]
            let gy = iy[i]
            let gSq = gx * gx + gy * gy
            // Strongly reject sharp hair/speck step edges so isolated defects cannot
            // hijack orientation or dilute background trace.
            let w: Float = gSq > 0.0012 ? 0.0 : exp(-gSq / 0.00035)
            weights[i] = w
            ixx[i] = gx * gx * w
            ixy[i] = gx * gy * w
            iyy[i] = gy * gy * w
        }

        var rawEnergy = [Float](repeating: 0, count: count)
        for i in 0..<count {
            rawEnergy[i] = ixx[i] + iyy[i]
        }
        let eNum = MorphologyEngine.boxFilter(rawEnergy, width: width, height: height, radius: 2)
        let eDen = MorphologyEngine.boxFilter(weights, width: width, height: height, radius: 2)
        var eFine = [Float](repeating: 0, count: count)
        for i in 0..<count {
            eFine[i] = eNum[i] / max(eDen[i], 0.08)
        }

        let jxx = MorphologyEngine.gaussianBlurFast(ixx, width: width, height: height, sigma: 4.5)
        let jxy = MorphologyEngine.gaussianBlurFast(ixy, width: width, height: height, sigma: 4.5)
        let jyy = MorphologyEngine.gaussianBlurFast(iyy, width: width, height: height, sigma: 4.5)
        let jw = MorphologyEngine.gaussianBlurFast(weights, width: width, height: height, sigma: 4.5)

        // Broader integration scale (sigma_eff ~ 10.5) for low-trace textures like brushed metal so
        // isolated 2-5px hairs cannot hijack orientation, while high-trace FDM ridges keep crisp sigma=4.5.
        let txx = MorphologyEngine.gaussianBlurFast(jxx, width: width, height: height, sigma: 9.5)
        let txy = MorphologyEngine.gaussianBlurFast(jxy, width: width, height: height, sigma: 9.5)
        let tyy = MorphologyEngine.gaussianBlurFast(jyy, width: width, height: height, sigma: 9.5)

        var coherence = [Float](repeating: 0, count: count)
        var tangentX = [Float](repeating: 1, count: count)
        var tangentY = [Float](repeating: 0, count: count)
        var shield = [Float](repeating: 0, count: count)

        let textureWeight: Float = settings.preservePeriodicRidges ? 1.0 : 0.35
        eFine.withUnsafeBufferPointer { efPtr in
            guard let ef = efPtr.baseAddress else { return }
            let flankDistances: (Float, Float, Float) = (11.0, 15.0, 19.0)
            let inv3: Float = 1.0 / 3.0

            for y in 0..<height {
                let row = y * width
                let fy = Float(y)
                for x in 0..<width {
                    let i = row + x
                    let invW = 1.0 / max(jw[i], 0.08)
                    let a = jxx[i] * invW
                    let b = jxy[i] * invW
                    let c = jyy[i] * invW
                    let trace = a + c
                    let diff = a - c
                    let disc = sqrt(diff * diff + 4.0 * b * b)
                    let lPlus = 0.5 * (trace + disc)
                    let lMinus = 0.5 * (trace - disc)

                    let denom = lPlus + lMinus
                    let coh: Float
                    if denom > 1e-8 {
                        let ratio = (lPlus - lMinus) / denom
                        coh = ratio * ratio
                    } else {
                        coh = 0
                    }
                    coherence[i] = coh

                    // Dominant gradient angle theta_grad from broader tensor; striation/ridge tangent is perpendicular
                    let tDiff = txx[i] - tyy[i]
                    let thetaGrad = 0.5 * atan2(2.0 * txy[i], tDiff)
                    let tx = -sin(thetaGrad)
                    let ty = cos(thetaGrad)
                    tangentX[i] = tx
                    tangentY[i] = ty

                    // Energy gate avoids amplifying flat-surface sensor noise into high coherence
                    let energyGate = smoothstep(0.000005, 0.000030, trace)
                    var baseStrength = coh * energyGate
                    if baseStrength > 0.01 {
                        // Verify anisotropic texture persists along perpendicular flanks so isolated
                        // curved hairs on smooth matte/glossy surfaces cannot hijack textureShield.
                        let nx = -ty
                        let ny = tx
                        let fx = Float(x)

                        let px0 = min(max(Int((fx + flankDistances.0 * nx).rounded()), 0), width - 1)
                        let py0 = min(max(Int((fy + flankDistances.0 * ny).rounded()), 0), height - 1)
                        let px1 = min(max(Int((fx + flankDistances.1 * nx).rounded()), 0), width - 1)
                        let py1 = min(max(Int((fy + flankDistances.1 * ny).rounded()), 0), height - 1)
                        let px2 = min(max(Int((fx + flankDistances.2 * nx).rounded()), 0), width - 1)
                        let py2 = min(max(Int((fy + flankDistances.2 * ny).rounded()), 0), height - 1)
                        let sidePlus = (ef[py0 * width + px0] + ef[py1 * width + px1] + ef[py2 * width + px2]) * inv3

                        let mx0 = min(max(Int((fx - flankDistances.0 * nx).rounded()), 0), width - 1)
                        let my0 = min(max(Int((fy - flankDistances.0 * ny).rounded()), 0), height - 1)
                        let mx1 = min(max(Int((fx - flankDistances.1 * nx).rounded()), 0), width - 1)
                        let my1 = min(max(Int((fy - flankDistances.1 * ny).rounded()), 0), height - 1)
                        let mx2 = min(max(Int((fx - flankDistances.2 * nx).rounded()), 0), width - 1)
                        let my2 = min(max(Int((fy - flankDistances.2 * ny).rounded()), 0), height - 1)
                        let sideMinus = (ef[my0 * width + mx0] + ef[my1 * width + mx1] + ef[my2 * width + mx2]) * inv3

                        let flankEnergy = max(sidePlus, sideMinus)
                        baseStrength *= smoothstep(0.000005, 0.000025, flankEnergy)
                    }
                    shield[i] = baseStrength * textureWeight
                }
            }
        }

        // Compute directional residual |L - L_along| along texture tangent (breaks on dust & cross-grain hairs)
        var dirResidual = [Float](repeating: 0, count: count)
        luma.withUnsafeBufferPointer { lPtr in
            guard let l = lPtr.baseAddress else { return }
            let offsets: [Float] = [-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5]
            let invN: Float = 1.0 / Float(offsets.count)

            for y in 0..<height {
                let fy = Float(y)
                let row = y * width
                for x in 0..<width {
                    let idx = row + x
                    let fx = Float(x)
                    let tx = tangentX[idx]
                    let ty = tangentY[idx]
                    var sum: Float = 0
                    for d in offsets {
                        sum += sampleBilinear(l, width: width, height: height, x: fx + d * tx, y: fy + d * ty)
                    }
                    dirResidual[idx] = abs(l[idx] - sum * invN)
                }
            }
        }

        return (coherence, tangentX, tangentY, dirResidual, shield)
    }

    // MARK: - 4. Specular Highlight Shield

    private static func computeSpecularShield(
        luma: [Float],
        chroma: [Float],
        width: Int,
        height: Int
    ) -> [Float] {
        let count = width * height
        let hasChroma = chroma.count >= count
        let haloLuma = MorphologyEngine.gaussianBlurFast(luma, width: width, height: height, sigma: 5.0)
        var coreShield = [Float](repeating: 0, count: count)
        var anyCore = false
        for i in 0..<count {
            let l = luma[i]
            guard l > 0.92 else { continue }

            // Optical highlights peak above 0.96 with low chroma and smooth halo roll-off
            let lumaGate = smoothstep(0.935, 0.968, l)
            let c = hasChroma ? chroma[i] : 0.0
            let chromaGate = 1.0 - smoothstep(0.05, 0.11, c)
            let h = haloLuma[i]
            let haloSupport = smoothstep(0.78, 0.90, h)
            let smoothRollOff = 1.0 - smoothstep(0.06, 0.14, abs(l - h))
            let val = lumaGate * chromaGate * haloSupport * smoothRollOff
            coreShield[i] = val
            if val > 0.05 { anyCore = true }
        }
        guard anyCore else { return coreShield }

        // Extend specular shield across the smooth low-chroma highlight dome/skirt around L > 0.94 cores
        // so large-radius bright top-hat / smudge detectors do not false-positive on softbox roll-off.
        let haloReach = MorphologyEngine.dilate(coreShield, width: width, height: height, radius: 26, usePyramidForLargeRadii: false)
        var shield = coreShield
        for i in 0..<count {
            let reach = haloReach[i]
            guard reach > 0.05 else { continue }
            let l = luma[i]
            let c = hasChroma ? chroma[i] : 0.0
            let h = haloLuma[i]
            let skirtLuma = smoothstep(0.50, 0.78, l)
            let chromaGate = 1.0 - smoothstep(0.06, 0.13, c)
            let smoothSkirt = 1.0 - smoothstep(0.10, 0.22, abs(l - h))
            let skirtShield = reach * skirtLuma * chromaGate * smoothSkirt
            if skirtShield > shield[i] {
                shield[i] = skirtShield
            }
        }
        return shield
    }

    /// Removes coherent 1D periodic ridges / striations (e.g., FDM 3D print layer lines, brushed metal)
    /// using an oriented 7-point median along `maps.textureTangent`, leaving dust blobs and cross-grain
    /// hairs intact at full contrast.
    public static func destripePeriodicTexture(
        luma: [Float],
        width: Int,
        height: Int,
        maps: ProtectionMapSet
    ) -> [Float] {
        let count = width * height
        guard width >= 3, height >= 3, luma.count >= count else { return luma }

        var alongMedian = luma
        var hasSymmetricSupport = [Bool](repeating: false, count: count)
        let pairDistances: [Float] = [9.0, 15.0, 21.0]

        luma.withUnsafeBufferPointer { lPtr in
            guard let l = lPtr.baseAddress else { return }
            var samples = [Float](repeating: 0, count: 7)
            for y in 0..<height {
                let fy = Float(y)
                let row = y * width
                for x in 0..<width {
                    let idx = row + x
                    guard maps.textureShield[idx] > 0.15, maps.edgeShield[idx] < 0.35 else { continue }
                    let centerVal = l[idx]
                    let fx = Float(x)
                    let tx = maps.textureTangentX[idx]
                    let ty = maps.textureTangentY[idx]
                    samples[0] = centerVal
                    var validCount = 1
                    var validPairs = 0
                    // Require symmetric valid (-d, +d) pairs so ramp slopes near bevels never bias alongMedian
                    for d in pairDistances {
                        let px = fx + d * tx
                        let py = fy + d * ty
                        let mx = fx - d * tx
                        let my = fy - d * ty
                        let ipx = min(max(Int(px.rounded()), 0), width - 1)
                        let ipy = min(max(Int(py.rounded()), 0), height - 1)
                        let imx = min(max(Int(mx.rounded()), 0), width - 1)
                        let imy = min(max(Int(my.rounded()), 0), height - 1)
                        if maps.edgeShield[ipy * width + ipx] < 0.35 && maps.edgeShield[imy * width + imx] < 0.35 {
                            let vp = sampleBilinear(l, width: width, height: height, x: px, y: py)
                            let vm = sampleBilinear(l, width: width, height: height, x: mx, y: my)
                            if abs(vp - centerVal) <= 0.25 && abs(vm - centerVal) <= 0.25 {
                                samples[validCount] = vp
                                samples[validCount + 1] = vm
                                validCount += 2
                                validPairs += 1
                            }
                        }
                    }
                    guard validPairs > 0 else { continue }
                    hasSymmetricSupport[idx] = true
                    for i in 1..<validCount {
                        let key = samples[i]
                        var j = i - 1
                        while j >= 0 && samples[j] > key {
                            samples[j + 1] = samples[j]
                            j -= 1
                        }
                        samples[j + 1] = key
                    }
                    alongMedian[idx] = samples[validCount / 2]
                }
            }
        }

        // Compute smooth base from edge-masked normalized convolution so bevel catchlights and
        // background shadows never bleed across edgeShield into the textured interior.
        var validMask = [Float](repeating: 0, count: count)
        var weightedMedian = [Float](repeating: 0, count: count)
        for idx in 0..<count {
            let v: Float = maps.edgeShield[idx] < 0.28 ? 1.0 : 0.0
            validMask[idx] = v
            weightedMedian[idx] = alongMedian[idx] * v
        }
        let baseNum = MorphologyEngine.gaussianBlurFast(weightedMedian, width: width, height: height, sigma: 7.0)
        let baseDen = MorphologyEngine.gaussianBlurFast(validMask, width: width, height: height, sigma: 7.0)
        var out = luma
        for idx in 0..<count {
            guard hasSymmetricSupport[idx] else { continue }
            let wTex = maps.textureShield[idx]
            guard wTex > 0.15, maps.edgeShield[idx] < 0.35 else { continue }
            let localBaseVal = baseDen[idx] > 0.05 ? (baseNum[idx] / baseDen[idx]) : alongMedian[idx]
            let edgeTaper = 1.0 - smoothstep(0.15, 0.35, maps.edgeShield[idx])
            let ridgeEst = min(max(alongMedian[idx] - localBaseVal, -0.25), 0.25)
            out[idx] = min(max(luma[idx] - wTex * edgeTaper * ridgeEst, 0.0), 1.0)
        }
        return out
    }

    // MARK: - Gradient & Interpolation Helpers

    private static func scharrGradients(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (gx: [Float], mag: [Float]) {
        let (gx, gy) = scharrGradientsXY(src, width: width, height: height)
        let count = width * height
        var mag = [Float](repeating: 0, count: count)
        for i in 0..<count {
            mag[i] = hypot(gx[i], gy[i])
        }
        return (gx, mag)
    }

    private static func scharrGradientsXY(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (gx: [Float], gy: [Float]) {
        let count = width * height
        var gx = [Float](repeating: 0, count: count)
        var gy = [Float](repeating: 0, count: count)
        let inv32: Float = 1.0 / 32.0

        src.withUnsafeBufferPointer { sPtr in
            gx.withUnsafeMutableBufferPointer { gxPtr in
                gy.withUnsafeMutableBufferPointer { gyPtr in
                    guard let s = sPtr.baseAddress,
                          let ox = gxPtr.baseAddress,
                          let oy = gyPtr.baseAddress else { return }

                    for y in 0..<height {
                        let ym = max(0, y - 1) * width
                        let yc = y * width
                        let yp = min(height - 1, y + 1) * width

                        for x in 0..<width {
                            let xm = max(0, x - 1)
                            let xp = min(width - 1, x + 1)

                            let tl = s[ym + xm], tc = s[ym + x], tr = s[ym + xp]
                            let ml = s[yc + xm],                 mr = s[yc + xp]
                            let bl = s[yp + xm], bc = s[yp + x], br = s[yp + xp]

                            let dx = (3.0 * (tr - tl) + 10.0 * (mr - ml) + 3.0 * (br - bl)) * inv32
                            let dy = (3.0 * (bl - tl) + 10.0 * (bc - tc) + 3.0 * (br - tr)) * inv32

                            let idx = yc + x
                            ox[idx] = dx
                            oy[idx] = dy
                        }
                    }
                }
            }
        }
        return (gx, gy)
    }

    private static func sobelGradients(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (gx: [Float], gy: [Float], mag: [Float]) {
        let count = width * height
        var gx = [Float](repeating: 0, count: count)
        var gy = [Float](repeating: 0, count: count)
        var mag = [Float](repeating: 0, count: count)
        let inv8: Float = 1.0 / 8.0

        src.withUnsafeBufferPointer { sPtr in
            gx.withUnsafeMutableBufferPointer { gxPtr in
                gy.withUnsafeMutableBufferPointer { gyPtr in
                    mag.withUnsafeMutableBufferPointer { mPtr in
                        guard let s = sPtr.baseAddress,
                              let ox = gxPtr.baseAddress,
                              let oy = gyPtr.baseAddress,
                              let om = mPtr.baseAddress else { return }

                        for y in 0..<height {
                            let ym = max(0, y - 1) * width
                            let yc = y * width
                            let yp = min(height - 1, y + 1) * width

                            for x in 0..<width {
                                let xm = max(0, x - 1)
                                let xp = min(width - 1, x + 1)

                                let tl = s[ym + xm], tc = s[ym + x], tr = s[ym + xp]
                                let ml = s[yc + xm],                 mr = s[yc + xp]
                                let bl = s[yp + xm], bc = s[yp + x], br = s[yp + xp]

                                let dx = ((tr - tl) + 2.0 * (mr - ml) + (br - bl)) * inv8
                                let dy = ((bl - tl) + 2.0 * (bc - tc) + (br - tr)) * inv8
                                let idx = yc + x
                                ox[idx] = dx
                                oy[idx] = dy
                                om[idx] = hypot(dx, dy)
                            }
                        }
                    }
                }
            }
        }
        return (gx, gy, mag)
    }

    @inline(__always)
    private static func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
        let t = min(max((x - edge0) / max(edge1 - edge0, 1e-6), 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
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
}
