import Accelerate
import Foundation

public struct MaskPoint: Codable, Equatable, Sendable {
    public var x: Float
    public var y: Float

    public init(x: Float, y: Float) {
        self.x = x
        self.y = y
    }
}

public struct ManualMaskStroke: Codable, Identifiable, Equatable, Sendable {
    public enum Kind: String, Codable, CaseIterable, Sendable {
        case brush
        case eraser
        case spotHeal
        case hairTrace
    }

    public let id: UUID
    public var kind: Kind
    public var points: [MaskPoint]
    public var radius: Float
    public var hardness: Float

    public init(
        id: UUID = UUID(),
        kind: Kind,
        points: [MaskPoint],
        radius: Float = 6.0,
        hardness: Float = 0.85
    ) {
        self.id = id
        self.kind = kind
        self.points = points
        self.radius = radius
        self.hardness = hardness
    }
}

public enum FeatherMode: String, Codable, CaseIterable, Sendable {
    case cosine
    case gaussian
}

public struct ProcessedROIMask: Sendable {
    public let rect: PixelRect
    /// Expanded binary defect mask in local `rect` coordinates.
    public let binaryMask: BitMask
    /// Smooth Float32 alpha in [0, 1] (`1.0` inside core, smooth falloff over `featherRadius`, strictly `0.0` outside).
    public let featherAlpha: [Float]

    public init(rect: PixelRect, binaryMask: BitMask, featherAlpha: [Float]) {
        self.rect = rect
        self.binaryMask = binaryMask
        self.featherAlpha = featherAlpha
    }
}

/// Handles per-defect morphological dilation, exact Euclidean distance feathering,
/// manual brush/eraser/spot-heal/hair-trace strokes, and global changed-mask merging.
public enum MaskProcessor: Sendable {

    // MARK: - ROI & Global Mask Construction

    /// Builds a padded ROI mask and smooth `featherAlpha` array for a `DefectCandidate`,
    /// ready to pass to an inpainter and `ImageBuffer16.applyRestoredROI`.
    public static func buildCandidateROIMask(
        candidate: DefectCandidate,
        imageWidth: Int,
        imageHeight: Int,
        maskExpansion: Int = 1,
        featherRadius: Float = 1.75,
        roiPadding: Int = 16,
        featherMode: FeatherMode = .cosine,
        eraserMask: BitMask? = nil
    ) -> ProcessedROIMask {
        buildROIMask(
            localMask: candidate.localMask,
            bounds: candidate.bounds,
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            maskExpansion: maskExpansion,
            featherRadius: featherRadius,
            roiPadding: roiPadding,
            featherMode: featherMode,
            eraserMask: eraserMask
        )
    }

    /// Builds a padded ROI mask and smooth `featherAlpha` array from any local `BitMask` and global `bounds`.
    public static func buildROIMask(
        localMask: BitMask,
        bounds: PixelRect,
        imageWidth: Int,
        imageHeight: Int,
        maskExpansion: Int = 1,
        featherRadius: Float = 1.75,
        roiPadding: Int = 16,
        featherMode: FeatherMode = .cosine,
        eraserMask: BitMask? = nil
    ) -> ProcessedROIMask {
        let exp = max(0, maskExpansion)
        let fRad = max(0.0, featherRadius)
        let pad = exp + Int(ceil(fRad)) + max(2, roiPadding)
        let roiRect = bounds.expanded(by: pad, clampedToWidth: imageWidth, height: imageHeight)

        guard !roiRect.isEmpty else {
            return ProcessedROIMask(
                rect: .zero,
                binaryMask: BitMask(width: 0, height: 0),
                featherAlpha: []
            )
        }

        var coreMask = BitMask(width: roiRect.width, height: roiRect.height)
        coreMask.union(
            localMask,
            offsetX: bounds.x - roiRect.x,
            offsetY: bounds.y - roiRect.y
        )

        if exp > 0 {
            coreMask = dilateMask(coreMask, radius: exp)
        }

        if let eraserMask, eraserMask.width == imageWidth, eraserMask.height == imageHeight {
            for ly in 0..<roiRect.height {
                let gy = roiRect.y + ly
                for lx in 0..<roiRect.width where coreMask[lx, ly] {
                    let gx = roiRect.x + lx
                    if eraserMask[gx, gy] {
                        coreMask.set(lx, ly, false)
                    }
                }
            }
        }

        let alpha = computeFeatherAlpha(coreMask: coreMask, featherRadius: fRad, mode: featherMode)
        var effectiveBinary = coreMask
        if fRad > 0 {
            for ly in 0..<roiRect.height {
                let row = ly * roiRect.width
                for lx in 0..<roiRect.width {
                    if alpha[row + lx] > 0.0 {
                        effectiveBinary.set(lx, ly, true)
                    }
                }
            }
        }

        return ProcessedROIMask(
            rect: roiRect,
            binaryMask: effectiveBinary,
            featherAlpha: alpha
        )
    }

    /// Merges enabled defect masks (dilated by `maskExpansion`) with manual `brushMask` and `eraserMask`
    /// into a single full-resolution `BitMask`.
    public static func buildMergedMask(
        candidates: [DefectCandidate],
        imageWidth: Int,
        imageHeight: Int,
        includeUncertain: Bool = false,
        maskExpansion: Int = 1,
        brushMask: BitMask? = nil,
        eraserMask: BitMask? = nil
    ) -> BitMask {
        var merged = BitMask(width: imageWidth, height: imageHeight)
        let exp = max(0, maskExpansion)

        for candidate in candidates where candidate.isEnabled {
            if candidate.tier == .uncertain && !includeUncertain {
                continue
            }
            if exp == 0 {
                merged.union(candidate.localMask, offsetX: candidate.bounds.x, offsetY: candidate.bounds.y)
            } else {
                let paddedRect = candidate.bounds.expanded(by: exp, clampedToWidth: imageWidth, height: imageHeight)
                var local = BitMask(width: paddedRect.width, height: paddedRect.height)
                local.union(
                    candidate.localMask,
                    offsetX: candidate.bounds.x - paddedRect.x,
                    offsetY: candidate.bounds.y - paddedRect.y
                )
                let dilated = dilateMask(local, radius: exp)
                merged.union(dilated, offsetX: paddedRect.x, offsetY: paddedRect.y)
            }
        }

        if let brushMask, brushMask.width == imageWidth, brushMask.height == imageHeight {
            merged.union(brushMask)
        }

        if let eraserMask, eraserMask.width == imageWidth, eraserMask.height == imageHeight {
            for y in 0..<imageHeight {
                for x in 0..<imageWidth where eraserMask[x, y] {
                    merged.set(x, y, false)
                }
            }
        }

        return merged
    }

    // MARK: - Morphological Dilation & Exact Euclidean Feathering

    public static func dilateMask(_ mask: BitMask, radius: Int) -> BitMask {
        guard radius > 0, mask.width > 0, mask.height > 0 else { return mask }
        let distSq = euclideanSquaredDistanceTransform(mask: mask)
        let maxDistSq = Float(radius * radius) + 0.25
        var out = BitMask(width: mask.width, height: mask.height)
        for y in 0..<mask.height {
            let row = y * mask.width
            for x in 0..<mask.width {
                if distSq[row + x] <= maxDistSq {
                    out.set(x, y, true)
                }
            }
        }
        return out
    }

    /// Computes exact Euclidean feather alpha in [0, 1] (`1.0` inside `coreMask`,
    /// smooth falloff over `featherRadius`, strictly `0.0` beyond `featherRadius`).
    public static func computeFeatherAlpha(
        coreMask: BitMask,
        featherRadius: Float,
        mode: FeatherMode = .cosine
    ) -> [Float] {
        let w = coreMask.width
        let h = coreMask.height
        let count = w * h
        guard count > 0 else { return [] }

        var alpha = [Float](repeating: 0, count: count)
        if featherRadius <= 0.01 {
            for y in 0..<h {
                let row = y * w
                for x in 0..<w where coreMask[x, y] {
                    alpha[row + x] = 1.0
                }
            }
            return alpha
        }

        let distSq = euclideanSquaredDistanceTransform(mask: coreMask)
        let rSq = featherRadius * featherRadius

        switch mode {
        case .cosine:
            let invR = Float.pi / featherRadius
            for i in 0..<count {
                let d2 = distSq[i]
                if d2 <= 0.0 {
                    alpha[i] = 1.0
                } else if d2 < rSq {
                    let d = sqrt(d2)
                    alpha[i] = 0.5 * (1.0 + cos(invR * d))
                } else {
                    alpha[i] = 0.0
                }
            }
        case .gaussian:
            let sigma = max(featherRadius * 0.42, 0.25)
            let inv2s2 = 1.0 / (2.0 * sigma * sigma)
            let edgeVal = exp(-rSq * inv2s2)
            let invSpan = 1.0 / max(1.0 - edgeVal, 1e-5)
            for i in 0..<count {
                let d2 = distSq[i]
                if d2 <= 0.0 {
                    alpha[i] = 1.0
                } else if d2 < rSq {
                    let g = exp(-d2 * inv2s2)
                    alpha[i] = min(1.0, max(0.0, (g - edgeVal) * invSpan))
                } else {
                    alpha[i] = 0.0
                }
            }
        }
        return alpha
    }

    /// Felzenszwalb & Huttenlocher O(N) exact 2D squared Euclidean distance transform.
    private static func euclideanSquaredDistanceTransform(mask: BitMask) -> [Float] {
        let w = mask.width
        let h = mask.height
        let count = w * h
        let inf: Float = 1e12
        var f = [Float](repeating: inf, count: count)

        var anySet = false
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where mask[x, y] {
                f[row + x] = 0.0
                anySet = true
            }
        }
        guard anySet else { return f }

        let maxDim = max(w, h)
        var v = [Int](repeating: 0, count: maxDim)
        var z = [Float](repeating: 0, count: maxDim + 1)
        var lineIn = [Float](repeating: 0, count: maxDim)
        var lineOut = [Float](repeating: 0, count: maxDim)

        // Vertical pass
        for x in 0..<w {
            for y in 0..<h {
                lineIn[y] = f[y * w + x]
            }
            edt1D(f: lineIn, n: h, d: &lineOut, v: &v, z: &z)
            for y in 0..<h {
                f[y * w + x] = lineOut[y]
            }
        }

        // Horizontal pass
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                lineIn[x] = f[row + x]
            }
            edt1D(f: lineIn, n: w, d: &lineOut, v: &v, z: &z)
            for x in 0..<w {
                f[row + x] = lineOut[x]
            }
        }

        return f
    }

    private static func edt1D(
        f: [Float],
        n: Int,
        d: inout [Float],
        v: inout [Int],
        z: inout [Float]
    ) {
        var k = 0
        v[0] = 0
        z[0] = -Float.greatestFiniteMagnitude
        z[1] = Float.greatestFiniteMagnitude

        for q in 1..<n {
            var s: Float
            while true {
                let vk = v[k]
                let fq = f[q] + Float(q * q)
                let fv = f[vk] + Float(vk * vk)
                s = (fq - fv) / Float(2 * (q - vk))
                if s <= z[k] {
                    k -= 1
                    if k < 0 {
                        k = 0
                        break
                    }
                } else {
                    break
                }
            }
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = Float.greatestFiniteMagnitude
        }

        k = 0
        for q in 0..<n {
            while z[k + 1] < Float(q) {
                k += 1
            }
            let diff = Float(q - v[k])
            d[q] = diff * diff + f[v[k]]
        }
    }

    // MARK: - Manual Brush, Eraser, Spot-Heal & Hair-Trace

    @discardableResult
    public static func rasterizeBrushStroke(
        points: [MaskPoint],
        radius: Float,
        width: Int,
        height: Int,
        into mask: inout BitMask
    ) -> PixelRect {
        paintCapsuleChain(points: points, radius: radius, width: width, height: height, value: true, into: &mask)
    }

    @discardableResult
    public static func rasterizeEraserStroke(
        points: [MaskPoint],
        radius: Float,
        width: Int,
        height: Int,
        from mask: inout BitMask
    ) -> PixelRect {
        paintCapsuleChain(points: points, radius: radius, width: width, height: height, value: false, into: &mask)
    }

    private static func paintCapsuleChain(
        points: [MaskPoint],
        radius: Float,
        width: Int,
        height: Int,
        value: Bool,
        into mask: inout BitMask
    ) -> PixelRect {
        guard !points.isEmpty, width > 0, height > 0 else { return .zero }
        let r = max(0.5, radius)
        let rSq = r * r
        let pad = Int(ceil(r)) + 1

        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1

        for i in 0..<points.count {
            let p0 = points[i]
            let p1 = i + 1 < points.count ? points[i + 1] : p0

            let x0 = max(0, Int(floor(min(p0.x, p1.x))) - pad)
            let x1 = min(width - 1, Int(ceil(max(p0.x, p1.x))) + pad)
            let y0 = max(0, Int(floor(min(p0.y, p1.y))) - pad)
            let y1 = min(height - 1, Int(ceil(max(p0.y, p1.y))) + pad)
            guard x1 >= x0, y1 >= y0 else { continue }

            let segX = p1.x - p0.x
            let segY = p1.y - p0.y
            let segLenSq = segX * segX + segY * segY

            for y in y0...y1 {
                let fy = Float(y)
                for x in x0...x1 {
                    let fx = Float(x)
                    let dx = fx - p0.x
                    let dy = fy - p0.y
                    let t: Float
                    if segLenSq > 1e-6 {
                        t = min(max((dx * segX + dy * segY) / segLenSq, 0.0), 1.0)
                    } else {
                        t = 0.0
                    }
                    let px = dx - t * segX
                    let py = dy - t * segY
                    if px * px + py * py <= rSq {
                        mask.set(x, y, value)
                        if x < minX { minX = x }
                        if x > maxX { maxX = x }
                        if y < minY { minY = y }
                        if y > maxY { maxY = y }
                    }
                }
            }
        }

        guard maxX >= minX, maxY >= minY else { return .zero }
        return PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    /// Auto local speck thresholding around a user click point for interactive spot-healing.
    public static func spotHealMask(
        in buffer: ImageBuffer16,
        center: MaskPoint,
        searchRadius: Float = 24.0,
        sensitivity: Float = 0.65
    ) -> (rect: PixelRect, localMask: BitMask, defectType: DefectType) {
        let r = max(6, Int(ceil(searchRadius)))
        let roiRect = PixelRect(
            x: Int(center.x.rounded()) - r,
            y: Int(center.y.rounded()) - r,
            width: r * 2 + 1,
            height: r * 2 + 1
        ).clamped(toWidth: buffer.width, height: buffer.height)

        guard !roiRect.isEmpty else {
            return (.zero, BitMask(width: 0, height: 0), .brightDust)
        }

        let w = roiRect.width
        let h = roiRect.height
        let (luma, _) = MorphologyEngine.extractLuminanceAndChroma(from: buffer, rect: roiRect)

        let topHatRadius = max(3, min(14, r / 2))
        let wth = MorphologyEngine.whiteTopHat(luma, width: w, height: h, radius: topHatRadius, usePyramidForLargeRadii: false)
        let bth = MorphologyEngine.blackTopHat(luma, width: w, height: h, radius: topHatRadius, usePyramidForLargeRadii: false)

        let zw = MorphologyEngine.robustZScore(wth, width: w, height: h, windowRadius: max(6, r / 2), sigmaFloor: 0.004)
        let zb = MorphologyEngine.robustZScore(bth, width: w, height: h, windowRadius: max(6, r / 2), sigmaFloor: 0.004)

        let lxCenter = min(max(Int(center.x.rounded()) - roiRect.x, 0), w - 1)
        let lyCenter = min(max(Int(center.y.rounded()) - roiRect.y, 0), h - 1)

        // Find strongest anomaly near click within 4px
        var bestIdx = lyCenter * w + lxCenter
        var bestScore: Float = -1
        var isBright = true
        for dy in -4...4 {
            let ny = lyCenter + dy
            guard ny >= 0, ny < h else { continue }
            for dx in -4...4 {
                let nx = lxCenter + dx
                guard nx >= 0, nx < w else { continue }
                let idx = ny * w + nx
                if zw[idx] > bestScore {
                    bestScore = zw[idx]
                    bestIdx = idx
                    isBright = true
                }
                if zb[idx] > bestScore {
                    bestScore = zb[idx]
                    bestIdx = idx
                    isBright = false
                }
            }
        }

        let zMap = isBright ? zw : zb
        let thresh = max(1.8, 3.6 - 1.8 * min(max(sensitivity, 0.0), 1.0))

        var mask = BitMask(width: w, height: h)
        if bestScore >= thresh {
            // Flood-fill 8-connected speck from peak
            var visited = [UInt8](repeating: 0, count: w * h)
            var queue = [bestIdx]
            visited[bestIdx] = 1
            var head = 0
            let lowThresh = thresh * 0.65
            let maxRadiusSq = Float(r * r)

            while head < queue.count {
                let cur = queue[head]
                head += 1
                let cx = cur % w
                let cy = cur / w
                mask.set(cx, cy, true)

                for dy in -1...1 {
                    let ny = cy + dy
                    guard ny >= 0, ny < h else { continue }
                    for dx in -1...1 {
                        let nx = cx + dx
                        guard nx >= 0, nx < w else { continue }
                        let nIdx = ny * w + nx
                        guard visited[nIdx] == 0 else { continue }
                        let distSq = Float((nx - lxCenter) * (nx - lxCenter) + (ny - lyCenter) * (ny - lyCenter))
                        if distSq <= maxRadiusSq && zMap[nIdx] >= lowThresh {
                            visited[nIdx] = 1
                            queue.append(nIdx)
                        }
                    }
                }
            }
        }

        // Fallback to compact circular speck at click if no automatic peak crossed threshold
        if mask.isEmpty {
            let fallbackR = max(2, min(6, r / 4))
            for dy in -fallbackR...fallbackR {
                let ny = lyCenter + dy
                guard ny >= 0, ny < h else { continue }
                for dx in -fallbackR...fallbackR where dx * dx + dy * dy <= fallbackR * fallbackR {
                    let nx = lxCenter + dx
                    if nx >= 0, nx < w {
                        mask.set(nx, ny, true)
                    }
                }
            }
        }

        guard let tight = mask.boundingRect() else {
            return (.zero, BitMask(width: 0, height: 0), isBright ? .brightDust : .darkDust)
        }

        var cropped = BitMask(width: tight.width, height: tight.height)
        for y in 0..<tight.height {
            for x in 0..<tight.width where mask[tight.x + x, tight.y + y] {
                cropped.set(x, y, true)
            }
        }

        let globalRect = PixelRect(
            x: roiRect.x + tight.x,
            y: roiRect.y + tight.y,
            width: tight.width,
            height: tight.height
        )
        return (globalRect, cropped, isBright ? .brightDust : .darkDust)
    }

    /// Ridge-snapped hair-trace stroke: snaps a user guide polyline onto the strongest
    /// local bright/dark curvilinear ridge within `snapRadius`.
    public static func hairTraceMask(
        in buffer: ImageBuffer16,
        guidePoints: [MaskPoint],
        brushWidth: Float = 2.5,
        snapRadius: Float = 6.0
    ) -> (rect: PixelRect, localMask: BitMask) {
        guard !guidePoints.isEmpty, buffer.width > 0, buffer.height > 0 else {
            return (.zero, BitMask(width: 0, height: 0))
        }

        var minX = Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude
        for pt in guidePoints {
            minX = min(minX, pt.x)
            minY = min(minY, pt.y)
            maxX = max(maxX, pt.x)
            maxY = max(maxY, pt.y)
        }

        let pad = Int(ceil(snapRadius + brushWidth)) + 10
        let roiRect = PixelRect(
            x: Int(floor(minX)) - pad,
            y: Int(floor(minY)) - pad,
            width: Int(ceil(maxX - minX)) + pad * 2 + 1,
            height: Int(ceil(maxY - minY)) + pad * 2 + 1
        ).clamped(toWidth: buffer.width, height: buffer.height)

        guard !roiRect.isEmpty else {
            return (.zero, BitMask(width: 0, height: 0))
        }

        let (luma, _) = MorphologyEngine.extractLuminanceAndChroma(from: buffer, rect: roiRect)
        let hair = HairDetector.detect(
            luma: luma,
            width: roiRect.width,
            height: roiRect.height,
            scales: [1.0, 2.0],
            sensitivity: 0.75
        )

        // Resample guide points every ~1.5 px and snap perpendicularly to the strongest ridge peak
        var snapped: [MaskPoint] = []
        let w = roiRect.width
        let h = roiRect.height
        let sRad = max(0.0, snapRadius)

        for i in 0..<guidePoints.count {
            let p0 = guidePoints[i]
            let p1 = i + 1 < guidePoints.count ? guidePoints[i + 1] : p0
            let dx = p1.x - p0.x
            let dy = p1.y - p0.y
            let dist = hypot(dx, dy)
            let steps = max(1, Int(ceil(dist / 1.5)))
            let nx = dist > 1e-4 ? -dy / dist : 0.0
            let ny = dist > 1e-4 ? dx / dist : 1.0

            for s in 0...steps {
                let t = Float(s) / Float(steps)
                let gx = p0.x + t * dx
                let gy = p0.y + t * dy
                let lx = gx - Float(roiRect.x)
                let ly = gy - Float(roiRect.y)

                var bestX = lx
                var bestY = ly
                var bestScore: Float = 1.2 // require meaningful ridge to pull off guide
                let searchSteps = Int(ceil(sRad * 2.0))
                if searchSteps > 0 {
                    for k in -searchSteps...searchSteps {
                        let off = Float(k) * 0.5
                        let cx = Int((lx + off * nx).rounded())
                        let cy = Int((ly + off * ny).rounded())
                        guard cx >= 0, cx < w, cy >= 0, cy < h else { continue }
                        let score = hair.ridgeStrength[cy * w + cx] - 0.12 * abs(off)
                        if score > bestScore {
                            bestScore = score
                            bestX = Float(cx)
                            bestY = Float(cy)
                        }
                    }
                }
                snapped.append(MaskPoint(x: bestX, y: bestY))
            }
        }

        var localMask = BitMask(width: w, height: h)
        let halfW = max(0.75, brushWidth * 0.5)
        _ = paintCapsuleChain(points: snapped, radius: halfW, width: w, height: h, value: true, into: &localMask)

        guard let tight = localMask.boundingRect() else {
            return (.zero, BitMask(width: 0, height: 0))
        }
        var cropped = BitMask(width: tight.width, height: tight.height)
        for y in 0..<tight.height {
            for x in 0..<tight.width where localMask[tight.x + x, tight.y + y] {
                cropped.set(x, y, true)
            }
        }
        let globalRect = PixelRect(
            x: roiRect.x + tight.x,
            y: roiRect.y + tight.y,
            width: tight.width,
            height: tight.height
        )
        return (globalRect, cropped)
    }
}
