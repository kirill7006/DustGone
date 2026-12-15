import Accelerate
import Foundation

/// Output of `HairMaskRefiner.refineHairMask`, capturing true filament width (including
/// defocused PSF skirts) and any parallel one-sided drop shadow without expanding across
/// structural edges, text shields, or unrelated defects.
public struct HairMaskRefinementResult: Sendable {
    public let rect: PixelRect
    public let coreMask: BitMask
    public let coreBoolMask: [Bool]
    public let addedWidthPixels: Int
    public let addedShadowPixels: Int
    public let estimatedHalfWidth: Float
    public let hasShadowSkirt: Bool

    public init(
        rect: PixelRect,
        coreMask: BitMask,
        coreBoolMask: [Bool],
        addedWidthPixels: Int,
        addedShadowPixels: Int,
        estimatedHalfWidth: Float,
        hasShadowSkirt: Bool
    ) {
        self.rect = rect
        self.coreMask = coreMask
        self.coreBoolMask = coreBoolMask
        self.addedWidthPixels = addedWidthPixels
        self.addedShadowPixels = addedShadowPixels
        self.estimatedHalfWidth = estimatedHalfWidth
        self.hasShadowSkirt = hasShadowSkirt
    }
}

/// Refines linear/curved hair and lint masks orthogonally along the local filament spine,
/// captures parallel opposite-polarity drop shadows, and bridges collinear broken segments.
public enum HairMaskRefiner: Sendable {

    // MARK: - Orthogonal Width & Parallel Drop-Shadow Refinement

    public static func refineHairMask(
        roi: PlanarFloatROI,
        targetMask: [Bool],
        otherDefectsMask: [Bool]? = nil,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil,
        localDefocusSigma: Float? = nil,
        isPeriodicSurface: Bool = false,
        settings: RetouchSettings = RetouchSettings()
    ) -> HairMaskRefinementResult {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = roi.rect.area

        guard w > 0, h > 0, count > 0, targetMask.count == count else {
            return HairMaskRefinementResult(
                rect: roi.rect,
                coreMask: BitMask(width: max(0, w), height: max(0, h)),
                coreBoolMask: [Bool](repeating: false, count: max(0, count)),
                addedWidthPixels: 0,
                addedShadowPixels: 0,
                estimatedHalfWidth: 0,
                hasShadowSkirt: false
            )
        }

        var coreBool = [Bool](repeating: false, count: count)
        var coreBitMask = BitMask(width: w, height: h)
        var corePixels: [Int] = []
        corePixels.reserveCapacity(256)

        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                if targetMask[idx] {
                    coreBool[idx] = true
                    coreBitMask.set(x, y, true)
                    corePixels.append(idx)
                }
            }
        }

        guard !corePixels.isEmpty else {
            return HairMaskRefinementResult(
                rect: roi.rect,
                coreMask: coreBitMask,
                coreBoolMask: coreBool,
                addedWidthPixels: 0,
                addedShadowPixels: 0,
                estimatedHalfWidth: 0,
                hasShadowSkirt: false
            )
        }

        let luma = MorphologyEngine.extractLuminance(from: roi)
        let resolvedEdge: [Float]
        let resolvedText: [Float]
        if let edgeShield, edgeShield.count == count, let textShield, textShield.count == count {
            resolvedEdge = edgeShield
            resolvedText = textShield
        } else {
            let chroma = MorphologyEngine.extractChroma(from: roi)
            let maps = ProtectionMaps.compute(luma: luma, chroma: chroma, width: w, height: h, settings: settings)
            resolvedEdge = (edgeShield?.count == count) ? edgeShield! : maps.edgeShield
            resolvedText = (textShield?.count == count) ? textShield! : maps.textShield
        }

        var blocked = [Bool](repeating: false, count: count)
        for i in 0..<count {
            if !coreBool[i] {
                let other = (otherDefectsMask != nil && i < otherDefectsMask!.count && otherDefectsMask![i])
                if other || resolvedEdge[i] > 0.45 || resolvedText[i] > 0.40 {
                    blocked[i] = true
                }
            }
        }

        // Fit clean background plane and background MAD sigma from annulus outside hair+shadow corridor.
        let distSq = MaskProcessor.euclideanSquaredDistanceTransform(mask: coreBitMask)
        var bgSamplesX: [Float] = []
        var bgSamplesY: [Float] = []
        var bgSamplesL: [Float] = []
        bgSamplesX.reserveCapacity(256)
        bgSamplesY.reserveCapacity(256)
        bgSamplesL.reserveCapacity(256)

        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                guard !coreBool[idx], !blocked[idx] else { continue }
                let d2 = distSq[idx]
                if d2 >= 49.0 && d2 <= 256.0 { // distance 7...16 px
                    bgSamplesX.append(Float(x))
                    bgSamplesY.append(Float(y))
                    bgSamplesL.append(luma[idx])
                }
            }
        }
        if bgSamplesL.count < 12 {
            bgSamplesX.removeAll(keepingCapacity: true)
            bgSamplesY.removeAll(keepingCapacity: true)
            bgSamplesL.removeAll(keepingCapacity: true)
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    let idx = row + x
                    guard !coreBool[idx], !blocked[idx] else { continue }
                    let d2 = distSq[idx]
                    if d2 >= 16.0 {
                        bgSamplesX.append(Float(x))
                        bgSamplesY.append(Float(y))
                        bgSamplesL.append(luma[idx])
                    }
                }
            }
        }

        let bgPlane = fitRobustBackgroundPlane(
            xs: bgSamplesX,
            ys: bgSamplesY,
            ls: bgSamplesL,
            width: w,
            height: h,
            fallbackLuma: luma
        )

        var bgResiduals: [Float] = []
        bgResiduals.reserveCapacity(bgSamplesL.count)
        for k in 0..<bgSamplesL.count {
            let ix = Int(bgSamplesX[k])
            let iy = Int(bgSamplesY[k])
            let bVal = bgPlane.eval(x: Float(ix), y: Float(iy))
            bgResiduals.append(abs(bgSamplesL[k] - bVal))
        }
        bgResiduals.sort()
        let mad = bgResiduals.isEmpty ? 0.005 : bgResiduals[bgResiduals.count / 2]
        let sigmaBg = max(0.003, mad * 1.4826)

        // Determine dominant core polarity (+1 bright hair, -1 dark hair)
        var signedSum: Double = 0
        var coreAbsVals: [Float] = []
        coreAbsVals.reserveCapacity(corePixels.count)
        for idx in corePixels {
            let x = Float(idx % w)
            let y = Float(idx / w)
            let dl = luma[idx] - bgPlane.eval(x: x, y: y)
            signedSum += Double(dl)
            coreAbsVals.append(abs(dl))
        }
        coreAbsVals.sort()
        let p75CoreContrast = coreAbsVals.isEmpty ? 0.05 : coreAbsVals[min(coreAbsVals.count - 1, (coreAbsVals.count * 3) / 4)]
        let coreSign: Float = signedSum >= 0 ? 1.0 : -1.0

        // Compute local unit normal (nx, ny) at each core pixel via 9x9 mask second-moment PCA.
        var normals = [(nx: Float, ny: Float)](repeating: (0, 1), count: corePixels.count)
        let globalNormal = computeGlobalNormal(pixels: corePixels, width: w)
        for (i, idx) in corePixels.enumerated() {
            normals[i] = computeLocalNormal(
                cx: idx % w,
                cy: idx / w,
                coreBool: coreBool,
                width: w,
                height: h,
                fallback: globalNormal
            )
        }

        // Helper to estimate local background strictly from clean far-normal pixels along +/- normal.
        func localNormalBaseline(fx: Float, fy: Float, nx: Float, ny: Float) -> Float {
            var sum: Float = 0
            var cnt: Int = 0
            for side: Float in [-1.0, 1.0] {
                for step in 8...13 {
                    let sx = Int((fx + side * Float(step) * nx).rounded())
                    let sy = Int((fy + side * Float(step) * ny).rounded())
                    guard sx >= 0, sx < w, sy >= 0, sy < h else { continue }
                    let sIdx = sy * w + sx
                    guard !coreBool[sIdx], !blocked[sIdx] else { continue }
                    sum += luma[sIdx]
                    cnt += 1
                }
            }
            if cnt >= 3 {
                return sum / Float(cnt)
            }
            return bgPlane.eval(x: fx, y: fy)
        }

        // Phase 1: Orthogonal Same-Polarity Width & PSF Skirt Capture
        let excessBlur = max(0.0, (localDefocusSigma ?? 0.0) - 1.0)
        let maxWidthStep = min(8, 3 + Int(ceil(1.6 * excessBlur)))
        let widthThresh: Float = isPeriodicSurface
            ? max(2.6 * sigmaBg, max(0.015, 0.06 * p75CoreContrast))
            : max(2.0 * sigmaBg, max(0.008, 0.03 * p75CoreContrast))

        var widthAdded = [Bool](repeating: false, count: count)
        for (i, idx) in corePixels.enumerated() {
            let cx = Float(idx % w)
            let cy = Float(idx / w)
            let (nx, ny) = normals[i]
            let localBg = isPeriodicSurface
                ? bgPlane.eval(x: cx, y: cy)
                : localNormalBaseline(fx: cx, fy: cy, nx: nx, ny: ny)

            for side: Float in [-1.0, 1.0] {
                for step in 1...maxWidthStep {
                    let sx = Int((cx + side * Float(step) * nx).rounded())
                    let sy = Int((cy + side * Float(step) * ny).rounded())
                    guard sx >= 0, sx < w, sy >= 0, sy < h else { break }
                    let sIdx = sy * w + sx
                    if coreBool[sIdx] { continue }
                    if blocked[sIdx] { break }
                    let samePol = coreSign * (luma[sIdx] - localBg)
                    if samePol >= widthThresh {
                        widthAdded[sIdx] = true
                    } else {
                        break
                    }
                }
            }
        }

        var addedWidthCount = 0
        for i in 0..<count where widthAdded[i] && !coreBool[i] {
            coreBool[i] = true
            coreBitMask.set(i % w, i / w, true)
            corePixels.append(i)
            addedWidthCount += 1
        }

        // Recompute normals on width-refined core for shadow-band sweep.
        var refinedNormals = [(nx: Float, ny: Float)](repeating: globalNormal, count: corePixels.count)
        for (i, idx) in corePixels.enumerated() {
            refinedNormals[i] = computeLocalNormal(
                cx: idx % w,
                cy: idx / w,
                coreBool: coreBool,
                width: w,
                height: h,
                fallback: globalNormal
            )
        }

        // Phase 2: One-Sided Parallel Opposite-Polarity Drop-Shadow Capture
        // Ensure a consistent global normal orientation (anchor +/- to globalNormal) so side +1 vs -1
        // doesn't flip arbitrarily along curved strands.
        let maxShadowDist = isPeriodicSurface ? 4 : 6
        let shadowProbeThresh: Float = isPeriodicSurface
            ? max(2.8 * sigmaBg, 0.022)
            : max(2.2 * sigmaBg, 0.015)

        var plusOppHits = 0
        var minusOppHits = 0
        var plusOppSum: Float = 0
        var minusOppSum: Float = 0
        var validProbeSteps = 0

        for (i, idx) in corePixels.enumerated() {
            let cx = Float(idx % w)
            let cy = Float(idx / w)
            var (nx, ny) = refinedNormals[i]
            if nx * globalNormal.nx + ny * globalNormal.ny < 0 {
                nx = -nx
                ny = -ny
            }
            refinedNormals[i] = (nx, ny)

            let localBg = isPeriodicSurface
                ? bgPlane.eval(x: cx, y: cy)
                : localNormalBaseline(fx: cx, fy: cy, nx: nx, ny: ny)

            var bestPlusOpp: Float = 0
            var bestMinusOpp: Float = 0
            for step in 1...maxShadowDist {
                let px = Int((cx + Float(step) * nx).rounded())
                let py = Int((cy + Float(step) * ny).rounded())
                if px >= 0, px < w, py >= 0, py < h {
                    let pIdx = py * w + px
                    if !coreBool[pIdx] && !blocked[pIdx] {
                        let opp = -coreSign * (luma[pIdx] - localBg)
                        if opp > bestPlusOpp { bestPlusOpp = opp }
                    }
                }
                let mx = Int((cx - Float(step) * nx).rounded())
                let my = Int((cy - Float(step) * ny).rounded())
                if mx >= 0, mx < w, my >= 0, my < h {
                    let mIdx = my * w + mx
                    if !coreBool[mIdx] && !blocked[mIdx] {
                        let opp = -coreSign * (luma[mIdx] - localBg)
                        if opp > bestMinusOpp { bestMinusOpp = opp }
                    }
                }
            }

            validProbeSteps += 1
            if bestPlusOpp >= shadowProbeThresh {
                plusOppHits += 1
                plusOppSum += bestPlusOpp
            }
            if bestMinusOpp >= shadowProbeThresh {
                minusOppHits += 1
                minusOppSum += bestMinusOpp
            }
        }

        let denom = Float(max(1, validProbeSteps))
        let plusFrac = Float(plusOppHits) / denom
        let minusFrac = Float(minusOppHits) / denom
        let plusMean = plusOppHits > 0 ? (plusOppSum / Float(plusOppHits)) : 0
        let minusMean = minusOppHits > 0 ? (minusOppSum / Float(minusOppHits)) : 0

        let shadowSide: Float
        let minDomFrac: Float = isPeriodicSurface ? 0.50 : 0.30
        if plusFrac >= minDomFrac &&
            Float(plusOppHits) >= Float(minusOppHits) * 1.45 + 1.0 &&
            plusMean >= shadowProbeThresh
        {
            shadowSide = 1.0
        } else if minusFrac >= minDomFrac &&
                    Float(minusOppHits) >= Float(plusOppHits) * 1.45 + 1.0 &&
                    minusMean >= shadowProbeThresh
        {
            shadowSide = -1.0
        } else {
            shadowSide = 0.0
        }

        var addedShadowCount = 0
        if shadowSide != 0.0 {
            let shadowAcceptThresh = isPeriodicSurface
                ? max(2.2 * sigmaBg, 0.016)
                : max(1.65 * sigmaBg, 0.009)
            var shadowAdded = [Bool](repeating: false, count: count)

            for (i, idx) in corePixels.enumerated() {
                let cx = Float(idx % w)
                let cy = Float(idx / w)
                let (nx, ny) = refinedNormals[i]
                let localBg = isPeriodicSurface
                    ? bgPlane.eval(x: cx, y: cy)
                    : localNormalBaseline(fx: cx, fy: cy, nx: nx, ny: ny)

                var rayIndices: [Int] = []
                var lastConfirmedPos = -1
                rayIndices.reserveCapacity(maxShadowDist)

                for step in 1...maxShadowDist {
                    let sx = Int((cx + shadowSide * Float(step) * nx).rounded())
                    let sy = Int((cy + shadowSide * Float(step) * ny).rounded())
                    guard sx >= 0, sx < w, sy >= 0, sy < h else { break }
                    let sIdx = sy * w + sx
                    if coreBool[sIdx] {
                        lastConfirmedPos = rayIndices.count
                        rayIndices.append(-1)
                        continue
                    }
                    if blocked[sIdx] { break }

                    let opp = -coreSign * (luma[sIdx] - localBg)
                    rayIndices.append(sIdx)
                    if opp >= shadowAcceptThresh {
                        lastConfirmedPos = rayIndices.count - 1
                    } else if rayIndices.count - lastConfirmedPos > 2 {
                        // Allow up to 2 px neutral zero-crossing transition between filament and shadow, then stop.
                        break
                    }
                }

                // Mark all pixels from core edge through the outermost confirmed shadow pixel
                // so the zero-crossing sliver between bright hair and dark shadow is never left behind.
                if lastConfirmedPos >= 0 {
                    for pos in 0...lastConfirmedPos {
                        let sIdx = rayIndices[pos]
                        if sIdx >= 0 && !coreBool[sIdx] && !blocked[sIdx] {
                            shadowAdded[sIdx] = true
                        }
                    }
                }
            }

            // Light 1-px corridor closing strictly among unblocked shadow-adjacent pixels
            var closed = shadowAdded
            for y in 1..<(h - 1) {
                let row = y * w
                for x in 1..<(w - 1) {
                    let idx = row + x
                    guard !coreBool[idx], !blocked[idx], !shadowAdded[idx] else { continue }
                    var neighbors = 0
                    for dy in -1...1 {
                        let nRow = (y + dy) * w
                        for dx in -1...1 where (dx != 0 || dy != 0) {
                            let nIdx = nRow + (x + dx)
                            if coreBool[nIdx] || shadowAdded[nIdx] {
                                neighbors += 1
                            }
                        }
                    }
                    if neighbors >= 6 {
                        closed[idx] = true
                    }
                }
            }

            for i in 0..<count where closed[i] && !coreBool[i] && !blocked[i] {
                coreBool[i] = true
                coreBitMask.set(i % w, i / w, true)
                addedShadowCount += 1
            }
        }

        let estimatedHalfWidth: Float = min(6.0, max(1.0, Float(corePixels.count) / Float(max(1, targetMask.filter { $0 }.count))))
        return HairMaskRefinementResult(
            rect: roi.rect,
            coreMask: coreBitMask,
            coreBoolMask: coreBool,
            addedWidthPixels: addedWidthCount,
            addedShadowPixels: addedShadowCount,
            estimatedHalfWidth: estimatedHalfWidth,
            hasShadowSkirt: addedShadowCount > 0
        )
    }

    // MARK: - Collinear Hair Fragment Bridging

    public static func bridgeHairFragments(
        _ candidates: [DefectCandidate],
        maxGapPx: Float = 14.0,
        maxAngleDiffDeg: Float = 28.0,
        imageWidth: Int,
        imageHeight: Int,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil
    ) -> [DefectCandidate] {
        guard candidates.count >= 2, imageWidth > 0, imageHeight > 0 else {
            return candidates
        }

        let hairIndices = candidates.indices.filter { idx in
            let c = candidates[idx]
            return c.isEnabled && (c.type == .hairOrLint || c.aspectRatio >= 3.5) && c.area >= 5
        }
        guard hairIndices.count >= 2 else { return candidates }

        struct EndpointInfo {
            let point: MaskPoint
            let outDX: Float
            let outDY: Float
        }
        struct StrandSummary {
            let index: Int
            let endpoints: [EndpointInfo]
            let halfWidth: Float
        }

        func extractEndpoints(for candidate: DefectCandidate) -> StrandSummary {
            var pts: [(x: Float, y: Float)] = []
            pts.reserveCapacity(candidate.area)
            let bx = Float(candidate.bounds.x)
            let by = Float(candidate.bounds.y)
            for ly in 0..<candidate.localMask.height {
                for lx in 0..<candidate.localMask.width where candidate.localMask[lx, ly] {
                    pts.append((bx + Float(lx), by + Float(ly)))
                }
            }
            guard !pts.isEmpty else {
                return StrandSummary(index: -1, endpoints: [], halfWidth: 1.5)
            }
            var mx: Float = 0, my: Float = 0
            for p in pts { mx += p.x; my += p.y }
            mx /= Float(pts.count)
            my /= Float(pts.count)

            var cxx: Float = 0, cxy: Float = 0, cyy: Float = 0
            for p in pts {
                let dx = p.x - mx
                let dy = p.y - my
                cxx += dx * dx
                cxy += dx * dy
                cyy += dy * dy
            }
            let phi = 0.5 * atan2f(2.0 * cxy, cxx - cyy)
            let ux = cosf(phi)
            let uy = sinf(phi)

            var minProj = Float.greatestFiniteMagnitude
            var maxProj = -Float.greatestFiniteMagnitude
            var pMin = pts[0]
            var pMax = pts[0]
            for p in pts {
                let proj = (p.x - mx) * ux + (p.y - my) * uy
                if proj < minProj { minProj = proj; pMin = p }
                if proj > maxProj { maxProj = proj; pMax = p }
            }

            func localOutwardTangent(near endPt: (x: Float, y: Float), fallbackDX: Float, fallbackDY: Float) -> (Float, Float) {
                var innerX: Float = 0, innerY: Float = 0
                var innerCnt: Float = 0
                var endX: Float = 0, endY: Float = 0
                var endCnt: Float = 0
                for p in pts {
                    let d = hypot(p.x - endPt.x, p.y - endPt.y)
                    if d <= 3.0 {
                        endX += p.x; endY += p.y; endCnt += 1
                    } else if d <= 10.0 {
                        innerX += p.x; innerY += p.y; innerCnt += 1
                    }
                }
                if innerCnt >= 1 && endCnt >= 1 {
                    let vx = (endX / endCnt) - (innerX / innerCnt)
                    let vy = (endY / endCnt) - (innerY / innerCnt)
                    let mag = hypot(vx, vy)
                    if mag > 1e-3 {
                        return (vx / mag, vy / mag)
                    }
                }
                return (fallbackDX, fallbackDY)
            }

            let tMin = localOutwardTangent(near: pMin, fallbackDX: -ux, fallbackDY: -uy)
            let tMax = localOutwardTangent(near: pMax, fallbackDX: ux, fallbackDY: uy)
            let span = max(1.0, maxProj - minProj)
            let estHalfW = min(3.5, max(1.0, Float(pts.count) / (2.0 * span)))

            return StrandSummary(
                index: -1,
                endpoints: [
                    EndpointInfo(point: MaskPoint(x: pMin.x, y: pMin.y), outDX: tMin.0, outDY: tMin.1),
                    EndpointInfo(point: MaskPoint(x: pMax.x, y: pMax.y), outDX: tMax.0, outDY: tMax.1)
                ],
                halfWidth: estHalfW
            )
        }

        let cosLimit = cosf(maxAngleDiffDeg * Float.pi / 180.0)
        var summaries: [Int: StrandSummary] = [:]
        for idx in hairIndices {
            summaries[idx] = extractEndpoints(for: candidates[idx])
        }

        // Union-find over candidate indices
        var parent = Array(0..<candidates.count)
        func find(_ x: Int) -> Int {
            var r = x
            while parent[r] != r { r = parent[r] }
            var cur = x
            while parent[cur] != r {
                let nxt = parent[cur]
                parent[cur] = r
                cur = nxt
            }
            return r
        }

        struct BridgeEdge {
            let i: Int
            let j: Int
            let pA: MaskPoint
            let pB: MaskPoint
            let halfWidth: Float
        }
        var bridges: [BridgeEdge] = []

        func bridgeCrossesShield(_ pA: MaskPoint, _ pB: MaskPoint) -> Bool {
            guard edgeShield != nil || textShield != nil else { return false }
            let dist = hypot(pB.x - pA.x, pB.y - pA.y)
            let steps = max(2, Int(ceil(dist)))
            for s in 0...steps {
                let t = Float(s) / Float(steps)
                let gx = min(max(Int((pA.x + t * (pB.x - pA.x)).rounded()), 0), imageWidth - 1)
                let gy = min(max(Int((pA.y + t * (pB.y - pA.y)).rounded()), 0), imageHeight - 1)
                let gIdx = gy * imageWidth + gx
                if let es = edgeShield, gIdx < es.count, es[gIdx] > 0.45 {
                    return true
                }
                if let ts = textShield, gIdx < ts.count, ts[gIdx] > 0.40 {
                    return true
                }
            }
            return false
        }

        for aPos in 0..<hairIndices.count {
            let idxA = hairIndices[aPos]
            guard let sumA = summaries[idxA] else { continue }
            for bPos in (aPos + 1)..<hairIndices.count {
                let idxB = hairIndices[bPos]
                guard let sumB = summaries[idxB] else { continue }

                let expandGapBox = Int(ceil(maxGapPx)) + 2
                guard !candidates[idxA].bounds
                    .expanded(by: expandGapBox, clampedToWidth: imageWidth, height: imageHeight)
                    .intersection(candidates[idxB].bounds)
                    .isEmpty else { continue }

                var bestPair: (pA: MaskPoint, pB: MaskPoint, dist: Float)? = nil
                for eA in sumA.endpoints {
                    for eB in sumB.endpoints {
                        let vx = eB.point.x - eA.point.x
                        let vy = eB.point.y - eA.point.y
                        let d = hypot(vx, vy)
                        guard d >= 1.0 && d <= maxGapPx else { continue }
                        let gx = vx / d
                        let gy = vy / d

                        // Outward tangent of A aligns with bridge vector (A -> B),
                        // and outward tangent of B aligns with opposite bridge vector (B -> A).
                        let dotA = eA.outDX * gx + eA.outDY * gy
                        let dotB = eB.outDX * (-gx) + eB.outDY * (-gy)
                        let dotTan = abs(eA.outDX * eB.outDX + eA.outDY * eB.outDY)
                        guard dotA >= cosLimit, dotB >= cosLimit, dotTan >= cosLimit else { continue }

                        if bestPair == nil || d < bestPair!.dist {
                            bestPair = (eA.point, eB.point, d)
                        }
                    }
                }

                if let bestPair, !bridgeCrossesShield(bestPair.pA, bestPair.pB) {
                    let rA = find(idxA)
                    let rB = find(idxB)
                    if rA != rB {
                        parent[rB] = rA
                        bridges.append(BridgeEdge(
                            i: idxA,
                            j: idxB,
                            pA: bestPair.pA,
                            pB: bestPair.pB,
                            halfWidth: 0.5 * (sumA.halfWidth + sumB.halfWidth)
                        ))
                    }
                }
            }
        }

        guard !bridges.isEmpty else { return candidates }

        var groups: [Int: [Int]] = [:]
        var nonHair: [DefectCandidate] = []
        nonHair.reserveCapacity(candidates.count)
        let hairSet = Set(hairIndices)

        for idx in candidates.indices {
            if hairSet.contains(idx) {
                groups[find(idx), default: []].append(idx)
            } else {
                nonHair.append(candidates[idx])
            }
        }

        var mergedHair: [DefectCandidate] = []
        mergedHair.reserveCapacity(groups.count)

        for (_, group) in groups.sorted(by: { $0.key < $1.key }) {
            if group.count == 1 {
                mergedHair.append(candidates[group[0]])
                continue
            }

            let groupSet = Set(group)
            let groupBridges = bridges.filter { groupSet.contains($0.i) || groupSet.contains($0.j) }
            var bounds = candidates[group[0]].bounds
            for idx in group.dropFirst() {
                bounds = bounds.union(candidates[idx].bounds)
            }
            for b in groupBridges {
                let pad = Int(ceil(b.halfWidth)) + 1
                let bRect = PixelRect(
                    x: Int(floor(min(b.pA.x, b.pB.x))) - pad,
                    y: Int(floor(min(b.pA.y, b.pB.y))) - pad,
                    width: Int(ceil(abs(b.pB.x - b.pA.x))) + 2 * pad + 1,
                    height: Int(ceil(abs(b.pB.y - b.pA.y))) + 2 * pad + 1
                ).clamped(toWidth: imageWidth, height: imageHeight)
                bounds = bounds.union(bRect)
            }
            bounds = bounds.clamped(toWidth: imageWidth, height: imageHeight)

            var mask = BitMask(width: bounds.width, height: bounds.height)
            for idx in group {
                let c = candidates[idx]
                mask.union(c.localMask, offsetX: c.bounds.x - bounds.x, offsetY: c.bounds.y - bounds.y)
            }
            for b in groupBridges {
                let localPts = [
                    MaskPoint(x: b.pA.x - Float(bounds.x), y: b.pA.y - Float(bounds.y)),
                    MaskPoint(x: b.pB.x - Float(bounds.x), y: b.pB.y - Float(bounds.y))
                ]
                _ = MaskProcessor.paintCapsuleChain(
                    points: localPts,
                    radius: max(1.0, b.halfWidth),
                    width: bounds.width,
                    height: bounds.height,
                    value: true,
                    into: &mask
                )
            }

            let tight = mask.boundingRect() ?? PixelRect(x: 0, y: 0, width: bounds.width, height: bounds.height)
            var cropped = BitMask(width: tight.width, height: tight.height)
            for y in 0..<tight.height {
                for x in 0..<tight.width where mask[tight.x + x, tight.y + y] {
                    cropped.set(x, y, true)
                }
            }
            let finalBounds = PixelRect(
                x: bounds.x + tight.x,
                y: bounds.y + tight.y,
                width: tight.width,
                height: tight.height
            )

            let primary = candidates[group.max { candidates[$0].area < candidates[$1].area }!]
            var bestConf: Float = 0
            var bestSigma: Float = 0
            var bestChroma: Float = 0
            var bestClassifier: Float? = nil
            var hasConfirmed = false
            for idx in group {
                let c = candidates[idx]
                bestConf = max(bestConf, c.confidence)
                bestSigma = max(bestSigma, c.meanContrastSigma)
                bestChroma = max(bestChroma, c.chromaContrast)
                if let cs = c.classifierScore {
                    bestClassifier = max(bestClassifier ?? 0, cs)
                }
                if c.tier == .confirmed { hasConfirmed = true }
            }

            let area = cropped.setPixelCount
            let aspect = computeElongationAspect(mask: cropped)
            mergedHair.append(DefectCandidate(
                id: primary.id,
                type: .hairOrLint,
                confidence: bestConf,
                tier: hasConfirmed ? .confirmed : primary.tier,
                bounds: finalBounds,
                area: area,
                aspectRatio: max(primary.aspectRatio, aspect),
                meanContrastSigma: bestSigma,
                recommendedAlgorithm: primary.recommendedAlgorithm,
                isEnabled: true,
                localMask: cropped,
                semanticClass: .hairOrLint,
                classifierScore: bestClassifier,
                chromaContrast: bestChroma,
                isHaloRefined: false
            ))
        }

        return nonHair + mergedHair
    }

    // MARK: - Helpers

    private struct BgPlane {
        let meanX: Float
        let meanY: Float
        let c0: Float
        let cx: Float
        let cy: Float
        func eval(x: Float, y: Float) -> Float {
            c0 + cx * (x - meanX) + cy * (y - meanY)
        }
    }

    private static func fitRobustBackgroundPlane(
        xs: [Float],
        ys: [Float],
        ls: [Float],
        width: Int,
        height: Int,
        fallbackLuma: [Float]
    ) -> BgPlane {
        guard !ls.isEmpty else {
            let mid = fallbackLuma.isEmpty ? 0.35 : fallbackLuma[(height / 2) * width + (width / 2)]
            return BgPlane(meanX: Float(width) * 0.5, meanY: Float(height) * 0.5, c0: mid, cx: 0, cy: 0)
        }
        var sumX: Double = 0, sumY: Double = 0, sumL: Double = 0
        for i in 0..<ls.count {
            sumX += Double(xs[i])
            sumY += Double(ys[i])
            sumL += Double(ls[i])
        }
        let n = Double(ls.count)
        let mx = Float(sumX / n)
        let my = Float(sumY / n)
        let mL = Float(sumL / n)
        guard ls.count >= 6 else {
            return BgPlane(meanX: mx, meanY: my, c0: mL, cx: 0, cy: 0)
        }

        // Solve 2x2 least squares for gradients (cx, cy) around (mx, my)
        var sxx: Double = 0, sxy: Double = 0, syy: Double = 0
        var sxL: Double = 0, syL: Double = 0
        for i in 0..<ls.count {
            let dx = Double(xs[i] - mx)
            let dy = Double(ys[i] - my)
            let dl = Double(ls[i] - mL)
            sxx += dx * dx
            sxy += dx * dy
            syy += dy * dy
            sxL += dx * dl
            syL += dy * dl
        }
        let det = sxx * syy - sxy * sxy
        guard abs(det) > 1e-4 else {
            return BgPlane(meanX: mx, meanY: my, c0: mL, cx: 0, cy: 0)
        }
        let cx = Float((syy * sxL - sxy * syL) / det)
        let cy = Float((-sxy * sxL + sxx * syL) / det)
        return BgPlane(meanX: mx, meanY: my, c0: mL, cx: cx, cy: cy)
    }

    private static func computeGlobalNormal(pixels: [Int], width: Int) -> (nx: Float, ny: Float) {
        guard pixels.count >= 2 else { return (0, 1) }
        var mx: Float = 0, my: Float = 0
        for idx in pixels {
            mx += Float(idx % width)
            my += Float(idx / width)
        }
        mx /= Float(pixels.count)
        my /= Float(pixels.count)
        var cxx: Float = 0, cxy: Float = 0, cyy: Float = 0
        for idx in pixels {
            let dx = Float(idx % width) - mx
            let dy = Float(idx / width) - my
            cxx += dx * dx
            cxy += dx * dy
            cyy += dy * dy
        }
        let phi = 0.5 * atan2f(2.0 * cxy, cxx - cyy)
        return (-sinf(phi), cosf(phi))
    }

    private static func computeLocalNormal(
        cx: Int,
        cy: Int,
        coreBool: [Bool],
        width: Int,
        height: Int,
        fallback: (nx: Float, ny: Float)
    ) -> (nx: Float, ny: Float) {
        let r = 4
        let x0 = max(0, cx - r), x1 = min(width - 1, cx + r)
        let y0 = max(0, cy - r), y1 = min(height - 1, cy + r)
        var sumX: Float = 0, sumY: Float = 0
        var count: Float = 0
        var pts: [(Float, Float)] = []
        pts.reserveCapacity(32)
        for y in y0...y1 {
            let row = y * width
            for x in x0...x1 where coreBool[row + x] {
                let fx = Float(x)
                let fy = Float(y)
                sumX += fx
                sumY += fy
                count += 1
                pts.append((fx, fy))
            }
        }
        guard count >= 3 else { return fallback }
        let mx = sumX / count
        let my = sumY / count
        var cxx: Float = 0, cxy: Float = 0, cyy: Float = 0
        for (fx, fy) in pts {
            let dx = fx - mx
            let dy = fy - my
            cxx += dx * dx
            cxy += dx * dy
            cyy += dy * dy
        }
        let trace = cxx + cyy
        let disc = sqrtf((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy)
        guard trace > 1e-4 && disc / max(trace, 1e-4) > 0.12 else { return fallback }
        let phi = 0.5 * atan2f(2.0 * cxy, cxx - cyy)
        return (-sinf(phi), cosf(phi))
    }

    private static func computeElongationAspect(mask: BitMask) -> Float {
        var xs: [Float] = []
        var ys: [Float] = []
        for y in 0..<mask.height {
            for x in 0..<mask.width where mask[x, y] {
                xs.append(Float(x))
                ys.append(Float(y))
            }
        }
        guard xs.count >= 3 else { return Float(max(mask.width, mask.height)) }
        let n = Float(xs.count)
        let mx = xs.reduce(0, +) / n
        let my = ys.reduce(0, +) / n
        var cxx: Float = 0, cxy: Float = 0, cyy: Float = 0
        for i in 0..<xs.count {
            let dx = xs[i] - mx
            let dy = ys[i] - my
            cxx += dx * dx
            cxy += dx * dy
            cyy += dy * dy
        }
        let tr = (cxx + cyy) / n
        let det = (cxx * cyy - cxy * cxy) / (n * n)
        let disc = sqrtf(max(0.0, tr * tr * 0.25 - det))
        let l1 = max(0.25, tr * 0.5 + disc)
        let l2 = max(0.25, tr * 0.5 - disc)
        return min(64.0, sqrtf(l1 / l2))
    }
}
