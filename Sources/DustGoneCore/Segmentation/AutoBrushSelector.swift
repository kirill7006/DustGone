import Foundation

public enum AutoBrushMode: String, Codable, Sendable {
    case add
    case subtract
}

/// Interactive Capture One-style Magic / Auto Brush using CIE Lab + Sobel edge-aware
/// geodesic region growing inside a bounded stroke ROI.
public enum AutoBrushSelector: Sendable {

    private static let maxWorkingGridDim = 640

    /// Applies an interactive edge-snapping Auto Brush stroke on `buffer`, optionally merging
    /// into `existingZone` (or creating a new `.autoBrush` / `.protect` `RetouchZone`).
    public static func applyStroke(
        in buffer: ImageBuffer16,
        points: [MaskPoint],
        brushRadius: Float = 24.0,
        kind: ZoneKind = .autoBrush,
        materialOverride: MaterialProfile? = nil,
        existingZone: RetouchZone? = nil,
        mode: AutoBrushMode = .add,
        edgeSensitivity: Float = 0.65,
        colorTolerance: Float = 0.16,
        expandFactor: Float = 3.5,
        featherPx: Float = 2.0,
        order: Int = 10
    ) throws -> RetouchZone? {
        try Task.checkCancellation()
        guard !points.isEmpty, buffer.width > 0, buffer.height > 0 else {
            return existingZone
        }

        let r = max(2.0, brushRadius)
        let pad = max(Int(ceil(r * expandFactor)), 64)

        var minX = Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxX: Float = -Float.greatestFiniteMagnitude
        var maxY: Float = -Float.greatestFiniteMagnitude
        for pt in points {
            if pt.x < minX { minX = pt.x }
            if pt.y < minY { minY = pt.y }
            if pt.x > maxX { maxX = pt.x }
            if pt.y > maxY { maxY = pt.y }
        }

        let roiRect = PixelRect(
            x: Int(floor(minX)) - pad,
            y: Int(floor(minY)) - pad,
            width: Int(ceil(maxX - minX)) + pad * 2 + 1,
            height: Int(ceil(maxY - minY)) + pad * 2 + 1
        ).clamped(toWidth: buffer.width, height: buffer.height)

        guard !roiRect.isEmpty else { return existingZone }

        let strokeLocalMask = try computeGeodesicStrokeMask(
            buffer: buffer,
            roiRect: roiRect,
            points: points,
            brushRadius: r,
            edgeSensitivity: edgeSensitivity,
            colorTolerance: colorTolerance
        )

        if let existing = existingZone {
            return merge(
                existing: existing,
                strokeRect: roiRect,
                strokeMask: strokeLocalMask,
                mode: mode
            )
        } else {
            guard mode == .add else { return nil }
            var zone = RetouchZone(
                rect: roiRect,
                mask: strokeLocalMask,
                kind: kind,
                name: kind == .protect ? "Protect Brush" : "Auto Brush",
                materialOverride: materialOverride,
                enabled: true,
                inverted: false,
                featherPx: featherPx,
                order: order,
                confidence: 1.0
            )
            zone.compactToMaskBounds()
            guard !zone.rect.isEmpty, !zone.mask.isEmpty else { return nil }
            return zone
        }
    }

    /// Refines an existing `RetouchZone` by adding or subtracting an edge-aware Auto Brush stroke.
    public static func refineStroke(
        in buffer: ImageBuffer16,
        zone: RetouchZone,
        points: [MaskPoint],
        brushRadius: Float = 24.0,
        mode: AutoBrushMode = .add,
        edgeSensitivity: Float = 0.65,
        colorTolerance: Float = 0.16
    ) throws -> RetouchZone {
        let updated = try applyStroke(
            in: buffer,
            points: points,
            brushRadius: brushRadius,
            kind: zone.kind,
            materialOverride: zone.materialOverride,
            existingZone: zone,
            mode: mode,
            edgeSensitivity: edgeSensitivity,
            colorTolerance: colorTolerance,
            featherPx: zone.featherPx,
            order: zone.order
        )
        return updated ?? zone
    }

    // MARK: - Geodesic CIE Lab + Sobel Region Grow

    private static func computeGeodesicStrokeMask(
        buffer: ImageBuffer16,
        roiRect: PixelRect,
        points: [MaskPoint],
        brushRadius: Float,
        edgeSensitivity: Float,
        colorTolerance: Float
    ) throws -> BitMask {
        let maxROI = max(roiRect.width, roiRect.height)
        let scale = maxROI > maxWorkingGridDim ? Float(maxWorkingGridDim) / Float(maxROI) : 1.0
        let gridW = max(4, Int((Float(roiRect.width) * scale).rounded()))
        let gridH = max(4, Int((Float(roiRect.height) * scale).rounded()))
        let count = gridW * gridH

        var lArr = [Float](repeating: 0, count: count)
        var aArr = [Float](repeating: 0, count: count)
        var bArr = [Float](repeating: 0, count: count)
        let inv65535: Float = 1.0 / 65535.0

        buffer.pixels.withUnsafeBufferPointer { pxPtr in
            guard let px = pxPtr.baseAddress else { return }
            for gy in 0..<gridH {
                let srcY = min(buffer.height - 1, roiRect.y + (gy * roiRect.height) / gridH)
                let srcRow = srcY * buffer.width
                let dstRow = gy * gridW
                for gx in 0..<gridW {
                    let srcX = min(buffer.width - 1, roiRect.x + (gx * roiRect.width) / gridW)
                    let idx3 = (srcRow + srcX) * 3
                    let r = Float(px[idx3]) * inv65535
                    let g = Float(px[idx3 + 1]) * inv65535
                    let b = Float(px[idx3 + 2]) * inv65535
                    let lab = srgbToNormalizedLab(r: r, g: g, b: b)
                    let d = dstRow + gx
                    lArr[d] = lab.l
                    aArr[d] = lab.a
                    bArr[d] = lab.b
                }
            }
        }

        // Sobel gradient magnitude on L* + chroma.
        var gradMag = [Float](repeating: 0, count: count)
        for y in 1..<(gridH - 1) {
            let ym = (y - 1) * gridW
            let yc = y * gridW
            let yp = (y + 1) * gridW
            for x in 1..<(gridW - 1) {
                let dLx = ((lArr[ym + x + 1] - lArr[ym + x - 1])
                           + 2.0 * (lArr[yc + x + 1] - lArr[yc + x - 1])
                           + (lArr[yp + x + 1] - lArr[yp + x - 1])) * 0.125
                let dLy = ((lArr[yp + x - 1] - lArr[ym + x - 1])
                           + 2.0 * (lArr[yp + x] - lArr[ym + x])
                           + (lArr[yp + x + 1] - lArr[ym + x + 1])) * 0.125
                let dAx = (aArr[yc + x + 1] - aArr[yc + x - 1]) * 0.5
                let dAy = (aArr[yp + x] - aArr[ym + x]) * 0.5
                let dBx = (bArr[yc + x + 1] - bArr[yc + x - 1]) * 0.5
                let dBy = (bArr[yp + x] - bArr[ym + x]) * 0.5
                gradMag[yc + x] = hypot(dLx, dLy) + 0.45 * (hypot(dAx, dAy) + hypot(dBx, dBy))
            }
        }

        // Rasterize seed stroke centerline on working grid.
        let gridRadius = max(1.5, brushRadius * scale * 0.45)
        let gridRadiusSq = gridRadius * gridRadius
        var seedIndices = [Int]()
        var isSeed = [UInt8](repeating: 0, count: count)

        let scaleX = Float(gridW) / Float(max(1, roiRect.width))
        let scaleY = Float(gridH) / Float(max(1, roiRect.height))
        let gridPoints = points.map { pt in
            (x: (pt.x - Float(roiRect.x)) * scaleX, y: (pt.y - Float(roiRect.y)) * scaleY)
        }

        for i in 0..<gridPoints.count {
            let p0 = gridPoints[i]
            let p1 = i + 1 < gridPoints.count ? gridPoints[i + 1] : p0
            let segLen = hypot(p1.x - p0.x, p1.y - p0.y)
            let steps = max(1, Int(ceil(segLen / max(0.75, gridRadius * 0.4))))
            for s in 0...steps {
                let t = Float(s) / Float(steps)
                let cx = p0.x + (p1.x - p0.x) * t
                let cy = p0.y + (p1.y - p0.y) * t
                let x0 = max(0, Int(floor(cx - gridRadius)))
                let x1 = min(gridW - 1, Int(ceil(cx + gridRadius)))
                let y0 = max(0, Int(floor(cy - gridRadius)))
                let y1 = min(gridH - 1, Int(ceil(cy + gridRadius)))
                for y in y0...y1 {
                    let dy = Float(y) - cy
                    for x in x0...x1 {
                        let dx = Float(x) - cx
                        if dx * dx + dy * dy <= gridRadiusSq {
                            let idx = y * gridW + x
                            if isSeed[idx] == 0 {
                                isSeed[idx] = 1
                                seedIndices.append(idx)
                            }
                        }
                    }
                }
            }
        }

        if seedIndices.isEmpty {
            let cx = min(gridW - 1, max(0, Int(gridPoints[0].x.rounded())))
            let cy = min(gridH - 1, max(0, Int(gridPoints[0].y.rounded())))
            let idx = cy * gridW + cx
            isSeed[idx] = 1
            seedIndices.append(idx)
        }

        // Estimate seed Lab reference (trimmed mean to ignore tiny dust specks under the brush).
        let seedL = seedIndices.map { lArr[$0] }.sorted()
        let seedA = seedIndices.map { aArr[$0] }.sorted()
        let seedB = seedIndices.map { bArr[$0] }.sorted()
        let medIdx = seedL.count / 2
        let refL = seedL[medIdx]
        let refA = seedA[medIdx]
        let refB = seedB[medIdx]

        // Bucketed priority-queue Dijkstra geodesic region grow (8-connected).
        let infDist: Float = 1e9
        var dist = [Float](repeating: infDist, count: count)
        var heap = MinHeap()
        for idx in seedIndices {
            dist[idx] = 0.0
            heap.push(index: idx, cost: 0.0)
        }

        let maxGeodesicCost = max(1.2, (brushRadius * scale * 0.08) + 2.4 * max(0.06, colorTolerance))
        let edgeWeight: Float = 3.5 + 10.0 * min(max(edgeSensitivity, 0.0), 1.0)
        let colorTol = max(0.04, colorTolerance)

        let dxList = [-1, 1, 0, 0, -1, 1, -1, 1]
        let dyList = [0, 0, -1, 1, -1, -1, 1, 1]
        let stepList: [Float] = [1.0, 1.0, 1.0, 1.0, 1.4142135, 1.4142135, 1.4142135, 1.4142135]
        let spatialScale: Float = 1.0 / max(8.0, Float(max(gridW, gridH)) * 0.35)

        while let top = heap.pop() {
            if top.cost > dist[top.index] { continue }
            if top.cost > maxGeodesicCost { break }

            if (heap.poppedCount & 4095) == 0 {
                try Task.checkCancellation()
            }

            let cx = top.index % gridW
            let cy = top.index / gridW
            let l0 = lArr[top.index]
            let a0 = aArr[top.index]
            let b0 = bArr[top.index]
            let g0 = gradMag[top.index]

            for k in 0..<8 {
                let nx = cx + dxList[k]
                let ny = cy + dyList[k]
                guard nx >= 0, nx < gridW, ny >= 0, ny < gridH else { continue }
                let nIdx = ny * gridW + nx

                let dL = lArr[nIdx] - l0
                let dA = aArr[nIdx] - a0
                let dB = bArr[nIdx] - b0
                let stepLab = sqrt(1.4 * dL * dL + dA * dA + dB * dB)

                let rL = lArr[nIdx] - refL
                let rA = aArr[nIdx] - refA
                let rB = bArr[nIdx] - refB
                let refLab = sqrt(1.2 * rL * rL + rA * rA + rB * rB)

                let edgeBarrier = edgeWeight * max(g0, gradMag[nIdx])
                let excessRef = max(0.0, refLab - colorTol)
                let edgeCost = stepList[k] * (spatialScale + 5.5 * stepLab + edgeBarrier) + 4.0 * excessRef

                let nextCost = top.cost + edgeCost
                if nextCost < dist[nIdx] && nextCost <= maxGeodesicCost {
                    dist[nIdx] = nextCost
                    heap.push(index: nIdx, cost: nextCost)
                }
            }
        }

        // Convert geodesic distances to binary working mask + close 1px pinholes on specks.
        var gridMask = [UInt8](repeating: 0, count: count)
        for i in 0..<count where dist[i] <= maxGeodesicCost {
            gridMask[i] = 1
        }
        closeSmallPinholes(&gridMask, width: gridW, height: gridH)

        // Project back to full-resolution ROI BitMask.
        var outMask = BitMask(width: roiRect.width, height: roiRect.height)
        for ly in 0..<roiRect.height {
            let gy = min(gridH - 1, (ly * gridH) / roiRect.height)
            let gRow = gy * gridW
            for lx in 0..<roiRect.width {
                let gx = min(gridW - 1, (lx * gridW) / roiRect.width)
                if gridMask[gRow + gx] != 0 {
                    outMask.set(lx, ly, true)
                }
            }
        }
        return outMask
    }

    private static func merge(
        existing: RetouchZone,
        strokeRect: PixelRect,
        strokeMask: BitMask,
        mode: AutoBrushMode
    ) -> RetouchZone {
        if mode == .add {
            let combinedRect = existing.rect.isEmpty ? strokeRect : existing.rect.union(strokeRect)
            var merged = BitMask(width: combinedRect.width, height: combinedRect.height)
            if !existing.rect.isEmpty {
                merged.union(existing.mask, offsetX: existing.rect.x - combinedRect.x, offsetY: existing.rect.y - combinedRect.y)
            }
            merged.union(strokeMask, offsetX: strokeRect.x - combinedRect.x, offsetY: strokeRect.y - combinedRect.y)
            var updated = existing
            updated.rect = combinedRect
            updated.mask = merged
            updated.compactToMaskBounds()
            return updated
        } else {
            var updated = existing
            let overlap = existing.rect.intersection(strokeRect)
            guard !overlap.isEmpty else { return existing }
            for gy in overlap.y..<overlap.maxY {
                let sy = gy - strokeRect.y
                let zy = gy - existing.rect.y
                for gx in overlap.x..<overlap.maxX where strokeMask[gx - strokeRect.x, sy] {
                    updated.mask.set(gx - existing.rect.x, zy, false)
                }
            }
            updated.compactToMaskBounds()
            return updated
        }
    }

    private static func closeSmallPinholes(_ mask: inout [UInt8], width: Int, height: Int) {
        guard width >= 3, height >= 3 else { return }
        let original = mask
        for y in 1..<(height - 1) {
            let row = y * width
            for x in 1..<(width - 1) where original[row + x] == 0 {
                var n = 0
                if original[row - width + x] != 0 { n += 1 }
                if original[row + width + x] != 0 { n += 1 }
                if original[row + x - 1] != 0 { n += 1 }
                if original[row + x + 1] != 0 { n += 1 }
                if n >= 3 {
                    mask[row + x] = 1
                }
            }
        }
    }

    @inline(__always)
    private static func srgbToNormalizedLab(r: Float, g: Float, b: Float) -> (l: Float, a: Float, b: Float) {
        @inline(__always)
        func toLinear(_ c: Float) -> Float {
            c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4)
        }
        let rl = toLinear(r)
        let gl = toLinear(g)
        let bl = toLinear(b)

        // D65 sRGB -> XYZ (normalized to white Y=1)
        let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047
        let y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl)
        let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883

        @inline(__always)
        func f(_ t: Float) -> Float {
            t > 0.008856 ? cbrt(t) : (7.787 * t + 16.0 / 116.0)
        }
        let fx = f(x)
        let fy = f(y)
        let fz = f(z)

        let lNorm = (116.0 * fy - 16.0) / 100.0
        let aNorm = (500.0 * (fx - fy)) / 128.0
        let bNorm = (200.0 * (fy - fz)) / 128.0
        return (lNorm, aNorm, bNorm)
    }

    private struct HeapNode {
        let index: Int
        let cost: Float
    }

    private struct MinHeap {
        private var nodes: [HeapNode] = []
        var poppedCount: Int = 0

        mutating func push(index: Int, cost: Float) {
            nodes.append(HeapNode(index: index, cost: cost))
            var child = nodes.count - 1
            while child > 0 {
                let parent = (child - 1) >> 1
                if nodes[child].cost < nodes[parent].cost {
                    nodes.swapAt(child, parent)
                    child = parent
                } else {
                    break
                }
            }
        }

        mutating func pop() -> HeapNode? {
            guard !nodes.isEmpty else { return nil }
            poppedCount += 1
            if nodes.count == 1 {
                return nodes.removeLast()
            }
            let top = nodes[0]
            nodes[0] = nodes.removeLast()
            var parent = 0
            let count = nodes.count
            while true {
                let left = (parent << 1) + 1
                let right = left + 1
                var smallest = parent
                if left < count && nodes[left].cost < nodes[smallest].cost {
                    smallest = left
                }
                if right < count && nodes[right].cost < nodes[smallest].cost {
                    smallest = right
                }
                if smallest == parent { break }
                nodes.swapAt(parent, smallest)
                parent = smallest
            }
            return top
        }
    }
}
