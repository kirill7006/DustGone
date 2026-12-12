import Foundation

/// Native Swift Float32 Fast Marching Method (Telea 2004) inpainter with binary min-heap
/// narrow band and first-order spatial gradient propagation across RGB channels.
public struct TeleaInpainter: Sendable {
    private enum PixelState: UInt8 {
        case known = 0
        case band = 1
        case inside = 2
    }

    private struct HeapNode {
        let dist: Float
        let index: Int
    }

    private struct MinHeap {
        private var storage: [HeapNode] = []

        var isEmpty: Bool { storage.isEmpty }

        mutating func reserveCapacity(_ n: Int) {
            storage.reserveCapacity(n)
        }

        mutating func push(_ node: HeapNode) {
            storage.append(node)
            siftUp(storage.count - 1)
        }

        mutating func pop() -> HeapNode? {
            guard !storage.isEmpty else { return nil }
            let top = storage[0]
            let last = storage.removeLast()
            if !storage.isEmpty {
                storage[0] = last
                siftDown(0)
            }
            return top
        }

        private mutating func siftUp(_ idx: Int) {
            var child = idx
            while child > 0 {
                let parent = (child - 1) >> 1
                if storage[child].dist < storage[parent].dist {
                    storage.swapAt(child, parent)
                    child = parent
                } else {
                    break
                }
            }
        }

        private mutating func siftDown(_ idx: Int) {
            var parent = idx
            let count = storage.count
            while true {
                let left = (parent << 1) + 1
                if left >= count { break }
                var smallest = left
                let right = left + 1
                if right < count && storage[right].dist < storage[left].dist {
                    smallest = right
                }
                if storage[smallest].dist < storage[parent].dist {
                    storage.swapAt(parent, smallest)
                    parent = smallest
                } else {
                    break
                }
            }
        }
    }

    public init() {}

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        radius: Int = 4
    ) -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        let count = width * height
        guard width > 0, height > 0 else { return roi }

        let rRadius = max(2, radius)
        var r = roi.red
        var g = roi.green
        var b = roi.blue

        var states = [PixelState](repeating: .known, count: count)
        var dist = [Float](repeating: 0.0, count: count)
        let largeDist: Float = 1e6

        var maskCount = 0
        for i in 0..<count where mask[i] {
            states[i] = .inside
            dist[i] = largeDist
            maskCount += 1
        }
        guard maskCount > 0 else { return roi }

        var heap = MinHeap()
        heap.reserveCapacity(maskCount * 2)

        // Seed initial narrow band: inside pixels adjacent to known pixels.
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                guard states[idx] == .inside else { continue }
                let hasKnownNeighbor =
                    (x > 0 && states[idx - 1] == .known) ||
                    (x + 1 < width && states[idx + 1] == .known) ||
                    (y > 0 && states[idx - width] == .known) ||
                    (y + 1 < height && states[idx + width] == .known)
                if hasKnownNeighbor {
                    let d = solveEikonal(x: x, y: y, width: width, height: height, dist: dist, states: states)
                    dist[idx] = d
                    states[idx] = .band
                    heap.push(HeapNode(dist: d, index: idx))
                }
            }
        }

        // Fast Marching propagation
        while let node = heap.pop() {
            let idx = node.index
            if states[idx] == .known || node.dist > dist[idx] + 1e-5 {
                continue
            }

            let y = idx / width
            let x = idx - y * width

            let interpolated = inpaintPixel(
                x: x,
                y: y,
                radius: rRadius,
                width: width,
                height: height,
                r: r,
                g: g,
                b: b,
                dist: dist,
                states: states
            )
            r[idx] = interpolated.r
            g[idx] = interpolated.g
            b[idx] = interpolated.b
            states[idx] = .known

            // Update 4-connected neighbors
            if x > 0 { updateNeighbor(nx: x - 1, ny: y, nIdx: idx - 1, width: width, height: height, dist: &dist, states: &states, heap: &heap) }
            if x + 1 < width { updateNeighbor(nx: x + 1, ny: y, nIdx: idx + 1, width: width, height: height, dist: &dist, states: &states, heap: &heap) }
            if y > 0 { updateNeighbor(nx: x, ny: y - 1, nIdx: idx - width, width: width, height: height, dist: &dist, states: &states, heap: &heap) }
            if y + 1 < height { updateNeighbor(nx: x, ny: y + 1, nIdx: idx + width, width: width, height: height, dist: &dist, states: &states, heap: &heap) }
        }

        return PlanarFloatROI(rect: roi.rect, red: r, green: g, blue: b)
    }

    @inline(__always)
    private static func updateNeighbor(
        nx: Int,
        ny: Int,
        nIdx: Int,
        width: Int,
        height: Int,
        dist: inout [Float],
        states: inout [PixelState],
        heap: inout MinHeap
    ) {
        guard states[nIdx] != .known else { return }
        let newD = solveEikonal(x: nx, y: ny, width: width, height: height, dist: dist, states: states)
        if newD < dist[nIdx] {
            dist[nIdx] = newD
            states[nIdx] = .band
            heap.push(HeapNode(dist: newD, index: nIdx))
        }
    }

    @inline(__always)
    private static func solveEikonal(
        x: Int,
        y: Int,
        width: Int,
        height: Int,
        dist: [Float],
        states: [PixelState]
    ) -> Float {
        let idx = y * width + x
        let inf: Float = 1e6

        let txLeft = (x > 0 && states[idx - 1] == .known) ? dist[idx - 1] : inf
        let txRight = (x + 1 < width && states[idx + 1] == .known) ? dist[idx + 1] : inf
        let tx = min(txLeft, txRight)

        let tyUp = (y > 0 && states[idx - width] == .known) ? dist[idx - width] : inf
        let tyDown = (y + 1 < height && states[idx + width] == .known) ? dist[idx + width] : inf
        let ty = min(tyUp, tyDown)

        if tx >= inf && ty >= inf { return inf }
        if tx >= inf { return ty + 1.0 }
        if ty >= inf { return tx + 1.0 }

        let diff = abs(tx - ty)
        if diff < 1.0 {
            return 0.5 * (tx + ty + sqrtf(max(0.0, 2.0 - diff * diff)))
        } else {
            return min(tx, ty) + 1.0
        }
    }

    private static func inpaintPixel(
        x: Int,
        y: Int,
        radius: Int,
        width: Int,
        height: Int,
        r: [Float],
        g: [Float],
        b: [Float],
        dist: [Float],
        states: [PixelState]
    ) -> (r: Float, g: Float, b: Float) {
        let idx = y * width + x
        let tP = dist[idx]

        // Compute normalized gradient of distance map T at p
        let gradTx = centeredDiffKnown(x: x, y: y, dx: 1, dy: 0, width: width, height: height, values: dist, states: states)
        let gradTy = centeredDiffKnown(x: x, y: y, dx: 0, dy: 1, width: width, height: height, values: dist, states: states)
        let gradTNorm = hypotf(gradTx, gradTy)
        let nTx = gradTNorm > 1e-6 ? gradTx / gradTNorm : 0.0
        let nTy = gradTNorm > 1e-6 ? gradTy / gradTNorm : 0.0

        let x0 = max(0, x - radius)
        let x1 = min(width - 1, x + radius)
        let y0 = max(0, y - radius)
        let y1 = min(height - 1, y + radius)
        let rSqLimit = Float(radius * radius) + 0.25

        var sumR: Float = 0
        var sumG: Float = 0
        var sumB: Float = 0
        var sumGradR: Float = 0
        var sumGradG: Float = 0
        var sumGradB: Float = 0
        var weightSum: Float = 0

        var minR: Float = 1.0, maxR: Float = 0.0
        var minG: Float = 1.0, maxG: Float = 0.0
        var minB: Float = 1.0, maxB: Float = 0.0

        for qy in y0...y1 {
            let dy = Float(y - qy)
            let qRow = qy * width
            for qx in x0...x1 {
                let qIdx = qRow + qx
                guard qIdx != idx, states[qIdx] == .known else { continue }

                let dx = Float(x - qx)
                let d2 = dx * dx + dy * dy
                guard d2 > 0.0 && d2 <= rSqLimit else { continue }

                let d = sqrtf(d2)
                let dirW: Float
                if gradTNorm > 1e-6 {
                    dirW = max(fabsf(dx * nTx + dy * nTy) / d, 1e-4)
                } else {
                    dirW = 1.0
                }
                let dstW = 1.0 / d2
                let levW = 1.0 / (1.0 + fabsf(tP - dist[qIdx]))
                let w = dirW * dstW * levW

                let qr = r[qIdx]
                let qg = g[qIdx]
                let qb = b[qIdx]
                if qr < minR { minR = qr }
                if qr > maxR { maxR = qr }
                if qg < minG { minG = qg }
                if qg > maxG { maxG = qg }
                if qb < minB { minB = qb }
                if qb > maxB { maxB = qb }

                let gxR = centeredDiffKnown(x: qx, y: qy, dx: 1, dy: 0, width: width, height: height, values: r, states: states)
                let gyR = centeredDiffKnown(x: qx, y: qy, dx: 0, dy: 1, width: width, height: height, values: r, states: states)
                let gxG = centeredDiffKnown(x: qx, y: qy, dx: 1, dy: 0, width: width, height: height, values: g, states: states)
                let gyG = centeredDiffKnown(x: qx, y: qy, dx: 0, dy: 1, width: width, height: height, values: g, states: states)
                let gxB = centeredDiffKnown(x: qx, y: qy, dx: 1, dy: 0, width: width, height: height, values: b, states: states)
                let gyB = centeredDiffKnown(x: qx, y: qy, dx: 0, dy: 1, width: width, height: height, values: b, states: states)

                sumR += w * qr
                sumG += w * qg
                sumB += w * qb
                sumGradR += w * (gxR * dx + gyR * dy)
                sumGradG += w * (gxG * dx + gyG * dy)
                sumGradB += w * (gxB * dx + gyB * dy)
                weightSum += w
            }
        }

        guard weightSum > 1e-12 else {
            return (r[idx], g[idx], b[idx])
        }

        let invW = 1.0 / weightSum
        let valR = (sumR + sumGradR) * invW
        let valG = (sumG + sumGradG) * invW
        let valB = (sumB + sumGradB) * invW

        // Soft local range clamp prevents first-order gradient overshoot near sharp object edges
        // while leaving smooth 16-bit surface ramps intact.
        let slackR = 0.25 * (maxR - minR) + 1e-4
        let slackG = 0.25 * (maxG - minG) + 1e-4
        let slackB = 0.25 * (maxB - minB) + 1e-4

        let outR = min(max(min(max(valR, minR - slackR), maxR + slackR), 0.0), 1.0)
        let outG = min(max(min(max(valG, minG - slackG), maxG + slackG), 0.0), 1.0)
        let outB = min(max(min(max(valB, minB - slackB), maxB + slackB), 0.0), 1.0)

        return (outR, outG, outB)
    }

    @inline(__always)
    private static func centeredDiffKnown(
        x: Int,
        y: Int,
        dx: Int,
        dy: Int,
        width: Int,
        height: Int,
        values: [Float],
        states: [PixelState]
    ) -> Float {
        let px = x + dx
        let py = y + dy
        let mx = x - dx
        let my = y - dy
        let pValid = px >= 0 && px < width && py >= 0 && py < height && states[py * width + px] == .known
        let mValid = mx >= 0 && mx < width && my >= 0 && my < height && states[my * width + mx] == .known

        if pValid && mValid {
            return 0.5 * (values[py * width + px] - values[my * width + mx])
        } else if pValid {
            return values[py * width + px] - values[y * width + x]
        } else if mValid {
            return values[y * width + x] - values[my * width + mx]
        }
        return 0.0
    }
}
