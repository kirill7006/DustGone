import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// Fast ANE-backed foreground subject isolator powered by Apple Vision
/// (`VNGenerateForegroundInstanceMaskRequest`).
public enum SubjectIsolator: Sendable {

    public static let defaultMaxDimension = 1536

    /// Isolates the primary foreground product/subject in `buffer` at downsampled resolution
    /// (max dimension <= `maxDimension`), refines boundaries and fills interior holes, and
    /// returns a compact `RetouchZone` (`.subjectAuto`), or `nil` if no distinct foreground is found.
    public static func isolateSubject(
        in buffer: ImageBuffer16,
        maxDimension: Int = defaultMaxDimension,
        featherPx: Float = 2.0,
        order: Int = 0
    ) throws -> RetouchZone? {
        try Task.checkCancellation()
        guard buffer.width >= 8, buffer.height >= 8 else { return nil }

        return try autoreleasepool {
            let (cgImage, downW, downH, downLuma, downRGBA8) = try makeDownscaledCGImageAndLuma(
                from: buffer,
                maxDimension: max(128, maxDimension)
            )

            let request = VNGenerateForegroundInstanceMaskRequest()
            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            try handler.perform([request])

            guard let observation = request.results?.first,
                  !observation.allInstances.isEmpty else {
                return nil
            }

            let maskPixelBuffer = try observation.generateScaledMaskForImage(
                forInstances: observation.allInstances,
                from: handler
            )

            CVPixelBufferLockBaseAddress(maskPixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(maskPixelBuffer, .readOnly) }

            let mW = CVPixelBufferGetWidth(maskPixelBuffer)
            let mH = CVPixelBufferGetHeight(maskPixelBuffer)
            let bytesPerRow = CVPixelBufferGetBytesPerRow(maskPixelBuffer)
            let pixelFormat = CVPixelBufferGetPixelFormatType(maskPixelBuffer)
            guard mW > 0, mH > 0, let baseAddress = CVPixelBufferGetBaseAddress(maskPixelBuffer) else {
                return nil
            }

            var alpha = [Float](repeating: 0, count: mW * mH)
            if pixelFormat == kCVPixelFormatType_OneComponent32Float {
                for y in 0..<mH {
                    let rowPtr = baseAddress.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float.self)
                    let dstBase = y * mW
                    for x in 0..<mW {
                        let v = rowPtr[x]
                        alpha[dstBase + x] = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
                    }
                }
            } else if pixelFormat == kCVPixelFormatType_OneComponent8 {
                let inv255: Float = 1.0 / 255.0
                for y in 0..<mH {
                    let rowPtr = baseAddress.advanced(by: y * bytesPerRow).assumingMemoryBound(to: UInt8.self)
                    let dstBase = y * mW
                    for x in 0..<mW {
                        alpha[dstBase + x] = Float(rowPtr[x]) * inv255
                    }
                }
            } else {
                // Fallback for unexpected CVPixelBuffer format: inspect as Float32 if bytesPerRow fits.
                guard bytesPerRow >= mW * MemoryLayout<Float>.stride else { return nil }
                for y in 0..<mH {
                    let rowPtr = baseAddress.advanced(by: y * bytesPerRow).assumingMemoryBound(to: Float.self)
                    let dstBase = y * mW
                    for x in 0..<mW {
                        let v = rowPtr[x]
                        alpha[dstBase + x] = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
                    }
                }
            }

            // Resample alpha to (downW, downH) if Vision returned slightly different dimensions.
            var matte = (mW == downW && mH == downH)
                ? alpha
                : resampleBilinear(alpha, srcW: mW, srcH: mH, dstW: downW, dstH: downH)

            // Check raw coverage; reject trivial empty/noise responses.
            var fgCount = 0
            for v in matte where v >= 0.45 {
                fgCount += 1
            }
            let totalDown = downW * downH
            let coverage = Float(fgCount) / Float(max(1, totalDown))
            guard coverage >= 0.015 else { return nil }

            // Edge-aware joint bilateral refinement + interior hole fill (keeps specular highlights on subject).
            matte = refineMatteJointBilateral(matte: matte, guideLuma: downLuma, width: downW, height: downH)
            var binaryDown = [UInt8](repeating: 0, count: totalDown)
            for i in 0..<totalDown where matte[i] >= 0.48 {
                binaryDown[i] = 1
            }
            fillInteriorHoles(&binaryDown, rgba8: downRGBA8, width: downW, height: downH)

            // Keep perimeter trim minimal (<= 2 full-res px) so near-edge hairs and specks remain inside the subject mask.
            let invScaleX = Float(downW) / Float(buffer.width)
            let invScaleY = Float(downH) / Float(buffer.height)
            let erodeDownRadius = max(buffer.width, buffer.height) >= 1024
                ? min(1, Int((1.5 * min(invScaleX, invScaleY)).rounded()))
                : 0
            if erodeDownRadius > 0 {
                erodeExteriorOnly(&binaryDown, width: downW, height: downH, radius: erodeDownRadius)
                for i in 0..<totalDown {
                    if binaryDown[i] == 0 {
                        matte[i] = 0.0
                    } else if matte[i] < 0.50 {
                        matte[i] = 1.0
                    }
                }
            }

            // Compute downscaled tight bounding box.
            var minDX = downW
            var minDY = downH
            var maxDX = -1
            var maxDY = -1
            for y in 0..<downH {
                let row = y * downW
                for x in 0..<downW where binaryDown[row + x] != 0 {
                    if x < minDX { minDX = x }
                    if x > maxDX { maxDX = x }
                    if y < minDY { minDY = y }
                    if y > maxDY { maxDY = y }
                }
            }
            guard maxDX >= minDX, maxDY >= minDY else { return nil }

            // Project downscaled bbox to full resolution with small margin for crisp upsampling.
            let scaleX = Float(buffer.width) / Float(downW)
            let scaleY = Float(buffer.height) / Float(downH)
            let pad = max(2, Int(ceil(max(scaleX, scaleY) * 2.0)))
            let approxRect = PixelRect(
                x: Int(floor(Float(minDX) * scaleX)) - pad,
                y: Int(floor(Float(minDY) * scaleY)) - pad,
                width: Int(ceil(Float(maxDX - minDX + 1) * scaleX)) + pad * 2,
                height: Int(ceil(Float(maxDY - minDY + 1) * scaleY)) + pad * 2
            ).clamped(toWidth: buffer.width, height: buffer.height)
            guard !approxRect.isEmpty else { return nil }

            // Upsample refined matte inside approxRect only (O(ROI) RAM, never full 60 MP array).
            var localMask = BitMask(width: approxRect.width, height: approxRect.height)
            let rw = approxRect.width
            let rh = approxRect.height
            var x0Arr = [Int](repeating: 0, count: rw)
            var x1Arr = [Int](repeating: 0, count: rw)
            var wxArr = [Float](repeating: 0, count: rw)
            var xrArr = [Int](repeating: 0, count: rw)
            let maxSX = Float(downW - 1)
            for lx in 0..<rw {
                let gx = approxRect.x + lx
                let sx = min(max((Float(gx) + 0.5) * invScaleX - 0.5, 0.0), maxSX)
                let x0 = Int(floor(sx))
                x0Arr[lx] = x0
                x1Arr[lx] = min(x0 + 1, downW - 1)
                wxArr[lx] = sx - Float(x0)
                xrArr[lx] = Int(sx.rounded())
            }
            let maxSY = Float(downH - 1)
            matte.withUnsafeBufferPointer { mPtr in
                binaryDown.withUnsafeBufferPointer { bPtr in
                    guard let mp = mPtr.baseAddress, let bp = bPtr.baseAddress else { return }
                    for ly in 0..<rh {
                        let gy = approxRect.y + ly
                        let sy = min(max((Float(gy) + 0.5) * invScaleY - 0.5, 0.0), maxSY)
                        let y0 = Int(floor(sy))
                        let y1 = min(y0 + 1, downH - 1)
                        let wy = sy - Float(y0)
                        let oneMinusWy = 1.0 - wy
                        let row0 = y0 * downW
                        let row1 = y1 * downW
                        let bRow = Int(sy.rounded()) * downW
                        for lx in 0..<rw {
                            let x0 = x0Arr[lx]
                            let x1 = x1Arr[lx]
                            let wx = wxArr[lx]
                            let m00 = mp[row0 + x0]
                            let m10 = mp[row0 + x1]
                            let m01 = mp[row1 + x0]
                            let m11 = mp[row1 + x1]
                            let interp = (m00 + wx * (m10 - m00)) * oneMinusWy + (m01 + wx * (m11 - m01)) * wy
                            let holeFilled = bp[bRow + xrArr[lx]] != 0
                            if erodeDownRadius > 0 {
                                if interp >= 0.50 && holeFilled {
                                    localMask.set(lx, ly, true)
                                }
                            } else if interp >= 0.48 || holeFilled {
                                localMask.set(lx, ly, true)
                            }
                        }
                    }
                }
            }

            var zone = RetouchZone(
                rect: approxRect,
                mask: localMask,
                kind: .subjectAuto,
                name: "Auto Subject",
                materialOverride: nil,
                enabled: true,
                inverted: false,
                featherPx: featherPx,
                order: order,
                confidence: min(1.0, max(0.5, observation.confidence))
            )
            zone.compactToMaskBounds()
            guard !zone.rect.isEmpty, !zone.mask.isEmpty else { return nil }
            return zone
        }
    }

    // MARK: - Helpers

    private static func makeDownscaledCGImageAndLuma(
        from buffer: ImageBuffer16,
        maxDimension: Int
    ) throws -> (cgImage: CGImage, width: Int, height: Int, luma: [Float], rgba8: [UInt8]) {
        let srcW = buffer.width
        let srcH = buffer.height
        let scale = min(1.0, Double(maxDimension) / Double(max(srcW, srcH)))
        let dstW = max(1, Int((Double(srcW) * scale).rounded()))
        let dstH = max(1, Int((Double(srcH) * scale).rounded()))

        var rgba8 = [UInt8](repeating: 255, count: dstW * dstH * 4)
        var luma = [Float](repeating: 0, count: dstW * dstH)
        let inv65535: Float = 1.0 / 65535.0
        let inv257: Float = 1.0 / 257.0

        buffer.pixels.withUnsafeBufferPointer { pxPtr in
            guard let px = pxPtr.baseAddress else { return }
            for dy in 0..<dstH {
                let sy = min(srcH - 1, (dy * srcH) / dstH)
                let srcRow = sy * srcW
                let dstRow = dy * dstW
                for dx in 0..<dstW {
                    let sx = min(srcW - 1, (dx * srcW) / dstW)
                    let sIdx = (srcRow + sx) * 3
                    let r16 = Float(px[sIdx])
                    let g16 = Float(px[sIdx + 1])
                    let b16 = Float(px[sIdx + 2])

                    luma[dstRow + dx] = (0.2126 * r16 + 0.7152 * g16 + 0.0722 * b16) * inv65535

                    let dIdx = (dstRow + dx) * 4
                    rgba8[dIdx] = UInt8(min(255.0, max(0.0, (r16 * inv257).rounded())))
                    rgba8[dIdx + 1] = UInt8(min(255.0, max(0.0, (g16 * inv257).rounded())))
                    rgba8[dIdx + 2] = UInt8(min(255.0, max(0.0, (b16 * inv257).rounded())))
                    rgba8[dIdx + 3] = 255
                }
            }
        }

        let data = Data(rgba8)
        guard let provider = CGDataProvider(data: data as CFData),
              let cgImage = CGImage(
                  width: dstW,
                  height: dstH,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: dstW * 4,
                  space: buffer.colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: true,
                  intent: .defaultIntent
              ) else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }
        return (cgImage, dstW, dstH, luma, rgba8)
    }

    private static func resampleBilinear(
        _ src: [Float],
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ) -> [Float] {
        var out = [Float](repeating: 0, count: dstW * dstH)
        let scaleX = Float(srcW) / Float(max(1, dstW))
        let scaleY = Float(srcH) / Float(max(1, dstH))
        for dy in 0..<dstH {
            let sy = min(max((Float(dy) + 0.5) * scaleY - 0.5, 0.0), Float(srcH - 1))
            let y0 = Int(floor(sy))
            let y1 = min(y0 + 1, srcH - 1)
            let wy = sy - Float(y0)
            let dstRow = dy * dstW
            for dx in 0..<dstW {
                let sx = min(max((Float(dx) + 0.5) * scaleX - 0.5, 0.0), Float(srcW - 1))
                let x0 = Int(floor(sx))
                let x1 = min(x0 + 1, srcW - 1)
                let wx = sx - Float(x0)
                let v00 = src[y0 * srcW + x0]
                let v10 = src[y0 * srcW + x1]
                let v01 = src[y1 * srcW + x0]
                let v11 = src[y1 * srcW + x1]
                out[dstRow + dx] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy
            }
        }
        return out
    }

    private static func refineMatteJointBilateral(
        matte: [Float],
        guideLuma: [Float],
        width: Int,
        height: Int
    ) -> [Float] {
        let count = width * height
        guard matte.count == count, guideLuma.count == count else { return matte }
        var out = matte
        let invSigmaSpatial2: Float = 1.0 / (2.0 * 1.6 * 1.6)
        let invSigmaRange2: Float = 1.0 / (2.0 * 0.06 * 0.06)

        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                let idx = row + x
                let mCenter = matte[idx]
                // Only refine transition band near mask boundary for speed & edge crispness.
                if mCenter <= 0.02 || mCenter >= 0.98 { continue }
                let lCenter = guideLuma[idx]
                var wSum: Float = 0
                var mSum: Float = 0
                let y0 = max(0, y - 2)
                let y1 = min(height - 1, y + 2)
                let x0 = max(0, x - 2)
                let x1 = min(width - 1, x + 2)
                for ny in y0...y1 {
                    let dy = Float(ny - y)
                    let nRow = ny * width
                    for nx in x0...x1 {
                        let dx = Float(nx - x)
                        let nIdx = nRow + nx
                        let dl = guideLuma[nIdx] - lCenter
                        let w = exp(-(dx * dx + dy * dy) * invSigmaSpatial2 - (dl * dl) * invSigmaRange2)
                        wSum += w
                        mSum += w * matte[nIdx]
                    }
                }
                if wSum > 1e-6 {
                    out[idx] = mSum / wSum
                }
            }
        }
        return out
    }

    /// Fills small 0-islands completely enclosed by foreground (no 4-connected path to image border)
    /// such as specular highlights, while excluding large background through-holes (e.g. tabletop cutouts).
    private static func fillInteriorHoles(
        _ binary: inout [UInt8],
        rgba8: [UInt8],
        width: Int,
        height: Int
    ) {
        let count = width * height
        guard count > 0, rgba8.count == count * 4 else { return }
        var exterior = [UInt8](repeating: 0, count: count)
        var queue = [Int]()
        queue.reserveCapacity(max(width, height) * 4)

        let inv255: Float = 1.0 / 255.0
        var extSumR: Float = 0
        var extSumG: Float = 0
        var extSumB: Float = 0
        var extCount = 0

        func enqueueIfBg(_ idx: Int) {
            if binary[idx] == 0 && exterior[idx] == 0 {
                exterior[idx] = 1
                queue.append(idx)
                let p = idx * 4
                extSumR += Float(rgba8[p]) * inv255
                extSumG += Float(rgba8[p + 1]) * inv255
                extSumB += Float(rgba8[p + 2]) * inv255
                extCount += 1
            }
        }

        for x in 0..<width {
            enqueueIfBg(x)
            enqueueIfBg((height - 1) * width + x)
        }
        for y in 0..<height {
            enqueueIfBg(y * width)
            enqueueIfBg(y * width + (width - 1))
        }

        var head = 0
        while head < queue.count {
            let idx = queue[head]
            head += 1
            let x = idx % width
            let y = idx / width
            if x > 0 { enqueueIfBg(idx - 1) }
            if x + 1 < width { enqueueIfBg(idx + 1) }
            if y > 0 { enqueueIfBg(idx - width) }
            if y + 1 < height { enqueueIfBg(idx + width) }
        }

        var fgCount = 0
        for i in 0..<count where binary[i] != 0 {
            fgCount += 1
        }
        let maxSmallHoleArea = max(192, Int(Float(fgCount) * 0.04))
        let hasExteriorColor = extCount > 0
        let extMeanR = hasExteriorColor ? extSumR / Float(extCount) : 0
        let extMeanG = hasExteriorColor ? extSumG / Float(extCount) : 0
        let extMeanB = hasExteriorColor ? extSumB / Float(extCount) : 0

        var visited = [UInt8](repeating: 0, count: count)
        var holeQueue = [Int]()
        var component = [Int]()

        for start in 0..<count where binary[start] == 0 && exterior[start] == 0 && visited[start] == 0 {
            holeQueue.removeAll(keepingCapacity: true)
            component.removeAll(keepingCapacity: true)
            visited[start] = 1
            holeQueue.append(start)

            var hHead = 0
            var sumR: Float = 0
            var sumG: Float = 0
            var sumB: Float = 0
            var sumChroma: Float = 0
            while hHead < holeQueue.count {
                let idx = holeQueue[hHead]
                hHead += 1
                component.append(idx)

                let p = idx * 4
                let r = Float(rgba8[p]) * inv255
                let g = Float(rgba8[p + 1]) * inv255
                let b = Float(rgba8[p + 2]) * inv255
                sumR += r
                sumG += g
                sumB += b
                sumChroma += max(r, max(g, b)) - min(r, min(g, b))

                let x = idx % width
                let y = idx / width
                if x > 0 && binary[idx - 1] == 0 && exterior[idx - 1] == 0 && visited[idx - 1] == 0 {
                    visited[idx - 1] = 1; holeQueue.append(idx - 1)
                }
                if x + 1 < width && binary[idx + 1] == 0 && exterior[idx + 1] == 0 && visited[idx + 1] == 0 {
                    visited[idx + 1] = 1; holeQueue.append(idx + 1)
                }
                if y > 0 && binary[idx - width] == 0 && exterior[idx - width] == 0 && visited[idx - width] == 0 {
                    visited[idx - width] = 1; holeQueue.append(idx - width)
                }
                if y + 1 < height && binary[idx + width] == 0 && exterior[idx + width] == 0 && visited[idx + width] == 0 {
                    visited[idx + width] = 1; holeQueue.append(idx + width)
                }
            }

            guard component.count <= maxSmallHoleArea else { continue }
            if hasExteriorColor {
                let fArea = Float(max(1, component.count))
                let holeMeanChroma = sumChroma / fArea
                let l1Dist = abs(sumR / fArea - extMeanR) + abs(sumG / fArea - extMeanG) + abs(sumB / fArea - extMeanB)
                if (component.count >= 64 && l1Dist < 0.12) || (holeMeanChroma > 0.14 && l1Dist < 0.20) {
                    continue
                }
            }

            for idx in component {
                binary[idx] = 1
            }
        }
    }

    private static func erodeExteriorOnly(_ binary: inout [UInt8], width: Int, height: Int, radius: Int) {
        guard radius > 0, width > 0, height > 0 else { return }
        let src = binary
        for y in 0..<height {
            let y0 = max(0, y - radius)
            let y1 = min(height - 1, y + radius)
            let row = y * width
            for x in 0..<width where src[row + x] != 0 {
                let x0 = max(0, x - radius)
                let x1 = min(width - 1, x + radius)
                var hasBg = false
                outer: for ny in y0...y1 {
                    let nRow = ny * width
                    for nx in x0...x1 {
                        if src[nRow + nx] == 0 {
                            hasBg = true
                            break outer
                        }
                    }
                }
                if hasBg {
                    binary[row + x] = 0
                }
            }
        }
    }
}
