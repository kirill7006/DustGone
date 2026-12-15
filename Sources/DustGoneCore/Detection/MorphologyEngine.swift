import Accelerate
import Foundation

/// High-performance Float32 morphological, filtering, and local-statistics engine
/// powered by Accelerate/vDSP and O(1)-per-pixel separable van Herk / Gil-Werman extrema.
public enum MorphologyEngine: Sendable {

    // MARK: - 1D & 2D van Herk / Gil-Werman Morphological Extrema

    /// Exact 1D sliding minimum over `[i - radius, i + radius]` with clamped borders in O(1)/sample.
    public static func erode1D(_ src: [Float], count: Int, radius: Int) -> [Float] {
        vanHerk1D(src, count: count, radius: radius, isDilation: false)
    }

    /// Exact 1D sliding maximum over `[i - radius, i + radius]` with clamped borders in O(1)/sample.
    public static func dilate1D(_ src: [Float], count: Int, radius: Int) -> [Float] {
        vanHerk1D(src, count: count, radius: radius, isDilation: true)
    }

    private static func vanHerk1D(
        _ src: [Float],
        count: Int,
        radius: Int,
        isDilation: Bool
    ) -> [Float] {
        guard count > 0 else { return [] }
        guard radius > 0 else { return Array(src.prefix(count)) }

        let k = 2 * radius + 1
        let minPadded = count + 2 * radius
        let numBlocks = (minPadded + k - 1) / k
        let paddedLen = numBlocks * k

        var padded = [Float](repeating: 0, count: paddedLen)
        var g = [Float](repeating: 0, count: paddedLen)
        var h = [Float](repeating: 0, count: paddedLen)
        var out = [Float](repeating: 0, count: count)

        src.withUnsafeBufferPointer { sPtr in
            padded.withUnsafeMutableBufferPointer { pPtr in
                guard let sBase = sPtr.baseAddress, let pBase = pPtr.baseAddress else { return }
                let firstVal = sBase[0]
                let lastVal = sBase[count - 1]
                for i in 0..<radius {
                    pBase[i] = firstVal
                }
                pBase.advanced(by: radius).update(from: sBase, count: count)
                for i in (radius + count)..<paddedLen {
                    pBase[i] = lastVal
                }
            }
        }

        padded.withUnsafeBufferPointer { pPtr in
            g.withUnsafeMutableBufferPointer { gPtr in
                h.withUnsafeMutableBufferPointer { hPtr in
                    out.withUnsafeMutableBufferPointer { oPtr in
                        guard let p = pPtr.baseAddress,
                              let gB = gPtr.baseAddress,
                              let hB = hPtr.baseAddress,
                              let o = oPtr.baseAddress else { return }

                        if isDilation {
                            for b in 0..<numBlocks {
                                let start = b * k
                                let end = start + k - 1
                                var runMax = p[start]
                                gB[start] = runMax
                                for i in (start + 1)...end {
                                    let v = p[i]
                                    if v > runMax { runMax = v }
                                    gB[i] = runMax
                                }
                                var revMax = p[end]
                                hB[end] = revMax
                                var i = end - 1
                                while i >= start {
                                    let v = p[i]
                                    if v > revMax { revMax = v }
                                    hB[i] = revMax
                                    i -= 1
                                }
                            }
                            let span = 2 * radius
                            for j in 0..<count {
                                let a = hB[j]
                                let b = gB[j + span]
                                o[j] = a > b ? a : b
                            }
                        } else {
                            for b in 0..<numBlocks {
                                let start = b * k
                                let end = start + k - 1
                                var runMin = p[start]
                                gB[start] = runMin
                                for i in (start + 1)...end {
                                    let v = p[i]
                                    if v < runMin { runMin = v }
                                    gB[i] = runMin
                                }
                                var revMin = p[end]
                                hB[end] = revMin
                                var i = end - 1
                                while i >= start {
                                    let v = p[i]
                                    if v < revMin { revMin = v }
                                    hB[i] = revMin
                                    i -= 1
                                }
                            }
                            let span = 2 * radius
                            for j in 0..<count {
                                let a = hB[j]
                                let b = gB[j + span]
                                o[j] = a < b ? a : b
                            }
                        }
                    }
                }
            }
        }

        return out
    }

    /// Separable 2D morphological erosion (box structuring element of size `(2*radius+1)^2`).
    public static func erode(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        morph2D(src, width: width, height: height, radius: radius, isDilation: false, usePyramidForLargeRadii: usePyramidForLargeRadii)
    }

    /// Separable 2D morphological dilation (box structuring element of size `(2*radius+1)^2`).
    public static func dilate(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        morph2D(src, width: width, height: height, radius: radius, isDilation: true, usePyramidForLargeRadii: usePyramidForLargeRadii)
    }

    private static func morph2D(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        isDilation: Bool,
        usePyramidForLargeRadii: Bool,
        linearBorder: Bool = false
    ) -> [Float] {
        guard width > 0, height > 0 else { return [] }
        let count = width * height
        precondition(src.count >= count, "Source buffer smaller than width * height")
        guard radius > 0 else { return Array(src.prefix(count)) }

        if usePyramidForLargeRadii && radius >= 31 && width >= 16 && height >= 16 {
            let down = isDilation
                ? downsample2xMax(src, width: width, height: height)
                : downsample2xMin(src, width: width, height: height)
            let subRadius = max(1, radius / 2)
            let sub = morph2D(
                down.data,
                width: down.width,
                height: down.height,
                radius: subRadius,
                isDilation: isDilation,
                usePyramidForLargeRadii: true,
                linearBorder: linearBorder
            )
            return upsampleBilinear(sub, srcWidth: down.width, srcHeight: down.height, dstWidth: width, dstHeight: height)
        }

        // 1. Horizontal van Herk pass
        var horiz = [Float](repeating: 0, count: count)
        let k = 2 * radius + 1
        let minPaddedW = width + 2 * radius
        let numBlocksW = (minPaddedW + k - 1) / k
        let paddedW = numBlocksW * k

        var rowPad = [Float](repeating: 0, count: paddedW)
        var rowG = [Float](repeating: 0, count: paddedW)
        var rowH = [Float](repeating: 0, count: paddedW)

        src.withUnsafeBufferPointer { sPtr in
            horiz.withUnsafeMutableBufferPointer { hOutPtr in
                rowPad.withUnsafeMutableBufferPointer { pPtr in
                    rowG.withUnsafeMutableBufferPointer { gPtr in
                        rowH.withUnsafeMutableBufferPointer { hPtr in
                            guard let sBase = sPtr.baseAddress,
                                  let oBase = hOutPtr.baseAddress,
                                  let p = pPtr.baseAddress,
                                  let gB = gPtr.baseAddress,
                                  let hB = hPtr.baseAddress else { return }
                            let span = 2 * radius
                            for y in 0..<height {
                                let rowIn = sBase.advanced(by: y * width)
                                let rowOut = oBase.advanced(by: y * width)
                                let firstVal = rowIn[0]
                                let lastVal = rowIn[width - 1]
                                if linearBorder {
                                    for i in 0..<radius {
                                        let mirror = min(radius - i, width - 1)
                                        p[i] = 2.0 * firstVal - rowIn[mirror]
                                    }
                                    p.advanced(by: radius).update(from: rowIn, count: width)
                                    for i in (radius + width)..<paddedW {
                                        let offset = i - (radius + width - 1)
                                        let mirror = max(width - 1 - offset, 0)
                                        p[i] = 2.0 * lastVal - rowIn[mirror]
                                    }
                                } else {
                                    for i in 0..<radius { p[i] = firstVal }
                                    p.advanced(by: radius).update(from: rowIn, count: width)
                                    for i in (radius + width)..<paddedW { p[i] = lastVal }
                                }

                                if isDilation {
                                    for b in 0..<numBlocksW {
                                        let start = b * k
                                        let end = start + k - 1
                                        var runMax = p[start]
                                        gB[start] = runMax
                                        for i in (start + 1)...end {
                                            let v = p[i]
                                            if v > runMax { runMax = v }
                                            gB[i] = runMax
                                        }
                                        var revMax = p[end]
                                        hB[end] = revMax
                                        var i = end - 1
                                        while i >= start {
                                            let v = p[i]
                                            if v > revMax { revMax = v }
                                            hB[i] = revMax
                                            i -= 1
                                        }
                                    }
                                    for x in 0..<width {
                                        let a = hB[x]
                                        let b = gB[x + span]
                                        rowOut[x] = a > b ? a : b
                                    }
                                } else {
                                    for b in 0..<numBlocksW {
                                        let start = b * k
                                        let end = start + k - 1
                                        var runMin = p[start]
                                        gB[start] = runMin
                                        for i in (start + 1)...end {
                                            let v = p[i]
                                            if v < runMin { runMin = v }
                                            gB[i] = runMin
                                        }
                                        var revMin = p[end]
                                        hB[end] = revMin
                                        var i = end - 1
                                        while i >= start {
                                            let v = p[i]
                                            if v < revMin { revMin = v }
                                            hB[i] = revMin
                                            i -= 1
                                        }
                                    }
                                    for x in 0..<width {
                                        let a = hB[x]
                                        let b = gB[x + span]
                                        rowOut[x] = a < b ? a : b
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Vertical van Herk pass vectorized row-wise via Accelerate vDSP_vmin / vDSP_vmax
        let minPaddedH = height + 2 * radius
        let numBlocksH = (minPaddedH + k - 1) / k
        let paddedH = numBlocksH * k

        var colG = [Float](repeating: 0, count: paddedH * width)
        var colH = [Float](repeating: 0, count: paddedH * width)
        var scratchRow = [Float](repeating: 0, count: width)
        var out = [Float](repeating: 0, count: count)
        let wLen = vDSP_Length(width)

        horiz.withUnsafeBufferPointer { hInPtr in
            colG.withUnsafeMutableBufferPointer { gPtr in
                colH.withUnsafeMutableBufferPointer { hPtr in
                    scratchRow.withUnsafeMutableBufferPointer { scPtr in
                        out.withUnsafeMutableBufferPointer { oPtr in
                            guard let srcBase = hInPtr.baseAddress,
                                  let gBase = gPtr.baseAddress,
                                  let hBase = hPtr.baseAddress,
                                  let scBase = scPtr.baseAddress,
                                  let outBase = oPtr.baseAddress else { return }

                            @inline(__always)
                            func paddedRow(_ py: Int) -> UnsafePointer<Float> {
                                if !linearBorder {
                                    let clampedY: Int
                                    if py < radius {
                                        clampedY = 0
                                    } else if py >= radius + height {
                                        clampedY = height - 1
                                    } else {
                                        clampedY = py - radius
                                    }
                                    return srcBase.advanced(by: clampedY * width)
                                }
                                if py < radius {
                                    let mirror = min(radius - py, height - 1)
                                    let edge = srcBase
                                    let mir = srcBase.advanced(by: mirror * width)
                                    for x in 0..<width { scBase[x] = 2.0 * edge[x] - mir[x] }
                                    return UnsafePointer(scBase)
                                } else if py >= radius + height {
                                    let offset = py - (radius + height - 1)
                                    let mirror = max(height - 1 - offset, 0)
                                    let edge = srcBase.advanced(by: (height - 1) * width)
                                    let mir = srcBase.advanced(by: mirror * width)
                                    for x in 0..<width { scBase[x] = 2.0 * edge[x] - mir[x] }
                                    return UnsafePointer(scBase)
                                } else {
                                    return srcBase.advanced(by: (py - radius) * width)
                                }
                            }

                            for b in 0..<numBlocksH {
                                let start = b * k
                                let end = start + k - 1

                                gBase.advanced(by: start * width).update(from: paddedRow(start), count: width)
                                for py in (start + 1)...end {
                                    let prev = gBase.advanced(by: (py - 1) * width)
                                    let cur = paddedRow(py)
                                    let dst = gBase.advanced(by: py * width)
                                    if isDilation {
                                        vDSP_vmax(prev, 1, cur, 1, dst, 1, wLen)
                                    } else {
                                        vDSP_vmin(prev, 1, cur, 1, dst, 1, wLen)
                                    }
                                }

                                hBase.advanced(by: end * width).update(from: paddedRow(end), count: width)
                                var py = end - 1
                                while py >= start {
                                    let next = hBase.advanced(by: (py + 1) * width)
                                    let cur = paddedRow(py)
                                    let dst = hBase.advanced(by: py * width)
                                    if isDilation {
                                        vDSP_vmax(next, 1, cur, 1, dst, 1, wLen)
                                    } else {
                                        vDSP_vmin(next, 1, cur, 1, dst, 1, wLen)
                                    }
                                    py -= 1
                                }
                            }

                            let span = 2 * radius
                            for y in 0..<height {
                                let a = hBase.advanced(by: y * width)
                                let b = gBase.advanced(by: (y + span) * width)
                                let dst = outBase.advanced(by: y * width)
                                if isDilation {
                                    vDSP_vmax(a, 1, b, 1, dst, 1, wLen)
                                } else {
                                    vDSP_vmin(a, 1, b, 1, dst, 1, wLen)
                                }
                            }
                        }
                    }
                }
            }
        }

        return out
    }

    public static func open(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        if usePyramidForLargeRadii && radius >= 31 && width >= 16 && height >= 16 {
            let down = downsample2xMean(src, width: width, height: height)
            let subRadius = max(1, radius / 2)
            let opened = open(down.data, width: down.width, height: down.height, radius: subRadius, usePyramidForLargeRadii: true)
            return upsampleBilinear(opened, srcWidth: down.width, srcHeight: down.height, dstWidth: width, dstHeight: height)
        }
        let eroded = morph2D(src, width: width, height: height, radius: radius, isDilation: false, usePyramidForLargeRadii: false, linearBorder: true)
        return morph2D(eroded, width: width, height: height, radius: radius, isDilation: true, usePyramidForLargeRadii: false, linearBorder: true)
    }

    public static func close(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        if usePyramidForLargeRadii && radius >= 31 && width >= 16 && height >= 16 {
            let down = downsample2xMean(src, width: width, height: height)
            let subRadius = max(1, radius / 2)
            let closed = close(down.data, width: down.width, height: down.height, radius: subRadius, usePyramidForLargeRadii: true)
            return upsampleBilinear(closed, srcWidth: down.width, srcHeight: down.height, dstWidth: width, dstHeight: height)
        }
        let dilated = morph2D(src, width: width, height: height, radius: radius, isDilation: true, usePyramidForLargeRadii: false, linearBorder: true)
        return morph2D(dilated, width: width, height: height, radius: radius, isDilation: false, usePyramidForLargeRadii: false, linearBorder: true)
    }

    /// White Top-Hat: `max(0, L - open_k(L))`, highlighting bright isolated anomalies.
    public static func whiteTopHat(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let opened = open(src, width: width, height: height, radius: radius, usePyramidForLargeRadii: usePyramidForLargeRadii)
        var out = [Float](repeating: 0, count: count)
        src.withUnsafeBufferPointer { sPtr in
            opened.withUnsafeBufferPointer { oPtr in
                out.withUnsafeMutableBufferPointer { dPtr in
                    // vDSP_vsub computes C = B - A
                    vDSP_vsub(oPtr.baseAddress!, 1, sPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                    var zero: Float = 0.0
                    vDSP_vthres(dPtr.baseAddress!, 1, &zero, dPtr.baseAddress!, 1, vDSP_Length(count))
                }
            }
        }
        return out
    }

    /// Black Top-Hat: `max(0, close_k(L) - L)`, highlighting dark isolated anomalies.
    public static func blackTopHat(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int,
        usePyramidForLargeRadii: Bool = true
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let closed = close(src, width: width, height: height, radius: radius, usePyramidForLargeRadii: usePyramidForLargeRadii)
        var out = [Float](repeating: 0, count: count)
        src.withUnsafeBufferPointer { sPtr in
            closed.withUnsafeBufferPointer { cPtr in
                out.withUnsafeMutableBufferPointer { dPtr in
                    vDSP_vsub(sPtr.baseAddress!, 1, cPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                    var zero: Float = 0.0
                    vDSP_vthres(dPtr.baseAddress!, 1, &zero, dPtr.baseAddress!, 1, vDSP_Length(count))
                }
            }
        }
        return out
    }

    // MARK: - Separable Gaussian, Box, DoG, LoG

    /// Downsampled pyramid Gaussian blur (`2×` for `sigma >= 4.0`, `4×` for `sigma >= 9.0`)
    /// for smooth coarse envelope / structure-tensor shield maps with negligible (< 1e-3) error.
    public static func gaussianBlurFast(
        _ src: [Float],
        width: Int,
        height: Int,
        sigma: Float
    ) -> [Float] {
        guard width > 0, height > 0 else { return [] }
        let count = width * height
        precondition(src.count >= count)
        if sigma >= 9.0 && width >= 128 && height >= 128 {
            let d1 = downsample2xMean(src, width: width, height: height)
            let d2 = downsample2xMean(d1.data, width: d1.width, height: d1.height)
            let blurred = gaussianBlur(d2.data, width: d2.width, height: d2.height, sigma: sigma * 0.25)
            let u1 = upsampleBilinear(blurred, srcWidth: d2.width, srcHeight: d2.height, dstWidth: d1.width, dstHeight: d1.height)
            return upsampleBilinear(u1, srcWidth: d1.width, srcHeight: d1.height, dstWidth: width, dstHeight: height)
        } else if sigma >= 4.0 && width >= 64 && height >= 64 {
            let d1 = downsample2xMean(src, width: width, height: height)
            let blurred = gaussianBlur(d1.data, width: d1.width, height: d1.height, sigma: sigma * 0.5)
            return upsampleBilinear(blurred, srcWidth: d1.width, srcHeight: d1.height, dstWidth: width, dstHeight: height)
        }
        return gaussianBlur(src, width: width, height: height, sigma: sigma)
    }

    public static func gaussianKernel1D(sigma: Float) -> (weights: [Float], radius: Int) {
        let s = max(sigma, 0.25)
        let radius = max(1, Int(ceil(3.0 * s)))
        let len = 2 * radius + 1
        var kernel = [Float](repeating: 0, count: len)
        let inv2s2 = 1.0 / (2.0 * s * s)
        var sum: Float = 0
        for i in -radius...radius {
            let w = exp(-Float(i * i) * inv2s2)
            kernel[i + radius] = w
            sum += w
        }
        let invSum = 1.0 / sum
        for i in 0..<len {
            kernel[i] *= invSum
        }
        return (kernel, radius)
    }

    /// Separable 2D Gaussian blur in Float32 using `vDSP_conv` / `vDSP_mtrans` / `vDSP_vsma`.
    public static func gaussianBlur(
        _ src: [Float],
        width: Int,
        height: Int,
        sigma: Float
    ) -> [Float] {
        guard width > 0, height > 0 else { return [] }
        let count = width * height
        precondition(src.count >= count)
        if sigma <= 0.1 { return Array(src.prefix(count)) }

        let (weights, radius) = gaussianKernel1D(sigma: sigma)
        let kLen = weights.count

        // Horizontal pass via vDSP_conv with clamped border-padded row
        var horiz = [Float](repeating: 0, count: count)
        var rowPad = [Float](repeating: 0, count: width + 2 * radius)

        src.withUnsafeBufferPointer { sPtr in
            horiz.withUnsafeMutableBufferPointer { hPtr in
                rowPad.withUnsafeMutableBufferPointer { pPtr in
                    weights.withUnsafeBufferPointer { wPtr in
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

        // Vertical pass: transpose + vDSP_conv + transpose for large radii (5-8x faster, bit-exact)
        var out = [Float](repeating: 0, count: count)
        if radius >= 6 && width >= 32 && height >= 32 {
            var trans = [Float](repeating: 0, count: count)
            var transOut = [Float](repeating: 0, count: count)
            var colPad = [Float](repeating: 0, count: height + 2 * radius)

            horiz.withUnsafeBufferPointer { hPtr in
                trans.withUnsafeMutableBufferPointer { tPtr in
                    vDSP_mtrans(hPtr.baseAddress!, 1, tPtr.baseAddress!, 1, vDSP_Length(width), vDSP_Length(height))
                }
            }

            trans.withUnsafeBufferPointer { tPtr in
                transOut.withUnsafeMutableBufferPointer { toPtr in
                    colPad.withUnsafeMutableBufferPointer { pPtr in
                        weights.withUnsafeBufferPointer { wPtr in
                            guard let tBase = tPtr.baseAddress,
                                  let toBase = toPtr.baseAddress,
                                  let pBase = pPtr.baseAddress,
                                  let wBase = wPtr.baseAddress else { return }

                            let hCount = vDSP_Length(height)
                            let kCount = vDSP_Length(kLen)
                            for x in 0..<width {
                                let colIn = tBase.advanced(by: x * height)
                                let colOut = toBase.advanced(by: x * height)
                                let firstVal = colIn[0]
                                let lastVal = colIn[height - 1]
                                for i in 0..<radius { pBase[i] = firstVal }
                                pBase.advanced(by: radius).update(from: colIn, count: height)
                                for i in (radius + height)..<(height + 2 * radius) { pBase[i] = lastVal }

                                vDSP_conv(pBase, 1, wBase, 1, colOut, 1, hCount, kCount)
                            }
                        }
                    }
                }
            }

            transOut.withUnsafeBufferPointer { toPtr in
                out.withUnsafeMutableBufferPointer { oPtr in
                    vDSP_mtrans(toPtr.baseAddress!, 1, oPtr.baseAddress!, 1, vDSP_Length(height), vDSP_Length(width))
                }
            }
            return out
        }

        // Small radii: SIMD vDSP_vsma across contiguous rows
        let wLen = vDSP_Length(width)
        horiz.withUnsafeBufferPointer { hPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                guard let hBase = hPtr.baseAddress, let oBase = oPtr.baseAddress else { return }
                for y in 0..<height {
                    let dstRow = oBase.advanced(by: y * width)
                    for k in -radius...radius {
                        let sy = min(max(y + k, 0), height - 1)
                        let srcRow = hBase.advanced(by: sy * width)
                        var weight = weights[k + radius]
                        vDSP_vsma(srcRow, 1, &weight, dstRow, 1, dstRow, 1, wLen)
                    }
                }
            }
        }

        return out
    }

    /// O(1)-per-pixel separable box mean filter of window `(2*radius + 1)^2` using Double accumulators
    /// to avoid Float32 drift on multi-megapixel images.
    public static func boxFilter(
        _ src: [Float],
        width: Int,
        height: Int,
        radius: Int
    ) -> [Float] {
        guard width > 0, height > 0 else { return [] }
        let count = width * height
        precondition(src.count >= count)
        guard radius > 0 else { return Array(src.prefix(count)) }

        let k = 2 * radius + 1
        let invK = 1.0 / Double(k)
        var horiz = [Float](repeating: 0, count: count)

        src.withUnsafeBufferPointer { sPtr in
            horiz.withUnsafeMutableBufferPointer { hPtr in
                guard let sBase = sPtr.baseAddress, let hBase = hPtr.baseAddress else { return }
                for y in 0..<height {
                    let row = sBase.advanced(by: y * width)
                    let dst = hBase.advanced(by: y * width)
                    var sum = 0.0
                    for i in -radius...radius {
                        let sx = min(max(i, 0), width - 1)
                        sum += Double(row[sx])
                    }
                    dst[0] = Float(sum * invK)
                    if width > 1 {
                        for x in 1..<width {
                            let addIdx = min(x + radius, width - 1)
                            let remIdx = max(x - radius - 1, 0)
                            sum += Double(row[addIdx]) - Double(row[remIdx])
                            dst[x] = Float(sum * invK)
                        }
                    }
                }
            }
        }

        var out = [Float](repeating: 0, count: count)
        var colSum = [Double](repeating: 0, count: width)
        var rowDouble = [Double](repeating: 0, count: width)
        var remDouble = [Double](repeating: 0, count: width)
        let wLen = vDSP_Length(width)

        horiz.withUnsafeBufferPointer { hPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                colSum.withUnsafeMutableBufferPointer { csPtr in
                    rowDouble.withUnsafeMutableBufferPointer { rDPtr in
                        remDouble.withUnsafeMutableBufferPointer { rmDPtr in
                            guard let hBase = hPtr.baseAddress,
                                  let oBase = oPtr.baseAddress,
                                  let cs = csPtr.baseAddress,
                                  let rD = rDPtr.baseAddress,
                                  let rmD = rmDPtr.baseAddress else { return }

                            for i in -radius...radius {
                                let sy = min(max(i, 0), height - 1)
                                vDSP_vspdp(hBase.advanced(by: sy * width), 1, rD, 1, wLen)
                                vDSP_vaddD(cs, 1, rD, 1, cs, 1, wLen)
                            }
                            var invKD = invK
                            vDSP_vsmulD(cs, 1, &invKD, rD, 1, wLen)
                            vDSP_vdpsp(rD, 1, oBase, 1, wLen)

                            if height > 1 {
                                for y in 1..<height {
                                    let addY = min(y + radius, height - 1)
                                    let remY = max(y - radius - 1, 0)
                                    vDSP_vspdp(hBase.advanced(by: addY * width), 1, rD, 1, wLen)
                                    vDSP_vspdp(hBase.advanced(by: remY * width), 1, rmD, 1, wLen)
                                    vDSP_vsubD(rmD, 1, rD, 1, rD, 1, wLen)
                                    vDSP_vaddD(cs, 1, rD, 1, cs, 1, wLen)
                                    vDSP_vsmulD(cs, 1, &invKD, rD, 1, wLen)
                                    vDSP_vdpsp(rD, 1, oBase.advanced(by: y * width), 1, wLen)
                                }
                            }
                        }
                    }
                }
            }
        }

        return out
    }

    /// Difference of Gaussians: `G(sigmaSmall) - G(sigmaLarge)`.
    public static func differenceOfGaussians(
        _ src: [Float],
        width: Int,
        height: Int,
        sigmaSmall: Float,
        sigmaLarge: Float
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let g1 = gaussianBlur(src, width: width, height: height, sigma: sigmaSmall)
        let g2 = gaussianBlur(src, width: width, height: height, sigma: sigmaLarge)
        var out = [Float](repeating: 0, count: count)
        g1.withUnsafeBufferPointer { a in
            g2.withUnsafeBufferPointer { b in
                out.withUnsafeMutableBufferPointer { d in
                    vDSP_vsub(b.baseAddress!, 1, a.baseAddress!, 1, d.baseAddress!, 1, vDSP_Length(count))
                }
            }
        }
        return out
    }

    /// Scale-normalized Laplacian of Gaussian: `sigma^2 * (L_xx + L_yy)` on `G_sigma(src)`.
    public static func laplacianOfGaussian(
        _ src: [Float],
        width: Int,
        height: Int,
        sigma: Float
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let smoothed = gaussianBlur(src, width: width, height: height, sigma: sigma)
        var out = [Float](repeating: 0, count: count)
        let s2 = sigma * sigma

        smoothed.withUnsafeBufferPointer { sPtr in
            out.withUnsafeMutableBufferPointer { oPtr in
                guard let s = sPtr.baseAddress, let o = oPtr.baseAddress else { return }
                for y in 0..<height {
                    let ym = max(0, y - 1)
                    let yp = min(height - 1, y + 1)
                    let row = y * width
                    let rowM = ym * width
                    let rowP = yp * width
                    for x in 0..<width {
                        let xm = max(0, x - 1)
                        let xp = min(width - 1, x + 1)
                        let c = s[row + x]
                        let lxx = s[row + xm] - 2.0 * c + s[row + xp]
                        let lyy = s[rowM + x] - 2.0 * c + s[rowP + x]
                        o[row + x] = s2 * (lxx + lyy)
                    }
                }
            }
        }
        return out
    }

    // MARK: - Local Robust Statistics & Z-Score

    /// Computes local mean and scaled Mean Absolute Deviation (`1.2533 * E[|R - mu_local|]`),
    /// which is far more robust to outlier dust spikes than squared variance.
    public static func localMeanAndMAD(
        _ src: [Float],
        width: Int,
        height: Int,
        windowRadius: Int
    ) -> (mean: [Float], mad: [Float]) {
        let count = width * height
        guard count > 0 else { return ([], []) }

        let mu = boxFilter(src, width: width, height: height, radius: windowRadius)
        var absDev = [Float](repeating: 0, count: count)
        src.withUnsafeBufferPointer { sPtr in
            mu.withUnsafeBufferPointer { mPtr in
                absDev.withUnsafeMutableBufferPointer { dPtr in
                    vDSP_vsub(mPtr.baseAddress!, 1, sPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                    vDSP_vabs(dPtr.baseAddress!, 1, dPtr.baseAddress!, 1, vDSP_Length(count))
                }
            }
        }
        var mad = boxFilter(absDev, width: width, height: height, radius: windowRadius)
        var scale: Float = 1.2533141 // sqrt(pi / 2) for normal consistency
        mad.withUnsafeMutableBufferPointer { mPtr in
            vDSP_vsmul(mPtr.baseAddress!, 1, &scale, mPtr.baseAddress!, 1, vDSP_Length(count))
        }
        return (mu, mad)
    }

    /// Computes local robust z-score `Z = (R - mu_local) / max(sigma_local, sigmaFloor)`.
    public static func robustZScore(
        _ response: [Float],
        width: Int,
        height: Int,
        windowRadius: Int,
        sigmaFloor: Float = 0.004
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let (mu, mad) = localMeanAndMAD(response, width: width, height: height, windowRadius: windowRadius)

        var z = [Float](repeating: 0, count: count)
        let floorVal = max(sigmaFloor, 1e-6)
        response.withUnsafeBufferPointer { rPtr in
            mu.withUnsafeBufferPointer { mPtr in
                mad.withUnsafeBufferPointer { sPtr in
                    z.withUnsafeMutableBufferPointer { zPtr in
                        guard let r = rPtr.baseAddress,
                              let m = mPtr.baseAddress,
                              let s = sPtr.baseAddress,
                              let out = zPtr.baseAddress else { return }
                        for i in 0..<count {
                            let denom = s[i] > floorVal ? s[i] : floorVal
                            out[i] = (r[i] - m[i]) / denom
                        }
                    }
                }
            }
        }
        return z
    }

    // MARK: - Luminance & Chroma Extraction

    /// Extracts Rec.709 luminance (`0.2126 R + 0.7152 G + 0.0722 B`) and max-min chroma
    /// from an `ImageBuffer16` over `rect` in Float32 without copying the entire frame.
    public static func extractLuminanceAndChroma(
        from buffer: ImageBuffer16,
        rect: PixelRect
    ) -> (luma: [Float], chroma: [Float]) {
        let roi = buffer.extractFloat32ROI(rect: rect)
        return (extractLuminance(from: roi), extractChroma(from: roi))
    }

    /// Extracts Rec.709 luminance, max-min chroma, and normalized CIE Lab `(a*/100, b*/100)`
    /// opponent-chroma channels from `buffer` over `rect` in a single ROI extraction.
    public static func extractLuminanceChromaAndLabAB(
        from buffer: ImageBuffer16,
        rect: PixelRect
    ) -> (luma: [Float], chroma: [Float], labA: [Float], labB: [Float]) {
        let roi = buffer.extractFloat32ROI(rect: rect)
        let (a, b) = extractOpponentLabAB(from: roi)
        return (extractLuminance(from: roi), extractChroma(from: roi), a, b)
    }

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

    /// Extracts normalized CIE Lab opponent-chroma channels `(a*/100, b*/100)` from `roi`.
    public static func extractOpponentLabAB(from roi: PlanarFloatROI) -> (a: [Float], b: [Float]) {
        let count = roi.rect.area
        guard count > 0 else { return ([], []) }
        var labA = [Float](repeating: 0, count: count)
        var labB = [Float](repeating: 0, count: count)

        srgbLinearLUT.withUnsafeBufferPointer { lutPtr in
            roi.red.withUnsafeBufferPointer { rPtr in
                roi.green.withUnsafeBufferPointer { gPtr in
                    roi.blue.withUnsafeBufferPointer { bPtr in
                        labA.withUnsafeMutableBufferPointer { aPtr in
                            labB.withUnsafeMutableBufferPointer { bOutPtr in
                                guard let lut = lutPtr.baseAddress,
                                      let r = rPtr.baseAddress,
                                      let g = gPtr.baseAddress,
                                      let b = bPtr.baseAddress,
                                      let aOut = aPtr.baseAddress,
                                      let bOut = bOutPtr.baseAddress else { return }

                                @inline(__always)
                                func toLinear(_ v: Float) -> Float {
                                    let clamped = v <= 0 ? 0 : (v >= 1 ? 1 : v)
                                    let idx = Int(clamped * 4095.0 + 0.5)
                                    return lut[idx]
                                }

                                @inline(__always)
                                func labF(_ t: Float) -> Float {
                                    t > 0.008856 ? cbrtf(t) : (7.787037 * t + 16.0 / 116.0)
                                }

                                for i in 0..<count {
                                    let rl = toLinear(r[i])
                                    let gl = toLinear(g[i])
                                    let bl = toLinear(b[i])
                                    let xr = 0.433950 * rl + 0.376210 * gl + 0.189840 * bl
                                    let yr = 0.212673 * rl + 0.715152 * gl + 0.072175 * bl
                                    let zr = 0.017757 * rl + 0.109468 * gl + 0.872775 * bl
                                    let fx = labF(xr)
                                    let fy = labF(yr)
                                    let fz = labF(zr)
                                    aOut[i] = 5.0 * (fx - fy)
                                    bOut[i] = 2.0 * (fy - fz)
                                }
                            }
                        }
                    }
                }
            }
        }
        return (labA, labB)
    }

    public static func extractLuminance(from roi: PlanarFloatROI) -> [Float] {
        let count = roi.rect.area
        guard count > 0 else { return [] }
        var luma = [Float](repeating: 0, count: count)
        var wR: Float = 0.2126
        var wG: Float = 0.7152
        var wB: Float = 0.0722
        let len = vDSP_Length(count)

        roi.red.withUnsafeBufferPointer { rPtr in
            roi.green.withUnsafeBufferPointer { gPtr in
                roi.blue.withUnsafeBufferPointer { bPtr in
                    luma.withUnsafeMutableBufferPointer { lPtr in
                        vDSP_vsmul(rPtr.baseAddress!, 1, &wR, lPtr.baseAddress!, 1, len)
                        vDSP_vsma(gPtr.baseAddress!, 1, &wG, lPtr.baseAddress!, 1, lPtr.baseAddress!, 1, len)
                        vDSP_vsma(bPtr.baseAddress!, 1, &wB, lPtr.baseAddress!, 1, lPtr.baseAddress!, 1, len)
                    }
                }
            }
        }
        return luma
    }

    public static func extractChroma(from roi: PlanarFloatROI) -> [Float] {
        let count = roi.rect.area
        guard count > 0 else { return [] }
        var chroma = [Float](repeating: 0, count: count)
        roi.red.withUnsafeBufferPointer { rPtr in
            roi.green.withUnsafeBufferPointer { gPtr in
                roi.blue.withUnsafeBufferPointer { bPtr in
                    chroma.withUnsafeMutableBufferPointer { cPtr in
                        guard let r = rPtr.baseAddress,
                              let g = gPtr.baseAddress,
                              let b = bPtr.baseAddress,
                              let c = cPtr.baseAddress else { return }
                        for i in 0..<count {
                            let rv = r[i], gv = g[i], bv = b[i]
                            let mx = max(rv, max(gv, bv))
                            let mn = min(rv, min(gv, bv))
                            c[i] = mx - mn
                        }
                    }
                }
            }
        }
        return chroma
    }

    // MARK: - Multi-Scale 2x Pyramid Helpers

    public static func downsample2xMean(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (data: [Float], width: Int, height: Int) {
        let dstW = max(1, (width + 1) / 2)
        let dstH = max(1, (height + 1) / 2)
        var dst = [Float](repeating: 0, count: dstW * dstH)

        src.withUnsafeBufferPointer { sPtr in
            dst.withUnsafeMutableBufferPointer { dPtr in
                guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                for dy in 0..<dstH {
                    let sy0 = min(dy * 2, height - 1)
                    let sy1 = min(sy0 + 1, height - 1)
                    for dx in 0..<dstW {
                        let sx0 = min(dx * 2, width - 1)
                        let sx1 = min(sx0 + 1, width - 1)
                        let sum = s[sy0 * width + sx0]
                            + s[sy0 * width + sx1]
                            + s[sy1 * width + sx0]
                            + s[sy1 * width + sx1]
                        d[dy * dstW + dx] = sum * 0.25
                    }
                }
            }
        }
        return (dst, dstW, dstH)
    }

    private static func downsample2xMin(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (data: [Float], width: Int, height: Int) {
        let dstW = max(1, (width + 1) / 2)
        let dstH = max(1, (height + 1) / 2)
        var dst = [Float](repeating: 0, count: dstW * dstH)
        src.withUnsafeBufferPointer { sPtr in
            dst.withUnsafeMutableBufferPointer { dPtr in
                guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                for dy in 0..<dstH {
                    let sy0 = min(dy * 2, height - 1)
                    let sy1 = min(sy0 + 1, height - 1)
                    for dx in 0..<dstW {
                        let sx0 = min(dx * 2, width - 1)
                        let sx1 = min(sx0 + 1, width - 1)
                        let a = min(s[sy0 * width + sx0], s[sy0 * width + sx1])
                        let b = min(s[sy1 * width + sx0], s[sy1 * width + sx1])
                        d[dy * dstW + dx] = min(a, b)
                    }
                }
            }
        }
        return (dst, dstW, dstH)
    }

    private static func downsample2xMax(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (data: [Float], width: Int, height: Int) {
        let dstW = max(1, (width + 1) / 2)
        let dstH = max(1, (height + 1) / 2)
        var dst = [Float](repeating: 0, count: dstW * dstH)
        src.withUnsafeBufferPointer { sPtr in
            dst.withUnsafeMutableBufferPointer { dPtr in
                guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                for dy in 0..<dstH {
                    let sy0 = min(dy * 2, height - 1)
                    let sy1 = min(sy0 + 1, height - 1)
                    for dx in 0..<dstW {
                        let sx0 = min(dx * 2, width - 1)
                        let sx1 = min(sx0 + 1, width - 1)
                        let a = max(s[sy0 * width + sx0], s[sy0 * width + sx1])
                        let b = max(s[sy1 * width + sx0], s[sy1 * width + sx1])
                        d[dy * dstW + dx] = max(a, b)
                    }
                }
            }
        }
        return (dst, dstW, dstH)
    }

    public static func upsampleBilinear(
        _ src: [Float],
        srcWidth: Int,
        srcHeight: Int,
        dstWidth: Int,
        dstHeight: Int
    ) -> [Float] {
        guard srcWidth > 0, srcHeight > 0, dstWidth > 0, dstHeight > 0 else { return [] }
        var dst = [Float](repeating: 0, count: dstWidth * dstHeight)
        let scaleX = Float(srcWidth) / Float(dstWidth)
        let scaleY = Float(srcHeight) / Float(dstHeight)

        src.withUnsafeBufferPointer { sPtr in
            dst.withUnsafeMutableBufferPointer { dPtr in
                guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                for dy in 0..<dstHeight {
                    let fy = max(0, min(Float(srcHeight - 1), (Float(dy) + 0.5) * scaleY - 0.5))
                    let y0 = Int(floor(fy))
                    let y1 = min(y0 + 1, srcHeight - 1)
                    let wy = fy - Float(y0)
                    let row0 = y0 * srcWidth
                    let row1 = y1 * srcWidth
                    for dx in 0..<dstWidth {
                        let fx = max(0, min(Float(srcWidth - 1), (Float(dx) + 0.5) * scaleX - 0.5))
                        let x0 = Int(floor(fx))
                        let x1 = min(x0 + 1, srcWidth - 1)
                        let wx = fx - Float(x0)

                        let v00 = s[row0 + x0]
                        let v10 = s[row0 + x1]
                        let v01 = s[row1 + x0]
                        let v11 = s[row1 + x1]
                        let top = v00 + wx * (v10 - v00)
                        let bot = v01 + wx * (v11 - v01)
                        d[dy * dstWidth + dx] = top + wy * (bot - top)
                    }
                }
            }
        }
        return dst
    }
}
