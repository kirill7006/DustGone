import Accelerate
import CoreGraphics
import Foundation

public struct ImageBuffer16: @unchecked Sendable {
    public let width: Int
    public let height: Int
    public let sourceBitDepth: Int
    public private(set) var pixels: [UInt16]
    public private(set) var pixels8: [UInt8]?
    public let alpha: [UInt16]?
    public let alpha8: [UInt8]?
    public let colorSpace: CGColorSpace
    public let iccProfileData: Data?
    public var metadata: [String: Any]
    public let originalOrientation: UInt32
    public let sourceURL: URL?
    public let sourceIsGrayscale: Bool

    public init(
        width: Int,
        height: Int,
        sourceBitDepth: Int,
        pixels: [UInt16],
        pixels8: [UInt8]? = nil,
        alpha: [UInt16]? = nil,
        alpha8: [UInt8]? = nil,
        colorSpace: CGColorSpace,
        iccProfileData: Data? = nil,
        metadata: [String: Any] = [:],
        originalOrientation: UInt32 = 1,
        sourceURL: URL? = nil,
        sourceIsGrayscale: Bool = false
    ) {
        precondition(width >= 0 && height >= 0, "Image dimensions must be non-negative")
        precondition(sourceBitDepth == 8 || sourceBitDepth == 16, "sourceBitDepth must be 8 or 16")
        let expectedRGB = width * height * 3
        precondition(pixels.count == expectedRGB, "pixels count (\(pixels.count)) must equal width * height * 3 (\(expectedRGB))")
        if let pixels8 {
            precondition(pixels8.count == expectedRGB, "pixels8 count must equal width * height * 3")
        }
        if let alpha {
            precondition(alpha.count == width * height, "alpha count must equal width * height")
        }
        if let alpha8 {
            precondition(alpha8.count == width * height, "alpha8 count must equal width * height")
        }

        self.width = width
        self.height = height
        self.sourceBitDepth = sourceBitDepth
        self.pixels = pixels
        self.pixels8 = pixels8
        self.alpha = alpha
        self.alpha8 = alpha8
        self.colorSpace = colorSpace
        self.iccProfileData = iccProfileData ?? (colorSpace.copyICCData() as Data?)
        self.metadata = metadata
        self.originalOrientation = originalOrientation
        self.sourceURL = sourceURL
        self.sourceIsGrayscale = sourceIsGrayscale
    }

    /// Creates an ImageBuffer16 from an 8-bit interleaved RGB buffer, preserving exact 8-bit values.
    public static func fromRGB8(
        width: Int,
        height: Int,
        rgb8: [UInt8],
        alpha8: [UInt8]? = nil,
        colorSpace: CGColorSpace,
        iccProfileData: Data? = nil,
        metadata: [String: Any] = [:],
        originalOrientation: UInt32 = 1,
        sourceURL: URL? = nil,
        sourceIsGrayscale: Bool = false
    ) -> ImageBuffer16 {
        let count = width * height * 3
        precondition(rgb8.count == count)
        var rgb16 = [UInt16](repeating: 0, count: count)
        rgb8.withUnsafeBufferPointer { src in
            rgb16.withUnsafeMutableBufferPointer { dst in
                for i in 0..<count {
                    dst[i] = UInt16(src[i]) &* 257
                }
            }
        }
        var alpha16: [UInt16]?
        if let alpha8 {
            let pxCount = width * height
            precondition(alpha8.count == pxCount)
            var a16 = [UInt16](repeating: 0, count: pxCount)
            for i in 0..<pxCount {
                a16[i] = UInt16(alpha8[i]) &* 257
            }
            alpha16 = a16
        }
        return ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 8,
            pixels: rgb16,
            pixels8: rgb8,
            alpha: alpha16,
            alpha8: alpha8,
            colorSpace: colorSpace,
            iccProfileData: iccProfileData,
            metadata: metadata,
            originalOrientation: originalOrientation,
            sourceURL: sourceURL,
            sourceIsGrayscale: sourceIsGrayscale
        )
    }

    /// Extracts an ROI as planar Float32 channels normalized to [0.0, 1.0] using Accelerate/vDSP.
    public func extractFloat32ROI(rect: PixelRect) -> PlanarFloatROI {
        let clamped = rect.clamped(toWidth: width, height: height)
        guard !clamped.isEmpty else {
            return PlanarFloatROI(rect: .zero, red: [], green: [], blue: [])
        }

        let roiWidth = clamped.width
        let roiHeight = clamped.height
        let area = roiWidth * roiHeight
        let interleavedCount = area * 3

        var interleavedU16 = [UInt16](repeating: 0, count: interleavedCount)
        let rowElements = roiWidth * 3
        pixels.withUnsafeBufferPointer { src in
            interleavedU16.withUnsafeMutableBufferPointer { dst in
                guard let srcBase = src.baseAddress, let dstBase = dst.baseAddress else { return }
                for ry in 0..<roiHeight {
                    let sy = clamped.y + ry
                    let srcOffset = (sy * width + clamped.x) * 3
                    let dstOffset = ry * rowElements
                    dstBase.advanced(by: dstOffset).update(from: srcBase.advanced(by: srcOffset), count: rowElements)
                }
            }
        }

        var interleavedFloat = [Float](repeating: 0, count: interleavedCount)
        interleavedU16.withUnsafeBufferPointer { src in
            interleavedFloat.withUnsafeMutableBufferPointer { dst in
                vDSP_vfltu16(src.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(interleavedCount))
                var inv65535: Float = 1.0 / 65535.0
                vDSP_vsmul(dst.baseAddress!, 1, &inv65535, dst.baseAddress!, 1, vDSP_Length(interleavedCount))
            }
        }

        var red = [Float](repeating: 0, count: area)
        var green = [Float](repeating: 0, count: area)
        var blue = [Float](repeating: 0, count: area)
        var zero: Float = 0.0

        interleavedFloat.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            red.withUnsafeMutableBufferPointer { rDst in
                vDSP_vsadd(base, 3, &zero, rDst.baseAddress!, 1, vDSP_Length(area))
            }
            green.withUnsafeMutableBufferPointer { gDst in
                vDSP_vsadd(base.advanced(by: 1), 3, &zero, gDst.baseAddress!, 1, vDSP_Length(area))
            }
            blue.withUnsafeMutableBufferPointer { bDst in
                vDSP_vsadd(base.advanced(by: 2), 3, &zero, bDst.baseAddress!, 1, vDSP_Length(area))
            }
        }

        return PlanarFloatROI(rect: clamped, red: red, green: green, blue: blue)
    }

    /// Blends restored Float32 planar pixels back into the 16-bit buffer using `featherAlpha` in [0, 1].
    /// Every pixel with `featherAlpha == 0` (or `<= 0` / NaN) is left 100% bit-for-bit identical,
    /// and every modified pixel is recorded in `changedMask`.
    public mutating func applyRestoredROI(
        rect: PixelRect,
        restored: PlanarFloatROI,
        featherAlpha: [Float],
        changedMask: inout BitMask
    ) {
        precondition(restored.rect == rect, "restored.rect must match rect")
        precondition(featherAlpha.count == rect.area, "featherAlpha.count must equal rect.area")
        precondition(changedMask.width == width && changedMask.height == height,
                     "changedMask dimensions must match buffer dimensions")

        let clamped = rect.clamped(toWidth: width, height: height)
        guard !clamped.isEmpty else { return }

        let imgWidth = width
        let hasPixels8 = pixels8 != nil

        if hasPixels8 {
            pixels.withUnsafeMutableBufferPointer { px16 in
                pixels8!.withUnsafeMutableBufferPointer { px8 in
                    Self.applyRestoredPixels(
                        rect: rect,
                        clamped: clamped,
                        imgWidth: imgWidth,
                        restored: restored,
                        featherAlpha: featherAlpha,
                        px16: px16,
                        px8: px8,
                        changedMask: &changedMask
                    )
                }
            }
        } else {
            pixels.withUnsafeMutableBufferPointer { px16 in
                Self.applyRestoredPixels(
                    rect: rect,
                    clamped: clamped,
                    imgWidth: imgWidth,
                    restored: restored,
                    featherAlpha: featherAlpha,
                    px16: px16,
                    px8: nil,
                    changedMask: &changedMask
                )
            }
        }
    }

    private static func applyRestoredPixels(
        rect: PixelRect,
        clamped: PixelRect,
        imgWidth: Int,
        restored: PlanarFloatROI,
        featherAlpha: [Float],
        px16: UnsafeMutableBufferPointer<UInt16>,
        px8: UnsafeMutableBufferPointer<UInt8>?,
        changedMask: inout BitMask
    ) {
        restored.red.withUnsafeBufferPointer { rBuf in
            restored.green.withUnsafeBufferPointer { gBuf in
                restored.blue.withUnsafeBufferPointer { bBuf in
                    featherAlpha.withUnsafeBufferPointer { aBuf in
                        for gy in clamped.y..<clamped.maxY {
                            let ly = gy - rect.y
                            let localRow = ly * rect.width
                            let globalRow = gy * imgWidth
                            for gx in clamped.x..<clamped.maxX {
                                let lx = gx - rect.x
                                let lIdx = localRow + lx
                                let rawAlpha = aBuf[lIdx]
                                // Guarantee bit-for-bit invariance when alpha == 0 (or non-positive / NaN).
                                guard rawAlpha > 0.0 else { continue }

                                let a = rawAlpha >= 1.0 ? Float(1.0) : rawAlpha
                                let dstBase = (globalRow + gx) * 3

                                let rr = min(max(rBuf[lIdx], 0.0), 1.0)
                                let rg = min(max(gBuf[lIdx], 0.0), 1.0)
                                let rb = min(max(bBuf[lIdx], 0.0), 1.0)

                                let outR: Float
                                let outG: Float
                                let outB: Float
                                if a >= 1.0 {
                                    outR = rr
                                    outG = rg
                                    outB = rb
                                } else {
                                    let inv65535: Float = 1.0 / 65535.0
                                    let origR = Float(px16[dstBase]) * inv65535
                                    let origG = Float(px16[dstBase + 1]) * inv65535
                                    let origB = Float(px16[dstBase + 2]) * inv65535
                                    outR = min(max(origR + a * (rr - origR), 0.0), 1.0)
                                    outG = min(max(origG + a * (rg - origG), 0.0), 1.0)
                                    outB = min(max(origB + a * (rb - origB), 0.0), 1.0)
                                }

                                px16[dstBase] = UInt16((outR * 65535.0).rounded())
                                px16[dstBase + 1] = UInt16((outG * 65535.0).rounded())
                                px16[dstBase + 2] = UInt16((outB * 65535.0).rounded())

                                if let px8 {
                                    px8[dstBase] = UInt8((outR * 255.0).rounded())
                                    px8[dstBase + 1] = UInt8((outG * 255.0).rounded())
                                    px8[dstBase + 2] = UInt8((outB * 255.0).rounded())
                                }

                                changedMask.set(gx, gy, true)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Sparse 16-bit Delta Extraction & Application

    /// Extracts packed `[R, G, B]` UInt16 triplets strictly at set bits of `mask` in row-major order.
    public func extractSparseRGB16(mask: BitMask) -> [UInt16] {
        precondition(mask.width == width && mask.height == height, "Mask dimensions must match buffer dimensions")
        let changedCount = mask.setPixelCount
        guard changedCount > 0 else { return [] }

        var packed = [UInt16](repeating: 0, count: changedCount * 3)
        let totalPixels = width * height
        pixels.withUnsafeBufferPointer { pxPtr in
            packed.withUnsafeMutableBufferPointer { dstPtr in
                mask.words.withUnsafeBufferPointer { wPtr in
                    guard let src = pxPtr.baseAddress,
                          let dst = dstPtr.baseAddress,
                          let words = wPtr.baseAddress else { return }
                    var outIdx = 0
                    for wordIdx in 0..<mask.words.count {
                        var w = words[wordIdx]
                        if w == 0 { continue }
                        let basePixel = wordIdx << 6
                        while w != 0 {
                            let bit = w.trailingZeroBitCount
                            let pixelIdx = basePixel + bit
                            if pixelIdx >= totalPixels { break }
                            let sBase = pixelIdx * 3
                            let dBase = outIdx * 3
                            dst[dBase] = src[sBase]
                            dst[dBase + 1] = src[sBase + 1]
                            dst[dBase + 2] = src[sBase + 2]
                            outIdx += 1
                            w &= (w &- 1)
                        }
                    }
                }
            }
        }
        return packed
    }

    /// Writes packed `[R, G, B]` UInt16 triplets at set bits of `mask`, leaving all other pixels bit-identical.
    public mutating func applySparseRGB16(_ packed: [UInt16], mask: BitMask) {
        precondition(mask.width == width && mask.height == height, "Mask dimensions must match buffer dimensions")
        let changedCount = mask.setPixelCount
        precondition(packed.count == changedCount * 3, "Packed sparse pixel count mismatch")
        guard changedCount > 0 else { return }

        let totalPixels = width * height
        let hasPx8 = pixels8 != nil
        pixels.withUnsafeMutableBufferPointer { pxPtr in
            packed.withUnsafeBufferPointer { srcPtr in
                mask.words.withUnsafeBufferPointer { wPtr in
                    guard let dst = pxPtr.baseAddress,
                          let src = srcPtr.baseAddress,
                          let words = wPtr.baseAddress else { return }
                    if hasPx8 {
                        pixels8!.withUnsafeMutableBufferPointer { px8Ptr in
                            guard let dst8 = px8Ptr.baseAddress else { return }
                            var inIdx = 0
                            let scale255 = 255.0 / 65535.0
                            for wordIdx in 0..<mask.words.count {
                                var w = words[wordIdx]
                                if w == 0 { continue }
                                let basePixel = wordIdx << 6
                                while w != 0 {
                                    let bit = w.trailingZeroBitCount
                                    let pixelIdx = basePixel + bit
                                    if pixelIdx >= totalPixels { break }
                                    let dBase = pixelIdx * 3
                                    let sBase = inIdx * 3
                                    let r16 = src[sBase]
                                    let g16 = src[sBase + 1]
                                    let b16 = src[sBase + 2]
                                    dst[dBase] = r16
                                    dst[dBase + 1] = g16
                                    dst[dBase + 2] = b16
                                    dst8[dBase] = UInt8((Double(r16) * scale255).rounded())
                                    dst8[dBase + 1] = UInt8((Double(g16) * scale255).rounded())
                                    dst8[dBase + 2] = UInt8((Double(b16) * scale255).rounded())
                                    inIdx += 1
                                    w &= (w &- 1)
                                }
                            }
                        }
                    } else {
                        var inIdx = 0
                        for wordIdx in 0..<mask.words.count {
                            var w = words[wordIdx]
                            if w == 0 { continue }
                            let basePixel = wordIdx << 6
                            while w != 0 {
                                let bit = w.trailingZeroBitCount
                                let pixelIdx = basePixel + bit
                                if pixelIdx >= totalPixels { break }
                                let dBase = pixelIdx * 3
                                let sBase = inIdx * 3
                                dst[dBase] = src[sBase]
                                dst[dBase + 1] = src[sBase + 1]
                                dst[dBase + 2] = src[sBase + 2]
                                inIdx += 1
                                w &= (w &- 1)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - ROI Slice Helpers for Undo/Redo

    public func sliceRGB16(rect: PixelRect) -> [UInt16] {
        let clamped = rect.clamped(toWidth: width, height: height)
        guard !clamped.isEmpty else { return [] }
        let rowElements = clamped.width * 3
        var out = [UInt16](repeating: 0, count: clamped.area * 3)
        pixels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                for ry in 0..<clamped.height {
                    let sy = clamped.y + ry
                    d.advanced(by: ry * rowElements).update(
                        from: s.advanced(by: (sy * width + clamped.x) * 3),
                        count: rowElements
                    )
                }
            }
        }
        return out
    }

    public func sliceRGB8(rect: PixelRect) -> [UInt8]? {
        guard let pixels8 else { return nil }
        let clamped = rect.clamped(toWidth: width, height: height)
        guard !clamped.isEmpty else { return [] }
        let rowElements = clamped.width * 3
        var out = [UInt8](repeating: 0, count: clamped.area * 3)
        pixels8.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                guard let s = src.baseAddress, let d = dst.baseAddress else { return }
                for ry in 0..<clamped.height {
                    let sy = clamped.y + ry
                    d.advanced(by: ry * rowElements).update(
                        from: s.advanced(by: (sy * width + clamped.x) * 3),
                        count: rowElements
                    )
                }
            }
        }
        return out
    }

    public mutating func writeSlice(rect: PixelRect, rgb16: [UInt16], rgb8: [UInt8]?) {
        let clamped = rect.clamped(toWidth: width, height: height)
        guard !clamped.isEmpty else { return }
        let imgWidth = width
        let rowElements = clamped.width * 3
        precondition(rgb16.count == clamped.area * 3, "rgb16 slice size mismatch")

        pixels.withUnsafeMutableBufferPointer { dst in
            rgb16.withUnsafeBufferPointer { src in
                guard let d = dst.baseAddress, let s = src.baseAddress else { return }
                for ry in 0..<clamped.height {
                    let sy = clamped.y + ry
                    d.advanced(by: (sy * imgWidth + clamped.x) * 3).update(
                        from: s.advanced(by: ry * rowElements),
                        count: rowElements
                    )
                }
            }
        }

        if let rgb8, pixels8 != nil {
            precondition(rgb8.count == clamped.area * 3, "rgb8 slice size mismatch")
            pixels8!.withUnsafeMutableBufferPointer { dst in
                rgb8.withUnsafeBufferPointer { src in
                    guard let d = dst.baseAddress, let s = src.baseAddress else { return }
                    for ry in 0..<clamped.height {
                        let sy = clamped.y + ry
                        d.advanced(by: (sy * imgWidth + clamped.x) * 3).update(
                            from: s.advanced(by: ry * rowElements),
                            count: rowElements
                        )
                    }
                }
            }
        }
    }

    /// Returns an 8-bit RGB array for export (exact preserved `pixels8` for 8-bit sources,
    /// or rounded `(u16 + 128) / 257` for 16-bit sources).
    public func makeRGB8ForExport() -> [UInt8] {
        if let pixels8 {
            return pixels8
        }
        var out = [UInt8](repeating: 0, count: pixels.count)
        pixels.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for i in 0..<src.count {
                    dst[i] = UInt8((UInt32(src[i]) + 128) / 257)
                }
            }
        }
        return out
    }

    /// Returns an 8-bit alpha array for export when alpha is present.
    public func makeAlpha8ForExport() -> [UInt8]? {
        if let alpha8 {
            return alpha8
        }
        guard let alpha else { return nil }
        var out = [UInt8](repeating: 0, count: alpha.count)
        alpha.withUnsafeBufferPointer { src in
            out.withUnsafeMutableBufferPointer { dst in
                for i in 0..<src.count {
                    dst[i] = UInt8((UInt32(src[i]) + 128) / 257)
                }
            }
        }
        return out
    }
}
