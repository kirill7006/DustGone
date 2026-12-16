import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

public enum PrecisionImageIOError: Error, LocalizedError, Sendable {
    case cannotOpenImageSource(URL)
    case missingImageProperties(URL)
    case failedToDecodeCGImage(URL)
    case unsupportedColorSpace(URL)
    case unsupportedPixelFormat(String)
    case cannotOverwriteSource(URL)
    case failedToCreateCGImage
    case failedToCreateDestination(URL)
    case failedToFinalizeDestination(URL)

    public var errorDescription: String? {
        switch self {
        case .cannotOpenImageSource(let url):
            return "Unable to open image source at \(url.path)"
        case .missingImageProperties(let url):
            return "Unable to read image properties for \(url.path)"
        case .failedToDecodeCGImage(let url):
            return "Failed to decode CGImage from \(url.path)"
        case .unsupportedColorSpace(let url):
            return "Unsupported color space for \(url.path)"
        case .unsupportedPixelFormat(let desc):
            return "Unsupported pixel format: \(desc)"
        case .cannotOverwriteSource(let url):
            return "Refusing to overwrite source image at \(url.path) (non-destructive output required)"
        case .failedToCreateCGImage:
            return "Failed to create CGImage for export"
        case .failedToCreateDestination(let url):
            return "Failed to create image destination at \(url.path)"
        case .failedToFinalizeDestination(let url):
            return "Failed to write/finalize image at \(url.path)"
        }
    }
}

public enum PrecisionImageIO {
    // MARK: - Loading

    public static func load(url: URL) throws -> ImageBuffer16 {
        let sourceOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false
        ]
        guard let source = CGImageSourceCreateWithURL(url as CFURL, sourceOptions as CFDictionary) else {
            throw PrecisionImageIOError.cannotOpenImageSource(url)
        }

        let properties = (CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [String: Any]) ?? [:]
        let orientation = extractOrientation(from: properties)

        let decodeOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false,
            kCGImageSourceShouldAllowFloat: false
        ]
        guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, decodeOptions as CFDictionary) else {
            throw PrecisionImageIOError.failedToDecodeCGImage(url)
        }

        let rawWidth = cgImage.width
        let rawHeight = cgImage.height
        let bpc = cgImage.bitsPerComponent
        let bpp = cgImage.bitsPerPixel
        let bytesPerRow = cgImage.bytesPerRow
        let bitmapInfo = cgImage.bitmapInfo

        let originalColorSpace = cgImage.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let isGrayscale = originalColorSpace.model == .monochrome
        let workingColorSpace: CGColorSpace
        if originalColorSpace.model == .rgb {
            workingColorSpace = originalColorSpace
        } else {
            workingColorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
        }

        let isFloat = bitmapInfo.contains(.floatComponents)
        if !isFloat,
           (bpc == 8 || bpc == 16),
           let providerData = cgImage.dataProvider?.data,
           let extracted = try extractRawPixelsIfSupported(
               data: providerData as Data,
               width: rawWidth,
               height: rawHeight,
               bitsPerComponent: bpc,
               bitsPerPixel: bpp,
               bytesPerRow: bytesPerRow,
               bitmapInfo: bitmapInfo,
               isGrayscale: isGrayscale
           ) {
            return buildOrientedBuffer(
                rawWidth: rawWidth,
                rawHeight: rawHeight,
                orientation: orientation,
                extracted: extracted,
                colorSpace: workingColorSpace,
                metadata: properties,
                sourceURL: url,
                sourceIsGrayscale: isGrayscale
            )
        }

        // Fallback via vImage preserving targetRGBColorSpace (never clamping to sRGB)
        let fallbackPixels = try decodeViaVImage16(cgImage: cgImage, targetColorSpace: workingColorSpace)
        let extracted = ExtractedPixels(
            sourceBitDepth: bpc == 8 ? 8 : 16,
            rgb16: fallbackPixels.rgb16,
            rgb8: nil,
            alpha16: fallbackPixels.alpha16,
            alpha8: nil
        )
        return buildOrientedBuffer(
            rawWidth: rawWidth,
            rawHeight: rawHeight,
            orientation: orientation,
            extracted: extracted,
            colorSpace: workingColorSpace,
            metadata: properties,
            sourceURL: url,
            sourceIsGrayscale: isGrayscale
        )
    }

    // MARK: - Saving

    /// Saves `buffer` to `destinationURL`. Throws `PrecisionImageIOError.cannotOverwriteSource`
    /// if `destinationURL` resolves to the same file as `sourceURL` (or `buffer.sourceURL`).
    public static func save(
        _ buffer: ImageBuffer16,
        to destinationURL: URL,
        format: ImageFormat,
        sourceURL: URL? = nil,
        bitDepth: Int? = nil
    ) throws {
        if let effectiveSource = sourceURL ?? buffer.sourceURL {
            try validateNonDestructive(sourceURL: effectiveSource, destinationURL: destinationURL)
        }

        let requestedDepth = bitDepth ?? buffer.sourceBitDepth
        let exportDepth = format.supports16Bit ? (requestedDepth == 8 ? 8 : 16) : 8

        let hasAlpha = format.supportsAlpha && (buffer.alpha != nil || buffer.alpha8 != nil)
        let cgImage = try makeCGImage(from: buffer, bitDepth: exportDepth, includeAlpha: hasAlpha)

        let dir = destinationURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        guard let destination = CGImageDestinationCreateWithURL(
            destinationURL as CFURL,
            format.utType.identifier as CFString,
            1,
            nil
        ) else {
            throw PrecisionImageIOError.failedToCreateDestination(destinationURL)
        }

        let exportProperties = makeExportProperties(
            from: buffer.metadata,
            format: format,
            width: buffer.width,
            height: buffer.height
        )

        CGImageDestinationAddImage(destination, cgImage, exportProperties as CFDictionary)
        guard CGImageDestinationFinalize(destination) else {
            throw PrecisionImageIOError.failedToFinalizeDestination(destinationURL)
        }
    }

    public static func validateNonDestructive(sourceURL: URL, destinationURL: URL) throws {
        let srcCanonical = sourceURL.resolvingSymlinksInPath().standardizedFileURL
        let dstCanonical = destinationURL.resolvingSymlinksInPath().standardizedFileURL
        if srcCanonical == dstCanonical {
            throw PrecisionImageIOError.cannotOverwriteSource(destinationURL)
        }

        if FileManager.default.fileExists(atPath: srcCanonical.path),
           FileManager.default.fileExists(atPath: dstCanonical.path),
           let srcID = try? srcCanonical.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier as? NSObject,
           let dstID = try? dstCanonical.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier as? NSObject,
           srcID == dstID {
            throw PrecisionImageIOError.cannotOverwriteSource(destinationURL)
        }
    }

    // MARK: - Raw Pixel Extraction

    private struct ExtractedPixels {
        let sourceBitDepth: Int
        let rgb16: [UInt16]
        let rgb8: [UInt8]?
        let alpha16: [UInt16]?
        let alpha8: [UInt8]?
    }

    private static func extractRawPixelsIfSupported(
        data: Data,
        width: Int,
        height: Int,
        bitsPerComponent: Int,
        bitsPerPixel: Int,
        bytesPerRow: Int,
        bitmapInfo: CGBitmapInfo,
        isGrayscale: Bool
    ) throws -> ExtractedPixels? {
        guard bitsPerPixel % bitsPerComponent == 0 else { return nil }
        let samplesPerPixel = bitsPerPixel / bitsPerComponent
        guard [1, 2, 3, 4].contains(samplesPerPixel) else { return nil }
        if isGrayscale && samplesPerPixel > 2 { return nil }
        if !isGrayscale && samplesPerPixel < 3 { return nil }

        let alphaInfo = CGImageAlphaInfo(rawValue: bitmapInfo.rawValue & CGBitmapInfo.alphaInfoMask.rawValue) ?? .none
        let byteOrder = bitmapInfo.intersection(.byteOrderMask)
        let pixelCount = width * height

        if bitsPerComponent == 8 {
            var rgb8 = [UInt8](repeating: 0, count: pixelCount * 3)
            var rgb16 = [UInt16](repeating: 0, count: pixelCount * 3)
            let hasAlpha = (samplesPerPixel == 2 || samplesPerPixel == 4) &&
                alphaInfo != .none && alphaInfo != .noneSkipFirst && alphaInfo != .noneSkipLast
            var alpha8 = hasAlpha ? [UInt8](repeating: 255, count: pixelCount) : nil
            var alpha16 = hasAlpha ? [UInt16](repeating: 65535, count: pixelCount) : nil

            data.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                for y in 0..<height {
                    let rowPtr = base.advanced(by: y * bytesPerRow)
                    let dstPixelRow = y * width
                    for x in 0..<width {
                        let sBase = x * samplesPerPixel
                        let dPixel = dstPixelRow + x
                        let dRGB = dPixel * 3

                        let r: UInt8
                        let g: UInt8
                        let b: UInt8
                        let a: UInt8

                        switch samplesPerPixel {
                        case 1:
                            let gray = rowPtr[sBase]
                            r = gray; g = gray; b = gray; a = 255
                        case 2:
                            let gray = rowPtr[sBase]
                            a = rowPtr[sBase + 1]
                            if alphaInfo == .premultipliedLast || alphaInfo == .premultipliedFirst {
                                let ug = unpremultiply8(gray, alpha: a)
                                r = ug; g = ug; b = ug
                            } else {
                                r = gray; g = gray; b = gray
                            }
                        case 3:
                            r = rowPtr[sBase]
                            g = rowPtr[sBase + 1]
                            b = rowPtr[sBase + 2]
                            a = 255
                        case 4:
                            switch alphaInfo {
                            case .first, .noneSkipFirst:
                                a = alphaInfo == .first ? rowPtr[sBase] : 255
                                r = rowPtr[sBase + 1]
                                g = rowPtr[sBase + 2]
                                b = rowPtr[sBase + 3]
                            case .premultipliedFirst:
                                a = rowPtr[sBase]
                                r = unpremultiply8(rowPtr[sBase + 1], alpha: a)
                                g = unpremultiply8(rowPtr[sBase + 2], alpha: a)
                                b = unpremultiply8(rowPtr[sBase + 3], alpha: a)
                            case .premultipliedLast:
                                a = rowPtr[sBase + 3]
                                r = unpremultiply8(rowPtr[sBase], alpha: a)
                                g = unpremultiply8(rowPtr[sBase + 1], alpha: a)
                                b = unpremultiply8(rowPtr[sBase + 2], alpha: a)
                            default: // .last, .noneSkipLast, .none
                                r = rowPtr[sBase]
                                g = rowPtr[sBase + 1]
                                b = rowPtr[sBase + 2]
                                a = alphaInfo == .last ? rowPtr[sBase + 3] : 255
                            }
                        default:
                            r = 0; g = 0; b = 0; a = 255
                        }

                        rgb8[dRGB] = r
                        rgb8[dRGB + 1] = g
                        rgb8[dRGB + 2] = b
                        rgb16[dRGB] = UInt16(r) &* 257
                        rgb16[dRGB + 1] = UInt16(g) &* 257
                        rgb16[dRGB + 2] = UInt16(b) &* 257

                        if hasAlpha {
                            alpha8?[dPixel] = a
                            alpha16?[dPixel] = UInt16(a) &* 257
                        }
                    }
                }
            }

            return ExtractedPixels(
                sourceBitDepth: 8,
                rgb16: rgb16,
                rgb8: rgb8,
                alpha16: alpha16,
                alpha8: alpha8
            )
        }

        // 16-bit per component
        let isBigEndian: Bool
        if byteOrder == .byteOrder16Big {
            isBigEndian = true
        } else if byteOrder == .byteOrder16Little {
            isBigEndian = false
        } else {
            // CoreGraphics byteOrderDefault for 16-bit buffers is big-endian.
            isBigEndian = true
        }

        var rgb16 = [UInt16](repeating: 0, count: pixelCount * 3)
        let hasAlpha = (samplesPerPixel == 2 || samplesPerPixel == 4) &&
            alphaInfo != .none && alphaInfo != .noneSkipFirst && alphaInfo != .noneSkipLast
        var alpha16 = hasAlpha ? [UInt16](repeating: 65535, count: pixelCount) : nil

        @inline(__always)
        func readU16(_ ptr: UnsafePointer<UInt8>, byteOffset: Int) -> UInt16 {
            let b0 = UInt16(ptr[byteOffset])
            let b1 = UInt16(ptr[byteOffset + 1])
            return isBigEndian ? ((b0 << 8) | b1) : ((b1 << 8) | b0)
        }

        data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
            let strideBytes = samplesPerPixel * 2
            for y in 0..<height {
                let rowPtr = base.advanced(by: y * bytesPerRow)
                let dstPixelRow = y * width
                for x in 0..<width {
                    let sByte = x * strideBytes
                    let dPixel = dstPixelRow + x
                    let dRGB = dPixel * 3

                    let r: UInt16
                    let g: UInt16
                    let b: UInt16
                    let a: UInt16

                    switch samplesPerPixel {
                    case 1:
                        let gray = readU16(rowPtr, byteOffset: sByte)
                        r = gray; g = gray; b = gray; a = 65535
                    case 2:
                        let gray = readU16(rowPtr, byteOffset: sByte)
                        a = readU16(rowPtr, byteOffset: sByte + 2)
                        if alphaInfo == .premultipliedLast || alphaInfo == .premultipliedFirst {
                            let ug = unpremultiply16(gray, alpha: a)
                            r = ug; g = ug; b = ug
                        } else {
                            r = gray; g = gray; b = gray
                        }
                    case 3:
                        r = readU16(rowPtr, byteOffset: sByte)
                        g = readU16(rowPtr, byteOffset: sByte + 2)
                        b = readU16(rowPtr, byteOffset: sByte + 4)
                        a = 65535
                    case 4:
                        switch alphaInfo {
                        case .first, .noneSkipFirst:
                            a = alphaInfo == .first ? readU16(rowPtr, byteOffset: sByte) : 65535
                            r = readU16(rowPtr, byteOffset: sByte + 2)
                            g = readU16(rowPtr, byteOffset: sByte + 4)
                            b = readU16(rowPtr, byteOffset: sByte + 6)
                        case .premultipliedFirst:
                            a = readU16(rowPtr, byteOffset: sByte)
                            r = unpremultiply16(readU16(rowPtr, byteOffset: sByte + 2), alpha: a)
                            g = unpremultiply16(readU16(rowPtr, byteOffset: sByte + 4), alpha: a)
                            b = unpremultiply16(readU16(rowPtr, byteOffset: sByte + 6), alpha: a)
                        case .premultipliedLast:
                            a = readU16(rowPtr, byteOffset: sByte + 6)
                            r = unpremultiply16(readU16(rowPtr, byteOffset: sByte), alpha: a)
                            g = unpremultiply16(readU16(rowPtr, byteOffset: sByte + 2), alpha: a)
                            b = unpremultiply16(readU16(rowPtr, byteOffset: sByte + 4), alpha: a)
                        default: // .last, .noneSkipLast, .none
                            r = readU16(rowPtr, byteOffset: sByte)
                            g = readU16(rowPtr, byteOffset: sByte + 2)
                            b = readU16(rowPtr, byteOffset: sByte + 4)
                            a = alphaInfo == .last ? readU16(rowPtr, byteOffset: sByte + 6) : 65535
                        }
                    default:
                        r = 0; g = 0; b = 0; a = 65535
                    }

                    rgb16[dRGB] = r
                    rgb16[dRGB + 1] = g
                    rgb16[dRGB + 2] = b

                    if hasAlpha {
                        alpha16?[dPixel] = a
                    }
                }
            }
        }

        return ExtractedPixels(
            sourceBitDepth: 16,
            rgb16: rgb16,
            rgb8: nil,
            alpha16: alpha16,
            alpha8: nil
        )
    }

    @inline(__always)
    private static func unpremultiply8(_ c: UInt8, alpha: UInt8) -> UInt8 {
        if alpha == 255 { return c }
        if alpha == 0 { return 0 }
        let v = (UInt32(c) * 255 + UInt32(alpha) / 2) / UInt32(alpha)
        return UInt8(min(v, 255))
    }

    @inline(__always)
    private static func unpremultiply16(_ c: UInt16, alpha: UInt16) -> UInt16 {
        if alpha == 65535 { return c }
        if alpha == 0 { return 0 }
        let v = (UInt64(c) * 65535 + UInt64(alpha) / 2) / UInt64(alpha)
        return UInt16(min(v, 65535))
    }

    private static func decodeViaVImage16(
        cgImage: CGImage,
        targetColorSpace: CGColorSpace
    ) throws -> (rgb16: [UInt16], alpha16: [UInt16]?) {
        let width = cgImage.width
        let height = cgImage.height
        let hasAlpha = cgImage.alphaInfo != .none &&
            cgImage.alphaInfo != .noneSkipFirst &&
            cgImage.alphaInfo != .noneSkipLast

        let targetBitmapInfo = CGBitmapInfo(
            rawValue: CGImageByteOrderInfo.order16Little.rawValue |
                (hasAlpha ? CGImageAlphaInfo.last.rawValue : CGImageAlphaInfo.noneSkipLast.rawValue)
        )
        var format = vImage_CGImageFormat(
            bitsPerComponent: 16,
            bitsPerPixel: 64,
            colorSpace: Unmanaged.passUnretained(targetColorSpace),
            bitmapInfo: targetBitmapInfo,
            version: 0,
            decode: nil,
            renderingIntent: .defaultIntent
        )

        var buffer = vImage_Buffer()
        let err = vImageBuffer_InitWithCGImage(
            &buffer,
            &format,
            nil,
            cgImage,
            vImage_Flags(kvImageNoFlags)
        )
        guard err == kvImageNoError, let dataPtr = buffer.data else {
            throw PrecisionImageIOError.unsupportedPixelFormat("vImageBuffer_InitWithCGImage failed with \(err)")
        }
        defer { free(dataPtr) }

        let pixelCount = width * height
        var rgb16 = [UInt16](repeating: 0, count: pixelCount * 3)
        var alpha16 = hasAlpha ? [UInt16](repeating: 65535, count: pixelCount) : nil
        let basePtr = dataPtr.assumingMemoryBound(to: UInt8.self)

        for y in 0..<height {
            let rowPtr = UnsafeRawPointer(basePtr.advanced(by: y * buffer.rowBytes)).assumingMemoryBound(to: UInt16.self)
            for x in 0..<width {
                let s = x * 4
                let dPx = y * width + x
                let dRGB = dPx * 3
                rgb16[dRGB] = rowPtr[s]
                rgb16[dRGB + 1] = rowPtr[s + 1]
                rgb16[dRGB + 2] = rowPtr[s + 2]
                if hasAlpha {
                    alpha16?[dPx] = rowPtr[s + 3]
                }
            }
        }

        return (rgb16, alpha16)
    }

    // MARK: - Orientation Transform (EXIF 1..8)

    private static func extractOrientation(from properties: [String: Any]) -> UInt32 {
        if let val = properties[kCGImagePropertyOrientation as String] as? UInt32, (1...8).contains(val) {
            return val
        }
        if let val = properties[kCGImagePropertyOrientation as String] as? Int, (1...8).contains(val) {
            return UInt32(val)
        }
        if let tiff = properties[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
            if let val = tiff[kCGImagePropertyTIFFOrientation as String] as? UInt32, (1...8).contains(val) {
                return val
            }
            if let val = tiff[kCGImagePropertyTIFFOrientation as String] as? Int, (1...8).contains(val) {
                return UInt32(val)
            }
        }
        return 1
    }

    private static func buildOrientedBuffer(
        rawWidth: Int,
        rawHeight: Int,
        orientation: UInt32,
        extracted: ExtractedPixels,
        colorSpace: CGColorSpace,
        metadata: [String: Any],
        sourceURL: URL,
        sourceIsGrayscale: Bool
    ) -> ImageBuffer16 {
        if orientation == 1 {
            return ImageBuffer16(
                width: rawWidth,
                height: rawHeight,
                sourceBitDepth: extracted.sourceBitDepth,
                pixels: extracted.rgb16,
                pixels8: extracted.rgb8,
                alpha: extracted.alpha16,
                alpha8: extracted.alpha8,
                colorSpace: colorSpace,
                metadata: metadata,
                originalOrientation: orientation,
                sourceURL: sourceURL,
                sourceIsGrayscale: sourceIsGrayscale
            )
        }

        let swapsDimensions = orientation >= 5
        let outWidth = swapsDimensions ? rawHeight : rawWidth
        let outHeight = swapsDimensions ? rawWidth : rawHeight
        let pixelCount = outWidth * outHeight

        var outRGB16 = [UInt16](repeating: 0, count: pixelCount * 3)
        var outRGB8 = extracted.rgb8 != nil ? [UInt8](repeating: 0, count: pixelCount * 3) : nil
        var outAlpha16 = extracted.alpha16 != nil ? [UInt16](repeating: 65535, count: pixelCount) : nil
        var outAlpha8 = extracted.alpha8 != nil ? [UInt8](repeating: 255, count: pixelCount) : nil

        for oy in 0..<outHeight {
            for ox in 0..<outWidth {
                let (sx, sy) = mapUprightToRaw(
                    ox: ox,
                    oy: oy,
                    rawWidth: rawWidth,
                    rawHeight: rawHeight,
                    orientation: orientation
                )
                let srcPx = sy * rawWidth + sx
                let dstPx = oy * outWidth + ox
                let srcRGB = srcPx * 3
                let dstRGB = dstPx * 3

                outRGB16[dstRGB] = extracted.rgb16[srcRGB]
                outRGB16[dstRGB + 1] = extracted.rgb16[srcRGB + 1]
                outRGB16[dstRGB + 2] = extracted.rgb16[srcRGB + 2]

                if let src8 = extracted.rgb8 {
                    outRGB8![dstRGB] = src8[srcRGB]
                    outRGB8![dstRGB + 1] = src8[srcRGB + 1]
                    outRGB8![dstRGB + 2] = src8[srcRGB + 2]
                }
                if let srcA16 = extracted.alpha16 {
                    outAlpha16![dstPx] = srcA16[srcPx]
                }
                if let srcA8 = extracted.alpha8 {
                    outAlpha8![dstPx] = srcA8[srcPx]
                }
            }
        }

        return ImageBuffer16(
            width: outWidth,
            height: outHeight,
            sourceBitDepth: extracted.sourceBitDepth,
            pixels: outRGB16,
            pixels8: outRGB8,
            alpha: outAlpha16,
            alpha8: outAlpha8,
            colorSpace: colorSpace,
            metadata: metadata,
            originalOrientation: orientation,
            sourceURL: sourceURL,
            sourceIsGrayscale: sourceIsGrayscale
        )
    }

    /// Maps canonical upright `(ox, oy)` to raw encoded `(sx, sy)` coordinates for EXIF orientation 1...8.
    @inline(__always)
    private static func mapUprightToRaw(
        ox: Int,
        oy: Int,
        rawWidth: Int,
        rawHeight: Int,
        orientation: UInt32
    ) -> (Int, Int) {
        switch orientation {
        case 1:
            return (ox, oy)
        case 2:
            return (rawWidth - 1 - ox, oy)
        case 3:
            return (rawWidth - 1 - ox, rawHeight - 1 - oy)
        case 4:
            return (ox, rawHeight - 1 - oy)
        case 5:
            return (oy, ox)
        case 6:
            return (oy, rawHeight - 1 - ox)
        case 7:
            return (rawWidth - 1 - oy, rawHeight - 1 - ox)
        case 8:
            return (rawWidth - 1 - oy, ox)
        default:
            return (ox, oy)
        }
    }

    // MARK: - CGImage & Metadata Construction for Export

    private static func makeCGImage(
        from buffer: ImageBuffer16,
        bitDepth: Int,
        includeAlpha: Bool
    ) throws -> CGImage {
        let width = buffer.width
        let height = buffer.height
        let pixelCount = width * height

        if bitDepth == 16 {
            let bytesPerRow: Int
            let bitsPerPixel: Int
            let bitmapInfo: CGBitmapInfo
            let rawData: Data

            if includeAlpha, let alpha = buffer.alpha {
                bitsPerPixel = 64
                bytesPerRow = width * 8
                bitmapInfo = CGBitmapInfo(rawValue: CGImageByteOrderInfo.order16Little.rawValue | CGImageAlphaInfo.last.rawValue)
                var rgba16 = [UInt16](repeating: 0, count: pixelCount * 4)
                for i in 0..<pixelCount {
                    let s = i * 3
                    let d = i * 4
                    rgba16[d] = buffer.pixels[s]
                    rgba16[d + 1] = buffer.pixels[s + 1]
                    rgba16[d + 2] = buffer.pixels[s + 2]
                    rgba16[d + 3] = alpha[i]
                }
                rawData = rgba16.withUnsafeBytes { Data($0) }
            } else {
                bitsPerPixel = 48
                bytesPerRow = width * 6
                bitmapInfo = CGBitmapInfo(rawValue: CGImageByteOrderInfo.order16Little.rawValue | CGImageAlphaInfo.none.rawValue)
                rawData = buffer.pixels.withUnsafeBytes { Data($0) }
            }

            guard let provider = CGDataProvider(data: rawData as CFData),
                  let cgImage = CGImage(
                      width: width,
                      height: height,
                      bitsPerComponent: 16,
                      bitsPerPixel: bitsPerPixel,
                      bytesPerRow: bytesPerRow,
                      space: buffer.colorSpace,
                      bitmapInfo: bitmapInfo,
                      provider: provider,
                      decode: nil,
                      shouldInterpolate: false,
                      intent: .defaultIntent
                  ) else {
                throw PrecisionImageIOError.failedToCreateCGImage
            }
            return cgImage
        } else {
            let rgb8 = buffer.makeRGB8ForExport()
            let bytesPerRow: Int
            let bitsPerPixel: Int
            let bitmapInfo: CGBitmapInfo
            let rawData: Data

            if includeAlpha, let alpha8 = buffer.makeAlpha8ForExport() {
                bitsPerPixel = 32
                bytesPerRow = width * 4
                bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)
                var rgba8 = [UInt8](repeating: 0, count: pixelCount * 4)
                for i in 0..<pixelCount {
                    let s = i * 3
                    let d = i * 4
                    rgba8[d] = rgb8[s]
                    rgba8[d + 1] = rgb8[s + 1]
                    rgba8[d + 2] = rgb8[s + 2]
                    rgba8[d + 3] = alpha8[i]
                }
                rawData = Data(rgba8)
            } else {
                bitsPerPixel = 24
                bytesPerRow = width * 3
                bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
                rawData = Data(rgb8)
            }

            guard let provider = CGDataProvider(data: rawData as CFData),
                  let cgImage = CGImage(
                      width: width,
                      height: height,
                      bitsPerComponent: 8,
                      bitsPerPixel: bitsPerPixel,
                      bytesPerRow: bytesPerRow,
                      space: buffer.colorSpace,
                      bitmapInfo: bitmapInfo,
                      provider: provider,
                      decode: nil,
                      shouldInterpolate: false,
                      intent: .defaultIntent
                  ) else {
                throw PrecisionImageIOError.failedToCreateCGImage
            }
            return cgImage
        }
    }

    private static func makeExportProperties(
        from metadata: [String: Any],
        format: ImageFormat,
        width: Int,
        height: Int
    ) -> [String: Any] {
        var props = metadata
        props[kCGImagePropertyOrientation as String] = 1
        props[kCGImagePropertyPixelWidth as String] = width
        props[kCGImagePropertyPixelHeight as String] = height

        if var exif = props[kCGImagePropertyExifDictionary as String] as? [String: Any] {
            exif[kCGImagePropertyExifPixelXDimension as String] = width
            exif[kCGImagePropertyExifPixelYDimension as String] = height
            props[kCGImagePropertyExifDictionary as String] = exif
        }

        switch format {
        case .tiffUncompressed:
            var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            tiff[kCGImagePropertyTIFFCompression as String] = 1
            props[kCGImagePropertyTIFFDictionary as String] = tiff
        case .tiffLZW:
            var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            tiff[kCGImagePropertyTIFFCompression as String] = 5
            props[kCGImagePropertyTIFFDictionary as String] = tiff
        case .tiffPackBits:
            var tiff = (props[kCGImagePropertyTIFFDictionary as String] as? [String: Any]) ?? [:]
            tiff[kCGImagePropertyTIFFOrientation as String] = 1
            tiff[kCGImagePropertyTIFFCompression as String] = 32773
            props[kCGImagePropertyTIFFDictionary as String] = tiff
        case .png:
            if var tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
                tiff[kCGImagePropertyTIFFOrientation as String] = 1
                props[kCGImagePropertyTIFFDictionary as String] = tiff
            }
        case .jpeg(let quality):
            if var tiff = props[kCGImagePropertyTIFFDictionary as String] as? [String: Any] {
                tiff[kCGImagePropertyTIFFOrientation as String] = 1
                props[kCGImagePropertyTIFFDictionary as String] = tiff
            }
            props[kCGImageDestinationLossyCompressionQuality as String] = max(0.0, min(1.0, quality))
        }

        return props
    }
}
