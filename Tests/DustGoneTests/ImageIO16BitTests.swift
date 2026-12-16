import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import DustGoneCore

final class ImageIO16BitTests: XCTestCase {
    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DustGoneTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir, FileManager.default.fileExists(atPath: tempDir.path) {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    // MARK: - 1. 0-Bit-Error 16-bit Round-Trip (Gradients, Deep Shadows, Highlights)

    func test16BitZeroErrorRoundTripAcrossLosslessFormats() throws {
        let width = 128
        let height = 96
        var pixels = [UInt16](repeating: 0, count: width * height * 3)

        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 3
                if y < 32 {
                    // Smooth full-range 16-bit gradient with single-LSB steps
                    pixels[idx] = UInt16((x * 511 + y * 13) & 0xFFFF)
                    pixels[idx + 1] = UInt16((65535 - x * 499 - y * 7) & 0xFFFF)
                    pixels[idx + 2] = UInt16(((x + y) * 383) & 0xFFFF)
                } else if y < 64 {
                    // Deep shadows [0..3000]
                    let t = y - 32
                    pixels[idx] = UInt16((x * 23 + t * 5) % 3001)
                    pixels[idx + 1] = UInt16((x * 17 + t * 11) % 3001)
                    pixels[idx + 2] = UInt16((x * 19 + t * 7) % 3001)
                } else {
                    // Bright highlights [62000..65535]
                    let t = y - 64
                    pixels[idx] = UInt16(62000 + ((x * 27 + t * 9) % 3536))
                    pixels[idx + 1] = UInt16(62000 + ((x * 13 + t * 17) % 3536))
                    pixels[idx + 2] = UInt16(62000 + ((x * 31 + t * 5) % 3536))
                }
            }
        }

        let buffer = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: ColorSpaceManager.sRGB
        )

        let formats: [(String, ImageFormat)] = [
            ("uncompressed.tiff", .tiffUncompressed),
            ("lzw.tiff", .tiffLZW),
            ("packbits.tiff", .tiffPackBits),
            ("lossless.png", .png)
        ]

        for (filename, format) in formats {
            let url = tempDir.appendingPathComponent(filename)
            try PrecisionImageIO.save(buffer, to: url, format: format)
            let reloaded = try PrecisionImageIO.load(url: url)

            XCTAssertEqual(reloaded.width, width, "Width mismatch for \(filename)")
            XCTAssertEqual(reloaded.height, height, "Height mismatch for \(filename)")
            XCTAssertEqual(reloaded.sourceBitDepth, 16, "Bit depth mismatch for \(filename)")
            XCTAssertEqual(reloaded.pixels, pixels, "0-bit-error 16-bit round-trip failed for \(filename)")
        }
    }

    // MARK: - 2. ICC Profile Preservation (sRGB, Display P3, Adobe RGB, ProPhoto RGB)

    func testWideGamutICCProfilePreservationAndRoundTrip() throws {
        let spaces: [(String, CGColorSpace)] = [
            ("srgb", ColorSpaceManager.sRGB),
            ("displayP3", ColorSpaceManager.displayP3),
            ("adobeRGB", ColorSpaceManager.adobeRGB1998),
            ("proPhotoRGB", ColorSpaceManager.proPhotoRGB)
        ]

        let width = 32
        let height = 32
        var pixels = [UInt16](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            pixels[i * 3] = UInt16((i * 61 + 17) & 0xFFFF)
            pixels[i * 3 + 1] = UInt16((i * 97 + 1234) & 0xFFFF)
            pixels[i * 3 + 2] = UInt16((65535 - i * 43) & 0xFFFF)
        }

        XCTAssertFalse(ColorSpaceManager.areEquivalent(ColorSpaceManager.sRGB, ColorSpaceManager.displayP3))
        XCTAssertFalse(ColorSpaceManager.areEquivalent(ColorSpaceManager.sRGB, ColorSpaceManager.adobeRGB1998))
        XCTAssertFalse(ColorSpaceManager.areEquivalent(ColorSpaceManager.sRGB, ColorSpaceManager.proPhotoRGB))

        for (label, space) in spaces {
            let expectedICC = space.copyICCData() as Data?
            XCTAssertNotNil(expectedICC, "Missing ICC data for \(label)")

            let buffer = ImageBuffer16(
                width: width,
                height: height,
                sourceBitDepth: 16,
                pixels: pixels,
                colorSpace: space
            )

            for extFormat in [("tiff", ImageFormat.tiffLZW), ("png", ImageFormat.png)] {
                let url = tempDir.appendingPathComponent("\(label).\(extFormat.0)")
                try PrecisionImageIO.save(buffer, to: url, format: extFormat.1)
                let reloaded = try PrecisionImageIO.load(url: url)

                XCTAssertEqual(reloaded.pixels, pixels, "Pixel mismatch in \(label) (\(extFormat.0))")
                let reloadedICC = reloaded.colorSpace.copyICCData() as Data?
                XCTAssertNotNil(reloadedICC, "Missing reloaded ICC data for \(label) (\(extFormat.0))")
                let desc = String(describing: reloaded.colorSpace)
                XCTAssertTrue(
                    ColorSpaceManager.areEquivalent(reloaded.colorSpace, space) || reloadedICC == expectedICC,
                    "ICC profile mismatch for \(label) (\(extFormat.0)): reloaded=\(desc), name=\(String(describing: reloaded.colorSpace.name)), reloadedICC=\(reloadedICC?.count ?? -1), expectedICC=\(expectedICC?.count ?? -1)"
                )
            }
        }
    }

    // MARK: - 3. All 8 EXIF Orientations (1..8)

    func testAllEightEXIFOrientationsDecodeAndExportUpright() throws {
        // Canonical upright image: asymmetric 6x4 so width != height and corners are distinct.
        let uprightW = 6
        let uprightH = 4
        var uprightPixels = [UInt16](repeating: 0, count: uprightW * uprightH * 3)
        for y in 0..<uprightH {
            for x in 0..<uprightW {
                let idx = (y * uprightW + x) * 3
                uprightPixels[idx] = UInt16((x + 1) * 9000)
                uprightPixels[idx + 1] = UInt16((y + 1) * 12000)
                uprightPixels[idx + 2] = UInt16((x * 7 + y * 13 + 5) * 700)
            }
        }

        for orientation: UInt32 in 1...8 {
            let swaps = orientation >= 5
            let rawW = swaps ? uprightH : uprightW
            let rawH = swaps ? uprightW : uprightH
            var rawPixels = [UInt16](repeating: 0, count: rawW * rawH * 3)

            // Inverse mapping: fill rawPixels such that applying EXIF `orientation` yields `uprightPixels`.
            for oy in 0..<uprightH {
                for ox in 0..<uprightW {
                    let (sx, sy) = rawCoordinatesForUpright(
                        ox: ox,
                        oy: oy,
                        rawW: rawW,
                        rawH: rawH,
                        orientation: orientation
                    )
                    let srcIdx = (oy * uprightW + ox) * 3
                    let dstIdx = (sy * rawW + sx) * 3
                    rawPixels[dstIdx] = uprightPixels[srcIdx]
                    rawPixels[dstIdx + 1] = uprightPixels[srcIdx + 1]
                    rawPixels[dstIdx + 2] = uprightPixels[srcIdx + 2]
                }
            }

            let rawBuffer = ImageBuffer16(
                width: rawW,
                height: rawH,
                sourceBitDepth: 16,
                pixels: rawPixels,
                colorSpace: ColorSpaceManager.sRGB,
                metadata: [kCGImagePropertyOrientation as String: orientation],
                originalOrientation: orientation
            )

            let orientedInputURL = tempDir.appendingPathComponent("orient_\(orientation).tiff")
            // Save raw image with explicit EXIF orientation tag
            try writeTIFFWithCustomOrientation(buffer: rawBuffer, orientation: orientation, to: orientedInputURL)

            let loaded = try PrecisionImageIO.load(url: orientedInputURL)
            XCTAssertEqual(loaded.originalOrientation, orientation)
            XCTAssertEqual(loaded.width, uprightW, "Upright width mismatch for orientation \(orientation)")
            XCTAssertEqual(loaded.height, uprightH, "Upright height mismatch for orientation \(orientation)")
            XCTAssertEqual(loaded.pixels, uprightPixels, "Upright pixel mismatch for orientation \(orientation)")

            let exportedURL = tempDir.appendingPathComponent("orient_\(orientation)_exported.tiff")
            try PrecisionImageIO.save(loaded, to: exportedURL, format: .tiffUncompressed)
            let reloadedExport = try PrecisionImageIO.load(url: exportedURL)
            XCTAssertEqual(reloadedExport.originalOrientation, 1, "Exported orientation must be reset to 1")
            XCTAssertEqual(reloadedExport.width, uprightW)
            XCTAssertEqual(reloadedExport.height, uprightH)
            XCTAssertEqual(reloadedExport.pixels, uprightPixels)
        }
    }

    // MARK: - 4. 8-bit JPEG Export & Metadata Preservation

    func testJPEG8BitExportAndMetadataPreservation() throws {
        let width = 64
        let height = 48
        var pixels = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let idx = (y * width + x) * 3
                pixels[idx] = UInt16(x * 1024)
                pixels[idx + 1] = UInt16(y * 1365)
                pixels[idx + 2] = 32768
            }
        }

        let metadata: [String: Any] = [
            kCGImagePropertyExifDictionary as String: [
                kCGImagePropertyExifISOSpeedRatings as String: [200],
                kCGImagePropertyExifUserComment as String: "DustGoneTest"
            ],
            kCGImagePropertyTIFFDictionary as String: [
                kCGImagePropertyTIFFMake as String: "TestCam",
                kCGImagePropertyTIFFModel as String: "Macro16"
            ]
        ]

        let buffer = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: ColorSpaceManager.displayP3,
            metadata: metadata
        )

        let jpgURL = tempDir.appendingPathComponent("export.jpg")
        try PrecisionImageIO.save(buffer, to: jpgURL, format: .jpeg(quality: 0.95))

        let reloaded = try PrecisionImageIO.load(url: jpgURL)
        XCTAssertEqual(reloaded.width, width)
        XCTAssertEqual(reloaded.height, height)
        XCTAssertEqual(reloaded.sourceBitDepth, 8)
        let exif = reloaded.metadata[kCGImagePropertyExifDictionary as String] as? [String: Any]
        XCTAssertEqual(exif?[kCGImagePropertyExifUserComment as String] as? String, "DustGoneTest")
        let tiff = reloaded.metadata[kCGImagePropertyTIFFDictionary as String] as? [String: Any]
        XCTAssertEqual(tiff?[kCGImagePropertyTIFFMake as String] as? String, "TestCam")
    }

    // MARK: - 5. Non-Destructive Guard

    func testNonDestructiveGuardRejectsSourceOverwrite() throws {
        let width = 8
        let height = 8
        let pixels = [UInt16](repeating: 32000, count: width * height * 3)
        let buffer = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: ColorSpaceManager.sRGB
        )

        let srcURL = tempDir.appendingPathComponent("original.tiff")
        try PrecisionImageIO.save(buffer, to: srcURL, format: .tiffUncompressed)
        let loaded = try PrecisionImageIO.load(url: srcURL)

        // Direct same URL
        XCTAssertThrowsError(try PrecisionImageIO.save(loaded, to: srcURL, format: .tiffUncompressed)) { error in
            guard case PrecisionImageIOError.cannotOverwriteSource = error else {
                XCTFail("Expected cannotOverwriteSource, got \(error)")
                return
            }
        }

        // Unstandardized path pointing to same file
        let unstandardizedURL = tempDir
            .appendingPathComponent("subdir")
            .appendingPathComponent("..")
            .appendingPathComponent("original.tiff")
        XCTAssertThrowsError(try PrecisionImageIO.save(loaded, to: unstandardizedURL, format: .tiffLZW)) { error in
            guard case PrecisionImageIOError.cannotOverwriteSource = error else {
                XCTFail("Expected cannotOverwriteSource for unstandardized path, got \(error)")
                return
            }
        }

        // Symlink pointing to same file
        let symlinkURL = tempDir.appendingPathComponent("alias.tiff")
        try FileManager.default.createSymbolicLink(at: symlinkURL, withDestinationURL: srcURL)
        XCTAssertThrowsError(try PrecisionImageIO.save(loaded, to: symlinkURL, format: .tiffUncompressed)) { error in
            guard case PrecisionImageIOError.cannotOverwriteSource = error else {
                XCTFail("Expected cannotOverwriteSource for symlink, got \(error)")
                return
            }
        }
    }

    // MARK: - 6. Bit-Exact Invariance Outside ROI Mask & Undo/Redo

    func testBitExactInvarianceOutsideROIMaskAndUndoRedo() throws {
        let width = 40
        let height = 30
        var originalPixels = [UInt16](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height * 3) {
            originalPixels[i] = UInt16((i * 199 + 7) & 0xFFFF)
        }

        var buffer = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: originalPixels,
            colorSpace: ColorSpaceManager.sRGB
        )

        let roiRect = PixelRect(x: 10, y: 8, width: 12, height: 10)
        let before16 = buffer.sliceRGB16(rect: roiRect)
        let before8 = buffer.sliceRGB8(rect: roiRect)

        var restored = buffer.extractFloat32ROI(rect: roiRect)
        var featherAlpha = [Float](repeating: 0.0, count: roiRect.area)

        // Modify only a 4x3 inner sub-region with featherAlpha > 0; leave border of ROI with featherAlpha == 0.
        for ly in 3..<6 {
            for lx in 4..<8 {
                let idx = ly * roiRect.width + lx
                featherAlpha[idx] = (lx == 4) ? 0.5 : 1.0
                restored.red[idx] = 0.25
                restored.green[idx] = 0.75
                restored.blue[idx] = 0.125
            }
        }
        // Also overwrite RGB values where featherAlpha == 0 to verify they are completely ignored!
        restored.red[0] = 0.999
        restored.green[0] = 0.001
        restored.blue[0] = 0.500

        var changedMask = BitMask(width: width, height: height)
        buffer.applyRestoredROI(
            rect: roiRect,
            restored: restored,
            featherAlpha: featherAlpha,
            changedMask: &changedMask
        )

        XCTAssertEqual(changedMask.setPixelCount, 4 * 3)

        for y in 0..<height {
            for x in 0..<width {
                let base = (y * width + x) * 3
                if changedMask[x, y] {
                    XCTAssertTrue(x >= 14 && x < 18 && y >= 11 && y < 14)
                } else {
                    XCTAssertEqual(buffer.pixels[base], originalPixels[base], "R mutated outside mask at (\(x),\(y))")
                    XCTAssertEqual(buffer.pixels[base + 1], originalPixels[base + 1], "G mutated outside mask at (\(x),\(y))")
                    XCTAssertEqual(buffer.pixels[base + 2], originalPixels[base + 2], "B mutated outside mask at (\(x),\(y))")
                }
            }
        }

        // Verify EditHistory undo/redo restores 100% bit-for-bit identical original pixels
        var history = EditHistory()
        let cmd = EditCommand.capture(
            label: "Restore dust",
            rect: roiRect,
            beforeRGB16: before16,
            beforeRGB8: before8,
            afterBuffer: buffer
        )
        history.record(cmd)
        let modifiedSnapshot = buffer.pixels

        XCTAssertNotNil(history.undo(on: &buffer))
        XCTAssertEqual(buffer.pixels, originalPixels, "Undo must restore 100% bit-exact original pixels")

        XCTAssertNotNil(history.redo(on: &buffer))
        XCTAssertEqual(buffer.pixels, modifiedSnapshot, "Redo must restore exact modified pixels")
    }

    // MARK: - 7. Float32 ColorSpace Conversion & CIEDE2000

    func testFloat32ColorSpaceConversionAndDeltaE2000() throws {
        let rect = PixelRect(x: 0, y: 0, width: 4, height: 1)
        let roi = PlanarFloatROI(
            rect: rect,
            red: [0.25, 0.50, 0.75, 0.10],
            green: [0.35, 0.40, 0.60, 0.80],
            blue: [0.45, 0.30, 0.20, 0.55]
        )

        let inP3 = try ColorSpaceManager.convertROI(roi, from: ColorSpaceManager.sRGB, to: ColorSpaceManager.displayP3)
        let backToSRGB = try ColorSpaceManager.convertROI(inP3, from: ColorSpaceManager.displayP3, to: ColorSpaceManager.sRGB)

        for i in 0..<rect.area {
            // Precision must be orders of magnitude finer than 8-bit (1/255 ~= 0.00392)
            XCTAssertEqual(backToSRGB.red[i], roi.red[i], accuracy: 1e-4)
            XCTAssertEqual(backToSRGB.green[i], roi.green[i], accuracy: 1e-4)
            XCTAssertEqual(backToSRGB.blue[i], roi.blue[i], accuracy: 1e-4)
        }

        // Sharma et al. (2005) CIEDE2000 Pair 1 reference: (50, 2.6772, -79.7751) vs (50, 0, -82.7485) -> 2.0425
        let de = ColorSpaceManager.deltaE2000(
            lab1: (50.0, 2.6772, -79.7751),
            lab2: (50.0, 0.0, -82.7485)
        )
        XCTAssertEqual(de, 2.0425, accuracy: 0.001)
    }

    // MARK: - 8. 8-Bit Exact Bijection & 16-Bit Alpha Preservation

    func test8BitLosslessAnd16BitAlphaRoundTrip() throws {
        let width = 16
        let height = 16
        var rgb8 = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb8[i * 3] = UInt8(i & 0xFF)
            rgb8[i * 3 + 1] = UInt8((255 - i) & 0xFF)
            rgb8[i * 3 + 2] = UInt8((i * 3) & 0xFF)
        }

        let buf8 = ImageBuffer16.fromRGB8(width: width, height: height, rgb8: rgb8, colorSpace: ColorSpaceManager.sRGB)
        let png8URL = tempDir.appendingPathComponent("exact8.png")
        try PrecisionImageIO.save(buf8, to: png8URL, format: .png)
        let reloaded8 = try PrecisionImageIO.load(url: png8URL)
        XCTAssertEqual(reloaded8.sourceBitDepth, 8)
        XCTAssertEqual(reloaded8.pixels8, rgb8)

        // 16-bit RGBA with non-trivial straight alpha
        var rgb16 = [UInt16](repeating: 0, count: width * height * 3)
        var alpha16 = [UInt16](repeating: 0, count: width * height)
        for i in 0..<(width * height) {
            rgb16[i * 3] = UInt16(i * 250)
            rgb16[i * 3 + 1] = UInt16(65535 - i * 200)
            rgb16[i * 3 + 2] = UInt16((i * 137) & 0xFFFF)
            alpha16[i] = UInt16(10000 + i * 200)
        }
        let bufRGBA = ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: rgb16,
            alpha: alpha16,
            colorSpace: ColorSpaceManager.displayP3
        )
        let tiffRGBAURL = tempDir.appendingPathComponent("rgba16.tiff")
        try PrecisionImageIO.save(bufRGBA, to: tiffRGBAURL, format: .tiffUncompressed)
        let reloadedRGBA = try PrecisionImageIO.load(url: tiffRGBAURL)
        XCTAssertEqual(reloadedRGBA.alpha, alpha16)
        XCTAssertEqual(reloadedRGBA.pixels, rgb16)
    }

    // MARK: - Helpers

    private func rawCoordinatesForUpright(
        ox: Int,
        oy: Int,
        rawW: Int,
        rawH: Int,
        orientation: UInt32
    ) -> (Int, Int) {
        switch orientation {
        case 1: return (ox, oy)
        case 2: return (rawW - 1 - ox, oy)
        case 3: return (rawW - 1 - ox, rawH - 1 - oy)
        case 4: return (ox, rawH - 1 - oy)
        case 5: return (oy, ox)
        case 6: return (oy, rawH - 1 - ox)
        case 7: return (rawW - 1 - oy, rawH - 1 - ox)
        case 8: return (rawW - 1 - oy, ox)
        default: return (ox, oy)
        }
    }

    private func writeTIFFWithCustomOrientation(
        buffer: ImageBuffer16,
        orientation: UInt32,
        to url: URL
    ) throws {
        let data = buffer.pixels.withUnsafeBytes { Data($0) }
        guard let provider = CGDataProvider(data: data as CFData),
              let cgImage = CGImage(
                  width: buffer.width,
                  height: buffer.height,
                  bitsPerComponent: 16,
                  bitsPerPixel: 48,
                  bytesPerRow: buffer.width * 6,
                  space: buffer.colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageByteOrderInfo.order16Little.rawValue | CGImageAlphaInfo.none.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.tiff.identifier as CFString, 1, nil)
        else {
            XCTFail("Failed to construct test TIFF destination")
            return
        }

        let props: [String: Any] = [
            kCGImagePropertyOrientation as String: orientation,
            kCGImagePropertyTIFFDictionary as String: [
                kCGImagePropertyTIFFOrientation as String: orientation,
                kCGImagePropertyTIFFCompression as String: 1
            ]
        ]
        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
    }
}
