import Accelerate
import CoreGraphics
import Foundation

public enum ColorSpaceError: Error, LocalizedError, Sendable {
    case missingStandardColorSpace(String)
    case converterCreationFailed(vImage_Error)
    case conversionFailed(vImage_Error)

    public var errorDescription: String? {
        switch self {
        case .missingStandardColorSpace(let name):
            return "System CGColorSpace unavailable: \(name)"
        case .converterCreationFailed(let err):
            return "Failed to create vImage color converter (error \(err))"
        case .conversionFailed(let err):
            return "Failed to convert ROI color space (error \(err))"
        }
    }
}

public enum ColorSpaceManager {
    public static let d65White: (x: Float, y: Float, z: Float) = (0.95047, 1.00000, 1.08883)
    public static let d50White: (x: Float, y: Float, z: Float) = (0.96422, 1.00000, 0.82521)

    public static var sRGB: CGColorSpace {
        CGColorSpace(name: CGColorSpace.sRGB)!
    }

    public static var linearSRGB: CGColorSpace {
        CGColorSpace(name: CGColorSpace.linearSRGB)!
    }

    public static var extendedLinearSRGB: CGColorSpace {
        CGColorSpace(name: CGColorSpace.extendedLinearSRGB)!
    }

    public static var displayP3: CGColorSpace {
        CGColorSpace(name: CGColorSpace.displayP3)!
    }

    public static var adobeRGB1998: CGColorSpace {
        CGColorSpace(name: CGColorSpace.adobeRGB1998)!
    }

    public static var proPhotoRGB: CGColorSpace {
        CGColorSpace(name: CGColorSpace.rommrgb)!
    }

    /// Converts a Float32 planar ROI between two CGColorSpaces in full Float32 precision
    /// without uint8 rounding.
    public static func convertROI(
        _ roi: PlanarFloatROI,
        from sourceColorSpace: CGColorSpace,
        to destinationColorSpace: CGColorSpace
    ) throws -> PlanarFloatROI {
        guard !roi.rect.isEmpty else { return roi }
        if areIdenticalSpace(sourceColorSpace, destinationColorSpace) {
            return roi
        }

        let width = roi.rect.width
        let height = roi.rect.height
        let pixelCount = width * height

        let floatRGBBitmapInfo = CGBitmapInfo(
            rawValue: CGBitmapInfo.floatComponents.rawValue |
                CGImageByteOrderInfo.order32Host.rawValue |
                CGImageAlphaInfo.none.rawValue
        )

        var srcFormat = vImage_CGImageFormat(
            bitsPerComponent: 32,
            bitsPerPixel: 96,
            colorSpace: Unmanaged.passUnretained(sourceColorSpace),
            bitmapInfo: floatRGBBitmapInfo,
            version: 0,
            decode: nil,
            renderingIntent: .defaultIntent
        )
        var dstFormat = vImage_CGImageFormat(
            bitsPerComponent: 32,
            bitsPerPixel: 96,
            colorSpace: Unmanaged.passUnretained(destinationColorSpace),
            bitmapInfo: floatRGBBitmapInfo,
            version: 0,
            decode: nil,
            renderingIntent: .defaultIntent
        )

        var converterError: vImage_Error = kvImageNoError
        guard let converter = vImageConverter_CreateWithCGImageFormat(
            &srcFormat,
            &dstFormat,
            nil,
            vImage_Flags(kvImageNoFlags),
            &converterError
        )?.takeRetainedValue() else {
            throw ColorSpaceError.converterCreationFailed(converterError)
        }

        var srcInterleaved = [Float](repeating: 0, count: pixelCount * 3)
        for i in 0..<pixelCount {
            let base = i * 3
            srcInterleaved[base] = roi.red[i]
            srcInterleaved[base + 1] = roi.green[i]
            srcInterleaved[base + 2] = roi.blue[i]
        }

        var dstInterleaved = [Float](repeating: 0, count: pixelCount * 3)
        let rowBytes = width * 3 * MemoryLayout<Float>.stride

        let convertStatus: vImage_Error = srcInterleaved.withUnsafeMutableBytes { srcRaw in
            dstInterleaved.withUnsafeMutableBytes { dstRaw in
                var srcBuf = vImage_Buffer(
                    data: srcRaw.baseAddress,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: rowBytes
                )
                var dstBuf = vImage_Buffer(
                    data: dstRaw.baseAddress,
                    height: vImagePixelCount(height),
                    width: vImagePixelCount(width),
                    rowBytes: rowBytes
                )
                return vImageConvert_AnyToAny(
                    converter,
                    &srcBuf,
                    &dstBuf,
                    nil,
                    vImage_Flags(kvImageNoFlags)
                )
            }
        }

        guard convertStatus == kvImageNoError else {
            throw ColorSpaceError.conversionFailed(convertStatus)
        }

        var outR = [Float](repeating: 0, count: pixelCount)
        var outG = [Float](repeating: 0, count: pixelCount)
        var outB = [Float](repeating: 0, count: pixelCount)
        for i in 0..<pixelCount {
            let base = i * 3
            outR[i] = dstInterleaved[base]
            outG[i] = dstInterleaved[base + 1]
            outB[i] = dstInterleaved[base + 2]
        }

        return PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
    }

    private static func areIdenticalSpace(_ a: CGColorSpace, _ b: CGColorSpace) -> Bool {
        if a == b { return true }
        if let nameA = a.name, let nameB = b.name, nameA == nameB {
            return true
        }
        if let iccA = a.copyICCData() as Data?, let iccB = b.copyICCData() as Data? {
            return iccA == iccB
        }
        return false
    }

    /// Returns true if two CGColorSpaces have identical identity/ICC bytes or are
    /// colorimetrically equivalent within Float32 probe tolerance across RGB primaries.
    public static func areEquivalent(_ a: CGColorSpace, _ b: CGColorSpace) -> Bool {
        if areIdenticalSpace(a, b) {
            return true
        }
        guard a.model == .rgb, b.model == .rgb else {
            return false
        }
        let probe = PlanarFloatROI(
            rect: PixelRect(x: 0, y: 0, width: 4, height: 1),
            red:   [1.0, 0.0, 0.0, 0.5],
            green: [0.0, 1.0, 0.0, 0.5],
            blue:  [0.0, 0.0, 1.0, 0.5]
        )
        guard let linA = try? convertROI(probe, from: a, to: extendedLinearSRGB),
              let linB = try? convertROI(probe, from: b, to: extendedLinearSRGB) else {
            return false
        }
        let tol: Float = 5e-4
        for i in 0..<4 {
            if abs(linA.red[i] - linB.red[i]) > tol ||
               abs(linA.green[i] - linB.green[i]) > tol ||
               abs(linA.blue[i] - linB.blue[i]) > tol {
                return false
            }
        }
        return true
    }

    // MARK: - Float32 CIE XYZ, CIE L*a*b*, and CIEDE2000

    /// Converts linear sRGB (possibly extended/unclamped for wide-gamut colors) to D65 CIE XYZ.
    @inline(__always)
    public static func linearSRGBToXYZ(r: Float, g: Float, b: Float) -> (x: Float, y: Float, z: Float) {
        let x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
        let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
        let z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
        return (x, y, z)
    }

    /// Converts CIE XYZ to CIE L*a*b* using the specified reference white (D65 by default).
    @inline(__always)
    public static func xyzToLab(
        x: Float,
        y: Float,
        z: Float,
        whitePoint: (x: Float, y: Float, z: Float) = d65White
    ) -> (l: Float, a: Float, b: Float) {
        @inline(__always)
        func f(_ t: Float) -> Float {
            let epsilon: Float = 216.0 / 24389.0 // (6/29)^3
            let kappa: Float = 24389.0 / 27.0    // (29/3)^3
            if t > epsilon {
                return cbrtf(t)
            } else {
                return (kappa * t + 16.0) / 116.0
            }
        }

        let fx = f(x / whitePoint.x)
        let fy = f(y / whitePoint.y)
        let fz = f(z / whitePoint.z)

        let l = 116.0 * fy - 16.0
        let a = 500.0 * (fx - fy)
        let b = 200.0 * (fy - fz)
        return (l, a, b)
    }

    /// Converts a Float32 planar ROI from `sourceColorSpace` to Float32 CIE L*a*b* (D65)
    /// via unclamped `extendedLinearSRGB` so wide-gamut colors are preserved.
    public static func roiToCIELab(
        _ roi: PlanarFloatROI,
        sourceColorSpace: CGColorSpace
    ) throws -> (l: [Float], a: [Float], b: [Float]) {
        let linearROI = try convertROI(roi, from: sourceColorSpace, to: extendedLinearSRGB)
        let count = linearROI.rect.area
        var lArr = [Float](repeating: 0, count: count)
        var aArr = [Float](repeating: 0, count: count)
        var bArr = [Float](repeating: 0, count: count)

        for i in 0..<count {
            let xyz = linearSRGBToXYZ(
                r: linearROI.red[i],
                g: linearROI.green[i],
                b: linearROI.blue[i]
            )
            let lab = xyzToLab(x: xyz.x, y: xyz.y, z: xyz.z)
            lArr[i] = lab.l
            aArr[i] = lab.a
            bArr[i] = lab.b
        }
        return (lArr, aArr, bArr)
    }

    /// Computes CIEDE2000 (Delta E 2000) color difference in Double-precision intermediate math
    /// from Float32 CIE L*a*b* inputs (Sharma et al. 2005).
    public static func deltaE2000(
        lab1: (l: Float, a: Float, b: Float),
        lab2: (l: Float, a: Float, b: Float)
    ) -> Float {
        let l1 = Double(lab1.l), a1 = Double(lab1.a), b1 = Double(lab1.b)
        let l2 = Double(lab2.l), a2 = Double(lab2.a), b2 = Double(lab2.b)

        let c1 = hypot(a1, b1)
        let c2 = hypot(a2, b2)
        let cBar = 0.5 * (c1 + c2)

        let cBar7 = pow(cBar, 7.0)
        let pow25_7 = 6103515625.0 // 25^7
        let g = 0.5 * (1.0 - sqrt(cBar7 / (cBar7 + pow25_7)))

        let a1Prime = (1.0 + g) * a1
        let a2Prime = (1.0 + g) * a2
        let c1Prime = hypot(a1Prime, b1)
        let c2Prime = hypot(a2Prime, b2)

        let h1Prime = hueDegrees(b: b1, aPrime: a1Prime)
        let h2Prime = hueDegrees(b: b2, aPrime: a2Prime)

        let deltaLPrime = l2 - l1
        let deltaCPrime = c2Prime - c1Prime

        let deltahPrime: Double
        if c1Prime * c2Prime == 0.0 {
            deltahPrime = 0.0
        } else {
            let diff = h2Prime - h1Prime
            if abs(diff) <= 180.0 {
                deltahPrime = diff
            } else if diff > 180.0 {
                deltahPrime = diff - 360.0
            } else {
                deltahPrime = diff + 360.0
            }
        }

        let deltaHPrime = 2.0 * sqrt(c1Prime * c2Prime) * sin((deltahPrime * 0.5) * .pi / 180.0)

        let lBarPrime = 0.5 * (l1 + l2)
        let cBarPrime = 0.5 * (c1Prime + c2Prime)

        let hBarPrime: Double
        if c1Prime * c2Prime == 0.0 {
            hBarPrime = h1Prime + h2Prime
        } else if abs(h1Prime - h2Prime) <= 180.0 {
            hBarPrime = 0.5 * (h1Prime + h2Prime)
        } else if h1Prime + h2Prime < 360.0 {
            hBarPrime = 0.5 * (h1Prime + h2Prime + 360.0)
        } else {
            hBarPrime = 0.5 * (h1Prime + h2Prime - 360.0)
        }

        let deg2rad = Double.pi / 180.0
        let t = 1.0
            - 0.17 * cos((hBarPrime - 30.0) * deg2rad)
            + 0.24 * cos((2.0 * hBarPrime) * deg2rad)
            + 0.32 * cos((3.0 * hBarPrime + 6.0) * deg2rad)
            - 0.20 * cos((4.0 * hBarPrime - 63.0) * deg2rad)

        let deltaTheta = 30.0 * exp(-pow((hBarPrime - 275.0) / 25.0, 2.0))
        let cBarPrime7 = pow(cBarPrime, 7.0)
        let rC = 2.0 * sqrt(cBarPrime7 / (cBarPrime7 + pow25_7))

        let lDiffSq = pow(lBarPrime - 50.0, 2.0)
        let sL = 1.0 + (0.015 * lDiffSq) / sqrt(20.0 + lDiffSq)
        let sC = 1.0 + 0.045 * cBarPrime
        let sH = 1.0 + 0.015 * cBarPrime * t
        let rT = -sin((2.0 * deltaTheta) * deg2rad) * rC

        let termL = deltaLPrime / sL
        let termC = deltaCPrime / sC
        let termH = deltaHPrime / sH

        let de = sqrt(termL * termL + termC * termC + termH * termH + rT * termC * termH)
        return Float(de)
    }

    @inline(__always)
    private static func hueDegrees(b: Double, aPrime: Double) -> Double {
        if b == 0.0 && aPrime == 0.0 { return 0.0 }
        var deg = atan2(b, aPrime) * 180.0 / .pi
        if deg < 0.0 { deg += 360.0 }
        return deg
    }
}
