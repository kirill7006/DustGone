import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

// MARK: - Deterministic PRNG (SplitMix64)

struct SplitMix64: RandomNumberGenerator, Sendable {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func nextDouble() -> Double {
        let bits = next() >> 11
        return Double(bits) / Double(1 << 53)
    }

    mutating func nextDouble(in range: ClosedRange<Double>) -> Double {
        range.lowerBound + nextDouble() * (range.upperBound - range.lowerBound)
    }

    mutating func nextInt(in range: ClosedRange<Int>) -> Int {
        let span = UInt64(range.upperBound - range.lowerBound + 1)
        return range.lowerBound + Int(next() % span)
    }

    mutating func nextBool(probability: Double = 0.5) -> Bool {
        nextDouble() < probability
    }
}

// MARK: - Domain Types

enum DatasetSplit: String, Sendable {
    case calibration
    case evaluation
    case perf
}

enum ProductSurfaceKind: String, CaseIterable, Codable, Sendable {
    case mattePlastic
    case glossyPlastic
    case anodizedMetal
    case brushedMetal
    case fdmPrint
    case complexTexture
}

enum TargetColorSpaceKind: String, CaseIterable, Codable, Sendable {
    case sRGB
    case displayP3
    case adobeRGB1998
    case proPhotoRGB

    func createCGColorSpace() -> CGColorSpace {
        switch self {
        case .sRGB:
            return CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        case .displayP3:
            return CGColorSpace(name: CGColorSpace.displayP3) ?? CGColorSpaceCreateDeviceRGB()
        case .adobeRGB1998:
            return CGColorSpace(name: CGColorSpace.adobeRGB1998) ?? CGColorSpaceCreateDeviceRGB()
        case .proPhotoRGB:
            if let cs = CGColorSpace(name: CGColorSpace.rommrgb) {
                return cs
            }
            let iccURL = URL(fileURLWithPath: "/System/Library/ColorSync/Profiles/ROMM RGB.icc")
            if let data = try? Data(contentsOf: iccURL),
               let cs = CGColorSpace(iccData: data as CFData) {
                return cs
            }
            return CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        }
    }

    func encodeLinearToNormalized(_ linear: Double) -> Double {
        let c = min(max(linear, 0.0), 1.0)
        switch self {
        case .sRGB, .displayP3:
            if c <= 0.0031308 {
                return 12.92 * c
            } else {
                return 1.055 * pow(c, 1.0 / 2.4) - 0.055
            }
        case .adobeRGB1998:
            return pow(c, 1.0 / 2.19921875)
        case .proPhotoRGB:
            if c < 1.0 / 512.0 {
                return 16.0 * c
            } else {
                return pow(c, 1.0 / 1.8)
            }
        }
    }

    func decodeNormalizedToLinear(_ norm: Double) -> Double {
        let c = min(max(norm, 0.0), 1.0)
        switch self {
        case .sRGB, .displayP3:
            if c <= 0.04045 {
                return c / 12.92
            } else {
                return pow((c + 0.055) / 1.055, 2.4)
            }
        case .adobeRGB1998:
            return pow(c, 2.19921875)
        case .proPhotoRGB:
            if c < 16.0 / 512.0 {
                return c / 16.0
            } else {
                return pow(c, 1.8)
            }
        }
    }
}

enum SyntheticDefectType: String, Codable, Sendable {
    case brightDust
    case darkDust
    case hairOrLint
    case smudge
}

enum HardCaseFlag: String, Codable, Sendable {
    case touchingObjectEdge
    case nearTextOrLogo
    case crossingFDMRidges
    case inDeepShadow
    case inBrightHighlight
    case onBrushedStriations
    case onKnurledWeave
}

struct BBoxJSON: Codable, Sendable {
    let x: Int
    let y: Int
    let width: Int
    let height: Int
}

struct DefectMetadataJSON: Codable, Sendable {
    let id: Int
    let type: SyntheticDefectType
    let bbox: BBoxJSON
    let area: Int
    let hardCaseFlags: [HardCaseFlag]
}

struct SampleManifestJSON: Codable, Sendable {
    let sampleId: String
    let split: String
    let seed: UInt64
    let width: Int
    let height: Int
    let bitDepth: Int
    let colorSpace: TargetColorSpaceKind
    let surface: ProductSurfaceKind
    let cleanGTPath: String
    let dirtyInputPath: String
    let gtMaskPath: String
    let shadowLuminanceRange: [Double]
    let highlightLuminanceRange: [Double]
    let defectCount: Int
    let totalDefectArea: Int
    let defects: [DefectMetadataJSON]
}

struct DatasetIndexJSON: Codable, Sendable {
    let split: String
    let rootSeed: UInt64
    let sampleCount: Int
    let samples: [SampleManifestJSON]
}

// MARK: - Math & Noise Helpers

private struct Vec3: Sendable {
    var r: Double
    var g: Double
    var b: Double

    static func + (lhs: Vec3, rhs: Vec3) -> Vec3 {
        Vec3(r: lhs.r + rhs.r, g: lhs.g + rhs.g, b: lhs.b + rhs.b)
    }

    static func - (lhs: Vec3, rhs: Vec3) -> Vec3 {
        Vec3(r: lhs.r - rhs.r, g: lhs.g - rhs.g, b: lhs.b - rhs.b)
    }

    static func * (lhs: Vec3, rhs: Double) -> Vec3 {
        Vec3(r: lhs.r * rhs, g: lhs.g * rhs, b: lhs.b * rhs)
    }

    func clamped01() -> Vec3 {
        Vec3(
            r: min(max(r, 0.0), 1.0),
            g: min(max(g, 0.0), 1.0),
            b: min(max(b, 0.0), 1.0)
        )
    }

    func lerp(to other: Vec3, t: Double) -> Vec3 {
        let u = min(max(t, 0.0), 1.0)
        return Vec3(
            r: r + (other.r - r) * u,
            g: g + (other.g - g) * u,
            b: b + (other.b - b) * u
        )
    }
}

private struct PixelRect: Sendable {
    let x: Int
    let y: Int
    let width: Int
    let height: Int

    var maxX: Int { x + width }
    var maxY: Int { y + height }

    func expanded(by margin: Int, maxWidth: Int, maxHeight: Int) -> PixelRect {
        let nx = max(0, x - margin)
        let ny = max(0, y - margin)
        let nx2 = min(maxWidth, maxX + margin)
        let ny2 = min(maxHeight, maxY + margin)
        return PixelRect(x: nx, y: ny, width: max(0, nx2 - nx), height: max(0, ny2 - ny))
    }

    func intersects(_ other: PixelRect) -> Bool {
        !(maxX <= other.x || other.maxX <= x || maxY <= other.y || other.maxY <= y)
    }

    func contains(x px: Int, y py: Int) -> Bool {
        px >= x && px < maxX && py >= y && py < maxY
    }
}

@inline(__always)
private func smoothstep(_ edge0: Double, _ edge1: Double, _ x: Double) -> Double {
    if edge1 <= edge0 { return x >= edge1 ? 1.0 : 0.0 }
    let t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)
}

@inline(__always)
private func hash2D(_ ix: Int, _ iy: Int, _ seed: UInt64) -> Double {
    var h = UInt64(bitPattern: Int64(ix)) &* 0x9E37_79B9_7F4A_7C15
    h ^= UInt64(bitPattern: Int64(iy)) &* 0xBF58_476D_1CE4_E5B9
    h ^= seed &* 0x94D0_49BB_1331_11EB
    h ^= h >> 30
    h &*= 0xBF58_476D_1CE4_E5B9
    h ^= h >> 27
    h &*= 0x94D0_49BB_1331_11EB
    h ^= h >> 31
    return Double(h >> 11) / Double(1 << 53)
}

@inline(__always)
private func valueNoise2D(_ x: Double, _ y: Double, _ seed: UInt64) -> Double {
    let ix = Int(floor(x))
    let iy = Int(floor(y))
    let fx = x - Double(ix)
    let fy = y - Double(iy)
    let ux = fx * fx * (3.0 - 2.0 * fx)
    let uy = fy * fy * (3.0 - 2.0 * fy)
    let v00 = hash2D(ix, iy, seed)
    let v10 = hash2D(ix + 1, iy, seed)
    let v01 = hash2D(ix, iy + 1, seed)
    let v11 = hash2D(ix + 1, iy + 1, seed)
    let a = v00 + (v10 - v00) * ux
    let b = v01 + (v11 - v01) * ux
    return a + (b - a) * uy
}

@inline(__always)
private func valueNoise1D(_ x: Double, _ seed: UInt64) -> Double {
    let ix = Int(floor(x))
    let fx = x - Double(ix)
    let ux = fx * fx * (3.0 - 2.0 * fx)
    let v0 = hash2D(ix, 0, seed)
    let v1 = hash2D(ix + 1, 0, seed)
    return v0 + (v1 - v0) * ux
}

// MARK: - Scene Layout & Markings

private struct SceneGeometry: Sendable {
    let width: Int
    let height: Int
    let objLeft: Double
    let objTop: Double
    let objRight: Double
    let objBottom: Double
    let cornerRadius: Double
    let bevelWidth: Double
    let shadowRect: PixelRect
    let highlightRect: PixelRect
    let markingRect: PixelRect
    let barcodeRect: PixelRect
    let surfaceAngle: Double
    let ridgePeriod: Double

    var objCenterX: Double { (objLeft + objRight) * 0.5 }
    var objCenterY: Double { (objTop + objBottom) * 0.5 }

    /// Signed distance to rounded-rectangle product silhouette (< 0 inside, > 0 outside).
    @inline(__always)
    func signedDistanceToProduct(x: Double, y: Double) -> Double {
        let halfW = (objRight - objLeft) * 0.5 - cornerRadius
        let halfH = (objBottom - objTop) * 0.5 - cornerRadius
        let dx = abs(x - objCenterX) - halfW
        let dy = abs(y - objCenterY) - halfH
        let outDist = hypot(max(dx, 0.0), max(dy, 0.0))
        let inDist = min(max(dx, dy), 0.0)
        return outDist + inDist - cornerRadius
    }
}

private func renderMarkingsMask(
    geometry: SceneGeometry,
    serialString: String,
    modelString: String
) -> [UInt8] {
    let w = geometry.width
    let h = geometry.height
    var mask = [UInt8](repeating: 0, count: w * h)

    guard let grayCS = CGColorSpace(name: CGColorSpace.linearGray) ?? Optional(CGColorSpaceCreateDeviceGray()) else {
        return mask
    }

    mask.withUnsafeMutableBytes { rawPtr in
        guard let base = rawPtr.baseAddress,
              let ctx = CGContext(
                  data: base,
                  width: w,
                  height: h,
                  bitsPerComponent: 8,
                  bytesPerRow: w,
                  space: grayCS,
                  bitmapInfo: CGImageAlphaInfo.none.rawValue
              )
        else {
            return
        }

        ctx.setFillColor(gray: 0.0, alpha: 1.0)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.setAllowsAntialiasing(true)
        ctx.setShouldAntialias(true)

        // Flip to top-left coordinate system so PixelRect matches CGContext coordinates.
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)

        // Draw crisp vector logo mark + fine alignment ticks
        let mr = geometry.markingRect
        let logoSize = min(Double(mr.height) * 0.72, Double(mr.width) * 0.22)
        let logoCX = Double(mr.x) + logoSize * 0.65
        let logoCY = Double(mr.y) + Double(mr.height) * 0.5

        ctx.setStrokeColor(gray: 1.0, alpha: 1.0)
        ctx.setLineWidth(max(2.0, logoSize * 0.09))
        ctx.strokeEllipse(in: CGRect(
            x: logoCX - logoSize * 0.42,
            y: logoCY - logoSize * 0.42,
            width: logoSize * 0.84,
            height: logoSize * 0.84
        ))

        ctx.setLineWidth(max(1.5, logoSize * 0.055))
        ctx.strokeEllipse(in: CGRect(
            x: logoCX - logoSize * 0.21,
            y: logoCY - logoSize * 0.21,
            width: logoSize * 0.42,
            height: logoSize * 0.42
        ))

        // Precision crosshairs
        for angle in [0.0, Double.pi * 0.5, Double.pi, Double.pi * 1.5] {
            let r0 = logoSize * 0.28
            let r1 = logoSize * 0.52
            ctx.move(to: CGPoint(x: logoCX + cos(angle) * r0, y: logoCY + sin(angle) * r0))
            ctx.addLine(to: CGPoint(x: logoCX + cos(angle) * r1, y: logoCY + sin(angle) * r1))
        }
        ctx.strokePath()

        // Crisp laser-engraved / printed vector lettering inside markingRect
        let textX = CGFloat(Double(mr.x) + logoSize * 1.32)
        let charH1 = max(14.0, CGFloat(mr.height) * 0.28)
        let charH2 = max(11.0, CGFloat(mr.height) * 0.22)
        let line1Top = CGFloat(Double(mr.y) + Double(mr.height) * 0.16)
        let line2Top = CGFloat(Double(mr.y) + Double(mr.height) * 0.58)
        ctx.setStrokeColor(gray: 1.0, alpha: 1.0)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        drawVectorEngravedText(
            ctx: ctx,
            text: modelString,
            x: textX,
            y: line1Top,
            charHeight: charH1,
            strokeWidth: max(2.0, charH1 * 0.14)
        )
        drawVectorEngravedText(
            ctx: ctx,
            text: serialString,
            x: textX,
            y: line2Top,
            charHeight: charH2,
            strokeWidth: max(1.6, charH2 * 0.13)
        )

        // Crisp 1D barcode inside barcodeRect
        let br = geometry.barcodeRect
        var bx = Double(br.x)
        let barTop = Double(br.y) + 2.0
        let barH = Double(br.height) - 4.0
        let pattern: [Int] = [3, 1, 2, 1, 4, 2, 1, 3, 1, 2, 2, 1, 3, 2, 1, 1, 4, 1, 2, 2, 1, 3, 1, 2, 3]
        let unitW = max(1.5, Double(br.width) / Double(pattern.reduce(0, +)))
        ctx.setFillColor(gray: 1.0, alpha: 1.0)
        for (idx, units) in pattern.enumerated() {
            let bw = Double(units) * unitW
            if idx % 2 == 0 {
                ctx.fill(CGRect(x: bx, y: barTop, width: bw, height: barH))
            }
            bx += bw
        }
    }

    return mask
}

private func vectorGlyphStrokes(_ ch: Character) -> [[(CGFloat, CGFloat)]] {
    switch ch {
    case "A": return [[(0, 1), (0.5, 0), (1, 1)], [(0.2, 0.65), (0.8, 0.65)]]
    case "B": return [[(0, 1), (0, 0), (0.7, 0), (0.95, 0.15), (0.95, 0.35), (0.7, 0.48), (0, 0.48)], [(0.7, 0.48), (1, 0.62), (1, 0.85), (0.7, 1), (0, 1)]]
    case "C": return [[(0.95, 0.2), (0.7, 0), (0.25, 0), (0, 0.25), (0, 0.75), (0.25, 1), (0.7, 1), (0.95, 0.8)]]
    case "D": return [[(0, 0), (0, 1), (0.65, 1), (1, 0.75), (1, 0.25), (0.65, 0), (0, 0)]]
    case "E": return [[(0.95, 0), (0, 0), (0, 1), (0.95, 1)], [(0, 0.5), (0.75, 0.5)]]
    case "F": return [[(0.95, 0), (0, 0), (0, 1)], [(0, 0.5), (0.75, 0.5)]]
    case "G": return [[(0.95, 0.2), (0.7, 0), (0.25, 0), (0, 0.25), (0, 0.75), (0.25, 1), (0.75, 1), (1, 0.75), (1, 0.52), (0.55, 0.52)]]
    case "H": return [[(0, 0), (0, 1)], [(1, 0), (1, 1)], [(0, 0.5), (1, 0.5)]]
    case "I": return [[(0.2, 0), (0.8, 0)], [(0.5, 0), (0.5, 1)], [(0.2, 1), (0.8, 1)]]
    case "J": return [[(0.85, 0), (0.85, 0.78), (0.6, 1), (0.25, 1), (0.05, 0.8)]]
    case "K": return [[(0, 0), (0, 1)], [(0.95, 0), (0, 0.55), (0.95, 1)]]
    case "L": return [[(0, 0), (0, 1), (0.95, 1)]]
    case "M": return [[(0, 1), (0, 0), (0.5, 0.55), (1, 0), (1, 1)]]
    case "N": return [[(0, 1), (0, 0), (1, 1), (1, 0)]]
    case "O": return [[(0.25, 0), (0.75, 0), (1, 0.25), (1, 0.75), (0.75, 1), (0.25, 1), (0, 0.75), (0, 0.25), (0.25, 0)]]
    case "P": return [[(0, 1), (0, 0), (0.72, 0), (1, 0.18), (1, 0.38), (0.72, 0.55), (0, 0.55)]]
    case "Q": return [[(0.25, 0), (0.75, 0), (1, 0.25), (1, 0.75), (0.75, 1), (0.25, 1), (0, 0.75), (0, 0.25), (0.25, 0)], [(0.6, 0.7), (1.02, 1.05)]]
    case "R": return [[(0, 1), (0, 0), (0.72, 0), (1, 0.16), (1, 0.36), (0.72, 0.52), (0, 0.52)], [(0.55, 0.52), (1, 1)]]
    case "S": return [[(0.95, 0.18), (0.72, 0), (0.25, 0), (0.02, 0.18), (0.02, 0.36), (0.25, 0.48), (0.75, 0.54), (0.98, 0.68), (0.98, 0.85), (0.72, 1), (0.25, 1), (0, 0.82)]]
    case "T": return [[(0, 0), (1, 0)], [(0.5, 0), (0.5, 1)]]
    case "U": return [[(0, 0), (0, 0.75), (0.25, 1), (0.75, 1), (1, 0.75), (1, 0)]]
    case "V": return [[(0, 0), (0.5, 1), (1, 0)]]
    case "W": return [[(0, 0), (0.25, 1), (0.5, 0.45), (0.75, 1), (1, 0)]]
    case "X": return [[(0, 0), (1, 1)], [(1, 0), (0, 1)]]
    case "Y": return [[(0, 0), (0.5, 0.52), (1, 0)], [(0.5, 0.52), (0.5, 1)]]
    case "Z": return [[(0, 0), (1, 0), (0, 1), (1, 1)]]
    case "0": return [[(0.25, 0), (0.75, 0), (1, 0.22), (1, 0.78), (0.75, 1), (0.25, 1), (0, 0.78), (0, 0.22), (0.25, 0)], [(0.18, 0.82), (0.82, 0.18)]]
    case "1": return [[(0.25, 0.2), (0.55, 0), (0.55, 1)], [(0.2, 1), (0.85, 1)]]
    case "2": return [[(0.05, 0.22), (0.28, 0), (0.75, 0), (0.98, 0.22), (0.98, 0.42), (0.02, 1), (1, 1)]]
    case "3": return [[(0.05, 0.18), (0.28, 0), (0.75, 0), (0.98, 0.2), (0.98, 0.36), (0.72, 0.48), (0.38, 0.48)], [(0.72, 0.48), (0.98, 0.62), (0.98, 0.82), (0.75, 1), (0.28, 1), (0.05, 0.82)]]
    case "4": return [[(0.8, 1), (0.8, 0), (0.05, 0.68), (1, 0.68)]]
    case "5": return [[(0.95, 0), (0.08, 0), (0.05, 0.45), (0.72, 0.45), (0.98, 0.62), (0.98, 0.82), (0.72, 1), (0.22, 1), (0.02, 0.85)]]
    case "6": return [[(0.85, 0.12), (0.65, 0), (0.28, 0), (0.02, 0.25), (0.02, 0.78), (0.28, 1), (0.75, 1), (0.98, 0.8), (0.98, 0.6), (0.75, 0.45), (0.05, 0.45)]]
    case "7": return [[(0, 0), (1, 0), (0.38, 1)]]
    case "8": return [[(0.28, 0), (0.72, 0), (0.95, 0.18), (0.95, 0.35), (0.72, 0.48), (0.28, 0.48), (0.05, 0.35), (0.05, 0.18), (0.28, 0)], [(0.28, 0.48), (0.02, 0.64), (0.02, 0.84), (0.28, 1), (0.72, 1), (0.98, 0.84), (0.98, 0.64), (0.72, 0.48)]]
    case "9": return [[(0.95, 0.55), (0.25, 0.55), (0.02, 0.38), (0.02, 0.18), (0.25, 0), (0.75, 0), (0.98, 0.22), (0.98, 0.75), (0.72, 1), (0.3, 1), (0.1, 0.88)]]
    case "-": return [[(0.18, 0.5), (0.82, 0.5)]]
    case ".": return [[(0.45, 0.92), (0.55, 0.92), (0.55, 1.0), (0.45, 1.0), (0.45, 0.92)]]
    default: return []
    }
}

private func drawVectorEngravedText(
    ctx: CGContext,
    text: String,
    x: CGFloat,
    y: CGFloat,
    charHeight: CGFloat,
    strokeWidth: CGFloat
) {
    let charWidth = charHeight * 0.62
    let advance = charHeight * 0.86
    ctx.setLineWidth(strokeWidth)
    var cursorX = x
    for ch in text.uppercased() {
        let strokes = vectorGlyphStrokes(ch)
        for poly in strokes where poly.count >= 2 {
            ctx.move(to: CGPoint(x: cursorX + poly[0].0 * charWidth, y: y + poly[0].1 * charHeight))
            for pt in poly.dropFirst() {
                ctx.addLine(to: CGPoint(x: cursorX + pt.0 * charWidth, y: y + pt.1 * charHeight))
            }
        }
        cursorX += advance
    }
    ctx.strokePath()
}

// MARK: - Surface & Lighting Synthesizer

private struct SurfaceParams: Sendable {
    let kind: ProductSurfaceKind
    let baseColor: Vec3
    let markingColor: Vec3
    let bgTopColor: Vec3
    let bgBottomColor: Vec3
    let seed: UInt64
    let brushAngle: Double
    let ridgePeriod: Double
    let ridgeAngle: Double
    let weavePitch: Double
    let specularStrength: Double
    let microGrainAmp: Double
}

private func makeSurfaceParams(
    kind: ProductSurfaceKind,
    rng: inout SplitMix64,
    seed: UInt64
) -> SurfaceParams {
    let bgTop = Vec3(
        r: rng.nextDouble(in: 0.72...0.82),
        g: rng.nextDouble(in: 0.73...0.83),
        b: rng.nextDouble(in: 0.75...0.86)
    )
    let bgBottom = Vec3(
        r: rng.nextDouble(in: 0.42...0.54),
        g: rng.nextDouble(in: 0.44...0.56),
        b: rng.nextDouble(in: 0.47...0.59)
    )

    switch kind {
    case .mattePlastic:
        let palettes = [
            Vec3(r: 0.11, g: 0.12, b: 0.14),
            Vec3(r: 0.18, g: 0.21, b: 0.25),
            Vec3(r: 0.24, g: 0.22, b: 0.20),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.86, g: 0.88, b: 0.90),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: 0,
            ridgePeriod: 0,
            ridgeAngle: 0,
            weavePitch: 0,
            specularStrength: 0.34,
            microGrainAmp: 0.024
        )
    case .glossyPlastic:
        let palettes = [
            Vec3(r: 0.05, g: 0.06, b: 0.08),
            Vec3(r: 0.08, g: 0.14, b: 0.26),
            Vec3(r: 0.22, g: 0.05, b: 0.07),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.91, g: 0.92, b: 0.94),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: 0,
            ridgePeriod: 0,
            ridgeAngle: 0,
            weavePitch: 0,
            specularStrength: 0.92,
            microGrainAmp: 0.004
        )
    case .anodizedMetal:
        let palettes = [
            Vec3(r: 0.22, g: 0.24, b: 0.27),
            Vec3(r: 0.16, g: 0.21, b: 0.29),
            Vec3(r: 0.29, g: 0.25, b: 0.21),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.90, g: 0.91, b: 0.93),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: 0,
            ridgePeriod: 0,
            ridgeAngle: 0,
            weavePitch: 0,
            specularStrength: 0.68,
            microGrainAmp: 0.018
        )
    case .brushedMetal:
        let palettes = [
            Vec3(r: 0.44, g: 0.46, b: 0.49),
            Vec3(r: 0.36, g: 0.39, b: 0.42),
            Vec3(r: 0.48, g: 0.45, b: 0.40),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.08, g: 0.09, b: 0.11),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: rng.nextDouble(in: -0.22...0.22),
            ridgePeriod: 0,
            ridgeAngle: 0,
            weavePitch: 0,
            specularStrength: 0.78,
            microGrainAmp: 0.055
        )
    case .fdmPrint:
        let palettes = [
            Vec3(r: 0.14, g: 0.16, b: 0.19),
            Vec3(r: 0.26, g: 0.29, b: 0.34),
            Vec3(r: 0.18, g: 0.27, b: 0.24),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.89, g: 0.90, b: 0.92),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: 0,
            ridgePeriod: rng.nextDouble(in: 5.5...8.5),
            ridgeAngle: rng.nextDouble(in: -0.14...0.14),
            weavePitch: 0,
            specularStrength: 0.62,
            microGrainAmp: 0.014
        )
    case .complexTexture:
        let palettes = [
            Vec3(r: 0.14, g: 0.15, b: 0.17),
            Vec3(r: 0.24, g: 0.25, b: 0.27),
            Vec3(r: 0.19, g: 0.21, b: 0.25),
        ]
        let base = palettes[rng.nextInt(in: 0...(palettes.count - 1))]
        return SurfaceParams(
            kind: kind,
            baseColor: base,
            markingColor: Vec3(r: 0.91, g: 0.91, b: 0.93),
            bgTopColor: bgTop,
            bgBottomColor: bgBottom,
            seed: seed,
            brushAngle: 0,
            ridgePeriod: 0,
            ridgeAngle: 0,
            weavePitch: rng.nextDouble(in: 10.0...16.0),
            specularStrength: 0.72,
            microGrainAmp: 0.032
        )
    }
}

private func synthesizeCleanPixels(
    geometry: SceneGeometry,
    surface: SurfaceParams,
    colorSpace: TargetColorSpaceKind,
    markingsMask: [UInt8]
) -> [UInt16] {
    let w = geometry.width
    let h = geometry.height
    var out = [UInt16](repeating: 0, count: w * h * 3)

    let invW = 1.0 / Double(max(1, w - 1))
    let invH = 1.0 / Double(max(1, h - 1))
    let objW = max(1.0, geometry.objRight - geometry.objLeft)
    let objH = max(1.0, geometry.objBottom - geometry.objTop)

    // Deep shadow cavity/band & softbox highlight coordinates inside product
    let shCX = Double(geometry.shadowRect.x) + Double(geometry.shadowRect.width) * 0.5
    let shCY = Double(geometry.shadowRect.y) + Double(geometry.shadowRect.height) * 0.5
    let shHalfW = max(1.0, Double(geometry.shadowRect.width) * 0.5)
    let shHalfH = max(1.0, Double(geometry.shadowRect.height) * 0.5)

    let hlCX = Double(geometry.highlightRect.x) + Double(geometry.highlightRect.width) * 0.5
    let hlCY = Double(geometry.highlightRect.y) + Double(geometry.highlightRect.height) * 0.5
    let hlHalfW = max(1.0, Double(geometry.highlightRect.width) * 0.5)
    let hlHalfH = max(1.0, Double(geometry.highlightRect.height) * 0.5)

    let cosBrush = cos(surface.brushAngle)
    let sinBrush = sin(surface.brushAngle)
    let cosRidge = cos(surface.ridgeAngle)
    let sinRidge = sin(surface.ridgeAngle)

    let specTint = Vec3(r: 0.99, g: 0.985, b: 0.975)

    for y in 0..<h {
        let fy = Double(y)
        let vNorm = fy * invH
        let bgBase = surface.bgTopColor.lerp(to: surface.bgBottomColor, t: pow(vNorm, 0.9))

        for x in 0..<w {
            let fx = Double(x)
            let uNorm = fx * invW

            let sdf = geometry.signedDistanceToProduct(x: fx, y: fy)

            // Studio sweep + subtle radial vignette + soft drop shadow outside product
            let shadowOffsetSDF = geometry.signedDistanceToProduct(x: fx - 12.0, y: fy - 16.0)
            let dropShadow = 1.0 - 0.52 * (1.0 - smoothstep(-2.0, 38.0, shadowOffsetSDF))
            let bgVignette = 1.0 - 0.14 * ((uNorm - 0.5) * (uNorm - 0.5) + (vNorm - 0.5) * (vNorm - 0.5))
            let bgColor = (bgBase * (dropShadow * bgVignette)).clamped01()

            var pixelNorm = bgColor

            if sdf < 1.5 {
                let insideAlpha = 1.0 - smoothstep(-0.75, 0.75, sdf)

                // Smooth 16-bit studio lighting ramp across product face
                let localU = (fx - geometry.objLeft) / objW
                let localV = (fy - geometry.objTop) / objH
                let ramp = 0.52 + 0.34 * (1.0 - localU) + 0.22 * (1.0 - localV)

                // Sharp beveled edge catchlight along outer perimeter
                let bevelBand = 1.0 - smoothstep(0.0, geometry.bevelWidth, abs(sdf + geometry.bevelWidth * 0.5))
                let topLeftBias = max(0.0, 0.65 * (1.0 - localU) + 0.65 * (1.0 - localV) - 0.25)
                let bevelHighlight = bevelBand * (0.28 + 0.55 * topLeftBias)

                // Deep recessed shadow region: target normalized L in [0.01, 0.05]
                let shDX = abs(fx - shCX) / shHalfW
                let shDY = abs(fy - shCY) / shHalfH
                let shDist = max(shDX, shDY)
                let shadowBlend = 1.0 - smoothstep(0.68, 1.05, shDist)
                let shadowTargetL = 0.012 + 0.034 * (0.5 * localU + 0.5 * (1.0 - localV))

                // Softbox specular highlight region: target normalized L in [0.92, 0.995]
                let hlDX = (fx - hlCX) / hlHalfW
                let hlDY = (fy - hlCY) / hlHalfH
                let hlR = hypot(hlDX * 0.85, hlDY * 1.15)
                let softboxCore = 1.0 - smoothstep(0.25, 1.05, hlR)
                let softboxPlateau = 1.0 - smoothstep(0.0, 0.65, hlR)

                // Material-specific surface texture modulation
                var texGain = 1.0
                var ridgeGlint = 0.0

                switch surface.kind {
                case .mattePlastic:
                    let g1 = valueNoise2D(fx * 0.65, fy * 0.65, surface.seed ^ 0x11)
                    let g2 = valueNoise2D(fx * 1.55, fy * 1.55, surface.seed ^ 0x22)
                    texGain = 1.0 + surface.microGrainAmp * ((g1 * 0.6 + g2 * 0.4) - 0.5) * 2.0

                case .glossyPlastic:
                    let g1 = valueNoise2D(fx * 0.25, fy * 0.25, surface.seed ^ 0x33)
                    texGain = 1.0 + surface.microGrainAmp * (g1 - 0.5) * 2.0

                case .anodizedMetal:
                    let bead1 = valueNoise2D(fx * 0.9, fy * 0.9, surface.seed ^ 0x44)
                    let bead2 = hash2D(x, y, surface.seed ^ 0x55)
                    texGain = 1.0 + surface.microGrainAmp * ((bead1 * 0.65 + bead2 * 0.35) - 0.5) * 2.0

                case .brushedMetal:
                    let rx = fx * cosBrush + fy * sinBrush
                    let ry = -fx * sinBrush + fy * cosBrush
                    let fineStreak = valueNoise1D(ry * 1.45, surface.seed ^ 0x61) - 0.5
                    let medStreak = valueNoise1D(ry * 0.38, surface.seed ^ 0x62) - 0.5
                    let alongMod = valueNoise2D(rx * 0.035, ry * 0.9, surface.seed ^ 0x63) - 0.5
                    let streak = fineStreak * 0.65 + medStreak * 0.45 + alongMod * 0.35
                    texGain = 1.0 + surface.microGrainAmp * streak * 2.2

                case .fdmPrint:
                    let rx = fx * cosRidge + fy * sinRidge
                    let ry = -fx * sinRidge + fy * cosRidge
                    let jitter = (valueNoise1D(ry * 0.08, surface.seed ^ 0x71) - 0.5) * 0.35
                    let phase = (2.0 * Double.pi / surface.ridgePeriod) * (ry + jitter)
                    let alongWave = 0.08 * sin(rx * 0.06 + valueNoise2D(rx * 0.02, ry * 0.15, surface.seed ^ 0x72) * 3.0)
                    let harmonic = sin(phase + alongWave)
                        + 0.28 * sin(2.0 * phase + 0.35)
                        + 0.10 * sin(3.0 * phase - 0.2)
                    // Ridge crests catch specular glint while valleys sit slightly darker
                    texGain = 1.0 + 0.16 * harmonic
                    ridgeGlint = max(0.0, sin(phase + alongWave)) * 0.14

                case .complexTexture:
                    // Diamond knurling + woven twill modulation
                    let pitch = surface.weavePitch
                    let d1 = (fx + fy) * (2.0 * Double.pi / pitch)
                    let d2 = (fx - fy) * (2.0 * Double.pi / pitch)
                    let knurl = 0.5 * sin(d1) + 0.5 * sin(d2)
                    let fiber = (valueNoise2D(fx * 0.85, fy * 0.85, surface.seed ^ 0x81) - 0.5) * 0.4
                    texGain = 1.0 + 0.18 * knurl + surface.microGrainAmp * fiber
                    ridgeGlint = max(0.0, knurl) * 0.09
                }

                // Compose linear surface color
                var objLinear = surface.baseColor * (ramp * texGain)
                objLinear = objLinear + specTint * (bevelHighlight * surface.specularStrength * 0.65 + ridgeGlint * surface.specularStrength)

                // Softbox specular highlight peaking smoothly in [0.92, 0.995] in encoded space
                let specAmount = softboxCore * (0.45 + 0.55 * surface.specularStrength)
                let softboxLinear = colorSpace.decodeNormalizedToLinear(0.92 + 0.072 * softboxPlateau)
                let targetSpecVec = Vec3(r: softboxLinear, g: softboxLinear, b: softboxLinear * 0.995)
                objLinear = objLinear.lerp(to: targetSpecVec, t: min(1.0, specAmount + softboxPlateau * 0.72))

                // Apply engraved / printed product markings (crisp vector text, logo, barcode)
                let markAlpha = Double(markingsMask[y * w + x]) / 255.0
                if markAlpha > 0.0 {
                    let markLin = surface.markingColor * (0.82 + 0.18 * ramp)
                    objLinear = objLinear.lerp(to: markLin, t: markAlpha * 0.94)
                }

                // Apply deep shadow region smoothly without crushing 16-bit texture modulation
                if shadowBlend > 0.0 {
                    let shLin = colorSpace.decodeNormalizedToLinear(shadowTargetL * (0.94 + 0.06 * texGain))
                    let shColor = Vec3(
                        r: shLin * (0.95 + 0.08 * surface.baseColor.r),
                        g: shLin * (0.97 + 0.06 * surface.baseColor.g),
                        b: shLin * (1.02 + 0.06 * surface.baseColor.b)
                    )
                    objLinear = objLinear.lerp(to: shColor, t: shadowBlend)
                }

                // Encode linear -> target color space transfer curve
                let objNorm = Vec3(
                    r: colorSpace.encodeLinearToNormalized(objLinear.r),
                    g: colorSpace.encodeLinearToNormalized(objLinear.g),
                    b: colorSpace.encodeLinearToNormalized(objLinear.b)
                ).clamped01()

                pixelNorm = bgColor.lerp(to: objNorm, t: insideAlpha)
            }

            let idx = (y * w + x) * 3
            out[idx] = UInt16((min(max(pixelNorm.r, 0.0), 1.0) * 65535.0).rounded())
            out[idx + 1] = UInt16((min(max(pixelNorm.g, 0.0), 1.0) * 65535.0).rounded())
            out[idx + 2] = UInt16((min(max(pixelNorm.b, 0.0), 1.0) * 65535.0).rounded())
        }
    }

    return out
}

// MARK: - Defect Injection

private func cubicBezierPoint(
    p0: (Double, Double),
    p1: (Double, Double),
    p2: (Double, Double),
    p3: (Double, Double),
    t: Double
) -> (Double, Double) {
    let u = 1.0 - t
    let uu = u * u
    let tt = t * t
    let uuu = uu * u
    let ttt = tt * t
    let x = uuu * p0.0 + 3.0 * uu * t * p1.0 + 3.0 * u * tt * p2.0 + ttt * p3.0
    let y = uuu * p0.1 + 3.0 * uu * t * p1.1 + 3.0 * u * tt * p2.1 + ttt * p3.1
    return (x, y)
}

private struct DefectAnchor: Sendable {
    let cx: Double
    let cy: Double
    let preferredType: SyntheticDefectType?
    let forcedFlags: [HardCaseFlag]
}

private func buildDefectAnchors(
    geometry: SceneGeometry,
    surfaceKind: ProductSurfaceKind,
    rng: inout SplitMix64,
    totalCount: Int
) -> [DefectAnchor] {
    var anchors: [DefectAnchor] = []

    // 1. Touching sharp object edge / bevel
    let edgeY = rng.nextDouble(in: (geometry.objTop + 60.0)...(geometry.objBottom - 60.0))
    let edgeX = rng.nextBool() ? geometry.objLeft : geometry.objRight
    anchors.append(DefectAnchor(
        cx: edgeX + rng.nextDouble(in: -2.0...2.0),
        cy: edgeY,
        preferredType: rng.nextBool() ? .brightDust : .hairOrLint,
        forcedFlags: [.touchingObjectEdge]
    ))

    // 2. Near text / logo / barcode
    let nearLogo = rng.nextBool()
    let targetRect = nearLogo ? geometry.markingRect : geometry.barcodeRect
    anchors.append(DefectAnchor(
        cx: Double(targetRect.x) + rng.nextDouble(in: 4.0...max(6.0, Double(targetRect.width - 4))),
        cy: Double(targetRect.y) + rng.nextDouble(in: -5.0...Double(targetRect.height + 5)),
        preferredType: rng.nextBool() ? .darkDust : .hairOrLint,
        forcedFlags: [.nearTextOrLogo]
    ))

    // 3. Inside deep shadow [0.01, 0.05]
    anchors.append(DefectAnchor(
        cx: Double(geometry.shadowRect.x) + Double(geometry.shadowRect.width) * rng.nextDouble(in: 0.25...0.75),
        cy: Double(geometry.shadowRect.y) + Double(geometry.shadowRect.height) * rng.nextDouble(in: 0.25...0.75),
        preferredType: .brightDust,
        forcedFlags: [.inDeepShadow]
    ))

    // 4. Inside bright softbox highlight [0.92, 0.995]
    anchors.append(DefectAnchor(
        cx: Double(geometry.highlightRect.x) + Double(geometry.highlightRect.width) * rng.nextDouble(in: 0.28...0.72),
        cy: Double(geometry.highlightRect.y) + Double(geometry.highlightRect.height) * rng.nextDouble(in: 0.28...0.72),
        preferredType: .darkDust,
        forcedFlags: [.inBrightHighlight]
    ))

    // 5. Material-specific hard case (FDM ridges / brushed striations / knurled weave)
    var matFlags: [HardCaseFlag] = []
    if surfaceKind == .fdmPrint { matFlags.append(.crossingFDMRidges) }
    if surfaceKind == .brushedMetal { matFlags.append(.onBrushedStriations) }
    if surfaceKind == .complexTexture { matFlags.append(.onKnurledWeave) }
    if !matFlags.isEmpty {
        anchors.append(DefectAnchor(
            cx: rng.nextDouble(in: (geometry.objLeft + 70.0)...(geometry.objRight - 70.0)),
            cy: rng.nextDouble(in: (geometry.objTop + 70.0)...(geometry.objBottom - 70.0)),
            preferredType: .hairOrLint,
            forcedFlags: matFlags
        ))
    }

    // 6. Additional mixed defects distributed over the product & studio sweep
    while anchors.count < totalCount {
        let cx = rng.nextDouble(in: (geometry.objLeft + 25.0)...(geometry.objRight - 25.0))
        let cy = rng.nextDouble(in: (geometry.objTop + 25.0)...(geometry.objBottom - 25.0))
        anchors.append(DefectAnchor(
            cx: cx,
            cy: cy,
            preferredType: nil,
            forcedFlags: []
        ))
    }

    return anchors
}

private func classifyHardCaseFlags(
    bbox: PixelRect,
    geometry: SceneGeometry,
    surfaceKind: ProductSurfaceKind,
    seedFlags: [HardCaseFlag]
) -> [HardCaseFlag] {
    var flags = Set(seedFlags)

    // Check proximity to product edge
    let corners: [(Double, Double)] = [
        (Double(bbox.x), Double(bbox.y)),
        (Double(bbox.maxX), Double(bbox.y)),
        (Double(bbox.x), Double(bbox.maxY)),
        (Double(bbox.maxX), Double(bbox.maxY)),
    ]
    var minAbsSDF = Double.greatestFiniteMagnitude
    var hasInside = false
    var hasOutside = false
    for (px, py) in corners {
        let s = geometry.signedDistanceToProduct(x: px, y: py)
        minAbsSDF = min(minAbsSDF, abs(s))
        if s < 0 { hasInside = true }
        if s > 0 { hasOutside = true }
    }
    if minAbsSDF <= 6.0 || (hasInside && hasOutside) {
        flags.insert(.touchingObjectEdge)
    }

    let expandedMarking = geometry.markingRect.expanded(by: 10, maxWidth: geometry.width, maxHeight: geometry.height)
    let expandedBarcode = geometry.barcodeRect.expanded(by: 10, maxWidth: geometry.width, maxHeight: geometry.height)
    if bbox.intersects(expandedMarking) || bbox.intersects(expandedBarcode) {
        flags.insert(.nearTextOrLogo)
    }
    if bbox.intersects(geometry.shadowRect) {
        flags.insert(.inDeepShadow)
    }
    if bbox.intersects(geometry.highlightRect) {
        flags.insert(.inBrightHighlight)
    }
    if surfaceKind == .fdmPrint {
        flags.insert(.crossingFDMRidges)
    } else if surfaceKind == .brushedMetal {
        flags.insert(.onBrushedStriations)
    } else if surfaceKind == .complexTexture {
        flags.insert(.onKnurledWeave)
    }

    return flags.sorted { $0.rawValue < $1.rawValue }
}

private func injectDefects(
    cleanPixels: [UInt16],
    geometry: SceneGeometry,
    surfaceKind: ProductSurfaceKind,
    rng: inout SplitMix64,
    defectCount: Int
) -> (dirtyPixels: [UInt16], gtMask: [UInt8], metadata: [DefectMetadataJSON]) {
    let w = geometry.width
    let h = geometry.height
    var dirty = cleanPixels
    var mask = [UInt8](repeating: 0, count: w * h)
    var owner = [Int32](repeating: 0, count: w * h)
    var placedBBoxes: [PixelRect] = []
    var metadata: [DefectMetadataJSON] = []

    let anchors = buildDefectAnchors(
        geometry: geometry,
        surfaceKind: surfaceKind,
        rng: &rng,
        totalCount: defectCount
    )

    var nextDefectId = 1

    for (idx, anchor) in anchors.enumerated() {
        let type: SyntheticDefectType
        if let pref = anchor.preferredType {
            type = pref
        } else {
            let roll = rng.nextDouble()
            if roll < 0.34 {
                type = .brightDust
            } else if roll < 0.68 {
                type = .darkDust
            } else if roll < 0.88 {
                type = .hairOrLint
            } else {
                type = .smudge
            }
        }

        // Compute defect region and per-pixel alpha/color
        var minX = w
        var minY = h
        var maxX = -1
        var maxY = -1
        var pixelArea = 0

        switch type {
        case .brightDust, .darkDust:
            let diameter = rng.nextDouble(in: 2.2...31.5)
            let radius = diameter * 0.5
            let aspect = rng.nextDouble(in: 0.72...1.35)
            let rot = rng.nextDouble(in: 0.0...(Double.pi * 2.0))
            let cosR = cos(rot)
            let sinR = sin(rot)
            let phase1 = rng.nextDouble(in: 0.0...6.28)
            let phase2 = rng.nextDouble(in: 0.0...6.28)
            let lobeAmp = rng.nextDouble(in: 0.08...0.26)
            let pad = Int(ceil(radius * 1.45)) + 2

            let x0 = max(0, Int(floor(anchor.cx)) - pad)
            let x1 = min(w - 1, Int(ceil(anchor.cx)) + pad)
            let y0 = max(0, Int(floor(anchor.cy)) - pad)
            let y1 = min(h - 1, Int(ceil(anchor.cy)) + pad)

            let candidateRect = PixelRect(x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1)
            if idx >= 5 && placedBBoxes.contains(where: { $0.intersects(candidateRect) }) {
                continue
            }

            let isBright = (type == .brightDust)
            let dustTint = isBright
                ? Vec3(r: rng.nextDouble(in: 0.88...0.98), g: rng.nextDouble(in: 0.88...0.97), b: rng.nextDouble(in: 0.86...0.96))
                : Vec3(r: rng.nextDouble(in: 0.02...0.06), g: rng.nextDouble(in: 0.02...0.06), b: rng.nextDouble(in: 0.025...0.07))
            let opacity = rng.nextDouble(in: 0.68...0.96)
            let dSeed = UInt64(idx + 1) &* 0x517C_C1B7_2722_0A95

            for py in y0...y1 {
                for px in x0...x1 {
                    let dx = Double(px) - anchor.cx
                    let dy = Double(py) - anchor.cy
                    let rx = (dx * cosR + dy * sinR) / aspect
                    let ry = (-dx * sinR + dy * cosR) * aspect
                    let dist = hypot(rx, ry)
                    let theta = atan2(ry, rx)
                    let localR = radius * (1.0 + lobeAmp * sin(3.0 * theta + phase1) + 0.5 * lobeAmp * cos(5.0 * theta + phase2))
                    if dist > localR + 1.4 { continue }

                    let edgeAlpha = 1.0 - smoothstep(max(0.0, localR - 1.0), localR + 0.9, dist)
                    let grain = 0.88 + 0.12 * hash2D(px, py, dSeed)
                    let alpha = edgeAlpha * opacity * grain
                    if alpha < 0.02 { continue }

                    let pIdx = py * w + px
                    if owner[pIdx] != 0 { continue }

                    let cIdx = pIdx * 3
                    let sr = Double(dirty[cIdx]) / 65535.0
                    let sg = Double(dirty[cIdx + 1]) / 65535.0
                    let sb = Double(dirty[cIdx + 2]) / 65535.0

                    let targetR: Double
                    let targetG: Double
                    let targetB: Double
                    if isBright {
                        targetR = max(dustTint.r, min(0.996, sr + 0.35))
                        targetG = max(dustTint.g, min(0.996, sg + 0.35))
                        targetB = max(dustTint.b, min(0.996, sb + 0.34))
                    } else {
                        targetR = min(dustTint.r, sr * 0.25)
                        targetG = min(dustTint.g, sg * 0.25)
                        targetB = min(dustTint.b, sb * 0.25)
                    }

                    dirty[cIdx] = UInt16(((sr + (targetR - sr) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 1] = UInt16(((sg + (targetG - sg) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 2] = UInt16(((sb + (targetB - sb) * alpha) * 65535.0).rounded())
                    mask[pIdx] = 255
                    owner[pIdx] = Int32(nextDefectId)
                    minX = min(minX, px)
                    minY = min(minY, py)
                    maxX = max(maxX, px)
                    maxY = max(maxY, py)
                    pixelArea += 1
                }
            }

        case .hairOrLint:
            let length = rng.nextDouble(in: 35.0...220.0)
            let widthPx = rng.nextDouble(in: 1.5...5.0)
            let halfWidth = widthPx * 0.5
            let angle = rng.nextDouble(in: 0.0...(Double.pi * 2.0))
            let bend = rng.nextDouble(in: -0.45...0.45) * length
            let isCurved = rng.nextBool(probability: 0.78)

            let p0 = (anchor.cx - cos(angle) * length * 0.5, anchor.cy - sin(angle) * length * 0.5)
            let p3 = (anchor.cx + cos(angle) * length * 0.5, anchor.cy + sin(angle) * length * 0.5)
            let perpX = -sin(angle)
            let perpY = cos(angle)
            let c1Offset = isCurved ? bend : 0.0
            let c2Offset = isCurved ? bend * rng.nextDouble(in: -0.6...1.0) : 0.0
            let p1 = (
                p0.0 + (p3.0 - p0.0) * 0.33 + perpX * c1Offset,
                p0.1 + (p3.1 - p0.1) * 0.33 + perpY * c1Offset
            )
            let p2 = (
                p0.0 + (p3.0 - p0.0) * 0.67 + perpX * c2Offset,
                p0.1 + (p3.1 - p0.1) * 0.67 + perpY * c2Offset
            )

            // Sample dense polyline along Bezier curve
            let steps = max(80, Int(ceil(length * 2.5)))
            var curvePts: [(Double, Double)] = []
            curvePts.reserveCapacity(steps + 1)
            var bMinX = Double(w)
            var bMinY = Double(h)
            var bMaxX = 0.0
            var bMaxY = 0.0
            for s in 0...steps {
                let t = Double(s) / Double(steps)
                let pt = cubicBezierPoint(p0: p0, p1: p1, p2: p2, p3: p3, t: t)
                curvePts.append(pt)
                bMinX = min(bMinX, pt.0)
                bMinY = min(bMinY, pt.1)
                bMaxX = max(bMaxX, pt.0)
                bMaxY = max(bMaxY, pt.1)
            }

            let pad = Int(ceil(halfWidth + 2.0))
            let x0 = max(0, Int(floor(bMinX)) - pad)
            let x1 = min(w - 1, Int(ceil(bMaxX)) + pad)
            let y0 = max(0, Int(floor(bMinY)) - pad)
            let y1 = min(h - 1, Int(ceil(bMaxY)) + pad)
            if x1 < x0 || y1 < y0 { continue }

            let candidateRect = PixelRect(x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1)
            if idx >= 5 && placedBBoxes.contains(where: { $0.intersects(candidateRect) }) {
                continue
            }

            let isBrightLint = rng.nextBool(probability: 0.55)
            let fiberColor = isBrightLint
                ? Vec3(r: rng.nextDouble(in: 0.85...0.96), g: rng.nextDouble(in: 0.85...0.96), b: rng.nextDouble(in: 0.83...0.95))
                : Vec3(r: rng.nextDouble(in: 0.025...0.07), g: rng.nextDouble(in: 0.025...0.065), b: rng.nextDouble(in: 0.03...0.075))
            let opacity = rng.nextDouble(in: 0.72...0.95)

            for py in y0...y1 {
                for px in x0...x1 {
                    let fx = Double(px)
                    let fy = Double(py)
                    var minDistSq = Double.greatestFiniteMagnitude
                    var bestT = 0.5
                    for s in 0..<curvePts.count {
                        let dx = fx - curvePts[s].0
                        let dy = fy - curvePts[s].1
                        let d2 = dx * dx + dy * dy
                        if d2 < minDistSq {
                            minDistSq = d2
                            bestT = Double(s) / Double(steps)
                        }
                    }
                    let dist = sqrt(minDistSq)
                    if dist > halfWidth + 1.2 { continue }

                    // Taper slightly at ends
                    let endTaper = smoothstep(0.0, 0.06, bestT) * (1.0 - smoothstep(0.94, 1.0, bestT))
                    let localHW = halfWidth * (0.65 + 0.35 * endTaper)
                    let edgeAlpha = 1.0 - smoothstep(max(0.0, localHW - 0.85), localHW + 0.85, dist)
                    let alpha = edgeAlpha * opacity
                    if alpha < 0.02 { continue }

                    let pIdx = py * w + px
                    if owner[pIdx] != 0 { continue }

                    let cIdx = pIdx * 3
                    let sr = Double(dirty[cIdx]) / 65535.0
                    let sg = Double(dirty[cIdx + 1]) / 65535.0
                    let sb = Double(dirty[cIdx + 2]) / 65535.0

                    let tr = isBrightLint ? max(fiberColor.r, min(0.995, sr + 0.30)) : min(fiberColor.r, sr * 0.28)
                    let tg = isBrightLint ? max(fiberColor.g, min(0.995, sg + 0.30)) : min(fiberColor.g, sg * 0.28)
                    let tb = isBrightLint ? max(fiberColor.b, min(0.995, sb + 0.29)) : min(fiberColor.b, sb * 0.28)

                    dirty[cIdx] = UInt16(((sr + (tr - sr) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 1] = UInt16(((sg + (tg - sg) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 2] = UInt16(((sb + (tb - sb) * alpha) * 65535.0).rounded())
                    mask[pIdx] = 255
                    owner[pIdx] = Int32(nextDefectId)
                    minX = min(minX, px)
                    minY = min(minY, py)
                    maxX = max(maxX, px)
                    maxY = max(maxY, py)
                    pixelArea += 1
                }
            }

        case .smudge:
            let rxRadius = rng.nextDouble(in: 22.0...55.0)
            let ryRadius = rng.nextDouble(in: 14.0...38.0)
            let rot = rng.nextDouble(in: 0.0...(Double.pi * 2.0))
            let cosR = cos(rot)
            let sinR = sin(rot)
            let peakAlpha = rng.nextDouble(in: 0.14...0.34)
            let pad = Int(ceil(max(rxRadius, ryRadius) * 1.15)) + 2

            let x0 = max(0, Int(floor(anchor.cx)) - pad)
            let x1 = min(w - 1, Int(ceil(anchor.cx)) + pad)
            let y0 = max(0, Int(floor(anchor.cy)) - pad)
            let y1 = min(h - 1, Int(ceil(anchor.cy)) + pad)

            let candidateRect = PixelRect(x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1)
            if idx >= 5 && placedBBoxes.contains(where: { $0.intersects(candidateRect) }) {
                continue
            }

            let smudgeTint = Vec3(
                r: rng.nextDouble(in: 0.56...0.72),
                g: rng.nextDouble(in: 0.55...0.70),
                b: rng.nextDouble(in: 0.52...0.68)
            )
            let smudgeSeed = UInt64(idx + 99) &* 0x9E37_79B9_7F4A_7C15

            for py in y0...y1 {
                for px in x0...x1 {
                    let dx = Double(px) - anchor.cx
                    let dy = Double(py) - anchor.cy
                    let lx = (dx * cosR + dy * sinR) / rxRadius
                    let ly = (-dx * sinR + dy * cosR) / ryRadius
                    let r2 = lx * lx + ly * ly
                    if r2 > 1.25 { continue }

                    let env = exp(-2.4 * r2) * (1.0 - smoothstep(0.75, 1.12, sqrt(r2)))
                    // Subtle fingerprint / oily streak modulation inside smudge
                    let whorl = 0.78 + 0.22 * sin(lx * 14.0 + valueNoise2D(Double(px) * 0.08, Double(py) * 0.08, smudgeSeed) * 4.5)
                    let alpha = env * peakAlpha * whorl
                    if alpha < 0.025 { continue }

                    let pIdx = py * w + px
                    if owner[pIdx] != 0 { continue }

                    let cIdx = pIdx * 3
                    let sr = Double(dirty[cIdx]) / 65535.0
                    let sg = Double(dirty[cIdx + 1]) / 65535.0
                    let sb = Double(dirty[cIdx + 2]) / 65535.0

                    // Semi-transparent oily haze reduces local contrast slightly toward smudgeTint
                    dirty[cIdx] = UInt16(((sr + (smudgeTint.r - sr) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 1] = UInt16(((sg + (smudgeTint.g - sg) * alpha) * 65535.0).rounded())
                    dirty[cIdx + 2] = UInt16(((sb + (smudgeTint.b - sb) * alpha) * 65535.0).rounded())
                    mask[pIdx] = 255
                    owner[pIdx] = Int32(nextDefectId)
                    minX = min(minX, px)
                    minY = min(minY, py)
                    maxX = max(maxX, px)
                    maxY = max(maxY, py)
                    pixelArea += 1
                }
            }
        }

        if pixelArea > 0 && maxX >= minX && maxY >= minY {
            let bbox = PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
            placedBBoxes.append(bbox.expanded(by: 4, maxWidth: w, maxHeight: h))
            let flags = classifyHardCaseFlags(
                bbox: bbox,
                geometry: geometry,
                surfaceKind: surfaceKind,
                seedFlags: anchor.forcedFlags
            )
            metadata.append(DefectMetadataJSON(
                id: nextDefectId,
                type: type,
                bbox: BBoxJSON(x: bbox.x, y: bbox.y, width: bbox.width, height: bbox.height),
                area: pixelArea,
                hardCaseFlags: flags
            ))
            nextDefectId += 1
        }
    }

    return (dirty, mask, metadata)
}

// MARK: - 16-bit TIFF & 8-bit PNG ImageIO Writers

private enum TestGenError: Error, CustomStringConvertible {
    case imageCreationFailed(String)
    case imageDestinationFailed(String)
    case invalidArguments(String)

    var description: String {
        switch self {
        case .imageCreationFailed(let msg): return "Image creation failed: \(msg)"
        case .imageDestinationFailed(let msg): return "Image destination failed: \(msg)"
        case .invalidArguments(let msg): return "Invalid CLI arguments: \(msg)"
        }
    }
}

private func writeTIFF16RGB(
    pixels: [UInt16],
    width: Int,
    height: Int,
    colorSpace: CGColorSpace,
    to url: URL
) throws {
    let bytesPerRow = width * 3 * MemoryLayout<UInt16>.size
    let byteCount = height * bytesPerRow
    let data = pixels.withUnsafeBytes { rawPtr in
        Data(bytes: rawPtr.baseAddress!, count: byteCount)
    }
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw TestGenError.imageCreationFailed(url.path)
    }
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageByteOrderInfo.order16Host.rawValue | CGImageAlphaInfo.none.rawValue)
    guard let cgImage = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 16,
        bitsPerPixel: 48,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw TestGenError.imageCreationFailed(url.path)
    }

    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.tiff.identifier as CFString, 1, nil) else {
        throw TestGenError.imageDestinationFailed(url.path)
    }

    let props: [CFString: Any] = [
        kCGImagePropertyTIFFDictionary: [
            kCGImagePropertyTIFFCompression: 1, // Uncompressed lossless 16-bit TIFF
            kCGImagePropertyTIFFOrientation: 1,
        ]
    ]
    CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
    if !CGImageDestinationFinalize(dest) {
        throw TestGenError.imageDestinationFailed(url.path)
    }
}

private func writePNG8Gray(
    mask: [UInt8],
    width: Int,
    height: Int,
    to url: URL
) throws {
    let data = Data(mask)
    guard let provider = CGDataProvider(data: data as CFData) else {
        throw TestGenError.imageCreationFailed(url.path)
    }
    let grayCS = CGColorSpaceCreateDeviceGray()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue)
    guard let cgImage = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 8,
        bytesPerRow: width,
        space: grayCS,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw TestGenError.imageCreationFailed(url.path)
    }

    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        throw TestGenError.imageDestinationFailed(url.path)
    }
    CGImageDestinationAddImage(dest, cgImage, nil)
    if !CGImageDestinationFinalize(dest) {
        throw TestGenError.imageDestinationFailed(url.path)
    }
}

// MARK: - Sample Generation Pipeline

private struct SampleSpec: Sendable {
    let index: Int
    let sampleId: String
    let width: Int
    let height: Int
    let surface: ProductSurfaceKind
    let colorSpace: TargetColorSpaceKind
    let seed: UInt64
    let defectCount: Int
}

private func makeSceneGeometry(width: Int, height: Int, rng: inout SplitMix64, ridgePeriod: Double) -> SceneGeometry {
    let marginX = Double(width) * rng.nextDouble(in: 0.13...0.17)
    let marginY = Double(height) * rng.nextDouble(in: 0.12...0.16)
    let objLeft = marginX
    let objRight = Double(width) - marginX
    let objTop = marginY
    let objBottom = Double(height) - marginY
    let objW = objRight - objLeft
    let objH = objBottom - objTop

    let cornerRadius = min(objW, objH) * rng.nextDouble(in: 0.05...0.08)
    let bevelWidth = max(4.0, min(objW, objH) * 0.012)

    let shW = max(90, Int(objW * 0.24))
    let shH = max(80, Int(objH * 0.22))
    let shX = Int(objRight - Double(shW) - objW * 0.09)
    let shY = Int(objBottom - Double(shH) - objH * 0.09)
    let shadowRect = PixelRect(x: shX, y: shY, width: shW, height: shH)

    let hlW = max(100, Int(objW * 0.26))
    let hlH = max(80, Int(objH * 0.22))
    let hlX = Int(objLeft + objW * 0.09)
    let hlY = Int(objTop + objH * 0.09)
    let highlightRect = PixelRect(x: hlX, y: hlY, width: hlW, height: hlH)

    let markW = max(180, Int(objW * 0.42))
    let markH = max(60, Int(objH * 0.14))
    let markX = Int(objLeft + objW * 0.10)
    let markY = Int(objBottom - Double(markH) - objH * 0.10)
    let markingRect = PixelRect(x: markX, y: markY, width: markW, height: markH)

    let barW = max(110, Int(objW * 0.24))
    let barH = max(36, Int(objH * 0.08))
    let barX = Int(objRight - Double(barW) - objW * 0.10)
    let barY = Int(objTop + objH * 0.11)
    let barcodeRect = PixelRect(x: barX, y: barY, width: barW, height: barH)

    return SceneGeometry(
        width: width,
        height: height,
        objLeft: objLeft,
        objTop: objTop,
        objRight: objRight,
        objBottom: objBottom,
        cornerRadius: cornerRadius,
        bevelWidth: bevelWidth,
        shadowRect: shadowRect,
        highlightRect: highlightRect,
        markingRect: markingRect,
        barcodeRect: barcodeRect,
        surfaceAngle: 0.0,
        ridgePeriod: ridgePeriod
    )
}

private func generateSample(
    spec: SampleSpec,
    split: DatasetSplit,
    outputRoot: URL
) throws -> SampleManifestJSON {
    try autoreleasepool {
        var rng = SplitMix64(seed: spec.seed)
        let surface = makeSurfaceParams(kind: spec.surface, rng: &rng, seed: spec.seed)
        let geometry = makeSceneGeometry(
            width: spec.width,
            height: spec.height,
            rng: &rng,
            ridgePeriod: surface.ridgePeriod
        )

        let serialNumber = "SN-2026-X\(spec.index + 1)"
        let modelString = "DUSTGONE DG-\(spec.surface.rawValue.prefix(3).uppercased())"
        let markingsMask = renderMarkingsMask(
            geometry: geometry,
            serialString: serialNumber,
            modelString: modelString
        )

        let cgColorSpace = spec.colorSpace.createCGColorSpace()
        let cleanPixels = synthesizeCleanPixels(
            geometry: geometry,
            surface: surface,
            colorSpace: spec.colorSpace,
            markingsMask: markingsMask
        )

        let sampleDir = outputRoot.appendingPathComponent(spec.sampleId, isDirectory: true)
        try FileManager.default.createDirectory(at: sampleDir, withIntermediateDirectories: true)

        let cleanURL = sampleDir.appendingPathComponent("clean_gt.tiff")
        try writeTIFF16RGB(
            pixels: cleanPixels,
            width: spec.width,
            height: spec.height,
            colorSpace: cgColorSpace,
            to: cleanURL
        )

        let (dirtyPixels, gtMask, defectMetadata) = injectDefects(
            cleanPixels: cleanPixels,
            geometry: geometry,
            surfaceKind: spec.surface,
            rng: &rng,
            defectCount: spec.defectCount
        )

        let dirtyURL = sampleDir.appendingPathComponent("dirty_input.tiff")
        try writeTIFF16RGB(
            pixels: dirtyPixels,
            width: spec.width,
            height: spec.height,
            colorSpace: cgColorSpace,
            to: dirtyURL
        )

        let maskURL = sampleDir.appendingPathComponent("gt_mask.png")
        try writePNG8Gray(
            mask: gtMask,
            width: spec.width,
            height: spec.height,
            to: maskURL
        )

        let totalArea = defectMetadata.reduce(0) { $0 + $1.area }
        let manifest = SampleManifestJSON(
            sampleId: spec.sampleId,
            split: split.rawValue,
            seed: spec.seed,
            width: spec.width,
            height: spec.height,
            bitDepth: 16,
            colorSpace: spec.colorSpace,
            surface: spec.surface,
            cleanGTPath: "clean_gt.tiff",
            dirtyInputPath: "dirty_input.tiff",
            gtMaskPath: "gt_mask.png",
            shadowLuminanceRange: [0.01, 0.05],
            highlightLuminanceRange: [0.92, 0.995],
            defectCount: defectMetadata.count,
            totalDefectArea: totalArea,
            defects: defectMetadata
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try encoder.encode(manifest)
        try manifestData.write(to: sampleDir.appendingPathComponent("manifest.json"), options: .atomic)

        return manifest
    }
}

// MARK: - CLI Entry Point

private struct CLIOptions {
    var split: DatasetSplit?
    var perfResolutions: Bool = false
    var outDir: String?
    var width: Int = 1280
    var height: Int = 960
    var showHelp: Bool = false
}

private func parseCLI(arguments: [String]) throws -> CLIOptions {
    var opts = CLIOptions()
    var i = 1
    while i < arguments.count {
        let arg = arguments[i]
        switch arg {
        case "--split":
            guard i + 1 < arguments.count, let s = DatasetSplit(rawValue: arguments[i + 1]) else {
                throw TestGenError.invalidArguments("--split requires calibration or evaluation")
            }
            opts.split = s
            i += 2
        case "--perf-resolutions":
            opts.perfResolutions = true
            i += 1
        case "--out":
            guard i + 1 < arguments.count else {
                throw TestGenError.invalidArguments("--out requires a directory path")
            }
            opts.outDir = arguments[i + 1]
            i += 2
        case "--width":
            guard i + 1 < arguments.count, let v = Int(arguments[i + 1]), v >= 256 else {
                throw TestGenError.invalidArguments("--width requires integer >= 256")
            }
            opts.width = v
            i += 2
        case "--height":
            guard i + 1 < arguments.count, let v = Int(arguments[i + 1]), v >= 256 else {
                throw TestGenError.invalidArguments("--height requires integer >= 256")
            }
            opts.height = v
            i += 2
        case "-h", "--help":
            opts.showHelp = true
            i += 1
        default:
            throw TestGenError.invalidArguments("Unknown option: \(arg)")
        }
    }
    return opts
}

private func printHelp() {
    print("""
    dustgone-testgen — Deterministic 16-bit synthetic dataset generator

    USAGE:
      dustgone-testgen --split <calibration|evaluation> [--out <dir>] [--width <px>] [--height <px>]
      dustgone-testgen --perf-resolutions [--out <dir>]

    OPTIONS:
      --split calibration      Generate 12 calibration pairs (seed 1001)
      --split evaluation       Generate 18 held-out evaluation pairs (seed 2026)
      --perf-resolutions       Generate 12MP, 24MP, 45MP, and 60MP 16-bit TIFF benchmark frames
      --out <dir>              Output directory (default: testdata/generated/<split|perf>)
      --width <px>             Image width for split mode (default: 1280)
      --height <px>            Image height for split mode (default: 960)
      -h, --help               Show this help text
    """)
}

@main
struct SyntheticDatasetGenerator {
    static func main() throws {
        let opts = try parseCLI(arguments: CommandLine.arguments)
        if opts.showHelp || (opts.split == nil && !opts.perfResolutions) {
            printHelp()
            return
        }

        if let split = opts.split {
            guard split == .calibration || split == .evaluation else {
                throw TestGenError.invalidArguments("--split must be calibration or evaluation")
            }
            let rootSeed: UInt64 = (split == .calibration) ? 1001 : 2026
            let count = (split == .calibration) ? 12 : 18
            let outPath = opts.outDir ?? "testdata/generated/\(split.rawValue)"
            let outURL = URL(fileURLWithPath: outPath, isDirectory: true)
            try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)

            var rng = SplitMix64(seed: rootSeed)
            let surfaces = ProductSurfaceKind.allCases
            let colorSpaces = TargetColorSpaceKind.allCases
            var manifests: [SampleManifestJSON] = []

            for i in 0..<count {
                let surface = surfaces[i % surfaces.count]
                let cs = colorSpaces[i % colorSpaces.count]
                let sampleSeed = rng.next()
                let defectCount = rng.nextInt(in: 12...18)
                let sampleId = String(
                    format: "%@_%02d_%@_%@",
                    split == .calibration ? "cal" : "eval",
                    i + 1,
                    surface.rawValue,
                    cs.rawValue
                )
                let spec = SampleSpec(
                    index: i,
                    sampleId: sampleId,
                    width: opts.width,
                    height: opts.height,
                    surface: surface,
                    colorSpace: cs,
                    seed: sampleSeed,
                    defectCount: defectCount
                )
                let manifest = try generateSample(spec: spec, split: split, outputRoot: outURL)
                manifests.append(manifest)
                print("[\(split.rawValue)] \(i + 1)/\(count) \(sampleId) -> \(manifest.defectCount) defects, area=\(manifest.totalDefectArea)px")
            }

            let index = DatasetIndexJSON(
                split: split.rawValue,
                rootSeed: rootSeed,
                sampleCount: manifests.count,
                samples: manifests
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let indexData = try encoder.encode(index)
            try indexData.write(to: outURL.appendingPathComponent("dataset_manifest.json"), options: .atomic)
            print("Completed \(split.rawValue) split: \(manifests.count) paired samples in \(outURL.path)")
        }

        if opts.perfResolutions {
            let perfRootSeed: UInt64 = 9001
            var rng = SplitMix64(seed: perfRootSeed)
            let outPath = opts.outDir ?? "testdata/generated/perf"
            let outURL = URL(fileURLWithPath: outPath, isDirectory: true)
            try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)

            let tiers: [(label: String, width: Int, height: Int, surface: ProductSurfaceKind, cs: TargetColorSpaceKind)] = [
                ("12MP", 4242, 2828, .brushedMetal, .sRGB),
                ("24MP", 6000, 4000, .fdmPrint, .displayP3),
                ("45MP", 8256, 5504, .anodizedMetal, .adobeRGB1998),
                ("60MP", 9504, 6336, .mattePlastic, .proPhotoRGB),
            ]

            var manifests: [SampleManifestJSON] = []
            for (i, tier) in tiers.enumerated() {
                let sampleId = "perf_\(tier.label)_\(tier.width)x\(tier.height)"
                let spec = SampleSpec(
                    index: i,
                    sampleId: sampleId,
                    width: tier.width,
                    height: tier.height,
                    surface: tier.surface,
                    colorSpace: tier.cs,
                    seed: rng.next(),
                    defectCount: 16
                )
                let manifest = try generateSample(spec: spec, split: .perf, outputRoot: outURL)
                manifests.append(manifest)
                print("[perf] \(tier.label) (\(tier.width)x\(tier.height)) -> \(manifest.defectCount) defects in \(outURL.appendingPathComponent(sampleId).path)")
            }

            let index = DatasetIndexJSON(
                split: DatasetSplit.perf.rawValue,
                rootSeed: perfRootSeed,
                sampleCount: manifests.count,
                samples: manifests
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let indexData = try encoder.encode(index)
            try indexData.write(to: outURL.appendingPathComponent("dataset_manifest.json"), options: .atomic)
            print("Completed perf resolutions: \(manifests.count) frames in \(outURL.path)")
        }
    }
}
