import Foundation
import UniformTypeIdentifiers

// MARK: - Processing & Material Configuration

public enum ProcessingMode: String, Codable, CaseIterable, Sendable {
    case automatic
    case semiAutomatic
    case manual
}

public enum DetectorBackend: String, Codable, CaseIterable, Sendable {
    case classicalPhysics
    case denseANE
    case hybrid

    public var displayName: String {
        switch self {
        case .classicalPhysics: return "Classical Physics (16-bit)"
        case .denseANE: return "Dense ANE Segmentation"
        case .hybrid: return "Hybrid (Physics + ANE)"
        }
    }
}

public enum MaterialProfile: String, Codable, CaseIterable, Sendable {
    case autoMaterial
    case mattePlastic
    case glossyPlastic
    case metal
    case brushedMetal
    case fdmPrint
    case fdmDark
    case fdmLight
    case glassDisplay
    case complexTexture
    case custom

    public var displayName: String {
        switch self {
        case .autoMaterial: return "Auto (Recommended)"
        case .mattePlastic: return "Matte Plastic"
        case .glossyPlastic: return "Glossy Plastic"
        case .metal: return "Anodized / Smooth Metal"
        case .brushedMetal: return "Brushed Metal"
        case .fdmPrint: return "FDM 3D Print"
        case .fdmDark: return "FDM 3D Print (Dark)"
        case .fdmLight: return "FDM 3D Print (Light)"
        case .glassDisplay: return "Glass / LCD Display"
        case .complexTexture: return "Complex Texture"
        case .custom: return "Custom"
        }
    }

    public var defaultSettings: RetouchSettings {
        Self.defaultSettings(for: self)
    }

    public static func defaultSettings(for profile: MaterialProfile) -> RetouchSettings {
        switch profile {
        case .autoMaterial:
            return RetouchSettings(
                sensitivity: 0.56,
                minDefectArea: 2,
                maxDefectArea: 45_000,
                minContrastSigma: 3.6,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.72,
                specularHighlightProtection: 0.76,
                edgeProtectionStrength: 0.80,
                hairSensitivity: 0.72,
                smudgeSensitivity: 0.52,
                preferredAlgorithm: .adaptive,
                featherRadius: 1.75,
                roiPadding: 18,
                confidenceAutoThreshold: 0.75,
                autoIsolateSubject: false,
                autoDetectMaterialZones: false,
                textProtectionStrength: 0.85,
                defocusDustSensitivity: 0.58,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                smartAutoForeground: true,
                tangentFilterEnabled: true
            )
        case .mattePlastic:
            return RetouchSettings(
                sensitivity: 0.62,
                minDefectArea: 2,
                maxDefectArea: 40_000,
                minContrastSigma: 3.3,
                preservePeriodicRidges: false,
                ridgeSuppressionStrength: 0.0,
                specularHighlightProtection: 0.45,
                edgeProtectionStrength: 0.75,
                hairSensitivity: 0.70,
                smudgeSensitivity: 0.58,
                preferredAlgorithm: .adaptive,
                featherRadius: 1.75,
                roiPadding: 14,
                confidenceAutoThreshold: 0.72,
                defocusDustSensitivity: 0.60,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .glossyPlastic:
            return RetouchSettings(
                sensitivity: 0.58,
                minDefectArea: 2,
                maxDefectArea: 40_000,
                minContrastSigma: 3.6,
                preservePeriodicRidges: false,
                ridgeSuppressionStrength: 0.0,
                specularHighlightProtection: 0.86,
                edgeProtectionStrength: 0.80,
                hairSensitivity: 0.70,
                smudgeSensitivity: 0.72,
                preferredAlgorithm: .adaptive,
                featherRadius: 2.0,
                roiPadding: 16,
                confidenceAutoThreshold: 0.75,
                defocusDustSensitivity: 0.60,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .metal:
            return RetouchSettings(
                sensitivity: 0.60,
                minDefectArea: 2,
                maxDefectArea: 45_000,
                minContrastSigma: 3.5,
                preservePeriodicRidges: false,
                ridgeSuppressionStrength: 0.20,
                specularHighlightProtection: 0.82,
                edgeProtectionStrength: 0.82,
                hairSensitivity: 0.68,
                smudgeSensitivity: 0.65,
                preferredAlgorithm: .adaptive,
                featherRadius: 1.75,
                roiPadding: 16,
                confidenceAutoThreshold: 0.74,
                defocusDustSensitivity: 0.55,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .brushedMetal:
            return RetouchSettings(
                sensitivity: 0.54,
                minDefectArea: 2,
                maxDefectArea: 35_000,
                minContrastSigma: 3.9,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.82,
                specularHighlightProtection: 0.78,
                edgeProtectionStrength: 0.78,
                hairSensitivity: 0.66,
                smudgeSensitivity: 0.50,
                preferredAlgorithm: .directional,
                featherRadius: 1.5,
                roiPadding: 18,
                confidenceAutoThreshold: 0.77,
                defocusDustSensitivity: 0.48,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .fdmPrint:
            return RetouchSettings(
                sensitivity: 0.52,
                minDefectArea: 2,
                maxDefectArea: 35_000,
                minContrastSigma: 4.1,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.90,
                specularHighlightProtection: 0.72,
                edgeProtectionStrength: 0.80,
                hairSensitivity: 0.74,
                smudgeSensitivity: 0.42,
                preferredAlgorithm: .directional,
                featherRadius: 1.5,
                roiPadding: 20,
                confidenceAutoThreshold: 0.78,
                defocusDustSensitivity: 0.50,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .fdmDark:
            return RetouchSettings(
                sensitivity: 0.58,
                minDefectArea: 2,
                maxDefectArea: 40_000,
                minContrastSigma: 3.8,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.92,
                specularHighlightProtection: 0.70,
                edgeProtectionStrength: 0.82,
                hairSensitivity: 0.80,
                smudgeSensitivity: 0.42,
                preferredAlgorithm: .directional,
                featherRadius: 1.5,
                roiPadding: 20,
                confidenceAutoThreshold: 0.76,
                dustLightDetection: true,
                dustDarkDetection: false,
                textProtectionStrength: 0.85,
                inpaintRadius: 4.0,
                defocusDustSensitivity: 0.52,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .fdmLight:
            return RetouchSettings(
                sensitivity: 0.56,
                minDefectArea: 2,
                maxDefectArea: 40_000,
                minContrastSigma: 3.9,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.88,
                specularHighlightProtection: 0.76,
                edgeProtectionStrength: 0.82,
                hairSensitivity: 0.76,
                smudgeSensitivity: 0.45,
                preferredAlgorithm: .directional,
                featherRadius: 1.5,
                roiPadding: 20,
                confidenceAutoThreshold: 0.78,
                dustLightDetection: true,
                dustDarkDetection: true,
                textProtectionStrength: 0.85,
                inpaintRadius: 4.0,
                defocusDustSensitivity: 0.52,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .glassDisplay:
            return RetouchSettings(
                sensitivity: 0.58,
                minDefectArea: 2,
                maxDefectArea: 30_000,
                minContrastSigma: 3.7,
                preservePeriodicRidges: false,
                ridgeSuppressionStrength: 0.0,
                specularHighlightProtection: 0.90,
                edgeProtectionStrength: 0.85,
                hairSensitivity: 0.72,
                smudgeSensitivity: 0.68,
                preferredAlgorithm: .harmonic,
                featherRadius: 1.5,
                roiPadding: 14,
                confidenceAutoThreshold: 0.76,
                dustLightDetection: true,
                dustDarkDetection: false,
                textProtectionStrength: 0.95,
                inpaintRadius: 3.5,
                defocusDustSensitivity: 0.58,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .complexTexture:
            return RetouchSettings(
                sensitivity: 0.48,
                minDefectArea: 3,
                maxDefectArea: 30_000,
                minContrastSigma: 4.3,
                preservePeriodicRidges: true,
                ridgeSuppressionStrength: 0.72,
                specularHighlightProtection: 0.65,
                edgeProtectionStrength: 0.85,
                hairSensitivity: 0.64,
                smudgeSensitivity: 0.40,
                preferredAlgorithm: .patchTexture,
                featherRadius: 1.75,
                roiPadding: 22,
                confidenceAutoThreshold: 0.81,
                defocusDustSensitivity: 0.48,
                enableHairTipTracking: true,
                autoIsolateOnOpen: false,
                tangentFilterEnabled: true
            )
        case .custom:
            return MaterialProfile.mattePlastic.defaultSettings
        }
    }
}

public struct RetouchSettings: Codable, Equatable, Sendable {
    public var sensitivity: Float
    public var minDefectArea: Int
    public var maxDefectArea: Int
    public var minContrastSigma: Float
    public var preservePeriodicRidges: Bool
    public var ridgeSuppressionStrength: Float
    public var specularHighlightProtection: Float
    public var edgeProtectionStrength: Float
    public var hairSensitivity: Float
    public var smudgeSensitivity: Float
    public var preferredAlgorithm: RestorationAlgorithm
    public var featherRadius: Float
    public var roiPadding: Int
    public var confidenceAutoThreshold: Float
    public var useANECascade: Bool
    public var haloRefinementStrength: Float
    public var linearLightRestoration: Bool
    public var detectorBackend: DetectorBackend
    public var useZoneMasking: Bool
    public var autoIsolateSubject: Bool
    public var autoDetectMaterialZones: Bool
    public var dustLightDetection: Bool
    public var dustDarkDetection: Bool
    public var textProtectionStrength: Float
    public var inpaintRadius: Float
    public var defocusDustSensitivity: Float
    public var enableHairTipTracking: Bool
    public var autoIsolateOnOpen: Bool
    public var smartAutoForeground: Bool
    public var tangentFilterEnabled: Bool
    public var sessionCalibration: SessionCalibrationWeights?

    public init(
        sensitivity: Float = 0.60,
        minDefectArea: Int = 3,
        maxDefectArea: Int = 40_000,
        minContrastSigma: Float = 3.5,
        preservePeriodicRidges: Bool = false,
        ridgeSuppressionStrength: Float = 0.0,
        specularHighlightProtection: Float = 0.60,
        edgeProtectionStrength: Float = 0.75,
        hairSensitivity: Float = 0.65,
        smudgeSensitivity: Float = 0.55,
        preferredAlgorithm: RestorationAlgorithm = .adaptive,
        featherRadius: Float = 1.75,
        roiPadding: Int = 16,
        confidenceAutoThreshold: Float = 0.75,
        useANECascade: Bool = true,
        haloRefinementStrength: Float = 0.75,
        linearLightRestoration: Bool = true,
        detectorBackend: DetectorBackend = .hybrid,
        useZoneMasking: Bool = true,
        autoIsolateSubject: Bool = false,
        autoDetectMaterialZones: Bool = false,
        dustLightDetection: Bool = true,
        dustDarkDetection: Bool = true,
        textProtectionStrength: Float = 0.75,
        inpaintRadius: Float = 4.0,
        defocusDustSensitivity: Float = 0.55,
        enableHairTipTracking: Bool = true,
        autoIsolateOnOpen: Bool = false,
        smartAutoForeground: Bool = false,
        tangentFilterEnabled: Bool = true,
        sessionCalibration: SessionCalibrationWeights? = nil
    ) {
        self.sensitivity = sensitivity
        self.minDefectArea = minDefectArea
        self.maxDefectArea = maxDefectArea
        self.minContrastSigma = minContrastSigma
        self.preservePeriodicRidges = preservePeriodicRidges
        self.ridgeSuppressionStrength = ridgeSuppressionStrength
        self.specularHighlightProtection = specularHighlightProtection
        self.edgeProtectionStrength = edgeProtectionStrength
        self.hairSensitivity = hairSensitivity
        self.smudgeSensitivity = smudgeSensitivity
        self.preferredAlgorithm = preferredAlgorithm
        self.featherRadius = featherRadius
        self.roiPadding = roiPadding
        self.confidenceAutoThreshold = confidenceAutoThreshold
        self.useANECascade = useANECascade
        self.haloRefinementStrength = haloRefinementStrength
        self.linearLightRestoration = linearLightRestoration
        self.detectorBackend = detectorBackend
        self.useZoneMasking = useZoneMasking
        self.autoIsolateSubject = autoIsolateSubject
        self.autoDetectMaterialZones = autoDetectMaterialZones
        self.dustLightDetection = dustLightDetection
        self.dustDarkDetection = dustDarkDetection
        self.textProtectionStrength = textProtectionStrength
        self.inpaintRadius = inpaintRadius
        self.defocusDustSensitivity = defocusDustSensitivity
        self.enableHairTipTracking = enableHairTipTracking
        self.autoIsolateOnOpen = autoIsolateOnOpen
        self.smartAutoForeground = smartAutoForeground
        self.tangentFilterEnabled = tangentFilterEnabled
        self.sessionCalibration = sessionCalibration
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.sensitivity = try c.decode(Float.self, forKey: .sensitivity)
        self.minDefectArea = try c.decode(Int.self, forKey: .minDefectArea)
        self.maxDefectArea = try c.decode(Int.self, forKey: .maxDefectArea)
        self.minContrastSigma = try c.decode(Float.self, forKey: .minContrastSigma)
        self.preservePeriodicRidges = try c.decode(Bool.self, forKey: .preservePeriodicRidges)
        self.ridgeSuppressionStrength = try c.decode(Float.self, forKey: .ridgeSuppressionStrength)
        self.specularHighlightProtection = try c.decode(Float.self, forKey: .specularHighlightProtection)
        self.edgeProtectionStrength = try c.decode(Float.self, forKey: .edgeProtectionStrength)
        self.hairSensitivity = try c.decode(Float.self, forKey: .hairSensitivity)
        self.smudgeSensitivity = try c.decode(Float.self, forKey: .smudgeSensitivity)
        self.preferredAlgorithm = try c.decode(RestorationAlgorithm.self, forKey: .preferredAlgorithm)
        self.featherRadius = try c.decode(Float.self, forKey: .featherRadius)
        self.roiPadding = try c.decode(Int.self, forKey: .roiPadding)
        self.confidenceAutoThreshold = try c.decode(Float.self, forKey: .confidenceAutoThreshold)
        self.useANECascade = try c.decodeIfPresent(Bool.self, forKey: .useANECascade) ?? true
        self.haloRefinementStrength = try c.decodeIfPresent(Float.self, forKey: .haloRefinementStrength) ?? 0.75
        self.linearLightRestoration = try c.decodeIfPresent(Bool.self, forKey: .linearLightRestoration) ?? true
        self.detectorBackend = try c.decodeIfPresent(DetectorBackend.self, forKey: .detectorBackend) ?? .hybrid
        self.useZoneMasking = try c.decodeIfPresent(Bool.self, forKey: .useZoneMasking) ?? true
        self.autoIsolateSubject = try c.decodeIfPresent(Bool.self, forKey: .autoIsolateSubject) ?? false
        self.autoDetectMaterialZones = try c.decodeIfPresent(Bool.self, forKey: .autoDetectMaterialZones) ?? false
        self.dustLightDetection = try c.decodeIfPresent(Bool.self, forKey: .dustLightDetection) ?? true
        self.dustDarkDetection = try c.decodeIfPresent(Bool.self, forKey: .dustDarkDetection) ?? true
        self.textProtectionStrength = try c.decodeIfPresent(Float.self, forKey: .textProtectionStrength) ?? 0.75
        self.inpaintRadius = try c.decodeIfPresent(Float.self, forKey: .inpaintRadius) ?? 4.0
        self.defocusDustSensitivity = try c.decodeIfPresent(Float.self, forKey: .defocusDustSensitivity) ?? 0.55
        self.enableHairTipTracking = try c.decodeIfPresent(Bool.self, forKey: .enableHairTipTracking) ?? true
        self.autoIsolateOnOpen = try c.decodeIfPresent(Bool.self, forKey: .autoIsolateOnOpen) ?? false
        self.smartAutoForeground = try c.decodeIfPresent(Bool.self, forKey: .smartAutoForeground) ?? false
        self.tangentFilterEnabled = try c.decodeIfPresent(Bool.self, forKey: .tangentFilterEnabled) ?? true
        self.sessionCalibration = try c.decodeIfPresent(SessionCalibrationWeights.self, forKey: .sessionCalibration)
    }
}

// MARK: - Defect & Restoration Enums

public enum SemanticCandidateClass: String, Codable, CaseIterable, Sendable {
    case brightDust
    case darkDust
    case hairOrLint
    case smudge
    case cleanSurfaceTexture
    case structuralEdgeOrBevel
    case textLogoOrBarcode
    case specularGlare
    case unknown
}

public enum DefectType: String, Codable, CaseIterable, Sendable {
    case brightDust
    case darkDust
    case hairOrLint
    case smudge
}

public enum ConfidenceTier: String, Codable, CaseIterable, Sendable {
    case confirmed
    case uncertain
}

public enum RestorationAlgorithm: String, Codable, CaseIterable, Sendable {
    case adaptive
    case harmonic
    case directional
    case frequencySelective
    case telea
    case navierStokes
    case patchTexture
    case lamaCoreML
}

// MARK: - Geometry & Masks

public struct PixelSize: Codable, Hashable, Sendable {
    public var width: Int
    public var height: Int

    public static let zero = PixelSize(width: 0, height: 0)

    public init(width: Int, height: Int) {
        self.width = max(0, width)
        self.height = max(0, height)
    }

    public var isEmpty: Bool { width <= 0 || height <= 0 }
    public var area: Int { width * height }
}

public struct PixelRect: Codable, Hashable, Sendable {
    public var x: Int
    public var y: Int
    public var width: Int
    public var height: Int

    public static let zero = PixelRect(x: 0, y: 0, width: 0, height: 0)

    public init(x: Int, y: Int, width: Int, height: Int) {
        self.x = x
        self.y = y
        self.width = max(0, width)
        self.height = max(0, height)
    }

    public var maxX: Int { x + width }
    public var maxY: Int { y + height }
    public var isEmpty: Bool { width <= 0 || height <= 0 }
    public var area: Int { width * height }

    public func contains(x px: Int, y py: Int) -> Bool {
        px >= x && px < maxX && py >= y && py < maxY
    }

    public func clamped(toWidth maxWidth: Int, height maxHeight: Int) -> PixelRect {
        guard maxWidth > 0, maxHeight > 0 else { return .zero }
        let x0 = max(0, min(x, maxWidth))
        let y0 = max(0, min(y, maxHeight))
        let x1 = max(x0, min(maxX, maxWidth))
        let y1 = max(y0, min(maxY, maxHeight))
        return PixelRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }

    public func expanded(by padding: Int, clampedToWidth maxWidth: Int, height maxHeight: Int) -> PixelRect {
        PixelRect(
            x: x - padding,
            y: y - padding,
            width: width + padding * 2,
            height: height + padding * 2
        ).clamped(toWidth: maxWidth, height: maxHeight)
    }

    public func intersection(_ other: PixelRect) -> PixelRect {
        let x0 = max(x, other.x)
        let y0 = max(y, other.y)
        let x1 = min(maxX, other.maxX)
        let y1 = min(maxY, other.maxY)
        if x1 <= x0 || y1 <= y0 { return .zero }
        return PixelRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }

    public func union(_ other: PixelRect) -> PixelRect {
        if isEmpty { return other }
        if other.isEmpty { return self }
        let x0 = min(x, other.x)
        let y0 = min(y, other.y)
        let x1 = max(maxX, other.maxX)
        let y1 = max(maxY, other.maxY)
        return PixelRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }
}

public struct BitMask: Codable, Equatable, Sendable {
    public let width: Int
    public let height: Int
    public private(set) var words: [UInt64]

    public init(width: Int, height: Int) {
        let w = max(0, width)
        let h = max(0, height)
        self.width = w
        self.height = h
        let totalBits = w * h
        let wordCount = (totalBits + 63) >> 6
        self.words = [UInt64](repeating: 0, count: wordCount)
    }

    public init(width: Int, height: Int, uint8Mask: [UInt8], threshold: UInt8 = 128) {
        self.init(width: width, height: height)
        let count = min(width * height, uint8Mask.count)
        for idx in 0..<count where uint8Mask[idx] >= threshold {
            let wordIndex = idx >> 6
            let bitIndex = idx & 63
            words[wordIndex] |= (1 &<< bitIndex)
        }
    }

    public subscript(x: Int, y: Int) -> Bool {
        get {
            guard x >= 0, x < width, y >= 0, y < height else { return false }
            let idx = y * width + x
            return (words[idx >> 6] & (1 &<< (idx & 63))) != 0
        }
        set {
            set(x, y, newValue)
        }
    }

    public mutating func set(_ x: Int, _ y: Int, _ value: Bool = true) {
        guard x >= 0, x < width, y >= 0, y < height else { return }
        let idx = y * width + x
        let wordIndex = idx >> 6
        let mask: UInt64 = 1 &<< (idx & 63)
        if value {
            words[wordIndex] |= mask
        } else {
            words[wordIndex] &= ~mask
        }
    }

    public var setPixelCount: Int {
        words.reduce(0) { $0 + $1.nonzeroBitCount }
    }

    public var isEmpty: Bool {
        words.allSatisfy { $0 == 0 }
    }

    public mutating func clearAll() {
        for i in words.indices {
            words[i] = 0
        }
    }

    public func boundingRect() -> PixelRect? {
        guard width > 0, height > 0 else { return nil }
        var minX = width
        var minY = height
        var maxX = -1
        var maxY = -1

        for y in 0..<height {
            let rowBase = y * width
            for x in 0..<width {
                let idx = rowBase + x
                if (words[idx >> 6] & (1 &<< (idx & 63))) != 0 {
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }
                }
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        return PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    public mutating func union(_ other: BitMask, offsetX: Int = 0, offsetY: Int = 0) {
        guard other.width > 0, other.height > 0 else { return }
        if offsetX == 0, offsetY == 0, other.width == width, other.height == height {
            for i in words.indices {
                words[i] |= other.words[i]
            }
            return
        }
        for oy in 0..<other.height {
            let ty = oy + offsetY
            guard ty >= 0, ty < height else { continue }
            for ox in 0..<other.width where other[ox, oy] {
                let tx = ox + offsetX
                if tx >= 0, tx < width {
                    set(tx, ty, true)
                }
            }
        }
    }

    public func toUInt8Mask(foregroundValue: UInt8 = 255) -> [UInt8] {
        var result = [UInt8](repeating: 0, count: width * height)
        for y in 0..<height {
            let rowBase = y * width
            for x in 0..<width {
                let idx = rowBase + x
                if (words[idx >> 6] & (1 &<< (idx & 63))) != 0 {
                    result[idx] = foregroundValue
                }
            }
        }
        return result
    }
}

public struct PlanarFloatROI: Equatable, Sendable {
    public var rect: PixelRect
    public var red: [Float]
    public var green: [Float]
    public var blue: [Float]

    public init(rect: PixelRect, red: [Float], green: [Float], blue: [Float]) {
        precondition(red.count == rect.area && green.count == rect.area && blue.count == rect.area,
                     "PlanarFloatROI channel counts must equal rect.area")
        self.rect = rect
        self.red = red
        self.green = green
        self.blue = blue
    }

    public init(rect: PixelRect, fill: Float = 0) {
        self.rect = rect
        let count = rect.area
        self.red = [Float](repeating: fill, count: count)
        self.green = [Float](repeating: fill, count: count)
        self.blue = [Float](repeating: fill, count: count)
    }

    public func localPixel(lx: Int, ly: Int) -> (r: Float, g: Float, b: Float) {
        let idx = ly * rect.width + lx
        return (red[idx], green[idx], blue[idx])
    }

    public mutating func setLocalPixel(lx: Int, ly: Int, r: Float, g: Float, b: Float) {
        let idx = ly * rect.width + lx
        red[idx] = r
        green[idx] = g
        blue[idx] = b
    }
}

public struct DefectCandidate: Codable, Identifiable, Equatable, Sendable {
    public let id: UUID
    public var type: DefectType
    public var confidence: Float
    public var tier: ConfidenceTier
    public var bounds: PixelRect
    public var area: Int
    public var aspectRatio: Float
    public var meanContrastSigma: Float
    public var recommendedAlgorithm: RestorationAlgorithm
    public var isEnabled: Bool
    public var localMask: BitMask
    public var semanticClass: SemanticCandidateClass
    public var classifierScore: Float?
    public var chromaContrast: Float
    public var isHaloRefined: Bool

    public init(
        id: UUID = UUID(),
        type: DefectType,
        confidence: Float,
        tier: ConfidenceTier,
        bounds: PixelRect,
        area: Int,
        aspectRatio: Float,
        meanContrastSigma: Float,
        recommendedAlgorithm: RestorationAlgorithm,
        isEnabled: Bool = true,
        localMask: BitMask,
        semanticClass: SemanticCandidateClass = .unknown,
        classifierScore: Float? = nil,
        chromaContrast: Float = 0,
        isHaloRefined: Bool = false
    ) {
        self.id = id
        self.type = type
        self.confidence = confidence
        self.tier = tier
        self.bounds = bounds
        self.area = area
        self.aspectRatio = aspectRatio
        self.meanContrastSigma = meanContrastSigma
        self.recommendedAlgorithm = recommendedAlgorithm
        self.isEnabled = isEnabled
        self.localMask = localMask
        self.semanticClass = semanticClass
        self.classifierScore = classifierScore
        self.chromaContrast = chromaContrast
        self.isHaloRefined = isHaloRefined
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(UUID.self, forKey: .id)
        self.type = try c.decode(DefectType.self, forKey: .type)
        self.confidence = try c.decode(Float.self, forKey: .confidence)
        self.tier = try c.decode(ConfidenceTier.self, forKey: .tier)
        self.bounds = try c.decode(PixelRect.self, forKey: .bounds)
        self.area = try c.decode(Int.self, forKey: .area)
        self.aspectRatio = try c.decode(Float.self, forKey: .aspectRatio)
        self.meanContrastSigma = try c.decode(Float.self, forKey: .meanContrastSigma)
        self.recommendedAlgorithm = try c.decode(RestorationAlgorithm.self, forKey: .recommendedAlgorithm)
        self.isEnabled = try c.decode(Bool.self, forKey: .isEnabled)
        self.localMask = try c.decode(BitMask.self, forKey: .localMask)
        self.semanticClass = try c.decodeIfPresent(SemanticCandidateClass.self, forKey: .semanticClass) ?? .unknown
        self.classifierScore = try c.decodeIfPresent(Float.self, forKey: .classifierScore)
        self.chromaContrast = try c.decodeIfPresent(Float.self, forKey: .chromaContrast) ?? 0
        self.isHaloRefined = try c.decodeIfPresent(Bool.self, forKey: .isHaloRefined) ?? false
    }
}

// MARK: - Defocus Map Summary & Non-Destructive Edit Recipe State

/// Summary of local sharpness / out-of-focus blur estimation across a bounded ROI.
public struct DefocusMapResult: Sendable, Equatable {
    public let rect: PixelRect
    /// Per-pixel estimated optical blur sigma in `[0.5, 10.0]` (`0.5` sharp .. `10.0` soft bokeh).
    public let sigmaBlur: [Float]
    /// Binary mask (`1` where `sigmaBlur >= 1.8` & inside non-silhouette interior, `0` otherwise).
    public let isDefocusedMask: [UInt8]
    public let medianSigma: Float
    public let p90Sigma: Float
    public let defocusedFraction: Float

    public init(
        rect: PixelRect,
        sigmaBlur: [Float],
        isDefocusedMask: [UInt8],
        medianSigma: Float,
        p90Sigma: Float,
        defocusedFraction: Float
    ) {
        self.rect = rect
        self.sigmaBlur = sigmaBlur
        self.isDefocusedMask = isDefocusedMask
        self.medianSigma = medianSigma
        self.p90Sigma = p90Sigma
        self.defocusedFraction = defocusedFraction
    }

    @inline(__always)
    public func sigmaAt(globalX: Int, globalY: Int) -> Float {
        guard rect.contains(x: globalX, y: globalY), !sigmaBlur.isEmpty else {
            return medianSigma
        }
        let lx = globalX - rect.x
        let ly = globalY - rect.y
        let idx = ly * rect.width + lx
        return idx >= 0 && idx < sigmaBlur.count ? sigmaBlur[idx] : medianSigma
    }

    /// Returns the local median/peak defocus blur sigma inside `queryRect` for `HaloRefiner` scaling.
    public func localSigma(in queryRect: PixelRect) -> Float {
        let overlap = rect.intersection(queryRect)
        guard !overlap.isEmpty, !sigmaBlur.isEmpty else { return medianSigma }
        var sum: Float = 0
        var maxVal: Float = 0.5
        var n = 0
        for gy in overlap.y..<overlap.maxY {
            let row = (gy - rect.y) * rect.width
            for gx in overlap.x..<overlap.maxX {
                let s = sigmaBlur[row + (gx - rect.x)]
                sum += s
                if s > maxVal { maxVal = s }
                n += 1
            }
        }
        guard n > 0 else { return medianSigma }
        return 0.5 * (sum / Float(n)) + 0.5 * maxVal
    }
}

/// Spatial triage override for a detected candidate so per-image accept/reject edits
/// replay deterministically without storing full-resolution 16-bit buffers.
public struct CandidateSpatialOverride: Codable, Equatable, Sendable {
    public var candidateID: UUID?
    public var bounds: PixelRect
    public var type: DefectType
    public var isEnabled: Bool
    public var tier: ConfidenceTier?

    public init(
        candidateID: UUID? = nil,
        bounds: PixelRect,
        type: DefectType,
        isEnabled: Bool,
        tier: ConfidenceTier? = nil
    ) {
        self.candidateID = candidateID
        self.bounds = bounds
        self.type = type
        self.isEnabled = isEnabled
        self.tier = tier
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.candidateID = try c.decodeIfPresent(UUID.self, forKey: .candidateID)
        self.bounds = try c.decode(PixelRect.self, forKey: .bounds)
        self.type = try c.decode(DefectType.self, forKey: .type)
        self.isEnabled = try c.decode(Bool.self, forKey: .isEnabled)
        self.tier = try c.decodeIfPresent(ConfidenceTier.self, forKey: .tier)
    }
}

/// Compact replayable manual stroke/spot/hair-trace record stored inside `ImageEditState`.
public struct EditHistoryRecord: Codable, Equatable, Sendable {
    public enum ActionKind: String, Codable, CaseIterable, Sendable {
        case brush
        case eraser
        case spotHeal
        case smudgeSpot
        case hairTrace
    }

    public var kind: ActionKind
    public var xPoints: [Float]
    public var yPoints: [Float]
    public var radius: Float
    public var snapRadius: Float
    public var algorithm: RestorationAlgorithm?
    public var maskExpansion: Int?
    public var restorationIntensity: Float?
    public var allowML: Bool?

    public init(
        kind: ActionKind,
        xPoints: [Float],
        yPoints: [Float],
        radius: Float,
        snapRadius: Float = 6.0,
        algorithm: RestorationAlgorithm? = nil,
        maskExpansion: Int? = nil,
        restorationIntensity: Float? = nil,
        allowML: Bool? = nil
    ) {
        self.kind = kind
        self.xPoints = xPoints
        self.yPoints = yPoints
        self.radius = radius
        self.snapRadius = snapRadius
        self.algorithm = algorithm
        self.maskExpansion = maskExpansion
        self.restorationIntensity = restorationIntensity
        self.allowML = allowML
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.kind = try c.decode(ActionKind.self, forKey: .kind)
        self.xPoints = try c.decode([Float].self, forKey: .xPoints)
        self.yPoints = try c.decode([Float].self, forKey: .yPoints)
        self.radius = try c.decode(Float.self, forKey: .radius)
        self.snapRadius = try c.decodeIfPresent(Float.self, forKey: .snapRadius) ?? 6.0
        self.algorithm = try c.decodeIfPresent(RestorationAlgorithm.self, forKey: .algorithm)
        self.maskExpansion = try c.decodeIfPresent(Int.self, forKey: .maskExpansion)
        self.restorationIntensity = try c.decodeIfPresent(Float.self, forKey: .restorationIntensity)
        self.allowML = try c.decodeIfPresent(Bool.self, forKey: .allowML)
    }
}

/// Compact non-destructive per-image edit recipe so `RetouchSession` and `BatchQueueManager`
/// can save, restore, and replay exact edits without holding extra 16-bit buffers in RAM.
public struct ImageEditState: Codable, Equatable, Sendable {
    public static let currentSchemaVersion = 2

    public var schemaVersion: Int
    public var profile: MaterialProfile
    public var mode: ProcessingMode
    public var settings: RetouchSettings
    public var zones: [RetouchZone]
    public var candidateOverrides: [CandidateSpatialOverride]
    public var manualActions: [EditHistoryRecord]
    public var maskExpansion: Int
    public var restorationIntensity: Float
    public var allowML: Bool
    public var sampleDustSensitivityBoost: Float

    public init(
        schemaVersion: Int = ImageEditState.currentSchemaVersion,
        profile: MaterialProfile = .autoMaterial,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings = MaterialProfile.autoMaterial.defaultSettings,
        zones: [RetouchZone] = [],
        candidateOverrides: [CandidateSpatialOverride] = [],
        manualActions: [EditHistoryRecord] = [],
        maskExpansion: Int = 0,
        restorationIntensity: Float = 1.0,
        allowML: Bool = false,
        sampleDustSensitivityBoost: Float = 0.0
    ) {
        self.schemaVersion = schemaVersion
        self.profile = profile
        self.mode = mode
        self.settings = settings
        self.zones = zones
        self.candidateOverrides = candidateOverrides
        self.manualActions = manualActions
        self.maskExpansion = max(0, maskExpansion)
        self.restorationIntensity = min(max(restorationIntensity, 0.0), 1.0)
        self.allowML = allowML
        self.sampleDustSensitivityBoost = sampleDustSensitivityBoost
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.schemaVersion = try c.decodeIfPresent(Int.self, forKey: .schemaVersion) ?? 1
        self.profile = try c.decodeIfPresent(MaterialProfile.self, forKey: .profile) ?? .autoMaterial
        self.mode = try c.decodeIfPresent(ProcessingMode.self, forKey: .mode) ?? .automatic
        self.settings = try c.decodeIfPresent(RetouchSettings.self, forKey: .settings) ?? self.profile.defaultSettings
        self.zones = try c.decodeIfPresent([RetouchZone].self, forKey: .zones) ?? []
        self.candidateOverrides = try c.decodeIfPresent([CandidateSpatialOverride].self, forKey: .candidateOverrides) ?? []
        self.manualActions = try c.decodeIfPresent([EditHistoryRecord].self, forKey: .manualActions) ?? []
        self.maskExpansion = max(0, try c.decodeIfPresent(Int.self, forKey: .maskExpansion) ?? 0)
        self.restorationIntensity = min(max(try c.decodeIfPresent(Float.self, forKey: .restorationIntensity) ?? 1.0, 0.0), 1.0)
        self.allowML = try c.decodeIfPresent(Bool.self, forKey: .allowML) ?? false
        self.sampleDustSensitivityBoost = try c.decodeIfPresent(Float.self, forKey: .sampleDustSensitivityBoost) ?? 0.0
    }
}

// MARK: - Image Formats

public enum ImageFormat: Codable, Hashable, Sendable {
    case tiffUncompressed
    case tiffLZW
    case tiffPackBits
    case png
    case jpeg(quality: Float)

    public var utType: UTType {
        switch self {
        case .tiffUncompressed, .tiffLZW, .tiffPackBits:
            return .tiff
        case .png:
            return .png
        case .jpeg:
            return .jpeg
        }
    }

    public var fileExtension: String {
        switch self {
        case .tiffUncompressed, .tiffLZW, .tiffPackBits:
            return "tiff"
        case .png:
            return "png"
        case .jpeg:
            return "jpg"
        }
    }

    public var supports16Bit: Bool {
        switch self {
        case .tiffUncompressed, .tiffLZW, .tiffPackBits, .png:
            return true
        case .jpeg:
            return false
        }
    }

    public var supportsAlpha: Bool {
        switch self {
        case .tiffUncompressed, .tiffLZW, .tiffPackBits, .png:
            return true
        case .jpeg:
            return false
        }
    }
}
