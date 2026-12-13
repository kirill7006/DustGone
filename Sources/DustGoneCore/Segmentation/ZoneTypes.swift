import Foundation

// MARK: - Zone Classification & Masking Types

public enum ZoneKind: String, Codable, Sendable, CaseIterable {
    case subjectAuto
    case autoBrush
    case manualZone
    case materialFDM
    case materialPlastic
    case materialGlass
    case protect

    public var displayName: String {
        switch self {
        case .subjectAuto: return "Auto Subject"
        case .autoBrush: return "Auto Brush"
        case .manualZone: return "Manual Zone"
        case .materialFDM: return "FDM Surface"
        case .materialPlastic: return "Plastic Surface"
        case .materialGlass: return "Glass / Display"
        case .protect: return "Protect Mask"
        }
    }

    public var isProtect: Bool {
        self == .protect
    }
}

/// Compact, memory-bounded retouching or protection zone whose `mask` is stored
/// strictly in local `rect` coordinates (so 24-60 MP zones remain tiny in RAM).
public struct RetouchZone: Identifiable, Codable, Equatable, Sendable {
    public let id: UUID
    public var rect: PixelRect
    public var mask: BitMask
    public var kind: ZoneKind
    public var name: String
    public var materialOverride: MaterialProfile?
    public var enabled: Bool
    public var inverted: Bool
    public var featherPx: Float
    public var order: Int
    public var dominantAngleDeg: Float?
    public var confidence: Float

    public init(
        id: UUID = UUID(),
        rect: PixelRect,
        mask: BitMask,
        kind: ZoneKind,
        name: String,
        materialOverride: MaterialProfile? = nil,
        enabled: Bool = true,
        inverted: Bool = false,
        featherPx: Float = 2.0,
        order: Int = 0,
        dominantAngleDeg: Float? = nil,
        confidence: Float = 1.0
    ) {
        self.id = id
        self.rect = rect
        self.mask = mask
        self.kind = kind
        self.name = name
        self.materialOverride = materialOverride
        self.enabled = enabled
        self.inverted = inverted
        self.featherPx = max(0.0, featherPx)
        self.order = order
        self.dominantAngleDeg = dominantAngleDeg
        self.confidence = min(max(confidence, 0.0), 1.0)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(UUID.self, forKey: .id)
        self.rect = try c.decode(PixelRect.self, forKey: .rect)
        self.mask = try c.decode(BitMask.self, forKey: .mask)
        self.kind = try c.decode(ZoneKind.self, forKey: .kind)
        self.name = try c.decode(String.self, forKey: .name)
        self.materialOverride = try c.decodeIfPresent(MaterialProfile.self, forKey: .materialOverride)
        self.enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        self.inverted = try c.decodeIfPresent(Bool.self, forKey: .inverted) ?? false
        self.featherPx = try c.decodeIfPresent(Float.self, forKey: .featherPx) ?? 2.0
        self.order = try c.decodeIfPresent(Int.self, forKey: .order) ?? 0
        self.dominantAngleDeg = try c.decodeIfPresent(Float.self, forKey: .dominantAngleDeg)
        self.confidence = try c.decodeIfPresent(Float.self, forKey: .confidence) ?? 1.0
    }

    public var isInclusionZone: Bool { kind != .protect }
    public var isProtectZone: Bool { kind == .protect }

    /// Evaluates membership in global image coordinates, honoring `inverted`.
    @inline(__always)
    public func contains(x: Int, y: Int) -> Bool {
        let rawInside: Bool
        if rect.contains(x: x, y: y) {
            let lx = x - rect.x
            let ly = y - rect.y
            rawInside = mask[lx, ly]
        } else {
            rawInside = false
        }
        return inverted ? !rawInside : rawInside
    }

    /// Raw (non-inverted) local mask membership in global coordinates.
    @inline(__always)
    public func containsRaw(x: Int, y: Int) -> Bool {
        guard rect.contains(x: x, y: y) else { return false }
        return mask[x - rect.x, y - rect.y]
    }

    public func activePixelCount(imageSize: PixelSize) -> Int {
        guard !imageSize.isEmpty else { return 0 }
        let clamped = rect.clamped(toWidth: imageSize.width, height: imageSize.height)
        var rawCount = 0
        if !clamped.isEmpty {
            for gy in clamped.y..<clamped.maxY {
                let ly = gy - rect.y
                for gx in clamped.x..<clamped.maxX where mask[gx - rect.x, ly] {
                    rawCount += 1
                }
            }
        }
        return inverted ? max(0, imageSize.area - rawCount) : rawCount
    }

    /// Creates a tightly cropped `RetouchZone` from a full-image `BitMask`.
    public static func fromGlobalMask(
        _ fullMask: BitMask,
        kind: ZoneKind,
        name: String,
        materialOverride: MaterialProfile? = nil,
        enabled: Bool = true,
        inverted: Bool = false,
        featherPx: Float = 2.0,
        order: Int = 0,
        dominantAngleDeg: Float? = nil,
        confidence: Float = 1.0
    ) -> RetouchZone? {
        guard let tight = fullMask.boundingRect(), !tight.isEmpty else { return nil }
        var local = BitMask(width: tight.width, height: tight.height)
        for ly in 0..<tight.height {
            let gy = tight.y + ly
            for lx in 0..<tight.width where fullMask[tight.x + lx, gy] {
                local.set(lx, ly, true)
            }
        }
        return RetouchZone(
            rect: tight,
            mask: local,
            kind: kind,
            name: name,
            materialOverride: materialOverride,
            enabled: enabled,
            inverted: inverted,
            featherPx: featherPx,
            order: order,
            dominantAngleDeg: dominantAngleDeg,
            confidence: confidence
        )
    }

    /// Crops this zone tightly to its non-zero mask bounds to minimize RAM usage.
    public mutating func compactToMaskBounds() {
        guard let tightLocal = mask.boundingRect(), !tightLocal.isEmpty else {
            rect = .zero
            mask = BitMask(width: 0, height: 0)
            return
        }
        if tightLocal.x == 0 && tightLocal.y == 0 && tightLocal.width == mask.width && tightLocal.height == mask.height {
            return
        }
        var cropped = BitMask(width: tightLocal.width, height: tightLocal.height)
        for ly in 0..<tightLocal.height {
            for lx in 0..<tightLocal.width where mask[tightLocal.x + lx, tightLocal.y + ly] {
                cropped.set(lx, ly, true)
            }
        }
        rect = PixelRect(
            x: rect.x + tightLocal.x,
            y: rect.y + tightLocal.y,
            width: tightLocal.width,
            height: tightLocal.height
        )
        mask = cropped
    }

    /// Expands this zone into a full-image `BitMask` (use only for exports/small previews).
    public func toGlobalBitMask(imageSize: PixelSize) -> BitMask {
        var out = BitMask(width: imageSize.width, height: imageSize.height)
        guard !imageSize.isEmpty else { return out }
        if inverted {
            for y in 0..<imageSize.height {
                for x in 0..<imageSize.width where contains(x: x, y: y) {
                    out.set(x, y, true)
                }
            }
        } else {
            let clamped = rect.clamped(toWidth: imageSize.width, height: imageSize.height)
            for gy in clamped.y..<clamped.maxY {
                let ly = gy - rect.y
                for gx in clamped.x..<clamped.maxX where mask[gx - rect.x, ly] {
                    out.set(gx, gy, true)
                }
            }
        }
        return out
    }
}

// MARK: - Tile-Scoped Zone Mask Combiner

/// Evaluates compact `[RetouchZone]` masks strictly within a requested `tileRect`
/// so 24-60 MP processing never allocates full-resolution dense `[UInt8]` masks.
public enum ZoneMaskCombiner: Sendable {

    private static func activeInclusionConstraintZones(from zones: [RetouchZone]) -> [RetouchZone] {
        let primary = zones.filter {
            $0.enabled && ($0.kind == .subjectAuto || $0.kind == .autoBrush || $0.kind == .manualZone)
        }
        if !primary.isEmpty {
            // When any primary region zone (.subjectAuto, .autoBrush, .manualZone) is enabled,
            // .material* sub-zones never expand inclusion beyond the isolated primary region.
            return primary
        }
        return zones.filter {
            $0.enabled && ($0.kind == .materialFDM || $0.kind == .materialPlastic || $0.kind == .materialGlass)
        }
    }

    /// Builds a tile-local `UInt8` inclusion mask (`255` = included, `0` = excluded).
    /// When `useZoneMasking == false` or no enabled inclusion zones exist, all valid
    /// image pixels inside `tileRect` are `255`.
    public static func inclusionMask(
        for tileRect: PixelRect,
        imageSize: PixelSize,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> [UInt8] {
        let count = tileRect.area
        guard count > 0, !imageSize.isEmpty else { return [] }

        let inclusionZones = activeInclusionConstraintZones(from: zones)
        var out = [UInt8](repeating: 0, count: count)

        let validRect = tileRect.clamped(toWidth: imageSize.width, height: imageSize.height)
        guard !validRect.isEmpty else { return out }

        if !useZoneMasking || inclusionZones.isEmpty {
            for gy in validRect.y..<validRect.maxY {
                let ly = gy - tileRect.y
                let rowBase = ly * tileRect.width
                for gx in validRect.x..<validRect.maxX {
                    out[rowBase + (gx - tileRect.x)] = 255
                }
            }
            return out
        }

        // Fast path: if no inclusion zone is inverted, stamp each zone's intersecting rect directly.
        if !inclusionZones.contains(where: { $0.inverted }) {
            for zone in inclusionZones {
                let overlap = validRect.intersection(zone.rect)
                guard !overlap.isEmpty else { continue }
                for gy in overlap.y..<overlap.maxY {
                    let tileRow = (gy - tileRect.y) * tileRect.width
                    let zoneY = gy - zone.rect.y
                    for gx in overlap.x..<overlap.maxX {
                        if zone.mask[gx - zone.rect.x, zoneY] {
                            out[tileRow + (gx - tileRect.x)] = 255
                        }
                    }
                }
            }
            return out
        }

        // General path with inverted zones.
        for gy in validRect.y..<validRect.maxY {
            let tileRow = (gy - tileRect.y) * tileRect.width
            for gx in validRect.x..<validRect.maxX {
                for zone in inclusionZones where zone.contains(x: gx, y: gy) {
                    out[tileRow + (gx - tileRect.x)] = 255
                    break
                }
            }
        }
        return out
    }

    /// Builds a tile-local `UInt8` protect mask (`255` = protected / do-not-modify, `0` = unprotected).
    public static func protectMask(
        for tileRect: PixelRect,
        imageSize: PixelSize,
        zones: [RetouchZone]
    ) -> [UInt8] {
        let count = tileRect.area
        guard count > 0, !imageSize.isEmpty else { return [] }

        let protectZones = zones.filter { $0.enabled && $0.kind == .protect }
        var out = [UInt8](repeating: 0, count: count)
        guard !protectZones.isEmpty else { return out }

        let validRect = tileRect.clamped(toWidth: imageSize.width, height: imageSize.height)
        guard !validRect.isEmpty else { return out }

        if !protectZones.contains(where: { $0.inverted }) {
            for zone in protectZones {
                let overlap = validRect.intersection(zone.rect)
                guard !overlap.isEmpty else { continue }
                for gy in overlap.y..<overlap.maxY {
                    let tileRow = (gy - tileRect.y) * tileRect.width
                    let zoneY = gy - zone.rect.y
                    for gx in overlap.x..<overlap.maxX {
                        if zone.mask[gx - zone.rect.x, zoneY] {
                            out[tileRow + (gx - tileRect.x)] = 255
                        }
                    }
                }
            }
            return out
        }

        for gy in validRect.y..<validRect.maxY {
            let tileRow = (gy - tileRect.y) * tileRect.width
            for gx in validRect.x..<validRect.maxX {
                for zone in protectZones where zone.contains(x: gx, y: gy) {
                    out[tileRow + (gx - tileRect.x)] = 255
                    break
                }
            }
        }
        return out
    }

    /// Builds a tile-local `UInt8` mask (`255` = included AND not protected, `0` = excluded or protected).
    public static func effectiveMask(
        for tileRect: PixelRect,
        imageSize: PixelSize,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> [UInt8] {
        var inc = inclusionMask(for: tileRect, imageSize: imageSize, zones: zones, useZoneMasking: useZoneMasking)
        let prot = protectMask(for: tileRect, imageSize: imageSize, zones: zones)
        guard inc.count == prot.count else { return inc }
        for i in inc.indices where prot[i] != 0 {
            inc[i] = 0
        }
        return inc
    }

    /// Computes `[0, 1]` fraction of image pixels eligible for detection/retouching.
    public static func zoneCoverageFraction(
        imageSize: PixelSize,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> Float {
        guard !imageSize.isEmpty else { return 0 }
        let inclusionZones = activeInclusionConstraintZones(from: zones)
        let protectZones = zones.filter { $0.enabled && $0.kind == .protect }
        if (!useZoneMasking || inclusionZones.isEmpty) && protectZones.isEmpty {
            return 1.0
        }
        // Sample on a deterministic stride grid for O(1) instant coverage estimation on 60 MP images.
        let step = max(1, max(imageSize.width, imageSize.height) / 512)
        var allowed = 0
        var total = 0
        var y = 0
        while y < imageSize.height {
            var x = 0
            while x < imageSize.width {
                total += 1
                if isPixelAllowed(x: x, y: y, zones: zones, useZoneMasking: useZoneMasking) {
                    allowed += 1
                }
                x += step
            }
            y += step
        }
        guard total > 0 else { return 0 }
        return Float(allowed) / Float(total)
    }

    /// Returns whether global pixel `(x, y)` is inside active inclusion zones (if enabled)
    /// and outside all enabled `.protect` zones.
    @inline(__always)
    public static func isPixelAllowed(
        x: Int,
        y: Int,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> Bool {
        for zone in zones where zone.enabled && zone.kind == .protect {
            if zone.contains(x: x, y: y) {
                return false
            }
        }
        guard useZoneMasking else { return true }
        let inclusionZones = activeInclusionConstraintZones(from: zones)
        guard !inclusionZones.isEmpty else { return true }
        for zone in inclusionZones {
            if zone.contains(x: x, y: y) {
                return true
            }
        }
        return false
    }

    /// Resolves the highest-priority (`order`) enabled zone material override covering `(x, y)`.
    public static func dominantMaterialProfile(
        atX x: Int,
        y: Int,
        zones: [RetouchZone],
        defaultProfile: MaterialProfile
    ) -> MaterialProfile {
        let primary = zones.filter {
            $0.enabled && ($0.kind == .subjectAuto || $0.kind == .autoBrush || $0.kind == .manualZone)
        }
        if !primary.isEmpty && !primary.contains(where: { $0.contains(x: x, y: y) }) {
            return defaultProfile
        }
        var bestOrder = Int.min
        var bestProfile: MaterialProfile?
        for zone in zones where zone.enabled && zone.kind != .protect {
            guard let override = zone.materialOverride, zone.contains(x: x, y: y) else { continue }
            if zone.order >= bestOrder {
                bestOrder = zone.order
                bestProfile = override
            }
        }
        return bestProfile ?? defaultProfile
    }

    /// Returns the union bounding box of active inclusion zones, or the full image rect if none/disabled.
    public static func activeBoundingRect(
        imageSize: PixelSize,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> PixelRect {
        guard !imageSize.isEmpty else { return .zero }
        let fullRect = PixelRect(x: 0, y: 0, width: imageSize.width, height: imageSize.height)
        guard useZoneMasking else { return fullRect }
        let inclusionZones = activeInclusionConstraintZones(from: zones)
        guard !inclusionZones.isEmpty else { return fullRect }
        if inclusionZones.contains(where: { $0.inverted }) {
            return fullRect
        }
        let unionRect = inclusionZones.reduce(PixelRect.zero) { $0.union($1.rect) }
        return unionRect.clamped(toWidth: imageSize.width, height: imageSize.height)
    }
}

// MARK: - Detection Parameters & Diagnostics

public struct DetectParameters: Sendable {
    public var profile: MaterialProfile
    public var settings: RetouchSettings
    public var zones: [RetouchZone]
    public var includeProtectionMaps: Bool

    public init(
        profile: MaterialProfile = .mattePlastic,
        settings: RetouchSettings? = nil,
        zones: [RetouchZone] = [],
        includeProtectionMaps: Bool = false
    ) {
        self.profile = profile
        self.settings = settings ?? profile.defaultSettings
        self.zones = zones
        self.includeProtectionMaps = includeProtectionMaps
    }
}

public struct DetectionDiagnostics: Codable, Equatable, Sendable {
    public var requestedBackend: DetectorBackend
    public var effectiveBackend: DetectorBackend
    public var aneModelAvailable: Bool
    public var aneModelStatus: String
    public var zoneCoverageFraction: Float
    public var stageTimingsMs: [String: Double]
    public var rawProposalCount: Int
    public var keptCandidateCount: Int
    public var suppressedByZoneCount: Int
    public var suppressedByProtectCount: Int

    public init(
        requestedBackend: DetectorBackend,
        effectiveBackend: DetectorBackend,
        aneModelAvailable: Bool,
        aneModelStatus: String,
        zoneCoverageFraction: Float = 1.0,
        stageTimingsMs: [String: Double] = [:],
        rawProposalCount: Int = 0,
        keptCandidateCount: Int = 0,
        suppressedByZoneCount: Int = 0,
        suppressedByProtectCount: Int = 0
    ) {
        self.requestedBackend = requestedBackend
        self.effectiveBackend = effectiveBackend
        self.aneModelAvailable = aneModelAvailable
        self.aneModelStatus = aneModelStatus
        self.zoneCoverageFraction = zoneCoverageFraction
        self.stageTimingsMs = stageTimingsMs
        self.rawProposalCount = rawProposalCount
        self.keptCandidateCount = keptCandidateCount
        self.suppressedByZoneCount = suppressedByZoneCount
        self.suppressedByProtectCount = suppressedByProtectCount
    }
}
