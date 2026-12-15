import CoreGraphics
import Foundation

public struct RestorationOptions: Codable, Equatable, Sendable {
    public var allowML: Bool
    public var allowMicroInpaint: Bool
    public var algorithmOverride: RestorationAlgorithm?
    public var restorationIntensity: Float
    public var featherRadiusOverride: Float?
    public var roiPaddingOverride: Int?
    public var maskExpansion: Int

    /// Explicit A/B toggle alias for `allowMicroInpaint` (`MicroInpaintANE.mlmodelc` vs `PatchMatch v2`).
    public var useMicroInpaintANE: Bool {
        get { allowMicroInpaint }
        set { allowMicroInpaint = newValue }
    }

    public init(
        allowML: Bool = false,
        allowMicroInpaint: Bool = false,
        algorithmOverride: RestorationAlgorithm? = nil,
        restorationIntensity: Float = 1.0,
        featherRadiusOverride: Float? = nil,
        roiPaddingOverride: Int? = nil,
        maskExpansion: Int = 0
    ) {
        self.allowML = allowML
        self.allowMicroInpaint = allowMicroInpaint
        self.algorithmOverride = algorithmOverride
        self.restorationIntensity = min(max(restorationIntensity, 0.0), 1.0)
        self.featherRadiusOverride = featherRadiusOverride
        self.roiPaddingOverride = roiPaddingOverride
        self.maskExpansion = max(0, maskExpansion)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.allowML = try c.decodeIfPresent(Bool.self, forKey: .allowML) ?? false
        self.allowMicroInpaint = try c.decodeIfPresent(Bool.self, forKey: .allowMicroInpaint) ?? false
        self.algorithmOverride = try c.decodeIfPresent(RestorationAlgorithm.self, forKey: .algorithmOverride)
        self.restorationIntensity = min(max(try c.decodeIfPresent(Float.self, forKey: .restorationIntensity) ?? 1.0, 0.0), 1.0)
        self.featherRadiusOverride = try c.decodeIfPresent(Float.self, forKey: .featherRadiusOverride)
        self.roiPaddingOverride = try c.decodeIfPresent(Int.self, forKey: .roiPaddingOverride)
        self.maskExpansion = max(0, try c.decodeIfPresent(Int.self, forKey: .maskExpansion) ?? 0)
    }
}

public struct RestorationRegion: Sendable {
    public let id: UUID
    public let defectType: DefectType
    public let bounds: PixelRect
    public let area: Int
    public let roiRect: PixelRect
    public let mask: [Bool]
    public let featherAlpha: [Float]?
    public let recommendedAlgorithm: RestorationAlgorithm

    public init(
        id: UUID = UUID(),
        defectType: DefectType,
        bounds: PixelRect,
        area: Int,
        roiRect: PixelRect,
        mask: [Bool],
        featherAlpha: [Float]? = nil,
        recommendedAlgorithm: RestorationAlgorithm = .adaptive
    ) {
        precondition(mask.count == roiRect.area, "mask.count must equal roiRect.area")
        if let featherAlpha {
            precondition(featherAlpha.count == roiRect.area, "featherAlpha.count must equal roiRect.area")
        }
        self.id = id
        self.defectType = defectType
        self.bounds = bounds
        self.area = area
        self.roiRect = roiRect
        self.mask = mask
        self.featherAlpha = featherAlpha
        self.recommendedAlgorithm = recommendedAlgorithm
    }
}

public struct RestorationResult: Sendable {
    public let changedMask: BitMask
    public let appliedDefectCount: Int
    public let algorithmsUsed: [UUID: RestorationAlgorithm]
    public let usedLaMa: Bool
    public let usedMicroInpaint: Bool
    public let microInpaintCount: Int
    public let elapsedSeconds: Double

    public init(
        changedMask: BitMask,
        appliedDefectCount: Int,
        algorithmsUsed: [UUID: RestorationAlgorithm],
        usedLaMa: Bool,
        usedMicroInpaint: Bool = false,
        microInpaintCount: Int = 0,
        elapsedSeconds: Double
    ) {
        self.changedMask = changedMask
        self.appliedDefectCount = appliedDefectCount
        self.algorithmsUsed = algorithmsUsed
        self.usedLaMa = usedLaMa
        self.usedMicroInpaint = usedMicroInpaint
        self.microInpaintCount = microInpaintCount
        self.elapsedSeconds = elapsedSeconds
    }
}

/// Adaptive per-defect restoration orchestrator operating strictly on padded local
/// Float32 ROIs (`PlanarFloatROI`), refining optical/USM halos via `HaloRefiner`,
/// optionally restoring in scene-linear light via `ColorSpaceManager.linearizeROI` /
/// `delinearizeROI`, and compositing via `ImageBuffer16.applyRestoredROI` so all pixels
/// outside `changedMask` remain 100% bit-for-bit identical.
public struct RestorationRouter: Sendable {
    public init() {}

    // MARK: - Public Restoration Entry Points

    public func restore(
        buffer: inout ImageBuffer16,
        candidates: [DefectCandidate],
        manualMask: BitMask? = nil,
        settings: RetouchSettings,
        profile: MaterialProfile = .custom,
        options: RestorationOptions = RestorationOptions(),
        protectionMaps: ProtectionMapSet? = nil,
        defocusMap: DefocusMapResult? = nil,
        zones: [RetouchZone] = [],
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        let startTime = CFAbsoluteTimeGetCurrent()
        var changedMask = BitMask(width: buffer.width, height: buffer.height)

        let intensity = min(max(options.restorationIntensity, 0.0), 1.0)
        if intensity <= 0.0 {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        let enabledCandidates = candidates.filter { $0.isEnabled && !$0.bounds.isEmpty && $0.area > 0 }
        let manualComponents: [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)]
        if let manualMask, !manualMask.isEmpty {
            manualComponents = extractManualComponents(from: manualMask)
        } else {
            manualComponents = []
        }

        let totalWork = enabledCandidates.count + manualComponents.count
        guard totalWork > 0 else {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        // Track pending unrestored pixels globally in a compact BitMask so neighboring
        // dirty defects inside an ROI padding ring are never sampled as clean donors.
        var pendingDirtyMask = BitMask(width: buffer.width, height: buffer.height)
        for c in enabledCandidates {
            pendingDirtyMask.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
        }
        for m in manualComponents {
            pendingDirtyMask.union(m.localMask, offsetX: m.bounds.x, offsetY: m.bounds.y)
        }

        let basePadding = max(options.roiPaddingOverride ?? settings.roiPadding, 16)
        let featherRadius = options.featherRadiusOverride ?? settings.featherRadius
        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let hasZoneConstraints = !zones.isEmpty && (settings.useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })
        var algorithmsUsed: [UUID: RestorationAlgorithm] = [:]
        algorithmsUsed.reserveCapacity(totalWork)
        var usedLaMa = false
        var microInpaintCount = 0
        var completed = 0

        // Process enabled defect candidates
        for candidate in enabledCandidates {
            try Task.checkCancellation()

            let targetBounds = candidate.bounds.clamped(toWidth: buffer.width, height: buffer.height)
            guard !targetBounds.isEmpty else { continue }

            let centerX = targetBounds.x + targetBounds.width / 2
            let centerY = targetBounds.y + targetBounds.height / 2
            let effectiveProfile = zones.isEmpty
                ? profile
                : ZoneMaskCombiner.dominantMaterialProfile(atX: centerX, y: centerY, zones: zones, defaultProfile: profile)
            let zoneLayerAngle = resolveZoneAngle(atX: centerX, y: centerY, zones: zones)

            // Preliminary algorithm check to size ROI padding (512x512 context if LaMa, 128x128 if MicroInpaint).
            let prelimAlgo = selectAlgorithm(
                defectType: candidate.type,
                area: candidate.area,
                aspectRatio: candidate.aspectRatio,
                recommended: candidate.recommendedAlgorithm,
                annulusCoherence: nil,
                settings: settings,
                profile: effectiveProfile,
                options: options
            )

            let prelimDefocusSigma = defocusMap?.localSigma(in: targetBounds)
            let defocusPad = prelimDefocusSigma.map { Int(ceilf(max(0.0, $0 - 1.0) * 2.2)) }
                ?? (settings.defocusDustSensitivity > 0.35 && settings.haloRefinementStrength > 0.01 ? 6 : 0)
            let smudgePad = (candidate.type == .smudge) ? 10 : 0

            let pad: Int
            if prelimAlgo == .lamaCoreML {
                pad = max(basePadding, min(192, max(64, (512 - max(targetBounds.width, targetBounds.height)) / 2)))
            } else if options.allowMicroInpaint && MicroInpaintInpainter.isModelAvailable() && prelimAlgo == .patchTexture {
                pad = max(basePadding, min(64, max(24, (128 - max(targetBounds.width, targetBounds.height)) / 2)))
            } else {
                pad = basePadding + (settings.haloRefinementStrength > 0.01 ? 4 : 0) + defocusPad + smudgePad
            }
            let roiRect = targetBounds.expanded(by: pad, clampedToWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty else { continue }

            let roi = buffer.extractFloat32ROI(rect: roiRect)

            // Build initial target mask inside roiRect (optionally dilated by explicit maskExpansion)
            var targetMask = [Bool](repeating: false, count: roiRect.area)
            for ly in 0..<candidate.localMask.height {
                let gy = candidate.bounds.y + ly
                guard gy >= roiRect.y, gy < roiRect.maxY else { continue }
                let ry = gy - roiRect.y
                for lx in 0..<candidate.localMask.width where candidate.localMask[lx, ly] {
                    let gx = candidate.bounds.x + lx
                    guard gx >= roiRect.x, gx < roiRect.maxX else { continue }
                    targetMask[ry * roiRect.width + (gx - roiRect.x)] = true
                }
            }

            if options.maskExpansion > 0 {
                targetMask = dilateMask(targetMask, width: roiRect.width, height: roiRect.height, radius: options.maskExpansion)
            }

            let effectiveZoneSlice: [UInt8]? = hasZoneConstraints
                ? ZoneMaskCombiner.effectiveMask(for: roiRect, imageSize: imageSize, zones: zones, useZoneMasking: settings.useZoneMasking)
                : nil
            if let ez = effectiveZoneSlice {
                var anyAllowed = false
                for i in 0..<targetMask.count where targetMask[i] {
                    if ez[i] == 0 {
                        targetMask[i] = false
                    } else {
                        anyAllowed = true
                    }
                }
                if !anyAllowed {
                    clearMask(&pendingDirtyMask, localMask: candidate.localMask, offsetX: candidate.bounds.x, offsetY: candidate.bounds.y)
                    completed += 1
                    progress?(Float(completed) / Float(totalWork))
                    continue
                }
            }

            let pendingSlice = ROIOps.extractLocalMask(from: pendingDirtyMask, rect: roiRect)
            let localEdgeShield = sliceProtectionMap(protectionMaps?.edgeShield, mapWidth: buffer.width, mapHeight: buffer.height, rect: roiRect)
            let localTextShield = sliceProtectionMap(protectionMaps?.textShield, mapWidth: buffer.width, mapHeight: buffer.height, rect: roiRect)

            let localDefocusSigma: Float?
            if candidate.type != .hairOrLint {
                let rawMapSigma: Float?
                if let prelimDefocusSigma {
                    rawMapSigma = prelimDefocusSigma
                } else if settings.defocusDustSensitivity > 0.05 && roiRect.width >= 16 && roiRect.height >= 16 {
                    rawMapSigma = estimateLocalDefocusSigma(
                        roi: roi,
                        excludeMask: targetMask,
                        pendingMask: pendingSlice,
                        targetBounds: targetBounds
                    )
                } else {
                    rawMapSigma = nil
                }
                localDefocusSigma = HaloRefiner.estimateEffectiveDefocusSigma(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: pendingSlice,
                    defocusMapSigma: rawMapSigma,
                    edgeShield: localEdgeShield
                )
            } else if let prelimDefocusSigma {
                localDefocusSigma = prelimDefocusSigma
            } else if settings.defocusDustSensitivity > 0.05 && roiRect.width >= 16 && roiRect.height >= 16 {
                localDefocusSigma = estimateLocalDefocusSigma(
                    roi: roi,
                    excludeMask: targetMask,
                    pendingMask: pendingSlice,
                    targetBounds: targetBounds
                )
            } else {
                localDefocusSigma = nil
            }

            // Refine hair strands via orthogonal width + parallel shadow-skirt capture;
            // refine compact/other defects radially only if not already refined during detection.
            let activeCoreMask: [Bool]
            if candidate.type == .hairOrLint && !candidate.isHaloRefined {
                let isPeriodic = (
                    effectiveProfile == .fdmPrint ||
                    effectiveProfile == .fdmDark ||
                    effectiveProfile == .fdmLight ||
                    effectiveProfile == .brushedMetal ||
                    zoneLayerAngle != nil
                )
                let hairRef = HairMaskRefiner.refineHairMask(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: pendingSlice,
                    edgeShield: localEdgeShield,
                    textShield: localTextShield,
                    localDefocusSigma: localDefocusSigma,
                    isPeriodicSurface: isPeriodic,
                    settings: settings
                )
                activeCoreMask = hairRef.coreBoolMask
            } else {
                let refinement = HaloRefiner.refineCandidateMask(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: pendingSlice,
                    edgeShield: localEdgeShield,
                    textShield: localTextShield,
                    haloRefinementStrength: candidate.isHaloRefined ? 0.0 : settings.haloRefinementStrength,
                    featherRadius: 0.0,
                    localDefocusSigma: localDefocusSigma,
                    defectType: candidate.type,
                    settings: settings
                )
                activeCoreMask = refinement.coreBoolMask
            }
            var rawApplyAlpha = [Float](repeating: 0.0, count: activeCoreMask.count)
            for i in 0..<activeCoreMask.count where activeCoreMask[i] {
                rawApplyAlpha[i] = intensity
            }
            if let ez = effectiveZoneSlice {
                for i in 0..<rawApplyAlpha.count where ez[i] == 0 {
                    rawApplyAlpha[i] = 0.0
                }
            }

            // Build donor exclusion mask strictly from active defect core pixels UNION other pending defects.
            var combinedMask = pendingSlice
            for i in 0..<activeCoreMask.count where activeCoreMask[i] {
                combinedMask[i] = true
            }

            // Measure clean annulus coherence to finalize adaptive selection
            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: combinedMask, annulusRadius: 12)
            let nearEdge = isNearProtectedBoundary(
                roi: roi,
                mask: activeCoreMask,
                edgeShield: localEdgeShield,
                textShield: localTextShield
            )
            let chosenAlgo = selectAlgorithm(
                defectType: candidate.type,
                area: candidate.area,
                aspectRatio: candidate.aspectRatio,
                recommended: candidate.recommendedAlgorithm,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: effectiveProfile,
                options: options,
                nearProtectedEdge: nearEdge,
                localDefocusSigma: localDefocusSigma
            )
            algorithmsUsed[candidate.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let useMicroInpaintHook = shouldRouteToMicroInpaint(
                algorithm: chosenAlgo,
                defectType: candidate.type,
                area: candidate.area,
                profile: effectiveProfile,
                annulusCoherence: annulusStats.coherence,
                options: options
            )
            if useMicroInpaintHook { microInpaintCount += 1 }

            let useRibbonHair = (candidate.type == .hairOrLint)
                && (options.algorithmOverride == nil || options.algorithmOverride == .adaptive)
                && !useMicroInpaintHook
            let useSmudgeInpaint = (candidate.type == .smudge)
                && (options.algorithmOverride == nil || options.algorithmOverride == .adaptive)
                && !useMicroInpaintHook
                && chosenAlgo != .lamaCoreML
            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: combinedMask,
                sourceColorSpace: buffer.colorSpace,
                profile: effectiveProfile,
                defectType: candidate.type,
                annulusStats: annulusStats,
                linearLight: settings.linearLightRestoration,
                useMicroInpaintHook: useMicroInpaintHook,
                useRibbonHair: useRibbonHair,
                useSmudgeInpaint: useSmudgeInpaint,
                nearProtectedEdge: nearEdge,
                localDefocusSigma: localDefocusSigma,
                defectID: candidate.id,
                zoneLayerAngleDeg: zoneLayerAngle,
                edgeShield: localEdgeShield,
                textShield: localTextShield
            )

            let (finalROI, finalApplyAlpha) = blendFractionalInLinearLightIfNeeded(
                origROI: roi,
                restoredROI: restoredROI,
                alpha: rawApplyAlpha,
                linearLight: settings.linearLightRestoration,
                colorSpace: buffer.colorSpace
            )

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: finalROI,
                featherAlpha: finalApplyAlpha,
                changedMask: &changedMask
            )

            // Clear candidate pixels from pendingDirtyMask so subsequent neighbors can sample clean restored pixels.
            clearMask(&pendingDirtyMask, localMask: candidate.localMask, offsetX: candidate.bounds.x, offsetY: candidate.bounds.y)

            completed += 1
            progress?(Float(completed) / Float(totalWork))
        }

        // Process manual mask components (each independently bounded to its local ROI)
        for comp in manualComponents {
            try Task.checkCancellation()

            let targetBounds = comp.bounds.clamped(toWidth: buffer.width, height: buffer.height)
            guard !targetBounds.isEmpty else { continue }

            let manualType: DefectType = comp.area > 300 ? .smudge : .brightDust
            let aspect = Float(max(targetBounds.width, targetBounds.height)) / Float(max(1, min(targetBounds.width, targetBounds.height)))
            let centerX = targetBounds.x + targetBounds.width / 2
            let centerY = targetBounds.y + targetBounds.height / 2
            let effectiveProfile = zones.isEmpty
                ? profile
                : ZoneMaskCombiner.dominantMaterialProfile(atX: centerX, y: centerY, zones: zones, defaultProfile: profile)
            let zoneLayerAngle = resolveZoneAngle(atX: centerX, y: centerY, zones: zones)

            let prelimAlgo = selectAlgorithm(
                defectType: manualType,
                area: comp.area,
                aspectRatio: aspect,
                recommended: .adaptive,
                annulusCoherence: nil,
                settings: settings,
                profile: effectiveProfile,
                options: options
            )

            let pad = prelimAlgo == .lamaCoreML
                ? max(basePadding, min(192, max(64, (512 - max(targetBounds.width, targetBounds.height)) / 2)))
                : basePadding
            let roiRect = targetBounds.expanded(by: pad, clampedToWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty else { continue }

            let roi = buffer.extractFloat32ROI(rect: roiRect)
            var targetMask = [Bool](repeating: false, count: roiRect.area)
            for ly in 0..<comp.localMask.height {
                let gy = comp.bounds.y + ly
                guard gy >= roiRect.y, gy < roiRect.maxY else { continue }
                let ry = gy - roiRect.y
                for lx in 0..<comp.localMask.width where comp.localMask[lx, ly] {
                    let gx = comp.bounds.x + lx
                    guard gx >= roiRect.x, gx < roiRect.maxX else { continue }
                    targetMask[ry * roiRect.width + (gx - roiRect.x)] = true
                }
            }

            if options.maskExpansion > 0 {
                targetMask = dilateMask(targetMask, width: roiRect.width, height: roiRect.height, radius: options.maskExpansion)
            }

            let effectiveZoneSlice: [UInt8]? = hasZoneConstraints
                ? ZoneMaskCombiner.effectiveMask(for: roiRect, imageSize: imageSize, zones: zones, useZoneMasking: settings.useZoneMasking)
                : nil
            if let ez = effectiveZoneSlice {
                var anyAllowed = false
                for i in 0..<targetMask.count where targetMask[i] {
                    if ez[i] == 0 {
                        targetMask[i] = false
                    } else {
                        anyAllowed = true
                    }
                }
                if !anyAllowed {
                    clearMask(&pendingDirtyMask, localMask: comp.localMask, offsetX: comp.bounds.x, offsetY: comp.bounds.y)
                    completed += 1
                    progress?(Float(completed) / Float(totalWork))
                    continue
                }
            }

            let manualEdgeShield = manualType == .hairOrLint
                ? sliceProtectionMap(protectionMaps?.edgeShield, mapWidth: buffer.width, mapHeight: buffer.height, rect: roiRect)
                : nil
            let manualTextShield = manualType == .hairOrLint
                ? sliceProtectionMap(protectionMaps?.textShield, mapWidth: buffer.width, mapHeight: buffer.height, rect: roiRect)
                : nil

            let refinedManualMask: [Bool]
            if manualType == .hairOrLint {
                let isPeriodic = (
                    effectiveProfile == .fdmPrint ||
                    effectiveProfile == .fdmDark ||
                    effectiveProfile == .fdmLight ||
                    effectiveProfile == .brushedMetal ||
                    zoneLayerAngle != nil
                )
                refinedManualMask = HairMaskRefiner.refineHairMask(
                    roi: roi,
                    targetMask: targetMask,
                    edgeShield: manualEdgeShield,
                    textShield: manualTextShield,
                    isPeriodicSurface: isPeriodic,
                    settings: settings
                ).coreBoolMask
            } else {
                refinedManualMask = targetMask
            }

            var featherAlpha = ROIOps.buildFeatheredAlpha(
                defectMask: refinedManualMask,
                width: roiRect.width,
                height: roiRect.height,
                featherRadius: featherRadius,
                intensity: intensity
            )
            if let ez = effectiveZoneSlice {
                for i in 0..<featherAlpha.count where ez[i] == 0 {
                    featherAlpha[i] = 0.0
                }
            }

            var combinedMask = ROIOps.extractLocalMask(from: pendingDirtyMask, rect: roiRect)
            for i in 0..<featherAlpha.count where featherAlpha[i] >= 0.45 {
                combinedMask[i] = true
            }

            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: combinedMask, annulusRadius: 12)
            let chosenAlgo = selectAlgorithm(
                defectType: manualType,
                area: comp.area,
                aspectRatio: aspect,
                recommended: .adaptive,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: effectiveProfile,
                options: options
            )
            algorithmsUsed[comp.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let useMicroInpaintHook = shouldRouteToMicroInpaint(
                algorithm: chosenAlgo,
                defectType: manualType,
                area: comp.area,
                profile: effectiveProfile,
                annulusCoherence: annulusStats.coherence,
                options: options
            )
            if useMicroInpaintHook { microInpaintCount += 1 }
            let useRibbonHair = (manualType == .hairOrLint)
                && (options.algorithmOverride == nil || options.algorithmOverride == .adaptive)
                && !useMicroInpaintHook
            let useSmudgeInpaint = (manualType == .smudge)
                && (options.algorithmOverride == nil || options.algorithmOverride == .adaptive)
                && !useMicroInpaintHook
                && chosenAlgo != .lamaCoreML

            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: combinedMask,
                sourceColorSpace: buffer.colorSpace,
                profile: effectiveProfile,
                defectType: manualType,
                annulusStats: annulusStats,
                linearLight: settings.linearLightRestoration,
                useMicroInpaintHook: useMicroInpaintHook,
                useRibbonHair: useRibbonHair,
                useSmudgeInpaint: useSmudgeInpaint,
                defectID: comp.id,
                zoneLayerAngleDeg: zoneLayerAngle,
                edgeShield: manualEdgeShield,
                textShield: manualTextShield
            )

            let (finalManualROI, finalManualAlpha) = blendFractionalInLinearLightIfNeeded(
                origROI: roi,
                restoredROI: restoredROI,
                alpha: featherAlpha,
                linearLight: settings.linearLightRestoration,
                colorSpace: buffer.colorSpace
            )

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: finalManualROI,
                featherAlpha: finalManualAlpha,
                changedMask: &changedMask
            )

            clearMask(&pendingDirtyMask, localMask: comp.localMask, offsetX: comp.bounds.x, offsetY: comp.bounds.y)

            completed += 1
            progress?(Float(completed) / Float(totalWork))
        }

        return RestorationResult(
            changedMask: changedMask,
            appliedDefectCount: completed,
            algorithmsUsed: algorithmsUsed,
            usedLaMa: usedLaMa,
            usedMicroInpaint: microInpaintCount > 0,
            microInpaintCount: microInpaintCount,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
        )
    }

    /// Restores pre-extracted/pre-feathered `RestorationRegion` items (e.g. from `MaskProcessor`).
    public func restore(
        buffer: inout ImageBuffer16,
        regions: [RestorationRegion],
        settings: RetouchSettings,
        profile: MaterialProfile = .custom,
        options: RestorationOptions = RestorationOptions(),
        defocusMap: DefocusMapResult? = nil,
        zones: [RetouchZone] = [],
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        let startTime = CFAbsoluteTimeGetCurrent()
        var changedMask = BitMask(width: buffer.width, height: buffer.height)
        let intensity = min(max(options.restorationIntensity, 0.0), 1.0)
        guard !regions.isEmpty, intensity > 0.0 else {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        let featherRadius = options.featherRadiusOverride ?? settings.featherRadius
        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let hasZoneConstraints = !zones.isEmpty && (settings.useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })
        var algorithmsUsed: [UUID: RestorationAlgorithm] = [:]
        var usedLaMa = false
        var microInpaintCount = 0

        for (index, region) in regions.enumerated() {
            try Task.checkCancellation()
            let roiRect = region.roiRect.clamped(toWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty, roiRect == region.roiRect else { continue }

            let centerX = region.bounds.x + region.bounds.width / 2
            let centerY = region.bounds.y + region.bounds.height / 2
            let effectiveProfile = zones.isEmpty
                ? profile
                : ZoneMaskCombiner.dominantMaterialProfile(atX: centerX, y: centerY, zones: zones, defaultProfile: profile)
            let zoneLayerAngle = resolveZoneAngle(atX: centerX, y: centerY, zones: zones)

            let roi = buffer.extractFloat32ROI(rect: roiRect)
            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: region.mask, annulusRadius: 12)
            let aspect = Float(max(region.bounds.width, region.bounds.height)) / Float(max(1, min(region.bounds.width, region.bounds.height)))

            let chosenAlgo = selectAlgorithm(
                defectType: region.defectType,
                area: region.area,
                aspectRatio: aspect,
                recommended: region.recommendedAlgorithm,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: effectiveProfile,
                options: options
            )
            algorithmsUsed[region.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let useMicroInpaintHook = shouldRouteToMicroInpaint(
                algorithm: chosenAlgo,
                defectType: region.defectType,
                area: region.area,
                profile: effectiveProfile,
                annulusCoherence: annulusStats.coherence,
                options: options
            )
            if useMicroInpaintHook { microInpaintCount += 1 }

            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: region.mask,
                sourceColorSpace: buffer.colorSpace,
                profile: effectiveProfile,
                defectType: region.defectType,
                annulusStats: annulusStats,
                linearLight: settings.linearLightRestoration,
                useMicroInpaintHook: useMicroInpaintHook,
                defectID: region.id,
                zoneLayerAngleDeg: zoneLayerAngle
            )

            var alpha: [Float]
            if let precomputed = region.featherAlpha {
                if intensity >= 0.9999 {
                    alpha = precomputed
                } else {
                    alpha = precomputed.map { $0 * intensity }
                }
            } else {
                alpha = ROIOps.buildFeatheredAlpha(
                    defectMask: region.mask,
                    width: roiRect.width,
                    height: roiRect.height,
                    featherRadius: featherRadius,
                    intensity: intensity
                )
            }
            if hasZoneConstraints {
                let ez = ZoneMaskCombiner.effectiveMask(for: roiRect, imageSize: imageSize, zones: zones, useZoneMasking: settings.useZoneMasking)
                for i in 0..<alpha.count where ez[i] == 0 {
                    alpha[i] = 0.0
                }
            }

            let (finalRegionROI, finalRegionAlpha) = blendFractionalInLinearLightIfNeeded(
                origROI: roi,
                restoredROI: restoredROI,
                alpha: alpha,
                linearLight: settings.linearLightRestoration,
                colorSpace: buffer.colorSpace
            )

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: finalRegionROI,
                featherAlpha: finalRegionAlpha,
                changedMask: &changedMask
            )

            progress?(Float(index + 1) / Float(regions.count))
        }

        return RestorationResult(
            changedMask: changedMask,
            appliedDefectCount: regions.count,
            algorithmsUsed: algorithmsUsed,
            usedLaMa: usedLaMa,
            usedMicroInpaint: microInpaintCount > 0,
            microInpaintCount: microInpaintCount,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
        )
    }

    /// Directly restores a single `PlanarFloatROI` using the specified `RestorationAlgorithm`.
    public func restoreSingleROI(
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace,
        algorithm: RestorationAlgorithm,
        profile: MaterialProfile = .custom,
        settings: RetouchSettings = RetouchSettings()
    ) async throws -> PlanarFloatROI {
        let stats = ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 12)
        return try await runAlgorithm(
            algorithm,
            roi: roi,
            mask: mask,
            sourceColorSpace: sourceColorSpace,
            profile: profile,
            annulusStats: stats,
            linearLight: settings.linearLightRestoration,
            useMicroInpaintHook: false
        )
    }

    // MARK: - Adaptive Algorithm Selector

    public func selectAlgorithm(
        defectType: DefectType,
        area: Int,
        aspectRatio: Float,
        recommended: RestorationAlgorithm,
        annulusCoherence: Float?,
        annulusHighFreqStdDev: Float? = nil,
        settings: RetouchSettings,
        profile: MaterialProfile,
        options: RestorationOptions,
        nearProtectedEdge: Bool = false,
        localDefocusSigma: Float? = nil
    ) -> RestorationAlgorithm {
        if let override = options.algorithmOverride, override != .adaptive {
            return override
        }

        // Honor explicit non-default algorithm choice in RetouchSettings.
        if settings.preferredAlgorithm != .adaptive &&
            settings.preferredAlgorithm != profile.defaultSettings.preferredAlgorithm {
            if settings.preferredAlgorithm == .lamaCoreML && !(options.allowML && LaMaInpainter.isModelAvailable()) {
                return .patchTexture
            }
            return settings.preferredAlgorithm
        }

        let coh = annulusCoherence ?? (settings.preservePeriodicRidges ? 0.65 : 0.0)
        let hfStd = annulusHighFreqStdDev ?? (settings.preservePeriodicRidges ? 0.01 : 0.0)
        let isFDMProfile = (profile == .fdmPrint || profile == .fdmDark || profile == .fdmLight)

        // 0. Defects bordering steep structural edges / text shields use FrequencySelective (geodesic edge barrier).
        if nearProtectedEdge {
            return .frequencySelective
        }

        // 1. Complex 2D textures (e.g. knurled weave) use PatchTexture or optional LaMa.
        if profile == .complexTexture {
            if area > 900 && options.allowML && LaMaInpainter.isModelAvailable() {
                return .lamaCoreML
            }
            return .patchTexture
        }

        // 2. Hair / lint: FDM filaments route to directional layer-bridge continuation;
        //    non-FDM curved hairs use Criminisi priority + multi-donor PatchTexture (or FSR for large spans).
        if defectType == .hairOrLint {
            if isFDMProfile {
                return .directional
            }
            return area > 650 ? .frequencySelective : .patchTexture
        }

        let isAutoAnisotropic = (profile == .autoMaterial && coh >= 0.58 && hfStd > 0.0025)
        let isAnisotropicSurface = isFDMProfile || profile == .brushedMetal || isAutoAnisotropic ||
            (coh >= 0.70 && hfStd > 0.004)

        // 3. Coherent anisotropic 1D/periodic surface:
        // PatchTexture wins all three FDM regimes (+1.7..+5.7 dB vs directional), with FSR for large (> 650 px) spans.
        if isAnisotropicSurface && defectType != .smudge {
            if area <= 650 {
                return .patchTexture
            } else if area <= 2_400 {
                return .frequencySelective
            }
        }

        // 3.5. Slightly defocused dust on smooth/low-HF surfaces routes to FrequencySelective (clean bokeh blend without HF grain hallucination)
        let effDefSigma = localDefocusSigma ?? 1.0
        if effDefSigma >= 1.45 && defectType != .hairOrLint && defectType != .smudge && area <= 650 {
            if hfStd < 0.0055 {
                return .frequencySelective
            }
        }

        // 4. Textured 24..4096 px MicroInpaintANE hook when explicitly enabled for A/B benchmarking
        let isTexturedMicroInpaintEligible = (
            profile == .complexTexture ||
            profile == .mattePlastic ||
            profile == .glossyPlastic ||
            profile == .metal ||
            profile == .custom ||
            (profile == .autoMaterial && !isAutoAnisotropic)
        )
        if options.allowMicroInpaint &&
           MicroInpaintInpainter.isModelAvailable() &&
           isTexturedMicroInpaintEligible &&
           area >= 24 && area <= 4096 &&
           !(area > 900 && options.allowML && LaMaInpainter.isModelAvailable()) {
            return .patchTexture
        }

        // 5. Glass/LCD smooth surfaces -> harmonic biharmonic PDE; micro-specks -> fast FrequencySelective
        if profile == .glassDisplay && area <= 225 && defectType != .smudge {
            return .harmonic
        }
        if area <= 36 && defectType != .smudge && (profile != .autoMaterial || hfStd <= 0.004) {
            return .frequencySelective
        }

        // 6. Large or complex defect
        let isLargeOrComplex = area > 900 ||
            (defectType == .smudge && area > 400) ||
            (aspectRatio > 6.0 && area > 600)

        if isLargeOrComplex {
            if options.allowML && LaMaInpainter.isModelAvailable() {
                return .lamaCoreML
            }
            return .patchTexture
        }

        // 7. Medium dust / smudge / textured .autoMaterial zone: frequency-separated PatchTexture v2
        if recommended != .adaptive && recommended != .lamaCoreML && recommended != .telea {
            return recommended
        }

        return .patchTexture
    }

    private func shouldRouteToMicroInpaint(
        algorithm: RestorationAlgorithm,
        defectType: DefectType,
        area: Int,
        profile: MaterialProfile,
        annulusCoherence: Float,
        options: RestorationOptions
    ) -> Bool {
        guard options.allowMicroInpaint,
              (options.algorithmOverride == nil || options.algorithmOverride == .patchTexture || options.algorithmOverride == .adaptive),
              MicroInpaintInpainter.isModelAvailable(),
              defectType != .hairOrLint,
              area >= 24,
              area <= 4096 else {
            return false
        }
        // Keep 1D periodic surfaces (FDM / brushed metal / coherent anisotropic streaks) on DirectionalLayerInpainter.
        let is1DLayerProfile = (profile == .fdmPrint || profile == .fdmDark || profile == .fdmLight || profile == .brushedMetal)
        if is1DLayerProfile || (profile == .autoMaterial && annulusCoherence >= 0.58) {
            return false
        }
        let isTexturedSurface = (
            profile == .complexTexture ||
            profile == .mattePlastic ||
            profile == .glossyPlastic ||
            profile == .metal ||
            profile == .autoMaterial ||
            profile == .custom
        )
        return (algorithm == .patchTexture || algorithm == .telea) && isTexturedSurface
    }

    // MARK: - Algorithm Execution (with Scene-Linear Conversion)

    private func runAlgorithm(
        _ algorithm: RestorationAlgorithm,
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace,
        profile: MaterialProfile,
        defectType: DefectType? = nil,
        annulusStats: (theta: Float, coherence: Float, highFreqStdDev: Float),
        linearLight: Bool,
        useMicroInpaintHook: Bool,
        useRibbonHair: Bool = false,
        useSmudgeInpaint: Bool = false,
        nearProtectedEdge: Bool = false,
        localDefocusSigma: Float? = nil,
        defectID: UUID? = nil,
        zoneLayerAngleDeg: Float? = nil,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil
    ) async throws -> PlanarFloatROI {
        if algorithm == .lamaCoreML {
            return try await LaMaInpainter.shared.inpaint(
                roi: roi,
                mask: mask,
                sourceColorSpace: sourceColorSpace
            )
        }

        if useMicroInpaintHook {
            return try await MicroInpaintInpainter.shared.inpaint(
                roi: roi,
                mask: mask,
                sourceColorSpace: sourceColorSpace
            )
        }

        // Convert to scene-linear light for physically accurate filtering, PDE solving, and noise modeling.
        let workingROI = linearLight
            ? ColorSpaceManager.linearizeROI(roi, colorSpace: sourceColorSpace)
            : roi
        let workingStats = linearLight
            ? ROIOps.analyzeAnnulus(roi: workingROI, mask: mask, annulusRadius: 12)
            : annulusStats

        let restoredWorking: PlanarFloatROI
        let noiseSeed = UInt64(abs(roi.rect.x &* 73856093 ^ roi.rect.y &* 19349663 ^ roi.rect.area))
        if useRibbonHair && algorithm != .telea && algorithm != .navierStokes {
            restoredWorking = RibbonHairInpainter.inpaint(
                roi: workingROI,
                mask: mask,
                profile: profile,
                annulusStats: workingStats,
                zoneLayerAngleDeg: zoneLayerAngleDeg,
                defectID: defectID,
                edgeShield: edgeShield,
                textShield: textShield
            )
        } else if useSmudgeInpaint {
            restoredWorking = SmudgeInpainter.inpaint(
                roi: workingROI,
                mask: mask,
                nearProtectedEdge: nearProtectedEdge,
                edgeShield: edgeShield,
                textShield: textShield
            )
        } else {
        switch algorithm {
        case .harmonic, .adaptive:
            let base = HarmonicInpainter.inpaint(
                roi: workingROI,
                mask: mask,
                maxIterations: 550,
                tolerance: 1e-6,
                useBiharmonicRefinement: true
            )
            let suppressMicroTextureForDefocus = (localDefocusSigma ?? 1.0) >= 1.45 && workingStats.highFreqStdDev < 0.012
            if !suppressMicroTextureForDefocus && workingStats.highFreqStdDev > 0.006 && profile != .glossyPlastic && profile != .glassDisplay {
                restoredWorking = PatchTextureInpainter.transferMicroTexture(
                    baseRestored: base,
                    originalROI: workingROI,
                    mask: mask,
                    patchRadius: 3,
                    sigma: 1.8
                )
            } else {
                let noiseModel = SensorNoiseModel.fit(roi: workingROI, mask: mask, annulusRadius: 12)
                if noiseModel.stdDev(atIntensity: 0.5) > 0.0012 {
                    restoredWorking = SensorNoiseModel.synthesizeDeficitNoise(
                        restored: base,
                        mask: mask,
                        model: noiseModel,
                        seed: noiseSeed
                    )
                } else {
                    restoredWorking = base
                }
            }

        case .directional:
            let isLayeredOrBrushed = (profile == .fdmPrint || profile == .fdmDark || profile == .fdmLight || profile == .brushedMetal)
                || (profile == .autoMaterial && workingStats.coherence >= 0.58 && defectType != .hairOrLint)
            if isLayeredOrBrushed || zoneLayerAngleDeg != nil {
                restoredWorking = DirectionalLayerInpainter.inpaint(
                    roi: workingROI,
                    mask: mask,
                    layerAngleDeg: zoneLayerAngleDeg,
                    defectID: defectID
                )
            } else {
                let dirOut = DirectionalInpainter.inpaint(
                    roi: workingROI,
                    mask: mask,
                    overrideTheta: workingStats.coherence > 0.35 ? workingStats.theta : nil,
                    anisotropicSmoothingPasses: 1
                )
                let noiseModel = SensorNoiseModel.fit(roi: workingROI, mask: mask, annulusRadius: 12)
                if noiseModel.stdDev(atIntensity: 0.5) > 0.0012 {
                    restoredWorking = SensorNoiseModel.synthesizeDeficitNoise(
                        restored: dirOut,
                        mask: mask,
                        model: noiseModel,
                        seed: noiseSeed ^ 0xA5A5A5A5A5A5A5A5
                    )
                } else {
                    restoredWorking = dirOut
                }
            }

        case .frequencySelective:
            restoredWorking = FrequencySelectiveInpainter.inpaint(
                roi: workingROI,
                mask: mask,
                edgeShield: edgeShield,
                textShield: textShield
            )

        case .telea:
            let teleaRaw = TeleaInpainter.inpaint(roi: workingROI, mask: mask, radius: 4)
            // Gentle Poisson relaxation eliminates Telea shock-line seams on 16-bit ramps
            let base = PoissonBlender.blend(
                base: HarmonicInpainter.inpaint(roi: teleaRaw, mask: mask, maxIterations: 80, tolerance: 5e-6, useBiharmonicRefinement: false),
                hfDetail: PlanarFloatROI(rect: workingROI.rect, fill: 0),
                coreMask: mask,
                lambda: 0.04
            )
            if workingStats.highFreqStdDev > 4e-4 && profile != .glossyPlastic {
                restoredWorking = PatchTextureInpainter.transferMicroTexture(
                    baseRestored: base,
                    originalROI: workingROI,
                    mask: mask,
                    patchRadius: 3,
                    sigma: 2.0
                )
            } else {
                let noiseModel = SensorNoiseModel.fit(roi: workingROI, mask: mask, annulusRadius: 12)
                restoredWorking = SensorNoiseModel.synthesizeDeficitNoise(
                    restored: base,
                    mask: mask,
                    model: noiseModel,
                    seed: noiseSeed
                )
            }

        case .navierStokes:
            restoredWorking = NavierStokesInpainter.inpaint(roi: workingROI, mask: mask)

        case .patchTexture:
            restoredWorking = PatchTextureInpainter.inpaint(
                roi: workingROI,
                mask: mask,
                patchRadius: 4,
                lowFreqSigma: 2.6,
                multiScale: true
            )

        case .lamaCoreML:
            restoredWorking = workingROI
        }
        }

        var restored = linearLight
            ? ColorSpaceManager.delinearizeROI(restoredWorking, colorSpace: sourceColorSpace)
            : restoredWorking

        // Strictly preserve known pixels outside `mask` bit-identical to input `roi`.
        let count = roi.rect.area
        for i in 0..<count where !mask[i] {
            restored.red[i] = roi.red[i]
            restored.green[i] = roi.green[i]
            restored.blue[i] = roi.blue[i]
        }
        return restored
    }

    // MARK: - Mask & Protection Map Utilities

    private func blendFractionalInLinearLightIfNeeded(
        origROI: PlanarFloatROI,
        restoredROI: PlanarFloatROI,
        alpha: [Float],
        linearLight: Bool,
        colorSpace: CGColorSpace
    ) -> (roi: PlanarFloatROI, applyAlpha: [Float]) {
        guard linearLight else {
            return (restoredROI, alpha)
        }
        var hasFractional = false
        for a in alpha where a > 0.0 && a < 0.9999 {
            hasFractional = true
            break
        }
        guard hasFractional else {
            return (restoredROI, alpha)
        }

        let origLin = ColorSpaceManager.linearizeROI(origROI, colorSpace: colorSpace)
        var outLin = ColorSpaceManager.linearizeROI(restoredROI, colorSpace: colorSpace)
        var binaryAlpha = [Float](repeating: 0.0, count: alpha.count)

        for i in 0..<alpha.count {
            let a = alpha[i]
            if a <= 0.0 { continue }
            binaryAlpha[i] = 1.0
            if a < 0.9999 {
                outLin.red[i] = origLin.red[i] + a * (outLin.red[i] - origLin.red[i])
                outLin.green[i] = origLin.green[i] + a * (outLin.green[i] - origLin.green[i])
                outLin.blue[i] = origLin.blue[i] + a * (outLin.blue[i] - origLin.blue[i])
            }
        }
        var delinearized = ColorSpaceManager.delinearizeROI(outLin, colorSpace: colorSpace)
        for i in 0..<alpha.count where alpha[i] <= 0.0 {
            delinearized.red[i] = origROI.red[i]
            delinearized.green[i] = origROI.green[i]
            delinearized.blue[i] = origROI.blue[i]
        }
        return (delinearized, binaryAlpha)
    }

    private func isNearProtectedBoundary(
        roi: PlanarFloatROI,
        mask: [Bool],
        edgeShield: [Float]?,
        textShield: [Float]?
    ) -> Bool {
        let w = roi.rect.width
        let h = roi.rect.height
        var minRingLum: Float = 1.0
        var maxRingLum: Float = 0.0
        var hasRing = false

        for y in 0..<h {
            let row = y * w
            for x in 0..<w where !mask[row + x] {
                var near = false
                let y0 = max(0, y - 3), y1 = min(h - 1, y + 3)
                let x0 = max(0, x - 3), x1 = min(w - 1, x + 3)
                for ny in y0...y1 where !near {
                    let nRow = ny * w
                    for nx in x0...x1 where mask[nRow + nx] {
                        near = true
                        break
                    }
                }
                guard near else { continue }
                let idx = row + x
                if let e = edgeShield, e[idx] > 0.35 { return true }
                if let t = textShield, t[idx] > 0.35 { return true }
                let lum = 0.2126 * roi.red[idx] + 0.7152 * roi.green[idx] + 0.0722 * roi.blue[idx]
                if lum < minRingLum { minRingLum = lum }
                if lum > maxRingLum { maxRingLum = lum }
                hasRing = true
            }
        }
        return hasRing && (maxRingLum - minRingLum) > 0.24
    }

    private func estimateLocalDefocusSigma(
        roi: PlanarFloatROI,
        excludeMask: [Bool],
        pendingMask: [Bool],
        targetBounds: PixelRect
    ) -> Float {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = roi.rect.area
        var luma = ROIOps.luminance(roi: roi)
        var cleanSum: Double = 0
        var cleanCount = 0
        for i in 0..<count where !excludeMask[i] && !pendingMask[i] {
            cleanSum += Double(luma[i])
            cleanCount += 1
        }
        let cleanMean: Float = cleanCount > 0 ? Float(cleanSum / Double(cleanCount)) : 0.5
        for i in 0..<count where excludeMask[i] || pendingMask[i] {
            luma[i] = cleanMean
        }
        let map = DefocusMap.estimateScale(
            luma: luma,
            width: w,
            height: h,
            rect: roi.rect
        )
        let rawSigma = map.localSigma(in: targetBounds)
        guard rawSigma > 1.25 else { return rawSigma }

        // Guard against DefocusMap falsely reporting high blur on featureless smooth ramps
        // or around crisp in-focus defects. Check clean gradient support + candidate edge decay.
        let origLuma = ROIOps.luminance(roi: roi)
        var maxCleanGrad: Float = 0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let i = row + x
                guard !excludeMask[i] && !pendingMask[i] else { continue }
                if excludeMask[i - 1] || excludeMask[i + 1] || excludeMask[i - w] || excludeMask[i + w] { continue }
                let gx = origLuma[i + 1] - origLuma[i - 1]
                let gy = origLuma[i + w] - origLuma[i - w]
                let g = hypotf(gx, gy) * 0.5
                if g > maxCleanGrad { maxCleanGrad = g }
            }
        }

        var ring1Sum: Float = 0
        var ring1Cnt = 0
        var ringOuterSum: Float = 0
        var ringOuterCnt = 0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let i = row + x
                guard !excludeMask[i] && !pendingMask[i] else { continue }
                let adj1 = excludeMask[i - 1] || excludeMask[i + 1] || excludeMask[i - w] || excludeMask[i + w]
                if adj1 {
                    ring1Sum += origLuma[i]
                    ring1Cnt += 1
                } else {
                    ringOuterSum += origLuma[i]
                    ringOuterCnt += 1
                }
            }
        }
        let bgRef = ringOuterCnt > 0 ? ringOuterSum / Float(ringOuterCnt) : cleanMean
        var peakCoreContrast: Float = 0
        for i in 0..<count where excludeMask[i] {
            let c = abs(origLuma[i] - bgRef)
            if c > peakCoreContrast { peakCoreContrast = c }
        }
        var ring1Contrast: Float = 0
        if ring1Cnt > 0 {
            ring1Contrast = abs(ring1Sum / Float(ring1Cnt) - bgRef)
        }

        if maxCleanGrad < 0.010 && ring1Contrast < 0.25 * peakCoreContrast {
            return min(rawSigma, 1.0)
        }
        if peakCoreContrast < 0.015 || ring1Contrast < 0.22 * peakCoreContrast {
            return min(rawSigma, 1.0)
        }
        return rawSigma
    }

    private func resolveZoneAngle(atX x: Int, y: Int, zones: [RetouchZone]) -> Float? {
        var bestOrder = Int.min
        var bestAngle: Float?
        for zone in zones where zone.enabled && zone.kind != .protect {
            guard let angle = zone.dominantAngleDeg, zone.contains(x: x, y: y) else { continue }
            if zone.order >= bestOrder {
                bestOrder = zone.order
                bestAngle = angle
            }
        }
        return bestAngle
    }

    private func sliceProtectionMap(
        _ globalMap: [Float]?,
        mapWidth: Int,
        mapHeight: Int,
        rect: PixelRect
    ) -> [Float]? {
        guard let globalMap, globalMap.count == mapWidth * mapHeight, !rect.isEmpty else {
            return nil
        }
        var out = [Float](repeating: 0, count: rect.area)
        for ly in 0..<rect.height {
            let gy = rect.y + ly
            guard gy >= 0, gy < mapHeight else { continue }
            let srcRow = gy * mapWidth + rect.x
            let dstRow = ly * rect.width
            for lx in 0..<rect.width {
                let gx = rect.x + lx
                if gx >= 0 && gx < mapWidth {
                    out[dstRow + lx] = globalMap[srcRow + lx]
                }
            }
        }
        return out
    }

    private func dilateMask(_ mask: [Bool], width: Int, height: Int, radius: Int) -> [Bool] {
        guard radius > 0 else { return mask }
        let dist = ROIOps.distanceToDefect(mask: mask, width: width, height: height)
        let r = Float(radius) + 0.25
        var out = mask
        for i in 0..<mask.count where !out[i] {
            if dist[i] <= r {
                out[i] = true
            }
        }
        return out
    }

    private func clearMask(_ global: inout BitMask, localMask: BitMask, offsetX: Int, offsetY: Int) {
        for ly in 0..<localMask.height {
            let gy = offsetY + ly
            guard gy >= 0, gy < global.height else { continue }
            for lx in 0..<localMask.width where localMask[lx, ly] {
                let gx = offsetX + lx
                if gx >= 0, gx < global.width {
                    global.set(gx, gy, false)
                }
            }
        }
    }

    private func extractManualComponents(
        from mask: BitMask
    ) -> [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)] {
        guard let overall = mask.boundingRect(), !overall.isEmpty else { return [] }
        let w = overall.width
        let h = overall.height
        var visited = [Bool](repeating: false, count: w * h)
        var components: [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)] = []

        var queueX: [Int] = []
        var queueY: [Int] = []

        for sy in 0..<h {
            for sx in 0..<w {
                let idx = sy * w + sx
                guard !visited[idx], mask[overall.x + sx, overall.y + sy] else { continue }

                visited[idx] = true
                queueX.removeAll(keepingCapacity: true)
                queueY.removeAll(keepingCapacity: true)
                queueX.append(sx)
                queueY.append(sy)

                var head = 0
                var minX = sx, maxX = sx, minY = sy, maxY = sy
                while head < queueX.count {
                    let cx = queueX[head]
                    let cy = queueY[head]
                    head += 1

                    if cx < minX { minX = cx }
                    if cx > maxX { maxX = cx }
                    if cy < minY { minY = cy }
                    if cy > maxY { maxY = cy }

                    for dy in -1...1 {
                        let ny = cy + dy
                        guard ny >= 0, ny < h else { continue }
                        for dx in -1...1 where !(dx == 0 && dy == 0) {
                            let nx = cx + dx
                            guard nx >= 0, nx < w else { continue }
                            let nIdx = ny * w + nx
                            if !visited[nIdx] && mask[overall.x + nx, overall.y + ny] {
                                visited[nIdx] = true
                                queueX.append(nx)
                                queueY.append(ny)
                            }
                        }
                    }
                }

                let compRect = PixelRect(
                    x: overall.x + minX,
                    y: overall.y + minY,
                    width: maxX - minX + 1,
                    height: maxY - minY + 1
                )
                var local = BitMask(width: compRect.width, height: compRect.height)
                for i in 0..<queueX.count {
                    local.set(queueX[i] - minX, queueY[i] - minY, true)
                }
                components.append((id: UUID(), bounds: compRect, localMask: local, area: queueX.count))
            }
        }
        return components
    }
}
