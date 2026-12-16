import Accelerate
import Foundation

public struct DetectionResult: Sendable {
    public let width: Int
    public let height: Int
    public let candidates: [DefectCandidate]
    public let confirmedMask: BitMask
    public let uncertainMask: BitMask
    public let protectionMaps: ProtectionMapSet?
    public let defocusMap: DefocusMapResult?
    public let diagnostics: DetectionDiagnostics?
    public let probabilityCache: QuantizedProbabilityCache?
    public let cachedCandidates: [CachedDetectionCandidate]

    public init(
        width: Int,
        height: Int,
        candidates: [DefectCandidate],
        confirmedMask: BitMask,
        uncertainMask: BitMask,
        protectionMaps: ProtectionMapSet? = nil,
        defocusMap: DefocusMapResult? = nil,
        diagnostics: DetectionDiagnostics? = nil,
        probabilityCache: QuantizedProbabilityCache? = nil,
        cachedCandidates: [CachedDetectionCandidate] = []
    ) {
        self.width = width
        self.height = height
        self.candidates = candidates
        self.confirmedMask = confirmedMask
        self.uncertainMask = uncertainMask
        self.protectionMaps = protectionMaps
        self.defocusMap = defocusMap
        self.diagnostics = diagnostics
        self.probabilityCache = probabilityCache
        self.cachedCandidates = cachedCandidates
    }

    public var allDetectedMask: BitMask {
        var combined = confirmedMask
        combined.union(uncertainMask)
        return combined
    }
}

/// Diagnostic & calibration output from sampling a user-clicked missed dust speck.
public struct SampleDustCalibrationResult: Sendable, Equatable {
    public let point: MaskPoint
    public let localCIELStar: Float
    public let localTangentZ: Float
    public let localANEScore: Float
    public let detectedPolarity: DefectType
    public let recommendedSensitivityBoost: Float

    public init(
        point: MaskPoint,
        localCIELStar: Float,
        localTangentZ: Float,
        localANEScore: Float,
        detectedPolarity: DefectType,
        recommendedSensitivityBoost: Float
    ) {
        self.point = point
        self.localCIELStar = localCIELStar
        self.localTangentZ = localTangentZ
        self.localANEScore = localANEScore
        self.detectedPolarity = detectedPolarity
        self.recommendedSensitivityBoost = recommendedSensitivityBoost
    }
}

/// Memory-bounded, cooperatively-cancellable multi-cue defect detector combining
/// multi-scale Top-Hat/DoG morphology, Hessian curvilinear hair tracking, and
/// precision-first protection shields.
public enum DefectDetector: Sendable {

    private static let singleTileMaxPixels = 4_500_000
    private static let tileCoreSize = 1536
    private static let tileOverlap = 80
    public static let defaultMaxProposalsPerTile = 800
    private static let detectMaxProposalsPerTile = 450

    public static func detect(
        in buffer: ImageBuffer16,
        parameters: DetectParameters
    ) async throws -> DetectionResult {
        try await detect(
            in: buffer,
            profile: parameters.profile,
            settings: parameters.settings,
            zones: parameters.zones,
            includeProtectionMaps: parameters.includeProtectionMaps
        )
    }

    public static func detect(
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings? = nil,
        zones: [RetouchZone] = [],
        includeProtectionMaps: Bool = false
    ) async throws -> DetectionResult {
        try Task.checkCancellation()
        let totalStart = CFAbsoluteTimeGetCurrent()

        let effectiveSettings = settings ?? profile.defaultSettings
        let width = buffer.width
        let height = buffer.height

        let smartZonesStart = CFAbsoluteTimeGetCurrent()
        var szSubjectMs: Double = 0
        var szClassifyMs: Double = 0
        var szLcdDupMs: Double = 0
        let resolvedZones: [RetouchZone] = {
            var list = zones
            var ranMaterialClassify = false
            let hasNonProtectZone = list.contains { $0.enabled && $0.kind != .protect }
            if profile == .autoMaterial && effectiveSettings.useZoneMasking && effectiveSettings.smartAutoForeground && !hasNonProtectZone && max(width, height) >= 768 {
                var internalSubject: RetouchZone? = list.first { $0.enabled && $0.kind == .subjectAuto }
                if internalSubject == nil {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    if let subj = try? SubjectIsolator.isolateSubject(in: buffer) {
                        let px = subj.activePixelCount(imageSize: PixelSize(width: width, height: height))
                        let frac = Double(px) / Double(max(1, width * height))
                        if frac >= 0.02 && frac <= 0.88 {
                            list.append(subj)
                            internalSubject = subj
                        }
                    }
                    szSubjectMs += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                }
                let hasMaterialZones = list.contains {
                    $0.enabled && ($0.kind == .materialFDM || $0.kind == .materialPlastic || $0.kind == .materialGlass || $0.materialOverride != nil)
                }
                if !hasMaterialZones {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    ranMaterialClassify = true
                    if let autoZones = try? MaterialZoneClassifier.classifyZones(in: buffer, subjectZone: internalSubject),
                       !autoZones.isEmpty {
                        list.append(contentsOf: autoZones)
                    }
                    szClassifyMs += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                }
            } else if profile == .autoMaterial && effectiveSettings.autoDetectMaterialZones {
                let hasMaterialZones = list.contains {
                    $0.enabled && ($0.kind == .materialFDM || $0.kind == .materialPlastic || $0.kind == .materialGlass || $0.materialOverride != nil)
                }
                if !hasMaterialZones && width >= 32 && height >= 32 {
                    let subject = list.first { $0.enabled && $0.kind == .subjectAuto }
                    let t0 = CFAbsoluteTimeGetCurrent()
                    ranMaterialClassify = true
                    if let autoZones = try? MaterialZoneClassifier.classifyZones(in: buffer, subjectZone: subject),
                       !autoZones.isEmpty {
                        list.append(contentsOf: autoZones)
                    }
                    szClassifyMs += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                }
            }
            let hasDigitProtect = list.contains {
                $0.enabled && $0.kind == .protect && $0.name == "Display Digits Protect"
            }
            if !ranMaterialClassify && !hasDigitProtect && effectiveSettings.textProtectionStrength >= 0.40 && max(width, height) >= 768 {
                let subject = list.first { $0.enabled && $0.kind == .subjectAuto }
                let t0 = CFAbsoluteTimeGetCurrent()
                if let digitProtect = try? MaterialZoneClassifier.detectPassiveLCDDigitProtectZone(
                    in: buffer,
                    subjectZone: subject
                ) {
                    list.append(digitProtect)
                }
                szLcdDupMs += (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            }
            return list
        }()
        let smartZonesMs = (CFAbsoluteTimeGetCurrent() - smartZonesStart) * 1000.0

        let requestedBackend = effectiveSettings.detectorBackend
        let aneAvailable = DustSegANEDetector.isModelAvailable()
        let effectiveBackend: DetectorBackend
        switch requestedBackend {
        case .classicalPhysics:
            effectiveBackend = .classicalPhysics
        case .denseANE:
            effectiveBackend = aneAvailable ? .denseANE : .classicalPhysics
        case .hybrid:
            effectiveBackend = aneAvailable ? .hybrid : .classicalPhysics
        }

        let aneStatus: String
        if requestedBackend == .classicalPhysics {
            aneStatus = aneAvailable ? "Available (unused in classicalPhysics)" : "Not installed"
        } else if aneAvailable {
            aneStatus = DustSegANEDetector.shared.modelStatusDescription()
        } else {
            aneStatus = "Not installed (fell back to classicalPhysics)"
        }

        guard width > 0, height > 0 else {
            let diag = DetectionDiagnostics(
                requestedBackend: requestedBackend,
                effectiveBackend: effectiveBackend,
                aneModelAvailable: aneAvailable,
                aneModelStatus: aneStatus,
                zoneCoverageFraction: 0.0
            )
            return DetectionResult(
                width: width,
                height: height,
                candidates: [],
                confirmedMask: BitMask(width: width, height: height),
                uncertainMask: BitMask(width: width, height: height),
                protectionMaps: nil,
                diagnostics: diag
            )
        }

        let imageSize = PixelSize(width: width, height: height)
        let zoneEvalStart = CFAbsoluteTimeGetCurrent()
        let zoneCoverage = ZoneMaskCombiner.zoneCoverageFraction(
            imageSize: imageSize,
            zones: resolvedZones,
            useZoneMasking: effectiveSettings.useZoneMasking
        )
        let activeRect = ZoneMaskCombiner.activeBoundingRect(
            imageSize: imageSize,
            zones: resolvedZones,
            useZoneMasking: effectiveSettings.useZoneMasking
        )
        let zoneEvalMs = (CFAbsoluteTimeGetCurrent() - zoneEvalStart) * 1000.0

        guard !activeRect.isEmpty && zoneCoverage > 0.0 else {
            let diag = DetectionDiagnostics(
                requestedBackend: requestedBackend,
                effectiveBackend: effectiveBackend,
                aneModelAvailable: aneAvailable,
                aneModelStatus: aneStatus,
                zoneCoverageFraction: 0.0,
                stageTimingsMs: ["zoneEval": zoneEvalMs, "total": (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0]
            )
            return DetectionResult(
                width: width,
                height: height,
                candidates: [],
                confirmedMask: BitMask(width: width, height: height),
                uncertainMask: BitMask(width: width, height: height),
                protectionMaps: nil,
                diagnostics: diag
            )
        }

        // Dense ANE standalone backend
        if effectiveBackend == .denseANE,
           let aneOut = try DustSegANEDetector.shared.detectCandidates(
               in: buffer,
               profile: profile,
               settings: effectiveSettings,
               zones: resolvedZones
           )
        {
            let refineStart = CFAbsoluteTimeGetCurrent()
            let maps: ProtectionMapSet? = (includeProtectionMaps || effectiveSettings.haloRefinementStrength > 0.01)
                ? ProtectionMaps.compute(from: buffer, rect: activeRect.area <= singleTileMaxPixels ? activeRect : nil, settings: effectiveSettings)
                : nil
            let densePool = aneOut.candidates.map { c in
                CachedDetectionCandidate(
                    baseCandidate: c,
                    featureVector: CalibrationFeatureVector(
                        aneCore: c.classifierScore ?? c.confidence,
                        aneProtMean: 0.0,
                        area: c.area,
                        aspectRatio: c.aspectRatio,
                        meanRawContrast: 0.12,
                        meanChromaContrast: c.chromaContrast,
                        meanTexture: 0.0,
                        meanEdgeBand16: 0.0,
                        defectType: c.type
                    ),
                    isHybridANE: false,
                    isConfidentANEPath: false,
                    aneCore: c.classifierScore ?? c.confidence,
                    aneProtMean: 0.0,
                    meanText: 0.0,
                    meanRawContrast: 0.12,
                    basePhysConf: c.confidence,
                    allowPhysBoost: false,
                    usesClassicalFallback: true,
                    baseConfidence: c.confidence
                )
            }
            let refinedPool = try refineCachedCandidates(
                densePool,
                activeCandidatesForMask: aneOut.candidates,
                buffer: buffer,
                tileMaps: maps,
                settings: effectiveSettings,
                zones: resolvedZones
            )
            let refined = sortCandidates(
                refinedPool.compactMap { evaluateCachedCandidate($0, settings: effectiveSettings) }
            )
            let refineMs = (CFAbsoluteTimeGetCurrent() - refineStart) * 1000.0

            var diag = aneOut.diagnostics
            diag.requestedBackend = requestedBackend
            diag.effectiveBackend = .denseANE
            diag.zoneCoverageFraction = zoneCoverage
            diag.keptCandidateCount = refined.count
            diag.stageTimingsMs["zoneEval"] = zoneEvalMs
            diag.stageTimingsMs["refine"] = refineMs
            diag.stageTimingsMs["total"] = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0

            return buildResult(
                width: width,
                height: height,
                candidates: refined,
                protectionMaps: includeProtectionMaps ? maps : nil,
                diagnostics: diag,
                probabilityCache: nil,
                cachedCandidates: refinedPool
            )
        }

        let useDenseANEFusion = (effectiveBackend == .hybrid && aneAvailable)
        let highRecallMode = !useDenseANEFusion && effectiveSettings.useANECascade && DustPatchClassifier.isCoreMLAvailable()
        let aneContextMaps: DualScaleContextMaps? = useDenseANEFusion
            ? try DustSegANEDetector.shared.predictMidScaleMaps(
                in: buffer,
                activeRect: activeRect,
                zones: resolvedZones,
                useZoneMasking: effectiveSettings.useZoneMasking
            )
            : nil
        let activeTileRect = activeRect.expanded(by: tileOverlap, clampedToWidth: width, height: height)

        if activeTileRect.area <= singleTileMaxPixels {
            let needMapsForHalo = effectiveSettings.haloRefinementStrength > 0.01
            let tileOut = try detectInTile(
                buffer: buffer,
                tileRect: activeTileRect,
                coreRect: activeRect,
                profile: profile,
                settings: effectiveSettings,
                zones: resolvedZones,
                backend: effectiveBackend,
                aneContextMaps: aneContextMaps,
                retainProtectionMaps: includeProtectionMaps || needMapsForHalo,
                highRecallMode: highRecallMode,
                maxProposalsPerTile: defaultMaxProposalsPerTile
            )

            let finalizeStart = CFAbsoluteTimeGetCurrent()
            let (preRefinedFinalized, initialPool) = finalizeCandidates(
                tileOut.candidates,
                buffer: buffer,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings,
                useDenseANEFusion: useDenseANEFusion
            )
            let refinedPool = try refineCachedCandidates(
                initialPool,
                activeCandidatesForMask: preRefinedFinalized,
                buffer: buffer,
                tileMaps: tileOut.protectionMaps,
                defocusMap: tileOut.defocusMap,
                settings: effectiveSettings,
                zones: resolvedZones
            )
            let finalized = sortCandidates(
                refinedPool.compactMap { evaluateCachedCandidate($0, settings: effectiveSettings) }
            )
            let finalizeMs = (CFAbsoluteTimeGetCurrent() - finalizeStart) * 1000.0

            let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0
            let diag = DetectionDiagnostics(
                requestedBackend: requestedBackend,
                effectiveBackend: effectiveBackend,
                aneModelAvailable: aneAvailable,
                aneModelStatus: aneStatus,
                zoneCoverageFraction: zoneCoverage,
                stageTimingsMs: [
                    "smartZones": smartZonesMs,
                    "sz_subject": szSubjectMs,
                    "sz_classify": szClassifyMs,
                    "sz_lcdDup": szLcdDupMs,
                    "zoneEval": zoneEvalMs,
                    "aneContext": aneContextMaps?.elapsedMs ?? 0,
                    "protectionMaps": tileOut.protectionMapsMs,
                    "tangentAndDefocus": tileOut.tangentAndDefocusMs,
                    "hairDetector": tileOut.hairMs,
                    "topHatAndZ": tileOut.topHatMs,
                    "specialized": tileOut.specializedMs,
                    "spec_material": tileOut.specMatMs,
                    "spec_bokeh": tileOut.specBokehMs,
                    "spec_smudge": tileOut.specSmudgeMs,
                    "aneSegmentation": tileOut.aneMs,
                    "ane_features": tileOut.aneFeaturesMs,
                    "ane_predict": tileOut.anePredictMs,
                    "fusionAndCCL": tileOut.fusionAndCCLMs,
                    "fusion_aneHyst": tileOut.fusionAneHystMs,
                    "fusion_passA": tileOut.fusionPassAMs,
                    "fusion_hcGrow": tileOut.fusionHcGrowMs,
                    "fusion_passB": tileOut.fusionPassBMs,
                    "fusion_ccl": tileOut.fusionCclMs,
                    "fusion_quantCache": tileOut.fusionQuantCacheMs,
                    "finalizeAndRefine": finalizeMs,
                    "total": totalMs
                ],
                rawProposalCount: tileOut.candidates.count,
                keptCandidateCount: finalized.count,
                suppressedByZoneCount: tileOut.suppressedZoneCount,
                suppressedByProtectCount: tileOut.suppressedProtectCount
            )
            return buildResult(
                width: width,
                height: height,
                candidates: finalized,
                protectionMaps: includeProtectionMaps ? tileOut.protectionMaps : nil,
                defocusMap: tileOut.defocusMap,
                diagnostics: diag,
                probabilityCache: tileOut.quantizedTileCache,
                cachedCandidates: refinedPool
            )
        }

        // Tiled processing across activeRect for 12-60 MP frames (bounded concurrency keeps peak memory < 1.8 GB)
        var tileSpecs: [(index: Int, coreRect: PixelRect, tileRect: PixelRect)] = []
        var y = activeRect.y
        while y < activeRect.maxY {
            var x = activeRect.x
            let coreH = min(tileCoreSize, activeRect.maxY - y)
            while x < activeRect.maxX {
                let coreW = min(tileCoreSize, activeRect.maxX - x)
                let coreRect = PixelRect(x: x, y: y, width: coreW, height: coreH)
                let tileRect = coreRect.expanded(by: tileOverlap, clampedToWidth: width, height: height)
                tileSpecs.append((tileSpecs.count, coreRect, tileRect))
                x += tileCoreSize
            }
            y += tileCoreSize
        }

        let tileCount = tileSpecs.count
        let maxConcurrent = min(3, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
        var tileOutputs = [TileDetectionOutput?](repeating: nil, count: tileCount)

        try await withThrowingTaskGroup(of: (Int, TileDetectionOutput).self) { group in
            var nextIdx = 0
            let initial = min(maxConcurrent, tileCount)
            for _ in 0..<initial {
                let spec = tileSpecs[nextIdx]
                nextIdx += 1
                group.addTask {
                    let out = try autoreleasepool {
                        try detectInTile(
                            buffer: buffer,
                            tileRect: spec.tileRect,
                            coreRect: spec.coreRect,
                            profile: profile,
                            settings: effectiveSettings,
                            zones: resolvedZones,
                            backend: effectiveBackend,
                            aneContextMaps: aneContextMaps,
                            retainProtectionMaps: false,
                            highRecallMode: highRecallMode,
                            maxProposalsPerTile: detectMaxProposalsPerTile
                        )
                    }
                    return (spec.index, out)
                }
            }
            for try await (idx, out) in group {
                tileOutputs[idx] = out
                if nextIdx < tileCount {
                    let spec = tileSpecs[nextIdx]
                    nextIdx += 1
                    group.addTask {
                        let out = try autoreleasepool {
                            try detectInTile(
                                buffer: buffer,
                                tileRect: spec.tileRect,
                                coreRect: spec.coreRect,
                                profile: profile,
                                settings: effectiveSettings,
                                zones: resolvedZones,
                                backend: effectiveBackend,
                                aneContextMaps: aneContextMaps,
                                retainProtectionMaps: false,
                                highRecallMode: highRecallMode,
                                maxProposalsPerTile: detectMaxProposalsPerTile
                            )
                        }
                        return (spec.index, out)
                    }
                }
            }
        }

        var rawTileCandidates: [TileCandidate] = []
        var totalSpecMs: Double = 0
        var totalSpecMatMs: Double = 0
        var totalSpecBokehMs: Double = 0
        var totalSpecSmudgeMs: Double = 0
        var totalANEMs: Double = 0
        var totalANEFeaturesMs: Double = 0
        var totalANEPredictMs: Double = 0
        var totalProtMs: Double = 0
        var totalTanDefMs: Double = 0
        var totalHairMs: Double = 0
        var totalTopHatMs: Double = 0
        var totalFusionMs: Double = 0
        var totalFusionAneHystMs: Double = 0
        var totalFusionPassAMs: Double = 0
        var totalFusionHcGrowMs: Double = 0
        var totalFusionPassBMs: Double = 0
        var totalFusionCclMs: Double = 0
        var totalFusionQuantCacheMs: Double = 0
        var totalSuppressedZone = 0
        var totalSuppressedProtect = 0

        var mergedProbCache: QuantizedProbabilityCache? = useDenseANEFusion
            ? QuantizedProbabilityCache(rect: activeRect)
            : nil

        for outOpt in tileOutputs {
            guard let out = outOpt else { continue }
            rawTileCandidates.append(contentsOf: out.candidates)
            if let tileCache = out.quantizedTileCache {
                mergedProbCache?.merge(tileCache)
            }
            totalSpecMs += out.specializedMs
            totalSpecMatMs += out.specMatMs
            totalSpecBokehMs += out.specBokehMs
            totalSpecSmudgeMs += out.specSmudgeMs
            totalANEMs += out.aneMs
            totalANEFeaturesMs += out.aneFeaturesMs
            totalANEPredictMs += out.anePredictMs
            totalProtMs += out.protectionMapsMs
            totalTanDefMs += out.tangentAndDefocusMs
            totalHairMs += out.hairMs
            totalTopHatMs += out.topHatMs
            totalFusionMs += out.fusionAndCCLMs
            totalFusionAneHystMs += out.fusionAneHystMs
            totalFusionPassAMs += out.fusionPassAMs
            totalFusionHcGrowMs += out.fusionHcGrowMs
            totalFusionPassBMs += out.fusionPassBMs
            totalFusionCclMs += out.fusionCclMs
            totalFusionQuantCacheMs += out.fusionQuantCacheMs
            totalSuppressedZone += out.suppressedZoneCount
            totalSuppressedProtect += out.suppressedProtectCount
        }

        try Task.checkCancellation()
        let finalizeStart = CFAbsoluteTimeGetCurrent()
        let merged = mergeSeamTouchingCandidates(
            rawTileCandidates,
            imageWidth: width,
            imageHeight: height,
            settings: effectiveSettings
        )
        let (preRefinedFinalized, initialPool) = finalizeCandidates(
            merged,
            buffer: buffer,
            imageWidth: width,
            imageHeight: height,
            settings: effectiveSettings,
            useDenseANEFusion: useDenseANEFusion
        )
        let refinedPool = try refineCachedCandidates(
            initialPool,
            activeCandidatesForMask: preRefinedFinalized,
            buffer: buffer,
            tileMaps: nil,
            defocusMap: nil,
            settings: effectiveSettings,
            zones: resolvedZones
        )
        let finalized = sortCandidates(
            refinedPool.compactMap { evaluateCachedCandidate($0, settings: effectiveSettings) }
        )
        let finalizeMs = (CFAbsoluteTimeGetCurrent() - finalizeStart) * 1000.0

        let globalMaps: ProtectionMapSet? = includeProtectionMaps
            ? ProtectionMaps.compute(from: buffer, rect: nil, settings: effectiveSettings)
            : nil

        let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0
        let diag = DetectionDiagnostics(
            requestedBackend: requestedBackend,
            effectiveBackend: effectiveBackend,
            aneModelAvailable: aneAvailable,
            aneModelStatus: aneStatus,
            zoneCoverageFraction: zoneCoverage,
            stageTimingsMs: [
                "smartZones": smartZonesMs,
                "sz_subject": szSubjectMs,
                "sz_classify": szClassifyMs,
                "sz_lcdDup": szLcdDupMs,
                "zoneEval": zoneEvalMs,
                "aneContext": aneContextMaps?.elapsedMs ?? 0,
                "protectionMaps": totalProtMs,
                "tangentAndDefocus": totalTanDefMs,
                "hairDetector": totalHairMs,
                "topHatAndZ": totalTopHatMs,
                "specialized": totalSpecMs,
                "spec_material": totalSpecMatMs,
                "spec_bokeh": totalSpecBokehMs,
                "spec_smudge": totalSpecSmudgeMs,
                "aneSegmentation": totalANEMs,
                "ane_features": totalANEFeaturesMs,
                "ane_predict": totalANEPredictMs,
                "fusionAndCCL": totalFusionMs,
                "fusion_aneHyst": totalFusionAneHystMs,
                "fusion_passA": totalFusionPassAMs,
                "fusion_hcGrow": totalFusionHcGrowMs,
                "fusion_passB": totalFusionPassBMs,
                "fusion_ccl": totalFusionCclMs,
                "fusion_quantCache": totalFusionQuantCacheMs,
                "finalizeAndRefine": finalizeMs,
                "total": totalMs
            ],
            rawProposalCount: merged.count,
            keptCandidateCount: finalized.count,
            suppressedByZoneCount: totalSuppressedZone,
            suppressedByProtectCount: totalSuppressedProtect
        )

        return buildResult(
            width: width,
            height: height,
            candidates: finalized,
            protectionMaps: globalMaps,
            diagnostics: diag,
            probabilityCache: mergedProbCache,
            cachedCandidates: refinedPool
        )
    }

    /// Runs Stage 1 High-Recall Proposal Mode and extracts `[8, 64, 64]` dual-scale patches
    /// and 16 normalized classical features for every proposal (used by CLI / ANE trainer).
    public static func extractProposalPatches(
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings? = nil,
        maxProposalsPerTile: Int = defaultMaxProposalsPerTile
    ) async throws -> [ProposalDumpItem] {
        try Task.checkCancellation()

        var effectiveSettings = settings ?? profile.defaultSettings
        effectiveSettings.useANECascade = true

        let width = buffer.width
        let height = buffer.height
        guard width > 0, height > 0 else { return [] }

        let rawProposals: [TileCandidate]
        if width * height <= singleTileMaxPixels {
            let fullRect = PixelRect(x: 0, y: 0, width: width, height: height)
            let tileOut = try detectInTile(
                buffer: buffer,
                tileRect: fullRect,
                coreRect: fullRect,
                profile: profile,
                settings: effectiveSettings,
                retainProtectionMaps: false,
                highRecallMode: true,
                maxProposalsPerTile: maxProposalsPerTile
            )
            rawProposals = tileOut.candidates
        } else {
            var collected: [TileCandidate] = []
            var y = 0
            while y < height {
                var x = 0
                let coreH = min(tileCoreSize, height - y)
                while x < width {
                    try Task.checkCancellation()
                    let coreW = min(tileCoreSize, width - x)
                    let coreRect = PixelRect(x: x, y: y, width: coreW, height: coreH)
                    let tileRect = coreRect.expanded(by: tileOverlap, clampedToWidth: width, height: height)
                    let tileOut = try detectInTile(
                        buffer: buffer,
                        tileRect: tileRect,
                        coreRect: coreRect,
                        profile: profile,
                        settings: effectiveSettings,
                        retainProtectionMaps: false,
                        highRecallMode: true,
                        maxProposalsPerTile: maxProposalsPerTile
                    )
                    collected.append(contentsOf: tileOut.candidates)
                    x += tileCoreSize
                }
                y += tileCoreSize
            }
            rawProposals = mergeSeamTouchingCandidates(
                collected,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
        }

        var items: [ProposalDumpItem] = []
        items.reserveCapacity(rawProposals.count)
        for (idx, item) in rawProposals.enumerated() {
            try Task.checkCancellation()
            guard item.area >= effectiveSettings.minDefectArea && item.area <= effectiveSettings.maxDefectArea else {
                continue
            }
            let eval = evaluateTileCandidate(
                item,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
            let patch = DustPatchClassifier.extractDualScalePatch(
                from: buffer,
                bounds: eval.clampedBounds,
                localMask: item.localMask
            )
            items.append(ProposalDumpItem(
                candidateIndex: idx,
                bounds: eval.clampedBounds,
                area: item.area,
                stage1Type: eval.defectType,
                features: eval.features,
                patch8x64x64: patch,
                stage1Confidence: eval.stage1Confidence,
                stage1SemanticGuess: DustPatchClassifier.semanticClass(from: eval.defectType),
                localMask: item.localMask
            ))
        }
        return items
    }

    // MARK: - Internal Tile Structures & Pipeline

    private struct TileCandidate: Sendable {
        var bounds: PixelRect
        var localMask: BitMask
        var area: Int
        var brightVotes: Int
        var darkVotes: Int
        var hairVotes: Int
        var smudgeVotes: Int
        var sumZ: Float
        var maxZ: Float
        var sumEdge: Float
        var sumEdgeBand16: Float
        var sumEdgeTanX: Float
        var sumEdgeTanY: Float
        var sumText: Float
        var sumTexture: Float
        var sumSpecular: Float
        var sumCrossTexture: Float
        var sumRawContrast: Float
        var sumChromaContrast: Float
        var sumBilateralSym: Float
        var sumBgNoise: Float
        var sumTexTanX: Float
        var sumTexTanY: Float
        var touchesInternalSeam: Bool
        var sumAneProtect: Float = 0
        var maxAneProtect: Float = 0
        var sumAneDefect: Float = 0
        var maxAneDefect: Float = 0
        var aneSeedVotes: Int = 0
        var aneActiveVotes: Int = 0
        var sumAneActive: Float = 0
        var aneBrightVotes: Int = 0
        var aneDarkVotes: Int = 0
        var aneHairVotes: Int = 0
        var compactTangentVotes: Int = 0
        var sumTangentZ: Float = 0
        var maxTangentZ: Float = 0
        var defocusUncertainVotes: Int = 0
        var defocusConfirmedVotes: Int = 0
        var smudgeVerifiedVotes: Int = 0
        var smudgeConfirmedVotes: Int = 0
        var isIsolatedDarkHairRescue: Bool = false
    }

    private struct TileDetectionOutput: Sendable {
        let candidates: [TileCandidate]
        let protectionMaps: ProtectionMapSet?
        let defocusMap: DefocusMapResult?
        let quantizedTileCache: QuantizedProbabilityCache?
        let protectionMapsMs: Double
        let tangentAndDefocusMs: Double
        let specializedMs: Double
        let specMatMs: Double
        let specBokehMs: Double
        let specSmudgeMs: Double
        let hairMs: Double
        let topHatMs: Double
        let aneMs: Double
        let aneFeaturesMs: Double
        let anePredictMs: Double
        let fusionAndCCLMs: Double
        let fusionAneHystMs: Double
        let fusionPassAMs: Double
        let fusionHcGrowMs: Double
        let fusionPassBMs: Double
        let fusionCclMs: Double
        let fusionQuantCacheMs: Double
        let suppressedZoneCount: Int
        let suppressedProtectCount: Int
    }

    private static func detectInTile(
        buffer: ImageBuffer16,
        tileRect: PixelRect,
        coreRect: PixelRect,
        profile: MaterialProfile,
        settings: RetouchSettings,
        zones: [RetouchZone] = [],
        backend: DetectorBackend = .classicalPhysics,
        aneContextMaps: DualScaleContextMaps? = nil,
        retainProtectionMaps: Bool,
        highRecallMode: Bool,
        maxProposalsPerTile: Int
    ) throws -> TileDetectionOutput {
        try Task.checkCancellation()

        let w = tileRect.width
        let h = tileRect.height
        let count = w * h
        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let hasZoneConstraints = !zones.isEmpty && (settings.useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })

        let effectiveZone = ZoneMaskCombiner.effectiveMask(
            for: tileRect,
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )
        let explicitProtect = ZoneMaskCombiner.protectMask(
            for: tileRect,
            imageSize: imageSize,
            zones: zones
        )

        let coreLocalX0 = coreRect.x - tileRect.x
        let coreLocalY0 = coreRect.y - tileRect.y
        let cw = coreRect.width
        let ch = coreRect.height
        let coreCount = cw * ch

        var coreHasAllowed = !hasZoneConstraints
        if hasZoneConstraints {
            outerZoneCheck: for cy in 0..<ch {
                let row = (coreLocalY0 + cy) * w + coreLocalX0
                for cx in 0..<cw {
                    if effectiveZone[row + cx] != 0 {
                        coreHasAllowed = true
                        break outerZoneCheck
                    }
                }
            }
        }
        guard coreHasAllowed else {
            return TileDetectionOutput(
                candidates: [],
                protectionMaps: nil,
                defocusMap: nil,
                quantizedTileCache: nil,
                protectionMapsMs: 0,
                tangentAndDefocusMs: 0,
                specializedMs: 0,
                specMatMs: 0,
                specBokehMs: 0,
                specSmudgeMs: 0,
                hairMs: 0,
                topHatMs: 0,
                aneMs: 0,
                aneFeaturesMs: 0,
                anePredictMs: 0,
                fusionAndCCLMs: 0,
                fusionAneHystMs: 0,
                fusionPassAMs: 0,
                fusionHcGrowMs: 0,
                fusionPassBMs: 0,
                fusionCclMs: 0,
                fusionQuantCacheMs: 0,
                suppressedZoneCount: coreCount,
                suppressedProtectCount: 0
            )
        }

        let tileROI = buffer.extractFloat32ROI(rect: tileRect)
        let luma = MorphologyEngine.extractLuminance(from: tileROI)
        let chroma = MorphologyEngine.extractChroma(from: tileROI)
        let (lStar, labA, labB) = LocalTangentField.computeCIELab(roi: tileROI)

        try Task.checkCancellation()
        let protStart = CFAbsoluteTimeGetCurrent()
        let maps = ProtectionMaps.compute(
            luma: luma,
            chroma: chroma,
            width: w,
            height: h,
            settings: settings
        )
        let protectionMapsMs = (CFAbsoluteTimeGetCurrent() - protStart) * 1000.0
        let tanDefStart = CFAbsoluteTimeGetCurrent()
        let tangentField = LocalTangentField.compute(
            lStar: lStar,
            width: w,
            height: h,
            sigmaGrad: 0.9,
            sigmaInt: 2.2,
            suppressStepEdges: true
        )
        let defocusMap = DefocusMap.estimateScale(
            luma: lStar,
            width: w,
            height: h,
            inclusionMask: effectiveZone,
            rect: tileRect
        )
        let tangentAndDefocusMs = (CFAbsoluteTimeGetCurrent() - tanDefStart) * 1000.0

        // Optional Dense ANE semantic probabilities for .hybrid fusion (with shared 0.5x context)
        let aneMaps: DenseANEProbabilityMaps?
        let aneElapsedMs: Double
        if backend == .hybrid {
            let t0 = CFAbsoluteTimeGetCurrent()
            aneMaps = try DustSegANEDetector.shared.predictMaps(
                in: buffer,
                roiRect: tileRect,
                zones: zones,
                useZoneMasking: settings.useZoneMasking,
                precomputedLStar: lStar,
                precomputedROI: tileROI,
                precomputedEffectiveZone: effectiveZone,
                contextMaps: aneContextMaps,
                defocusLiftStrength: settings.defocusDustSensitivity
            )
            aneElapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        } else {
            aneMaps = nil
            aneElapsedMs = 0.0
        }

        // Universal multi-material + out-of-focus 16-bit detectors in CIE L*
        let specStart = CFAbsoluteTimeGetCurrent()
        let specOut = runSpecializedDetectorsForTile(
            lStar: lStar,
            labA: labA,
            labB: labB,
            tangentField: tangentField,
            defocusMap: defocusMap,
            width: w,
            height: h,
            tileRect: tileRect,
            effectiveZone: effectiveZone,
            explicitProtect: explicitProtect,
            textShield: maps.textShield,
            edgeShield: maps.edgeShield,
            edgeBand16: maps.edgeBand16,
            specularShield: maps.specularShield,
            textureShield: maps.textureShield,
            profile: profile,
            settings: settings,
            zones: zones
        )
        let specElapsedMs = (CFAbsoluteTimeGetCurrent() - specStart) * 1000.0

        let analysisLuma: [Float]
        if settings.preservePeriodicRidges {
            analysisLuma = ProtectionMaps.destripePeriodicTexture(luma: luma, width: w, height: h, maps: maps)
        } else {
            analysisLuma = luma
        }
        let hfNoise = HairDetector.estimateHighFreqNoise(luma: analysisLuma, width: w, height: h)
        // Erode high-freq noise over r=18 so internal particulate grain of 15-35px dust specks
        // does not inflate the surrounding background noise estimate.
        let bgNoise = MorphologyEngine.erode(hfNoise, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

        try Task.checkCancellation()
        let hairStart = CFAbsoluteTimeGetCurrent()
        let effectiveHairSens = highRecallMode ? max(0.72, min(1.0, settings.hairSensitivity + 0.12)) : settings.hairSensitivity
        let hairScales = (max(buffer.width, buffer.height) >= 2048 || highRecallMode || settings.hairSensitivity >= 0.40 || (max(buffer.width, buffer.height) >= 1024 && settings.defocusDustSensitivity >= 0.45))
            ? HairDetector.extendedScales
            : HairDetector.standardScales
        let hair = HairDetector.detect(
            luma: analysisLuma,
            width: w,
            height: h,
            scales: hairScales,
            sensitivity: effectiveHairSens,
            localNoiseSigma: bgNoise,
            highRecall: highRecallMode
        )
        let hairMs = (CFAbsoluteTimeGetCurrent() - hairStart) * 1000.0

        try Task.checkCancellation()
        let topHatStart = CFAbsoluteTimeGetCurrent()

        // Multi-scale White & Black Top-Hat on destriped luma for bright/dark dust (scoped to free temp buffers)
        let enableCoarseRescue = highRecallMode || (aneMaps != nil && settings.defocusDustSensitivity >= 0.40)
        final class TopHatSlot: @unchecked Sendable { var value: [Float] = [] }
        let (wthMax, bthMax, wth4, bthSmall): ([Float], [Float], [Float], [Float]) = {
            let radii: [Int] = highRecallMode ? [4, 10, 18, 26] : [4, 10, 18]
            let nMaps = radii.count * 2
            let slots = (0..<nMaps).map { _ in TopHatSlot() }
            if count >= 65_536 {
                DispatchQueue.concurrentPerform(iterations: nMaps) { idx in
                    let isBlack = idx >= radii.count
                    let r = radii[idx % radii.count]
                    slots[idx].value = isBlack
                        ? MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: r, usePyramidForLargeRadii: false)
                        : MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: r, usePyramidForLargeRadii: false)
                }
            } else {
                for idx in 0..<nMaps {
                    let isBlack = idx >= radii.count
                    let r = radii[idx % radii.count]
                    slots[idx].value = isBlack
                        ? MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: r, usePyramidForLargeRadii: false)
                        : MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: r, usePyramidForLargeRadii: false)
                }
            }

            let w4 = slots[0].value
            let wth10 = slots[1].value
            let wth18 = slots[2].value
            let bth4 = slots[radii.count].value
            let bth10 = slots[radii.count + 1].value
            let bth18 = slots[radii.count + 2].value

            var wm = [Float](repeating: 0, count: count)
            var bm = [Float](repeating: 0, count: count)
            var bs = highRecallMode ? [Float](repeating: 0, count: count) : []
            if highRecallMode {
                let wth26 = slots[3].value
                let bth26 = slots[7].value
                for i in 0..<count {
                    wm[i] = max(max(w4[i], wth10[i]), max(wth18[i], wth26[i]))
                    bm[i] = max(max(bth4[i], bth10[i]), max(bth18[i], bth26[i]))
                    bs[i] = max(bth4[i], bth10[i])
                }
            } else {
                for i in 0..<count {
                    wm[i] = max(w4[i], max(wth10[i], wth18[i]))
                    bm[i] = max(bth4[i], max(bth10[i], bth18[i]))
                }
            }
            return (wm, bm, highRecallMode ? [] : w4, bs)
        }()

        final class ZChromaSlot: @unchecked Sendable { var value: ([Float], [UInt8], [Float])? }
        @Sendable func computeChromaTuple() -> ([Float], [UInt8], [Float]) {
            let wthA4 = MorphologyEngine.whiteTopHat(labA, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let bthA4 = MorphologyEngine.blackTopHat(labA, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let wthB4 = MorphologyEngine.whiteTopHat(labB, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let bthB4 = MorphologyEngine.blackTopHat(labB, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)

            let dA = MorphologyEngine.downsample2xMean(labA, width: w, height: h)
            let dB = MorphologyEngine.downsample2xMean(labB, width: w, height: h)
            let wA14d = MorphologyEngine.whiteTopHat(dA.data, width: dA.width, height: dA.height, radius: 7, usePyramidForLargeRadii: false)
            let bA14d = MorphologyEngine.blackTopHat(dA.data, width: dA.width, height: dA.height, radius: 7, usePyramidForLargeRadii: false)
            let wB14d = MorphologyEngine.whiteTopHat(dB.data, width: dB.width, height: dB.height, radius: 7, usePyramidForLargeRadii: false)
            let bB14d = MorphologyEngine.blackTopHat(dB.data, width: dB.width, height: dB.height, radius: 7, usePyramidForLargeRadii: false)

            var cAnom = [Float](repeating: 0, count: count)
            var cDom = [UInt8](repeating: 0, count: count)
            let dw = dA.width
            let dh = dA.height
            for y in 0..<h {
                let dy = min(y >> 1, dh - 1)
                let dRow = dy * dw
                let row = y * w
                for x in 0..<w {
                    let i = row + x
                    let di = dRow + min(x >> 1, dw - 1)
                    let pa = max(wthA4[i], wA14d[di])
                    let na = max(bthA4[i], bA14d[di])
                    let pb = max(wthB4[i], wB14d[di])
                    let nb = max(bthB4[i], bB14d[di])
                    let ma = max(pa, na)
                    let mb = max(pb, nb)
                    cAnom[i] = hypot(ma, mb)
                    if ma >= mb {
                        cDom[i] = (pa >= na) ? 0 : 1
                    } else {
                        cDom[i] = (pb >= nb) ? 2 : 3
                    }
                }
            }
            let chromaHf = HairDetector.estimateHighFreqNoise(luma: cAnom, width: w, height: h)
            let chromaBgNoise = MorphologyEngine.erode(chromaHf, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)
            let zC = robustZWithNoiseCap(cAnom, hfNoise: chromaBgNoise, edgeShield: nil, width: w, height: h, windowRadius: 48, sigmaFloor: 0.012)
            return (cAnom, cDom, zC)
        }

        let zWhite: [Float]
        let zBlack: [Float]
        let chromaAnomaly: [Float]
        let chromaDomChannel: [UInt8]
        let zChroma: [Float]
        let zDir: [Float]

        if count >= 65_536 {
            let zwSlot = TopHatSlot()
            let zbSlot = TopHatSlot()
            let zdSlot = TopHatSlot()
            let zcSlot = ZChromaSlot()
            let iterCount = settings.preservePeriodicRidges ? 4 : 3
            DispatchQueue.concurrentPerform(iterations: iterCount) { idx in
                switch idx {
                case 0:
                    zwSlot.value = robustZWithNoiseCap(
                        wthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h,
                        windowRadius: 48, sigmaFloor: 0.0038, minNoiseCap: highRecallMode ? 0.0085 : nil
                    )
                case 1:
                    zbSlot.value = robustZWithNoiseCap(
                        bthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h,
                        windowRadius: 48, sigmaFloor: 0.0038, minNoiseCap: highRecallMode ? 0.0085 : nil
                    )
                case 2:
                    zcSlot.value = computeChromaTuple()
                default:
                    zdSlot.value = robustZWithNoiseCap(
                        maps.directionalResidual, hfNoise: bgNoise, edgeShield: nil,
                        width: w, height: h, windowRadius: 36, sigmaFloor: 0.0040
                    )
                }
            }
            zWhite = zwSlot.value
            zBlack = zbSlot.value
            (chromaAnomaly, chromaDomChannel, zChroma) = zcSlot.value!
            zDir = settings.preservePeriodicRidges ? zdSlot.value : []
        } else {
            zWhite = robustZWithNoiseCap(
                wthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h,
                windowRadius: 48, sigmaFloor: 0.0038, minNoiseCap: highRecallMode ? 0.0085 : nil
            )
            zBlack = robustZWithNoiseCap(
                bthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h,
                windowRadius: 48, sigmaFloor: 0.0038, minNoiseCap: highRecallMode ? 0.0085 : nil
            )
            (chromaAnomaly, chromaDomChannel, zChroma) = computeChromaTuple()
            if settings.preservePeriodicRidges {
                zDir = robustZWithNoiseCap(maps.directionalResidual, hfNoise: bgNoise, edgeShield: nil, width: w, height: h, windowRadius: 36, sigmaFloor: 0.0040)
            } else {
                zDir = []
            }
        }

        // Smudge cue (large low-contrast soft region; .hybrid uses SpecializedDetectors.detectSmudges via isVerifiedSmudge)
        let zSmudge: [Float]
        let smudgeResp: [Float]
        let smudgeBrightMap: [Bool]
        let smudgeTextZone: [Float]
        if settings.smudgeSensitivity > 0.05 && aneMaps == nil {
            let wSm = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 32, usePyramidForLargeRadii: true)
            let bSm = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 32, usePyramidForLargeRadii: true)
            var resp = [Float](repeating: 0, count: count)
            var isBr = [Bool](repeating: false, count: count)
            for i in 0..<count {
                if wSm[i] >= bSm[i] {
                    resp[i] = wSm[i]
                    isBr[i] = true
                } else {
                    resp[i] = bSm[i]
                    isBr[i] = false
                }
            }
            smudgeResp = resp
            smudgeBrightMap = isBr
            zSmudge = robustZWithNoiseCap(resp, hfNoise: bgNoise, edgeShield: maps.edgeShield, width: w, height: h, windowRadius: 64, sigmaFloor: 0.0048)
            smudgeTextZone = MorphologyEngine.dilate(maps.textShield, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)
        } else {
            smudgeResp = []
            smudgeBrightMap = []
            zSmudge = []
            smudgeTextZone = []
        }

        try Task.checkCancellation()
        let topHatMs = (CFAbsoluteTimeGetCurrent() - topHatStart) * 1000.0
        let fusionStart = CFAbsoluteTimeGetCurrent()

        var fgMask = BitMask(width: cw, height: ch)
        var pixelRole = [UInt8](repeating: 0, count: coreCount) // bitmask: 1=bright, 2=dark, 4=hair, 8=smudge
        var pixelZ = [Float](repeating: 0, count: coreCount)
        var pixelContrast = [Float](repeating: 0, count: coreCount)
        var suppressedZoneCount = 0
        var suppressedProtectCount = 0

        let sens = min(max(settings.sensitivity, 0.0), 1.0)
        let zDustThresh: Float = highRecallMode
            ? min(2.45, max(1.90, settings.minContrastSigma * (0.95 - 0.38 * sens)))
            : max(2.2, settings.minContrastSigma * (1.25 - 0.45 * sens))
        let zSmudgeThresh: Float = highRecallMode
            ? min(2.45, max(1.90, settings.minContrastSigma * (0.85 - 0.38 * settings.smudgeSensitivity)))
            : max(2.3, settings.minContrastSigma * (1.05 - 0.45 * settings.smudgeSensitivity))
        let zChromaThresh: Float = highRecallMode
            ? max(2.1, zDustThresh)
            : max(3.0, zDustThresh + 0.5)
        let edgeGate: Float = highRecallMode ? 0.68 : 0.42
        let textGate: Float = highRecallMode ? 0.88 : 0.42
        let hardEdgeGate: Float = highRecallMode ? 0.82 : 0.65
        let hairEdgeGate: Float = highRecallMode ? 0.45 : 0.24
        let hairShieldGate: Float = highRecallMode ? 0.52 : 0.30
        let hairTextGate: Float = highRecallMode ? 0.85 : 0.65
        let dustScales: [Float] = highRecallMode ? [5.0, 11.0, 19.0, 28.0, 38.0, 48.0] : [5.0, 11.0, 19.0, 28.0, 38.0]
        let hasDir = !zDir.isEmpty
        let hasSmudge = !zSmudge.isEmpty
        let textProtScale = max(0.5, settings.textProtectionStrength / 0.75)
        let aneThresholds = aneMaps != nil ? DustSegANEDetector.hysteresisThresholds(for: settings) : nil
        let anePixelProtectGate: Float = max(0.55, 0.72 - 0.12 * settings.textProtectionStrength)

        let hasDigitProtect = !specOut.digitProtectMask.isEmpty
        let hasSpecBright = !specOut.brightDust.isEmpty
        let hasSpecDark = !specOut.darkDust.isEmpty
        let hasSpecHair = !specOut.hair.isEmpty
        let hasSpecDefocusUncertain = !specOut.defocusUncertain.isEmpty
        let hasSpecSmudgeConf = !specOut.smudgeMask.isEmpty
        let hasSpecSmudgeUnc = !specOut.smudgeUncertainMask.isEmpty
        let hasAnySpecSmudge = hasSpecSmudgeConf || hasSpecSmudgeUnc
        let hasAnySpecMask = hasSpecBright || hasSpecDark || hasSpecHair || hasSpecDefocusUncertain
        let hasBrightHairMask = settings.dustLightDetection && !hair.brightHairMask.isEmpty
        let hasDarkHairMask = settings.dustDarkDetection && !hair.darkHairMask.isEmpty
        let allowCurvedDarkHairPre = settings.hairSensitivity > 0.05 && settings.dustDarkDetection

        // Full 8-connected ANE hysteresis flood-fill over coreRect matching DustSegANEDetector.extractCandidates
        let aneHystStart = CFAbsoluteTimeGetCurrent()
        var aneHystType = [UInt8]()
        if let aMaps = aneMaps, let thresh = aneThresholds {
            aneHystType = [UInt8](repeating: 0, count: coreCount)
            var aneCandType = [UInt8](repeating: 0, count: coreCount)
            var aneQueue: [Int] = []
            aneQueue.reserveCapacity(1024)

            let lightDet = settings.dustLightDetection
            let darkDet = settings.dustDarkDetection
            effectiveZone.withUnsafeBufferPointer { zPtr in
                aMaps.protect.withUnsafeBufferPointer { pPtr in
                    aMaps.brightDust.withUnsafeBufferPointer { bPtr in
                        aMaps.darkDust.withUnsafeBufferPointer { dPtr in
                            aMaps.hair.withUnsafeBufferPointer { hPtr in
                                aneCandType.withUnsafeMutableBufferPointer { candPtr in
                                    aneHystType.withUnsafeMutableBufferPointer { hystPtr in
                                        guard let zp = zPtr.baseAddress, let pp = pPtr.baseAddress,
                                              let bp = bPtr.baseAddress, let dp = dPtr.baseAddress,
                                              let hp = hPtr.baseAddress, let cp = candPtr.baseAddress,
                                              let hy = hystPtr.baseAddress else { return }

                                        for cy in 0..<ch {
                                            let ty = coreLocalY0 + cy
                                            let tileRow = ty * w
                                            let coreRow = cy * cw
                                            for cx in 0..<cw {
                                                let tx = coreLocalX0 + cx
                                                let tIdx = tileRow + tx
                                                guard zp[tIdx] != 0, pp[tIdx] < anePixelProtectGate else { continue }
                                                if hasDigitProtect && specOut.digitProtectMask[tx, ty] { continue }

                                                let pB = lightDet ? bp[tIdx] : 0.0
                                                let pD = darkDet ? dp[tIdx] : 0.0
                                                let pH = hp[tIdx]
                                                let maxDef = max(pB, max(pD, pH))
                                                let isHairDom = (pH >= pB && pH >= pD)
                                                let minGrow = isHairDom ? thresh.hairGrowThresh : thresh.growThresh
                                                guard maxDef >= minGrow else { continue }

                                                let cIdx = coreRow + cx
                                                let cls: UInt8 = isHairDom ? 3 : (pB >= pD ? 1 : 2)
                                                cp[cIdx] = cls
                                                let minSeed = isHairDom ? thresh.hairSeedThresh : thresh.seedThresh
                                                if maxDef >= minSeed {
                                                    hy[cIdx] = cls
                                                    aneQueue.append(cIdx)
                                                }
                                            }
                                        }

                                        var qHead = 0
                                        while qHead < aneQueue.count {
                                            let cur = aneQueue[qHead]
                                            qHead += 1
                                            let cx = cur % cw
                                            let cy = cur / cw
                                            for dy in -1...1 {
                                                let ny = cy + dy
                                                guard ny >= 0, ny < ch else { continue }
                                                for dx in -1...1 where (dx != 0 || dy != 0) {
                                                    let nx = cx + dx
                                                    guard nx >= 0, nx < cw else { continue }
                                                    let nIdx = ny * cw + nx
                                                    if hy[nIdx] == 0 && cp[nIdx] != 0 {
                                                        hy[nIdx] = cp[nIdx]
                                                        aneQueue.append(nIdx)
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let fusionAneHystMs = (CFAbsoluteTimeGetCurrent() - aneHystStart) * 1000.0
        let passAStart = CFAbsoluteTimeGetCurrent()
        var pbMinX = w
        var pbMinY = h
        var pbMaxX = -1
        var pbMaxY = -1
        let isHybridPass = (aneMaps != nil)
        let aneProtSlice = aneMaps?.protect ?? []
        let aneBrightSlice = aneMaps?.brightDust ?? []
        let aneDarkSlice = aneMaps?.darkDust ?? []
        let aneHairSlice = aneMaps?.hair ?? []

        effectiveZone.withUnsafeBufferPointer { ezPtr in
            explicitProtect.withUnsafeBufferPointer { epPtr in
                maps.edgeShield.withUnsafeBufferPointer { esPtr in
                    maps.textShield.withUnsafeBufferPointer { tsPtr in
                        maps.specularShield.withUnsafeBufferPointer { ssPtr in
                            maps.textureShield.withUnsafeBufferPointer { xsPtr in
                                maps.edgeBand16.withUnsafeBufferPointer { ebPtr in
                                    bgNoise.withUnsafeBufferPointer { bnPtr in
                                        analysisLuma.withUnsafeBufferPointer { alPtr in
                                            zWhite.withUnsafeBufferPointer { zwPtr in
                                                wthMax.withUnsafeBufferPointer { wmPtr in
                                                    zBlack.withUnsafeBufferPointer { zbPtr in
                                                        bthMax.withUnsafeBufferPointer { bmPtr in
                                                            zChroma.withUnsafeBufferPointer { zcPtr in
                                                                chromaAnomaly.withUnsafeBufferPointer { caPtr in
                                                                    guard let ez = ezPtr.baseAddress, let ep = epPtr.baseAddress,
                                                                          let es = esPtr.baseAddress, let ts = tsPtr.baseAddress,
                                                                          let ss = ssPtr.baseAddress, let xs = xsPtr.baseAddress,
                                                                          let eb = ebPtr.baseAddress, let bn = bnPtr.baseAddress,
                                                                          let al = alPtr.baseAddress, let zw = zwPtr.baseAddress,
                                                                          let wm = wmPtr.baseAddress, let zb = zbPtr.baseAddress,
                                                                          let bm = bmPtr.baseAddress, let zc = zcPtr.baseAddress,
                                                                          let ca = caPtr.baseAddress else { return }

                                                                    for cy in 0..<ch {
                                                                        let ty = coreLocalY0 + cy
                                                                        let tileRow = ty * w
                                                                        let coreRow = cy * cw

                                                                        for cx in 0..<cw {
                                                                            let tx = coreLocalX0 + cx
                                                                            let tIdx = tileRow + tx
                                                                            let cIdx = coreRow + cx

                                                                            if ez[tIdx] == 0 {
                                                                                if ep[tIdx] != 0 {
                                                                                    suppressedProtectCount += 1
                                                                                } else {
                                                                                    suppressedZoneCount += 1
                                                                                }
                                                                                continue
                                                                            }
                                                                            if hasDigitProtect && specOut.digitProtectMask[tx, ty] {
                                                                                suppressedProtectCount += 1
                                                                                continue
                                                                            }

                                                                            let aneProt = isHybridPass ? aneProtSlice[tIdx] : 0.0
                                                                            let aneBright = (isHybridPass && settings.dustLightDetection) ? aneBrightSlice[tIdx] : 0.0
                                                                            let aneDark = (isHybridPass && settings.dustDarkDetection) ? aneDarkSlice[tIdx] : 0.0
                                                                            let aneHair = isHybridPass ? aneHairSlice[tIdx] : 0.0

                                                                            // Fast lossless .hybrid pre-filter BEFORE reading extra shield arrays or running 32-tap baseline checks.
                                                                            if isHybridPass {
                                                                                if !highRecallMode && aneProt < 0.22 && (aneBright >= 0.24 || aneDark >= 0.24) {
                                                                                    if tx < pbMinX { pbMinX = tx }
                                                                                    if tx > pbMaxX { pbMaxX = tx }
                                                                                    if ty < pbMinY { pbMinY = ty }
                                                                                    if ty > pbMaxY { pbMaxY = ty }
                                                                                }
                                                                                let hystCls = aneHystType[cIdx]
                                                                                if hystCls == 0 {
                                                                                    let canPassSpec = hasAnySpecMask && (
                                                                                        (hasSpecBright && specOut.brightDust[tx, ty]) ||
                                                                                        (hasSpecDark && specOut.darkDust[tx, ty]) ||
                                                                                        (hasSpecHair && specOut.hair[tx, ty]) ||
                                                                                        (hasSpecDefocusUncertain && specOut.defocusUncertain[tx, ty])
                                                                                    )
                                                                                    let canPassSmudge = hasAnySpecSmudge
                                                                                        && ((hasSpecSmudgeConf && specOut.smudgeMask[tx, ty]) || (hasSpecSmudgeUnc && specOut.smudgeUncertainMask[tx, ty]))
                                                                                        && aneProt < 0.28
                                                                                        && es[tIdx] < 0.12 && eb[tIdx] < 0.16
                                                                                        && ts[tIdx] < 0.12 && xs[tIdx] < 0.18
                                                                                        && ss[tIdx] < 0.16
                                                                                    let aneDef = max(aneBright, max(aneDark, aneHair))
                                                                                    if !canPassSpec && !canPassSmudge {
                                                                                        if aneDef < 0.16 {
                                                                                            // Only isUltraCleanCompact / isUltraCleanHair can pass without ANE support
                                                                                            guard bn[tIdx] < 0.002 && ts[tIdx] < 0.12 && es[tIdx] < 0.20 else { continue }
                                                                                            let hasUltraCleanCue =
                                                                                                (settings.dustLightDetection && zw[tIdx] >= 5.5 && wm[tIdx] >= 0.12) ||
                                                                                                (settings.dustDarkDetection && zb[tIdx] >= 5.5 && (bm[tIdx] >= 0.12 || (al[tIdx] < 0.10 && bm[tIdx] >= 0.035))) ||
                                                                                                (zc[tIdx] >= 5.5 && ca[tIdx] >= 0.18) ||
                                                                                                (hasBrightHairMask && hair.brightHairMask[tx, ty]) ||
                                                                                                (hasDarkHairMask && hair.darkHairMask[tx, ty])
                                                                                            guard hasUltraCleanCue else { continue }
                                                                                        } else {
                                                                                            let canPassUltraClean = bn[tIdx] < 0.002 && ts[tIdx] < 0.12 && es[tIdx] < 0.20
                                                                                            let canPassZeroShield = bn[tIdx] < 0.045 && es[tIdx] < 0.05
                                                                                                && ts[tIdx] < 0.05 && xs[tIdx] < 0.05 && aneProt < 0.35
                                                                                            let aneMaxDust = max(aneBright, aneDark)
                                                                                            let canPassJointDust = aneMaxDust >= 0.36 && aneProt < 0.22
                                                                                                && es[tIdx] < 0.18 && eb[tIdx] < 0.22
                                                                                                && ts[tIdx] < 0.18 && xs[tIdx] < 0.25
                                                                                            let canPassJointHair = settings.hairSensitivity > 0.05 && aneHair >= 0.26 && aneProt < 0.25
                                                                                                && es[tIdx] < 0.25 && ts[tIdx] < 0.20
                                                                                            if !canPassUltraClean && !canPassZeroShield && !canPassJointDust && !canPassJointHair {
                                                                                                continue
                                                                                            }
                                                                                        }
                                                                                    }
                                                                                }
                                                                            }

                                                                            let edgePen = es[tIdx] * settings.edgeProtectionStrength
                                                                            let textPen = ts[tIdx] * textProtScale
                                                                            let specPen = ss[tIdx] * settings.specularHighlightProtection
                                                                            let texStrength = xs[tIdx]

                                                                            // Common hard shield reject for classical structural edges/bevels (never drop ANE-primary pixels here)
                                                                            if !isHybridPass && edgePen >= hardEdgeGate {
                                                                                continue
                                                                            }

                                                                            let texSuppression = settings.preservePeriodicRidges
                                                                                ? texStrength * settings.ridgeSuppressionStrength
                                                                                : 0.0
                                                                            let baseDustAmp: Float = highRecallMode
                                                                                ? (al[tIdx] < 0.14 ? 0.0065 : 0.009)
                                                                                : 0.014
                                                                            let texDustSlope: Float = highRecallMode ? 0.005 : 0.016
                                                                            let minDustAmp: Float = baseDustAmp + texDustSlope * texSuppression
                                                                            let minChromaAmp: Float = (highRecallMode ? 0.038 : 0.055) + 0.018 * texSuppression

                                                                            let inShieldZone = highRecallMode && (textPen >= 0.52 || edgePen >= 0.48)
                                                                            let localZDust = inShieldZone ? max(zDustThresh, 2.40) : zDustThresh
                                                                            let localAmpDust = inShieldZone ? max(minDustAmp, 0.018) : minDustAmp
                                                                            let localZDarkDust = (highRecallMode && textPen >= 0.52 && edgePen < 0.48) ? max(zDustThresh, 2.25) : localZDust
                                                                            let localAmpDarkDust = (highRecallMode && textPen >= 0.52 && edgePen < 0.48) ? max(minDustAmp, 0.012) : localAmpDust

                                                                            var role: UInt8 = 0
                                                                            var zBest: Float = 0
                                                                            var cBest: Float = 0

                                                                            // Bright dust (verified against 4-axis ramp-invariant baseline)
                                                                            let specBlockedBright = !highRecallMode
                                                                                && (specPen >= 0.30 || (ss[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                                                                                && wth4[tIdx] < 0.065
                                                                            if settings.dustLightDetection
                                                                                && edgePen < edgeGate
                                                                                && textPen < textGate
                                                                                && !specBlockedBright
                                                                                && zw[tIdx] >= localZDust
                                                                                && wm[tIdx] >= localAmpDust
                                                                                && passesSymmetricBaselineCheck(
                                                                                    luma: analysisLuma, width: w, height: h,
                                                                                    x: tx, y: ty, isBright: true,
                                                                                    scales: dustScales,
                                                                                    minContrast: localAmpDust * 0.55,
                                                                                    minRequiredAxes: 3
                                                                                )
                                                                            {
                                                                                role |= 1
                                                                                zBest = max(zBest, zw[tIdx])
                                                                                cBest = max(cBest, wm[tIdx])
                                                                            }

                                                                            // Dark dust (never suppressed by specular highlight shield)
                                                                            if settings.dustDarkDetection
                                                                                && edgePen < edgeGate
                                                                                && textPen < textGate
                                                                                && zb[tIdx] >= localZDarkDust
                                                                                && bm[tIdx] >= localAmpDarkDust
                                                                                && passesSymmetricBaselineCheck(
                                                                                    luma: analysisLuma, width: w, height: h,
                                                                                    x: tx, y: ty, isBright: false,
                                                                                    scales: dustScales,
                                                                                    minContrast: localAmpDarkDust * 0.55,
                                                                                    minRequiredAxes: 3
                                                                                )
                                                                            {
                                                                                role |= 2
                                                                                zBest = max(zBest, zb[tIdx])
                                                                                var darkContrast = bm[tIdx]
                                                                                if al[tIdx] < 0.10 && bn[tIdx] < 0.002 && es[tIdx] < 0.15 && ts[tIdx] < 0.15 {
                                                                                    let localBg = max(0.035, al[tIdx] + bm[tIdx])
                                                                                    darkContrast = max(darkContrast, 0.12 * (bm[tIdx] / localBg))
                                                                                }
                                                                                cBest = max(cBest, darkContrast)
                                                                            }

                                                                            // Opponent-chroma anomaly cue for colored lint/fibers matching background luminance
                                                                            if role == 0
                                                                                && edgePen < edgeGate
                                                                                && textPen < textGate
                                                                                && specPen < 0.40
                                                                                && zc[tIdx] >= zChromaThresh
                                                                                && ca[tIdx] >= minChromaAmp
                                                                            {
                                                                                let dom = chromaDomChannel[tIdx]
                                                                                let domField = (dom <= 1) ? labA : labB
                                                                                let domPos = (dom == 0 || dom == 2)
                                                                                if passesSymmetricBaselineCheck(
                                                                                    luma: domField, width: w, height: h,
                                                                                    x: tx, y: ty, isBright: domPos,
                                                                                    scales: [5.0, 11.0, 19.0, 28.0],
                                                                                    minContrast: minChromaAmp * 0.45,
                                                                                    minRequiredAxes: 3
                                                                                ) {
                                                                                    role |= (al[tIdx] >= 0.5 ? 2 : 1)
                                                                                    zBest = max(zBest, zc[tIdx])
                                                                                    cBest = max(cBest, ca[tIdx] * 0.65)
                                                                                }
                                                                            }

                                                                            // Curvilinear hair/lint
                                                                            let isBrightHair = hasBrightHairMask && hair.brightHairMask[tx, ty]
                                                                            let isDarkHair = hasDarkHairMask && hair.darkHairMask[tx, ty]
                                                                            if (isBrightHair || isDarkHair) && edgePen < hairEdgeGate && es[tIdx] < hairShieldGate && textPen < hairTextGate {
                                                                                let alignedWithTex = !highRecallMode && settings.preservePeriodicRidges
                                                                                    && maps.isAlignedWithTexture(
                                                                                        tx: hair.orientationX[tIdx],
                                                                                        ty: hair.orientationY[tIdx],
                                                                                        at: tIdx,
                                                                                        toleranceDegrees: 15.0,
                                                                                        minTextureShield: 0.35
                                                                                    )
                                                                                let alignedWithBevel = !highRecallMode && settings.edgeProtectionStrength >= 0.25
                                                                                    && maps.isAlignedWithEdge(
                                                                                        tx: hair.orientationX[tIdx],
                                                                                        ty: hair.orientationY[tIdx],
                                                                                        at: tIdx,
                                                                                        toleranceDegrees: 32.0,
                                                                                        minEdgeBand: 0.15
                                                                                    )
                                                                                let hairSpecBlocked = !highRecallMode && specPen >= 0.45 && ((isBrightHair && !isDarkHair) || ss[tIdx] >= 0.70)
                                                                                if !alignedWithTex && !alignedWithBevel && !hairSpecBlocked {
                                                                                    role |= 4
                                                                                    role |= (isBrightHair ? 1 : 2)
                                                                                    let hairZ = max(hair.ridgeStrength[tIdx], isBrightHair ? zw[tIdx] : zb[tIdx])
                                                                                    zBest = max(zBest, hairZ)
                                                                                    cBest = max(cBest, max(wm[tIdx], bm[tIdx]))
                                                                                }
                                                                            }

                                                                            // Semi-transparent smudge (classical top-hat + specialized multi-scale L*/Lab* detector)
                                                                            let smudgeMinAmp = (highRecallMode ? 0.010 : 0.013) + 0.010 * texSuppression
                                                                            let specSmudgeConf = hasSpecSmudgeConf && specOut.smudgeMask[tx, ty]
                                                                            let specSmudgeUnc = hasSpecSmudgeUnc && specOut.smudgeUncertainMask[tx, ty]
                                                                            if specSmudgeConf || specSmudgeUnc {
                                                                                let isBr = specOut.smudgeIsBrightMask[tx, ty]
                                                                                let polOK = isBr ? settings.dustLightDetection : settings.dustDarkDetection
                                                                                if polOK {
                                                                                    role |= 8
                                                                                    role |= (isBr ? 1 : 2)
                                                                                    zBest = max(zBest, specSmudgeConf ? 5.2 : 3.9)
                                                                                    cBest = max(cBest, max(0.036, max(hasSmudge ? smudgeResp[tIdx] : 0.0, ca[tIdx] * 0.6)))
                                                                                }
                                                                            }
                                                                            if hasSmudge
                                                                                && edgePen < (highRecallMode ? 0.50 : edgeGate)
                                                                                && eb[tIdx] < (highRecallMode ? 0.45 : 0.35)
                                                                                && zSmudge[tIdx] >= zSmudgeThresh
                                                                                && smudgeResp[tIdx] >= smudgeMinAmp
                                                                                && smudgeResp[tIdx] <= 0.25
                                                                                && specPen < (highRecallMode ? 0.30 : 0.22)
                                                                                && ss[tIdx] < (highRecallMode ? 0.30 : 0.22)
                                                                                && textPen < (highRecallMode ? 0.50 : 0.35)
                                                                                && smudgeTextZone[tIdx] < (highRecallMode ? 0.50 : 0.35)
                                                                            {
                                                                                let smudgeBright = smudgeBrightMap[tIdx]
                                                                                let smudgePolOK = smudgeBright ? settings.dustLightDetection : settings.dustDarkDetection
                                                                                if smudgePolOK && passesSymmetricBaselineCheck(
                                                                                    luma: analysisLuma, width: w, height: h,
                                                                                    x: tx, y: ty, isBright: smudgeBright,
                                                                                    scales: [22.0, 34.0, 48.0],
                                                                                    minContrast: smudgeMinAmp * 0.55,
                                                                                    minRequiredAxes: 3
                                                                                ) {
                                                                                    role |= 8
                                                                                    role |= (smudgeBright ? 1 : 2)
                                                                                    zBest = max(zBest, zSmudge[tIdx])
                                                                                    cBest = max(cBest, smudgeResp[tIdx])
                                                                                }
                                                                            }

                                                                            // Fuse material-specialized 16-bit detectors
                                                                            if hasSpecBright && specOut.brightDust[tx, ty] && settings.dustLightDetection && edgePen < edgeGate && textPen < textGate && !specBlockedBright {
                                                                                role |= 1
                                                                                let tz = tIdx < specOut.tangentZMap.count ? specOut.tangentZMap[tIdx] : 0.0
                                                                                let sz = max(zw[tIdx], max(zDustThresh + 0.6, max(tz, wm[tIdx] / max(bn[tIdx], 0.004))))
                                                                                zBest = max(zBest, sz)
                                                                                cBest = max(cBest, max(wm[tIdx], 0.055))
                                                                            }
                                                                            if hasSpecDark && specOut.darkDust[tx, ty] && settings.dustDarkDetection && edgePen < edgeGate && textPen < textGate {
                                                                                role |= 2
                                                                                let tz = tIdx < specOut.tangentZMap.count ? specOut.tangentZMap[tIdx] : 0.0
                                                                                let sz = max(zb[tIdx], max(zDustThresh + 0.6, max(tz, bm[tIdx] / max(bn[tIdx], 0.004))))
                                                                                zBest = max(zBest, sz)
                                                                                cBest = max(cBest, max(bm[tIdx], 0.043))
                                                                            }
                                                                            let specBlockedHair = !highRecallMode && specPen >= 0.45 && ss[tIdx] >= 0.70
                                                                            if hasSpecHair && specOut.hair[tx, ty] && edgePen < hairEdgeGate && textPen < hairTextGate && !specBlockedHair {
                                                                                role |= 4
                                                                                let isBr = wm[tIdx] >= bm[tIdx]
                                                                                if (isBr && settings.dustLightDetection) || (!isBr && settings.dustDarkDetection) {
                                                                                    role |= (isBr ? 1 : 2)
                                                                                    let amp = max(wm[tIdx], bm[tIdx])
                                                                                    zBest = max(zBest, max(zDustThresh + 0.8, amp / max(bn[tIdx], 0.004)))
                                                                                    cBest = max(cBest, max(amp, 0.025))
                                                                                }
                                                                            }
                                                                            if hasSpecDefocusUncertain
                                                                                && specOut.defocusUncertain[tx, ty]
                                                                                && ep[tIdx] == 0
                                                                                && es[tIdx] < 0.16
                                                                                && ts[tIdx] < 0.20
                                                                                && edgePen < edgeGate
                                                                                && textPen < textGate {
                                                                                let isBr = wm[tIdx] >= bm[tIdx]
                                                                                if (isBr && settings.dustLightDetection) || (!isBr && settings.dustDarkDetection) {
                                                                                    role |= (isBr ? 1 : 2)
                                                                                    zBest = max(zBest, 3.2)
                                                                                    cBest = max(cBest, max(0.024, max(wm[tIdx], bm[tIdx])))
                                                                                }
                                                                            }

                                                                            // Clean ANE-Primary .hybrid Fusion
                                                                            if isHybridPass {
                                                                                let aneDef = max(aneBright, max(aneDark, aneHair))
                                                                                let aneMaxDust = max(aneBright, aneDark)
                                                                                let dustPolZ = max(settings.dustLightDetection ? zw[tIdx] : 0.0,
                                                                                                   settings.dustDarkDetection ? zb[tIdx] : 0.0)
                                                                                let dustPolAmp = max(settings.dustLightDetection ? wm[tIdx] : 0.0,
                                                                                                     settings.dustDarkDetection ? bm[tIdx] : 0.0)
                                                                                let hystCls = aneHystType[cIdx]
                                                                                let aneActive = (hystCls != 0) && (ts[tIdx] < 0.65 || aneProt < 0.25)
                                                                                let isUltraCleanCompact = (role != 0 && (role & 4) == 0 && bn[tIdx] < 0.002
                                                                                    && es[tIdx] < 0.12 && ts[tIdx] < 0.12 && xs[tIdx] < 0.20
                                                                                    && ((role & 2) == 0 || aneProt < 0.35)
                                                                                    && zBest >= 5.5 && cBest >= 0.12)
                                                                                let isUltraCleanHair = ((role & 4) != 0 && bn[tIdx] < 0.002
                                                                                    && es[tIdx] < 0.20 && ts[tIdx] < 0.12
                                                                                    && aneProt < 0.35
                                                                                    && zBest >= 5.5 && cBest >= 0.14)
                                                                                let isZeroShieldTexturedDust = (role != 0 && ((role & 4) == 0 || cBest >= 0.16)
                                                                                    && bn[tIdx] < 0.045
                                                                                    && es[tIdx] < 0.05 && ts[tIdx] < 0.05 && xs[tIdx] < 0.05
                                                                                    && zBest >= 4.5 && cBest >= 0.08
                                                                                    && aneDef >= 0.16 && aneProt < 0.35)
                                                                                let isJointSubThresholdDust = (aneMaxDust >= 0.36
                                                                                    && dustPolZ >= 2.5
                                                                                    && dustPolAmp >= 0.020
                                                                                    && es[tIdx] < 0.18
                                                                                    && eb[tIdx] < 0.22
                                                                                    && ts[tIdx] < 0.18
                                                                                    && xs[tIdx] < 0.25
                                                                                    && aneProt < 0.22)
                                                                                let isJointSubThresholdHair = (settings.hairSensitivity > 0.05
                                                                                    && aneHair >= 0.26
                                                                                    && hair.ridgeStrength[tIdx] >= 1.40
                                                                                    && es[tIdx] < 0.25
                                                                                    && ts[tIdx] < 0.20
                                                                                    && aneProt < 0.25
                                                                                    && (hair.brightHairMask[tx, ty] || hair.darkHairMask[tx, ty]
                                                                                        || (hair.ridgeStrength[tIdx] >= 1.8 && max(wm[tIdx], bm[tIdx]) >= 0.012)))

                                                                                let isVerifiedSmudge = ((role & 8) != 0)
                                                                                    && specSmudgeConf
                                                                                    && es[tIdx] < 0.12
                                                                                    && eb[tIdx] < 0.16
                                                                                    && ts[tIdx] < 0.12
                                                                                    && xs[tIdx] < 0.18
                                                                                    && ss[tIdx] < 0.16
                                                                                    && aneProt < 0.28

                                                                                if !aneActive && !isUltraCleanCompact && !isUltraCleanHair && !isZeroShieldTexturedDust && !isJointSubThresholdDust && !isJointSubThresholdHair && !isVerifiedSmudge {
                                                                                    if role != 0 {
                                                                                        suppressedProtectCount += 1
                                                                                    }
                                                                                    role = 0
                                                                                    zBest = 0
                                                                                    cBest = 0
                                                                                } else if aneActive {
                                                                                    switch hystCls {
                                                                                    case 3:
                                                                                        role |= 4
                                                                                        role |= (wm[tIdx] >= bm[tIdx] ? 1 : 2)
                                                                                        zBest = max(zBest, 4.0 + 4.5 * aneHair)
                                                                                        cBest = max(cBest, max(0.040, max(wm[tIdx], bm[tIdx])))
                                                                                    case 1:
                                                                                        role |= 1
                                                                                        zBest = max(zBest, 3.8 + 4.5 * aneBright)
                                                                                        cBest = max(cBest, max(0.040, wm[tIdx]))
                                                                                    default:
                                                                                        role |= 2
                                                                                        zBest = max(zBest, 3.8 + 4.5 * aneDark)
                                                                                        cBest = max(cBest, max(0.040, bm[tIdx]))
                                                                                    }
                                                                                } else if isJointSubThresholdHair {
                                                                                    role |= 4
                                                                                    let wantBright = wm[tIdx] >= bm[tIdx]
                                                                                    if (wantBright && settings.dustLightDetection) || (!wantBright && settings.dustDarkDetection) {
                                                                                        role |= (wantBright ? 1 : 2)
                                                                                    }
                                                                                    zBest = max(zBest, max(hair.ridgeStrength[tIdx], 2.8 + 3.0 * aneHair))
                                                                                    cBest = max(cBest, max(0.022, max(wm[tIdx], bm[tIdx])))
                                                                                } else if isJointSubThresholdDust {
                                                                                    let pickBright = settings.dustLightDetection && (!settings.dustDarkDetection || aneBright >= aneDark)
                                                                                    role |= (pickBright ? 1 : 2)
                                                                                    zBest = max(zBest, max(dustPolZ, 2.8 + 3.0 * aneMaxDust))
                                                                                    cBest = max(cBest, max(0.025, dustPolAmp))
                                                                                }
                                                                            }

                                                                            if role != 0 {
                                                                                fgMask.set(cx, cy, true)
                                                                                pixelRole[cIdx] = role
                                                                                pixelZ[cIdx] = zBest
                                                                                pixelContrast[cIdx] = cBest
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let fusionPassAMs = (CFAbsoluteTimeGetCurrent() - passAStart) * 1000.0
        let hcGrowStart = CFAbsoluteTimeGetCurrent()
        // In classicalPhysics mode (aneMaps == nil), run full symmetric-core region growth + 1-pixel rim recovery.
        // In ANE-primary .hybrid mode (aneMaps != nil), preserve DustSegANE's clean 8-connected hysteresis mask boundaries,
        // completing only zero-shield high-contrast (>= 0.15) symmetric dust pixels within 2 px when textureShield < 0.05.
        if aneMaps != nil {
            var hcQueue: [(idx: Int, dist: Int)] = []
            hcQueue.reserveCapacity(64)
            for cIdx in 0..<coreCount where pixelRole[cIdx] != 0 && pixelContrast[cIdx] >= 0.15 {
                let cx = cIdx % cw
                let cy = cIdx / cw
                let tIdx = (coreLocalY0 + cy) * w + (coreLocalX0 + cx)
                if maps.textureShield[tIdx] < 0.05 && maps.edgeShield[tIdx] < 0.05 && maps.textShield[tIdx] < 0.05 && bgNoise[tIdx] < 0.030 {
                    hcQueue.append((cIdx, 0))
                }
            }
            var hHead = 0
            while hHead < hcQueue.count {
                let entry = hcQueue[hHead]
                hHead += 1
                guard entry.dist < 2 else { continue }
                let cx = entry.idx % cw
                let cy = entry.idx / cw
                let sRole = pixelRole[entry.idx]
                let wantBright = (sRole & 1) != 0 && settings.dustLightDetection
                let wantDark = (sRole & 2) != 0 && settings.dustDarkDetection
                for dy in -1...1 {
                    let ny = cy + dy
                    guard ny >= 0, ny < ch else { continue }
                    for dx in -1...1 where (dx != 0 || dy != 0) {
                        let nx = cx + dx
                        guard nx >= 0, nx < cw else { continue }
                        let nCore = ny * cw + nx
                        guard pixelRole[nCore] == 0 else { continue }
                        let tx = coreLocalX0 + nx
                        let ty = coreLocalY0 + ny
                        let tIdx = ty * w + tx
                        guard effectiveZone[tIdx] != 0,
                              !specOut.digitProtectMask[tx, ty],
                              maps.textureShield[tIdx] < 0.05,
                              maps.edgeShield[tIdx] < 0.05,
                              maps.textShield[tIdx] < 0.05,
                              bgNoise[tIdx] < 0.030 else { continue }
                        if let aMaps = aneMaps, aMaps.protect[tIdx] >= anePixelProtectGate { continue }
                        if wantBright && zWhite[tIdx] >= 4.5 && wthMax[tIdx] >= 0.15
                            && passesSymmetricBaselineCheck(
                                luma: analysisLuma, width: w, height: h,
                                x: tx, y: ty, isBright: true,
                                scales: dustScales, minContrast: 0.08, minRequiredAxes: 3
                            )
                        {
                            fgMask.set(nx, ny, true)
                            pixelRole[nCore] = 1
                            pixelZ[nCore] = zWhite[tIdx]
                            pixelContrast[nCore] = wthMax[tIdx]
                            hcQueue.append((nCore, entry.dist + 1))
                        } else if wantDark && zBlack[tIdx] >= 4.5 && bthMax[tIdx] >= 0.15
                            && passesSymmetricBaselineCheck(
                                luma: analysisLuma, width: w, height: h,
                                x: tx, y: ty, isBright: false,
                                scales: dustScales, minContrast: 0.08, minRequiredAxes: 3
                            )
                        {
                            fgMask.set(nx, ny, true)
                            pixelRole[nCore] = 2
                            pixelZ[nCore] = zBlack[tIdx]
                            pixelContrast[nCore] = bthMax[tIdx]
                            hcQueue.append((nCore, entry.dist + 1))
                        }
                    }
                }
            }
        } else {
        // Symmetric-core dust region growth: expand verified dust seeds into adjacent same-polarity
        // foreground pixels that meet full SNR & amplitude thresholds (which outer skirt pixels of
        // 15-35px specks can fail in the 4-axis check simply because the core peak sits to one side).
        var dustQueue: [(idx: Int, dist: Int)] = []
        dustQueue.reserveCapacity(1024)
        for cIdx in 0..<coreCount {
            let r = pixelRole[cIdx]
            if (r & 3) != 0 && (r & 4) == 0 {
                dustQueue.append((cIdx, 0))
            }
        }
        var dHead = 0
        while dHead < dustQueue.count {
            let entry = dustQueue[dHead]
            dHead += 1
            guard entry.dist < (highRecallMode ? 14 : 18) else { continue }
            let cIdx = entry.idx
            let cx = cIdx % cw
            let cy = cIdx / cw
            let sRole = pixelRole[cIdx]
            let wantBright = (sRole & 1) != 0 && (sRole & 2) == 0
            let wantDark = (sRole & 2) != 0 && (sRole & 1) == 0

            for dy in -1...1 {
                let ny = cy + dy
                guard ny >= 0, ny < ch else { continue }
                for dx in -1...1 where (dx != 0 || dy != 0) {
                    let nx = cx + dx
                    guard nx >= 0, nx < cw else { continue }
                    let nCore = ny * cw + nx
                    guard pixelRole[nCore] == 0 else { continue }
                    let tx = coreLocalX0 + nx
                    let ty = coreLocalY0 + ny
                    let tIdx = ty * w + tx
                    guard effectiveZone[tIdx] != 0, !specOut.digitProtectMask[tx, ty] else { continue }
                    let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                    let textPen = maps.textShield[tIdx] * textProtScale
                    let growEdgeGate: Float = highRecallMode ? 0.46 : 0.36
                    let growTextGate: Float = highRecallMode ? 0.52 : 0.42
                    guard edgePen < growEdgeGate && textPen < growTextGate else { continue }
                    let texStrength = maps.textureShield[tIdx]
                    let texSupp = settings.preservePeriodicRidges ? texStrength * settings.ridgeSuppressionStrength : 0.0
                    let minAmp: Float = (highRecallMode ? 0.012 : 0.014) + (highRecallMode ? 0.008 : 0.016) * texSupp
                    let growZThresh: Float = highRecallMode ? max(2.15, zDustThresh) : zDustThresh
                    let specPen = maps.specularShield[tIdx] * settings.specularHighlightProtection
                    let specBlocked = !highRecallMode
                        && (specPen >= 0.30 || (maps.specularShield[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                        && wth4[tIdx] < 0.065

                    if wantBright && !specBlocked && zWhite[tIdx] >= growZThresh && wthMax[tIdx] >= minAmp {
                        fgMask.set(nx, ny, true)
                        pixelRole[nCore] = 1
                        pixelZ[nCore] = zWhite[tIdx]
                        pixelContrast[nCore] = wthMax[tIdx]
                        dustQueue.append((nCore, entry.dist + 1))
                    } else if wantDark && zBlack[tIdx] >= growZThresh && bthMax[tIdx] >= minAmp && (!highRecallMode || bthSmall[tIdx] >= 0.006 || bthMax[tIdx] < 0.08) {
                        fgMask.set(nx, ny, true)
                        pixelRole[nCore] = 2
                        pixelZ[nCore] = zBlack[tIdx]
                        pixelContrast[nCore] = bthMax[tIdx]
                        dustQueue.append((nCore, entry.dist + 1))
                    }
                }
            }
        }

        // Contrast-gated 1-pixel rim recovery so soft anti-aliased defect borders aren't clipped
        let seedRole = pixelRole
        let rimEdgeGate: Float = highRecallMode ? 0.55 : 0.42
        let rimTextGate: Float = highRecallMode ? 0.60 : 0.42
        for cy in 1..<(ch - 1) {
            let ty = coreLocalY0 + cy
            let tileRow = ty * w
            let coreRow = cy * cw
            for cx in 1..<(cw - 1) {
                let cIdx = coreRow + cx
                guard seedRole[cIdx] == 0 else { continue }
                let tx = coreLocalX0 + cx
                let tIdx = tileRow + tx
                guard effectiveZone[tIdx] != 0, !specOut.digitProtectMask[tx, ty] else { continue }
                let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                let textPen = maps.textShield[tIdx] * textProtScale
                guard textPen < rimTextGate && edgePen < rimEdgeGate else { continue }

                var neighborRole: UInt8 = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let r = seedRole[(cy + dy) * cw + (cx + dx)]
                        if r != 0 { neighborRole |= r }
                    }
                }
                guard neighborRole != 0 else { continue }

                let amp = max(wthMax[tIdx], max(bthMax[tIdx], hasSmudge ? smudgeResp[tIdx] : 0.0))
                let zMax = max(zWhite[tIdx], max(zBlack[tIdx], hasSmudge ? zSmudge[tIdx] : 0.0))
                if amp >= 0.012 && zMax >= 0.58 * zDustThresh {
                    let isBright = (neighborRole & 1) != 0 && (neighborRole & 2) == 0
                    let isDark = (neighborRole & 2) != 0 && (neighborRole & 1) == 0
                    let passesSym: Bool
                    if isBright {
                        passesSym = passesSymmetricBaselineCheck(
                            luma: analysisLuma, width: w, height: h,
                            x: tx, y: ty, isBright: true,
                            scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                            minContrast: 0.008
                        )
                    } else if isDark {
                        passesSym = passesSymmetricBaselineCheck(
                            luma: analysisLuma, width: w, height: h,
                            x: tx, y: ty, isBright: false,
                            scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                            minContrast: 0.008
                        )
                    } else {
                        passesSym = true
                    }
                    if passesSym {
                        fgMask.set(cx, cy, true)
                        pixelRole[cIdx] = neighborRole
                        pixelZ[cIdx] = zMax
                        pixelContrast[cIdx] = amp
                    }
                }
            }
        }
        }

        let fusionHcGrowMs = (CFAbsoluteTimeGetCurrent() - hcGrowStart) * 1000.0
        // Pass B (High-Recall mode OR conservative 0.5x soft-dust rescue in .hybrid):
        // 2x-downsampled coarse smoothed-luma (sigma = 1.1 @ 2x, r = 6, 12) rescuing >= 24 px soft dust
        // without smearing Pass A sharp specks (enforced via a 4 px moat around all Pass A pixels).
        let passBStart = CFAbsoluteTimeGetCurrent()
        let runPassB = enableCoarseRescue && (highRecallMode || (pbMaxX >= pbMinX && pbMaxY >= pbMinY))
        if runPassB {
            try Task.checkCancellation()
            let pbRect: PixelRect
            if highRecallMode {
                pbRect = PixelRect(x: 0, y: 0, width: w, height: h)
            } else {
                pbRect = PixelRect(x: pbMinX, y: pbMinY, width: pbMaxX - pbMinX + 1, height: pbMaxY - pbMinY + 1)
                    .expanded(by: 48, clampedToWidth: w, height: h)
            }
            let pbFull = (pbRect.x == 0 && pbRect.y == 0 && pbRect.width == w && pbRect.height == h)
            let pbLuma: [Float] = pbFull ? analysisLuma : {
                var sub = [Float](repeating: 0, count: pbRect.area)
                for sy in 0..<pbRect.height {
                    let sOff = (pbRect.y + sy) * w + pbRect.x
                    let dOff = sy * pbRect.width
                    sub[dOff..<(dOff + pbRect.width)] = analysisLuma[sOff..<(sOff + pbRect.width)]
                }
                return sub
            }()
            let down2x = MorphologyEngine.downsample2xMean(pbLuma, width: pbRect.width, height: pbRect.height)
            if down2x.width >= 8, down2x.height >= 8 {
                let dw = down2x.width
                let dh = down2x.height
                let dCount = dw * dh
                let coarseLuma = MorphologyEngine.gaussianBlur(down2x.data, width: dw, height: dh, sigma: 1.1)
                let hfCoarse = HairDetector.estimateHighFreqNoise(luma: coarseLuma, width: dw, height: dh)
                let bgCoarse = MorphologyEngine.erode(hfCoarse, width: dw, height: dh, radius: 9, usePyramidForLargeRadii: false)
                let wc6 = MorphologyEngine.whiteTopHat(coarseLuma, width: dw, height: dh, radius: 6, usePyramidForLargeRadii: false)
                let wc12 = MorphologyEngine.whiteTopHat(coarseLuma, width: dw, height: dh, radius: 12, usePyramidForLargeRadii: false)
                let bc6 = MorphologyEngine.blackTopHat(coarseLuma, width: dw, height: dh, radius: 6, usePyramidForLargeRadii: false)
                let bc12 = MorphologyEngine.blackTopHat(coarseLuma, width: dw, height: dh, radius: 12, usePyramidForLargeRadii: false)

                var wthCoarse = [Float](repeating: 0, count: dCount)
                var bthCoarse = [Float](repeating: 0, count: dCount)
                for i in 0..<dCount {
                    wthCoarse[i] = max(wc6[i], wc12[i])
                    bthCoarse[i] = max(bc6[i], bc12[i])
                }
                let zWC = robustZWithNoiseCap(wthCoarse, hfNoise: bgCoarse, edgeShield: nil, width: dw, height: dh, windowRadius: 24, sigmaFloor: 0.0030, minNoiseCap: 0.0050)
                let zBC = robustZWithNoiseCap(bthCoarse, hfNoise: bgCoarse, edgeShield: nil, width: dw, height: dh, windowRadius: 24, sigmaFloor: 0.0030, minNoiseCap: 0.0050)

                let cxMin = max(0, pbRect.x - coreLocalX0)
                let cyMin = max(0, pbRect.y - coreLocalY0)
                let cxMax = min(cw - 1, pbRect.maxX - 1 - coreLocalX0)
                let cyMax = min(ch - 1, pbRect.maxY - 1 - coreLocalY0)

                var passAMoat = [Bool](repeating: false, count: coreCount)
                for cy in cyMin...cyMax {
                    let row = cy * cw
                    for cx in cxMin...cxMax where pixelRole[row + cx] != 0 {
                        let y0 = max(cyMin, cy - 4), y1 = min(cyMax, cy + 4)
                        let x0 = max(cxMin, cx - 4), x1 = min(cxMax, cx + 4)
                        for ny in y0...y1 {
                            let nRow = ny * cw
                            for nx in x0...x1 {
                                passAMoat[nRow + nx] = true
                            }
                        }
                    }
                }

                var coarseRole = [UInt8](repeating: 0, count: coreCount)
                var coarseZ = [Float](repeating: 0, count: coreCount)
                var coarseAmp = [Float](repeating: 0, count: coreCount)
                var coarseQueue: [(idx: Int, dist: Int)] = []
                coarseQueue.reserveCapacity(512)

                if cxMax >= cxMin && cyMax >= cyMin {
                    for cy in cyMin...cyMax {
                        let ty = coreLocalY0 + cy
                        let dy2 = min((ty - pbRect.y) >> 1, dh - 1)
                        let tileRow = ty * w
                        let dRow = dy2 * dw
                        let coreRow = cy * cw
                        for cx in cxMin...cxMax {
                            let cIdx = coreRow + cx
                            guard !passAMoat[cIdx] else { continue }
                            let tx = coreLocalX0 + cx
                            let tIdx = tileRow + tx
                            guard effectiveZone[tIdx] != 0 else { continue }
                            if hasDigitProtect && specOut.digitProtectMask[tx, ty] { continue }
                            let aneB = aneMaps?.brightDust[tIdx] ?? 0.0
                            let aneD = aneMaps?.darkDust[tIdx] ?? 0.0
                            let brightCoarseGate = highRecallMode || aneB >= 0.24
                            let darkCoarseGate = highRecallMode || aneD >= 0.24
                            if !brightCoarseGate && !darkCoarseGate { continue }
                            let dx2 = min((tx - pbRect.x) >> 1, dw - 1)
                            let dIdx = dRow + dx2
                            if !(brightCoarseGate && zWC[dIdx] >= 2.55 && wthCoarse[dIdx] >= 0.014)
                                && !(darkCoarseGate && zBC[dIdx] >= 2.55 && bthCoarse[dIdx] >= 0.014) {
                                continue
                            }

                            let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                            let textPen = maps.textShield[tIdx] * textProtScale
                            if highRecallMode {
                                guard edgePen < 0.50 && textPen < 0.55 else { continue }
                            } else {
                                guard maps.edgeShield[tIdx] < 0.18
                                    && maps.edgeBand16[tIdx] < 0.20
                                    && maps.textShield[tIdx] < 0.18
                                    && maps.textureShield[tIdx] < 0.18 else { continue }
                                if let aMaps = aneMaps, aMaps.protect[tIdx] >= 0.22 { continue }
                            }

                            var roleC: UInt8 = 0
                            var zC: Float = 0
                            var aC: Float = 0
                            if settings.dustLightDetection
                                && brightCoarseGate
                                && zWC[dIdx] >= 2.55
                                && wthCoarse[dIdx] >= 0.014
                                && passesSymmetricBaselineCheck(
                                    luma: coarseLuma, width: dw, height: dh,
                                    x: dx2, y: dy2, isBright: true,
                                    scales: [5.0, 9.0, 14.0, 19.0],
                                    minContrast: 0.010,
                                    minRequiredAxes: 3
                                )
                            {
                                roleC = 1
                                zC = zWC[dIdx]
                                aC = wthCoarse[dIdx]
                            } else if settings.dustDarkDetection
                                && darkCoarseGate
                                && zBC[dIdx] >= 2.55
                                && bthCoarse[dIdx] >= 0.014
                                && passesSymmetricBaselineCheck(
                                    luma: coarseLuma, width: dw, height: dh,
                                    x: dx2, y: dy2, isBright: false,
                                    scales: [5.0, 9.0, 14.0, 19.0],
                                    minContrast: 0.010,
                                    minRequiredAxes: 3
                                )
                            {
                                roleC = 2
                                zC = zBC[dIdx]
                                aC = bthCoarse[dIdx]
                            }

                            if roleC != 0 {
                                coarseRole[cIdx] = roleC
                                coarseZ[cIdx] = zC
                                coarseAmp[cIdx] = aC
                                coarseQueue.append((cIdx, 0))
                            }
                        }
                    }
                }

                if !coarseQueue.isEmpty {
                    var cHead = 0
                    while cHead < coarseQueue.count {
                        let entry = coarseQueue[cHead]
                        cHead += 1
                        guard entry.dist < 22 else { continue }
                        let cIdx = entry.idx
                        let cx = cIdx % cw
                        let cy = cIdx / cw
                        let sRole = coarseRole[cIdx]
                        for dy in -1...1 {
                            let ny = cy + dy
                            guard ny >= cyMin, ny <= cyMax else { continue }
                            for dx in -1...1 where (dx != 0 || dy != 0) {
                                let nx = cx + dx
                                guard nx >= cxMin, nx <= cxMax else { continue }
                                let nCore = ny * cw + nx
                                guard !passAMoat[nCore], coarseRole[nCore] == 0 else { continue }
                                let tx = coreLocalX0 + nx
                                let ty = coreLocalY0 + ny
                                let tIdx = ty * w + tx
                                guard effectiveZone[tIdx] != 0 else { continue }
                                if hasDigitProtect && specOut.digitProtectMask[tx, ty] { continue }
                                let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                                let textPen = maps.textShield[tIdx] * textProtScale
                                if highRecallMode {
                                    guard edgePen < 0.48 && textPen < 0.52 else { continue }
                                } else {
                                    guard maps.edgeShield[tIdx] < 0.20
                                        && maps.textShield[tIdx] < 0.20
                                        && maps.textureShield[tIdx] < 0.25 else { continue }
                                }
                                let dIdx = min((ty - pbRect.y) >> 1, dh - 1) * dw + min((tx - pbRect.x) >> 1, dw - 1)
                                if sRole == 1 && zWC[dIdx] >= 2.10 && wthCoarse[dIdx] >= 0.011 {
                                    coarseRole[nCore] = 1
                                    coarseZ[nCore] = zWC[dIdx]
                                    coarseAmp[nCore] = wthCoarse[dIdx]
                                    coarseQueue.append((nCore, entry.dist + 1))
                                } else if sRole == 2 && zBC[dIdx] >= 2.10 && bthCoarse[dIdx] >= 0.011 {
                                    coarseRole[nCore] = 2
                                    coarseZ[nCore] = zBC[dIdx]
                                    coarseAmp[nCore] = bthCoarse[dIdx]
                                    coarseQueue.append((nCore, entry.dist + 1))
                                }
                            }
                        }
                    }

                    // Commit only Pass B components with area >= 24
                    var cVisited = [UInt8](repeating: 0, count: coreCount)
                    var cQueue = [Int]()
                    var cComp = [Int]()
                    for cy in cyMin...cyMax {
                        let row = cy * cw
                        for cx in cxMin...cxMax {
                            let startIdx = row + cx
                            guard cVisited[startIdx] == 0, coarseRole[startIdx] != 0 else { continue }
                            cVisited[startIdx] = 1
                            cQueue.removeAll(keepingCapacity: true)
                            cComp.removeAll(keepingCapacity: true)
                            cQueue.append(startIdx)
                            var qHead = 0
                            while qHead < cQueue.count {
                                let cur = cQueue[qHead]
                                qHead += 1
                                cComp.append(cur)
                                let qx = cur % cw
                                let qy = cur / cw
                                for dy in -1...1 {
                                    let ny = qy + dy
                                    guard ny >= cyMin, ny <= cyMax else { continue }
                                    for dx in -1...1 where (dx != 0 || dy != 0) {
                                        let nx = qx + dx
                                        guard nx >= cxMin, nx <= cxMax else { continue }
                                        let nIdx = ny * cw + nx
                                        if cVisited[nIdx] == 0 && coarseRole[nIdx] != 0 {
                                            cVisited[nIdx] = 1
                                            cQueue.append(nIdx)
                                        }
                                    }
                                }
                            }
                            if cComp.count >= 24 && cComp.count <= settings.maxDefectArea {
                                for p in cComp {
                                    fgMask.set(p % cw, p / cw, true)
                                    pixelRole[p] = coarseRole[p]
                                    pixelZ[p] = coarseZ[p]
                                    pixelContrast[p] = coarseAmp[p]
                                }
                            }
                        }
                    }
                }
            }
        }

        let fusionPassBMs = (CFAbsoluteTimeGetCurrent() - passBStart) * 1000.0
        try Task.checkCancellation()

        // 8-Connected Component Labeling on coreRect
        let cclStart = CFAbsoluteTimeGetCurrent()
        var visited = [UInt8](repeating: 0, count: coreCount)
        var queue = [Int]()
        var compIndices = [Int]()
        var candidates: [TileCandidate] = []

        let hasLeftSeam = coreRect.x > 0
        let hasRightSeam = coreRect.maxX < buffer.width
        let hasTopSeam = coreRect.y > 0
        let hasBottomSeam = coreRect.maxY < buffer.height

        let offsets: [(Int, Int)] = [
            (-1, -1), (0, -1), (1, -1),
            (-1,  0),          (1,  0),
            (-1,  1), (0,  1), (1,  1)
        ]

        for startIdx in 0..<coreCount {
            guard visited[startIdx] == 0, pixelRole[startIdx] != 0 else { continue }

            visited[startIdx] = 1
            queue.removeAll(keepingCapacity: true)
            compIndices.removeAll(keepingCapacity: true)
            queue.append(startIdx)
            var head = 0

            var minX = cw
            var minY = ch
            var maxX = -1
            var maxY = -1

            var brightVotes = 0
            var darkVotes = 0
            var hairVotes = 0
            var smudgeVotes = 0
            var sumZ: Float = 0
            var maxZ: Float = 0
            var sumEdge: Float = 0
            var sumEdgeBand16: Float = 0
            var sumEdgeTanX: Float = 0
            var sumEdgeTanY: Float = 0
            var refEdgeTanX: Float = 0
            var refEdgeTanY: Float = 0
            var hasEdgeTanRef = false
            var sumText: Float = 0
            var sumTexture: Float = 0
            var sumSpecular: Float = 0
            var sumCrossTex: Float = 0
            var sumRawContrast: Float = 0
            var sumChromaContrast: Float = 0
            var sumBilateralSym: Float = 0
            var sumBgNoise: Float = 0
            var sumTexTanX: Float = 0
            var sumTexTanY: Float = 0
            var refTexTanX: Float = 0
            var refTexTanY: Float = 0
            var hasTexTanRef = false
            var touchesSeam = false
            var sumAneProtect: Float = 0
            var maxAneProtect: Float = 0
            var sumAneDefect: Float = 0
            var maxAneDefect: Float = 0
            var aneSeedVotes = 0
            var aneActiveVotes = 0
            var sumAneActive: Float = 0
            var aneBrightVotes = 0
            var aneDarkVotes = 0
            var aneHairVotes = 0
            var compactTangentVotes = 0
            var sumTangentZ: Float = 0
            var maxTangentZ: Float = 0
            var defocusUncertainVotes = 0
            var defocusConfirmedVotes = 0
            var smudgeVerifiedVotes = 0
            var smudgeConfirmedVotes = 0

            while head < queue.count {
                let cur = queue[head]
                head += 1
                compIndices.append(cur)

                let cx = cur % cw
                let cy = cur / cw
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }

                if (hasLeftSeam && cx == 0) ||
                   (hasRightSeam && cx == cw - 1) ||
                   (hasTopSeam && cy == 0) ||
                   (hasBottomSeam && cy == ch - 1) {
                    touchesSeam = true
                }

                let role = pixelRole[cur]
                if (role & 1) != 0 { brightVotes += 1 }
                if (role & 2) != 0 { darkVotes += 1 }
                if (role & 4) != 0 { hairVotes += 1 }
                if (role & 8) != 0 { smudgeVotes += 1 }

                let zVal = pixelZ[cur]
                sumZ += zVal
                if zVal > maxZ { maxZ = zVal }
                sumRawContrast += pixelContrast[cur]

                let tx = coreLocalX0 + cx
                let ty = coreLocalY0 + cy
                let tIdx = ty * w + tx
                if specOut.compactTangentVerified[tx, ty] {
                    compactTangentVotes += 1
                }
                if specOut.defocusUncertain[tx, ty] {
                    defocusUncertainVotes += 1
                }
                if specOut.defocusConfirmedBright[tx, ty] || specOut.defocusConfirmedDark[tx, ty] {
                    defocusConfirmedVotes += 1
                }
                if specOut.smudgeMask[tx, ty] {
                    smudgeVerifiedVotes += 1
                    smudgeConfirmedVotes += 1
                } else if specOut.smudgeUncertainMask[tx, ty] {
                    smudgeVerifiedVotes += 1
                }
                let tzVal = tIdx < specOut.tangentZMap.count ? specOut.tangentZMap[tIdx] : 0.0
                sumTangentZ += tzVal
                if tzVal > maxTangentZ { maxTangentZ = tzVal }
                if let aMaps = aneMaps, let thresh = aneThresholds {
                    let pProt = aMaps.protect[tIdx]
                    let pB = settings.dustLightDetection ? aMaps.brightDust[tIdx] : 0.0
                    let pD = settings.dustDarkDetection ? aMaps.darkDust[tIdx] : 0.0
                    let pH = aMaps.hair[tIdx]
                    let pDef = max(pB, max(pD, pH))
                    let isHairDom = (pH >= pB && pH >= pD)
                    let minGrow = isHairDom ? thresh.hairGrowThresh : thresh.growThresh
                    let minSeed = isHairDom ? thresh.hairSeedThresh : thresh.seedThresh
                    sumAneProtect += pProt
                    if pProt > maxAneProtect { maxAneProtect = pProt }
                    sumAneDefect += pDef
                    if pDef > maxAneDefect { maxAneDefect = pDef }
                    if pDef >= minSeed { aneSeedVotes += 1 }
                    if pDef >= minGrow {
                        aneActiveVotes += 1
                        sumAneActive += pDef
                        if isHairDom {
                            aneHairVotes += 1
                        } else if pB >= pD {
                            aneBrightVotes += 1
                        } else {
                            aneDarkVotes += 1
                        }
                    }
                }
                sumChromaContrast += chromaAnomaly[tIdx]
                sumBgNoise += bgNoise[tIdx]
                let isBrightSym = (role & 1) != 0 && (role & 2) == 0
                let lumaSym = symmetricBaselineRatio(
                    luma: analysisLuma, width: w, height: h,
                    x: tx, y: ty, isBright: isBrightSym,
                    scales: [5.0, 11.0, 19.0, 28.0]
                )
                let chromaSym: Float = chromaAnomaly[tIdx] >= 0.04
                    ? symmetricBaselineRatio(
                        luma: chromaAnomaly, width: w, height: h,
                        x: tx, y: ty, isBright: true,
                        scales: [5.0, 11.0, 19.0, 28.0]
                    )
                    : 0.0
                sumBilateralSym += max(lumaSym, chromaSym)
                sumEdge += maps.edgeShield[tIdx]
                let eb16 = maps.edgeBand16[tIdx]
                sumEdgeBand16 += eb16
                if eb16 > 0.05 {
                    var etx = maps.edgeTangentX[tIdx]
                    var ety = maps.edgeTangentY[tIdx]
                    if !hasEdgeTanRef {
                        refEdgeTanX = etx
                        refEdgeTanY = ety
                        hasEdgeTanRef = true
                    } else if etx * refEdgeTanX + ety * refEdgeTanY < 0 {
                        etx = -etx
                        ety = -ety
                    }
                    sumEdgeTanX += etx * eb16
                    sumEdgeTanY += ety * eb16
                }
                sumText += maps.textShield[tIdx]
                sumTexture += maps.textureShield[tIdx]
                sumSpecular += maps.specularShield[tIdx]
                if hasDir && zDir[tIdx] >= zDustThresh * 0.78 {
                    sumCrossTex += 1.0
                }
                var ttx = maps.textureTangentX[tIdx]
                var tty = maps.textureTangentY[tIdx]
                if !hasTexTanRef {
                    refTexTanX = ttx
                    refTexTanY = tty
                    hasTexTanRef = true
                } else if ttx * refTexTanX + tty * refTexTanY < 0 {
                    ttx = -ttx
                    tty = -tty
                }
                sumTexTanX += ttx
                sumTexTanY += tty

                for (dx, dy) in offsets {
                    let nx = cx + dx
                    let ny = cy + dy
                    guard nx >= 0, nx < cw, ny >= 0, ny < ch else { continue }
                    let nIdx = ny * cw + nx
                    if visited[nIdx] == 0 && pixelRole[nIdx] != 0 {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                    }
                }
            }

            let area = compIndices.count
            // Allow small seam fragments so they can merge with adjacent tiles; non-seam fragments
            // below minDefectArea are discarded immediately.
            if !touchesSeam && (area < settings.minDefectArea || area > settings.maxDefectArea) {
                continue
            }

            let bw = maxX - minX + 1
            let bh = maxY - minY + 1
            var localMask = BitMask(width: bw, height: bh)
            for p in compIndices {
                let lx = (p % cw) - minX
                let ly = (p / cw) - minY
                localMask.set(lx, ly, true)
            }

            let globalBounds = PixelRect(
                x: coreRect.x + minX,
                y: coreRect.y + minY,
                width: bw,
                height: bh
            )

            candidates.append(TileCandidate(
                bounds: globalBounds,
                localMask: localMask,
                area: area,
                brightVotes: brightVotes,
                darkVotes: darkVotes,
                hairVotes: hairVotes,
                smudgeVotes: smudgeVotes,
                sumZ: sumZ,
                maxZ: maxZ,
                sumEdge: sumEdge,
                sumEdgeBand16: sumEdgeBand16,
                sumEdgeTanX: sumEdgeTanX,
                sumEdgeTanY: sumEdgeTanY,
                sumText: sumText,
                sumTexture: sumTexture,
                sumSpecular: sumSpecular,
                sumCrossTexture: sumCrossTex,
                sumRawContrast: sumRawContrast,
                sumChromaContrast: sumChromaContrast,
                sumBilateralSym: sumBilateralSym,
                sumBgNoise: sumBgNoise,
                sumTexTanX: sumTexTanX,
                sumTexTanY: sumTexTanY,
                touchesInternalSeam: touchesSeam,
                sumAneProtect: sumAneProtect,
                maxAneProtect: maxAneProtect,
                sumAneDefect: sumAneDefect,
                maxAneDefect: maxAneDefect,
                aneSeedVotes: aneSeedVotes,
                aneActiveVotes: aneActiveVotes,
                sumAneActive: sumAneActive,
                aneBrightVotes: aneBrightVotes,
                aneDarkVotes: aneDarkVotes,
                aneHairVotes: aneHairVotes,
                compactTangentVotes: compactTangentVotes,
                sumTangentZ: sumTangentZ,
                maxTangentZ: maxTangentZ,
                defocusUncertainVotes: defocusUncertainVotes,
                defocusConfirmedVotes: defocusConfirmedVotes,
                smudgeVerifiedVotes: smudgeVerifiedVotes,
                smudgeConfirmedVotes: smudgeConfirmedVotes
            ))
        }

        // Isolated Curved Dark-Hair Rescue Pass (.hybrid only): runs on a separate BitMask so curved interior
        // dark hairs can connect end-to-end without polluting Pass A's fgMask or merging bezel grooves with nearby specks.
        if isHybridPass && allowCurvedDarkHairPre && hasDarkHairMask, let aMaps = aneMaps {
            var dhMask = BitMask(width: cw, height: ch)
            for cy in 0..<ch {
                let ty = coreLocalY0 + cy
                let tileRow = ty * w
                for cx in 0..<cw {
                    let tx = coreLocalX0 + cx
                    let tIdx = tileRow + tx
                    guard effectiveZone[tIdx] != 0 else { continue }
                    if hasDigitProtect && specOut.digitProtectMask[tx, ty] { continue }
                    guard hair.darkHairMask[tx, ty] else { continue }
                    guard maps.textShield[tIdx] < 0.08,
                          maps.edgeShield[tIdx] < 0.05,
                          maps.edgeBand16[tIdx] < 0.08,
                          maps.specularShield[tIdx] < 0.45 else { continue }
                    if !highRecallMode && settings.preservePeriodicRidges
                        && maps.isAlignedWithTexture(tx: hair.orientationX[tIdx], ty: hair.orientationY[tIdx], at: tIdx, toleranceDegrees: 15.0, minTextureShield: 0.25) {
                        continue
                    }
                    if !highRecallMode && settings.edgeProtectionStrength >= 0.25
                        && maps.isAlignedWithEdge(tx: hair.orientationX[tIdx], ty: hair.orientationY[tIdx], at: tIdx, toleranceDegrees: 32.0, minEdgeBand: 0.10) {
                        continue
                    }
                    guard zBlack[tIdx] >= 2.4 && bthMax[tIdx] >= 0.020 && hair.ridgeStrength[tIdx] >= 2.0 else {
                        continue
                    }
                    let aneHairBacked = aMaps.hair[tIdx] >= 0.12 && aMaps.protect[tIdx] < 0.35
                    let cleanInteriorHair = maps.edgeShield[tIdx] < 0.03
                        && maps.edgeBand16[tIdx] < 0.05
                        && maps.textShield[tIdx] < 0.05
                        && bgNoise[tIdx] < 0.012
                    guard aneHairBacked || cleanInteriorHair else { continue }
                    dhMask.set(cx, cy, true)
                }
            }

            if !dhMask.isEmpty {
                var dhVisited = [UInt8](repeating: 0, count: coreCount)
                for startIdx in 0..<coreCount {
                    let sx = startIdx % cw
                    let sy = startIdx / cw
                    guard dhVisited[startIdx] == 0, dhMask[sx, sy] else { continue }

                    dhVisited[startIdx] = 1
                    queue.removeAll(keepingCapacity: true)
                    compIndices.removeAll(keepingCapacity: true)
                    queue.append(startIdx)
                    var head = 0
                    var minX = cw, minY = ch, maxX = -1, maxY = -1
                    var touchesSeam = false
                    var newPixels = 0

                    while head < queue.count {
                        let cur = queue[head]
                        head += 1
                        compIndices.append(cur)
                        let cx = cur % cw
                        let cy = cur / cw
                        if cx < minX { minX = cx }
                        if cx > maxX { maxX = cx }
                        if cy < minY { minY = cy }
                        if cy > maxY { maxY = cy }
                        if (hasLeftSeam && cx == 0) ||
                           (hasRightSeam && cx == cw - 1) ||
                           (hasTopSeam && cy == 0) ||
                           (hasBottomSeam && cy == ch - 1) {
                            touchesSeam = true
                        }
                        if pixelRole[cur] == 0 {
                            newPixels += 1
                        }
                        for (dx, dy) in offsets {
                            let nx = cx + dx
                            let ny = cy + dy
                            guard nx >= 0, nx < cw, ny >= 0, ny < ch else { continue }
                            let nIdx = ny * cw + nx
                            if dhVisited[nIdx] == 0 && dhMask[nx, ny] {
                                dhVisited[nIdx] = 1
                                queue.append(nIdx)
                            }
                        }
                    }

                    var area = compIndices.count
                    var bw = maxX - minX + 1
                    var bh = maxY - minY + 1
                    var localMask = BitMask(width: bw, height: bh)
                    for p in compIndices {
                        localMask.set((p % cw) - minX, (p / cw) - minY, true)
                    }

                    if !touchesSeam && max(bw, bh) >= 85 {
                        let seamGeom = measureShapeGeometry(mask: localMask, area: area)
                        var bthSum: Float = 0
                        for p in compIndices {
                            let tx = coreLocalX0 + (p % cw)
                            let ty = coreLocalY0 + (p / cw)
                            bthSum += bthMax[ty * w + tx]
                        }
                        let meanBth = bthSum / Float(max(1, area))
                        let isRulerStraightSeamComp = seamGeom.aspectRatio >= 14.0
                            && seamGeom.perpRMS <= 1.05
                            && seamGeom.maxPerpDev <= 2.4
                            && meanBth >= 0.25
                        if isRulerStraightSeamComp {
                            let seamGlobal = PixelRect(
                                x: coreRect.x + minX,
                                y: coreRect.y + minY,
                                width: bw,
                                height: bh
                            )
                            let seamExpanded = seamGlobal.expanded(by: 3, clampedToWidth: buffer.width, height: buffer.height)
                            candidates.removeAll { c in
                                guard !c.isIsolatedDarkHairRescue,
                                      c.darkVotes >= c.brightVotes,
                                      c.area < 400,
                                      !c.bounds.intersection(seamExpanded).isEmpty else {
                                    return false
                                }
                                let cb = c.bounds
                                for sy in 0..<cb.height {
                                    let gy = cb.y + sy
                                    for sx in 0..<cb.width where c.localMask[sx, sy] {
                                        let gx = cb.x + sx
                                        for dy in -3...3 {
                                            let ly = (gy + dy) - seamGlobal.y
                                            guard ly >= 0, ly < bh else { continue }
                                            for dx in -3...3 {
                                                let lx = (gx + dx) - seamGlobal.x
                                                if lx >= 0, lx < bw, localMask[lx, ly] {
                                                    return true
                                                }
                                            }
                                        }
                                    }
                                }
                                return false
                            }
                            continue
                        }
                    }

                    guard touchesSeam || (area >= 40 && area <= 6500 && newPixels >= 30) else {
                        continue
                    }

                    if !touchesSeam {
                        guard max(bw, bh) >= 45 else {
                            continue
                        }
                        let geom = measureShapeGeometry(mask: localMask, area: area)
                        guard geom.perpRMS >= 3.0,
                              geom.meanWidth <= 6.2,
                              geom.circularity < 0.22,
                              geom.aspectRatio >= 2.5 else {
                            continue
                        }

                        // 1-pixel contrast-gated shoulder expansion on verified curved dark hairs
                        let baseIndices = compIndices
                        var expandedIndices: [Int] = []
                        expandedIndices.reserveCapacity(baseIndices.count)
                        for p in baseIndices {
                            let cx = p % cw
                            let cy = p / cw
                            for (dx, dy) in offsets {
                                let nx = cx + dx
                                let ny = cy + dy
                                guard nx >= 0, nx < cw, ny >= 0, ny < ch else { continue }
                                let nIdx = ny * cw + nx
                                guard dhVisited[nIdx] == 0 else { continue }
                                let tx = coreLocalX0 + nx
                                let ty = coreLocalY0 + ny
                                let tIdx = ty * w + tx
                                guard effectiveZone[tIdx] != 0 else { continue }
                                if hasDigitProtect && specOut.digitProtectMask[tx, ty] { continue }
                                guard maps.textShield[tIdx] < 0.08,
                                      maps.edgeShield[tIdx] < 0.05,
                                      maps.edgeBand16[tIdx] < 0.08,
                                      bthMax[tIdx] >= 0.015,
                                      zBlack[tIdx] >= 1.6 else { continue }
                                dhVisited[nIdx] = 2
                                expandedIndices.append(nIdx)
                                if nx < minX { minX = nx }
                                if nx > maxX { maxX = nx }
                                if ny < minY { minY = ny }
                                if ny > maxY { maxY = ny }
                            }
                        }
                        if !expandedIndices.isEmpty {
                            compIndices.append(contentsOf: expandedIndices)
                            area = compIndices.count
                            bw = maxX - minX + 1
                            bh = maxY - minY + 1
                            localMask = BitMask(width: bw, height: bh)
                            for p in compIndices {
                                localMask.set((p % cw) - minX, (p / cw) - minY, true)
                            }
                        }
                    }

                    var sumZ: Float = 0, maxZ: Float = 0
                    var sumEdge: Float = 0, sumEdgeBand16: Float = 0
                    var sumEdgeTanX: Float = 0, sumEdgeTanY: Float = 0
                    var refEdgeTanX: Float = 0, refEdgeTanY: Float = 0
                    var hasEdgeTanRef = false
                    var sumText: Float = 0, sumTexture: Float = 0, sumSpecular: Float = 0
                    var sumCrossTex: Float = 0, sumRawContrast: Float = 0
                    var sumChromaContrast: Float = 0, sumBilateralSym: Float = 0, sumBgNoise: Float = 0
                    var sumTexTanX: Float = 0, sumTexTanY: Float = 0
                    var refTexTanX: Float = 0, refTexTanY: Float = 0
                    var hasTexTanRef = false
                    var sumAneProtect: Float = 0, maxAneProtect: Float = 0
                    var sumAneDefect: Float = 0, maxAneDefect: Float = 0
                    var aneSeedVotes = 0, aneActiveVotes = 0
                    var sumAneActive: Float = 0, aneHairVotes = 0

                    for p in compIndices {
                        let cx = p % cw
                        let cy = p / cw
                        let tx = coreLocalX0 + cx
                        let ty = coreLocalY0 + cy
                        let tIdx = ty * w + tx
                        let zVal = max(hair.ridgeStrength[tIdx], zBlack[tIdx])
                        let cVal = max(0.025, bthMax[tIdx])
                        sumZ += zVal
                        if zVal > maxZ { maxZ = zVal }
                        sumRawContrast += cVal
                        sumChromaContrast += chromaAnomaly[tIdx]
                        sumBgNoise += bgNoise[tIdx]
                        sumBilateralSym += symmetricBaselineRatio(
                            luma: analysisLuma, width: w, height: h,
                            x: tx, y: ty, isBright: false,
                            scales: [5.0, 11.0, 19.0, 28.0]
                        )
                        sumEdge += maps.edgeShield[tIdx]
                        let eb16 = maps.edgeBand16[tIdx]
                        sumEdgeBand16 += eb16
                        if eb16 > 0.05 {
                            var etx = maps.edgeTangentX[tIdx]
                            var ety = maps.edgeTangentY[tIdx]
                            if !hasEdgeTanRef {
                                refEdgeTanX = etx; refEdgeTanY = ety; hasEdgeTanRef = true
                            } else if etx * refEdgeTanX + ety * refEdgeTanY < 0 {
                                etx = -etx; ety = -ety
                            }
                            sumEdgeTanX += etx * eb16
                            sumEdgeTanY += ety * eb16
                        }
                        sumText += maps.textShield[tIdx]
                        sumTexture += maps.textureShield[tIdx]
                        sumSpecular += maps.specularShield[tIdx]
                        if hasDir && zDir[tIdx] >= zDustThresh * 0.78 {
                            sumCrossTex += 1.0
                        }
                        var ttx = maps.textureTangentX[tIdx]
                        var tty = maps.textureTangentY[tIdx]
                        if !hasTexTanRef {
                            refTexTanX = ttx; refTexTanY = tty; hasTexTanRef = true
                        } else if ttx * refTexTanX + tty * refTexTanY < 0 {
                            ttx = -ttx; tty = -tty
                        }
                        sumTexTanX += ttx
                        sumTexTanY += tty

                        let pProt = aMaps.protect[tIdx]
                        let pB = settings.dustLightDetection ? aMaps.brightDust[tIdx] : 0.0
                        let pD = settings.dustDarkDetection ? aMaps.darkDust[tIdx] : 0.0
                        let pH = aMaps.hair[tIdx]
                        let pDef = max(pB, max(pD, pH))
                        sumAneProtect += pProt
                        if pProt > maxAneProtect { maxAneProtect = pProt }
                        sumAneDefect += pDef
                        if pDef > maxAneDefect { maxAneDefect = pDef }
                        if let thresh = aneThresholds {
                            if pDef >= thresh.hairSeedThresh { aneSeedVotes += 1 }
                            if pDef >= thresh.hairGrowThresh {
                                aneActiveVotes += 1
                                sumAneActive += pDef
                                aneHairVotes += 1
                            }
                        }
                    }

                    let globalBounds = PixelRect(
                        x: coreRect.x + minX,
                        y: coreRect.y + minY,
                        width: bw,
                        height: bh
                    )
                    candidates.append(TileCandidate(
                        bounds: globalBounds,
                        localMask: localMask,
                        area: area,
                        brightVotes: 0,
                        darkVotes: area,
                        hairVotes: area,
                        smudgeVotes: 0,
                        sumZ: sumZ,
                        maxZ: maxZ,
                        sumEdge: sumEdge,
                        sumEdgeBand16: sumEdgeBand16,
                        sumEdgeTanX: sumEdgeTanX,
                        sumEdgeTanY: sumEdgeTanY,
                        sumText: sumText,
                        sumTexture: sumTexture,
                        sumSpecular: sumSpecular,
                        sumCrossTexture: sumCrossTex,
                        sumRawContrast: sumRawContrast,
                        sumChromaContrast: sumChromaContrast,
                        sumBilateralSym: sumBilateralSym,
                        sumBgNoise: sumBgNoise,
                        sumTexTanX: sumTexTanX,
                        sumTexTanY: sumTexTanY,
                        touchesInternalSeam: touchesSeam,
                        sumAneProtect: sumAneProtect,
                        maxAneProtect: maxAneProtect,
                        sumAneDefect: sumAneDefect,
                        maxAneDefect: maxAneDefect,
                        aneSeedVotes: aneSeedVotes,
                        aneActiveVotes: aneActiveVotes,
                        sumAneActive: sumAneActive,
                        aneBrightVotes: 0,
                        aneDarkVotes: 0,
                        aneHairVotes: aneHairVotes,
                        isIsolatedDarkHairRescue: true
                    ))
                }
            }
        }

        if highRecallMode && candidates.count > maxProposalsPerTile {
            candidates.sort { lhs, rhs in
                if lhs.touchesInternalSeam != rhs.touchesInternalSeam {
                    return lhs.touchesInternalSeam && !rhs.touchesInternalSeam
                }
                let pL = proposalProminence(lhs)
                let pR = proposalProminence(rhs)
                if abs(pL - pR) > 1e-5 { return pL > pR }
                if lhs.bounds.y != rhs.bounds.y { return lhs.bounds.y < rhs.bounds.y }
                return lhs.bounds.x < rhs.bounds.x
            }
            candidates.removeSubrange(maxProposalsPerTile..<candidates.count)
        }

        let fusionCclMs = (CFAbsoluteTimeGetCurrent() - cclStart) * 1000.0
        let quantCacheStart = CFAbsoluteTimeGetCurrent()
        let quantizedTileCache = aneMaps.map { QuantizedProbabilityCache(maps: $0, clipRect: coreRect) }
        let fusionQuantCacheMs = (CFAbsoluteTimeGetCurrent() - quantCacheStart) * 1000.0
        let fusionAndCCLMs = (CFAbsoluteTimeGetCurrent() - fusionStart) * 1000.0

        return TileDetectionOutput(
            candidates: candidates,
            protectionMaps: retainProtectionMaps ? maps : nil,
            defocusMap: defocusMap,
            quantizedTileCache: quantizedTileCache,
            protectionMapsMs: protectionMapsMs,
            tangentAndDefocusMs: tangentAndDefocusMs,
            specializedMs: specElapsedMs,
            specMatMs: specOut.matMs,
            specBokehMs: specOut.bokehMs,
            specSmudgeMs: specOut.smudgeMs,
            hairMs: hairMs,
            topHatMs: topHatMs,
            aneMs: aneElapsedMs,
            aneFeaturesMs: aneMaps?.featuresMs ?? 0,
            anePredictMs: aneMaps?.predictMs ?? 0,
            fusionAndCCLMs: fusionAndCCLMs,
            fusionAneHystMs: fusionAneHystMs,
            fusionPassAMs: fusionPassAMs,
            fusionHcGrowMs: fusionHcGrowMs,
            fusionPassBMs: fusionPassBMs,
            fusionCclMs: fusionCclMs,
            fusionQuantCacheMs: fusionQuantCacheMs,
            suppressedZoneCount: suppressedZoneCount,
            suppressedProtectCount: suppressedProtectCount
        )
    }

    private static func runSpecializedDetectorsForTile(
        lStar: [Float],
        labA: [Float],
        labB: [Float],
        tangentField: LocalTangentFieldResult,
        defocusMap: DefocusMapResult,
        width: Int,
        height: Int,
        tileRect: PixelRect,
        effectiveZone: [UInt8],
        explicitProtect: [UInt8],
        textShield: [Float],
        edgeShield: [Float],
        edgeBand16: [Float],
        specularShield: [Float],
        textureShield: [Float],
        profile: MaterialProfile,
        settings: RetouchSettings,
        zones: [RetouchZone]
    ) -> (
        brightDust: BitMask,
        darkDust: BitMask,
        hair: BitMask,
        digitProtectMask: BitMask,
        defocusUncertain: BitMask,
        defocusConfirmedBright: BitMask,
        defocusConfirmedDark: BitMask,
        smudgeMask: BitMask,
        smudgeUncertainMask: BitMask,
        smudgeIsBrightMask: BitMask,
        compactTangentVerified: BitMask,
        tangentZMap: [Float],
        matMs: Double,
        bokehMs: Double,
        smudgeMs: Double
    ) {
        let count = width * height
        var bright = BitMask(width: width, height: height)
        var dark = BitMask(width: width, height: height)
        var hair = BitMask(width: width, height: height)
        var digitProtect = BitMask(width: width, height: height)
        var defocusUncertain = BitMask(width: width, height: height)
        var defocusConfirmedBright = BitMask(width: width, height: height)
        var defocusConfirmedDark = BitMask(width: width, height: height)
        var smudgeMask = BitMask(width: width, height: height)
        var smudgeUncertainMask = BitMask(width: width, height: height)
        var smudgeIsBrightMask = BitMask(width: width, height: height)
        var compactVerified = BitMask(width: width, height: height)
        var tangentZMap = [Float](repeating: 0, count: count)

        func mergeSpecialized(_ out: SpecializedDetectionOutput, copyDigitProtect: Bool = false, isDefocusBokeh: Bool = false, offsetX: Int = 0, offsetY: Int = 0) {
            bright.union(out.brightDustMask, offsetX: offsetX, offsetY: offsetY)
            dark.union(out.darkDustMask, offsetX: offsetX, offsetY: offsetY)
            if isDefocusBokeh {
                defocusConfirmedBright.union(out.brightDustMask, offsetX: offsetX, offsetY: offsetY)
                defocusConfirmedDark.union(out.darkDustMask, offsetX: offsetX, offsetY: offsetY)
            }
            hair.union(out.hairMask, offsetX: offsetX, offsetY: offsetY)
            if copyDigitProtect {
                digitProtect.union(out.protectMask, offsetX: offsetX, offsetY: offsetY)
            }
            defocusUncertain.union(out.uncertainMask, offsetX: offsetX, offsetY: offsetY)
            smudgeMask.union(out.smudgeMask, offsetX: offsetX, offsetY: offsetY)
            smudgeUncertainMask.union(out.smudgeUncertainMask, offsetX: offsetX, offsetY: offsetY)
            smudgeIsBrightMask.union(out.smudgeIsBrightMask, offsetX: offsetX, offsetY: offsetY)
            compactVerified.union(out.compactTangentVerifiedMask, offsetX: offsetX, offsetY: offsetY)
            if offsetX == 0 && offsetY == 0 && out.tangentZMap.count == count {
                for i in 0..<count where out.tangentZMap[i] > tangentZMap[i] {
                    tangentZMap[i] = out.tangentZMap[i]
                }
            } else if !out.tangentZMap.isEmpty {
                let sw = out.width
                let sh = out.height
                if out.tangentZMap.count == sw * sh {
                    for sy in 0..<sh {
                        let dy = offsetY + sy
                        guard dy >= 0, dy < height else { continue }
                        let sRow = sy * sw
                        let dRow = dy * width + offsetX
                        for sx in 0..<sw {
                            let dx = offsetX + sx
                            guard dx >= 0, dx < width else { continue }
                            let v = out.tangentZMap[sRow + sx]
                            if v > tangentZMap[dRow + sx] {
                                tangentZMap[dRow + sx] = v
                            }
                        }
                    }
                }
            }
        }

        func sliceFloat(_ src: [Float], rect r: PixelRect) -> [Float] {
            guard src.count == count else { return [] }
            var dst = [Float](repeating: 0, count: r.area)
            for sy in 0..<r.height {
                let sOff = (r.y + sy) * width + r.x
                let dOff = sy * r.width
                dst[dOff..<(dOff + r.width)] = src[sOff..<(sOff + r.width)]
            }
            return dst
        }

        func sliceBytes(_ src: [UInt8], rect r: PixelRect) -> [UInt8] {
            guard src.count == count else { return [] }
            var dst = [UInt8](repeating: 0, count: r.area)
            for sy in 0..<r.height {
                let sOff = (r.y + sy) * width + r.x
                let dOff = sy * r.width
                dst[dOff..<(dOff + r.width)] = src[sOff..<(sOff + r.width)]
            }
            return dst
        }

        func dispatchSingleMaterial(
            _ mat: MaterialProfile,
            subLStar: [Float],
            subTangent: LocalTangentFieldResult,
            sw: Int,
            sh: Int,
            mask: [UInt8],
            subExplicitProtect: [UInt8],
            subTextShield: [Float],
            subEdgeShield: [Float],
            ox: Int,
            oy: Int
        ) {
            switch mat {
            case .fdmDark:
                let out = SpecializedDetectors.detectAllAngleTangent1D(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    halfWindow: 9, edgeErodePx: profile == .autoMaterial ? 4 : 12, isBrushedMetal: false,
                    tangentFilterEnabled: settings.tangentFilterEnabled,
                    enableHairTipTracking: settings.enableHairTipTracking
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .fdmLight, .fdmPrint:
                let out = SpecializedDetectors.detectAllAngleTangent1D(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    halfWindow: 10, edgeErodePx: profile == .autoMaterial ? 4 : 12, isBrushedMetal: false,
                    tangentFilterEnabled: settings.tangentFilterEnabled,
                    enableHairTipTracking: settings.enableHairTipTracking
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .brushedMetal:
                let out = SpecializedDetectors.detectAllAngleTangent1D(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    halfWindow: 10, edgeErodePx: profile == .autoMaterial ? 4 : 12, isBrushedMetal: true,
                    tangentFilterEnabled: settings.tangentFilterEnabled,
                    enableHairTipTracking: settings.enableHairTipTracking
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .glassDisplay:
                let out = SpecializedDetectors.detectGlossyPlasticAndGlassV2(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isGlassDisplay: true,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking
                )
                mergeSpecialized(out, copyDigitProtect: true, offsetX: ox, offsetY: oy)
            case .glossyPlastic:
                let out = SpecializedDetectors.detectGlossyPlasticAndGlassV2(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isGlassDisplay: false,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .metal:
                let out = SpecializedDetectors.detectTextureAwareLoGMAD(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isAnodizedMetal: true, isComplexTexture: false,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking,
                    detectHairs: false
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .mattePlastic:
                let out = SpecializedDetectors.detectTextureAwareLoGMAD(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isAnodizedMetal: false, isComplexTexture: false,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking,
                    detectHairs: false
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .complexTexture:
                let out = SpecializedDetectors.detectTextureAwareLoGMAD(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isAnodizedMetal: false, isComplexTexture: true,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking,
                    detectHairs: false
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .autoMaterial:
                let out = SpecializedDetectors.detectTextureAwareLoGMAD(
                    lStar: subLStar, tangentField: subTangent, width: sw, height: sh,
                    isAnodizedMetal: false, isComplexTexture: false,
                    inclusionMask: mask, protectMask: subExplicitProtect, textShield: subTextShield, edgeShield: subEdgeShield,
                    detectBright: settings.dustLightDetection, detectDark: settings.dustDarkDetection,
                    sensitivity: settings.sensitivity, hairSensitivity: settings.hairSensitivity,
                    enableHairTipTracking: settings.enableHairTipTracking,
                    detectHairs: false
                )
                mergeSpecialized(out, offsetX: ox, offsetY: oy)
            case .custom:
                break
            }
        }

        let enabledMatZones = zones.filter {
            $0.enabled && $0.kind != .protect && (
                $0.kind == .materialFDM ||
                $0.kind == .materialPlastic ||
                $0.kind == .materialGlass ||
                $0.materialOverride != nil
            ) && !$0.rect.intersection(tileRect).isEmpty
        }

        let specMatStart = CFAbsoluteTimeGetCurrent()
        if enabledMatZones.isEmpty {
            dispatchSingleMaterial(
                profile, subLStar: lStar, subTangent: tangentField, sw: width, sh: height,
                mask: effectiveZone, subExplicitProtect: explicitProtect, subTextShield: textShield, subEdgeShield: edgeShield,
                ox: 0, oy: 0
            )
        } else {
            var masksByProfile: [MaterialProfile: [UInt8]] = [:]
            var boundsByProfile: [MaterialProfile: (minX: Int, minY: Int, maxX: Int, maxY: Int)] = [:]
            let fallbackProfile: MaterialProfile = (profile == .autoMaterial || profile == .custom) ? .mattePlastic : profile

            for ly in 0..<height {
                let gy = tileRect.y + ly
                let row = ly * width
                for lx in 0..<width where effectiveZone[row + lx] != 0 {
                    let gx = tileRect.x + lx
                    let resolved = ZoneMaskCombiner.dominantMaterialProfile(
                        atX: gx,
                        y: gy,
                        zones: zones,
                        defaultProfile: fallbackProfile
                    )
                    let key = (resolved == .autoMaterial || resolved == .custom) ? .mattePlastic : resolved
                    if masksByProfile[key] == nil {
                        masksByProfile[key] = [UInt8](repeating: 0, count: count)
                        boundsByProfile[key] = (lx, ly, lx, ly)
                    } else if var b = boundsByProfile[key] {
                        if lx < b.minX { b.minX = lx }
                        if lx > b.maxX { b.maxX = lx }
                        if ly < b.minY { b.minY = ly }
                        if ly > b.maxY { b.maxY = ly }
                        boundsByProfile[key] = b
                    }
                    masksByProfile[key]![row + lx] = 1
                }
            }

            for (mat, mask) in masksByProfile {
                guard let b = boundsByProfile[mat], b.maxX >= b.minX, b.maxY >= b.minY else { continue }
                let subRect = PixelRect(
                    x: b.minX, y: b.minY,
                    width: b.maxX - b.minX + 1, height: b.maxY - b.minY + 1
                ).expanded(by: 24, clampedToWidth: width, height: height)
                guard subRect.width >= 12 && subRect.height >= 12 else { continue }
                if subRect.area < (count * 72) / 100 {
                    let subL = sliceFloat(lStar, rect: subRect)
                    let subTan = LocalTangentFieldResult(
                        width: subRect.width,
                        height: subRect.height,
                        lStar: subL,
                        tx: sliceFloat(tangentField.tx, rect: subRect),
                        ty: sliceFloat(tangentField.ty, rect: subRect),
                        coherence: sliceFloat(tangentField.coherence, rect: subRect),
                        thetaDeg: sliceFloat(tangentField.thetaDeg, rect: subRect),
                        sobelGradMag: sliceFloat(tangentField.sobelGradMag, rect: subRect)
                    )
                    dispatchSingleMaterial(
                        mat,
                        subLStar: subL,
                        subTangent: subTan,
                        sw: subRect.width,
                        sh: subRect.height,
                        mask: sliceBytes(mask, rect: subRect),
                        subExplicitProtect: sliceBytes(explicitProtect, rect: subRect),
                        subTextShield: sliceFloat(textShield, rect: subRect),
                        subEdgeShield: sliceFloat(edgeShield, rect: subRect),
                        ox: subRect.x,
                        oy: subRect.y
                    )
                } else {
                    dispatchSingleMaterial(
                        mat, subLStar: lStar, subTangent: tangentField, sw: width, sh: height,
                        mask: mask, subExplicitProtect: explicitProtect, subTextShield: textShield, subEdgeShield: edgeShield,
                        ox: 0, oy: 0
                    )
                }
            }
        }
        let specMatMs = (CFAbsoluteTimeGetCurrent() - specMatStart) * 1000.0

        // Out-of-focus bokeh dust & wide-hair detector on DefocusMap soft interior regions
        let specBokehStart = CFAbsoluteTimeGetCurrent()
        if settings.defocusDustSensitivity > 0.02 && defocusMap.defocusedFraction > 0.005 {
            let bokehOut = SpecializedDetectors.detectDefocusedBokeh(
                lStar: lStar,
                aStar: labA,
                bStar: labB,
                defocusMap: defocusMap,
                width: width,
                height: height,
                protectMask: explicitProtect,
                textShield: textShield,
                edgeShield: edgeShield,
                detectBright: settings.dustLightDetection,
                detectDark: settings.dustDarkDetection,
                defocusSensitivity: settings.defocusDustSensitivity
            )
            mergeSpecialized(bokehOut, isDefocusBokeh: true)
        }
        let specBokehMs = (CFAbsoluteTimeGetCurrent() - specBokehStart) * 1000.0

        // Multi-scale semi-transparent smudge detector (CIE L* + Δa*/Δb*)
        let specSmudgeStart = CFAbsoluteTimeGetCurrent()
        if settings.smudgeSensitivity > 0.05 {
            let smudgeOut = SpecializedDetectors.detectSmudges(
                lStar: lStar,
                aStar: labA,
                bStar: labB,
                width: width,
                height: height,
                inclusionMask: effectiveZone,
                protectMask: explicitProtect,
                textShield: textShield,
                edgeShield: edgeShield,
                edgeBand16: edgeBand16,
                specularShield: specularShield,
                textureShield: textureShield,
                detectBright: settings.dustLightDetection,
                detectDark: settings.dustDarkDetection,
                smudgeSensitivity: settings.smudgeSensitivity
            )
            mergeSpecialized(smudgeOut)
        }
        let specSmudgeMs = (CFAbsoluteTimeGetCurrent() - specSmudgeStart) * 1000.0

        return (bright, dark, hair, digitProtect, defocusUncertain, defocusConfirmedBright, defocusConfirmedDark, smudgeMask, smudgeUncertainMask, smudgeIsBrightMask, compactVerified, tangentZMap, specMatMs, specBokehMs, specSmudgeMs)
    }

    @inline(__always)
    private static func proposalProminence(_ c: TileCandidate) -> Float {
        let fArea = Float(max(1, c.area))
        let meanZ = c.sumZ / fArea
        let meanChroma = c.sumChromaContrast / fArea
        let meanText = c.sumText / fArea
        let meanEdge = c.sumEdge / fArea
        let shieldWeight = max(0.25, 1.0 - 0.50 * meanText - 0.40 * meanEdge)
        return (meanZ * sqrt(Float(min(c.area, 400))) + meanChroma * 15.0 + c.maxZ * 0.5) * shieldWeight
    }

    @inline(__always)
    private static func symmetricBaselineRatio(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        isBright: Bool,
        scales: [Float]
    ) -> Float {
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0
        let fx = Float(x)
        let fy = Float(y)
        var bestRatio: Float = 0.0

        for d in scales {
            let diag = d * 0.70710677
            @inline(__always)
            func sample(_ sx: Float, _ sy: Float) -> Float {
                let ix = min(max(Int(sx.rounded()), 0), width - 1)
                let iy = min(max(Int(sy.rounded()), 0), height - 1)
                return luma[iy * width + ix]
            }
            @inline(__always)
            func axis(_ dx: Float, _ dy: Float) -> Float {
                let dp = sign * (center - sample(fx + dx, fy + dy))
                let dn = sign * (center - sample(fx - dx, fy - dy))
                guard dp > 0.002 && dn > 0.002 else { return 0.0 }
                return 0.5 * (dp + dn)
            }
            var c0 = axis(d, 0)
            var c1 = axis(0, d)
            var c2 = axis(diag, diag)
            var c3 = axis(-diag, diag)
            if c0 > c1 { swap(&c0, &c1) }
            if c2 > c3 { swap(&c2, &c3) }
            if c0 > c2 { swap(&c0, &c2) }
            if c1 > c3 { swap(&c1, &c3) }
            if c1 > c2 { swap(&c1, &c2) }
            if c3 > 1e-5 {
                let ratio = c1 / c3
                if ratio > bestRatio { bestRatio = ratio }
            }
        }
        return min(max(bestRatio, 0.0), 1.0)
    }

    /// 4-axis bipolar ramp-invariant contrast check.
    /// Evaluates `L(p) - 0.5*(L(p+d*u) + L(p-d*u))` along 0, 45, 90, 135 deg and requires
    /// at least 3 of 4 axes (2nd smallest >= minContrast) to show matching polarity.
    @inline(__always)
    private static func passesSymmetricBaselineCheck(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        isBright: Bool,
        scales: [Float],
        minContrast: Float,
        minRequiredAxes: Int = 3
    ) -> Bool {
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0

        @inline(__always)
        func sampleExtrap(_ sx: Float, _ sy: Float) -> Float {
            let ix = Int(sx.rounded())
            let iy = Int(sy.rounded())
            let mx: Int
            let rx: Int
            if ix < 0 {
                mx = 0
                rx = min(-ix, width - 1)
            } else if ix >= width {
                mx = width - 1
                rx = max(width - 1 - (ix - (width - 1)), 0)
            } else {
                mx = -1
                rx = ix
            }
            let my: Int
            let ry: Int
            if iy < 0 {
                my = 0
                ry = min(-iy, height - 1)
            } else if iy >= height {
                my = height - 1
                ry = max(height - 1 - (iy - (height - 1)), 0)
            } else {
                my = -1
                ry = iy
            }
            if mx == -1 && my == -1 {
                return luma[ry * width + rx]
            }
            let edgeX = mx == -1 ? rx : mx
            let edgeY = my == -1 ? ry : my
            return 2.0 * luma[edgeY * width + edgeX] - luma[ry * width + rx]
        }

        let fx = Float(x)
        let fy = Float(y)
        let sideFloor = max(0.003, minContrast * 0.20)
        for d in scales {
            let diag = d * 0.70710677
            @inline(__always)
            func axisScore(_ dx: Float, _ dy: Float) -> Float {
                let lp = sampleExtrap(fx + dx, fy + dy)
                let ln = sampleExtrap(fx - dx, fy - dy)
                let dp = sign * (center - lp)
                let dn = sign * (center - ln)
                // Must stand out on both sides and not straddle a sustained asymmetric step > 0.11
                guard dp >= sideFloor && dn >= sideFloor else { return 0.0 }
                if abs(lp - ln) > max(0.11, 2.2 * min(dp, dn)) { return 0.0 }
                return 0.5 * (dp + dn)
            }

            var c0 = axisScore(d, 0)
            var c1 = axisScore(0, d)
            var c2 = axisScore(diag, diag)
            var c3 = axisScore(-diag, diag)

            // Sort 4 floats in-place using a minimal sorting network
            if c0 > c1 { swap(&c0, &c1) }
            if c2 > c3 { swap(&c2, &c3) }
            if c0 > c2 { swap(&c0, &c2) }
            if c1 > c3 { swap(&c1, &c3) }
            if c1 > c2 { swap(&c1, &c2) }

            let axisVal = minRequiredAxes <= 2 ? c2 : c1
            if axisVal >= minContrast {
                return true
            }
        }
        return false
    }

    private static func robustZWithNoiseCap(
        _ response: [Float],
        hfNoise: [Float],
        edgeShield: [Float]?,
        width: Int,
        height: Int,
        windowRadius: Int,
        sigmaFloor: Float,
        minNoiseCap: Float? = nil
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let (unmaskedMu, unmaskedMad) = MorphologyEngine.localMeanAndMAD(response, width: width, height: height, windowRadius: windowRadius)
        let mu: [Float]
        let mad: [Float]
        if let es = edgeShield {
            var validMask = [Float](repeating: 0, count: count)
            var maskedResp = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let v: Float = es[i] < 0.45 ? 1.0 : 0.0
                validMask[i] = v
                maskedResp[i] = response[i] * v
            }
            let validFrac = MorphologyEngine.boxFilter(validMask, width: width, height: height, radius: windowRadius)
            let numMu = MorphologyEngine.boxFilter(maskedResp, width: width, height: height, radius: windowRadius)
            var muArr = [Float](repeating: 0, count: count)
            var maskedAbsDev = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let mVal = validFrac[i] >= 0.25 ? (numMu[i] / validFrac[i]) : unmaskedMu[i]
                muArr[i] = mVal
                maskedAbsDev[i] = abs(response[i] - mVal) * validMask[i]
            }
            let numMad = MorphologyEngine.boxFilter(maskedAbsDev, width: width, height: height, radius: windowRadius)
            var madArr = [Float](repeating: 0, count: count)
            for i in 0..<count {
                madArr[i] = validFrac[i] >= 0.25 ? (numMad[i] / validFrac[i]) : unmaskedMad[i]
            }
            mu = muArr
            mad = madArr
        } else {
            mu = unmaskedMu
            mad = unmaskedMad
        }

        var z = [Float](repeating: 0, count: count)
        let floorVal = max(sigmaFloor, 1e-6)
        response.withUnsafeBufferPointer { rPtr in
            mu.withUnsafeBufferPointer { mPtr in
                mad.withUnsafeBufferPointer { sPtr in
                    hfNoise.withUnsafeBufferPointer { hPtr in
                        z.withUnsafeMutableBufferPointer { zPtr in
                            guard let r = rPtr.baseAddress,
                                  let m = mPtr.baseAddress,
                                  let s = sPtr.baseAddress,
                                  let hf = hPtr.baseAddress,
                                  let out = zPtr.baseAddress else { return }
                            for i in 0..<count {
                                // Cap local MAD using high-frequency noise & local mean so isolated large specks
                                // do not self-mask while repeating knurled/periodic textures retain full variance.
                                let defaultFloor: Float = (windowRadius <= 48 && hf[i] < 0.0012 && m[i] < 0.010) ? 0.006 : 0.014
                                let baseNoiseFloor: Float = minNoiseCap ?? defaultFloor
                                let noiseCap = max(baseNoiseFloor, max(2.4 * hf[i], 0.95 * m[i]))
                                let localSig = min(s[i], noiseCap)
                                let denom = localSig > floorVal ? localSig : floorVal
                                out[i] = (r[i] - m[i]) / denom
                            }
                        }
                    }
                }
            }
        }
        return z
    }

    // MARK: - Cross-Tile Seam Merging

    private static func mergeSeamTouchingCandidates(
        _ input: [TileCandidate],
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> [TileCandidate] {
        var seamIndices: [Int] = []
        var nonSeam: [TileCandidate] = []
        seamIndices.reserveCapacity(input.count / 4)
        nonSeam.reserveCapacity(input.count)

        for (i, c) in input.enumerated() {
            if c.touchesInternalSeam {
                seamIndices.append(i)
            } else {
                nonSeam.append(c)
            }
        }
        guard seamIndices.count > 1 else {
            return input
        }

        let seamItems = seamIndices.map { input[$0] }
        let n = seamItems.count
        var parent = Array(0..<n)

        func find(_ x: Int) -> Int {
            var cur = x
            while parent[cur] != cur {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        func unite(_ a: Int, _ b: Int) {
            let ra = find(a)
            let rb = find(b)
            if ra != rb { parent[rb] = ra }
        }

        for i in 0..<n {
            let a = seamItems[i]
            let aExp = a.bounds.expanded(by: 1, clampedToWidth: imageWidth, height: imageHeight)
            for j in (i + 1)..<n {
                let b = seamItems[j]
                if a.isIsolatedDarkHairRescue != b.isIsolatedDarkHairRescue { continue }
                if aExp.intersection(b.bounds).isEmpty { continue }
                if masksAre8Adjacent(a, b) {
                    unite(i, j)
                }
            }
        }

        var groups: [Int: [TileCandidate]] = [:]
        for i in 0..<n {
            groups[find(i), default: []].append(seamItems[i])
        }

        var result = nonSeam
        for (_, group) in groups {
            if group.count == 1 {
                result.append(group[0])
                continue
            }
            var unionRect = group[0].bounds
            for item in group.dropFirst() {
                unionRect = unionRect.union(item.bounds)
            }
            var unionMask = BitMask(width: unionRect.width, height: unionRect.height)
            var area = 0
            var brightVotes = 0
            var darkVotes = 0
            var hairVotes = 0
            var smudgeVotes = 0
            var sumZ: Float = 0
            var maxZ: Float = 0
            var sumEdge: Float = 0
            var sumEdgeBand16: Float = 0
            var sumEdgeTanX: Float = 0
            var sumEdgeTanY: Float = 0
            var refEdgeTanX: Float = 0
            var refEdgeTanY: Float = 0
            var hasEdgeTanRef = false
            var sumText: Float = 0
            var sumTexture: Float = 0
            var sumSpecular: Float = 0
            var sumCrossTex: Float = 0
            var sumRawContrast: Float = 0
            var sumChromaContrast: Float = 0
            var sumBilateralSym: Float = 0
            var sumBgNoise: Float = 0
            var sumTexTanX: Float = 0
            var sumTexTanY: Float = 0
            var refTexTanX: Float = 0
            var refTexTanY: Float = 0
            var hasTexTanRef = false
            var sumAneProtect: Float = 0
            var maxAneProtect: Float = 0
            var sumAneDefect: Float = 0
            var maxAneDefect: Float = 0
            var aneSeedVotes = 0
            var aneActiveVotes = 0
            var sumAneActive: Float = 0
            var aneBrightVotes = 0
            var aneDarkVotes = 0
            var aneHairVotes = 0
            var compactTangentVotes = 0
            var sumTangentZ: Float = 0
            var maxTangentZ: Float = 0
            var defocusUncertainVotes = 0
            var defocusConfirmedVotes = 0
            var smudgeVerifiedVotes = 0
            var smudgeConfirmedVotes = 0

            for item in group {
                unionMask.union(
                    item.localMask,
                    offsetX: item.bounds.x - unionRect.x,
                    offsetY: item.bounds.y - unionRect.y
                )
                area += item.area
                brightVotes += item.brightVotes
                darkVotes += item.darkVotes
                hairVotes += item.hairVotes
                smudgeVotes += item.smudgeVotes
                sumZ += item.sumZ
                maxZ = max(maxZ, item.maxZ)
                sumEdge += item.sumEdge
                sumEdgeBand16 += item.sumEdgeBand16
                var etx = item.sumEdgeTanX
                var ety = item.sumEdgeTanY
                let eMag = hypot(etx, ety)
                if eMag > 1e-4 {
                    if !hasEdgeTanRef {
                        refEdgeTanX = etx / eMag
                        refEdgeTanY = ety / eMag
                        hasEdgeTanRef = true
                    } else if etx * refEdgeTanX + ety * refEdgeTanY < 0 {
                        etx = -etx
                        ety = -ety
                    }
                    sumEdgeTanX += etx
                    sumEdgeTanY += ety
                }
                sumText += item.sumText
                sumTexture += item.sumTexture
                sumSpecular += item.sumSpecular
                sumCrossTex += item.sumCrossTexture
                sumRawContrast += item.sumRawContrast
                sumChromaContrast += item.sumChromaContrast
                sumBilateralSym += item.sumBilateralSym
                sumBgNoise += item.sumBgNoise
                var ttx = item.sumTexTanX
                var tty = item.sumTexTanY
                let tMag = hypot(ttx, tty)
                if tMag > 1e-4 {
                    if !hasTexTanRef {
                        refTexTanX = ttx / tMag
                        refTexTanY = tty / tMag
                        hasTexTanRef = true
                    } else if ttx * refTexTanX + tty * refTexTanY < 0 {
                        ttx = -ttx
                        tty = -tty
                    }
                    sumTexTanX += ttx
                    sumTexTanY += tty
                }
                sumAneProtect += item.sumAneProtect
                maxAneProtect = max(maxAneProtect, item.maxAneProtect)
                sumAneDefect += item.sumAneDefect
                maxAneDefect = max(maxAneDefect, item.maxAneDefect)
                aneSeedVotes += item.aneSeedVotes
                aneActiveVotes += item.aneActiveVotes
                sumAneActive += item.sumAneActive
                aneBrightVotes += item.aneBrightVotes
                aneDarkVotes += item.aneDarkVotes
                aneHairVotes += item.aneHairVotes
                compactTangentVotes += item.compactTangentVotes
                sumTangentZ += item.sumTangentZ
                maxTangentZ = max(maxTangentZ, item.maxTangentZ)
                defocusUncertainVotes += item.defocusUncertainVotes
                defocusConfirmedVotes += item.defocusConfirmedVotes
                smudgeVerifiedVotes += item.smudgeVerifiedVotes
                smudgeConfirmedVotes += item.smudgeConfirmedVotes
            }

            result.append(TileCandidate(
                bounds: unionRect,
                localMask: unionMask,
                area: area,
                brightVotes: brightVotes,
                darkVotes: darkVotes,
                hairVotes: hairVotes,
                smudgeVotes: smudgeVotes,
                sumZ: sumZ,
                maxZ: maxZ,
                sumEdge: sumEdge,
                sumEdgeBand16: sumEdgeBand16,
                sumEdgeTanX: sumEdgeTanX,
                sumEdgeTanY: sumEdgeTanY,
                sumText: sumText,
                sumTexture: sumTexture,
                sumSpecular: sumSpecular,
                sumCrossTexture: sumCrossTex,
                sumRawContrast: sumRawContrast,
                sumChromaContrast: sumChromaContrast,
                sumBilateralSym: sumBilateralSym,
                sumBgNoise: sumBgNoise,
                sumTexTanX: sumTexTanX,
                sumTexTanY: sumTexTanY,
                touchesInternalSeam: false,
                sumAneProtect: sumAneProtect,
                maxAneProtect: maxAneProtect,
                sumAneDefect: sumAneDefect,
                maxAneDefect: maxAneDefect,
                aneSeedVotes: aneSeedVotes,
                aneActiveVotes: aneActiveVotes,
                sumAneActive: sumAneActive,
                aneBrightVotes: aneBrightVotes,
                aneDarkVotes: aneDarkVotes,
                aneHairVotes: aneHairVotes,
                compactTangentVotes: compactTangentVotes,
                sumTangentZ: sumTangentZ,
                maxTangentZ: maxTangentZ,
                defocusUncertainVotes: defocusUncertainVotes,
                defocusConfirmedVotes: defocusConfirmedVotes,
                smudgeVerifiedVotes: smudgeVerifiedVotes,
                smudgeConfirmedVotes: smudgeConfirmedVotes,
                isIsolatedDarkHairRescue: group[0].isIsolatedDarkHairRescue
            ))
        }

        return result
    }

    private static func masksAre8Adjacent(_ a: TileCandidate, _ b: TileCandidate) -> Bool {
        let overlap = a.bounds.expanded(by: 1, clampedToWidth: Int.max, height: Int.max).intersection(b.bounds)
        guard !overlap.isEmpty else { return false }

        for gy in overlap.y..<overlap.maxY {
            let by = gy - b.bounds.y
            for gx in overlap.x..<overlap.maxX {
                let bx = gx - b.bounds.x
                guard b.localMask[bx, by] else { continue }
                for dy in -1...1 {
                    let ay = (gy + dy) - a.bounds.y
                    guard ay >= 0, ay < a.bounds.height else { continue }
                    for dx in -1...1 {
                        let ax = (gx + dx) - a.bounds.x
                        if ax >= 0, ax < a.bounds.width, a.localMask[ax, ay] {
                            return true
                        }
                    }
                }
            }
        }
        return false
    }

    // MARK: - Geometry, Classification & Calibrated Confidence

    private struct EvaluatedProposal: Sendable {
        let clampedBounds: PixelRect
        let area: Int
        let aspectRatio: Float
        let circularity: Float
        let meanWidth: Float
        let perpRMS: Float
        let maxPerpDev: Float
        let isRulerStraightDarkSeam: Bool
        let meanZ: Float
        let meanRawContrast: Float
        let meanChromaContrast: Float
        let meanTexture: Float
        let texAlignDot: Float
        let defectType: DefectType
        let stage1Confidence: Float
        let passesClassicalGuards: Bool
        let features: [Float]
        let recommendedAlgorithm: RestorationAlgorithm
    }

    private static func evaluateTileCandidate(
        _ item: TileCandidate,
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> EvaluatedProposal {
        let geom = measureShapeGeometry(mask: item.localMask, area: item.area)
        let fArea = Float(max(1, item.area))

        let hairFrac = Float(item.hairVotes) / fArea
        let smudgeFrac = Float(item.smudgeVotes) / fArea
        let meanZ = item.sumZ / fArea
        let meanEdge = item.sumEdge / fArea
        let meanEdgeBand16 = item.sumEdgeBand16 / fArea
        let meanText = item.sumText / fArea
        let meanTexture = item.sumTexture / fArea
        let meanSpecular = item.sumSpecular / fArea
        let crossTexFrac = item.sumCrossTexture / fArea
        let meanRawContrast = item.sumRawContrast / fArea
        let meanChromaContrast = item.sumChromaContrast / fArea
        let meanBilateralSym = item.sumBilateralSym / fArea
        let meanBgNoise = item.sumBgNoise / fArea

        let texLen = hypot(item.sumTexTanX, item.sumTexTanY)
        let texAlignDot: Float
        if texLen > 1e-4 {
            let ttx = item.sumTexTanX / texLen
            let tty = item.sumTexTanY / texLen
            texAlignDot = abs(geom.majorAxisX * ttx + geom.majorAxisY * tty)
        } else {
            texAlignDot = 0.0
        }

        var passesClassical = true

        if settings.preservePeriodicRidges && meanTexture >= 0.28 {
            if texLen > 1e-4 && geom.aspectRatio >= 2.0 && texAlignDot >= 0.927
                && (hairFrac < 0.50 || item.area < 30 || meanRawContrast < 0.12) {
                passesClassical = false
            }
            if item.hairVotes == 0 && smudgeFrac < 0.48 && meanRawContrast < 0.048 && crossTexFrac < 0.15 && meanChromaContrast < 0.055 {
                passesClassical = false
            }
            if meanTexture >= 0.35 && item.hairVotes == 0 && item.area <= 24 && meanRawContrast < 0.10 && meanChromaContrast < 0.055 {
                passesClassical = false
            }
        }

        let maxSpan = max(item.bounds.width, item.bounds.height)
        let isCompactRoundDust = (geom.aspectRatio < 2.0 && maxSpan < 10 && item.area <= 40
            && (item.brightVotes + item.darkVotes) >= item.hairVotes)
            || (geom.aspectRatio < 1.65 && geom.circularity >= 0.55 && maxSpan <= 15 && item.area <= 115
                && (item.brightVotes + item.darkVotes) * 2 >= item.hairVotes)
        let defectType: DefectType
        if (!isCompactRoundDust && hairFrac >= 0.28)
            || (geom.aspectRatio >= 3.2 && geom.skeletonLength >= 12.0 && geom.meanWidth <= 7.5) {
            defectType = .hairOrLint
        } else if (item.smudgeVerifiedVotes >= 60 && smudgeFrac >= 0.20 && item.area >= 90)
            || (smudgeFrac >= 0.50 && item.area >= 180) {
            if item.area > 6500 || meanRawContrast > 0.25 || (meanEdge >= 0.14 && geom.aspectRatio >= 2.5) {
                passesClassical = false
            }
            defectType = .smudge
        } else if item.brightVotes >= item.darkVotes {
            defectType = .brightDust
        } else {
            defectType = .darkDust
        }

        if defectType == .hairOrLint && maxSpan < 10 {
            if item.area < 24 && (meanText >= 0.08 || meanEdgeBand16 >= 0.30 || meanTexture >= 0.25) {
                passesClassical = false
            }
            if item.area < 28 && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 {
                passesClassical = false
            }
        }

        if settings.edgeProtectionStrength >= 0.25 && meanEdgeBand16 >= 0.72 {
            let edgeLen = hypot(item.sumEdgeTanX, item.sumEdgeTanY)
            if edgeLen > 1e-4 {
                let etx = item.sumEdgeTanX / edgeLen
                let ety = item.sumEdgeTanY / edgeLen
                let edgeAlignDot = abs(geom.majorAxisX * etx + geom.majorAxisY * ety)
                if defectType != .hairOrLint || item.hairVotes == 0 {
                    if geom.aspectRatio >= 2.6 && edgeAlignDot >= 0.94 {
                        passesClassical = false
                    }
                } else if meanEdgeBand16 >= 0.92 && geom.aspectRatio >= 2.5 && edgeAlignDot >= 0.97 && meanZ < 6.5 {
                    passesClassical = false
                }
            }
            if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.75 && meanTexture >= 0.65 && item.hairVotes == 0 && meanRawContrast < 0.25 {
                passesClassical = false
            }
            if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 && hairFrac < 0.35 && meanRawContrast < 0.22 {
                passesClassical = false
            }
        }

        // Classical alignment guards for hairs on periodic ridges or bevel edges (for pure-Swift fallback)
        if defectType == .hairOrLint {
            if settings.preservePeriodicRidges && meanTexture >= 0.35 && texAlignDot >= 0.966 {
                passesClassical = false
            }
            if settings.edgeProtectionStrength >= 0.25 && meanEdgeBand16 >= 0.15 {
                let edgeLen = hypot(item.sumEdgeTanX, item.sumEdgeTanY)
                if edgeLen > 1e-4 {
                    let etx = item.sumEdgeTanX / edgeLen
                    let ety = item.sumEdgeTanY / edgeLen
                    let edgeAlignDot = abs(geom.majorAxisX * etx + geom.majorAxisY * ety)
                    if edgeAlignDot >= 0.848 {
                        passesClassical = false
                    }
                }
            }
        } else if meanRawContrast < 0.014 && meanChromaContrast < 0.042 {
            passesClassical = false
        }

        let isRulerStraightDarkSeam = (defectType == .hairOrLint || geom.aspectRatio >= 4.0)
            && item.darkVotes >= item.brightVotes
            && maxSpan >= 85
            && geom.perpRMS <= 1.05
            && geom.maxPerpDev <= 2.6
            && (meanRawContrast >= 0.25 || meanEdge >= 0.14 || meanEdgeBand16 >= 0.25 || (maxSpan >= 130 && geom.perpRMS <= 0.95))
        if isRulerStraightDarkSeam {
            passesClassical = false
        }

        let effectiveZ = 0.72 * meanZ + 0.28 * min(item.maxZ, meanZ * 1.65)
        let zDiff = effectiveZ - settings.minContrastSigma * 0.68
        let snrScore = 1.0 / (1.0 + exp(-0.78 * zDiff))
        let contrastBase: Float = 0.012
        let contrastDenom: Float = defectType == .smudge ? 0.045 : 0.078
        let effectiveContrast = max(meanRawContrast, meanChromaContrast * 0.75)
        let contrastT = min(max((effectiveContrast - contrastBase) / contrastDenom, 0.0), 1.0)
        let contrastSupport = contrastT * contrastT * (3.0 - 2.0 * contrastT)
        let areaSupport: Float = item.area <= 3 ? 0.84 : (item.area <= 6 ? 0.94 : 1.0)
        let hairBonus: Float = (defectType == .hairOrLint && geom.skeletonLength >= 18.0) ? 0.08 : 0.0
        let smudgeBonus: Float = (defectType == .smudge && item.area >= 300) ? 0.07 : 0.0

        let verifiedCurvedThinHair = defectType == .hairOrLint
            && geom.meanWidth <= (item.isIsolatedDarkHairRescue ? 8.5 : 6.2)
            && geom.circularity < (item.isIsolatedDarkHairRescue ? 0.26 : 0.25)
            && geom.perpRMS >= 2.5
            && meanText < 0.12
            && meanEdge < 0.08
            && !isRulerStraightDarkSeam
        let verifiedCrossEdgeHair = defectType == .hairOrLint
            && hairFrac >= 0.55
            && meanEdge < 0.15
            && meanEdgeBand16 < 0.65
            && maxSpan < 250
            && item.area < 1400
        if !verifiedCrossEdgeHair
            && !verifiedCurvedThinHair
            && ((maxSpan >= 250 && (item.area >= 1400 || geom.aspectRatio >= 3.8))
                || (maxSpan >= 190 && meanEdgeBand16 >= 0.30 && (item.area >= 1200 || geom.aspectRatio >= 3.8))) {
            passesClassical = false
        }

        let exemptStrongCompactDust = defectType != .hairOrLint
            && meanRawContrast >= 0.24
            && geom.aspectRatio < 2.2
            && meanEdge < 0.55
        let applyEdgeCliff = (defectType != .hairOrLint || maxSpan >= 220)
            && !exemptStrongCompactDust
            && (meanEdge * settings.edgeProtectionStrength >= 0.24 && item.area >= 15)
        let edgePenalty = 0.38 * meanEdge * settings.edgeProtectionStrength + (applyEdgeCliff ? 0.55 : 0.0)
        let textPenalty = 0.65 * meanText
        if defectType == .hairOrLint && meanSpecular >= 0.65 && settings.specularHighlightProtection >= 0.40 && item.area >= 300 {
            passesClassical = false
        }
        let rawSpecPenalty = (defectType == .darkDust)
            ? 0.0
            : 0.42 * meanSpecular * settings.specularHighlightProtection
        let specPenalty = (defectType == .hairOrLint && meanZ >= 12.0) ? 0.35 * rawSpecPenalty : rawSpecPenalty
        let texPenalty: Float
        if settings.preservePeriodicRidges {
            if defectType == .hairOrLint {
                texPenalty = 0.0
            } else {
                let residualRescue = min(1.0, crossTexFrac * 2.0)
                let strongContrastRescue: Float = meanRawContrast >= 0.06 ? 0.80 : 0.0
                let rescue = max(residualRescue, strongContrastRescue)
                texPenalty = 0.28 * meanTexture * settings.ridgeSuppressionStrength * (1.0 - 0.90 * rescue)
            }
        } else {
            texPenalty = 0.0
        }

        let rawConf = snrScore * (0.74 + 0.26 * contrastSupport) * areaSupport + hairBonus + smudgeBonus - edgePenalty - textPenalty - specPenalty - texPenalty
        let stage1Confidence = min(max(rawConf, 0.0), 0.99)

        let features = ProposalFeatureVector(
            logArea: log1p(Float(item.area)) / 10.0,
            aspectRatio: min(1.0, log1p(max(0.0, geom.aspectRatio - 1.0)) / 3.0),
            circularity: min(max(geom.circularity, 0.0), 1.0),
            skeletonLength: min(1.0, log1p(geom.skeletonLength) / 6.0),
            meanWidth: min(1.0, geom.meanWidth / 32.0),
            zScore: min(max(meanZ / 12.0, 0.0), 1.0),
            rawContrast: min(max(meanRawContrast, 0.0), 1.0),
            chromaContrast: min(max(meanChromaContrast, 0.0), 1.0),
            bilateralSymmetry: min(max(meanBilateralSym, 0.0), 1.0),
            edgeOverlap: min(max(meanEdge, 0.0), 1.0),
            textOverlap: min(max(meanText, 0.0), 1.0),
            textureCoherence: min(max(meanTexture, 0.0), 1.0),
            textureAlignmentCos: min(max(texAlignDot, 0.0), 1.0),
            specularOverlap: min(max(meanSpecular, 0.0), 1.0),
            edgeBandOverlap: min(max(meanEdgeBand16, 0.0), 1.0),
            localNoise: min(max(meanBgNoise / 0.05, 0.0), 1.0)
        ).values

        let recommended: RestorationAlgorithm = recommendedAlgorithm(
            for: defectType,
            area: item.area,
            meanTexture: meanTexture,
            settings: settings
        )

        return EvaluatedProposal(
            clampedBounds: item.bounds.clamped(toWidth: imageWidth, height: imageHeight),
            area: item.area,
            aspectRatio: geom.aspectRatio,
            circularity: geom.circularity,
            meanWidth: geom.meanWidth,
            perpRMS: geom.perpRMS,
            maxPerpDev: geom.maxPerpDev,
            isRulerStraightDarkSeam: isRulerStraightDarkSeam,
            meanZ: meanZ,
            meanRawContrast: meanRawContrast,
            meanChromaContrast: meanChromaContrast,
            meanTexture: meanTexture,
            texAlignDot: texAlignDot,
            defectType: defectType,
            stage1Confidence: stage1Confidence,
            passesClassicalGuards: passesClassical,
            features: features,
            recommendedAlgorithm: recommended
        )
    }

    private static func recommendedAlgorithm(
        for defectType: DefectType,
        area: Int,
        meanTexture: Float,
        settings: RetouchSettings
    ) -> RestorationAlgorithm {
        if settings.preferredAlgorithm != .adaptive {
            return settings.preferredAlgorithm
        }
        switch defectType {
        case .hairOrLint:
            return .directional
        case .smudge:
            return .patchTexture
        case .brightDust, .darkDust:
            if meanTexture > 0.42 && settings.preservePeriodicRidges {
                return .directional
            } else if area <= 36 {
                return .harmonic
            } else if area <= 600 {
                return .telea
            } else {
                return .patchTexture
            }
        }
    }

    private static func finalizeCandidates(
        _ raw: [TileCandidate],
        buffer: ImageBuffer16,
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings,
        useDenseANEFusion: Bool = false
    ) -> (candidates: [DefectCandidate], cachedPool: [CachedDetectionCandidate]) {
        var validItems: [(item: TileCandidate, eval: EvaluatedProposal)] = []
        validItems.reserveCapacity(raw.count)

        for item in raw {
            guard item.area >= settings.minDefectArea && item.area <= settings.maxDefectArea else { continue }
            let eval = evaluateTileCandidate(item, imageWidth: imageWidth, imageHeight: imageHeight, settings: settings)
            validItems.append((item, eval))
        }

        var cachedPool: [CachedDetectionCandidate] = []
        cachedPool.reserveCapacity(validItems.count)

        if useDenseANEFusion {
            let minPossiblePromoteGate: Float = 0.34
            let maxPossibleProtCompGate: Float = 0.58
            var poolIsDarkHairRescue: [Bool] = []
            poolIsDarkHairRescue.reserveCapacity(validItems.count)

            for entry in validItems {
                let item = entry.item
                let e = entry.eval
                let fArea = Float(max(1, e.area))
                let aneProtMean = item.sumAneProtect / fArea
                let aneDefMax = item.maxAneDefect
                let aneActiveMean = item.aneActiveVotes > 0 ? (item.sumAneActive / Float(item.aneActiveVotes)) : (item.sumAneDefect / fArea)
                let aneCore = 0.65 * aneDefMax + 0.35 * aneActiveMean
                let meanBgNoise = item.sumBgNoise / fArea
                let meanEdge = item.sumEdge / fArea
                let meanEdgeBand16 = item.sumEdgeBand16 / fArea
                let meanText = item.sumText / fArea
                let meanTangentZ = item.sumTangentZ / fArea
                let meanBilateralSym = item.sumBilateralSym / fArea

                // Text header / logo shield (strict protectMask & Display Digits Protect already excluded per-pixel)
                if !item.isIsolatedDarkHairRescue && meanText >= 0.35 && (aneCore < minPossiblePromoteGate || aneProtMean >= 0.25) {
                    continue
                }

                let chromaBoost: Float = e.meanChromaContrast >= 0.045
                    ? min(0.18, (e.meanChromaContrast - 0.03) * 1.4)
                    : 0.0
                let tangentBoost: Float = (item.compactTangentVotes > 0 && meanTangentZ >= 4.8 && e.meanRawContrast >= 0.05)
                    ? min(0.14, (meanTangentZ - 4.8) * 0.05)
                    : 0.0
                let jointAneBoost: Float = (aneDefMax >= 0.28 && aneProtMean < 0.30 && meanEdge < 0.22 && meanText < 0.20)
                    ? min(0.22, (aneDefMax - 0.20) * 0.65)
                    : 0.0
                var basePhysConf = min(max(e.stage1Confidence + chromaBoost + tangentBoost + jointAneBoost, 0.0), 0.99)

                var finalType = e.defectType
                var finalRecAlgo = e.recommendedAlgorithm
                var passesPath1Guards = false
                var allowPhysBoost = false

                // Path 1: Confident DustSegANE Primary (NEVER dropped by legacy passesClassicalGuards/meanBgNoise/meanEdge vetoes)
                // Guard only against aligned periodic FDM ridge wave artifacts when preservePeriodicRidges is active.
                if !item.isIsolatedDarkHairRescue && (aneCore >= minPossiblePromoteGate) && (aneProtMean < maxPossibleProtCompGate) {
                    let shapeGeom: ShapeGeometry? = (e.area >= 80)
                        ? measureShapeGeometry(mask: item.localMask, area: item.area)
                        : nil

                    var path1Type = e.defectType
                    var path1RecAlgo = e.recommendedAlgorithm
                    if item.aneActiveVotes > 0 {
                        let isElongatedThinHair = e.aspectRatio >= 2.3
                            && (shapeGeom?.meanWidth ?? 2.0) < 6.8
                            && (shapeGeom?.circularity ?? 0.1) < 0.35
                        let bboxFill = Float(e.area) / Float(max(1, e.clampedBounds.width * e.clampedBounds.height))
                        let isCompactRoundBlob = (e.aspectRatio < 1.85
                            && max(e.clampedBounds.width, e.clampedBounds.height) < 10
                            && e.area <= 40)
                            || (e.aspectRatio < 1.65
                                && max(e.clampedBounds.width, e.clampedBounds.height) <= 15
                                && e.area <= 115
                                && bboxFill >= 0.52)
                        if e.defectType == .smudge && (e.area >= 180 || item.smudgeConfirmedVotes >= 60) {
                            path1Type = .smudge
                        } else if (!isCompactRoundBlob && e.defectType == .hairOrLint && (e.area < 80 || isElongatedThinHair))
                            || (!isCompactRoundBlob && isElongatedThinHair && item.aneHairVotes * 3 >= item.aneActiveVotes)
                        {
                            path1Type = .hairOrLint
                        } else if item.aneBrightVotes > item.aneDarkVotes {
                            path1Type = .brightDust
                        } else if item.aneDarkVotes > item.aneBrightVotes {
                            path1Type = .darkDust
                        } else if isCompactRoundBlob {
                            path1Type = item.brightVotes >= item.darkVotes ? .brightDust : .darkDust
                        } else if e.defectType == .hairOrLint && e.area >= 80 && !isElongatedThinHair {
                            path1Type = .darkDust
                        }
                        path1RecAlgo = recommendedAlgorithm(
                            for: path1Type,
                            area: e.area,
                            meanTexture: e.meanTexture,
                            settings: settings
                        )
                    }

                    let crossTexFrac = item.sumCrossTexture / fArea
                    let isAlignedPeriodicRidgeWave = settings.preservePeriodicRidges
                        && e.meanTexture >= 0.35
                        && item.compactTangentVotes == 0
                        && crossTexFrac < 0.15
                        && e.meanRawContrast < 0.08
                        && (path1Type != .hairOrLint || e.texAlignDot >= 0.93)

                    var macroOK = !isAlignedPeriodicRidgeWave && !e.isRulerStraightDarkSeam
                    // Thick-blob macro cavity & bevel-glint guard (leaves specks <= 115 px, clean smooth bright bokeh & thin hairs untouched)
                    if macroOK && path1Type != .hairOrLint && e.area >= 120 {
                        let mw = shapeGeom?.meanWidth
                            ?? Float(e.area) / max(1.0, Float(max(e.clampedBounds.width, e.clampedBounds.height)))
                        let hasMacroContext = (path1Type == .darkDust && (aneProtMean >= 0.08 || meanEdgeBand16 >= 0.16 || meanEdge >= 0.16 || mw >= 5.5))
                            || (path1Type != .darkDust && (aneProtMean >= 0.24 || meanEdgeBand16 >= 0.30 || meanEdge >= 0.24))
                        if mw >= 4.8 && hasMacroContext {
                            if e.area >= 220 {
                                macroOK = (aneCore >= 0.92 && aneProtMean < 0.08 && meanEdgeBand16 < 0.16 && meanEdge < 0.16)
                            } else if path1Type == .darkDust && e.aspectRatio < 2.2 && mw >= 5.5 && aneCore < 0.95 {
                                macroOK = false
                            } else {
                                macroOK = (aneCore >= 0.88 && aneProtMean < 0.12 && meanEdgeBand16 < 0.20 && meanEdge < 0.20)
                            }
                        }
                    }
                    // Structural geometry vetoes for dense ANE fusion (keeps compact specks & thin hairs intact)
                    if macroOK
                        && path1Type != .brightDust
                        && e.area >= 140
                        && e.aspectRatio < 2.2
                        && (aneProtMean >= 0.18 || (meanEdgeBand16 >= 0.35 && e.meanZ < 4.5))
                    {
                        macroOK = false
                    }
                    if macroOK && e.area >= 280 {
                        let geomB = shapeGeom ?? measureShapeGeometry(mask: item.localMask, area: item.area)
                        let isThinCurvilinearHair = (path1Type == .hairOrLint && e.aspectRatio >= 3.0 && geomB.meanWidth < 6.8 && geomB.circularity < 0.28 && !e.isRulerStraightDarkSeam)
                        let protGate: Float = (path1Type == .brightDust) ? 0.24 : 0.16
                        if !isThinCurvilinearHair
                            && geomB.meanWidth >= 4.8
                            && (aneProtMean >= protGate || meanEdgeBand16 >= 0.35 || meanEdge >= 0.25)
                        {
                            macroOK = false
                        }
                    }
                    if macroOK && e.area >= 500
                        && max(e.clampedBounds.width, e.clampedBounds.height) >= 120
                    {
                        let geomC = shapeGeom ?? measureShapeGeometry(mask: item.localMask, area: item.area)
                        let isThinCurvilinearHair = (path1Type == .hairOrLint && e.aspectRatio >= 3.0 && geomC.meanWidth < 6.8 && geomC.circularity < 0.28 && !e.isRulerStraightDarkSeam)
                        if (!isThinCurvilinearHair && geomC.meanWidth >= 4.8 && (aneProtMean >= 0.12 || meanEdgeBand16 >= 0.28))
                            || (e.area >= 800 && aneProtMean >= 0.30)
                        {
                            macroOK = false
                        }
                    }
                    // Universal macro bevel / casing-seam invariant: non-smudge blobs >= 550 px with thick bounding-diagonal span >= 6.8 px
                    // are molded seams, corner highlights, or wall rims (real specks < 550 px; thin hairs <= 4.9 px even when curved).
                    if macroOK && e.area >= 550 && path1Type != .smudge {
                        let diagSpan = max(1.0, hypot(Float(e.clampedBounds.width), Float(e.clampedBounds.height)))
                        let thickApprox = Float(e.area) / diagSpan
                        if thickApprox >= 6.8 {
                            macroOK = false
                        }
                    }

                    if macroOK {
                        finalType = path1Type
                        finalRecAlgo = path1RecAlgo
                        passesPath1Guards = true
                        allowPhysBoost = e.passesClassicalGuards
                            && aneProtMean < 0.28
                            && meanEdgeBand16 < 0.25
                            && meanText < 0.15
                            && (meanBgNoise < 0.005 || (e.meanZ >= 5.0 && e.meanRawContrast >= 0.12 && meanBgNoise < 0.04))
                    }
                }

                // Path 2: Strict zero-noise compact micro-pinpoints/hairs missed or masked on synthetic zero-noise tiles,
                // or zero-shield high-contrast ANE-corroborated specks on clean woven texture.
                let minPinpointArea = max(2, settings.minDefectArea)
                let isUltraCleanCompactSpeck = (e.defectType != .hairOrLint)
                    && (e.area >= minPinpointArea && e.area <= 64)
                    && (e.aspectRatio < 2.0)
                    && (meanBgNoise < 0.002)
                    && (meanEdge < 0.12 && meanEdgeBand16 < 0.25 && meanText < 0.12 && e.meanTexture < 0.20)
                    && (e.defectType != .darkDust || aneProtMean < 0.35)
                    && (e.meanZ >= 5.5 && e.meanRawContrast >= 0.12)
                    && (meanBilateralSym >= 0.50 && e.passesClassicalGuards)

                let hairTextLimit: Float = (aneCore < 0.45) ? 0.10 : 0.14
                let maxSpanCand = max(e.clampedBounds.width, e.clampedBounds.height)
                let crossTexFrac2 = item.sumCrossTexture / fArea
                let isUltraCleanHairCandidate = (e.defectType == .hairOrLint)
                    && !e.isRulerStraightDarkSeam
                    && (e.area >= 16 && maxSpanCand >= 16 && e.aspectRatio >= 2.2)
                    && (e.meanWidth <= 6.8 && e.circularity < 0.30)
                    && (meanBgNoise < 0.002)
                    && (meanEdge < 0.20 && meanText < hairTextLimit && aneProtMean < 0.35)
                    && (e.meanZ >= 5.5 && e.meanRawContrast >= 0.14)
                    && (e.meanTexture < 0.25 || (crossTexFrac2 >= 0.25 && e.texAlignDot < 0.88))
                    && e.passesClassicalGuards

                let isZeroShieldTexturedSpeck = (e.defectType != .hairOrLint)
                    && (e.area >= minPinpointArea && e.area <= 96)
                    && (e.aspectRatio < 1.85)
                    && (meanBgNoise < 0.045)
                    && (meanEdge < 0.05 && meanEdgeBand16 < 0.12 && meanText < 0.05 && e.meanTexture < 0.05)
                    && (e.meanZ >= 5.0 && e.meanRawContrast >= 0.12)
                    && (aneDefMax >= 0.36 && aneProtMean < 0.35)
                    && e.passesClassicalGuards

                let isJointANEPhysicsSpeck = (e.defectType != .hairOrLint)
                    && (e.area >= minPinpointArea && e.area <= 240)
                    && (e.aspectRatio < 2.2)
                    && (meanEdge < 0.18 && meanEdgeBand16 < 0.25 && meanText < 0.18 && e.meanTexture < 0.25)
                    && (aneDefMax >= 0.28 && aneProtMean < 0.25)
                    && (e.meanZ >= 2.6 && e.meanRawContrast >= 0.022)
                    && (meanBilateralSym >= 0.42 && e.passesClassicalGuards)

                let isJointANEPhysicsHair = (e.defectType == .hairOrLint)
                    && !e.isRulerStraightDarkSeam
                    && (e.area >= 14 && e.area <= 1800)
                    && (e.aspectRatio >= 2.4 && maxSpanCand >= 16)
                    && (e.meanWidth <= 6.8 && e.circularity < 0.32)
                    && (meanEdge < 0.22 && meanText < hairTextLimit && aneProtMean < 0.28)
                    && (aneDefMax >= 0.28 && e.meanZ >= 2.0 && e.meanRawContrast >= 0.015)
                    && (e.meanTexture < 0.25 || (crossTexFrac2 >= 0.22 && e.texAlignDot < 0.88))
                    && e.passesClassicalGuards

                let hairFracCand = Float(item.hairVotes) / fArea
                let diagSpanCand = max(1.0, hypot(Float(e.clampedBounds.width), Float(e.clampedBounds.height)))
                let thickApproxCand = Float(e.area) / diagSpanCand
                let isCurvilinearDarkHairCandidate = (e.defectType == .hairOrLint)
                    && item.darkVotes >= item.brightVotes
                    && hairFracCand >= 0.45
                    && e.area >= 40 && e.area <= 8500
                    && e.meanWidth <= 8.5
                    && e.circularity < 0.26
                    && thickApproxCand < 8.5
                    && !e.isRulerStraightDarkSeam
                    && meanText < 0.08
                    && meanEdge < 0.05
                    && meanEdgeBand16 < 0.08
                    && e.perpRMS >= 3.0
                    && maxSpanCand >= 45
                    && e.aspectRatio >= 2.5
                    && (e.meanTexture < 0.22 || (crossTexFrac2 >= 0.25 && e.texAlignDot < 0.85))
                    && ((aneDefMax >= 0.14 && aneProtMean < 0.35 && e.meanZ >= 2.0 && e.meanRawContrast >= 0.015)
                        || (meanBgNoise < 0.012 && e.perpRMS >= 4.5 && maxSpanCand >= 70 && hairFracCand >= 0.50 && e.meanZ >= 2.5 && e.meanRawContrast >= 0.020))
                    && e.passesClassicalGuards

                let isVerifiedHybridSmudge = settings.smudgeSensitivity > 0.05
                    && e.defectType == .smudge
                    && e.area >= 90 && e.area <= 6500
                    && item.smudgeConfirmedVotes >= 60
                    && item.smudgeConfirmedVotes * 3 >= item.area
                    && aneProtMean < 0.28
                    && meanEdge < 0.10 && meanEdgeBand16 < 0.14 && meanText < 0.10 && e.meanTexture < 0.18
                    && e.passesClassicalGuards

                if isVerifiedHybridSmudge {
                    let aneBacked = aneDefMax >= 0.15
                    let cap: Float = aneBacked ? 0.90 : 0.83
                    basePhysConf = min(cap, max(basePhysConf, 0.80))
                    if !aneBacked {
                        allowPhysBoost = false
                    }
                }

                let passesPath2: Bool
                if item.isIsolatedDarkHairRescue {
                    passesPath2 = isCurvilinearDarkHairCandidate
                } else {
                    passesPath2 = isUltraCleanCompactSpeck
                        || isZeroShieldTexturedSpeck
                        || isUltraCleanHairCandidate
                        || isJointANEPhysicsSpeck
                        || isJointANEPhysicsHair
                        || isVerifiedHybridSmudge
                }
                guard passesPath1Guards || passesPath2 else { continue }

                let semClass = DustPatchClassifier.semanticClass(from: finalType)
                let baseCand = DefectCandidate(
                    type: finalType,
                    confidence: 0.5,
                    tier: .uncertain,
                    bounds: e.clampedBounds,
                    area: e.area,
                    aspectRatio: e.aspectRatio,
                    meanContrastSigma: e.meanZ,
                    recommendedAlgorithm: finalRecAlgo,
                    isEnabled: true,
                    localMask: item.localMask,
                    semanticClass: semClass,
                    classifierScore: aneDefMax > 0.01 ? aneCore : nil,
                    chromaContrast: e.meanChromaContrast
                )
                let fv = CalibrationFeatureVector(
                    aneCore: aneCore,
                    aneProtMean: aneProtMean,
                    area: e.area,
                    aspectRatio: e.aspectRatio,
                    meanRawContrast: e.meanRawContrast,
                    meanChromaContrast: e.meanChromaContrast,
                    meanTexture: e.meanTexture,
                    meanEdgeBand16: meanEdgeBand16,
                    defectType: finalType
                )
                cachedPool.append(CachedDetectionCandidate(
                    baseCandidate: baseCand,
                    featureVector: fv,
                    isHybridANE: true,
                    isConfidentANEPath: passesPath1Guards,
                    aneCore: aneCore,
                    aneProtMean: aneProtMean,
                    meanText: meanText,
                    meanRawContrast: e.meanRawContrast,
                    basePhysConf: basePhysConf,
                    allowPhysBoost: allowPhysBoost,
                    usesClassicalFallback: passesPath2,
                    baseConfidence: 0.0
                ))
                poolIsDarkHairRescue.append(item.isIsolatedDarkHairRescue)
            }

            // Absorb overlapping smaller non-rescue stubs (such as ANE endpoints) into verified dark-hair rescue chains
            if poolIsDarkHairRescue.contains(true) {
                var dropMask = [Bool](repeating: false, count: cachedPool.count)
                let rescueIndices = cachedPool.indices.filter { poolIsDarkHairRescue[$0] }
                for rIdx in rescueIndices {
                    var rCand = cachedPool[rIdx].baseCandidate
                    for sIdx in cachedPool.indices where !poolIsDarkHairRescue[sIdx] && !dropMask[sIdx] {
                        let sCand = cachedPool[sIdx].baseCandidate
                        guard sCand.area < rCand.area else { continue }
                        let rb = rCand.bounds
                        let rExp = rb.expanded(by: 1, clampedToWidth: imageWidth, height: imageHeight)
                        guard !rExp.intersection(sCand.bounds).isEmpty else { continue }

                        var overlap = 0
                        let sb = sCand.bounds
                        for sy in 0..<sb.height {
                            let gy = sb.y + sy
                            for sx in 0..<sb.width where sCand.localMask[sx, sy] {
                                let gx = sb.x + sx
                                var touchesR = false
                                for dy in -1...1 where !touchesR {
                                    let ry = (gy + dy) - rb.y
                                    guard ry >= 0, ry < rCand.localMask.height else { continue }
                                    for dx in -1...1 {
                                        let rx = (gx + dx) - rb.x
                                        if rx >= 0, rx < rCand.localMask.width, rCand.localMask[rx, ry] {
                                            touchesR = true
                                            break
                                        }
                                    }
                                }
                                if touchesR { overlap += 1 }
                            }
                        }
                        if overlap >= 16 || overlap * 4 >= sCand.area {
                            let mergedRect = rCand.bounds.union(sCand.bounds)
                            var mergedMask = BitMask(width: mergedRect.width, height: mergedRect.height)
                            mergedMask.union(
                                rCand.localMask,
                                offsetX: rCand.bounds.x - mergedRect.x,
                                offsetY: rCand.bounds.y - mergedRect.y
                            )
                            mergedMask.union(
                                sCand.localMask,
                                offsetX: sCand.bounds.x - mergedRect.x,
                                offsetY: sCand.bounds.y - mergedRect.y
                            )
                            rCand.bounds = mergedRect
                            rCand.localMask = mergedMask
                            rCand.area = mergedMask.setPixelCount
                            dropMask[sIdx] = true
                        }
                    }
                    cachedPool[rIdx].baseCandidate = rCand
                }
                if dropMask.contains(true) {
                    var filtered: [CachedDetectionCandidate] = []
                    filtered.reserveCapacity(cachedPool.count)
                    for (i, entry) in cachedPool.enumerated() where !dropMask[i] {
                        filtered.append(entry)
                    }
                    cachedPool = filtered
                }
            }

            let evaluated = sortCandidates(cachedPool.compactMap { evaluateCachedCandidate($0, settings: settings) })
            return (evaluated, cachedPool)
        }

        let useCoreML = settings.useANECascade && DustPatchClassifier.isCoreMLAvailable()

        if useCoreML {
            // Pre-prune obvious sub-floor periodic ridge clutter & deeply shielded junk before ANE patch extraction
            var aneItems: [(item: TileCandidate, eval: EvaluatedProposal)] = []
            aneItems.reserveCapacity(validItems.count)
            for entry in validItems {
                let e = entry.eval
                if e.isRulerStraightDarkSeam {
                    continue
                }
                if settings.preservePeriodicRidges
                    && e.meanTexture >= 0.55
                    && e.texAlignDot >= 0.965
                    && entry.item.hairVotes == 0
                    && e.meanRawContrast < 0.04
                    && e.meanChromaContrast < 0.04
                {
                    continue
                }
                if e.stage1Confidence < 0.03 && e.meanChromaContrast < 0.035 {
                    continue
                }
                aneItems.append(entry)
            }

            final class BatchSlotBox: @unchecked Sendable {
                var items: [ProposalDumpItem?]
                init(count: Int) { self.items = [ProposalDumpItem?](repeating: nil, count: count) }
            }

            // Stream in batches of batchSize (32) so patch memory stays <= ~4 MB
            let batchSize = DustPatchClassifier.batchSize
            let itemsSlice = aneItems
            var start = 0
            while start < aneItems.count {
                let batchStart = start
                let end = min(batchStart + batchSize, aneItems.count)
                let countInBatch = end - batchStart

                let box = BatchSlotBox(count: countInBatch)
                DispatchQueue.concurrentPerform(iterations: countInBatch) { offset in
                    let idx = batchStart + offset
                    let entry = itemsSlice[idx]
                    let patch = DustPatchClassifier.extractDualScalePatch(
                        from: buffer,
                        bounds: entry.eval.clampedBounds,
                        localMask: entry.item.localMask
                    )
                    box.items[offset] = ProposalDumpItem(
                        candidateIndex: idx,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        stage1Type: entry.eval.defectType,
                        features: entry.eval.features,
                        patch8x64x64: patch,
                        stage1Confidence: entry.eval.stage1Confidence,
                        stage1SemanticGuess: DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                    )
                }
                let batchProposals = box.items.compactMap { $0 }

                let preds = DustPatchClassifier.shared.classify(proposals: batchProposals, settings: settings)
                for (offset, pred) in preds.enumerated() {
                    guard pred.isDefect else { continue }
                    let entry = aneItems[start + offset]
                    let finalType = pred.mappedDefectType ?? entry.eval.defectType
                    let minConfFloor: Float = 0.46
                    guard pred.confidence >= minConfFloor else { continue }

                    let rec = recommendedAlgorithm(
                        for: finalType,
                        area: entry.eval.area,
                        meanTexture: entry.eval.meanTexture,
                        settings: settings
                    )
                    let baseCand = DefectCandidate(
                        type: finalType,
                        confidence: pred.confidence,
                        tier: .uncertain,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        aspectRatio: entry.eval.aspectRatio,
                        meanContrastSigma: entry.eval.meanZ,
                        recommendedAlgorithm: rec,
                        isEnabled: true,
                        localMask: entry.item.localMask,
                        semanticClass: pred.semanticClass,
                        classifierScore: pred.usedCoreML ? pred.confidence : nil,
                        chromaContrast: entry.eval.meanChromaContrast
                    )
                    let fArea = Float(max(1, entry.eval.area))
                    let fv = CalibrationFeatureVector(
                        aneCore: pred.confidence,
                        aneProtMean: 0.0,
                        area: entry.eval.area,
                        aspectRatio: entry.eval.aspectRatio,
                        meanRawContrast: entry.eval.meanRawContrast,
                        meanChromaContrast: entry.eval.meanChromaContrast,
                        meanTexture: entry.eval.meanTexture,
                        meanEdgeBand16: entry.item.sumEdgeBand16 / fArea,
                        defectType: finalType
                    )
                    cachedPool.append(CachedDetectionCandidate(
                        baseCandidate: baseCand,
                        featureVector: fv,
                        isHybridANE: false,
                        isConfidentANEPath: false,
                        aneCore: pred.confidence,
                        aneProtMean: 0.0,
                        meanText: entry.item.sumText / fArea,
                        meanRawContrast: entry.eval.meanRawContrast,
                        basePhysConf: entry.eval.stage1Confidence,
                        allowPhysBoost: false,
                        usesClassicalFallback: true,
                        baseConfidence: pred.confidence
                    ))
                }
                start = end
            }
        } else {
            for (idx, entry) in validItems.enumerated() {
                guard entry.eval.passesClassicalGuards else { continue }
                let finalConf: Float
                let semClass: SemanticCandidateClass
                if settings.useANECascade {
                    let proposal = ProposalDumpItem(
                        candidateIndex: idx,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        stage1Type: entry.eval.defectType,
                        features: entry.eval.features,
                        patch8x64x64: [],
                        stage1Confidence: entry.eval.stage1Confidence,
                        stage1SemanticGuess: DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                    )
                    let pred = DustPatchClassifier.fallbackClassify(proposal: proposal, settings: settings)
                    guard pred.isDefect else { continue }
                    finalConf = pred.confidence
                    semClass = pred.semanticClass
                } else {
                    let chromaBoost: Float = entry.eval.meanChromaContrast >= 0.045
                        ? min(0.18, (entry.eval.meanChromaContrast - 0.03) * 1.4)
                        : 0.0
                    finalConf = min(max(entry.eval.stage1Confidence + chromaBoost, 0.0), 0.99)
                    let minConfFloor: Float = entry.eval.area <= 8 ? 0.66 : 0.52
                    guard finalConf >= minConfFloor else { continue }
                    semClass = DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                }

                let baseCand = DefectCandidate(
                    type: entry.eval.defectType,
                    confidence: finalConf,
                    tier: .uncertain,
                    bounds: entry.eval.clampedBounds,
                    area: entry.eval.area,
                    aspectRatio: entry.eval.aspectRatio,
                    meanContrastSigma: entry.eval.meanZ,
                    recommendedAlgorithm: entry.eval.recommendedAlgorithm,
                    isEnabled: true,
                    localMask: entry.item.localMask,
                    semanticClass: semClass,
                    classifierScore: nil,
                    chromaContrast: entry.eval.meanChromaContrast
                )
                let fArea = Float(max(1, entry.eval.area))
                let fv = CalibrationFeatureVector(
                    aneCore: finalConf,
                    aneProtMean: 0.0,
                    area: entry.eval.area,
                    aspectRatio: entry.eval.aspectRatio,
                    meanRawContrast: entry.eval.meanRawContrast,
                    meanChromaContrast: entry.eval.meanChromaContrast,
                    meanTexture: entry.eval.meanTexture,
                    meanEdgeBand16: entry.item.sumEdgeBand16 / fArea,
                    defectType: entry.eval.defectType
                )
                cachedPool.append(CachedDetectionCandidate(
                    baseCandidate: baseCand,
                    featureVector: fv,
                    isHybridANE: false,
                    isConfidentANEPath: false,
                    aneCore: finalConf,
                    aneProtMean: 0.0,
                    meanText: entry.item.sumText / fArea,
                    meanRawContrast: entry.eval.meanRawContrast,
                    basePhysConf: entry.eval.stage1Confidence,
                    allowPhysBoost: false,
                    usesClassicalFallback: true,
                    baseConfidence: finalConf
                ))
            }
        }

        let evaluated = sortCandidates(cachedPool.compactMap { evaluateCachedCandidate($0, settings: settings) })
        return (evaluated, cachedPool)
    }

    public static func evaluateCachedCandidate(
        _ cached: CachedDetectionCandidate,
        settings: RetouchSettings
    ) -> DefectCandidate? {
        var cand = cached.baseCandidate
        guard cand.area >= settings.minDefectArea && cand.area <= settings.maxDefectArea else { return nil }
        if !settings.dustLightDetection && cand.type == .brightDust { return nil }
        if !settings.dustDarkDetection && cand.type == .darkDust { return nil }

        let baseCalibratedConf: Float
        if cached.isHybridANE {
            let sens = min(max(settings.sensitivity, 0.0), 1.0)
            let anePromoteGate: Float = max(0.34, min(0.50, 0.48 - 0.14 * sens))
            let aneProtCompGate: Float = max(0.46, 0.58 - 0.08 * settings.textProtectionStrength)
            let sensShift: Float = (sens - 0.60) * 0.16
            let sensPhysShift: Float = (sens - 0.60) * 0.10

            if cached.meanText >= 0.35 && (cached.aneCore < anePromoteGate || cached.aneProtMean >= 0.25) {
                return nil
            }

            let adjCore = cached.aneCore + sensShift
            let rawAneConf: Float
            if adjCore >= 0.49 {
                let t = min(1.0, (adjCore - 0.49) / 0.38)
                rawAneConf = min(0.99, 0.78 + t * 0.20)
            } else {
                let minFloor: Float = 0.32
                let denom = max(0.05, 0.49 - minFloor)
                let t = max(0.0, (adjCore - minFloor) / denom)
                rawAneConf = 0.46 + t * 0.31
            }
            let aneConf = max(0.0, rawAneConf - (cached.meanText >= 0.22 && cached.aneProtMean >= 0.20 ? 0.35 * (cached.meanText - 0.15) : 0.0))
            let physConf = min(max(cached.basePhysConf + sensPhysShift, 0.0), 0.99)

            let isConfidentANE = cached.isConfidentANEPath
                && (cached.aneCore >= anePromoteGate)
                && (cached.aneProtMean < aneProtCompGate)
            guard isConfidentANE || cached.usesClassicalFallback else { return nil }

            let finalConf: Float
            if isConfidentANE {
                finalConf = cached.allowPhysBoost ? max(aneConf, physConf) : aneConf
                baseCalibratedConf = (cand.type != .hairOrLint && cached.meanRawContrast < 0.058)
                    ? min(finalConf, 0.83)
                    : finalConf
            } else {
                finalConf = physConf
                let lowContrastCap: Float = min(0.83, 0.67 + 0.26 * sens)
                baseCalibratedConf = (cand.type != .hairOrLint && cached.meanRawContrast < 0.06)
                    ? min(finalConf, lowContrastCap)
                    : finalConf
            }
        } else {
            baseCalibratedConf = (cand.type != .hairOrLint && cached.meanRawContrast < 0.058)
                ? min(cached.baseConfidence, 0.83)
                : cached.baseConfidence
        }

        let calDelta = settings.sessionCalibration?.confidenceDelta(for: cached.featureVector) ?? 0.0
        let adaptedConf = min(max(baseCalibratedConf + calDelta, 0.0), 0.99)
        let uncertainFloor = max(0.46, min(0.64, settings.confidenceAutoThreshold - 0.22))
        guard adaptedConf >= uncertainFloor else { return nil }

        cand.confidence = adaptedConf
        cand.tier = adaptedConf >= settings.confidenceAutoThreshold ? .confirmed : .uncertain
        return cand
    }

    public static func rethresholdFromCache(
        cachedCandidates: [CachedDetectionCandidate],
        width: Int,
        height: Int,
        settings: RetouchSettings,
        probabilityCache: QuantizedProbabilityCache? = nil,
        diagnostics: DetectionDiagnostics? = nil
    ) -> DetectionResult {
        let reevaluated = sortCandidates(
            cachedCandidates.compactMap { evaluateCachedCandidate($0, settings: settings) }
        )
        return buildResult(
            width: width,
            height: height,
            candidates: reevaluated,
            protectionMaps: nil,
            defocusMap: nil,
            diagnostics: diagnostics,
            probabilityCache: probabilityCache,
            cachedCandidates: cachedCandidates
        )
    }

    private static func sortCandidates(_ input: [DefectCandidate]) -> [DefectCandidate] {
        var out = input
        out.sort { lhs, rhs in
            if abs(lhs.confidence - rhs.confidence) > 1e-4 {
                return lhs.confidence > rhs.confidence
            }
            if lhs.bounds.y != rhs.bounds.y { return lhs.bounds.y < rhs.bounds.y }
            return lhs.bounds.x < rhs.bounds.x
        }
        return out
    }

    private struct ShapeGeometry {
        let circularity: Float
        let aspectRatio: Float
        let skeletonLength: Float
        let meanWidth: Float
        let majorAxisX: Float
        let majorAxisY: Float
        let perpRMS: Float
        let maxPerpDev: Float
    }

    private static func measureShapeGeometry(mask: BitMask, area: Int) -> ShapeGeometry {
        let w = mask.width
        let h = mask.height
        guard w > 0, h > 0, area > 0 else {
            return ShapeGeometry(circularity: 1, aspectRatio: 1, skeletonLength: 1, meanWidth: 1, majorAxisX: 1, majorAxisY: 0, perpRMS: 0, maxPerpDev: 0)
        }

        var sumX = 0.0
        var sumY = 0.0
        var perimeter = 0

        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                sumX += Double(x)
                sumY += Double(y)
                let isBoundary = (x == 0 || !mask[x - 1, y])
                    || (x == w - 1 || !mask[x + 1, y])
                    || (y == 0 || !mask[x, y - 1])
                    || (y == h - 1 || !mask[x, y + 1])
                if isBoundary {
                    perimeter += 1
                }
            }
        }

        let invA = 1.0 / Double(area)
        let mx = sumX * invA
        let my = sumY * invA

        var cxx = 0.0
        var cxy = 0.0
        var cyy = 0.0
        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                let dx = Double(x) - mx
                let dy = Double(y) - my
                cxx += dx * dx
                cxy += dx * dy
                cyy += dy * dy
            }
        }
        cxx *= invA
        cxy *= invA
        cyy *= invA

        let trace = cxx + cyy
        let diff = cxx - cyy
        let disc = sqrt(diff * diff + 4.0 * cxy * cxy)
        let eigMax = max(0.08, 0.5 * (trace + disc))
        let rawEigMin = max(0.0, 0.5 * (trace - disc))
        let eigMin = max(0.08, rawEigMin)
        let aspectRatio = Float(sqrt(eigMax / eigMin))

        let evx = cxy
        let evy = eigMax - cxx
        let ev2x = eigMax - cyy
        let ev2y = cxy
        let n1 = hypot(evx, evy)
        let n2 = hypot(ev2x, ev2y)
        let majorX: Float
        let majorY: Float
        if n1 >= n2 && n1 > 1e-6 {
            majorX = Float(evx / n1)
            majorY = Float(evy / n1)
        } else if n2 > 1e-6 {
            majorX = Float(ev2x / n2)
            majorY = Float(ev2y / n2)
        } else {
            majorX = 1.0
            majorY = 0.0
        }

        let normX = Double(-majorY)
        let normY = Double(majorX)
        var maxPerpDev = 0.0
        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                let d = abs((Double(x) - mx) * normX + (Double(y) - my) * normY)
                if d > maxPerpDev { maxPerpDev = d }
            }
        }
        let perpRMS = Float(sqrt(rawEigMin))

        let pSq = Float(max(1, perimeter * perimeter))
        let circularity = min(1.0, 4.0 * Float.pi * Float(area) / pSq)

        // Estimate skeleton length via fast bounding/PCA or Zhang-Suen thinning on moderate ROIs
        let skelLen: Float
        if w * h <= 120_000 && area >= 12 {
            skelLen = Float(zhangSuenSkeletonLength(mask: mask))
        } else {
            skelLen = max(Float(4.0 * sqrt(eigMax)), Float(max(w, h)))
        }
        let meanWidth = Float(area) / max(skelLen, 1.0)

        return ShapeGeometry(
            circularity: circularity,
            aspectRatio: aspectRatio,
            skeletonLength: skelLen,
            meanWidth: meanWidth,
            majorAxisX: majorX,
            majorAxisY: majorY,
            perpRMS: perpRMS,
            maxPerpDev: Float(maxPerpDev)
        )
    }

    private static func zhangSuenSkeletonLength(mask: BitMask) -> Int {
        let w = mask.width
        let h = mask.height
        let pw = w + 2
        let ph = h + 2
        var grid = [UInt8](repeating: 0, count: pw * ph)
        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                grid[(y + 1) * pw + (x + 1)] = 1
            }
        }

        var toRemove: [Int] = []
        var changed = true
        var maxIter = 24
        while changed && maxIter > 0 {
            changed = false
            maxIter -= 1

            for step in 0..<2 {
                toRemove.removeAll(keepingCapacity: true)
                for y in 1...h {
                    let r = y * pw
                    for x in 1...w where grid[r + x] == 1 {
                        let p2 = grid[(y - 1) * pw + x]
                        let p3 = grid[(y - 1) * pw + x + 1]
                        let p4 = grid[r + x + 1]
                        let p5 = grid[(y + 1) * pw + x + 1]
                        let p6 = grid[(y + 1) * pw + x]
                        let p7 = grid[(y + 1) * pw + x - 1]
                        let p8 = grid[r + x - 1]
                        let p9 = grid[(y - 1) * pw + x - 1]

                        let b = Int(p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9)
                        guard b >= 2 && b <= 6 else { continue }

                        var a = 0
                        if p2 == 0 && p3 == 1 { a += 1 }
                        if p3 == 0 && p4 == 1 { a += 1 }
                        if p4 == 0 && p5 == 1 { a += 1 }
                        if p5 == 0 && p6 == 1 { a += 1 }
                        if p6 == 0 && p7 == 1 { a += 1 }
                        if p7 == 0 && p8 == 1 { a += 1 }
                        if p8 == 0 && p9 == 1 { a += 1 }
                        if p9 == 0 && p2 == 1 { a += 1 }
                        guard a == 1 else { continue }

                        if step == 0 {
                            if (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0 {
                                toRemove.append(r + x)
                            }
                        } else {
                            if (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0 {
                                toRemove.append(r + x)
                            }
                        }
                    }
                }
                if !toRemove.isEmpty {
                    changed = true
                    for idx in toRemove {
                        grid[idx] = 0
                    }
                }
            }
        }

        var count = 0
        for v in grid where v == 1 { count += 1 }
        return max(1, count)
    }

    private static func bridgeCachedHairFragments(
        _ pool: [CachedDetectionCandidate],
        imageWidth: Int,
        imageHeight: Int,
        tileMaps: ProtectionMapSet?
    ) -> [CachedDetectionCandidate] {
        guard pool.count >= 2 else { return pool }
        let hasFullMaps = tileMaps != nil && tileMaps!.width == imageWidth && tileMaps!.height == imageHeight
        let bridged = HairMaskRefiner.bridgeHairFragments(
            pool.map { $0.baseCandidate },
            maxGapPx: 14.0,
            maxAngleDiffDeg: 28.0,
            imageWidth: imageWidth,
            imageHeight: imageHeight,
            edgeShield: hasFullMaps ? tileMaps?.edgeShield : nil,
            textShield: hasFullMaps ? tileMaps?.textShield : nil
        )
        let byId = Dictionary(uniqueKeysWithValues: pool.map { ($0.baseCandidate.id, $0) })
        var out: [CachedDetectionCandidate] = []
        out.reserveCapacity(bridged.count)
        for cand in bridged {
            guard var item = byId[cand.id] else { continue }
            item.baseCandidate = cand
            item.baseConfidence = max(item.baseConfidence, cand.confidence)
            out.append(item)
        }
        return out
    }

    private static func refineCachedCandidates(
        _ inputPool: [CachedDetectionCandidate],
        activeCandidatesForMask: [DefectCandidate],
        buffer: ImageBuffer16,
        tileMaps: ProtectionMapSet?,
        defocusMap: DefocusMapResult? = nil,
        settings: RetouchSettings,
        zones: [RetouchZone]
    ) throws -> [CachedDetectionCandidate] {
        guard !inputPool.isEmpty else { return [] }
        let pool = bridgeCachedHairFragments(
            inputPool,
            imageWidth: buffer.width,
            imageHeight: buffer.height,
            tileMaps: tileMaps
        )
        let refinedCands = try refineCandidatesWithHaloRefiner(
            pool.map(\.baseCandidate),
            activeMaskOverride: activeCandidatesForMask,
            buffer: buffer,
            tileMaps: tileMaps,
            defocusMap: defocusMap,
            settings: settings
        )
        let hasConstraints = !zones.isEmpty && (settings.useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })
        var out: [CachedDetectionCandidate] = []
        out.reserveCapacity(pool.count)

        for i in 0..<pool.count {
            var item = pool[i]
            var cand = refinedCands[i]
            if hasConstraints {
                let clippedList = clipCandidatesToZones([cand], zones: zones, useZoneMasking: settings.useZoneMasking)
                guard let kept = clippedList.first else { continue }
                cand = kept
            }
            item.baseCandidate = cand
            out.append(item)
        }
        return out
    }

    private static func refineCandidatesWithHaloRefiner(
        _ candidates: [DefectCandidate],
        activeMaskOverride: [DefectCandidate]? = nil,
        buffer: ImageBuffer16,
        tileMaps: ProtectionMapSet?,
        defocusMap: DefocusMapResult? = nil,
        settings: RetouchSettings
    ) throws -> [DefectCandidate] {
        guard settings.haloRefinementStrength > 0.01, !candidates.isEmpty else {
            return candidates
        }

        let w = buffer.width
        let h = buffer.height
        var allMask = BitMask(width: w, height: h)
        for c in (activeMaskOverride ?? candidates) where c.isEnabled {
            allMask.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
        }

        let hasFullMaps = tileMaps != nil && tileMaps!.width == w && tileMaps!.height == h
        let basePad = max(14, min(24, settings.roiPadding))

        var refined: [DefectCandidate] = []
        refined.reserveCapacity(candidates.count)

        for var candidate in candidates {
            try Task.checkCancellation()
            let mapSig = defocusMap?.localSigma(in: candidate.bounds)
            let extraDefPad = mapSig.map { Int(ceilf(max(0.0, $0 - 1.0) * 2.0)) } ?? 0
            let pad = basePad + extraDefPad + (candidate.type == .smudge ? 10 : 0)
            let roiRect = candidate.bounds.expanded(by: pad, clampedToWidth: w, height: h)
            guard !roiRect.isEmpty else {
                refined.append(candidate)
                continue
            }

            let roi = buffer.extractFloat32ROI(rect: roiRect)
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

            var otherMask = [Bool](repeating: false, count: roiRect.area)
            for ry in 0..<roiRect.height {
                let gy = roiRect.y + ry
                let row = ry * roiRect.width
                for rx in 0..<roiRect.width {
                    let idx = row + rx
                    if !targetMask[idx] && allMask[roiRect.x + rx, gy] {
                        otherMask[idx] = true
                    }
                }
            }

            var localEdge: [Float]? = nil
            var localText: [Float]? = nil
            if hasFullMaps, let maps = tileMaps {
                var eSlice = [Float](repeating: 0, count: roiRect.area)
                var tSlice = [Float](repeating: 0, count: roiRect.area)
                for ry in 0..<roiRect.height {
                    let srcRow = (roiRect.y + ry) * w + roiRect.x
                    let dstRow = ry * roiRect.width
                    for rx in 0..<roiRect.width {
                        eSlice[dstRow + rx] = maps.edgeShield[srcRow + rx]
                        tSlice[dstRow + rx] = maps.textShield[srcRow + rx]
                    }
                }
                localEdge = eSlice
                localText = tSlice
            }

            let refinedBitMask: BitMask
            let addedPixels: Int
            if candidate.type == .hairOrLint {
                let hairRes = HairMaskRefiner.refineHairMask(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: otherMask,
                    edgeShield: localEdge,
                    textShield: localText,
                    isPeriodicSurface: settings.preservePeriodicRidges,
                    settings: settings
                )
                refinedBitMask = hairRes.coreMask
                addedPixels = hairRes.addedWidthPixels + hairRes.addedShadowPixels
            } else {
                let effSigma = HaloRefiner.estimateEffectiveDefocusSigma(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: otherMask,
                    defocusMapSigma: mapSig,
                    edgeShield: localEdge
                )
                let res = HaloRefiner.refineCandidateMask(
                    roi: roi,
                    targetMask: targetMask,
                    otherDefectsMask: otherMask,
                    edgeShield: localEdge,
                    textShield: localText,
                    haloRefinementStrength: settings.haloRefinementStrength,
                    featherRadius: 0.0,
                    localDefocusSigma: effSigma,
                    defectType: candidate.type,
                    settings: settings
                )
                refinedBitMask = res.coreMask
                addedPixels = res.addedHaloPixelCount
            }

            if addedPixels > 0, let tight = refinedBitMask.boundingRect() {
                var cropped = BitMask(width: tight.width, height: tight.height)
                for y in 0..<tight.height {
                    for x in 0..<tight.width where refinedBitMask[tight.x + x, tight.y + y] {
                        cropped.set(x, y, true)
                    }
                }
                let newBounds = PixelRect(
                    x: roiRect.x + tight.x,
                    y: roiRect.y + tight.y,
                    width: tight.width,
                    height: tight.height
                )
                candidate.bounds = newBounds
                candidate.localMask = cropped
                candidate.area = cropped.setPixelCount
            }

            candidate.isHaloRefined = true
            refined.append(candidate)
        }

        return refined
    }

    private static func clipCandidatesToZones(
        _ candidates: [DefectCandidate],
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> [DefectCandidate] {
        let hasConstraints = !zones.isEmpty && (useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })
        guard hasConstraints else { return candidates }

        var out: [DefectCandidate] = []
        out.reserveCapacity(candidates.count)
        for var c in candidates {
            var clipped = BitMask(width: c.localMask.width, height: c.localMask.height)
            var keptArea = 0
            for ly in 0..<c.localMask.height {
                let gy = c.bounds.y + ly
                for lx in 0..<c.localMask.width where c.localMask[lx, ly] {
                    let gx = c.bounds.x + lx
                    if ZoneMaskCombiner.isPixelAllowed(x: gx, y: gy, zones: zones, useZoneMasking: useZoneMasking) {
                        clipped.set(lx, ly, true)
                        keptArea += 1
                    }
                }
            }
            guard keptArea > 0 else { continue }
            if keptArea != c.area, let tight = clipped.boundingRect() {
                var tightMask = BitMask(width: tight.width, height: tight.height)
                for y in 0..<tight.height {
                    for x in 0..<tight.width where clipped[tight.x + x, tight.y + y] {
                        tightMask.set(x, y, true)
                    }
                }
                c.bounds = PixelRect(
                    x: c.bounds.x + tight.x,
                    y: c.bounds.y + tight.y,
                    width: tight.width,
                    height: tight.height
                )
                c.localMask = tightMask
                c.area = keptArea
            }
            out.append(c)
        }
        return out
    }

    /// Samples local perceptual `CIE L*`, all-angle tangent SNR, and `DustSegANE` probability
    /// in a `64x64` patch centered at a user-clicked missed speck `(x, y)` to recommend a
    /// calibrated sensitivity boost and promote subtle nearby missed specks.
    public static func sampleDustCalibration(
        at point: MaskPoint,
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings,
        zones: [RetouchZone] = []
    ) -> SampleDustCalibrationResult {
        let px = min(max(Int(point.x.rounded()), 0), max(0, buffer.width - 1))
        let py = min(max(Int(point.y.rounded()), 0), max(0, buffer.height - 1))
        let patchRect = PixelRect(x: px - 32, y: py - 32, width: 64, height: 64)
            .clamped(toWidth: buffer.width, height: buffer.height)
        guard !patchRect.isEmpty else {
            return SampleDustCalibrationResult(
                point: point,
                localCIELStar: 0,
                localTangentZ: 0,
                localANEScore: 0,
                detectedPolarity: .brightDust,
                recommendedSensitivityBoost: 0.08
            )
        }

        let roi = buffer.extractFloat32ROI(rect: patchRect)
        let lStar = LocalTangentField.computeCIELStar(roi: roi)
        let field = LocalTangentField.compute(lStar: lStar, width: patchRect.width, height: patchRect.height)
        let stats = LocalTangentField.tangent1DMedianStats(field: field, halfWindow: 9)

        let lx = px - patchRect.x
        let ly = py - patchRect.y
        let w = patchRect.width
        let h = patchRect.height

        var peakAbsRes: Float = 0
        var signedPeakRes: Float = 0
        var peakZ: Float = 0
        var centerL: Float = lStar[ly * w + lx]
        for dy in -2...2 {
            let sy = min(max(ly + dy, 0), h - 1)
            for dx in -2...2 {
                let sx = min(max(lx + dx, 0), w - 1)
                let idx = sy * w + sx
                let res = stats.residual[idx]
                let noise = max(0.005, stats.mad[idx])
                let z = abs(res) / noise
                if abs(res) > peakAbsRes {
                    peakAbsRes = abs(res)
                    signedPeakRes = res
                    centerL = lStar[idx]
                }
                if z > peakZ { peakZ = z }
            }
        }

        var localAne: Float = 0
        if let aneMaps = try? DustSegANEDetector.shared.predictMaps(
            in: buffer,
            roiRect: patchRect,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        ) {
            for dy in -2...2 {
                let sy = min(max(ly + dy, 0), h - 1)
                for dx in -2...2 {
                    let sx = min(max(lx + dx, 0), w - 1)
                    let idx = sy * w + sx
                    let s = max(aneMaps.brightDust[idx], max(aneMaps.darkDust[idx], aneMaps.hair[idx]))
                    if s > localAne { localAne = s }
                }
            }
        }

        let polarity: DefectType = signedPeakRes >= 0 ? .brightDust : .darkDust
        // Compute gentle calibrated sensitivity boost based on how faint the missed speck is + ANE agreement
        let zDeficit = max(0.0, 4.8 - peakZ)
        let aneBonus: Float = (localAne >= 0.16 && localAne < 0.55 && peakZ >= 1.8) ? 0.05 : 0.0
        let boost = min(0.32, max(0.06, 0.06 + 0.045 * zDeficit + (peakAbsRes < 0.04 ? 0.04 : 0.0) + aneBonus))

        return SampleDustCalibrationResult(
            point: point,
            localCIELStar: centerL,
            localTangentZ: peakZ,
            localANEScore: localAne,
            detectedPolarity: polarity,
            recommendedSensitivityBoost: boost
        )
    }

    private static func buildResult(
        width: Int,
        height: Int,
        candidates: [DefectCandidate],
        protectionMaps: ProtectionMapSet?,
        defocusMap: DefocusMapResult? = nil,
        diagnostics: DetectionDiagnostics? = nil,
        probabilityCache: QuantizedProbabilityCache? = nil,
        cachedCandidates: [CachedDetectionCandidate] = []
    ) -> DetectionResult {
        var confirmed = BitMask(width: width, height: height)
        var uncertain = BitMask(width: width, height: height)

        for c in candidates where c.isEnabled {
            switch c.tier {
            case .confirmed:
                confirmed.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
            case .uncertain:
                uncertain.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
            }
        }

        return DetectionResult(
            width: width,
            height: height,
            candidates: candidates,
            confirmedMask: confirmed,
            uncertainMask: uncertain,
            protectionMaps: protectionMaps,
            defocusMap: defocusMap,
            diagnostics: diagnostics,
            probabilityCache: probabilityCache,
            cachedCandidates: cachedCandidates
        )
    }
}
