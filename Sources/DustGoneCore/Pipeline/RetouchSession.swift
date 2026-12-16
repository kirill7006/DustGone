import CoreGraphics
import Foundation

public struct SessionSnapshot: Sendable {
    public let id: UUID
    public let width: Int
    public let height: Int
    public let sourceBitDepth: Int
    public let profile: MaterialProfile
    public let mode: ProcessingMode
    public let settings: RetouchSettings
    public let candidateCount: Int
    public let confirmedCount: Int
    public let uncertainCount: Int
    public let enabledCount: Int
    public let changedPixelCount: Int
    public let zoneCount: Int
    public let enabledZoneCount: Int
    public let zoneCoverageFraction: Float
    public let canUndo: Bool
    public let canRedo: Bool
    public let revision: Int

    public init(
        id: UUID,
        width: Int,
        height: Int,
        sourceBitDepth: Int,
        profile: MaterialProfile,
        mode: ProcessingMode,
        settings: RetouchSettings,
        candidateCount: Int,
        confirmedCount: Int,
        uncertainCount: Int,
        enabledCount: Int,
        changedPixelCount: Int,
        zoneCount: Int = 0,
        enabledZoneCount: Int = 0,
        zoneCoverageFraction: Float = 1.0,
        canUndo: Bool,
        canRedo: Bool,
        revision: Int
    ) {
        self.id = id
        self.width = width
        self.height = height
        self.sourceBitDepth = sourceBitDepth
        self.profile = profile
        self.mode = mode
        self.settings = settings
        self.candidateCount = candidateCount
        self.confirmedCount = confirmedCount
        self.uncertainCount = uncertainCount
        self.enabledCount = enabledCount
        self.changedPixelCount = changedPixelCount
        self.zoneCount = zoneCount
        self.enabledZoneCount = enabledZoneCount
        self.zoneCoverageFraction = zoneCoverageFraction
        self.canUndo = canUndo
        self.canRedo = canRedo
        self.revision = revision
    }
}

/// Interactive and automated 16-bit retouching session managing detection, candidate
/// triage, Capture One-style zones (Vision Subject Isolation, Material Zones,
/// Lab+Sobel Auto Brush, optional SAM 2.1 Tiny), manual brush/eraser/spot-heal/hair-trace
/// tools with unified ROI-delta + Zone Undo/Redo, LRU downscaled preview caching,
/// full-resolution restoration, and non-destructive export.
public actor RetouchSession {
    private enum SessionUndoAction: Sendable {
        case pixelEdit
        case zoneChange(label: String, before: [RetouchZone], after: [RetouchZone])
    }

    public let id: UUID
    public let sourceURL: URL?
    public let originalBuffer: ImageBuffer16
    public private(set) var workingBuffer: ImageBuffer16

    public private(set) var profile: MaterialProfile
    public private(set) var mode: ProcessingMode
    public private(set) var settings: RetouchSettings

    public private(set) var zones: [RetouchZone] = []
    public private(set) var candidates: [DefectCandidate] = []
    public private(set) var manualBrushMask: BitMask
    public private(set) var manualEraserMask: BitMask
    public private(set) var changedMask: BitMask

    public private(set) var lastDetectionResult: DetectionResult?
    public private(set) var lastRestorationResult: RestorationResult?
    public private(set) var editHistory: EditHistory
    public private(set) var revision: Int = 0
    public private(set) var sampleDustSensitivityBoost: Float = 0.0
    private var recordedManualActions: [EditHistoryRecord] = []

    private var lastProbabilityCache: QuantizedProbabilityCache?
    private var cachedCandidatesPool: [CachedDetectionCandidate] = []
    private var cachedFeatureByCandidateID: [UUID: CalibrationFeatureVector] = [:]
    private var cachedDetectionDiagnostics: DetectionDiagnostics?
    private var hasCachedDetection: Bool = false
    private var calibrationPositives: [CalibrationFeatureVector] = []
    private var calibrationNegatives: [CalibrationFeatureVector] = []

    private var sessionUndoStack: [SessionUndoAction] = []
    private var sessionRedoStack: [SessionUndoAction] = []
    private let maxUndoEntries: Int

    public let previewCache: PreviewCache<PreviewCacheKey>
    private var cachedDisplayPreview: (maxDim: Int, width: Int, height: Int, rgba8: [UInt8])?
    private var isWorkingBufferCheckedOut: Bool = false
    private var bufferWaiters: [CheckedContinuation<Void, Never>] = []

    private func waitForWorkingBufferReady() async {
        while isWorkingBufferCheckedOut {
            await withCheckedContinuation { cont in
                bufferWaiters.append(cont)
            }
        }
    }

    private func beginWorkingBufferCheckout() async -> ImageBuffer16 {
        await waitForWorkingBufferReady()
        isWorkingBufferCheckedOut = true
        let buf = workingBuffer
        workingBuffer = Self.emptyPlaceholder(basedOn: originalBuffer)
        return buf
    }

    private func endWorkingBufferCheckout(_ buf: ImageBuffer16) {
        workingBuffer = buf
        isWorkingBufferCheckedOut = false
        let waiters = bufferWaiters
        bufferWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters {
            waiter.resume()
        }
    }

    public init(
        id: UUID = UUID(),
        buffer: ImageBuffer16,
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
        zones: [RetouchZone] = [],
        editHistoryCapacity: Int = 100,
        previewCache: PreviewCache<PreviewCacheKey> = PreviewCache()
    ) {
        self.id = id
        self.sourceURL = buffer.sourceURL
        self.originalBuffer = buffer
        self.workingBuffer = buffer
        self.profile = profile
        self.mode = mode
        self.settings = settings ?? profile.defaultSettings
        self.zones = zones
        self.manualBrushMask = BitMask(width: buffer.width, height: buffer.height)
        self.manualEraserMask = BitMask(width: buffer.width, height: buffer.height)
        self.changedMask = BitMask(width: buffer.width, height: buffer.height)
        self.maxUndoEntries = max(1, editHistoryCapacity)
        self.editHistory = EditHistory(maxEntries: editHistoryCapacity)
        self.previewCache = previewCache
    }

    public static func load(
        url: URL,
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
        zones: [RetouchZone] = [],
        previewCache: PreviewCache<PreviewCacheKey> = PreviewCache()
    ) async throws -> RetouchSession {
        try Task.checkCancellation()
        let buffer = try PrecisionImageIO.load(url: url)
        try Task.checkCancellation()
        return RetouchSession(
            buffer: buffer,
            profile: profile,
            mode: mode,
            settings: settings,
            zones: zones,
            previewCache: previewCache
        )
    }

    // MARK: - Configuration

    public func updateProfile(_ newProfile: MaterialProfile, resetSettingsToDefault: Bool = true) {
        self.profile = newProfile
        if resetSettingsToDefault {
            self.settings = newProfile.defaultSettings
        }
    }

    public func updateMode(_ newMode: ProcessingMode) {
        self.mode = newMode
        applyModeDefaultsToCandidates()
    }

    public func updateSettings(_ newSettings: RetouchSettings) {
        self.settings = newSettings
    }

    public func currentDetectParameters(includeProtectionMaps: Bool = false) -> DetectParameters {
        DetectParameters(
            profile: profile,
            settings: settings,
            zones: zones,
            includeProtectionMaps: includeProtectionMaps
        )
    }

    public func snapshot() -> SessionSnapshot {
        let confirmed = candidates.filter { $0.tier == .confirmed }.count
        let uncertain = candidates.filter { $0.tier == .uncertain }.count
        let enabled = candidates.filter { $0.isEnabled }.count
        let imageSize = PixelSize(width: originalBuffer.width, height: originalBuffer.height)
        let coverage = ZoneMaskCombiner.zoneCoverageFraction(
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )
        return SessionSnapshot(
            id: id,
            width: originalBuffer.width,
            height: originalBuffer.height,
            sourceBitDepth: originalBuffer.sourceBitDepth,
            profile: profile,
            mode: mode,
            settings: settings,
            candidateCount: candidates.count,
            confirmedCount: confirmed,
            uncertainCount: uncertain,
            enabledCount: enabled,
            changedPixelCount: changedMask.setPixelCount,
            zoneCount: zones.count,
            enabledZoneCount: zones.filter(\.enabled).count,
            zoneCoverageFraction: coverage,
            canUndo: !sessionUndoStack.isEmpty || editHistory.canUndo,
            canRedo: !sessionRedoStack.isEmpty || editHistory.canRedo,
            revision: revision
        )
    }

    // MARK: - Segmentation & Zones

    @discardableResult
    public func selectSubjectAuto(
        maxDimension: Int = SubjectIsolator.defaultMaxDimension
    ) async throws -> RetouchZone? {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        guard let subject = try SubjectIsolator.isolateSubject(
            in: workingBuffer,
            maxDimension: maxDimension,
            order: 0
        ) else {
            return nil
        }
        let before = zones
        zones.removeAll { $0.kind == .subjectAuto }
        zones.insert(subject, at: 0)
        normalizeZoneOrders()
        recordZoneChange(label: "Auto Subject", before: before)
        return subject
    }

    @discardableResult
    public func autoDetectMaterialZones(
        maxDimension: Int = MaterialZoneClassifier.defaultMaxAnalysisDimension
    ) async throws -> [RetouchZone] {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let subject = zones.first { $0.enabled && $0.kind == .subjectAuto }
        let detected = try MaterialZoneClassifier.classifyZones(
            in: workingBuffer,
            subjectZone: subject,
            maxDimension: maxDimension,
            startingOrder: 100
        )
        let before = zones
        zones.removeAll { z in
            z.kind == .materialFDM ||
            z.kind == .materialPlastic ||
            z.kind == .materialGlass ||
            (z.kind == .protect && z.name == "Display Digits Protect")
        }
        zones.append(contentsOf: detected)
        normalizeZoneOrders()
        recordZoneChange(label: "Auto Material Zones", before: before)
        return detected
    }

    @discardableResult
    public func applyAutoBrushStroke(
        points: [MaskPoint],
        brushRadius: Float = 24.0,
        kind: ZoneKind = .autoBrush,
        targetZoneID: UUID? = nil,
        mode: AutoBrushMode = .add,
        materialOverride: MaterialProfile? = nil,
        edgeSensitivity: Float = 0.65,
        colorTolerance: Float = 0.16
    ) async throws -> RetouchZone? {
        try Task.checkCancellation()
        guard !points.isEmpty else { return nil }
        await waitForWorkingBufferReady()
        try Task.checkCancellation()

        let before = zones
        let existingIndex = targetZoneID.flatMap { targetID in
            zones.firstIndex(where: { $0.id == targetID })
        }
        let existing = existingIndex.map { zones[$0] }

        let resultZone = try AutoBrushSelector.applyStroke(
            in: workingBuffer,
            points: points,
            brushRadius: brushRadius,
            kind: existing?.kind ?? kind,
            materialOverride: materialOverride ?? existing?.materialOverride,
            existingZone: existing,
            mode: mode,
            edgeSensitivity: edgeSensitivity,
            colorTolerance: colorTolerance,
            order: existing?.order ?? nextZoneOrder()
        )

        if let idx = existingIndex {
            if let updated = resultZone, !updated.rect.isEmpty, !updated.mask.isEmpty {
                zones[idx] = updated
            } else {
                zones.remove(at: idx)
            }
        } else if let created = resultZone {
            zones.append(created)
        }

        normalizeZoneOrders()
        recordZoneChange(label: kind == .protect ? "Protect Brush" : "Auto Brush", before: before)
        return resultZone
    }

    @discardableResult
    public func segmentAtPointSAM2(
        at point: MaskPoint,
        isForeground: Bool = true,
        kind: ZoneKind = .manualZone,
        name: String = "SAM 2 Zone",
        materialOverride: MaterialProfile? = nil
    ) async throws -> RetouchZone? {
        try await segmentAtPointSAM2(
            points: [SAM2PromptPoint(x: point.x, y: point.y, isForeground: isForeground)],
            kind: kind,
            name: name,
            materialOverride: materialOverride
        )
    }

    @discardableResult
    public func segmentAtPointSAM2(
        points: [SAM2PromptPoint],
        kind: ZoneKind = .manualZone,
        name: String = "SAM 2 Zone",
        materialOverride: MaterialProfile? = nil
    ) async throws -> RetouchZone? {
        try Task.checkCancellation()
        guard let zone = try await SAM2ZoneSegmenter.shared.segment(
            in: originalBuffer,
            points: points,
            cacheToken: id.uuidString,
            kind: kind,
            name: name,
            materialOverride: materialOverride,
            order: nextZoneOrder()
        ) else {
            return nil
        }
        let before = zones
        zones.append(zone)
        normalizeZoneOrders()
        recordZoneChange(label: "SAM 2 Segment", before: before)
        return zone
    }

    public func addZone(_ zone: RetouchZone) {
        let before = zones
        var inserted = zone
        if inserted.order == 0 && !zones.isEmpty {
            inserted.order = nextZoneOrder()
        }
        zones.append(inserted)
        normalizeZoneOrders()
        recordZoneChange(label: "Add Zone", before: before)
    }

    public func setZoneEnabled(id zoneID: UUID, enabled: Bool) {
        guard let idx = zones.firstIndex(where: { $0.id == zoneID }),
              zones[idx].enabled != enabled else { return }
        let before = zones
        zones[idx].enabled = enabled
        recordZoneChange(label: enabled ? "Enable Zone" : "Disable Zone", before: before)
    }

    public func setZoneInverted(id zoneID: UUID, inverted: Bool) {
        guard let idx = zones.firstIndex(where: { $0.id == zoneID }),
              zones[idx].inverted != inverted else { return }
        let before = zones
        zones[idx].inverted = inverted
        recordZoneChange(label: "Invert Zone", before: before)
    }

    public func updateZoneMaterial(id zoneID: UUID, material: MaterialProfile?) {
        guard let idx = zones.firstIndex(where: { $0.id == zoneID }),
              zones[idx].materialOverride != material else { return }
        let before = zones
        zones[idx].materialOverride = material
        recordZoneChange(label: "Zone Material", before: before)
    }

    public func setZoneKind(id zoneID: UUID, kind: ZoneKind) {
        guard let idx = zones.firstIndex(where: { $0.id == zoneID }),
              zones[idx].kind != kind else { return }
        let before = zones
        zones[idx].kind = kind
        switch kind {
        case .protect:
            zones[idx].materialOverride = nil
        case .materialFDM:
            zones[idx].materialOverride = .fdmPrint
        case .materialPlastic:
            zones[idx].materialOverride = .mattePlastic
        case .materialGlass:
            zones[idx].materialOverride = .glassDisplay
        case .subjectAuto, .autoBrush, .manualZone:
            break
        }
        recordZoneChange(label: "Zone Type", before: before)
    }

    public func deleteZone(id zoneID: UUID) {
        guard let idx = zones.firstIndex(where: { $0.id == zoneID }) else { return }
        let before = zones
        zones.remove(at: idx)
        normalizeZoneOrders()
        recordZoneChange(label: "Delete Zone", before: before)
    }

    public func reorderZones(orderedIDs: [UUID]) {
        let byID = Dictionary(uniqueKeysWithValues: zones.map { ($0.id, $0) })
        var reordered: [RetouchZone] = []
        reordered.reserveCapacity(zones.count)
        var seen = Set<UUID>()
        for zid in orderedIDs {
            if let z = byID[zid], seen.insert(zid).inserted {
                reordered.append(z)
            }
        }
        for z in zones where !seen.contains(z.id) {
            reordered.append(z)
        }
        guard reordered != zones else { return }
        let before = zones
        zones = reordered
        normalizeZoneOrders()
        recordZoneChange(label: "Reorder Zones", before: before)
    }

    public func clearZones() {
        guard !zones.isEmpty else { return }
        let before = zones
        zones.removeAll()
        recordZoneChange(label: "Clear Zones", before: before)
    }

    private func nextZoneOrder() -> Int {
        (zones.map(\.order).max() ?? -1) + 10
    }

    private func normalizeZoneOrders() {
        for i in zones.indices {
            zones[i].order = i * 10
        }
    }

    private func recordZoneChange(label: String, before: [RetouchZone]) {
        guard before != zones else { return }
        invalidateDetectionCache()
        sessionRedoStack.removeAll(keepingCapacity: false)
        sessionUndoStack.append(.zoneChange(label: label, before: before, after: zones))
        if sessionUndoStack.count > maxUndoEntries {
            sessionUndoStack.removeFirst(sessionUndoStack.count - maxUndoEntries)
        }
        bumpRevision()
    }

    private func invalidateDetectionCache() {
        lastProbabilityCache = nil
        cachedCandidatesPool.removeAll(keepingCapacity: false)
        cachedFeatureByCandidateID.removeAll(keepingCapacity: false)
        cachedDetectionDiagnostics = nil
        hasCachedDetection = false
    }

    private func recordPixelCommand(_ cmd: EditCommand) {
        editHistory.record(cmd)
        sessionRedoStack.removeAll(keepingCapacity: false)
        sessionUndoStack.append(.pixelEdit)
        if sessionUndoStack.count > maxUndoEntries {
            sessionUndoStack.removeFirst(sessionUndoStack.count - maxUndoEntries)
        }
        bumpRevision()
    }

    // MARK: - Detection & Candidate Triage

    @discardableResult
    public func detect(includeProtectionMaps: Bool = false) async throws -> DetectionResult {
        if profile == .autoMaterial && settings.autoDetectMaterialZones {
            let hasSubject = zones.contains { $0.enabled && $0.kind == .subjectAuto }
            if !hasSubject && settings.autoIsolateOnOpen && settings.autoIsolateSubject {
                _ = try? await selectSubjectAuto()
            }
            let hasMaterialZones = zones.contains {
                $0.enabled && ($0.kind == .materialFDM || $0.kind == .materialPlastic || $0.kind == .materialGlass || $0.materialOverride != nil)
            }
            if !hasMaterialZones {
                _ = try? await autoDetectMaterialZones()
            }
        }
        return try await detect(parameters: currentDetectParameters(includeProtectionMaps: includeProtectionMaps))
    }

    @discardableResult
    public func detect(parameters: DetectParameters) async throws -> DetectionResult {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let result = try await DefectDetector.detect(
            in: workingBuffer,
            parameters: parameters
        )
        try Task.checkCancellation()

        // Enforce strict zone safety invariant even if a caller passes custom zones.
        let filteredCandidates = filterCandidatesByZones(
            result.candidates,
            zones: parameters.zones,
            useZoneMasking: parameters.settings.useZoneMasking
        )

        self.lastDetectionResult = result
        self.candidates = filteredCandidates
        self.lastProbabilityCache = result.probabilityCache
        self.cachedCandidatesPool = result.cachedCandidates
        self.cachedDetectionDiagnostics = result.diagnostics
        self.hasCachedDetection = true
        self.cachedFeatureByCandidateID = Dictionary(
            result.cachedCandidates.map { ($0.baseCandidate.id, $0.featureVector) },
            uniquingKeysWith: { first, _ in first }
        )
        applyModeDefaultsToCandidates()
        if cachedDisplayPreview == nil && workingBuffer.width > 0 && workingBuffer.height > 0 {
            rebuildDisplayPreview(maxDimension: 1600)
        }
        return result
    }

    public var hasProbabilityCache: Bool {
        hasCachedDetection || lastProbabilityCache != nil
    }

    public var probabilityCacheByteCount: Int {
        lastProbabilityCache?.byteCount ?? 0
    }

    public var calibrationSampleCounts: (positives: Int, negatives: Int) {
        (calibrationPositives.count, calibrationNegatives.count)
    }

    /// Re-thresholds cached detections (`< 50 ms`) without re-running ANE or protection maps.
    @discardableResult
    public func rethresholdFromCache(settings overrideSettings: RetouchSettings? = nil) -> DetectionResult? {
        if let overrideSettings {
            self.settings = overrideSettings
        }
        guard hasCachedDetection else { return nil }
        let result = DefectDetector.rethresholdFromCache(
            cachedCandidates: cachedCandidatesPool,
            width: originalBuffer.width,
            height: originalBuffer.height,
            settings: self.settings,
            probabilityCache: lastProbabilityCache,
            diagnostics: cachedDetectionDiagnostics
        )
        let filtered = filterCandidatesByZones(
            result.candidates,
            zones: zones,
            useZoneMasking: self.settings.useZoneMasking
        )
        self.lastDetectionResult = result
        self.candidates = filtered
        self.cachedFeatureByCandidateID = Dictionary(
            cachedCandidatesPool.map { ($0.baseCandidate.id, $0.featureVector) },
            uniquingKeysWith: { first, _ in first }
        )
        applyModeDefaultsToCandidates()
        return result
    }

    @discardableResult
    public func fitSessionCalibration() -> SessionCalibrationWeights? {
        guard let weights = SessionCalibrationAdapter.fit(
            positiveSamples: calibrationPositives,
            negativeSamples: calibrationNegatives
        ) else {
            return nil
        }
        settings.sessionCalibration = weights
        return weights
    }

    public func clearSessionCalibration() {
        settings.sessionCalibration = nil
        calibrationPositives.removeAll(keepingCapacity: false)
        calibrationNegatives.removeAll(keepingCapacity: false)
    }

    private func recordCalibrationSample(positive: Bool, feature: CalibrationFeatureVector) {
        if positive {
            calibrationPositives.append(feature)
            if calibrationPositives.count > 256 {
                calibrationPositives.removeFirst(calibrationPositives.count - 256)
            }
        } else {
            calibrationNegatives.append(feature)
            if calibrationNegatives.count > 256 {
                calibrationNegatives.removeFirst(calibrationNegatives.count - 256)
            }
        }
    }

    private func featureVectorForManualRegion(bounds: PixelRect, mask: BitMask, defectType: DefectType) -> CalibrationFeatureVector {
        let area = max(1, mask.setPixelCount)
        let bw = max(1, bounds.width)
        let bh = max(1, bounds.height)
        let aspect = Float(max(bw, bh)) / Float(min(bw, bh))
        let probs = lastProbabilityCache?.meanProbabilities(in: bounds, mask: mask) ?? (bright: 0, dark: 0, hair: 0, protect: 0)
        let aneCore = max(probs.bright, max(probs.dark, probs.hair))
        return CalibrationFeatureVector(
            aneCore: aneCore,
            aneProtMean: probs.protect,
            area: area,
            aspectRatio: aspect,
            meanRawContrast: 0.14,
            meanChromaContrast: 0.02,
            meanTexture: 0.10,
            meanEdgeBand16: 0.05,
            defectType: defectType
        )
    }

    private func filterCandidatesByZones(
        _ input: [DefectCandidate],
        zones activeZones: [RetouchZone],
        useZoneMasking: Bool
    ) -> [DefectCandidate] {
        let hasProtect = activeZones.contains { $0.enabled && $0.kind == .protect }
        let hasInclusion = useZoneMasking && activeZones.contains { $0.enabled && $0.kind != .protect }
        guard hasProtect || hasInclusion else { return input }

        let imageSize = PixelSize(width: originalBuffer.width, height: originalBuffer.height)
        var kept: [DefectCandidate] = []
        kept.reserveCapacity(input.count)
        for cand in input {
            guard !cand.bounds.isEmpty else { continue }
            let eff = ZoneMaskCombiner.effectiveMask(
                for: cand.bounds,
                imageSize: imageSize,
                zones: activeZones,
                useZoneMasking: useZoneMasking
            )
            var clippedMask = BitMask(width: cand.bounds.width, height: cand.bounds.height)
            var allowedPixels = 0
            for ly in 0..<cand.bounds.height {
                let row = ly * cand.bounds.width
                for lx in 0..<cand.bounds.width where cand.localMask[lx, ly] && eff[row + lx] != 0 {
                    clippedMask.set(lx, ly, true)
                    allowedPixels += 1
                }
            }
            guard allowedPixels > 0 else { continue }
            var updated = cand
            updated.localMask = clippedMask
            updated.area = allowedPixels
            kept.append(updated)
        }
        return kept
    }

    private func applyModeDefaultsToCandidates() {
        for i in candidates.indices {
            switch mode {
            case .automatic, .semiAutomatic:
                candidates[i].isEnabled = (candidates[i].tier == .confirmed)
            case .manual:
                candidates[i].isEnabled = false
            }
        }
    }

    public func approveCandidate(id candidateID: UUID) {
        setCandidateEnabled(id: candidateID, enabled: true)
        if let fv = cachedFeatureByCandidateID[candidateID] {
            recordCalibrationSample(positive: true, feature: fv)
        }
    }

    public func rejectCandidate(id candidateID: UUID) {
        setCandidateEnabled(id: candidateID, enabled: false)
        if let fv = cachedFeatureByCandidateID[candidateID] {
            recordCalibrationSample(positive: false, feature: fv)
        }
    }

    public func setCandidateEnabled(id candidateID: UUID, enabled: Bool) {
        guard let idx = candidates.firstIndex(where: { $0.id == candidateID }) else { return }
        candidates[idx].isEnabled = enabled
        updateDisplayPreview(in: candidates[idx].bounds)
    }

    @discardableResult
    public func setCandidateEnabledAndRestore(
        id candidateID: UUID,
        enabled: Bool,
        options: RestorationOptions = RestorationOptions(),
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        guard let idx = candidates.firstIndex(where: { $0.id == candidateID }) else { return .zero }
        if candidates[idx].isEnabled == enabled {
            return .zero
        }
        if recordFeedback, let fv = cachedFeatureByCandidateID[candidateID] {
            if enabled && candidates[idx].tier == .uncertain {
                recordCalibrationSample(positive: true, feature: fv)
            } else if !enabled {
                recordCalibrationSample(positive: false, feature: fv)
            }
        }
        return try await applyCandidateEnabledDelta(indices: [idx], enabled: enabled, options: options)
    }

    @discardableResult
    public func setUncertainCandidatesEnabledAndRestore(
        ids: [UUID]? = nil,
        enabled: Bool,
        options: RestorationOptions = RestorationOptions(),
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        let filterSet = ids.map(Set.init)
        let targetIndices = candidates.indices.filter { i in
            let c = candidates[i]
            guard c.tier == .uncertain, c.isEnabled != enabled else { return false }
            if let filterSet {
                return filterSet.contains(c.id)
            }
            return true
        }
        guard !targetIndices.isEmpty else { return .zero }
        if recordFeedback {
            for i in targetIndices {
                if let fv = cachedFeatureByCandidateID[candidates[i].id] {
                    recordCalibrationSample(positive: enabled, feature: fv)
                }
            }
        }
        return try await applyCandidateEnabledDelta(indices: targetIndices, enabled: enabled, options: options)
    }

    private func applyCandidateEnabledDelta(
        indices: [Int],
        enabled: Bool,
        options: RestorationOptions
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let w = workingBuffer.width
        let h = workingBuffer.height
        guard w > 0, h > 0, !indices.isEmpty else { return .zero }

        var unionBounds = PixelRect.zero
        var affectedIDs: [UUID] = []
        affectedIDs.reserveCapacity(indices.count)
        for i in indices {
            candidates[i].isEnabled = enabled
            affectedIDs.append(candidates[i].id)
            if !candidates[i].bounds.isEmpty {
                unionBounds = unionBounds.isEmpty ? candidates[i].bounds : unionBounds.union(candidates[i].bounds)
            }
        }
        guard !unionBounds.isEmpty else {
            bumpRevision()
            return .zero
        }

        let featherPad = max(2, Int(ceil(options.featherRadiusOverride ?? settings.featherRadius)))
        let roiPad = max(options.roiPaddingOverride ?? settings.roiPadding, 16) + options.maskExpansion + featherPad + 2
        let dirtyRect = unionBounds.expanded(by: roiPad, clampedToWidth: w, height: h)
        guard !dirtyRect.isEmpty else {
            bumpRevision()
            return .zero
        }

        let recordDelta = dirtyRect.area <= 8_000_000
        let before16 = recordDelta ? workingBuffer.sliceRGB16(rect: dirtyRect) : nil
        let before8 = recordDelta ? workingBuffer.sliceRGB8(rect: dirtyRect) : nil

        if enabled {
            let selected = indices.map { candidates[$0] }
            let filtered = filterCandidatesByZones(
                selected,
                zones: zones,
                useZoneMasking: settings.useZoneMasking
            )
            if !filtered.isEmpty {
                let router = RestorationRouter()
                var buf = await beginWorkingBufferCheckout()
                let result: RestorationResult
                do {
                    result = try await router.restore(
                        buffer: &buf,
                        candidates: filtered,
                        manualMask: nil,
                        settings: settings,
                        profile: profile,
                        options: options,
                        protectionMaps: lastDetectionResult?.protectionMaps,
                        defocusMap: lastDetectionResult?.defocusMap,
                        zones: zones
                    )
                    endWorkingBufferCheckout(buf)
                } catch {
                    endWorkingBufferCheckout(buf)
                    throw error
                }
                changedMask.union(result.changedMask)
            }
        } else {
            let revertMargin = options.maskExpansion + featherPad + 1
            var revertMask = BitMask(width: dirtyRect.width, height: dirtyRect.height)
            for i in indices {
                let cand = candidates[i]
                let candExpanded = cand.bounds.expanded(by: revertMargin, clampedToWidth: w, height: h)
                    .intersection(dirtyRect)
                guard !candExpanded.isEmpty else { continue }
                for gy in candExpanded.y..<candExpanded.maxY {
                    let ly = gy - dirtyRect.y
                    for gx in candExpanded.x..<candExpanded.maxX {
                        let lx = gx - dirtyRect.x
                        // Check within revertMargin around cand.localMask
                        var hits = false
                        let cMinY = max(0, gy - cand.bounds.y - revertMargin)
                        let cMaxY = min(cand.localMask.height - 1, gy - cand.bounds.y + revertMargin)
                        let cMinX = max(0, gx - cand.bounds.x - revertMargin)
                        let cMaxX = min(cand.localMask.width - 1, gx - cand.bounds.x + revertMargin)
                        if cMinX <= cMaxX, cMinY <= cMaxY {
                            outer: for cy in cMinY...cMaxY {
                                for cx in cMinX...cMaxX where cand.localMask[cx, cy] {
                                    hits = true
                                    break outer
                                }
                            }
                        }
                        if hits {
                            revertMask.set(lx, ly, true)
                        }
                    }
                }
            }

            // Preserve pixels covered by remaining enabled candidates or manual brush strokes
            for other in candidates where other.isEnabled && !other.bounds.isEmpty {
                let inter = other.bounds.expanded(by: revertMargin, clampedToWidth: w, height: h)
                    .intersection(dirtyRect)
                guard !inter.isEmpty else { continue }
                for gy in inter.y..<inter.maxY {
                    let ly = gy - dirtyRect.y
                    for gx in inter.x..<inter.maxX {
                        let cx = gx - other.bounds.x
                        let cy = gy - other.bounds.y
                        if cx >= 0, cy >= 0, cx < other.localMask.width, cy < other.localMask.height, other.localMask[cx, cy] {
                            revertMask.set(gx - dirtyRect.x, ly, false)
                        }
                    }
                }
            }
            if !manualBrushMask.isEmpty {
                for ly in 0..<dirtyRect.height {
                    let gy = dirtyRect.y + ly
                    for lx in 0..<dirtyRect.width where revertMask[lx, ly] {
                        let gx = dirtyRect.x + lx
                        if manualBrushMask[gx, gy] && !manualEraserMask[gx, gy] {
                            revertMask.set(lx, ly, false)
                        }
                    }
                }
            }

            let orig16 = originalBuffer.sliceRGB16(rect: dirtyRect)
            let orig8 = originalBuffer.sliceRGB8(rect: dirtyRect)
            var current16 = workingBuffer.sliceRGB16(rect: dirtyRect)
            var current8 = workingBuffer.sliceRGB8(rect: dirtyRect)
            var modified = false
            for ly in 0..<dirtyRect.height {
                for lx in 0..<dirtyRect.width where revertMask[lx, ly] {
                    let base = (ly * dirtyRect.width + lx) * 3
                    if current16[base] != orig16[base] ||
                       current16[base + 1] != orig16[base + 1] ||
                       current16[base + 2] != orig16[base + 2] {
                        current16[base] = orig16[base]
                        current16[base + 1] = orig16[base + 1]
                        current16[base + 2] = orig16[base + 2]
                        if current8 != nil, let o8 = orig8 {
                            current8![base] = o8[base]
                            current8![base + 1] = o8[base + 1]
                            current8![base + 2] = o8[base + 2]
                        }
                        modified = true
                    }
                }
            }
            if modified {
                workingBuffer.writeSlice(rect: dirtyRect, rgb16: current16, rgb8: current8)
            }
            syncChangedMask(in: dirtyRect)
        }

        updateDisplayPreview(in: dirtyRect)
        if let b16 = before16 {
            let cmd = EditCommand.capture(
                label: enabled ? "Approve Defect" : "Reject Defect",
                rect: dirtyRect,
                beforeRGB16: b16,
                beforeRGB8: before8,
                afterBuffer: workingBuffer,
                affectedDefectIDs: affectedIDs
            )
            recordPixelCommand(cmd)
        } else {
            bumpRevision()
        }
        return dirtyRect
    }

    public func approveAllUncertain() {
        var dirty = PixelRect.zero
        for i in candidates.indices where candidates[i].tier == .uncertain {
            candidates[i].isEnabled = true
            dirty = dirty.isEmpty ? candidates[i].bounds : dirty.union(candidates[i].bounds)
        }
        if !dirty.isEmpty {
            updateDisplayPreview(in: dirty)
        }
    }

    public func rejectAllUncertain() {
        var dirty = PixelRect.zero
        for i in candidates.indices where candidates[i].tier == .uncertain {
            candidates[i].isEnabled = false
            dirty = dirty.isEmpty ? candidates[i].bounds : dirty.union(candidates[i].bounds)
        }
        if !dirty.isEmpty {
            updateDisplayPreview(in: dirty)
        }
    }

    public func currentMergedMask(includeUncertain: Bool = false, maskExpansion: Int = 1) -> BitMask {
        MaskProcessor.buildMergedMask(
            candidates: candidates,
            imageWidth: workingBuffer.width,
            imageHeight: workingBuffer.height,
            includeUncertain: includeUncertain,
            maskExpansion: maskExpansion,
            brushMask: manualBrushMask,
            eraserMask: manualEraserMask
        )
    }

    // MARK: - Manual Tools with ROI-Delta Undo/Redo

    @discardableResult
    public func applyBrushStroke(
        points: [MaskPoint],
        radius: Float = 6.0,
        algorithm: RestorationAlgorithm? = nil,
        options: RestorationOptions = RestorationOptions(),
        restoreImmediately: Bool = true,
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        guard !points.isEmpty else { return .zero }
        await waitForWorkingBufferReady()
        try Task.checkCancellation()

        let dirtyRect = MaskProcessor.rasterizeBrushStroke(
            points: points,
            radius: radius,
            width: workingBuffer.width,
            height: workingBuffer.height,
            into: &manualBrushMask
        )
        guard !dirtyRect.isEmpty else { return .zero }

        // Clear erased state under newly brushed area
        for y in dirtyRect.y..<dirtyRect.maxY {
            for x in dirtyRect.x..<dirtyRect.maxX where manualBrushMask[x, y] {
                manualEraserMask.set(x, y, false)
            }
        }

        if !restoreImmediately {
            recordedManualActions.append(EditHistoryRecord(
                kind: .brush,
                xPoints: points.map(\.x),
                yPoints: points.map(\.y),
                radius: radius,
                algorithm: algorithm,
                maskExpansion: options.maskExpansion,
                restorationIntensity: options.restorationIntensity,
                allowML: options.allowML
            ))
            return dirtyRect
        }

        var localStrokeMask = BitMask(width: dirtyRect.width, height: dirtyRect.height)
        for ly in 0..<dirtyRect.height {
            let gy = dirtyRect.y + ly
            for lx in 0..<dirtyRect.width where manualBrushMask[dirtyRect.x + lx, gy] {
                localStrokeMask.set(lx, ly, true)
            }
        }

        let avgRadius = radius
        let defectType: DefectType = avgRadius <= 4.0 ? .hairOrLint : .brightDust
        try await applyManualRegionEdit(
            label: "Brush Heal",
            bounds: dirtyRect,
            localMask: localStrokeMask,
            defectType: defectType,
            algorithm: algorithm ?? .adaptive,
            options: options
        )
        if recordFeedback {
            recordCalibrationSample(
                positive: true,
                feature: featureVectorForManualRegion(bounds: dirtyRect, mask: localStrokeMask, defectType: defectType)
            )
        }
        recordedManualActions.append(EditHistoryRecord(
            kind: .brush,
            xPoints: points.map(\.x),
            yPoints: points.map(\.y),
            radius: radius,
            algorithm: algorithm,
            maskExpansion: options.maskExpansion,
            restorationIntensity: options.restorationIntensity,
            allowML: options.allowML
        ))
        return dirtyRect
    }

    @discardableResult
    public func applyEraserStroke(
        points: [MaskPoint],
        radius: Float = 8.0,
        restoreOriginalPixels: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        guard !points.isEmpty else { return .zero }
        await waitForWorkingBufferReady()
        try Task.checkCancellation()

        let dirtyRect = MaskProcessor.rasterizeBrushStroke(
            points: points,
            radius: radius,
            width: workingBuffer.width,
            height: workingBuffer.height,
            into: &manualEraserMask
        )
        guard !dirtyRect.isEmpty else { return .zero }

        _ = MaskProcessor.rasterizeEraserStroke(
            points: points,
            radius: radius,
            width: workingBuffer.width,
            height: workingBuffer.height,
            from: &manualBrushMask
        )

        if restoreOriginalPixels {
            let before16 = workingBuffer.sliceRGB16(rect: dirtyRect)
            let before8 = workingBuffer.sliceRGB8(rect: dirtyRect)

            let orig16 = originalBuffer.sliceRGB16(rect: dirtyRect)
            let orig8 = originalBuffer.sliceRGB8(rect: dirtyRect)
            var current16 = workingBuffer.sliceRGB16(rect: dirtyRect)
            var current8 = workingBuffer.sliceRGB8(rect: dirtyRect)

            var modified = false
            for ly in 0..<dirtyRect.height {
                let gy = dirtyRect.y + ly
                for lx in 0..<dirtyRect.width where manualEraserMask[dirtyRect.x + lx, gy] {
                    let base = (ly * dirtyRect.width + lx) * 3
                    if current16[base] != orig16[base] ||
                       current16[base + 1] != orig16[base + 1] ||
                       current16[base + 2] != orig16[base + 2] {
                        current16[base] = orig16[base]
                        current16[base + 1] = orig16[base + 1]
                        current16[base + 2] = orig16[base + 2]
                        if current8 != nil, let o8 = orig8 {
                            current8![base] = o8[base]
                            current8![base + 1] = o8[base + 1]
                            current8![base + 2] = o8[base + 2]
                        }
                        modified = true
                    }
                    changedMask.set(dirtyRect.x + lx, gy, false)
                }
            }

            if modified {
                workingBuffer.writeSlice(rect: dirtyRect, rgb16: current16, rgb8: current8)
                updateDisplayPreview(in: dirtyRect)
                let cmd = EditCommand.capture(
                    label: "Eraser",
                    rect: dirtyRect,
                    beforeRGB16: before16,
                    beforeRGB8: before8,
                    afterBuffer: workingBuffer
                )
                recordPixelCommand(cmd)
            }
        }

        recordedManualActions.append(EditHistoryRecord(
            kind: .eraser,
            xPoints: points.map(\.x),
            yPoints: points.map(\.y),
            radius: radius
        ))
        return dirtyRect
    }

    @discardableResult
    public func applySpotHeal(
        at center: MaskPoint,
        searchRadius: Float = 24.0,
        algorithm: RestorationAlgorithm? = nil,
        options: RestorationOptions = RestorationOptions(),
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let spot = MaskProcessor.spotHealMask(
            in: workingBuffer,
            center: center,
            searchRadius: searchRadius,
            sensitivity: settings.sensitivity
        )
        guard !spot.rect.isEmpty, !spot.localMask.isEmpty else { return .zero }

        manualBrushMask.union(spot.localMask, offsetX: spot.rect.x, offsetY: spot.rect.y)
        try await applyManualRegionEdit(
            label: "Spot Heal",
            bounds: spot.rect,
            localMask: spot.localMask,
            defectType: spot.defectType,
            algorithm: algorithm ?? .adaptive,
            options: options
        )
        if recordFeedback {
            recordCalibrationSample(
                positive: true,
                feature: featureVectorForManualRegion(bounds: spot.rect, mask: spot.localMask, defectType: spot.defectType)
            )
        }
        recordedManualActions.append(EditHistoryRecord(
            kind: .spotHeal,
            xPoints: [center.x],
            yPoints: [center.y],
            radius: searchRadius,
            algorithm: algorithm,
            maskExpansion: options.maskExpansion,
            restorationIntensity: options.restorationIntensity,
            allowML: options.allowML
        ))
        return spot.rect
    }

    @discardableResult
    public func applySmartSmudgeSpot(
        at center: MaskPoint,
        radius: Float = 28.0,
        options: RestorationOptions = RestorationOptions(),
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let spot = MaskProcessor.smartSmudgeSpotMask(
            in: workingBuffer,
            center: center,
            radius: radius
        )
        guard !spot.rect.isEmpty, !spot.localMask.isEmpty else { return .zero }

        manualBrushMask.union(spot.localMask, offsetX: spot.rect.x, offsetY: spot.rect.y)
        var smudgeOpts = options
        if smudgeOpts.algorithmOverride != .lamaCoreML {
            smudgeOpts.algorithmOverride = nil
        }
        try await applyManualRegionEdit(
            label: "Smudge Heal",
            bounds: spot.rect,
            localMask: spot.localMask,
            defectType: .smudge,
            algorithm: .patchTexture,
            options: smudgeOpts
        )
        if recordFeedback {
            recordCalibrationSample(
                positive: true,
                feature: featureVectorForManualRegion(bounds: spot.rect, mask: spot.localMask, defectType: .smudge)
            )
        }
        recordedManualActions.append(EditHistoryRecord(
            kind: .smudgeSpot,
            xPoints: [center.x],
            yPoints: [center.y],
            radius: radius,
            algorithm: nil,
            maskExpansion: options.maskExpansion,
            restorationIntensity: options.restorationIntensity,
            allowML: options.allowML
        ))
        return spot.rect
    }

    @discardableResult
    public func applyHairTrace(
        guidePoints: [MaskPoint],
        brushWidth: Float = 2.5,
        snapRadius: Float = 6.0,
        algorithm: RestorationAlgorithm? = nil,
        options: RestorationOptions = RestorationOptions(),
        recordFeedback: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let trace = MaskProcessor.hairTraceMask(
            in: workingBuffer,
            guidePoints: guidePoints,
            brushWidth: brushWidth,
            snapRadius: snapRadius
        )
        guard !trace.rect.isEmpty, !trace.localMask.isEmpty else { return .zero }

        manualBrushMask.union(trace.localMask, offsetX: trace.rect.x, offsetY: trace.rect.y)
        try await applyManualRegionEdit(
            label: "Hair Trace",
            bounds: trace.rect,
            localMask: trace.localMask,
            defectType: .hairOrLint,
            algorithm: algorithm ?? .directional,
            options: options
        )
        if recordFeedback {
            recordCalibrationSample(
                positive: true,
                feature: featureVectorForManualRegion(bounds: trace.rect, mask: trace.localMask, defectType: .hairOrLint)
            )
        }
        recordedManualActions.append(EditHistoryRecord(
            kind: .hairTrace,
            xPoints: guidePoints.map(\.x),
            yPoints: guidePoints.map(\.y),
            radius: brushWidth,
            snapRadius: snapRadius,
            algorithm: algorithm,
            maskExpansion: options.maskExpansion,
            restorationIntensity: options.restorationIntensity,
            allowML: options.allowML
        ))
        return trace.rect
    }

    private func applyManualRegionEdit(
        label: String,
        bounds: PixelRect,
        localMask: BitMask,
        defectType: DefectType,
        algorithm: RestorationAlgorithm,
        options: RestorationOptions
    ) async throws {
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        let imageSize = PixelSize(width: workingBuffer.width, height: workingBuffer.height)
        let roiMask = MaskProcessor.buildROIMask(
            localMask: localMask,
            bounds: bounds,
            imageWidth: workingBuffer.width,
            imageHeight: workingBuffer.height,
            maskExpansion: options.maskExpansion,
            featherRadius: options.featherRadiusOverride ?? settings.featherRadius,
            roiPadding: options.roiPaddingOverride ?? settings.roiPadding,
            featherMode: .cosine,
            eraserMask: nil
        )
        guard !roiMask.rect.isEmpty else { return }

        let allowedInROI = ZoneMaskCombiner.effectiveMask(
            for: roiMask.rect,
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )

        var boolMask = [Bool](repeating: false, count: roiMask.rect.area)
        var clippedAlpha = roiMask.featherAlpha
        var anyAllowed = false
        for ly in 0..<roiMask.rect.height {
            let row = ly * roiMask.rect.width
            for lx in 0..<roiMask.rect.width {
                let idx = row + lx
                if allowedInROI[idx] == 0 {
                    clippedAlpha[idx] = 0.0
                } else {
                    if roiMask.binaryMask[lx, ly] {
                        boolMask[idx] = true
                    }
                    if clippedAlpha[idx] > 0.0 {
                        anyAllowed = true
                    }
                }
            }
        }
        guard anyAllowed else { return }

        let region = RestorationRegion(
            defectType: defectType,
            bounds: bounds,
            area: max(1, localMask.setPixelCount),
            roiRect: roiMask.rect,
            mask: boolMask,
            featherAlpha: clippedAlpha,
            recommendedAlgorithm: algorithm
        )

        let before16 = workingBuffer.sliceRGB16(rect: roiMask.rect)
        let before8 = workingBuffer.sliceRGB8(rect: roiMask.rect)

        let router = RestorationRouter()
        var buf = await beginWorkingBufferCheckout()
        let result: RestorationResult
        do {
            result = try await router.restore(
                buffer: &buf,
                regions: [region],
                settings: settings,
                profile: profile,
                options: options,
                defocusMap: lastDetectionResult?.defocusMap,
                zones: zones
            )
            endWorkingBufferCheckout(buf)
        } catch {
            endWorkingBufferCheckout(buf)
            throw error
        }
        changedMask.union(result.changedMask)
        updateDisplayPreview(in: roiMask.rect)

        let cmd = EditCommand.capture(
            label: label,
            rect: roiMask.rect,
            beforeRGB16: before16,
            beforeRGB8: before8,
            afterBuffer: workingBuffer
        )
        recordPixelCommand(cmd)
    }

    // MARK: - Full-Resolution Restoration

    @discardableResult
    public func restore(
        options: RestorationOptions = RestorationOptions(),
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()

        let imageSize = PixelSize(width: workingBuffer.width, height: workingBuffer.height)

        // Filter manualBrushMask by manualEraserMask and active zones
        var effectiveManual: BitMask?
        if !manualBrushMask.isEmpty {
            var filtered = manualBrushMask
            if !manualEraserMask.isEmpty {
                for y in 0..<filtered.height {
                    for x in 0..<filtered.width where manualEraserMask[x, y] {
                        filtered.set(x, y, false)
                    }
                }
            }
            if let manualBounds = filtered.boundingRect(), !manualBounds.isEmpty,
               (!zones.isEmpty && (settings.useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })) {
                let eff = ZoneMaskCombiner.effectiveMask(
                    for: manualBounds,
                    imageSize: imageSize,
                    zones: zones,
                    useZoneMasking: settings.useZoneMasking
                )
                for ly in 0..<manualBounds.height {
                    let row = ly * manualBounds.width
                    let gy = manualBounds.y + ly
                    for lx in 0..<manualBounds.width where eff[row + lx] == 0 {
                        filtered.set(manualBounds.x + lx, gy, false)
                    }
                }
            }
            if !filtered.isEmpty {
                effectiveManual = filtered
            }
        }

        let zoneFilteredCandidates = filterCandidatesByZones(
            candidates,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )

        // Capture lightweight ROI-delta Undo commands when total defect area is modest
        let enabled = zoneFilteredCandidates.filter { $0.isEnabled && !$0.bounds.isEmpty }
        let totalROIBudget = enabled.reduce(0) { $0 + $1.bounds.expanded(by: settings.roiPadding + 4, clampedToWidth: workingBuffer.width, height: workingBuffer.height).area }
        let recordDeltaRect: PixelRect?
        var before16: [UInt16]?
        var before8: [UInt8]?
        if totalROIBudget > 0 && totalROIBudget <= 8_000_000 {
            let unionRect = enabled.reduce(PixelRect.zero) { $0.union($1.bounds) }
                .expanded(by: settings.roiPadding + 4, clampedToWidth: workingBuffer.width, height: workingBuffer.height)
            if !unionRect.isEmpty && unionRect.area <= 8_000_000 {
                recordDeltaRect = unionRect
                before16 = workingBuffer.sliceRGB16(rect: unionRect)
                before8 = workingBuffer.sliceRGB8(rect: unionRect)
            } else {
                recordDeltaRect = nil
            }
        } else {
            recordDeltaRect = nil
        }

        let router = RestorationRouter()
        var buf = await beginWorkingBufferCheckout()
        let result: RestorationResult
        do {
            result = try await router.restore(
                buffer: &buf,
                candidates: zoneFilteredCandidates,
                manualMask: effectiveManual,
                settings: settings,
                profile: profile,
                options: options,
                protectionMaps: lastDetectionResult?.protectionMaps,
                defocusMap: lastDetectionResult?.defocusMap,
                zones: zones,
                progress: progress
            )
            endWorkingBufferCheckout(buf)
        } catch {
            endWorkingBufferCheckout(buf)
            throw error
        }

        changedMask.union(result.changedMask)
        self.lastRestorationResult = result
        rebuildDisplayPreview(maxDimension: cachedDisplayPreview?.maxDim ?? 1600)

        if let deltaRect = recordDeltaRect, let b16 = before16 {
            let cmd = EditCommand.capture(
                label: "Auto Restore",
                rect: deltaRect,
                beforeRGB16: b16,
                beforeRGB8: before8,
                afterBuffer: workingBuffer,
                affectedDefectIDs: enabled.map { $0.id }
            )
            recordPixelCommand(cmd)
        } else {
            bumpRevision()
        }

        return result
    }

    // MARK: - Undo / Redo / Reset

    @discardableResult
    public func undo() async -> Bool {
        await waitForWorkingBufferReady()
        if let action = sessionUndoStack.popLast() {
            switch action {
            case .pixelEdit:
                guard let cmd = editHistory.undo(on: &workingBuffer) else { return false }
                syncChangedMask(in: cmd.rect)
                updateDisplayPreview(in: cmd.rect)
                sessionRedoStack.append(.pixelEdit)
                bumpRevision()
                return true
            case .zoneChange(let label, let before, let after):
                self.zones = before
                sessionRedoStack.append(.zoneChange(label: label, before: before, after: after))
                bumpRevision()
                return true
            }
        }
        guard let cmd = editHistory.undo(on: &workingBuffer) else { return false }
        syncChangedMask(in: cmd.rect)
        updateDisplayPreview(in: cmd.rect)
        bumpRevision()
        return true
    }

    @discardableResult
    public func redo() async -> Bool {
        await waitForWorkingBufferReady()
        if let action = sessionRedoStack.popLast() {
            switch action {
            case .pixelEdit:
                guard let cmd = editHistory.redo(on: &workingBuffer) else { return false }
                syncChangedMask(in: cmd.rect)
                updateDisplayPreview(in: cmd.rect)
                sessionUndoStack.append(.pixelEdit)
                bumpRevision()
                return true
            case .zoneChange(let label, let before, let after):
                self.zones = after
                sessionUndoStack.append(.zoneChange(label: label, before: before, after: after))
                bumpRevision()
                return true
            }
        }
        guard let cmd = editHistory.redo(on: &workingBuffer) else { return false }
        syncChangedMask(in: cmd.rect)
        updateDisplayPreview(in: cmd.rect)
        bumpRevision()
        return true
    }

    public func resetToOriginal(clearZones: Bool = false) async {
        await waitForWorkingBufferReady()
        workingBuffer = originalBuffer
        manualBrushMask.clearAll()
        manualEraserMask.clearAll()
        changedMask.clearAll()
        editHistory.clear()
        recordedManualActions.removeAll(keepingCapacity: false)
        sampleDustSensitivityBoost = 0.0
        sessionUndoStack.removeAll(keepingCapacity: false)
        sessionRedoStack.removeAll(keepingCapacity: false)
        if clearZones {
            zones.removeAll()
            invalidateDetectionCache()
        }
        lastRestorationResult = nil
        rebuildDisplayPreview(maxDimension: cachedDisplayPreview?.maxDim ?? 1600)
        bumpRevision()
    }

    // MARK: - Sample-Dust Calibration & Non-Destructive Recipe State

    /// Samples local perceptual CIE L*, tangent SNR, and ANE score at a user-clicked missed
    /// speck, promotes any nearby uncertain/disabled candidate, and raises local detection sensitivity.
    @discardableResult
    public func sampleDustAtPoint(_ point: MaskPoint) async -> SampleDustCalibrationResult {
        await waitForWorkingBufferReady()
        let cal = DefectDetector.sampleDustCalibration(
            at: point,
            in: workingBuffer,
            profile: profile,
            settings: settings,
            zones: zones
        )

        sampleDustSensitivityBoost = min(0.35, max(sampleDustSensitivityBoost, cal.recommendedSensitivityBoost))
        let baseSettings = profile.defaultSettings
        settings.sensitivity = min(0.95, max(settings.sensitivity, baseSettings.sensitivity + sampleDustSensitivityBoost))
        settings.defocusDustSensitivity = min(0.95, max(settings.defocusDustSensitivity, baseSettings.defocusDustSensitivity + sampleDustSensitivityBoost * 0.7))

        // Promote any matching nearby candidate under/near the clicked point
        let px = Int(point.x.rounded())
        let py = Int(point.y.rounded())
        var promotedAny = false
        for i in candidates.indices {
            let expanded = candidates[i].bounds.expanded(by: 6, clampedToWidth: workingBuffer.width, height: workingBuffer.height)
            if expanded.contains(x: px, y: py) {
                candidates[i].tier = .confirmed
                candidates[i].isEnabled = true
                promotedAny = true
            }
        }
        if promotedAny {
            bumpRevision()
        }
        return cal
    }

    /// Exports a compact, memory-free recipe capturing all zones, settings, candidate triage
    /// overrides, and manual brush/spot/hair actions for per-image batch export or session restore.
    public func exportEditState(
        maskExpansion: Int = 0,
        restorationIntensity: Float = 1.0,
        allowML: Bool = false
    ) -> ImageEditState {
        var overrides: [CandidateSpatialOverride] = []
        overrides.reserveCapacity(candidates.count / 4 + 1)
        for cand in candidates {
            let modeDefaultEnabled: Bool
            switch mode {
            case .automatic, .semiAutomatic:
                modeDefaultEnabled = (cand.tier == .confirmed)
            case .manual:
                modeDefaultEnabled = false
            }
            if cand.isEnabled != modeDefaultEnabled {
                overrides.append(CandidateSpatialOverride(
                    candidateID: cand.id,
                    bounds: cand.bounds,
                    type: cand.type,
                    isEnabled: cand.isEnabled,
                    tier: cand.tier
                ))
            }
        }

        return ImageEditState(
            profile: profile,
            mode: mode,
            settings: settings,
            zones: zones,
            candidateOverrides: overrides,
            manualActions: recordedManualActions,
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML,
            sampleDustSensitivityBoost: sampleDustSensitivityBoost
        )
    }

    /// Applies an `ImageEditState` recipe onto this session, optionally re-running detection,
    /// spatial candidate overrides, restoration, and recorded manual actions.
    public func applyEditState(
        _ state: ImageEditState,
        replayDetectionAndEdits: Bool = true
    ) async throws {
        try Task.checkCancellation()
        await resetToOriginal(clearZones: true)

        self.profile = state.profile
        self.mode = state.mode
        self.settings = state.settings
        self.zones = state.zones
        self.sampleDustSensitivityBoost = state.sampleDustSensitivityBoost
        bumpRevision()

        guard replayDetectionAndEdits else { return }

        _ = try await detect(includeProtectionMaps: false)
        applyCandidateOverrides(state.candidateOverrides)
        let opts = RestorationOptions(
            allowML: state.allowML,
            restorationIntensity: state.restorationIntensity,
            maskExpansion: state.maskExpansion
        )
        _ = try await restore(options: opts)
        try await replayManualActions(state.manualActions)
    }

    /// Exports detection candidates, recipe state, and an LZFSE-compressed sparse 16-bit delta
    /// for instant session hydration and zero-recompute batch export.
    public func capturePreparedState(
        maskExpansion: Int = 0,
        restorationIntensity: Float = 1.0,
        allowML: Bool = false
    ) async -> (editState: ImageEditState, detection: DetectionResult, deltaData: Data, appliedDefectCount: Int, changedPixelCount: Int) {
        await waitForWorkingBufferReady()
        let state = exportEditState(
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML
        )
        let det: DetectionResult
        if let last = lastDetectionResult {
            var confirmed = BitMask(width: last.width, height: last.height)
            var uncertain = BitMask(width: last.width, height: last.height)
            for cand in candidates {
                if cand.tier == .confirmed {
                    confirmed.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
                } else {
                    uncertain.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
                }
            }
            det = DetectionResult(
                width: last.width,
                height: last.height,
                candidates: candidates,
                confirmedMask: confirmed,
                uncertainMask: uncertain
            )
        } else {
            var confirmed = BitMask(width: originalBuffer.width, height: originalBuffer.height)
            var uncertain = BitMask(width: originalBuffer.width, height: originalBuffer.height)
            for cand in candidates {
                if cand.tier == .confirmed {
                    confirmed.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
                } else {
                    uncertain.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
                }
            }
            det = DetectionResult(
                width: originalBuffer.width,
                height: originalBuffer.height,
                candidates: candidates,
                confirmedMask: confirmed,
                uncertainMask: uncertain
            )
        }
        let deltaData = SparseDelta16.capture(workingBuffer: workingBuffer, changedMask: changedMask)
        let applied = lastRestorationResult?.appliedDefectCount ?? candidates.filter(\.isEnabled).count
        return (state, det, deltaData, applied, changedMask.setPixelCount)
    }

    /// Hydrates this session directly from cached detection results and a sparse 16-bit pixel delta
    /// with zero `detect()` or `restore()` recomputation.
    public func hydrateFromPrepared(
        editState: ImageEditState,
        detection: DetectionResult,
        deltaData: Data,
        appliedDefectCount: Int
    ) async throws {
        await resetToOriginal(clearZones: true)

        self.profile = editState.profile
        self.mode = editState.mode
        self.settings = editState.settings
        self.zones = editState.zones
        self.sampleDustSensitivityBoost = editState.sampleDustSensitivityBoost
        self.recordedManualActions = editState.manualActions
        self.candidates = detection.candidates
        self.lastDetectionResult = detection

        var buf = workingBuffer
        let appliedMask = try SparseDelta16.apply(data: deltaData, onto: &buf)
        self.workingBuffer = buf
        self.changedMask = appliedMask
        self.lastRestorationResult = RestorationResult(
            changedMask: appliedMask,
            appliedDefectCount: appliedDefectCount,
            algorithmsUsed: [:],
            usedLaMa: false,
            elapsedSeconds: 0.0
        )
        rebuildDisplayPreview(maxDimension: cachedDisplayPreview?.maxDim ?? 1600)
        bumpRevision()
    }

    /// Matches saved `CandidateSpatialOverride`s by UUID first, then by spatial overlap / centroid proximity.
    public func applyCandidateOverrides(_ overrides: [CandidateSpatialOverride]) {
        guard !overrides.isEmpty, !candidates.isEmpty else { return }
        for ov in overrides {
            if let exactID = ov.candidateID,
               let idx = candidates.firstIndex(where: { $0.id == exactID }) {
                candidates[idx].isEnabled = ov.isEnabled
                if let tier = ov.tier { candidates[idx].tier = tier }
                continue
            }

            let ovCx = ov.bounds.x + ov.bounds.width / 2
            let ovCy = ov.bounds.y + ov.bounds.height / 2
            var bestIdx: Int?
            var bestScore: Float = 0

            for i in candidates.indices {
                let c = candidates[i]
                let inter = c.bounds.intersection(ov.bounds)
                let iou: Float
                if !inter.isEmpty {
                    let unionArea = c.bounds.area + ov.bounds.area - inter.area
                    iou = unionArea > 0 ? Float(inter.area) / Float(unionArea) : 0
                } else {
                    let cCx = c.bounds.x + c.bounds.width / 2
                    let cCy = c.bounds.y + c.bounds.height / 2
                    let dist = hypotf(Float(cCx - ovCx), Float(cCy - ovCy))
                    iou = dist <= 8.0 ? (1.0 - dist / 16.0) * 0.5 : 0
                }
                let typeBonus: Float = c.type == ov.type ? 0.15 : 0.0
                let score = iou > 0 ? iou + typeBonus : 0
                if score > bestScore {
                    bestScore = score
                    bestIdx = i
                }
            }

            if let idx = bestIdx {
                candidates[idx].isEnabled = ov.isEnabled
                if let tier = ov.tier { candidates[idx].tier = tier }
            }
        }
    }

    /// Replays recorded manual brush, eraser, spot-heal, and hair-trace actions cleanly.
    public func replayManualActions(_ actions: [EditHistoryRecord]) async throws {
        for action in actions {
            try Task.checkCancellation()
            let count = min(action.xPoints.count, action.yPoints.count)
            guard count > 0 else { continue }
            let pts = (0..<count).map { MaskPoint(x: action.xPoints[$0], y: action.yPoints[$0]) }
            let opts = RestorationOptions(
                allowML: action.allowML ?? false,
                restorationIntensity: action.restorationIntensity ?? 1.0,
                maskExpansion: action.maskExpansion ?? 0
            )
            switch action.kind {
            case .brush:
                _ = try await applyBrushStroke(
                    points: pts,
                    radius: action.radius,
                    algorithm: action.algorithm,
                    options: opts,
                    restoreImmediately: true
                )
            case .eraser:
                _ = try await applyEraserStroke(
                    points: pts,
                    radius: action.radius,
                    restoreOriginalPixels: true
                )
            case .spotHeal:
                _ = try await applySpotHeal(
                    at: pts[0],
                    searchRadius: action.radius,
                    algorithm: action.algorithm,
                    options: opts
                )
            case .smudgeSpot:
                _ = try await applySmartSmudgeSpot(
                    at: pts[0],
                    radius: action.radius,
                    options: opts
                )
            case .hairTrace:
                _ = try await applyHairTrace(
                    guidePoints: pts,
                    brushWidth: action.radius,
                    snapRadius: action.snapRadius,
                    algorithm: action.algorithm,
                    options: opts
                )
            }
        }
    }

    private func syncChangedMask(in rect: PixelRect) {
        let clamped = rect.clamped(toWidth: workingBuffer.width, height: workingBuffer.height)
        guard !clamped.isEmpty else { return }
        let w = workingBuffer.width
        for y in clamped.y..<clamped.maxY {
            for x in clamped.x..<clamped.maxX {
                let idx = (y * w + x) * 3
                let differs = workingBuffer.pixels[idx] != originalBuffer.pixels[idx] ||
                              workingBuffer.pixels[idx + 1] != originalBuffer.pixels[idx + 1] ||
                              workingBuffer.pixels[idx + 2] != originalBuffer.pixels[idx + 2]
                changedMask.set(x, y, differs)
            }
        }
    }

    private func bumpRevision() {
        revision &+= 1
        previewCache.removeAll { $0.documentID == id && ($0.variant == "restored" || $0.variant.hasPrefix("spotcheck")) }
    }

    // MARK: - Fast Preview Rendering (LRU <= 128 MB + Incremental Dirty-Rect Buffer)

    public func renderPreview(maxDimension: Int = 1600, showOriginal: Bool = false) async throws -> CGImage {
        let clampedDim = max(64, maxDimension)
        let key = PreviewCacheKey(
            documentID: id,
            revision: showOriginal ? -1 : revision,
            maxDimension: clampedDim,
            variant: showOriginal ? "original" : "restored"
        )
        if let cached = previewCache.image(forKey: key) {
            return cached
        }

        if showOriginal {
            let cgImage = try Self.makeDownscaledPreviewCGImage(from: originalBuffer, maxDimension: clampedDim)
            previewCache.insert(cgImage, forKey: key)
            return cgImage
        }

        await waitForWorkingBufferReady()
        try Task.checkCancellation()

        if cachedDisplayPreview == nil || cachedDisplayPreview?.maxDim != clampedDim {
            rebuildDisplayPreview(maxDimension: clampedDim)
        }
        guard let preview = cachedDisplayPreview else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }
        let cgImage = try Self.makeCGImage(
            width: preview.width,
            height: preview.height,
            rgba8: preview.rgba8,
            colorSpace: workingBuffer.colorSpace
        )
        previewCache.insert(cgImage, forKey: key)
        return cgImage
    }

    private func rebuildDisplayPreview(maxDimension: Int) {
        let srcW = workingBuffer.width
        let srcH = workingBuffer.height
        guard srcW > 0, srcH > 0 else {
            cachedDisplayPreview = nil
            return
        }
        let clampedDim = max(64, maxDimension)
        let scale = min(1.0, Double(clampedDim) / Double(max(srcW, srcH)))
        let dstW = max(1, Int((Double(srcW) * scale).rounded()))
        let dstH = max(1, Int((Double(srcH) * scale).rounded()))
        var rgba8 = [UInt8](repeating: 255, count: dstW * dstH * 4)
        Self.blitDownscaledRegion(
            from: workingBuffer,
            into: &rgba8,
            dstWidth: dstW,
            dstHeight: dstH,
            dxRange: 0..<dstW,
            dyRange: 0..<dstH
        )
        cachedDisplayPreview = (maxDim: clampedDim, width: dstW, height: dstH, rgba8: rgba8)
    }

    private func updateDisplayPreview(in dirtyRect: PixelRect) {
        guard var cache = cachedDisplayPreview else { return }
        let srcW = workingBuffer.width
        let srcH = workingBuffer.height
        guard srcW > 0, srcH > 0, cache.width > 0, cache.height > 0 else { return }

        let clamped = dirtyRect.clamped(toWidth: srcW, height: srcH)
        guard !clamped.isEmpty else { return }

        let dx0 = max(0, (clamped.x * cache.width) / srcW - 1)
        let dx1 = min(cache.width - 1, ((clamped.maxX * cache.width) + srcW - 1) / srcW)
        let dy0 = max(0, (clamped.y * cache.height) / srcH - 1)
        let dy1 = min(cache.height - 1, ((clamped.maxY * cache.height) + srcH - 1) / srcH)
        guard dx0 <= dx1, dy0 <= dy1 else { return }

        // Nil out before mutating so rgba8 maintains refcount == 1 (zero CoW copy).
        cachedDisplayPreview = nil
        Self.blitDownscaledRegion(
            from: workingBuffer,
            into: &cache.rgba8,
            dstWidth: cache.width,
            dstHeight: cache.height,
            dxRange: dx0...dx1,
            dyRange: dy0...dy1
        )
        cachedDisplayPreview = cache
    }

    private static func blitDownscaledRegion<RX: Sequence, RY: Sequence>(
        from buffer: ImageBuffer16,
        into rgba8: inout [UInt8],
        dstWidth: Int,
        dstHeight: Int,
        dxRange: RX,
        dyRange: RY
    ) where RX.Element == Int, RY.Element == Int {
        let srcW = buffer.width
        let srcH = buffer.height
        guard srcW > 0, srcH > 0 else { return }
        let dxList = Array(dxRange)
        guard !dxList.isEmpty else { return }
        let dxStart = dxList[0]
        let dxEnd = dxList[dxList.count - 1]

        if let px8 = buffer.pixels8 {
            px8.withUnsafeBufferPointer { sPtr in
                rgba8.withUnsafeMutableBufferPointer { dPtr in
                    guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                    for dy in dyRange {
                        let sy = min(srcH - 1, (dy * srcH) / dstHeight)
                        let srcRow = sy * srcW
                        let dstRow = dy * dstWidth
                        for dx in dxStart...dxEnd {
                            let sx = min(srcW - 1, (dx * srcW) / dstWidth)
                            let sIdx = (srcRow + sx) * 3
                            let dIdx = (dstRow + dx) * 4
                            d[dIdx] = s[sIdx]
                            d[dIdx + 1] = s[sIdx + 1]
                            d[dIdx + 2] = s[sIdx + 2]
                            d[dIdx + 3] = 255
                        }
                    }
                }
            }
        } else {
            buffer.pixels.withUnsafeBufferPointer { sPtr in
                rgba8.withUnsafeMutableBufferPointer { dPtr in
                    guard let s = sPtr.baseAddress, let d = dPtr.baseAddress else { return }
                    for dy in dyRange {
                        let sy = min(srcH - 1, (dy * srcH) / dstHeight)
                        let srcRow = sy * srcW
                        let dstRow = dy * dstWidth
                        for dx in dxStart...dxEnd {
                            let sx = min(srcW - 1, (dx * srcW) / dstWidth)
                            let sIdx = (srcRow + sx) * 3
                            let dIdx = (dstRow + dx) * 4
                            d[dIdx] = UInt8((UInt32(s[sIdx]) &+ 128) / 257)
                            d[dIdx + 1] = UInt8((UInt32(s[sIdx + 1]) &+ 128) / 257)
                            d[dIdx + 2] = UInt8((UInt32(s[sIdx + 2]) &+ 128) / 257)
                            d[dIdx + 3] = 255
                        }
                    }
                }
            }
        }
    }

    /// Fast non-destructive CLAHE + high-pass micro-contrast diagnostic preview (`H` hotkey)
    /// that amplifies subtle dust and hairs on dark/flat substrates without altering pixel buffers.
    public func makeSpotCheckPreview(
        maxDimension: Int = 1600,
        strength: Float = 1.0,
        showOriginal: Bool = false
    ) async throws -> CGImage {
        let clampedDim = max(64, maxDimension)
        let s = min(max(strength, 0.0), 1.0)
        let variant = "spotcheck_\(showOriginal ? "orig" : "rest")_\(Int((s * 100).rounded()))"
        let key = PreviewCacheKey(
            documentID: id,
            revision: showOriginal ? -1 : revision,
            maxDimension: clampedDim,
            variant: variant
        )
        if let cached = previewCache.image(forKey: key) {
            return cached
        }

        if !showOriginal {
            await waitForWorkingBufferReady()
            try Task.checkCancellation()
        }
        let source = showOriginal ? originalBuffer : workingBuffer
        let cgImage = try Self.makeSpotCheckCGImage(from: source, maxDimension: clampedDim, strength: s)
        previewCache.insert(cgImage, forKey: key)
        return cgImage
    }

    private static func makeSpotCheckCGImage(
        from buffer: ImageBuffer16,
        maxDimension: Int,
        strength: Float
    ) throws -> CGImage {
        let srcW = buffer.width
        let srcH = buffer.height
        guard srcW > 0, srcH > 0 else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }

        let scale = min(1.0, Double(maxDimension) / Double(max(srcW, srcH)))
        let dstW = max(1, Int((Double(srcW) * scale).rounded()))
        let dstH = max(1, Int((Double(srcH) * scale).rounded()))
        let count = dstW * dstH

        var rArr = [Float](repeating: 0, count: count)
        var gArr = [Float](repeating: 0, count: count)
        var bArr = [Float](repeating: 0, count: count)
        var luma = [Float](repeating: 0, count: count)
        let inv65535: Float = 1.0 / 65535.0

        for dy in 0..<dstH {
            let sy = min(srcH - 1, (dy * srcH) / dstH)
            let srcRow = sy * srcW
            let dstRow = dy * dstW
            for dx in 0..<dstW {
                let sx = min(srcW - 1, (dx * srcW) / dstW)
                let sIdx = (srcRow + sx) * 3
                let dIdx = dstRow + dx
                let r = Float(buffer.pixels[sIdx]) * inv65535
                let g = Float(buffer.pixels[sIdx + 1]) * inv65535
                let b = Float(buffer.pixels[sIdx + 2]) * inv65535
                rArr[dIdx] = r
                gArr[dIdx] = g
                bArr[dIdx] = b
                luma[dIdx] = 0.2126 * r + 0.7152 * g + 0.0722 * b
            }
        }

        // Local mean & std (CLAHE-style local gain normalization) + multi-scale high-pass detail boost
        let (localMean, localMAD) = MorphologyEngine.localMeanAndMAD(luma, width: dstW, height: dstH, windowRadius: 20)
        let hpSmooth = MorphologyEngine.gaussianBlur(luma, width: dstW, height: dstH, sigma: 2.5)

        var rgba8 = [UInt8](repeating: 255, count: count * 4)
        for i in 0..<count {
            let origL = luma[i]
            let sigma = max(0.022, 1.48 * localMAD[i])
            let claheL = min(max(0.5 + ((origL - localMean[i]) / sigma) * 0.22, 0.0), 1.0)
            let hp = (origL - hpSmooth[i]) * 2.8
            let eqL = min(max(claheL + hp, 0.0), 1.0)

            let outL = origL * (1.0 - strength) + eqL * strength
            let ratio = origL > 1e-4 ? (outL / origL) : 1.0
            // Softly desaturate extreme gains so chroma noise stays clean
            let chromaGain = min(max(1.0 + (ratio - 1.0) * 0.55, 0.0), 3.0)
            let rr = rArr[i] * (1.0 - strength) + min(max(outL + (rArr[i] - origL) * chromaGain, 0.0), 1.0) * strength
            let gg = gArr[i] * (1.0 - strength) + min(max(outL + (gArr[i] - origL) * chromaGain, 0.0), 1.0) * strength
            let bb = bArr[i] * (1.0 - strength) + min(max(outL + (bArr[i] - origL) * chromaGain, 0.0), 1.0) * strength

            let dIdx = i * 4
            rgba8[dIdx] = UInt8(min(255.0, max(0.0, (rr * 255.0).rounded())))
            rgba8[dIdx + 1] = UInt8(min(255.0, max(0.0, (gg * 255.0).rounded())))
            rgba8[dIdx + 2] = UInt8(min(255.0, max(0.0, (bb * 255.0).rounded())))
            rgba8[dIdx + 3] = 255
        }

        let data = Data(rgba8)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(
                  width: dstW,
                  height: dstH,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: dstW * 4,
                  space: buffer.colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: true,
                  intent: .defaultIntent
              ) else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }
        return image
    }

    private static func makeCGImage(
        width: Int,
        height: Int,
        rgba8: [UInt8],
        colorSpace: CGColorSpace
    ) throws -> CGImage {
        let data = Data(rgba8)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(
                  width: width,
                  height: height,
                  bitsPerComponent: 8,
                  bitsPerPixel: 32,
                  bytesPerRow: width * 4,
                  space: colorSpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: true,
                  intent: .defaultIntent
              ) else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }
        return image
    }

    private static func makeDownscaledPreviewCGImage(from buffer: ImageBuffer16, maxDimension: Int) throws -> CGImage {
        let srcW = buffer.width
        let srcH = buffer.height
        guard srcW > 0, srcH > 0 else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }

        let scale = min(1.0, Double(maxDimension) / Double(max(srcW, srcH)))
        let dstW = max(1, Int((Double(srcW) * scale).rounded()))
        let dstH = max(1, Int((Double(srcH) * scale).rounded()))

        var rgba8 = [UInt8](repeating: 255, count: dstW * dstH * 4)
        blitDownscaledRegion(
            from: buffer,
            into: &rgba8,
            dstWidth: dstW,
            dstHeight: dstH,
            dxRange: 0..<dstW,
            dyRange: 0..<dstH
        )
        return try makeCGImage(width: dstW, height: dstH, rgba8: rgba8, colorSpace: buffer.colorSpace)
    }

    private static func emptyPlaceholder(basedOn buffer: ImageBuffer16) -> ImageBuffer16 {
        ImageBuffer16(
            width: 0,
            height: 0,
            sourceBitDepth: buffer.sourceBitDepth,
            pixels: [],
            colorSpace: buffer.colorSpace,
            iccProfileData: buffer.iccProfileData
        )
    }

    // MARK: - Non-Destructive Export

    public func export(
        to destinationURL: URL,
        format: ImageFormat,
        bitDepth: Int? = nil
    ) async throws {
        try Task.checkCancellation()
        await waitForWorkingBufferReady()
        try Task.checkCancellation()
        try PrecisionImageIO.save(
            workingBuffer,
            to: destinationURL,
            format: format,
            sourceURL: sourceURL,
            bitDepth: bitDepth
        )
    }
}
