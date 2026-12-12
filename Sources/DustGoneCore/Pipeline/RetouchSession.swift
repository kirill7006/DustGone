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
        self.canUndo = canUndo
        self.canRedo = canRedo
        self.revision = revision
    }
}

/// Interactive and automated 16-bit retouching session managing detection, candidate
/// triage, manual brush/eraser/spot-heal/hair-trace tools with ROI-delta Undo/Redo,
/// LRU downscaled preview caching, full-resolution restoration, and non-destructive export.
public actor RetouchSession {
    public let id: UUID
    public let sourceURL: URL?
    public let originalBuffer: ImageBuffer16
    public private(set) var workingBuffer: ImageBuffer16

    public private(set) var profile: MaterialProfile
    public private(set) var mode: ProcessingMode
    public private(set) var settings: RetouchSettings

    public private(set) var candidates: [DefectCandidate] = []
    public private(set) var manualBrushMask: BitMask
    public private(set) var manualEraserMask: BitMask
    public private(set) var changedMask: BitMask

    public private(set) var lastDetectionResult: DetectionResult?
    public private(set) var lastRestorationResult: RestorationResult?
    public private(set) var editHistory: EditHistory
    public private(set) var revision: Int = 0

    public let previewCache: PreviewCache<PreviewCacheKey>

    public init(
        id: UUID = UUID(),
        buffer: ImageBuffer16,
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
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
        self.manualBrushMask = BitMask(width: buffer.width, height: buffer.height)
        self.manualEraserMask = BitMask(width: buffer.width, height: buffer.height)
        self.changedMask = BitMask(width: buffer.width, height: buffer.height)
        self.editHistory = EditHistory(maxEntries: editHistoryCapacity)
        self.previewCache = previewCache
    }

    public static func load(
        url: URL,
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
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

    public func snapshot() -> SessionSnapshot {
        let confirmed = candidates.filter { $0.tier == .confirmed }.count
        let uncertain = candidates.filter { $0.tier == .uncertain }.count
        let enabled = candidates.filter { $0.isEnabled }.count
        return SessionSnapshot(
            id: id,
            width: workingBuffer.width,
            height: workingBuffer.height,
            sourceBitDepth: workingBuffer.sourceBitDepth,
            profile: profile,
            mode: mode,
            settings: settings,
            candidateCount: candidates.count,
            confirmedCount: confirmed,
            uncertainCount: uncertain,
            enabledCount: enabled,
            changedPixelCount: changedMask.setPixelCount,
            canUndo: editHistory.canUndo,
            canRedo: editHistory.canRedo,
            revision: revision
        )
    }

    // MARK: - Detection & Candidate Triage

    @discardableResult
    public func detect(includeProtectionMaps: Bool = false) async throws -> DetectionResult {
        try Task.checkCancellation()
        let result = try await DefectDetector.detect(
            in: workingBuffer,
            profile: profile,
            settings: settings,
            includeProtectionMaps: includeProtectionMaps
        )
        try Task.checkCancellation()

        self.lastDetectionResult = result
        self.candidates = result.candidates
        applyModeDefaultsToCandidates()
        return result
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
    }

    public func rejectCandidate(id candidateID: UUID) {
        setCandidateEnabled(id: candidateID, enabled: false)
    }

    public func setCandidateEnabled(id candidateID: UUID, enabled: Bool) {
        guard let idx = candidates.firstIndex(where: { $0.id == candidateID }) else { return }
        candidates[idx].isEnabled = enabled
    }

    public func approveAllUncertain() {
        for i in candidates.indices where candidates[i].tier == .uncertain {
            candidates[i].isEnabled = true
        }
    }

    public func rejectAllUncertain() {
        for i in candidates.indices where candidates[i].tier == .uncertain {
            candidates[i].isEnabled = false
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
        restoreImmediately: Bool = true
    ) async throws -> PixelRect {
        try Task.checkCancellation()
        guard !points.isEmpty else { return .zero }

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
        return dirtyRect
    }

    @discardableResult
    public func applyEraserStroke(
        points: [MaskPoint],
        radius: Float = 8.0,
        restoreOriginalPixels: Bool = true
    ) throws -> PixelRect {
        try Task.checkCancellation()
        guard !points.isEmpty else { return .zero }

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
                let cmd = EditCommand.capture(
                    label: "Eraser",
                    rect: dirtyRect,
                    beforeRGB16: before16,
                    beforeRGB8: before8,
                    afterBuffer: workingBuffer
                )
                editHistory.record(cmd)
                bumpRevision()
            }
        }

        return dirtyRect
    }

    @discardableResult
    public func applySpotHeal(
        at center: MaskPoint,
        searchRadius: Float = 24.0,
        algorithm: RestorationAlgorithm? = nil,
        options: RestorationOptions = RestorationOptions()
    ) async throws -> PixelRect {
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
        return spot.rect
    }

    @discardableResult
    public func applyHairTrace(
        guidePoints: [MaskPoint],
        brushWidth: Float = 2.5,
        snapRadius: Float = 6.0,
        algorithm: RestorationAlgorithm? = nil,
        options: RestorationOptions = RestorationOptions()
    ) async throws -> PixelRect {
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

        var boolMask = [Bool](repeating: false, count: roiMask.rect.area)
        for ly in 0..<roiMask.rect.height {
            let row = ly * roiMask.rect.width
            for lx in 0..<roiMask.rect.width where roiMask.binaryMask[lx, ly] {
                boolMask[row + lx] = true
            }
        }

        let region = RestorationRegion(
            defectType: defectType,
            bounds: bounds,
            area: max(1, localMask.setPixelCount),
            roiRect: roiMask.rect,
            mask: boolMask,
            featherAlpha: roiMask.featherAlpha,
            recommendedAlgorithm: algorithm
        )

        let before16 = workingBuffer.sliceRGB16(rect: roiMask.rect)
        let before8 = workingBuffer.sliceRGB8(rect: roiMask.rect)

        let router = RestorationRouter()
        var buf = workingBuffer
        workingBuffer = Self.emptyPlaceholder(basedOn: originalBuffer)
        let result: RestorationResult
        do {
            result = try await router.restore(
                buffer: &buf,
                regions: [region],
                settings: settings,
                profile: profile,
                options: options
            )
            workingBuffer = buf
        } catch {
            workingBuffer = buf
            throw error
        }
        changedMask.union(result.changedMask)

        let cmd = EditCommand.capture(
            label: label,
            rect: roiMask.rect,
            beforeRGB16: before16,
            beforeRGB8: before8,
            afterBuffer: workingBuffer
        )
        editHistory.record(cmd)
        bumpRevision()
    }

    // MARK: - Full-Resolution Restoration

    @discardableResult
    public func restore(
        options: RestorationOptions = RestorationOptions(),
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        try Task.checkCancellation()

        // Filter manualBrushMask by manualEraserMask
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
            if !filtered.isEmpty {
                effectiveManual = filtered
            }
        }

        // Capture lightweight ROI-delta Undo commands when total defect area is modest
        let enabled = candidates.filter { $0.isEnabled && !$0.bounds.isEmpty }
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
        var buf = workingBuffer
        workingBuffer = Self.emptyPlaceholder(basedOn: originalBuffer)
        let result: RestorationResult
        do {
            result = try await router.restore(
                buffer: &buf,
                candidates: candidates,
                manualMask: effectiveManual,
                settings: settings,
                profile: profile,
                options: options,
                progress: progress
            )
            workingBuffer = buf
        } catch {
            workingBuffer = buf
            throw error
        }

        changedMask.union(result.changedMask)
        self.lastRestorationResult = result

        if let deltaRect = recordDeltaRect, let b16 = before16 {
            let cmd = EditCommand.capture(
                label: "Auto Restore",
                rect: deltaRect,
                beforeRGB16: b16,
                beforeRGB8: before8,
                afterBuffer: workingBuffer,
                affectedDefectIDs: enabled.map { $0.id }
            )
            editHistory.record(cmd)
        }

        bumpRevision()
        return result
    }

    // MARK: - Undo / Redo / Reset

    @discardableResult
    public func undo() -> Bool {
        guard let cmd = editHistory.undo(on: &workingBuffer) else { return false }
        syncChangedMask(in: cmd.rect)
        bumpRevision()
        return true
    }

    @discardableResult
    public func redo() -> Bool {
        guard let cmd = editHistory.redo(on: &workingBuffer) else { return false }
        syncChangedMask(in: cmd.rect)
        bumpRevision()
        return true
    }

    public func resetToOriginal() {
        workingBuffer = originalBuffer
        manualBrushMask.clearAll()
        manualEraserMask.clearAll()
        changedMask.clearAll()
        editHistory.clear()
        lastRestorationResult = nil
        bumpRevision()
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
        previewCache.removeAll { $0.documentID == id && $0.variant == "restored" }
    }

    // MARK: - Fast Preview Rendering (LRU <= 128 MB)

    public func renderPreview(maxDimension: Int = 1600, showOriginal: Bool = false) throws -> CGImage {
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

        let source = showOriginal ? originalBuffer : workingBuffer
        let cgImage = try Self.makeDownscaledPreviewCGImage(from: source, maxDimension: clampedDim)
        previewCache.insert(cgImage, forKey: key)
        return cgImage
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
        let inv257 = 1.0 / 257.0

        for dy in 0..<dstH {
            let sy = min(srcH - 1, (dy * srcH) / dstH)
            let srcRow = sy * srcW
            let dstRow = dy * dstW
            for dx in 0..<dstW {
                let sx = min(srcW - 1, (dx * srcW) / dstW)
                let sIdx = (srcRow + sx) * 3
                let dIdx = (dstRow + dx) * 4

                rgba8[dIdx] = UInt8(min(255.0, max(0.0, (Double(buffer.pixels[sIdx]) * inv257).rounded())))
                rgba8[dIdx + 1] = UInt8(min(255.0, max(0.0, (Double(buffer.pixels[sIdx + 1]) * inv257).rounded())))
                rgba8[dIdx + 2] = UInt8(min(255.0, max(0.0, (Double(buffer.pixels[sIdx + 2]) * inv257).rounded())))
                rgba8[dIdx + 3] = 255
            }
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
        try PrecisionImageIO.save(
            workingBuffer,
            to: destinationURL,
            format: format,
            sourceURL: sourceURL,
            bitDepth: bitDepth
        )
    }
}
