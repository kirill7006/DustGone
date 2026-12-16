import CoreGraphics
import Foundation
import os

public struct BatchItemSpec: Sendable, Identifiable {
    public let id: UUID
    public let inputURL: URL
    public let outputURL: URL
    public let format: ImageFormat
    public let bitDepth: Int?
    public let editState: ImageEditState?
    public let convertToSRGB: Bool
    public let shouldSkip: Bool
    internal let preResolutionError: String?

    public init(
        id: UUID = UUID(),
        inputURL: URL,
        outputURL: URL,
        format: ImageFormat = .tiffLZW,
        bitDepth: Int? = nil,
        editState: ImageEditState? = nil,
        convertToSRGB: Bool = false,
        shouldSkip: Bool = false
    ) {
        self.id = id
        self.inputURL = inputURL
        self.outputURL = outputURL
        self.format = format
        self.bitDepth = bitDepth
        self.editState = editState
        self.convertToSRGB = convertToSRGB
        self.shouldSkip = shouldSkip
        self.preResolutionError = nil
    }

    internal init(
        id: UUID = UUID(),
        inputURL: URL,
        outputURL: URL,
        format: ImageFormat,
        bitDepth: Int?,
        editState: ImageEditState?,
        convertToSRGB: Bool,
        shouldSkip: Bool,
        preResolutionError: String?
    ) {
        self.id = id
        self.inputURL = inputURL
        self.outputURL = outputURL
        self.format = format
        self.bitDepth = bitDepth
        self.editState = editState
        self.convertToSRGB = convertToSRGB
        self.shouldSkip = shouldSkip
        self.preResolutionError = preResolutionError
    }
}

public enum BatchItemStatus: String, Codable, Sendable {
    case pending
    case processing
    case completed
    case failed
    case cancelled
}

public struct BatchItemResult: Codable, Sendable, Identifiable {
    public let id: UUID
    public let inputPath: String
    public let outputPath: String
    public let status: BatchItemStatus
    public let detectedCount: Int
    public let appliedCount: Int
    public let usedLaMa: Bool
    public let elapsedSeconds: Double
    public let errorMessage: String?
    public let skipped: Bool
    public let usedPreparedCache: Bool

    public init(
        id: UUID,
        inputPath: String,
        outputPath: String,
        status: BatchItemStatus,
        detectedCount: Int,
        appliedCount: Int,
        usedLaMa: Bool,
        elapsedSeconds: Double,
        errorMessage: String? = nil,
        skipped: Bool = false,
        usedPreparedCache: Bool = false
    ) {
        self.id = id
        self.inputPath = inputPath
        self.outputPath = outputPath
        self.status = status
        self.detectedCount = detectedCount
        self.appliedCount = appliedCount
        self.usedLaMa = usedLaMa
        self.elapsedSeconds = elapsedSeconds
        self.errorMessage = errorMessage
        self.skipped = skipped
        self.usedPreparedCache = usedPreparedCache
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decode(UUID.self, forKey: .id)
        self.inputPath = try c.decode(String.self, forKey: .inputPath)
        self.outputPath = try c.decode(String.self, forKey: .outputPath)
        self.status = try c.decode(BatchItemStatus.self, forKey: .status)
        self.detectedCount = try c.decode(Int.self, forKey: .detectedCount)
        self.appliedCount = try c.decode(Int.self, forKey: .appliedCount)
        self.usedLaMa = try c.decode(Bool.self, forKey: .usedLaMa)
        self.elapsedSeconds = try c.decode(Double.self, forKey: .elapsedSeconds)
        self.errorMessage = try c.decodeIfPresent(String.self, forKey: .errorMessage)
        self.skipped = try c.decodeIfPresent(Bool.self, forKey: .skipped) ?? false
        self.usedPreparedCache = try c.decodeIfPresent(Bool.self, forKey: .usedPreparedCache) ?? false
    }
}

public struct BatchProgress: Sendable {
    public let completedCount: Int
    public let totalCount: Int
    public let failedCount: Int
    public let activeWorkers: Int
    public let recommendedConcurrency: Int
    public let latestResult: BatchItemResult?
    public let resourceSnapshot: ResourceSnapshot

    public init(
        completedCount: Int,
        totalCount: Int,
        failedCount: Int,
        activeWorkers: Int,
        recommendedConcurrency: Int,
        latestResult: BatchItemResult?,
        resourceSnapshot: ResourceSnapshot
    ) {
        self.completedCount = completedCount
        self.totalCount = totalCount
        self.failedCount = failedCount
        self.activeWorkers = activeWorkers
        self.recommendedConcurrency = recommendedConcurrency
        self.latestResult = latestResult
        self.resourceSnapshot = resourceSnapshot
    }
}

public struct BatchSummary: Codable, Sendable {
    public let totalCount: Int
    public let completedCount: Int
    public let failedCount: Int
    public let cancelledCount: Int
    public let elapsedSeconds: Double
    public let peakFootprintBytes: UInt64
    public let items: [BatchItemResult]

    public init(
        totalCount: Int,
        completedCount: Int,
        failedCount: Int,
        cancelledCount: Int,
        elapsedSeconds: Double,
        peakFootprintBytes: UInt64,
        items: [BatchItemResult]
    ) {
        self.totalCount = totalCount
        self.completedCount = completedCount
        self.failedCount = failedCount
        self.cancelledCount = cancelledCount
        self.elapsedSeconds = elapsedSeconds
        self.peakFootprintBytes = peakFootprintBytes
        self.items = items
    }
}

/// Processes multi-image batches with adaptive bounded concurrency driven by
/// `ResourceGovernor`, cooperative cancellation, per-item status/progress callbacks,
/// and deterministic `LaMaInpainter.shared.unload()` cleanup on batch completion.
public actor BatchQueueManager {
    private let governor: ResourceGovernor
    private let cancelState = OSAllocatedUnfairLock<Bool>(initialState: false)

    public init(governor: ResourceGovernor = .shared) {
        self.governor = governor
    }

    public nonisolated func requestCancellation() {
        cancelState.withLock { $0 = true }
    }

    public func resetCancellation() {
        cancelState.withLock { $0 = false }
    }

    private nonisolated var isCancelRequested: Bool {
        cancelState.withLock { $0 }
    }

    /// Studio export entry point resolving per-item destinations, collision policies,
    /// and optional per-image `ImageEditState` recipes cleanly before launching workers.
    public func processBatch(
        items: [(inputURL: URL, editState: ImageEditState?)],
        recipe: ExportRecipe,
        profile: MaterialProfile = .autoMaterial,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
        restorationOptions: RestorationOptions = RestorationOptions(),
        requestedMaxConcurrency: Int? = nil,
        includeUncertainInBatch: Bool = false,
        preparedCache: SessionPreparedCache? = nil,
        inMemorySessionsByPath: [String: RetouchSession] = [:],
        onStatus: (@Sendable (UUID, BatchItemStatus, BatchItemResult?) -> Void)? = nil,
        onProgress: (@Sendable (BatchProgress) -> Void)? = nil
    ) async -> BatchSummary {
        var specs: [BatchItemSpec] = []
        specs.reserveCapacity(items.count)
        var reservedPaths = Set<String>()

        for (index, item) in items.enumerated() {
            let itemProfile = item.editState?.profile ?? profile
            do {
                let resolution = try recipe.resolveOutputURL(
                    for: item.inputURL,
                    profile: itemProfile,
                    counter: index + 1,
                    reservedPaths: reservedPaths
                )
                reservedPaths.insert(resolution.outputURL.resolvingSymlinksInPath().standardizedFileURL.path)
                specs.append(BatchItemSpec(
                    inputURL: item.inputURL,
                    outputURL: resolution.outputURL,
                    format: recipe.effectiveFormat,
                    bitDepth: recipe.effectiveBitDepth,
                    editState: item.editState,
                    convertToSRGB: recipe.convertToSRGB,
                    shouldSkip: resolution.shouldSkip
                ))
            } catch {
                specs.append(BatchItemSpec(
                    inputURL: item.inputURL,
                    outputURL: item.inputURL,
                    format: recipe.effectiveFormat,
                    bitDepth: recipe.effectiveBitDepth,
                    editState: item.editState,
                    convertToSRGB: recipe.convertToSRGB,
                    shouldSkip: false,
                    preResolutionError: error.localizedDescription
                ))
            }
        }

        return await processBatch(
            items: specs,
            profile: profile,
            mode: mode,
            settings: settings,
            restorationOptions: restorationOptions,
            requestedMaxConcurrency: requestedMaxConcurrency,
            includeUncertainInBatch: includeUncertainInBatch,
            preparedCache: preparedCache,
            inMemorySessionsByPath: inMemorySessionsByPath,
            onStatus: onStatus,
            onProgress: onProgress
        )
    }

    public func processBatch(
        items: [BatchItemSpec],
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
        restorationOptions: RestorationOptions = RestorationOptions(),
        requestedMaxConcurrency: Int? = nil,
        includeUncertainInBatch: Bool = false,
        preparedCache: SessionPreparedCache? = nil,
        inMemorySessionsByPath: [String: RetouchSession] = [:],
        onStatus: (@Sendable (UUID, BatchItemStatus, BatchItemResult?) -> Void)? = nil,
        onProgress: (@Sendable (BatchProgress) -> Void)? = nil
    ) async -> BatchSummary {
        let batchStart = CFAbsoluteTimeGetCurrent()
        cancelState.withLock { $0 = false }

        var resultsById: [UUID: BatchItemResult] = [:]
        var peakFootprint = governor.currentFootprintBytes()
        var completedCount = 0
        var failedCount = 0
        var cancelledCount = 0

        for spec in items {
            onStatus?(spec.id, .pending, nil)
        }

        var nextIndex = 0
        var activeCount = 0

        await withTaskGroup(of: (UUID, BatchItemResult).self) { group in
            func launchUpToLimit() {
                let allowed = governor.recommendedBatchConcurrency(requestedMax: requestedMaxConcurrency)
                while activeCount < allowed && nextIndex < items.count && !isCancelRequested && !Task.isCancelled {
                    let spec = items[nextIndex]
                    nextIndex += 1
                    activeCount += 1
                    onStatus?(spec.id, .processing, nil)

                    group.addTask {
                        let stdPath = spec.inputURL.standardizedFileURL.path
                        let memSession = inMemorySessionsByPath[stdPath]
                        let itemResult = await Self.processSingleItem(
                            spec: spec,
                            profile: profile,
                            mode: mode,
                            settings: settings,
                            restorationOptions: restorationOptions,
                            includeUncertainInBatch: includeUncertainInBatch,
                            preparedCache: preparedCache,
                            inMemorySession: memSession
                        )
                        return (spec.id, itemResult)
                    }
                }
            }

            launchUpToLimit()

            while let (itemID, itemResult) = await group.next() {
                activeCount -= 1
                resultsById[itemID] = itemResult

                switch itemResult.status {
                case .completed:
                    completedCount += 1
                case .failed:
                    failedCount += 1
                case .cancelled:
                    cancelledCount += 1
                case .pending, .processing:
                    break
                }

                let footprint = governor.currentFootprintBytes()
                if footprint > peakFootprint {
                    peakFootprint = footprint
                }

                onStatus?(itemID, itemResult.status, itemResult)
                let snap = governor.snapshot(requestedMaxConcurrency: requestedMaxConcurrency)
                onProgress?(BatchProgress(
                    completedCount: completedCount + failedCount + cancelledCount,
                    totalCount: items.count,
                    failedCount: failedCount,
                    activeWorkers: activeCount,
                    recommendedConcurrency: snap.recommendedConcurrency,
                    latestResult: itemResult,
                    resourceSnapshot: snap
                ))

                if isCancelRequested || Task.isCancelled {
                    group.cancelAll()
                } else {
                    launchUpToLimit()
                }
            }
        }

        // Record any remaining unstarted items as cancelled if aborted early
        for spec in items where resultsById[spec.id] == nil {
            let cancelled = BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .cancelled,
                detectedCount: 0,
                appliedCount: 0,
                usedLaMa: false,
                elapsedSeconds: 0.0,
                errorMessage: "Cancelled"
            )
            resultsById[spec.id] = cancelled
            cancelledCount += 1
            onStatus?(spec.id, .cancelled, cancelled)
        }

        await LaMaInpainter.shared.unload()
        await MicroInpaintInpainter.shared.unload()

        let orderedResults = items.compactMap { resultsById[$0.id] }
        return BatchSummary(
            totalCount: items.count,
            completedCount: completedCount,
            failedCount: failedCount,
            cancelledCount: cancelledCount,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - batchStart,
            peakFootprintBytes: peakFootprint,
            items: orderedResults
        )
    }

    private static func processSingleItem(
        spec: BatchItemSpec,
        profile: MaterialProfile,
        mode: ProcessingMode,
        settings: RetouchSettings?,
        restorationOptions: RestorationOptions,
        includeUncertainInBatch: Bool,
        preparedCache: SessionPreparedCache?,
        inMemorySession: RetouchSession?
    ) async -> BatchItemResult {
        let start = CFAbsoluteTimeGetCurrent()
        if let preErr = spec.preResolutionError {
            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .failed,
                detectedCount: 0,
                appliedCount: 0,
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                errorMessage: preErr
            )
        }
        if spec.shouldSkip {
            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .completed,
                detectedCount: 0,
                appliedCount: 0,
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                errorMessage: "Skipped (existing file)",
                skipped: true
            )
        }

        do {
            try Task.checkCancellation()

            let effProfile = spec.editState?.profile ?? profile
            let effMode = spec.editState?.mode ?? mode
            let effSettings = spec.editState?.settings ?? (settings ?? effProfile.defaultSettings)
            let effZones = spec.editState?.zones ?? []
            let effOverrides = spec.editState?.candidateOverrides ?? []
            let effManual = spec.editState?.manualActions ?? []
            let effAllowML = (spec.editState?.allowML ?? false) || restorationOptions.allowML
            let effMaskExp = max(restorationOptions.maskExpansion, spec.editState?.maskExpansion ?? 0)
            let effIntensity = spec.editState?.restorationIntensity ?? restorationOptions.restorationIntensity
            let effBoost = spec.editState?.sampleDustSensitivityBoost ?? 0.0
            let effIncludeUncertain = (spec.editState == nil) && includeUncertainInBatch

            var expectedResultFP: String?
            if let sourceFP = SourceFileFingerprint.capture(for: spec.inputURL) {
                let detFP = PreparedCacheKey.detectionFingerprint(
                    source: sourceFP,
                    profile: effProfile,
                    mode: effMode,
                    settings: effSettings,
                    zones: effZones,
                    sampleDustSensitivityBoost: effBoost
                )
                expectedResultFP = PreparedCacheKey.resultFingerprint(
                    detectionFingerprint: detFP,
                    candidateOverrides: effOverrides,
                    manualActions: effManual,
                    maskExpansion: effMaskExp,
                    restorationIntensity: effIntensity,
                    allowML: effAllowML,
                    includeUncertain: effIncludeUncertain
                )
            }

            // Fast Path 1: Active open session in memory matches the effective recipe
            if let memSession = inMemorySession, let expFP = expectedResultFP,
               let sourceFP = SourceFileFingerprint.capture(for: spec.inputURL) {
                let memState = await memSession.exportEditState(
                    maskExpansion: effMaskExp,
                    restorationIntensity: effIntensity,
                    allowML: effAllowML
                )
                let memDetFP = PreparedCacheKey.detectionFingerprint(
                    source: sourceFP,
                    profile: memState.profile,
                    mode: memState.mode,
                    settings: memState.settings,
                    zones: memState.zones,
                    sampleDustSensitivityBoost: memState.sampleDustSensitivityBoost
                )
                let memResFP = PreparedCacheKey.resultFingerprint(
                    detectionFingerprint: memDetFP,
                    candidateOverrides: memState.candidateOverrides,
                    manualActions: memState.manualActions,
                    maskExpansion: memState.maskExpansion,
                    restorationIntensity: memState.restorationIntensity,
                    allowML: memState.allowML,
                    includeUncertain: effIncludeUncertain
                )
                if memResFP == expFP {
                    let buffer = await memSession.workingBuffer
                    let snap = await memSession.snapshot()
                    try await exportFinalBuffer(buffer, session: memSession, spec: spec)
                    return BatchItemResult(
                        id: spec.id,
                        inputPath: spec.inputURL.path,
                        outputPath: spec.outputURL.path,
                        status: .completed,
                        detectedCount: snap.candidateCount,
                        appliedCount: snap.enabledCount,
                        usedLaMa: false,
                        elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                        usedPreparedCache: true
                    )
                }
            }

            // Fast Path 2: Ephemeral sparse 16-bit delta cache hit -> zero detect/restore recomputation
            if let preparedCache, let expFP = expectedResultFP,
               let cached = preparedCache.loadEntry(for: spec.inputURL, expectedResultFingerprint: expFP) {
                var buffer = try PrecisionImageIO.load(url: spec.inputURL)
                _ = try SparseDelta16.apply(data: cached.deltaData, onto: &buffer)
                try await exportFinalBuffer(buffer, session: nil, spec: spec)
                return BatchItemResult(
                    id: spec.id,
                    inputPath: spec.inputURL.path,
                    outputPath: spec.outputURL.path,
                    status: .completed,
                    detectedCount: cached.detection.candidates.count,
                    appliedCount: cached.appliedDefectCount,
                    usedLaMa: false,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                    usedPreparedCache: true
                )
            }

            let session: RetouchSession
            let detection: DetectionResult
            let restoration: RestorationResult

            if let editState = spec.editState {
                session = try await RetouchSession.load(
                    url: spec.inputURL,
                    profile: editState.profile,
                    mode: editState.mode,
                    settings: editState.settings,
                    zones: editState.zones
                )
                try await session.applyEditState(editState, replayDetectionAndEdits: false)
                detection = try await session.detect(includeProtectionMaps: false)
                await session.applyCandidateOverrides(editState.candidateOverrides)

                var effectiveOptions = restorationOptions
                effectiveOptions.allowML = editState.allowML || restorationOptions.allowML
                effectiveOptions.maskExpansion = max(restorationOptions.maskExpansion, editState.maskExpansion)
                effectiveOptions.restorationIntensity = editState.restorationIntensity

                restoration = try await session.restore(options: effectiveOptions)
                try await session.replayManualActions(editState.manualActions)
            } else {
                session = try await RetouchSession.load(
                    url: spec.inputURL,
                    profile: profile,
                    mode: mode,
                    settings: settings
                )
                let effectiveSettings = settings ?? profile.defaultSettings
                if effectiveSettings.useZoneMasking {
                    if effectiveSettings.autoIsolateSubject || effectiveSettings.autoIsolateOnOpen {
                        _ = try await session.selectSubjectAuto()
                    }
                    if effectiveSettings.autoDetectMaterialZones {
                        _ = try await session.autoDetectMaterialZones()
                    }
                }
                detection = try await session.detect(includeProtectionMaps: false)
                if includeUncertainInBatch {
                    await session.approveAllUncertain()
                }
                restoration = try await session.restore(options: restorationOptions)
            }

            if let preparedCache {
                let captured = await session.capturePreparedState(
                    maskExpansion: effMaskExp,
                    restorationIntensity: effIntensity,
                    allowML: effAllowML
                )
                preparedCache.store(
                    url: spec.inputURL,
                    editState: captured.editState,
                    detection: captured.detection,
                    deltaData: captured.deltaData,
                    appliedDefectCount: captured.appliedDefectCount,
                    changedPixelCount: captured.changedPixelCount,
                    includeUncertain: effIncludeUncertain
                )
            }

            let finalBuffer = await session.workingBuffer
            try await exportFinalBuffer(finalBuffer, session: session, spec: spec)

            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .completed,
                detectedCount: detection.candidates.count,
                appliedCount: restoration.appliedDefectCount,
                usedLaMa: restoration.usedLaMa,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                usedPreparedCache: false
            )
        } catch is CancellationError {
            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .cancelled,
                detectedCount: 0,
                appliedCount: 0,
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                errorMessage: "Cancelled"
            )
        } catch {
            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .failed,
                detectedCount: 0,
                appliedCount: 0,
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                errorMessage: error.localizedDescription
            )
        }
    }

    private static func exportFinalBuffer(
        _ buffer: ImageBuffer16,
        session: RetouchSession?,
        spec: BatchItemSpec
    ) async throws {
        if spec.convertToSRGB && !ColorSpaceManager.areEquivalent(buffer.colorSpace, ColorSpaceManager.sRGB) {
            let srgbBuffer = try convertBufferToSRGB(buffer)
            try PrecisionImageIO.save(
                srgbBuffer,
                to: spec.outputURL,
                format: spec.format,
                sourceURL: spec.inputURL,
                bitDepth: spec.bitDepth
            )
        } else if let session {
            try await session.export(
                to: spec.outputURL,
                format: spec.format,
                bitDepth: spec.bitDepth
            )
        } else {
            try PrecisionImageIO.save(
                buffer,
                to: spec.outputURL,
                format: spec.format,
                sourceURL: spec.inputURL,
                bitDepth: spec.bitDepth
            )
        }
    }

    private static func convertBufferToSRGB(_ buffer: ImageBuffer16) throws -> ImageBuffer16 {
        let w = buffer.width
        let h = buffer.height
        guard w > 0, h > 0 else { return buffer }

        var out16 = [UInt16](repeating: 0, count: w * h * 3)
        let stripH = 512
        var y = 0
        while y < h {
            let curH = min(stripH, h - y)
            let stripRect = PixelRect(x: 0, y: y, width: w, height: curH)
            let roi = buffer.extractFloat32ROI(rect: stripRect)
            let converted = try ColorSpaceManager.convertROI(
                roi,
                from: buffer.colorSpace,
                to: ColorSpaceManager.sRGB
            )
            let rowStart = y * w * 3
            let pxCount = w * curH
            for i in 0..<pxCount {
                let d = rowStart + i * 3
                out16[d] = UInt16((min(max(converted.red[i], 0.0), 1.0) * 65535.0).rounded())
                out16[d + 1] = UInt16((min(max(converted.green[i], 0.0), 1.0) * 65535.0).rounded())
                out16[d + 2] = UInt16((min(max(converted.blue[i], 0.0), 1.0) * 65535.0).rounded())
            }
            y += curH
        }

        return ImageBuffer16(
            width: w,
            height: h,
            sourceBitDepth: buffer.sourceBitDepth,
            pixels: out16,
            alpha: buffer.alpha,
            colorSpace: ColorSpaceManager.sRGB,
            metadata: buffer.metadata,
            originalOrientation: buffer.originalOrientation,
            sourceURL: buffer.sourceURL,
            sourceIsGrayscale: buffer.sourceIsGrayscale
        )
    }
}
