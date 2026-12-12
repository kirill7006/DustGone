import Foundation
import os

public struct BatchItemSpec: Sendable, Identifiable {
    public let id: UUID
    public let inputURL: URL
    public let outputURL: URL
    public let format: ImageFormat
    public let bitDepth: Int?

    public init(
        id: UUID = UUID(),
        inputURL: URL,
        outputURL: URL,
        format: ImageFormat = .tiffLZW,
        bitDepth: Int? = nil
    ) {
        self.id = id
        self.inputURL = inputURL
        self.outputURL = outputURL
        self.format = format
        self.bitDepth = bitDepth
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

    public init(
        id: UUID,
        inputPath: String,
        outputPath: String,
        status: BatchItemStatus,
        detectedCount: Int,
        appliedCount: Int,
        usedLaMa: Bool,
        elapsedSeconds: Double,
        errorMessage: String? = nil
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

    public func processBatch(
        items: [BatchItemSpec],
        profile: MaterialProfile = .mattePlastic,
        mode: ProcessingMode = .automatic,
        settings: RetouchSettings? = nil,
        restorationOptions: RestorationOptions = RestorationOptions(),
        requestedMaxConcurrency: Int? = nil,
        includeUncertainInBatch: Bool = false,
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
                        let itemResult = await Self.processSingleItem(
                            spec: spec,
                            profile: profile,
                            mode: mode,
                            settings: settings,
                            restorationOptions: restorationOptions,
                            includeUncertainInBatch: includeUncertainInBatch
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
        includeUncertainInBatch: Bool
    ) async -> BatchItemResult {
        let start = CFAbsoluteTimeGetCurrent()
        do {
            try Task.checkCancellation()
            let session = try await RetouchSession.load(
                url: spec.inputURL,
                profile: profile,
                mode: mode,
                settings: settings
            )
            let detection = try await session.detect(includeProtectionMaps: false)
            if includeUncertainInBatch {
                await session.approveAllUncertain()
            }
            let restoration = try await session.restore(options: restorationOptions)
            try await session.export(
                to: spec.outputURL,
                format: spec.format,
                bitDepth: spec.bitDepth
            )
            return BatchItemResult(
                id: spec.id,
                inputPath: spec.inputURL.path,
                outputPath: spec.outputURL.path,
                status: .completed,
                detectedCount: detection.candidates.count,
                appliedCount: restoration.appliedDefectCount,
                usedLaMa: restoration.usedLaMa,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - start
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
}
