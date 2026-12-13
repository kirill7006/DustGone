import AppKit
import CoreGraphics
import CoreML
import DustGoneCore
import Foundation
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

public enum WorkspaceTool: String, CaseIterable, Identifiable, Sendable {
    case panInspect
    case autoMaskBrush
    case protectBrush
    case sam2Click
    case maskBrush
    case maskEraser
    case spotHeal
    case hairTrace

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .panInspect: return "hand.raised"
        case .autoMaskBrush: return "lasso"
        case .protectBrush: return "shield.lefthalf.filled"
        case .sam2Click: return "scope"
        case .maskBrush: return "paintbrush.pointed"
        case .maskEraser: return "eraser"
        case .spotHeal: return "wand.and.stars"
        case .hairTrace: return "scribble.variable"
        }
    }

    public var isZoneTool: Bool {
        switch self {
        case .autoMaskBrush, .protectBrush, .sam2Click:
            return true
        default:
            return false
        }
    }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .panInspect: return L("tool.pan")
        case .autoMaskBrush: return L("tool.auto_mask_brush")
        case .protectBrush: return L("tool.protect_brush")
        case .sam2Click: return L("tool.sam2_click")
        case .maskBrush: return L("tool.brush")
        case .maskEraser: return L("tool.eraser")
        case .spotHeal: return L("tool.spot_heal")
        case .hairTrace: return L("tool.hair_trace")
        }
    }

    public var shortcutHint: String {
        switch self {
        case .panInspect: return "V"
        case .autoMaskBrush: return "A"
        case .protectBrush: return "P"
        case .sam2Click: return "S"
        case .maskBrush: return "B"
        case .maskEraser: return "E"
        case .spotHeal: return "J"
        case .hairTrace: return "L"
        }
    }
}

public struct ANETelemetrySummary: Equatable, Sendable {
    public var dustSegReport: ANEDiagnosticsReport?
    public var sam2EncoderReport: ANEDiagnosticsReport?
    public var classifierReport: ANEDiagnosticsReport?
    public var isInspecting: Bool = false
    public var lastDenseANEElapsedMs: Double?
    public var lastEffectiveBackend: DetectorBackend?
    public var lastANEModelStatus: String?
    public var lastError: String?

    public init(
        dustSegReport: ANEDiagnosticsReport? = nil,
        sam2EncoderReport: ANEDiagnosticsReport? = nil,
        classifierReport: ANEDiagnosticsReport? = nil,
        isInspecting: Bool = false,
        lastDenseANEElapsedMs: Double? = nil,
        lastEffectiveBackend: DetectorBackend? = nil,
        lastANEModelStatus: String? = nil,
        lastError: String? = nil
    ) {
        self.dustSegReport = dustSegReport
        self.sam2EncoderReport = sam2EncoderReport
        self.classifierReport = classifierReport
        self.isInspecting = isInspecting
        self.lastDenseANEElapsedMs = lastDenseANEElapsedMs
        self.lastEffectiveBackend = lastEffectiveBackend
        self.lastANEModelStatus = lastANEModelStatus
        self.lastError = lastError
    }
}

public enum CanvasViewMode: String, CaseIterable, Identifiable, Sendable {
    case result
    case original
    case splitBeforeAfter
    case maskOverlay

    public var id: String { rawValue }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .result: return L("view.result")
        case .original: return L("view.original")
        case .splitBeforeAfter: return L("view.split")
        case .maskOverlay: return L("view.mask")
        }
    }
}

public enum ZoomMode: Equatable, Sendable {
    case fit
    case custom(CGFloat)
}

public enum BatchExportFormatOption: String, CaseIterable, Identifiable, Sendable {
    case tiffLZW16
    case tiffUncompressed16
    case png16
    case jpeg95

    public var id: String { rawValue }

    public var imageFormat: ImageFormat {
        switch self {
        case .tiffLZW16: return .tiffLZW
        case .tiffUncompressed16: return .tiffUncompressed
        case .png16: return .png
        case .jpeg95: return .jpeg(quality: 0.95)
        }
    }

    public var bitDepth: Int? {
        switch self {
        case .tiffLZW16, .tiffUncompressed16, .png16: return 16
        case .jpeg95: return 8
        }
    }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .tiffLZW16: return L("batch.format.tiff_lzw")
        case .tiffUncompressed16: return L("batch.format.tiff_uncompressed")
        case .png16: return L("batch.format.png16")
        case .jpeg95: return L("batch.format.jpeg95")
        }
    }
}

public struct GalleryItem: Identifiable, Equatable, @unchecked Sendable {
    public let id: UUID
    public let url: URL
    public let fileName: String
    public var thumbnail: CGImage?
    public var width: Int?
    public var height: Int?
    public var bitDepth: Int?
    public var colorSpaceName: String?
    public var detectedCount: Int?
    public var appliedCount: Int?
    public var isSelectedForBatch: Bool

    public init(
        id: UUID = UUID(),
        url: URL,
        thumbnail: CGImage? = nil,
        width: Int? = nil,
        height: Int? = nil,
        bitDepth: Int? = nil,
        colorSpaceName: String? = nil,
        detectedCount: Int? = nil,
        appliedCount: Int? = nil,
        isSelectedForBatch: Bool = true
    ) {
        self.id = id
        self.url = url
        self.fileName = url.lastPathComponent
        self.thumbnail = thumbnail
        self.width = width
        self.height = height
        self.bitDepth = bitDepth
        self.colorSpaceName = colorSpaceName
        self.detectedCount = detectedCount
        self.appliedCount = appliedCount
        self.isSelectedForBatch = isSelectedForBatch
    }

    public static func == (lhs: GalleryItem, rhs: GalleryItem) -> Bool {
        lhs.id == rhs.id &&
        lhs.url == rhs.url &&
        lhs.width == rhs.width &&
        lhs.height == rhs.height &&
        lhs.bitDepth == rhs.bitDepth &&
        lhs.detectedCount == rhs.detectedCount &&
        lhs.appliedCount == rhs.appliedCount &&
        lhs.isSelectedForBatch == rhs.isSelectedForBatch &&
        (lhs.thumbnail != nil) == (rhs.thumbnail != nil)
    }
}

public struct BatchUIItem: Identifiable, Sendable {
    public let id: UUID
    public let galleryItemID: UUID
    public let inputURL: URL
    public let fileName: String
    public var isIncluded: Bool
    public var status: BatchItemStatus
    public var detectedCount: Int
    public var appliedCount: Int
    public var elapsedSeconds: Double
    public var errorMessage: String?

    public init(
        id: UUID = UUID(),
        galleryItemID: UUID,
        inputURL: URL,
        isIncluded: Bool = true,
        status: BatchItemStatus = .pending,
        detectedCount: Int = 0,
        appliedCount: Int = 0,
        elapsedSeconds: Double = 0,
        errorMessage: String? = nil
    ) {
        self.id = id
        self.galleryItemID = galleryItemID
        self.inputURL = inputURL
        self.fileName = inputURL.lastPathComponent
        self.isIncluded = isIncluded
        self.status = status
        self.detectedCount = detectedCount
        self.appliedCount = appliedCount
        self.elapsedSeconds = elapsedSeconds
        self.errorMessage = errorMessage
    }
}

public enum RecordedManualAction: Sendable {
    case brush(points: [MaskPoint], radius: Float)
    case eraser(points: [MaskPoint], radius: Float)
    case spotHeal(center: MaskPoint, searchRadius: Float)
    case hairTrace(guidePoints: [MaskPoint], brushWidth: Float)
}

@MainActor
@Observable
public final class AppViewModel {
    public static let supportedExtensions: Set<String> = ["tif", "tiff", "png", "jpg", "jpeg"]
    public static let supportedUTTypes: [UTType] = [.tiff, .png, .jpeg]

    // MARK: - Workspace & Gallery
    public var galleryItems: [GalleryItem] = []
    public var activeItemID: UUID?

    // MARK: - Session & Preview State
    public private(set) var session: RetouchSession?
    public private(set) var snapshot: SessionSnapshot?
    public private(set) var zones: [RetouchZone] = []
    public private(set) var candidates: [DefectCandidate] = []
    public private(set) var mergedMask: BitMask?
    public private(set) var uncertainMask: BitMask?
    public private(set) var manualBrushMask: BitMask?
    public private(set) var manualEraserMask: BitMask?
    public private(set) var previewResultCGImage: CGImage?
    public private(set) var previewOriginalCGImage: CGImage?
    public private(set) var lastElapsedSeconds: Double = 0.0
    public private(set) var lastDetectionDiagnostics: DetectionDiagnostics?
    public private(set) var imageColorSpaceDescription: String = ""

    // MARK: - Processing Configuration
    public var mode: ProcessingMode = .automatic
    public var profile: MaterialProfile = .mattePlastic
    public var settings: RetouchSettings = MaterialProfile.mattePlastic.defaultSettings

    // Candidate type filters (applied cleanly in ViewModel + RetouchSession)
    public var detectBrightDust: Bool = true
    public var detectDarkDust: Bool = true
    public var detectHairs: Bool = true
    public var detectSmudges: Bool = true

    // Restoration Options & Hardware Availability
    public var maskExpansion: Int = 1
    public var restorationIntensity: Float = 1.0
    public var allowML: Bool = false
    public var isCoreMLAvailable: Bool = LaMaInpainter.isModelAvailable()
    public var isClassifierCoreMLAvailable: Bool = DustPatchClassifier.isCoreMLAvailable()
    public private(set) var isDustSegANEAvailable: Bool = DustSegANEDetector.isModelAvailable()
    public private(set) var isSAM2Available: Bool = SAM2ZoneSegmenter.isAvailable()
    public private(set) var aneTelemetry: ANETelemetrySummary = ANETelemetrySummary()

    // MARK: - Tool, Zone & Canvas State
    public var activeTool: WorkspaceTool = .panInspect
    public var viewMode: CanvasViewMode = .result
    public var splitPosition: Double = 0.5
    public var brushRadius: Float = 8.0
    public var autoBrushRadius: Float = 24.0
    public var autoBrushEdgeSensitivity: Float = 0.65
    public var autoBrushSubtractMode: Bool = false
    public var showZoneOverlay: Bool = true
    public var selectedZoneID: UUID?
    public var zoomMode: ZoomMode = .fit
    public var effectiveZoom: CGFloat = 1.0
    public var fitZoom: CGFloat = 1.0
    public var panOffset: CGSize = .zero
    public var showPixelGridAtHighZoom: Bool = true
    public var selectedCandidateID: UUID?
    public var focusRequestID: UUID?

    // MARK: - Localization Refresh Token
    public var localeRefreshToken: Int = 0

    // MARK: - Async Status & Errors
    public var isLoading: Bool = false
    public var isProcessing: Bool = false
    public var processingProgress: Double = 0.0
    public var statusMessage: String = ""
    public var lastErrorMessage: String?

    // MARK: - Batch Sheet State
    public var isBatchSheetPresented: Bool = false
    public var batchItems: [BatchUIItem] = []
    public var batchOutputFolder: URL?
    public var batchFormatOption: BatchExportFormatOption = .tiffLZW16
    public var batchIncludeUncertain: Bool = false
    public var isBatchRunning: Bool = false
    public var batchCompletedCount: Int = 0
    public var batchTotalCount: Int = 0
    public var batchFailedCount: Int = 0
    public var batchActiveWorkers: Int = 0
    public var batchSummary: BatchSummary?

    // MARK: - Internal Coordination
    private let previewCache = PreviewCache<PreviewCacheKey>()
    private let batchManager = BatchQueueManager()
    private var activeTask: Task<Void, Never>?
    private var settingsDebounceTask: Task<Void, Never>?
    private var batchTask: Task<Void, Never>?
    private var sessionGeneration: UInt64 = 0
    private var manualCandidateOverrides: [UUID: Bool] = [:]
    private var recordedManualActions: [RecordedManualAction] = []
    private var cachedNeedsRedetect: Bool = false

    public init() {
        self.statusMessage = L("status.ready")
        self.isCoreMLAvailable = LaMaInpainter.isModelAvailable()
        self.isClassifierCoreMLAvailable = DustPatchClassifier.isCoreMLAvailable()
        self.isDustSegANEAvailable = DustSegANEDetector.isModelAvailable()
        self.isSAM2Available = SAM2ZoneSegmenter.isAvailable()
        Task { [weak self] in
            await self?.refreshANETelemetry()
        }
    }

    // MARK: - Computed Properties

    public var activeItem: GalleryItem? {
        guard let activeItemID else { return nil }
        return galleryItems.first(where: { $0.id == activeItemID })
    }

    public var zoneCoverageFraction: Float {
        snapshot?.zoneCoverageFraction ?? 1.0
    }

    public var hasEnabledSubjectZone: Bool {
        zones.contains { $0.enabled && $0.kind == .subjectAuto }
    }

    public var uncertainCandidates: [DefectCandidate] {
        candidates.filter { $0.tier == .uncertain && isTypeFilterEnabled($0.type) }
    }

    public var confirmedCandidates: [DefectCandidate] {
        candidates.filter { $0.tier == .confirmed && isTypeFilterEnabled($0.type) }
    }

    public var canUndo: Bool {
        snapshot?.canUndo ?? false
    }

    public var canRedo: Bool {
        snapshot?.canRedo ?? false
    }

    public var isBusy: Bool {
        isLoading || isProcessing
    }

    public var zoomPercentageText: String {
        switch zoomMode {
        case .fit:
            let pct = Int((effectiveZoom * 100.0).rounded())
            return "\(L("zoom.fit")) (\(pct)%)"
        case .custom(let z):
            return "\(Int((z * 100.0).rounded()))%"
        }
    }

    public func setLanguageOverride(_ lang: String?) {
        LocalizationManager.shared.languageOverride = lang
        localeRefreshToken &+= 1
        if !isBusy {
            statusMessage = L("status.ready")
        }
    }

    // MARK: - File / Folder Opening & Drag-and-Drop

    public func openPanelForImages() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowedContentTypes = Self.supportedUTTypes
        if panel.runModal() == .OK {
            openURLs(panel.urls)
        }
    }

    public func openPanelForFolder() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        if panel.runModal() == .OK {
            openURLs(panel.urls)
        }
    }

    public func openURLs(_ urls: [URL], autoSelectFirst: Bool = true) {
        let expanded = Self.expandSupportedImageURLs(from: urls)
        guard !expanded.isEmpty else { return }

        var existingSet = Set(galleryItems.map { $0.url.standardizedFileURL })
        var newlyAdded: [GalleryItem] = []

        for url in expanded {
            let std = url.standardizedFileURL
            if !existingSet.contains(std) {
                existingSet.insert(std)
                let item = GalleryItem(url: std)
                galleryItems.append(item)
                newlyAdded.append(item)
            }
        }

        for item in newlyAdded {
            generateThumbnailAsync(for: item.id, url: item.url)
        }

        if let firstNew = newlyAdded.first {
            if autoSelectFirst || activeItemID == nil {
                selectGalleryItem(id: firstNew.id)
            }
        } else if activeItemID == nil, let firstExisting = galleryItems.first(where: { $0.url.standardizedFileURL == expanded[0].standardizedFileURL }) {
            selectGalleryItem(id: firstExisting.id)
        }

        syncBatchItemsWithGallery()
    }

    public func removeGalleryItem(id: UUID) {
        galleryItems.removeAll(where: { $0.id == id })
        if activeItemID == id {
            if let next = galleryItems.first {
                selectGalleryItem(id: next.id)
            } else {
                clearActiveSession()
            }
        }
        syncBatchItemsWithGallery()
    }

    public func selectGalleryItem(id: UUID) {
        guard let item = galleryItems.first(where: { $0.id == id }) else { return }
        if activeItemID == id && session != nil { return }
        activeItemID = id
        loadAndProcessItem(item)
    }

    private func clearActiveSession() {
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        sessionGeneration &+= 1
        activeItemID = nil
        session = nil
        snapshot = nil
        zones = []
        selectedZoneID = nil
        lastDetectionDiagnostics = nil
        candidates = []
        mergedMask = nil
        uncertainMask = nil
        manualBrushMask = nil
        manualEraserMask = nil
        previewResultCGImage = nil
        previewOriginalCGImage = nil
        selectedCandidateID = nil
        manualCandidateOverrides.removeAll()
        recordedManualActions.removeAll()
        statusMessage = L("status.ready")
    }

    // MARK: - Loading & Auto Pipeline

    private func loadAndProcessItem(_ item: GalleryItem) {
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        sessionGeneration &+= 1
        let gen = sessionGeneration

        isLoading = true
        isProcessing = false
        processingProgress = 0.0
        statusMessage = L("status.loading")
        lastErrorMessage = nil
        manualCandidateOverrides.removeAll()
        recordedManualActions.removeAll()
        selectedCandidateID = nil
        zoomMode = .fit
        panOffset = .zero

        let currentProfile = profile
        let currentMode = mode
        let currentSettings = settings
        let cache = previewCache

        activeTask = Task { [weak self] in
            guard let self else { return }
            do {
                let loadedSession = try await RetouchSession.load(
                    url: item.url,
                    profile: currentProfile,
                    mode: currentMode,
                    settings: currentSettings,
                    previewCache: cache
                )
                try Task.checkCancellation()
                guard self.sessionGeneration == gen else { return }

                self.session = loadedSession
                let origPreview = try await loadedSession.renderPreview(
                    maxDimension: Self.previewDimension(for: loadedSession),
                    showOriginal: true
                )
                let snap = await loadedSession.snapshot()
                let csName = await Self.colorSpaceDisplayName(loadedSession.originalBuffer.colorSpace)

                guard self.sessionGeneration == gen else { return }
                self.previewOriginalCGImage = origPreview
                self.previewResultCGImage = origPreview
                self.snapshot = snap
                self.imageColorSpaceDescription = csName
                self.updateGalleryMetadata(id: item.id, snapshot: snap, colorSpace: csName)

                self.isLoading = false
                if currentMode == .manual {
                    self.statusMessage = L("status.ready")
                    await self.refreshSessionOutputs(session: loadedSession, generation: gen)
                } else {
                    try await self.runDetectionAndRestorationPipeline(
                        on: loadedSession,
                        itemID: item.id,
                        generation: gen,
                        redetect: true
                    )
                }
            } catch is CancellationError {
                if self.sessionGeneration == gen {
                    self.isLoading = false
                    self.isProcessing = false
                    self.statusMessage = L("status.cancelled")
                }
            } catch {
                if self.sessionGeneration == gen {
                    self.isLoading = false
                    self.isProcessing = false
                    self.lastErrorMessage = error.localizedDescription
                    self.statusMessage = L("error.title")
                }
            }
        }
    }

    public func rerunAutoClean() {
        guard let session, let itemID = activeItemID else { return }
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        sessionGeneration &+= 1
        let gen = sessionGeneration
        activeTask = Task { [weak self] in
            guard let self else { return }
            do {
                try await self.runDetectionAndRestorationPipeline(
                    on: session,
                    itemID: itemID,
                    generation: gen,
                    redetect: true
                )
            } catch is CancellationError {
                if self.sessionGeneration == gen {
                    self.isProcessing = false
                    self.statusMessage = L("status.cancelled")
                }
            } catch {
                if self.sessionGeneration == gen {
                    self.isProcessing = false
                    self.lastErrorMessage = error.localizedDescription
                }
            }
        }
    }

    public func cancelCurrentOperation() {
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        isLoading = false
        isProcessing = false
        statusMessage = L("status.cancelled")
    }

    private func runDetectionAndRestorationPipeline(
        on session: RetouchSession,
        itemID: UUID,
        generation: UInt64,
        redetect: Bool
    ) async throws {
        try Task.checkCancellation()
        guard sessionGeneration == generation else { return }

        isProcessing = true
        processingProgress = 0.05
        statusMessage = redetect ? L("status.detecting") : L("status.restoring")

        await session.resetToOriginal()
        await session.updateProfile(profile, resetSettingsToDefault: false)
        await session.updateMode(mode)
        await session.updateSettings(settings)

        if redetect {
            manualCandidateOverrides.removeAll()
            _ = try await session.detect(includeProtectionMaps: false)
            try Task.checkCancellation()
            guard sessionGeneration == generation else { return }
        }

        // Apply defect-type filters & manual semi-auto overrides cleanly
        let sessionCandidates = await session.candidates
        for candidate in sessionCandidates {
            let typeEnabled = isTypeFilterEnabled(candidate.type)
            let defaultEnabled: Bool
            switch mode {
            case .automatic:
                defaultEnabled = candidate.tier == .confirmed
            case .semiAutomatic:
                defaultEnabled = manualCandidateOverrides[candidate.id] ?? (candidate.tier == .confirmed)
            case .manual:
                defaultEnabled = false
            }
            await session.setCandidateEnabled(id: candidate.id, enabled: typeEnabled && defaultEnabled)
        }

        processingProgress = 0.35
        statusMessage = L("status.restoring")

        let opts = currentRestorationOptions()
        let result = try await session.restore(options: opts) { [weak self] prog in
            Task { @MainActor [weak self] in
                guard let self, self.sessionGeneration == generation else { return }
                self.processingProgress = 0.35 + Double(prog) * 0.60
            }
        }
        try Task.checkCancellation()
        guard sessionGeneration == generation else { return }

        // Re-apply recorded manual strokes if user adjusted sliders after manual retouching
        for action in recordedManualActions {
            try Task.checkCancellation()
            try await replayManualAction(action, on: session)
        }

        lastElapsedSeconds = result.elapsedSeconds
        await refreshSessionOutputs(session: session, generation: generation)
        if let snap = self.snapshot {
            updateGalleryCounts(id: itemID, snapshot: snap)
        }

        processingProgress = 1.0
        isProcessing = false
        statusMessage = LF("status.done", snapshot?.enabledCount ?? result.appliedDefectCount)
    }

    private func replayManualAction(_ action: RecordedManualAction, on session: RetouchSession) async throws {
        let opts = currentRestorationOptions()
        switch action {
        case let .brush(points, radius):
            _ = try await session.applyBrushStroke(
                points: points,
                radius: radius,
                algorithm: effectiveManualAlgorithm(),
                options: opts
            )
        case let .eraser(points, radius):
            _ = try await session.applyEraserStroke(
                points: points,
                radius: radius,
                restoreOriginalPixels: true
            )
        case let .spotHeal(center, searchRadius):
            _ = try await session.applySpotHeal(
                at: center,
                searchRadius: searchRadius,
                algorithm: effectiveManualAlgorithm(),
                options: opts
            )
        case let .hairTrace(guidePoints, brushWidth):
            _ = try await session.applyHairTrace(
                guidePoints: guidePoints,
                brushWidth: brushWidth,
                snapRadius: 6.0,
                algorithm: .directional,
                options: opts
            )
        }
    }

    private func refreshSessionOutputs(session: RetouchSession, generation: UInt64) async {
        do {
            let maxDim = await Self.previewDimension(for: session)
            let resPreview = try await session.renderPreview(maxDimension: maxDim, showOriginal: false)
            let snap = await session.snapshot()
            let currentZones = await session.zones
            let allCandidates = await session.candidates
            let maskExp = maskExpansion
            let merged = await session.currentMergedMask(includeUncertain: false, maskExpansion: maskExp)
            let bMask = await session.manualBrushMask
            let eMask = await session.manualEraserMask
            let detResult = await session.lastDetectionResult
            let uMask = detResult?.uncertainMask
            let diag = detResult?.diagnostics

            guard sessionGeneration == generation else { return }
            self.previewResultCGImage = resPreview
            self.snapshot = snap
            self.zones = currentZones
            self.candidates = allCandidates
            self.mergedMask = merged
            self.manualBrushMask = bMask
            self.manualEraserMask = eMask
            self.uncertainMask = uMask
            self.lastDetectionDiagnostics = diag
            if let diag {
                self.aneTelemetry.lastEffectiveBackend = diag.effectiveBackend
                self.aneTelemetry.lastANEModelStatus = diag.aneModelStatus
                self.aneTelemetry.lastDenseANEElapsedMs = diag.stageTimingsMs["aneSegmentation"] ?? diag.stageTimingsMs["aneInference"]
            }
        } catch {
            if sessionGeneration == generation {
                lastErrorMessage = error.localizedDescription
            }
        }
    }

    // MARK: - Live Parameter Updates

    public func selectMode(_ newMode: ProcessingMode) {
        guard mode != newMode else { return }
        mode = newMode
        if newMode == .semiAutomatic && viewMode == .result && !uncertainCandidates.isEmpty {
            viewMode = .maskOverlay
        }
        scheduleSettingsReapply(redetect: false, immediate: true)
    }

    public func selectProfile(_ newProfile: MaterialProfile) {
        guard profile != newProfile else { return }
        profile = newProfile
        if newProfile != .custom {
            let preservedBackend = settings.detectorBackend
            let preservedZoneMasking = settings.useZoneMasking
            var next = newProfile.defaultSettings
            next.detectorBackend = preservedBackend
            next.useZoneMasking = preservedZoneMasking
            settings = next
            detectBrightDust = next.dustLightDetection
            detectDarkDust = next.dustDarkDetection
        }
        scheduleSettingsReapply(redetect: true, immediate: true)
    }

    public func updateSettings(_ mutate: (inout RetouchSettings) -> Void, redetect: Bool) {
        var copy = settings
        mutate(&copy)
        if copy != settings {
            settings = copy
            detectBrightDust = copy.dustLightDetection
            detectDarkDust = copy.dustDarkDetection
            scheduleSettingsReapply(redetect: redetect, immediate: false)
        }
    }

    public func setDefectTypeFilter(
        brightDust: Bool? = nil,
        darkDust: Bool? = nil,
        hairs: Bool? = nil,
        smudges: Bool? = nil
    ) {
        var needsRedetect = false
        if let brightDust {
            detectBrightDust = brightDust
            if settings.dustLightDetection != brightDust {
                settings.dustLightDetection = brightDust
                needsRedetect = true
            }
        }
        if let darkDust {
            detectDarkDust = darkDust
            if settings.dustDarkDetection != darkDust {
                settings.dustDarkDetection = darkDust
                needsRedetect = true
            }
        }
        if let hairs { detectHairs = hairs }
        if let smudges { detectSmudges = smudges }
        scheduleSettingsReapply(redetect: needsRedetect, immediate: true)
    }

    public func setDetectorBackend(_ backend: DetectorBackend, immediate: Bool = true) {
        guard settings.detectorBackend != backend else { return }
        settings.detectorBackend = backend
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setUseZoneMasking(_ enabled: Bool, immediate: Bool = true) {
        guard settings.useZoneMasking != enabled else { return }
        settings.useZoneMasking = enabled
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setDustLightDetection(_ enabled: Bool, immediate: Bool = true) {
        detectBrightDust = enabled
        guard settings.dustLightDetection != enabled else { return }
        settings.dustLightDetection = enabled
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setDustDarkDetection(_ enabled: Bool, immediate: Bool = true) {
        detectDarkDust = enabled
        guard settings.dustDarkDetection != enabled else { return }
        settings.dustDarkDetection = enabled
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setTextProtectionStrength(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 0.0), 1.0)
        guard abs(settings.textProtectionStrength - clamped) > 0.001 else { return }
        settings.textProtectionStrength = clamped
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setInpaintRadius(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 1.0), 16.0)
        guard abs(settings.inpaintRadius - clamped) > 0.01 else { return }
        settings.inpaintRadius = clamped
        scheduleSettingsReapply(redetect: false, immediate: immediate)
    }

    public func setMaskExpansion(_ value: Int) {
        let clamped = max(0, min(6, value))
        guard maskExpansion != clamped else { return }
        maskExpansion = clamped
        scheduleSettingsReapply(redetect: false, immediate: false)
    }

    public func setRestorationIntensity(_ value: Float) {
        let clamped = max(0.0, min(1.0, value))
        guard abs(restorationIntensity - clamped) > 0.001 else { return }
        restorationIntensity = clamped
        scheduleSettingsReapply(redetect: false, immediate: false)
    }

    public func setAllowML(_ value: Bool) {
        guard allowML != value else { return }
        allowML = value
        scheduleSettingsReapply(redetect: false, immediate: true)
    }

    public func setUseANECascade(_ value: Bool, immediate: Bool = true) {
        guard settings.useANECascade != value else { return }
        settings.useANECascade = value
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setHaloRefinementStrength(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 0.0), 1.0)
        guard abs(settings.haloRefinementStrength - clamped) > 0.001 else { return }
        settings.haloRefinementStrength = clamped
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setLinearLightRestoration(_ value: Bool, immediate: Bool = true) {
        guard settings.linearLightRestoration != value else { return }
        settings.linearLightRestoration = value
        scheduleSettingsReapply(redetect: false, immediate: immediate)
    }

    private func scheduleSettingsReapply(redetect: Bool, immediate: Bool) {
        cachedNeedsRedetect = cachedNeedsRedetect || redetect
        settingsDebounceTask?.cancel()
        guard let session, let itemID = activeItemID else { return }

        if immediate {
            let needsDetect = cachedNeedsRedetect
            cachedNeedsRedetect = false
            activeTask?.cancel()
            sessionGeneration &+= 1
            let gen = sessionGeneration
            isProcessing = true
            statusMessage = needsDetect ? L("status.detecting") : L("status.restoring")

            activeTask = Task { [weak self] in
                guard let self else { return }
                do {
                    try await self.runDetectionAndRestorationPipeline(
                        on: session,
                        itemID: itemID,
                        generation: gen,
                        redetect: needsDetect
                    )
                } catch is CancellationError {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                    }
                } catch {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                        self.lastErrorMessage = error.localizedDescription
                    }
                }
            }
            return
        }

        isProcessing = true
        settingsDebounceTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 140_000_000)
            guard let self, !Task.isCancelled else { return }
            let needsDetect = self.cachedNeedsRedetect
            self.cachedNeedsRedetect = false
            self.activeTask?.cancel()
            self.sessionGeneration &+= 1
            let gen = self.sessionGeneration

            self.activeTask = Task { [weak self] in
                guard let self else { return }
                do {
                    try await self.runDetectionAndRestorationPipeline(
                        on: session,
                        itemID: itemID,
                        generation: gen,
                        redetect: needsDetect
                    )
                } catch is CancellationError {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                    }
                } catch {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                        self.lastErrorMessage = error.localizedDescription
                    }
                }
            }
        }
    }

    // MARK: - Semi-Auto Candidate Triage

    public func toggleCandidate(id: UUID) {
        guard let cand = candidates.first(where: { $0.id == id }) else { return }
        setCandidateApproved(id: id, approved: !cand.isEnabled)
    }

    public func approveCandidate(id: UUID) {
        setCandidateApproved(id: id, approved: true)
    }

    public func rejectCandidate(id: UUID) {
        setCandidateApproved(id: id, approved: false)
    }

    public func setCandidateApproved(id: UUID, approved: Bool) {
        manualCandidateOverrides[id] = approved
        selectedCandidateID = id
        scheduleSettingsReapply(redetect: false, immediate: true)
    }

    public func approveAllUncertain() {
        for cand in uncertainCandidates {
            manualCandidateOverrides[cand.id] = true
        }
        scheduleSettingsReapply(redetect: false, immediate: true)
    }

    public func rejectAllUncertain() {
        for cand in uncertainCandidates {
            manualCandidateOverrides[cand.id] = false
        }
        scheduleSettingsReapply(redetect: false, immediate: true)
    }

    public func selectAdjacentUncertain(step: Int) {
        let list = uncertainCandidates
        guard !list.isEmpty else { return }
        if let current = selectedCandidateID,
           let idx = list.firstIndex(where: { $0.id == current }) {
            let nextIdx = (idx + step + list.count) % list.count
            selectedCandidateID = list[nextIdx].id
        } else {
            selectedCandidateID = list[0].id
        }
        focusRequestID = selectedCandidateID
    }

    // MARK: - Capture One-Style Auto-Zone & Segmentation Actions

    public func selectSubjectAuto() {
        guard session != nil, !isBusy else { return }
        Task { [weak self] in
            _ = await self?.performSelectSubjectAuto()
        }
    }

    @discardableResult
    public func performSelectSubjectAuto() async -> RetouchZone? {
        guard let session else { return nil }
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.isolating_subject")
        defer { isProcessing = false }
        do {
            let zone = try await session.selectSubjectAuto()
            guard sessionGeneration == gen else { return nil }
            showZoneOverlay = true
            if let zone {
                selectedZoneID = zone.id
                statusMessage = LF("status.subject_selected", Int((zone.activePixelCount(imageSize: PixelSize(width: await session.workingBuffer.width, height: await session.workingBuffer.height)) * 100) / max(1, (await session.workingBuffer.width) * (await session.workingBuffer.height))))
            } else {
                statusMessage = L("status.subject_not_found")
            }
            await refreshSessionOutputs(session: session, generation: gen)
            return zone
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
                statusMessage = L("error.title")
            }
            return nil
        }
    }

    public func autoDetectMaterialZones() {
        guard session != nil, !isBusy else { return }
        Task { [weak self] in
            _ = await self?.performAutoDetectMaterialZones()
        }
    }

    @discardableResult
    public func performAutoDetectMaterialZones() async -> [RetouchZone] {
        guard let session else { return [] }
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.detecting_zones")
        defer { isProcessing = false }
        do {
            let detected = try await session.autoDetectMaterialZones()
            guard sessionGeneration == gen else { return [] }
            showZoneOverlay = true
            if let first = detected.first {
                selectedZoneID = first.id
            }
            await refreshSessionOutputs(session: session, generation: gen)
            statusMessage = LF("status.zones_detected", detected.count)
            return detected
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
                statusMessage = L("error.title")
            }
            return []
        }
    }

    public func applyAutoBrushStroke(points: [MaskPoint], kind: ZoneKind = .autoBrush, isSubtract: Bool = false) {
        guard session != nil, !points.isEmpty else { return }
        let effectiveMode: AutoBrushMode = (isSubtract || autoBrushSubtractMode) ? .subtract : .add
        Task { [weak self] in
            _ = await self?.performApplyAutoBrushStroke(points: points, kind: kind, mode: effectiveMode)
        }
    }

    @discardableResult
    public func performApplyAutoBrushStroke(
        points: [MaskPoint],
        brushRadius: Float? = nil,
        kind: ZoneKind = .autoBrush,
        targetZoneID: UUID? = nil,
        mode: AutoBrushMode = .add,
        edgeSensitivity: Float? = nil
    ) async -> RetouchZone? {
        guard let session, !points.isEmpty else { return nil }
        let gen = sessionGeneration
        let resolvedTargetID: UUID? = targetZoneID ?? {
            if let selID = selectedZoneID,
               let selZone = zones.first(where: { $0.id == selID }) {
                if kind == .protect && selZone.kind == .protect {
                    return selID
                }
                if kind != .protect && (selZone.kind == .autoBrush || selZone.kind == .subjectAuto || selZone.kind == .manualZone) {
                    return selID
                }
            }
            if kind == .protect {
                return zones.first(where: { $0.kind == .protect && $0.name == "Protect Brush" })?.id
            }
            return zones.first(where: { $0.kind == .autoBrush })?.id
        }()

        do {
            let zone = try await session.applyAutoBrushStroke(
                points: points,
                brushRadius: brushRadius ?? autoBrushRadius,
                kind: kind,
                targetZoneID: resolvedTargetID,
                mode: mode,
                edgeSensitivity: edgeSensitivity ?? autoBrushEdgeSensitivity
            )
            guard sessionGeneration == gen else { return nil }
            showZoneOverlay = true
            if let zone {
                selectedZoneID = zone.id
            }
            await refreshSessionOutputs(session: session, generation: gen)
            return zone
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
            }
            return nil
        }
    }

    public func segmentAtPointSAM2(at point: MaskPoint, isForeground: Bool = true) {
        guard session != nil else { return }
        Task { [weak self] in
            _ = await self?.performSegmentAtPointSAM2(at: point, isForeground: isForeground)
        }
    }

    @discardableResult
    public func performSegmentAtPointSAM2(at point: MaskPoint, isForeground: Bool = true) async -> RetouchZone? {
        guard let session else { return nil }
        guard SAM2ZoneSegmenter.isAvailable() else {
            isSAM2Available = false
            statusMessage = L("status.sam2_not_installed")
            return nil
        }
        isSAM2Available = true
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.sam2_segmenting")
        defer { isProcessing = false }
        do {
            let zone = try await session.segmentAtPointSAM2(at: point, isForeground: isForeground)
            guard sessionGeneration == gen else { return nil }
            showZoneOverlay = true
            if let zone {
                selectedZoneID = zone.id
                statusMessage = L("status.sam2_done")
            }
            await refreshSessionOutputs(session: session, generation: gen)
            return zone
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
                statusMessage = L("error.title")
            }
            return nil
        }
    }

    public func setZoneEnabled(id: UUID, enabled: Bool) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            await session.setZoneEnabled(id: id, enabled: enabled)
            await self?.refreshSessionOutputs(session: session, generation: gen)
        }
    }

    public func setZoneInverted(id: UUID, inverted: Bool) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            await session.setZoneInverted(id: id, inverted: inverted)
            await self?.refreshSessionOutputs(session: session, generation: gen)
        }
    }

    public func updateZoneMaterial(id: UUID, material: MaterialProfile?) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            await session.updateZoneMaterial(id: id, material: material)
            await self?.refreshSessionOutputs(session: session, generation: gen)
        }
    }

    public func deleteZone(id: UUID) {
        guard let session else { return }
        let gen = sessionGeneration
        if selectedZoneID == id { selectedZoneID = nil }
        Task { [weak self] in
            await session.deleteZone(id: id)
            await self?.refreshSessionOutputs(session: session, generation: gen)
        }
    }

    public func clearZones() {
        guard let session else { return }
        let gen = sessionGeneration
        selectedZoneID = nil
        Task { [weak self] in
            await session.clearZones()
            await self?.refreshSessionOutputs(session: session, generation: gen)
        }
    }

    public func refreshANETelemetry() async {
        aneTelemetry.isInspecting = true
        isDustSegANEAvailable = DustSegANEDetector.isModelAvailable()
        isSAM2Available = SAM2ZoneSegmenter.isAvailable()
        isClassifierCoreMLAvailable = DustPatchClassifier.isCoreMLAvailable()
        isCoreMLAvailable = LaMaInpainter.isModelAvailable()

        let dustSegURL = DustSegANEDetector.resolveModelURL()
        let sam2URL = SAM2ZoneSegmenter.resolveModelDirectory()?
            .appendingPathComponent(SAM2ZoneSegmenter.encoderFilename, isDirectory: true)
        let clsURL = DustPatchClassifier.resolveModelURL()

        let results = await Task.detached(priority: .utility) { () -> (ANEDiagnosticsReport?, ANEDiagnosticsReport?, ANEDiagnosticsReport?, String?) in
            func inspectCompiled(_ url: URL?) async throws -> ANEDiagnosticsReport? {
                guard let url else { return nil }
                let compiled: URL
                if url.pathExtension == "mlpackage" || url.pathExtension == "mlmodel" {
                    compiled = try await MLModel.compileModel(at: url)
                } else {
                    compiled = url
                }
                return try await ANEDiagnostics.inspect(modelURL: compiled, computeUnits: .all)
            }

            var err: String?
            var rDust: ANEDiagnosticsReport?
            var rSam: ANEDiagnosticsReport?
            var rCls: ANEDiagnosticsReport?
            do {
                rDust = try await inspectCompiled(dustSegURL)
            } catch {
                err = error.localizedDescription
            }
            rSam = try? await inspectCompiled(sam2URL)
            rCls = try? await inspectCompiled(clsURL)
            return (rDust, rSam, rCls, err)
        }.value

        aneTelemetry.dustSegReport = results.0
        aneTelemetry.sam2EncoderReport = results.1
        aneTelemetry.classifierReport = results.2
        aneTelemetry.lastError = results.3
        aneTelemetry.isInspecting = false
    }

    // MARK: - Manual Interactive Tools

    public func applyBrushStroke(points: [MaskPoint]) {
        guard let session, !points.isEmpty else { return }
        let radius = brushRadius
        let action = RecordedManualAction.brush(points: points, radius: radius)
        recordedManualActions.append(action)

        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        let algo = effectiveManualAlgorithm()
        Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await session.applyBrushStroke(
                    points: points,
                    radius: radius,
                    algorithm: algo,
                    options: opts
                )
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    public func applyEraserStroke(points: [MaskPoint]) {
        guard let session, !points.isEmpty else { return }
        let radius = brushRadius
        recordedManualActions.append(.eraser(points: points, radius: radius))

        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await session.applyEraserStroke(
                    points: points,
                    radius: radius,
                    restoreOriginalPixels: true
                )
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    public func applySpotHeal(at point: MaskPoint) {
        guard let session else { return }
        let searchRadius = max(12.0, brushRadius * 2.5)
        recordedManualActions.append(.spotHeal(center: point, searchRadius: searchRadius))

        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        let algo = effectiveManualAlgorithm()
        Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await session.applySpotHeal(
                    at: point,
                    searchRadius: searchRadius,
                    algorithm: algo,
                    options: opts
                )
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    public func applyHairTrace(guidePoints: [MaskPoint]) {
        guard let session, !guidePoints.isEmpty else { return }
        let width = max(1.5, min(6.0, brushRadius * 0.35))
        recordedManualActions.append(.hairTrace(guidePoints: guidePoints, brushWidth: width))

        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        Task { [weak self] in
            guard let self else { return }
            do {
                _ = try await session.applyHairTrace(
                    guidePoints: guidePoints,
                    brushWidth: width,
                    snapRadius: 6.0,
                    algorithm: .directional,
                    options: opts
                )
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    // MARK: - Undo / Redo / Reset

    public func undo() {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            let ok = await session.undo()
            if ok {
                await self.refreshSessionOutputs(session: session, generation: gen)
            }
        }
    }

    public func redo() {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            let ok = await session.redo()
            if ok {
                await self.refreshSessionOutputs(session: session, generation: gen)
            }
        }
    }

    public func resetToOriginal() {
        guard let session else { return }
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        recordedManualActions.removeAll()
        manualCandidateOverrides.removeAll()
        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            await session.resetToOriginal()
            await self.refreshSessionOutputs(session: session, generation: gen)
            self.statusMessage = L("status.ready")
        }
    }

    // MARK: - View & Zoom Actions

    public func setZoomToFit() {
        zoomMode = .fit
        panOffset = .zero
    }

    public func setZoom(_ scale: CGFloat) {
        let clamped = max(0.05, min(8.0, scale))
        zoomMode = .custom(clamped)
    }

    public func adjustBrushRadius(delta: Float) {
        if activeTool == .autoMaskBrush || activeTool == .protectBrush {
            autoBrushRadius = max(4.0, min(128.0, autoBrushRadius + delta * 2.0))
        } else {
            brushRadius = max(1.0, min(64.0, brushRadius + delta))
        }
    }

    public func toggleBeforeAfter() {
        switch viewMode {
        case .splitBeforeAfter:
            viewMode = .result
        default:
            viewMode = .splitBeforeAfter
        }
    }

    public func toggleMaskOverlay() {
        switch viewMode {
        case .maskOverlay:
            viewMode = .result
        default:
            viewMode = .maskOverlay
        }
    }

    // MARK: - Single Export

    public func exportPanel() {
        guard let session, let item = activeItem else { return }
        let panel = NSSavePanel()
        let baseName = item.url.deletingPathExtension().lastPathComponent + "_cleaned"
        panel.nameFieldStringValue = baseName + "." + batchFormatOption.imageFormat.fileExtension
        panel.allowedContentTypes = [batchFormatOption.imageFormat.utType]
        panel.canCreateDirectories = true

        if panel.runModal() == .OK, let destURL = panel.url {
            let fmt = batchFormatOption.imageFormat
            let depth = batchFormatOption.bitDepth
            isProcessing = true
            statusMessage = L("status.exporting")
            Task { [weak self] in
                guard let self else { return }
                do {
                    try await session.export(to: destURL, format: fmt, bitDepth: depth)
                    self.isProcessing = false
                    self.statusMessage = L("status.ready")
                } catch {
                    self.isProcessing = false
                    self.lastErrorMessage = error.localizedDescription
                }
            }
        }
    }

    // MARK: - Batch Queue Sheet

    public func presentBatchSheet() {
        syncBatchItemsWithGallery()
        if batchOutputFolder == nil {
            if let firstURL = galleryItems.first?.url {
                batchOutputFolder = firstURL.deletingLastPathComponent().appendingPathComponent("DustGone_Output", isDirectory: true)
            } else if let pics = FileManager.default.urls(for: .picturesDirectory, in: .userDomainMask).first {
                batchOutputFolder = pics.appendingPathComponent("DustGone_Output", isDirectory: true)
            }
        }
        isBatchSheetPresented = true
    }

    public func chooseBatchOutputFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            batchOutputFolder = url
        }
    }

    public func syncBatchItemsWithGallery() {
        let existingByGalleryID = Dictionary(uniqueKeysWithValues: batchItems.map { ($0.galleryItemID, $0) })
        batchItems = galleryItems.map { item in
            if let prev = existingByGalleryID[item.id] {
                return prev
            }
            return BatchUIItem(
                galleryItemID: item.id,
                inputURL: item.url,
                isIncluded: item.isSelectedForBatch
            )
        }
    }

    public func startBatch(selectedOnly: Bool) {
        guard !isBatchRunning else { return }
        syncBatchItemsWithGallery()

        let chosenItems = selectedOnly ? batchItems.filter { $0.isIncluded } : batchItems
        guard !chosenItems.isEmpty else { return }

        let outputDir = batchOutputFolder ?? chosenItems[0].inputURL.deletingLastPathComponent().appendingPathComponent("DustGone_Output", isDirectory: true)
        batchOutputFolder = outputDir

        let formatOpt = batchFormatOption
        let specs: [BatchItemSpec] = chosenItems.map { item in
            let base = item.inputURL.deletingPathExtension().lastPathComponent
            var outURL = outputDir.appendingPathComponent("\(base)_cleaned.\(formatOpt.imageFormat.fileExtension)")
            if outURL.standardizedFileURL == item.inputURL.standardizedFileURL {
                outURL = outputDir.appendingPathComponent("\(base)_dustgone.\(formatOpt.imageFormat.fileExtension)")
            }
            return BatchItemSpec(
                id: item.id,
                inputURL: item.inputURL,
                outputURL: outURL,
                format: formatOpt.imageFormat,
                bitDepth: formatOpt.bitDepth
            )
        }

        isBatchRunning = true
        batchCompletedCount = 0
        batchTotalCount = specs.count
        batchFailedCount = 0
        batchActiveWorkers = 0
        batchSummary = nil

        let currentProfile = profile
        let currentMode = mode
        let currentSettings = settings
        let currentOptions = currentRestorationOptions()
        let includeUncertain = batchIncludeUncertain
        let manager = batchManager

        batchTask = Task { [weak self] in
            guard let self else { return }
            let summary = await manager.processBatch(
                items: specs,
                profile: currentProfile,
                mode: currentMode,
                settings: currentSettings,
                restorationOptions: currentOptions,
                requestedMaxConcurrency: nil,
                includeUncertainInBatch: includeUncertain,
                onStatus: { [weak self] itemID, status, result in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        if let idx = self.batchItems.firstIndex(where: { $0.id == itemID }) {
                            self.batchItems[idx].status = status
                            if let result {
                                self.batchItems[idx].detectedCount = result.detectedCount
                                self.batchItems[idx].appliedCount = result.appliedCount
                                self.batchItems[idx].elapsedSeconds = result.elapsedSeconds
                                self.batchItems[idx].errorMessage = result.errorMessage
                            }
                        }
                    }
                },
                onProgress: { [weak self] progress in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.batchCompletedCount = progress.completedCount
                        self.batchTotalCount = progress.totalCount
                        self.batchFailedCount = progress.failedCount
                        self.batchActiveWorkers = progress.activeWorkers
                    }
                }
            )
            self.batchSummary = summary
            self.isBatchRunning = false
        }
    }

    public func cancelBatch() {
        batchManager.requestCancellation()
        batchTask?.cancel()
    }

    // MARK: - High-Res Viewport Tile Helper (for >=100% / 800% zoom on huge 12-60MP images)

    public func makeViewportTileCGImage(rect: PixelRect, showOriginal: Bool) async -> CGImage? {
        guard let session else { return nil }
        return await Task.detached(priority: .userInitiated) {
            let buffer = showOriginal ? await session.originalBuffer : await session.workingBuffer
            let clamped = rect.clamped(toWidth: buffer.width, height: buffer.height)
            guard !clamped.isEmpty else { return nil }
            let rgb16 = buffer.sliceRGB16(rect: clamped)
            let count = clamped.width * clamped.height
            var rgba8 = [UInt8](repeating: 255, count: count * 4)
            let inv257 = 1.0 / 257.0
            for i in 0..<count {
                let s = i * 3
                let d = i * 4
                rgba8[d] = UInt8(min(255.0, max(0.0, (Double(rgb16[s]) * inv257).rounded())))
                rgba8[d + 1] = UInt8(min(255.0, max(0.0, (Double(rgb16[s + 1]) * inv257).rounded())))
                rgba8[d + 2] = UInt8(min(255.0, max(0.0, (Double(rgb16[s + 2]) * inv257).rounded())))
                rgba8[d + 3] = 255
            }
            let data = Data(rgba8)
            guard let provider = CGDataProvider(data: data as CFData) else { return nil }
            return CGImage(
                width: clamped.width,
                height: clamped.height,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: clamped.width * 4,
                space: buffer.colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            )
        }.value
    }

    // MARK: - Helpers

    public func isTypeFilterEnabled(_ type: DefectType) -> Bool {
        switch type {
        case .brightDust: return detectBrightDust
        case .darkDust: return detectDarkDust
        case .hairOrLint: return detectHairs
        case .smudge: return detectSmudges
        }
    }

    public func currentRestorationOptions() -> RestorationOptions {
        RestorationOptions(
            allowML: allowML,
            algorithmOverride: settings.preferredAlgorithm == .adaptive ? nil : settings.preferredAlgorithm,
            restorationIntensity: restorationIntensity,
            featherRadiusOverride: settings.featherRadius,
            roiPaddingOverride: settings.roiPadding,
            maskExpansion: maskExpansion
        )
    }

    private func effectiveManualAlgorithm() -> RestorationAlgorithm? {
        settings.preferredAlgorithm == .adaptive ? nil : settings.preferredAlgorithm
    }

    private static func previewDimension(for session: RetouchSession) async -> Int {
        let w = await session.originalBuffer.width
        let h = await session.originalBuffer.height
        let maxSide = max(w, h)
        // Up to 3200px fits cleanly within PreviewCache (128 MB) while providing sharp Retina previews
        return min(3200, max(64, maxSide))
    }

    private static func colorSpaceDisplayName(_ cs: CGColorSpace) -> String {
        if let name = cs.name as String? {
            if name.contains("DisplayP3") { return "Display P3" }
            if name.contains("AdobeRGB") { return "Adobe RGB (1998)" }
            if name.contains("ROMMRGB") { return "ProPhoto RGB" }
            if name.contains("sRGB") { return "sRGB" }
            return name.replacingOccurrences(of: "kCGColorSpace", with: "")
        }
        return "ICC RGB"
    }

    private func updateGalleryMetadata(id: UUID, snapshot: SessionSnapshot, colorSpace: String) {
        guard let idx = galleryItems.firstIndex(where: { $0.id == id }) else { return }
        galleryItems[idx].width = snapshot.width
        galleryItems[idx].height = snapshot.height
        galleryItems[idx].bitDepth = snapshot.sourceBitDepth
        galleryItems[idx].colorSpaceName = colorSpace
    }

    private func updateGalleryCounts(id: UUID, snapshot: SessionSnapshot) {
        guard let idx = galleryItems.firstIndex(where: { $0.id == id }) else { return }
        galleryItems[idx].detectedCount = snapshot.candidateCount
        galleryItems[idx].appliedCount = snapshot.enabledCount
    }

    private func generateThumbnailAsync(for itemID: UUID, url: URL) {
        Task.detached(priority: .utility) { [weak self] in
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: 220,
                kCGImageSourceShouldCacheImmediately: true
            ]
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
                  let thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else {
                return
            }
            await MainActor.run { [weak self] in
                guard let self, let idx = self.galleryItems.firstIndex(where: { $0.id == itemID }) else { return }
                self.galleryItems[idx].thumbnail = thumb
            }
        }
    }

    public static func expandSupportedImageURLs(from inputURLs: [URL]) -> [URL] {
        let fm = FileManager.default
        var collected: [URL] = []

        for url in inputURLs {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir) else { continue }
            if isDir.boolValue {
                if let enumerator = fm.enumerator(
                    at: url,
                    includingPropertiesForKeys: [.isRegularFileKey, .isHiddenKey],
                    options: [.skipsHiddenFiles, .skipsPackageDescendants]
                ) {
                    var dirFiles: [URL] = []
                    for case let fileURL as URL in enumerator {
                        if supportedExtensions.contains(fileURL.pathExtension.lowercased()) {
                            dirFiles.append(fileURL)
                        }
                    }
                    dirFiles.sort { $0.path.localizedStandardCompare($1.path) == .orderedAscending }
                    collected.append(contentsOf: dirFiles)
                }
            } else if supportedExtensions.contains(url.pathExtension.lowercased()) {
                collected.append(url)
            }
        }
        return collected
    }
}
