import AppKit
import CoreGraphics
import CoreML
import CryptoKit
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
    case sampleDust
    case maskBrush
    case maskEraser
    case spotHeal
    case smudgeSpot
    case hairTrace

    public var id: String { rawValue }

    public var systemImage: String {
        switch self {
        case .panInspect: return "hand.raised"
        case .autoMaskBrush: return "lasso"
        case .protectBrush: return "shield.lefthalf.filled"
        case .sam2Click: return "scope"
        case .sampleDust: return "eyedropper.halffull"
        case .maskBrush: return "paintbrush.pointed"
        case .maskEraser: return "eraser"
        case .spotHeal: return "wand.and.stars"
        case .smudgeSpot: return "drop.halffull"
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
        case .sampleDust: return L("tool.sample_dust")
        case .maskBrush: return L("tool.brush")
        case .maskEraser: return L("tool.eraser")
        case .spotHeal: return L("tool.spot_heal")
        case .smudgeSpot: return L("tool.smudge_spot")
        case .hairTrace: return L("tool.hair_trace")
        }
    }

    public var shortcutHint: String {
        switch self {
        case .panInspect: return "V"
        case .autoMaskBrush: return "A"
        case .protectBrush: return "P"
        case .sam2Click: return "S"
        case .sampleDust: return "K"
        case .maskBrush: return "B"
        case .maskEraser: return "E"
        case .spotHeal: return "J"
        case .smudgeSpot: return "O"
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
    case original
    case result
    case splitBeforeAfter
    case maskOverlay

    public var id: String { rawValue }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .original: return L("view.original")
        case .result: return L("view.result")
        case .splitBeforeAfter: return L("view.split")
        case .maskOverlay: return L("view.mask")
        }
    }
}

public enum GalleryFilter: String, CaseIterable, Identifiable, Sendable {
    case all
    case selected
    case edited

    public var id: String { rawValue }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .all: return L("sidebar.filter.all")
        case .selected: return L("sidebar.filter.selected")
        case .edited: return L("sidebar.filter.edited")
        }
    }
}

public enum ExportQueueScope: String, CaseIterable, Identifiable, Sendable {
    case selected
    case edited
    case all

    public var id: String { rawValue }
}

public enum CopyApplyScope: String, CaseIterable, Identifiable, Sendable {
    case settings
    case zones
    case both

    public var id: String { rawValue }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .settings: return L("copy_apply.scope.settings")
        case .zones: return L("copy_apply.scope.zones")
        case .both: return L("copy_apply.scope.both")
        }
    }
}

public enum CopyApplyTarget: String, CaseIterable, Identifiable, Sendable {
    case selected
    case all

    public var id: String { rawValue }

    @MainActor
    public var localizedTitle: String {
        switch self {
        case .selected: return L("copy_apply.target.selected")
        case .all: return L("copy_apply.target.all")
        }
    }
}

public struct CopiedEditClipboard: Codable, Equatable, Sendable {
    public var profile: MaterialProfile
    public var mode: ProcessingMode
    public var settings: RetouchSettings
    public var zones: [RetouchZone]
    public var maskExpansion: Int
    public var restorationIntensity: Float
    public var allowML: Bool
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

public enum GalleryPreparationStatus: String, Equatable, Sendable {
    case unprepared
    case queued
    case preparing
    case prepared
    case failed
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
    public var hasEdits: Bool
    public var exportStatus: BatchItemStatus?
    public var preparationStatus: GalleryPreparationStatus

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
        isSelectedForBatch: Bool = true,
        hasEdits: Bool = false,
        exportStatus: BatchItemStatus? = nil,
        preparationStatus: GalleryPreparationStatus = .unprepared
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
        self.hasEdits = hasEdits
        self.exportStatus = exportStatus
        self.preparationStatus = preparationStatus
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
        lhs.hasEdits == rhs.hasEdits &&
        lhs.exportStatus == rhs.exportStatus &&
        lhs.preparationStatus == rhs.preparationStatus &&
        (lhs.thumbnail != nil) == (rhs.thumbnail != nil)
    }
}

public struct BatchUIItem: Identifiable, Sendable {
    public let id: UUID
    public let galleryItemID: UUID
    public let inputURL: URL
    public let fileName: String
    public var outputURL: URL?
    public var isIncluded: Bool
    public var status: BatchItemStatus
    public var detectedCount: Int
    public var appliedCount: Int
    public var elapsedSeconds: Double
    public var errorMessage: String?
    public var skipped: Bool

    public init(
        id: UUID = UUID(),
        galleryItemID: UUID,
        inputURL: URL,
        outputURL: URL? = nil,
        isIncluded: Bool = true,
        status: BatchItemStatus = .pending,
        detectedCount: Int = 0,
        appliedCount: Int = 0,
        elapsedSeconds: Double = 0,
        errorMessage: String? = nil,
        skipped: Bool = false
    ) {
        self.id = id
        self.galleryItemID = galleryItemID
        self.inputURL = inputURL
        self.fileName = inputURL.lastPathComponent
        self.outputURL = outputURL
        self.isIncluded = isIncluded
        self.status = status
        self.detectedCount = detectedCount
        self.appliedCount = appliedCount
        self.elapsedSeconds = elapsedSeconds
        self.errorMessage = errorMessage
        self.skipped = skipped
    }
}

public enum RecordedManualAction: Sendable {
    case brush(points: [MaskPoint], radius: Float)
    case eraser(points: [MaskPoint], radius: Float)
    case spotHeal(center: MaskPoint, searchRadius: Float)
    case smudgeSpot(center: MaskPoint, radius: Float)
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
    public var selectedGalleryIDs: Set<UUID> = []
    public var galleryFilter: GalleryFilter = .all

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
    public private(set) var previewSpotCheckResultCGImage: CGImage?
    public private(set) var previewSpotCheckOriginalCGImage: CGImage?
    public private(set) var lastElapsedSeconds: Double = 0.0
    public private(set) var lastDetectionDiagnostics: DetectionDiagnostics?
    public private(set) var imageColorSpaceDescription: String = ""

    // MARK: - Processing Configuration
    public var mode: ProcessingMode = .automatic
    public var profile: MaterialProfile = .autoMaterial
    public var settings: RetouchSettings = MaterialProfile.autoMaterial.defaultSettings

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

    // MARK: - Tool, Zone, Inspector & Canvas State
    public var isInspectorPresented: Bool = true
    public var activeTool: WorkspaceTool = .panInspect
    public var viewMode: CanvasViewMode = .result
    public var isSpotCheckEnabled: Bool = false
    public var isHoldingBeforePreview: Bool = false
    public var splitPosition: Double = 0.5
    public var brushRadius: Float = 8.0
    public var autoBrushRadius: Float = 24.0
    public var autoBrushEdgeSensitivity: Float = 0.65
    public var autoBrushSubtractMode: Bool = false
    public var showZoneOverlay: Bool = false
    public var selectedZoneID: UUID?
    public var zoomMode: ZoomMode = .fit
    public var effectiveZoom: CGFloat = 1.0
    public var fitZoom: CGFloat = 1.0
    public var panOffset: CGSize = .zero
    public var showPixelGridAtHighZoom: Bool = true
    public var selectedCandidateID: UUID?
    public var focusRequestID: UUID?
    public var focusRequestSeq: Int = 0

    // MARK: - Copy / Apply Clipboard
    public var copiedEditClipboard: CopiedEditClipboard?
    public var isCopyApplySheetPresented: Bool = false

    // MARK: - Localization Refresh Token
    public var localeRefreshToken: Int = 0

    // MARK: - Async Status & Errors
    public var isLoading: Bool = false
    public var isProcessing: Bool = false
    public var processingProgress: Double = 0.0
    public var statusMessage: String = ""
    public var lastErrorMessage: String?

    // MARK: - Export Recipes & Non-Blocking Queue State
    public var savedExportRecipes: [ExportRecipe] = []
    public var activeExportRecipe: ExportRecipe = .tiff16LZW
    public var isExportQueuePresented: Bool = false
    public var isBatchSheetPresented: Bool {
        get { isExportQueuePresented }
        set { isExportQueuePresented = newValue }
    }
    public var batchItems: [BatchUIItem] = []
    public var batchOutputFolder: URL?
    public var batchFormatOption: BatchExportFormatOption = .tiffLZW16
    public var batchIncludeUncertain: Bool = false
    public var batchFullAutoForUntouched: Bool = true
    public var isBatchRunning: Bool = false
    public var batchCompletedCount: Int = 0
    public var batchTotalCount: Int = 0
    public var batchFailedCount: Int = 0
    public var batchActiveWorkers: Int = 0
    public var batchETASeconds: Double?
    public var batchSummary: BatchSummary?
    public private(set) var calibrationSampleCount: (positives: Int, negatives: Int) = (0, 0)

    public var isPreparingGallery: Bool = false
    public var prepareCompletedCount: Int = 0
    public var prepareTotalCount: Int = 0

    // MARK: - Internal Coordination
    public let preparedCache = SessionPreparedCache()
    private let previewCache = PreviewCache<PreviewCacheKey>()
    private let batchManager = BatchQueueManager()
    private var activeTask: Task<Void, Never>?
    private var settingsDebounceTask: Task<Void, Never>?
    private var prepareTask: Task<Void, Never>?
    private var batchTask: Task<Void, Never>?
    private var prefetchTask: Task<Void, Never>?
    private var manualEditTailTask: Task<Void, Never>?
    private var prefetchedSession: (url: URL, session: RetouchSession, origPreview: CGImage)?
    private var editStatesByURL: [String: ImageEditState] = [:]
    private var cancelledQueueItemIDs: Set<UUID> = []
    private var batchStartTime: CFAbsoluteTime?
    private var sessionGeneration: UInt64 = 0
    private var manualCandidateOverrides: [UUID: Bool] = [:]
    private var recordedManualActions: [RecordedManualAction] = []
    private var cachedNeedsRedetect: Bool = false
    private var cachedFastRethreshold: Bool = false

    public var persistSessionsToDisk: Bool
    private static let recipesDefaultsKey = "DustGone.SavedExportRecipes.v1"
    private static let activeRecipeIDDefaultsKey = "DustGone.ActiveExportRecipeID.v1"

    public init(persistSessionsToDisk: Bool = true) {
        self.persistSessionsToDisk = persistSessionsToDisk
        self.statusMessage = L("status.ready")
        self.isCoreMLAvailable = LaMaInpainter.isModelAvailable()
        self.isClassifierCoreMLAvailable = DustPatchClassifier.isCoreMLAvailable()
        self.isDustSegANEAvailable = DustSegANEDetector.isModelAvailable()
        self.isSAM2Available = SAM2ZoneSegmenter.isAvailable()
        loadExportRecipes()
        Task { [weak self] in
            await self?.refreshANETelemetry()
        }
    }

    // MARK: - Computed Properties

    public var activeItem: GalleryItem? {
        guard let activeItemID else { return nil }
        return galleryItems.first(where: { $0.id == activeItemID })
    }

    public var filteredGalleryItems: [GalleryItem] {
        switch galleryFilter {
        case .all:
            return galleryItems
        case .selected:
            return galleryItems.filter { selectedGalleryIDs.contains($0.id) }
        case .edited:
            return galleryItems.filter { $0.hasEdits }
        }
    }

    public var navigationTitleText: String {
        activeItem?.fileName ?? L("app.name")
    }

    public var navigationSubtitleText: String {
        guard let snap = snapshot else { return L("app.tagline") }
        let cs = imageColorSpaceDescription.isEmpty ? "ICC RGB" : imageColorSpaceDescription
        return "\(snap.width) × \(snap.height) • \(snap.sourceBitDepth)-bit • \(cs)"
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

    public var readingOrderCandidates: [DefectCandidate] {
        candidates
            .filter { isTypeFilterEnabled($0.type) }
            .sorted { lhs, rhs in
                let rowL = lhs.bounds.y / 48
                let rowR = rhs.bounds.y / 48
                if rowL != rowR { return rowL < rowR }
                if lhs.bounds.x != rhs.bounds.x { return lhs.bounds.x < rhs.bounds.x }
                return lhs.id.uuidString < rhs.id.uuidString
            }
    }

    public var selectedCandidatePositionText: String? {
        guard let selectedID = selectedCandidateID else { return nil }
        let list = readingOrderCandidates
        guard let idx = list.firstIndex(where: { $0.id == selectedID }) else { return nil }
        return "\(idx + 1)/\(list.count)"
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
                let saved = loadEditStateFromDisk(for: std)
                if let saved {
                    editStatesByURL[std.path] = saved
                }
                let item = GalleryItem(url: std, hasEdits: saved != nil)
                galleryItems.append(item)
                newlyAdded.append(item)
            }
        }

        for item in newlyAdded {
            generateThumbnailAsync(for: item.id, url: item.url)
        }

        if let firstNew = newlyAdded.first {
            if autoSelectFirst || activeItemID == nil {
                selectedGalleryIDs = [firstNew.id]
                selectGalleryItem(id: firstNew.id)
            }
        } else if activeItemID == nil, let firstExisting = galleryItems.first(where: { $0.url.standardizedFileURL == expanded[0].standardizedFileURL }) {
            selectedGalleryIDs = [firstExisting.id]
            selectGalleryItem(id: firstExisting.id)
        }

        syncBatchItemsWithGallery()
    }

    public func removeGalleryItem(id: UUID) {
        if let removed = galleryItems.first(where: { $0.id == id }) {
            preparedCache.invalidate(for: removed.url)
        }
        selectedGalleryIDs.remove(id)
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

    public func selectAllGalleryItems() {
        selectedGalleryIDs = Set(galleryItems.map(\.id))
        syncBatchSelectionFlags()
    }

    public func syncBatchSelectionFlags() {
        for idx in galleryItems.indices {
            galleryItems[idx].isSelectedForBatch = selectedGalleryIDs.contains(galleryItems[idx].id)
        }
        for idx in batchItems.indices {
            batchItems[idx].isIncluded = selectedGalleryIDs.contains(batchItems[idx].galleryItemID)
        }
    }

    public func selectAdjacentGalleryItem(step: Int) {
        let items = filteredGalleryItems
        guard !items.isEmpty else { return }
        if let activeItemID, let idx = items.firstIndex(where: { $0.id == activeItemID }) {
            let nextIdx = max(0, min(items.count - 1, idx + step))
            guard nextIdx != idx else { return }
            let targetID = items[nextIdx].id
            selectedGalleryIDs = [targetID]
            selectGalleryItem(id: targetID, prefetchDirection: step >= 0 ? 1 : -1)
        } else {
            let targetID = items[0].id
            selectedGalleryIDs = [targetID]
            selectGalleryItem(id: targetID, prefetchDirection: 1)
        }
    }

    public func selectGalleryItem(id: UUID, prefetchDirection: Int = 1) {
        guard let item = galleryItems.first(where: { $0.id == id }) else { return }
        if activeItemID == id && session != nil { return }

        // Save departing session's ImageEditState synchronously in memory + disk before switching
        let departingSession = session
        let departingURL = activeItem?.url
        let departingItemID = activeItemID
        let departingMaskExpansion = maskExpansion
        let departingIntensity = restorationIntensity
        let departingAllowML = allowML

        if !selectedGalleryIDs.contains(id) {
            selectedGalleryIDs = [id]
        }
        activeItemID = id
        loadAndProcessItem(
            item,
            departingSession: departingSession,
            departingURL: departingURL,
            departingItemID: departingItemID,
            departingMaskExpansion: departingMaskExpansion,
            departingIntensity: departingIntensity,
            departingAllowML: departingAllowML,
            prefetchDirection: prefetchDirection
        )
    }

    private func clearActiveSession() {
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        prefetchTask?.cancel()
        prefetchedSession = nil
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
        previewSpotCheckResultCGImage = nil
        previewSpotCheckOriginalCGImage = nil
        selectedCandidateID = nil
        manualCandidateOverrides.removeAll()
        recordedManualActions.removeAll()
        statusMessage = L("status.ready")
    }

    // MARK: - Loading & Auto Pipeline

    private func loadAndProcessItem(
        _ item: GalleryItem,
        departingSession: RetouchSession? = nil,
        departingURL: URL? = nil,
        departingItemID: UUID? = nil,
        departingMaskExpansion: Int = 1,
        departingIntensity: Float = 1.0,
        departingAllowML: Bool = false,
        prefetchDirection: Int = 1
    ) {
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        prefetchTask?.cancel()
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
        previewSpotCheckResultCGImage = nil
        previewSpotCheckOriginalCGImage = nil
        zoomMode = .fit
        panOffset = .zero

        let currentProfile = profile
        let currentMode = mode
        let currentSettings = settings
        let cache = previewCache
        let savedEditState = editState(for: item.url)
        let cachedPrepared = preparedCache.loadLatestEntry(for: item.url)
        if isPreparingGallery && cachedPrepared == nil {
            cancelGalleryPreparation()
        }

        // Take ownership of prefetched session if it matches
        var matchedPrefetch: (session: RetouchSession, origPreview: CGImage)?
        if let pf = prefetchedSession, pf.url.standardizedFileURL == item.url.standardizedFileURL {
            matchedPrefetch = (pf.session, pf.origPreview)
        }
        prefetchedSession = nil

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                if self.sessionGeneration == gen {
                    self.isLoading = false
                    self.isProcessing = false
                }
            }
            if let departingSession, let departingURL {
                await self.persistSessionToPreparedCache(
                    departingSession,
                    url: departingURL,
                    itemID: departingItemID,
                    maskExpansion: departingMaskExpansion,
                    restorationIntensity: departingIntensity,
                    allowML: departingAllowML
                )
            }

            do {
                let loadedSession: RetouchSession
                let origPreview: CGImage
                if let matched = matchedPrefetch {
                    loadedSession = matched.session
                    origPreview = matched.origPreview
                } else {
                    loadedSession = try await RetouchSession.load(
                        url: item.url,
                        profile: savedEditState?.profile ?? currentProfile,
                        mode: savedEditState?.mode ?? currentMode,
                        settings: savedEditState?.settings ?? currentSettings,
                        zones: savedEditState?.zones ?? [],
                        previewCache: cache
                    )
                    try Task.checkCancellation()
                    origPreview = try await loadedSession.renderPreview(
                        maxDimension: Self.previewDimension(for: loadedSession),
                        showOriginal: true
                    )
                }
                try Task.checkCancellation()
                guard self.sessionGeneration == gen else { return }

                self.session = loadedSession
                let snap = await loadedSession.snapshot()
                let csName = await Self.colorSpaceDisplayName(loadedSession.originalBuffer.colorSpace)

                guard self.sessionGeneration == gen else { return }
                self.previewOriginalCGImage = origPreview
                self.previewResultCGImage = origPreview
                self.snapshot = snap
                self.imageColorSpaceDescription = csName
                self.updateGalleryMetadata(id: item.id, snapshot: snap, colorSpace: csName)

                if let cachedPrepared,
                   (savedEditState == nil || cachedPrepared.editState == savedEditState) {
                    self.isProcessing = true
                    self.isLoading = false
                    self.profile = cachedPrepared.editState.profile
                    self.mode = cachedPrepared.editState.mode
                    self.settings = cachedPrepared.editState.settings
                    self.maskExpansion = cachedPrepared.editState.maskExpansion
                    self.restorationIntensity = cachedPrepared.editState.restorationIntensity
                    self.allowML = cachedPrepared.editState.allowML
                    self.detectBrightDust = cachedPrepared.editState.settings.dustLightDetection
                    self.detectDarkDust = cachedPrepared.editState.settings.dustDarkDetection

                    try await loadedSession.hydrateFromPrepared(
                        editState: cachedPrepared.editState,
                        detection: cachedPrepared.detection,
                        deltaData: cachedPrepared.deltaData,
                        appliedDefectCount: cachedPrepared.appliedDefectCount
                    )
                    guard self.sessionGeneration == gen else { return }
                    await self.refreshSessionOutputs(session: loadedSession, generation: gen)
                    if let snapAfter = self.snapshot {
                        self.updateGalleryCounts(id: item.id, snapshot: snapAfter)
                    }
                    if let gIdx = self.galleryItems.firstIndex(where: { $0.id == item.id }) {
                        self.galleryItems[gIdx].preparationStatus = .prepared
                    }
                    self.isProcessing = false
                    self.processingProgress = 1.0
                    self.statusMessage = LF("status.done", self.snapshot?.enabledCount ?? 0)
                } else if let savedEditState {
                    self.isProcessing = true
                    self.isLoading = false
                    self.statusMessage = L("status.restoring")
                    self.profile = savedEditState.profile
                    self.mode = savedEditState.mode
                    self.settings = savedEditState.settings
                    self.maskExpansion = savedEditState.maskExpansion
                    self.restorationIntensity = savedEditState.restorationIntensity
                    self.allowML = savedEditState.allowML
                    self.detectBrightDust = savedEditState.settings.dustLightDetection
                    self.detectDarkDust = savedEditState.settings.dustDarkDetection

                    try await loadedSession.applyEditState(savedEditState, replayDetectionAndEdits: true)
                    guard self.sessionGeneration == gen else { return }
                    await self.refreshSessionOutputs(session: loadedSession, generation: gen)
                    if let snapAfter = self.snapshot {
                        self.updateGalleryCounts(id: item.id, snapshot: snapAfter)
                    }
                    await self.saveCurrentEditState()
                    self.isProcessing = false
                    self.processingProgress = 1.0
                    self.statusMessage = LF("status.done", self.snapshot?.enabledCount ?? 0)
                } else if currentMode == .manual {
                    self.statusMessage = L("status.ready")
                    await self.refreshSessionOutputs(session: loadedSession, generation: gen)
                    self.isLoading = false
                } else {
                    self.isProcessing = true
                    self.isLoading = false
                    try await self.runDetectionAndRestorationPipeline(
                        on: loadedSession,
                        itemID: item.id,
                        generation: gen,
                        redetect: true,
                        isInitialOpen: true
                    )
                }

                self.scheduleAdjacentPrefetch(from: item.id, direction: prefetchDirection)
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

    private func scheduleAdjacentPrefetch(from itemID: UUID, direction: Int) {
        prefetchTask?.cancel()
        prefetchedSession = nil

        let items = filteredGalleryItems
        guard let idx = items.firstIndex(where: { $0.id == itemID }) else { return }
        let targetIdx = idx + (direction >= 0 ? 1 : -1)
        guard targetIdx >= 0, targetIdx < items.count else { return }
        let neighbor = items[targetIdx]

        // Bound memory: skip prefetch if ResourceGovernor advises minimal concurrency
        guard ResourceGovernor.shared.recommendedBatchConcurrency() > 1 else { return }

        let targetProfile = profile
        let targetMode = mode
        let targetSettings = settings
        let cache = previewCache

        prefetchTask = Task.detached(priority: .utility) { [weak self] in
            guard !Task.isCancelled else { return }
            do {
                let s = try await RetouchSession.load(
                    url: neighbor.url,
                    profile: targetProfile,
                    mode: targetMode,
                    settings: targetSettings,
                    previewCache: cache
                )
                try Task.checkCancellation()
                let preview = try await s.renderPreview(
                    maxDimension: await Self.previewDimension(for: s),
                    showOriginal: true
                )
                try Task.checkCancellation()
                await MainActor.run { [weak self] in
                    guard let self, self.activeItemID == itemID else { return }
                    self.prefetchedSession = (url: neighbor.url, session: s, origPreview: preview)
                }
            } catch {
                // Bounded prefetch is best-effort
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
        redetect: Bool,
        fastRethreshold: Bool = false,
        isInitialOpen: Bool = false
    ) async throws {
        try Task.checkCancellation()
        guard sessionGeneration == generation else { return }

        isProcessing = true
        processingProgress = 0.05
        statusMessage = redetect ? L("status.detecting") : L("status.restoring")
        defer {
            if self.sessionGeneration == generation {
                self.isProcessing = false
            }
        }

        await session.resetToOriginal()
        await session.updateProfile(profile, resetSettingsToDefault: false)
        await session.updateMode(mode)
        await session.updateSettings(settings)

        if isInitialOpen && settings.autoIsolateOnOpen && settings.autoIsolateSubject {
            let existingZones = await session.zones
            if !existingZones.contains(where: { $0.kind == .subjectAuto }) {
                _ = try? await session.selectSubjectAuto()
            }
        }

        if redetect {
            manualCandidateOverrides.removeAll()
            _ = try await session.detect(includeProtectionMaps: false)
            try Task.checkCancellation()
            guard sessionGeneration == generation else { return }
        } else if fastRethreshold {
            if await session.hasProbabilityCache {
                _ = await session.rethresholdFromCache(settings: settings)
            } else {
                manualCandidateOverrides.removeAll()
                _ = try await session.detect(includeProtectionMaps: false)
            }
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
        await saveCurrentEditState()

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
                options: opts,
                recordFeedback: false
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
                options: opts,
                recordFeedback: false
            )
        case let .smudgeSpot(center, radius):
            _ = try await session.applySmartSmudgeSpot(
                at: center,
                radius: radius,
                options: opts,
                recordFeedback: false
            )
        case let .hairTrace(guidePoints, brushWidth):
            _ = try await session.applyHairTrace(
                guidePoints: guidePoints,
                brushWidth: brushWidth,
                snapRadius: 6.0,
                algorithm: .directional,
                options: opts,
                recordFeedback: false
            )
        }
    }

    private func refreshSessionOutputs(session: RetouchSession, generation: UInt64) async {
        do {
            let maxDim = await Self.previewDimension(for: session)
            let resPreview = try await session.renderPreview(maxDimension: maxDim, showOriginal: false)
            var spotRes: CGImage?
            var spotOrig: CGImage?
            if isSpotCheckEnabled {
                spotRes = try? await session.makeSpotCheckPreview(maxDimension: maxDim, strength: 1.0, showOriginal: false)
                spotOrig = try? await session.makeSpotCheckPreview(maxDimension: maxDim, strength: 1.0, showOriginal: true)
            }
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
            let calCounts = await session.calibrationSampleCounts

            guard sessionGeneration == generation else { return }
            self.previewResultCGImage = resPreview
            self.calibrationSampleCount = calCounts
            if isSpotCheckEnabled {
                self.previewSpotCheckResultCGImage = spotRes
                self.previewSpotCheckOriginalCGImage = spotOrig
            }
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

    public func setSensitivity(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 0.10), 1.0)
        guard abs(settings.sensitivity - clamped) > 0.001 else { return }
        settings.sensitivity = clamped
        scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: immediate)
    }

    public func setConfidenceAutoThreshold(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 0.40), 0.95)
        guard abs(settings.confidenceAutoThreshold - clamped) > 0.001 else { return }
        settings.confidenceAutoThreshold = clamped
        scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: immediate)
    }

    @MainActor
    public func calibrateForSeries() {
        guard let session else { return }
        Task { [weak self] in
            guard let self else { return }
            guard let weights = await session.fitSessionCalibration() else { return }
            self.settings.sessionCalibration = weights
            self.calibrationSampleCount = await session.calibrationSampleCounts
            self.statusMessage = L("calibration.active_badge")
            self.scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: true)
        }
    }

    @MainActor
    public func resetSeriesCalibration() {
        guard let session else { return }
        settings.sessionCalibration = nil
        Task { [weak self] in
            guard let self else { return }
            await session.clearSessionCalibration()
            self.calibrationSampleCount = await session.calibrationSampleCounts
            self.scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: true)
        }
    }

    public func setDefectTypeFilter(
        brightDust: Bool? = nil,
        darkDust: Bool? = nil,
        hairs: Bool? = nil,
        smudges: Bool? = nil
    ) {
        if let brightDust {
            detectBrightDust = brightDust
            settings.dustLightDetection = brightDust
        }
        if let darkDust {
            detectDarkDust = darkDust
            settings.dustDarkDetection = darkDust
        }
        if let hairs { detectHairs = hairs }
        if let smudges { detectSmudges = smudges }
        scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: true)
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
        scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: immediate)
    }

    public func setDustDarkDetection(_ enabled: Bool, immediate: Bool = true) {
        detectDarkDust = enabled
        guard settings.dustDarkDetection != enabled else { return }
        settings.dustDarkDetection = enabled
        scheduleSettingsReapply(redetect: false, fastRethreshold: true, immediate: immediate)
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

    public func setDefocusDustSensitivity(_ value: Float, immediate: Bool = false) {
        let clamped = min(max(value, 0.0), 1.0)
        guard abs(settings.defocusDustSensitivity - clamped) > 0.001 else { return }
        settings.defocusDustSensitivity = clamped
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setEnableHairTipTracking(_ value: Bool, immediate: Bool = true) {
        guard settings.enableHairTipTracking != value else { return }
        settings.enableHairTipTracking = value
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func setAutoIsolateOnOpen(_ value: Bool) {
        guard settings.autoIsolateOnOpen != value || settings.autoIsolateSubject != value else { return }
        settings.autoIsolateOnOpen = value
        settings.autoIsolateSubject = value
        Task { [weak self] in
            await self?.session?.updateSettings(self?.settings ?? MaterialProfile.autoMaterial.defaultSettings)
            await self?.saveCurrentEditState()
        }
    }

    public func setSmartAutoForeground(_ value: Bool, immediate: Bool = true) {
        guard settings.smartAutoForeground != value else { return }
        settings.smartAutoForeground = value
        scheduleSettingsReapply(redetect: true, immediate: immediate)
    }

    public func toggleZoneOverlay() {
        showZoneOverlay.toggle()
    }

    private func scheduleSettingsReapply(
        redetect: Bool,
        fastRethreshold: Bool = false,
        immediate: Bool
    ) {
        cachedNeedsRedetect = cachedNeedsRedetect || redetect
        cachedFastRethreshold = cachedFastRethreshold || fastRethreshold
        settingsDebounceTask?.cancel()
        guard let session, let itemID = activeItemID else { return }

        if immediate {
            let needsDetect = cachedNeedsRedetect
            let needsFastRethreshold = !needsDetect && cachedFastRethreshold
            cachedNeedsRedetect = false
            cachedFastRethreshold = false
            activeTask?.cancel()
            sessionGeneration &+= 1
            let gen = sessionGeneration
            isProcessing = true
            statusMessage = needsDetect ? L("status.detecting") : L("status.restoring")

            activeTask = Task { [weak self] in
                guard let self else { return }
                defer {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                    }
                }
                do {
                    try await self.runDetectionAndRestorationPipeline(
                        on: session,
                        itemID: itemID,
                        generation: gen,
                        redetect: needsDetect,
                        fastRethreshold: needsFastRethreshold
                    )
                } catch is CancellationError {
                    if self.sessionGeneration == gen {
                        self.statusMessage = L("status.cancelled")
                    }
                } catch {
                    if self.sessionGeneration == gen {
                        self.lastErrorMessage = error.localizedDescription
                    }
                }
            }
            return
        }

        settingsDebounceTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 140_000_000)
            guard let self, !Task.isCancelled, self.session === session, self.activeItemID == itemID else { return }
            let needsDetect = self.cachedNeedsRedetect
            let needsFastRethreshold = !needsDetect && self.cachedFastRethreshold
            self.cachedNeedsRedetect = false
            self.cachedFastRethreshold = false
            self.activeTask?.cancel()
            self.sessionGeneration &+= 1
            let gen = self.sessionGeneration
            self.isProcessing = true
            self.statusMessage = needsDetect ? L("status.detecting") : L("status.restoring")

            self.activeTask = Task { [weak self] in
                guard let self else { return }
                defer {
                    if self.sessionGeneration == gen {
                        self.isProcessing = false
                    }
                }
                do {
                    try await self.runDetectionAndRestorationPipeline(
                        on: session,
                        itemID: itemID,
                        generation: gen,
                        redetect: needsDetect,
                        fastRethreshold: needsFastRethreshold
                    )
                } catch is CancellationError {
                    if self.sessionGeneration == gen {
                        self.statusMessage = L("status.cancelled")
                    }
                } catch {
                    if self.sessionGeneration == gen {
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

    public func setCandidateApproved(id: UUID, approved: Bool, preserveSelection: Bool = false) {
        manualCandidateOverrides[id] = approved
        if !preserveSelection {
            selectedCandidateID = id
        }
        if let idx = candidates.firstIndex(where: { $0.id == id }) {
            candidates[idx].isEnabled = approved
        }
        guard let session else { return }
        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        let itemID = activeItemID
        isProcessing = true
        Task { [weak self] in
            guard let self else { return }
            defer {
                if self.sessionGeneration == gen {
                    self.isProcessing = false
                }
            }
            do {
                _ = try await session.setCandidateEnabledAndRestore(id: id, enabled: approved, options: opts)
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
                self.statusMessage = LF("status.done", self.snapshot?.enabledCount ?? 0)
            } catch {
                if self.sessionGeneration == gen {
                    self.lastErrorMessage = error.localizedDescription
                }
            }
        }
    }

    public func approveAllUncertain() {
        applyBatchUncertainApproval(approved: true)
    }

    public func rejectAllUncertain() {
        applyBatchUncertainApproval(approved: false)
    }

    private func applyBatchUncertainApproval(approved: Bool) {
        let targetIDs = uncertainCandidates.map(\.id)
        guard !targetIDs.isEmpty else { return }
        for id in targetIDs {
            manualCandidateOverrides[id] = approved
        }
        for idx in candidates.indices where candidates[idx].tier == .uncertain {
            candidates[idx].isEnabled = approved
        }
        guard let session else { return }
        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        let itemID = activeItemID
        isProcessing = true
        Task { [weak self] in
            guard let self else { return }
            defer {
                if self.sessionGeneration == gen {
                    self.isProcessing = false
                }
            }
            do {
                _ = try await session.setUncertainCandidatesEnabledAndRestore(ids: targetIDs, enabled: approved, options: opts)
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
                self.statusMessage = LF("status.done", self.snapshot?.enabledCount ?? 0)
            } catch {
                if self.sessionGeneration == gen {
                    self.lastErrorMessage = error.localizedDescription
                }
            }
        }
    }

    public func selectAdjacentCandidate(step: Int) {
        let list = readingOrderCandidates
        guard !list.isEmpty else { return }
        if let current = selectedCandidateID,
           let idx = list.firstIndex(where: { $0.id == current }) {
            let nextIdx = ((idx + step) % list.count + list.count) % list.count
            selectedCandidateID = list[nextIdx].id
        } else {
            selectedCandidateID = step >= 0 ? list[0].id : list[list.count - 1].id
        }
        focusRequestID = selectedCandidateID
        focusRequestSeq &+= 1
    }

    public func toggleSelectedCandidateEnabled() {
        guard let id = selectedCandidateID else { return }
        toggleCandidate(id: id)
    }

    public func selectAdjacentUncertain(step: Int) {
        let list = uncertainCandidates
        guard !list.isEmpty else { return }
        if let current = selectedCandidateID,
           let idx = list.firstIndex(where: { $0.id == current }) {
            let nextIdx = ((idx + step) % list.count + list.count) % list.count
            selectedCandidateID = list[nextIdx].id
        } else {
            selectedCandidateID = list[0].id
        }
        focusRequestID = selectedCandidateID
        focusRequestSeq &+= 1
    }

    public func triageSelectedUncertainAndAdvance(approved: Bool) {
        let list = uncertainCandidates
        guard !list.isEmpty else { return }
        let target: DefectCandidate
        let currentIdx: Int
        if let selID = selectedCandidateID,
           let idx = list.firstIndex(where: { $0.id == selID }) {
            target = list[idx]
            currentIdx = idx
        } else {
            target = list[0]
            currentIdx = 0
        }
        if list.count > 1 {
            let nextIdx = (currentIdx + 1) % list.count
            selectedCandidateID = list[nextIdx].id
            focusRequestID = selectedCandidateID
            focusRequestSeq &+= 1
        } else {
            selectedCandidateID = target.id
        }
        setCandidateApproved(id: target.id, approved: approved, preserveSelection: true)
    }

    public func toggleSpotCheck() {
        isSpotCheckEnabled.toggle()
        if isSpotCheckEnabled {
            refreshSpotCheckPreviewsAsync()
        }
    }

    public func refreshSpotCheckPreviewsAsync() {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            let maxDim = await Self.previewDimension(for: session)
            let res = try? await session.makeSpotCheckPreview(maxDimension: maxDim, strength: 1.0, showOriginal: false)
            let orig = try? await session.makeSpotCheckPreview(maxDimension: maxDim, strength: 1.0, showOriginal: true)
            guard self.sessionGeneration == gen else { return }
            self.previewSpotCheckResultCGImage = res
            self.previewSpotCheckOriginalCGImage = orig
        }
    }

    public func sampleDust(at point: MaskPoint) {
        guard session != nil, !isBusy else { return }
        Task { [weak self] in
            _ = await self?.performSampleDust(at: point)
        }
    }

    @discardableResult
    public func performSampleDust(at point: MaskPoint) async -> SampleDustCalibrationResult? {
        guard let session, let itemID = activeItemID else { return nil }
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.sampling_dust")
        defer {
            if self.sessionGeneration == gen {
                self.isProcessing = false
            }
        }
        do {
            let cal = await session.sampleDustAtPoint(point)
            let updated = await session.settings
            guard sessionGeneration == gen else {
                return nil
            }
            self.settings = updated
            try await runDetectionAndRestorationPipeline(
                on: session,
                itemID: itemID,
                generation: gen,
                redetect: true
            )
            let boostPct = Int((cal.recommendedSensitivityBoost * 100.0).rounded())
            statusMessage = LF("status.sample_dust_boost", boostPct, cal.localTangentZ)
            return cal
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
            }
            return nil
        }
    }

    // MARK: - Auto-Zone & Segmentation Actions

    public func selectSubjectAuto() {
        guard session != nil, !isLoading else { return }
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        sessionGeneration &+= 1
        activeTask = Task { [weak self] in
            _ = await self?.performSelectSubjectAuto()
        }
    }

    @discardableResult
    public func performSelectSubjectAuto() async -> RetouchZone? {
        guard let session else { return nil }
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.isolating_subject")
        defer {
            if self.sessionGeneration == gen {
                self.isProcessing = false
            }
        }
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
            await saveCurrentEditState()
            return zone
        } catch is CancellationError {
            return nil
        } catch {
            if sessionGeneration == gen {
                lastErrorMessage = error.localizedDescription
                statusMessage = L("error.title")
            }
            return nil
        }
    }

    public func autoDetectMaterialZones() {
        guard session != nil, !isLoading else { return }
        activeTask?.cancel()
        settingsDebounceTask?.cancel()
        sessionGeneration &+= 1
        activeTask = Task { [weak self] in
            _ = await self?.performAutoDetectMaterialZones()
        }
    }

    @discardableResult
    public func performAutoDetectMaterialZones() async -> [RetouchZone] {
        guard let session else { return [] }
        let gen = sessionGeneration
        isProcessing = true
        statusMessage = L("status.detecting_zones")
        defer {
            if self.sessionGeneration == gen {
                self.isProcessing = false
            }
        }
        do {
            let detected = try await session.autoDetectMaterialZones()
            guard sessionGeneration == gen else { return [] }
            showZoneOverlay = true
            if let first = detected.first {
                selectedZoneID = first.id
            }
            await refreshSessionOutputs(session: session, generation: gen)
            await saveCurrentEditState()
            statusMessage = LF("status.zones_detected", detected.count)
            return detected
        } catch is CancellationError {
            return []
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
            await saveCurrentEditState()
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
            await saveCurrentEditState()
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
            await self?.saveCurrentEditState()
        }
    }

    public func setZoneInverted(id: UUID, inverted: Bool) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            await session.setZoneInverted(id: id, inverted: inverted)
            await self?.refreshSessionOutputs(session: session, generation: gen)
            await self?.saveCurrentEditState()
        }
    }

    public func updateZoneMaterial(id: UUID, material: MaterialProfile?) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            await session.updateZoneMaterial(id: id, material: material)
            await self?.refreshSessionOutputs(session: session, generation: gen)
            await self?.saveCurrentEditState()
        }
    }

    public func setZoneKind(id: UUID, kind: ZoneKind) {
        guard let session else { return }
        let gen = sessionGeneration
        Task { [weak self] in
            guard let self else { return }
            await session.setZoneKind(id: id, kind: kind)
            if await session.hasProbabilityCache {
                _ = await session.rethresholdFromCache(settings: self.settings)
                let opts = self.currentRestorationOptions()
                _ = try? await session.restore(options: opts)
            }
            await self.refreshSessionOutputs(session: session, generation: gen)
            await self.saveCurrentEditState()
        }
    }

    public func deleteZone(id: UUID) {
        guard let session else { return }
        let gen = sessionGeneration
        if selectedZoneID == id { selectedZoneID = nil }
        Task { [weak self] in
            await session.deleteZone(id: id)
            await self?.refreshSessionOutputs(session: session, generation: gen)
            await self?.saveCurrentEditState()
        }
    }

    public func clearZones() {
        guard let session else { return }
        let gen = sessionGeneration
        selectedZoneID = nil
        Task { [weak self] in
            await session.clearZones()
            await self?.refreshSessionOutputs(session: session, generation: gen)
            await self?.saveCurrentEditState()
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

    private func enqueueManualEdit(_ operation: @escaping @MainActor () async -> Void) {
        let previous = manualEditTailTask
        manualEditTailTask = Task { @MainActor [weak self] in
            await previous?.value
            guard self != nil else { return }
            await operation()
        }
    }

    public func applyBrushStroke(points: [MaskPoint]) {
        guard let session, !points.isEmpty else { return }
        let radius = brushRadius
        let action = RecordedManualAction.brush(points: points, radius: radius)
        recordedManualActions.append(action)

        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        let algo = effectiveManualAlgorithm()
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            do {
                _ = try await session.applyBrushStroke(
                    points: points,
                    radius: radius,
                    algorithm: algo,
                    options: opts
                )
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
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
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            do {
                _ = try await session.applyEraserStroke(
                    points: points,
                    radius: radius,
                    restoreOriginalPixels: true
                )
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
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
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            do {
                _ = try await session.applySpotHeal(
                    at: point,
                    searchRadius: searchRadius,
                    algorithm: algo,
                    options: opts
                )
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    public func applySmartSmudgeSpot(at point: MaskPoint) {
        guard let session else { return }
        let radius = max(16.0, brushRadius * 2.2)
        recordedManualActions.append(.smudgeSpot(center: point, radius: radius))

        let gen = sessionGeneration
        let opts = currentRestorationOptions()
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            do {
                _ = try await session.applySmartSmudgeSpot(
                    at: point,
                    radius: radius,
                    options: opts
                )
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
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
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            do {
                _ = try await session.applyHairTrace(
                    guidePoints: guidePoints,
                    brushWidth: width,
                    snapRadius: 6.0,
                    algorithm: .directional,
                    options: opts
                )
                guard self.sessionGeneration == gen else { return }
                await self.refreshSessionOutputs(session: session, generation: gen)
                if let itemID = self.activeItemID, let snap = self.snapshot {
                    self.updateGalleryCounts(id: itemID, snapshot: snap)
                }
                await self.saveCurrentEditState()
            } catch {
                self.lastErrorMessage = error.localizedDescription
            }
        }
    }

    // MARK: - Undo / Redo / Reset

    public func undo() {
        guard let session else { return }
        let gen = sessionGeneration
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            let ok = await session.undo()
            guard self.sessionGeneration == gen else { return }
            if ok {
                await self.refreshSessionOutputs(session: session, generation: gen)
                await self.saveCurrentEditState()
            }
        }
    }

    public func redo() {
        guard let session else { return }
        let gen = sessionGeneration
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            let ok = await session.redo()
            guard self.sessionGeneration == gen else { return }
            if ok {
                await self.refreshSessionOutputs(session: session, generation: gen)
                await self.saveCurrentEditState()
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
        let url = activeItem?.url
        let itemID = activeItemID
        enqueueManualEdit { [weak self] in
            guard let self, self.sessionGeneration == gen else { return }
            self.recordedManualActions.removeAll()
            self.manualCandidateOverrides.removeAll()
            await session.resetToOriginal()
            guard self.sessionGeneration == gen else { return }
            if let url {
                self.clearSavedEditState(for: url, itemID: itemID)
            }
            await self.refreshSessionOutputs(session: session, generation: gen)
            self.statusMessage = L("status.ready")
        }
    }

    // MARK: - View & Zoom Actions

    public func setZoomToFit() {
        if zoomMode != .fit {
            zoomMode = .fit
        }
        if panOffset != .zero {
            panOffset = .zero
        }
    }

    public func setZoom(_ scale: CGFloat) {
        let clamped = max(0.05, min(8.0, scale))
        let next = ZoomMode.custom(clamped)
        if zoomMode != next {
            zoomMode = next
        }
    }

    public func updateZoomMetricsIfChanged(mode: ZoomMode, effective: CGFloat, fit: CGFloat) {
        if zoomMode != mode {
            zoomMode = mode
        }
        if abs(effectiveZoom - effective) > 0.001 {
            effectiveZoom = effective
        }
        if abs(fitZoom - fit) > 0.001 {
            fitZoom = fit
        }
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

    // MARK: - Per-Image Edit State Persistence & Copy/Apply

    public func saveCurrentEditState() async {
        guard let session, let url = activeItem?.url else { return }
        await persistSessionToPreparedCache(
            session,
            url: url,
            itemID: activeItemID,
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML
        )
    }

    private func persistSessionToPreparedCache(
        _ session: RetouchSession,
        url: URL,
        itemID: UUID?,
        maskExpansion: Int,
        restorationIntensity: Float,
        allowML: Bool
    ) async {
        let hasDet = await session.lastDetectionResult != nil
        let changedPx = await session.changedMask.setPixelCount
        let state = await session.exportEditState(
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML
        )
        storeEditState(state, for: url, itemID: itemID)

        guard hasDet || changedPx > 0 || !state.manualActions.isEmpty else { return }

        let captured = await session.capturePreparedState(
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML
        )
        preparedCache.store(
            url: url,
            editState: captured.editState,
            detection: captured.detection,
            deltaData: captured.deltaData,
            appliedDefectCount: captured.appliedDefectCount,
            changedPixelCount: captured.changedPixelCount,
            includeUncertain: false
        )
        if let itemID, let idx = galleryItems.firstIndex(where: { $0.id == itemID }) {
            galleryItems[idx].preparationStatus = .prepared
        } else {
            let stdURL = url.standardizedFileURL
            if let idx = galleryItems.firstIndex(where: { $0.url.standardizedFileURL == stdURL }) {
                galleryItems[idx].preparationStatus = .prepared
            }
        }
    }

    public var unpreparedGalleryCount: Int {
        galleryItems.reduce(into: 0) { count, item in
            if item.preparationStatus != .prepared || !preparedCache.hasValidEntry(for: item.url) {
                count += 1
            }
        }
    }

    public func prepareUnprocessedGalleryItems() {
        guard !isPreparingGallery, !isBatchRunning, !galleryItems.isEmpty else { return }

        let activeSess = session
        let activeURL = activeItem?.url
        let actID = activeItemID
        let activeMaskExp = maskExpansion
        let activeIntensity = restorationIntensity
        let activeAllowML = allowML
        let workspaceProfile = profile
        let workspaceMode: ProcessingMode = (mode == .manual) ? .automatic : mode
        let workspaceSettings = settings
        let workspaceOptions = currentRestorationOptions()

        prepareTask = Task { [weak self] in
            guard let self else { return }
            if let activeSess, let activeURL {
                await self.persistSessionToPreparedCache(
                    activeSess,
                    url: activeURL,
                    itemID: actID,
                    maskExpansion: activeMaskExp,
                    restorationIntensity: activeIntensity,
                    allowML: activeAllowML
                )
            }

            let targets = self.galleryItems.filter { item in
                item.preparationStatus != .prepared || !self.preparedCache.hasValidEntry(for: item.url)
            }
            guard !targets.isEmpty else { return }

            self.isPreparingGallery = true
            self.prepareCompletedCount = 0
            self.prepareTotalCount = targets.count
            for t in targets {
                if let idx = self.galleryItems.firstIndex(where: { $0.id == t.id }) {
                    self.galleryItems[idx].preparationStatus = .queued
                }
            }

            defer {
                self.isPreparingGallery = false
                self.prepareTask = nil
            }

            for target in targets {
                if Task.isCancelled { break }
                if let idx = self.galleryItems.firstIndex(where: { $0.id == target.id }) {
                    self.galleryItems[idx].preparationStatus = .preparing
                }
                self.statusMessage = LF("status.preparing_gallery", self.prepareCompletedCount + 1, targets.count)

                let existingState = self.editState(for: target.url)
                let cacheRef = self.preparedCache
                let pCache = self.previewCache

                do {
                    let preparedMeta = try await Self.prepareSingleItemOffMain(
                        url: target.url,
                        savedEditState: existingState,
                        fallbackProfile: workspaceProfile,
                        fallbackMode: workspaceMode,
                        fallbackSettings: workspaceSettings,
                        fallbackOptions: workspaceOptions,
                        previewCache: pCache,
                        preparedCache: cacheRef
                    )
                    if Task.isCancelled { break }
                    self.storeEditState(preparedMeta.editState, for: target.url, itemID: target.id)
                    if let idx = self.galleryItems.firstIndex(where: { $0.id == target.id }) {
                        self.galleryItems[idx].preparationStatus = .prepared
                        self.galleryItems[idx].width = preparedMeta.snapshot.width
                        self.galleryItems[idx].height = preparedMeta.snapshot.height
                        self.galleryItems[idx].bitDepth = preparedMeta.snapshot.sourceBitDepth
                        self.galleryItems[idx].colorSpaceName = preparedMeta.colorSpaceName
                        self.galleryItems[idx].detectedCount = preparedMeta.snapshot.candidateCount
                        self.galleryItems[idx].appliedCount = preparedMeta.snapshot.enabledCount
                    }
                    if target.id == self.activeItemID,
                       let liveSession = self.session,
                       let entry = self.preparedCache.loadLatestEntry(for: target.url) {
                        self.profile = entry.editState.profile
                        self.mode = entry.editState.mode
                        self.settings = entry.editState.settings
                        try? await liveSession.hydrateFromPrepared(
                            editState: entry.editState,
                            detection: entry.detection,
                            deltaData: entry.deltaData,
                            appliedDefectCount: entry.appliedDefectCount
                        )
                        await self.refreshSessionOutputs(session: liveSession, generation: self.sessionGeneration)
                    }
                    self.prepareCompletedCount += 1
                } catch is CancellationError {
                    if let idx = self.galleryItems.firstIndex(where: { $0.id == target.id }),
                       self.galleryItems[idx].preparationStatus == .preparing {
                        self.galleryItems[idx].preparationStatus = .unprepared
                    }
                    break
                } catch {
                    if let idx = self.galleryItems.firstIndex(where: { $0.id == target.id }) {
                        self.galleryItems[idx].preparationStatus = .failed
                    }
                    self.prepareCompletedCount += 1
                }
            }

            if Task.isCancelled {
                for idx in self.galleryItems.indices {
                    if self.galleryItems[idx].preparationStatus == .queued || self.galleryItems[idx].preparationStatus == .preparing {
                        self.galleryItems[idx].preparationStatus = .unprepared
                    }
                }
                self.statusMessage = L("status.cancelled")
            } else {
                self.statusMessage = LF("status.prepared_gallery_done", self.prepareCompletedCount)
            }
        }
    }

    private static func prepareSingleItemOffMain(
        url: URL,
        savedEditState: ImageEditState?,
        fallbackProfile: MaterialProfile,
        fallbackMode: ProcessingMode,
        fallbackSettings: RetouchSettings,
        fallbackOptions: RestorationOptions,
        previewCache: PreviewCache<PreviewCacheKey>,
        preparedCache: SessionPreparedCache
    ) async throws -> (editState: ImageEditState, snapshot: SessionSnapshot, colorSpaceName: String) {
        try await Task.detached(priority: .utility) {
            try Task.checkCancellation()
            let effProfile = savedEditState?.profile ?? fallbackProfile
            let effMode = savedEditState?.mode ?? fallbackMode
            let effSettings = savedEditState?.settings ?? fallbackSettings
            let effZones = savedEditState?.zones ?? []
            let session = try await RetouchSession.load(
                url: url,
                profile: effProfile,
                mode: effMode,
                settings: effSettings,
                zones: effZones,
                previewCache: previewCache
            )
            try Task.checkCancellation()
            if let savedEditState {
                try await session.applyEditState(savedEditState, replayDetectionAndEdits: true)
            } else {
                _ = try await session.detect(includeProtectionMaps: false)
                try Task.checkCancellation()
                _ = try await session.restore(options: fallbackOptions)
            }
            try Task.checkCancellation()

            let exp = savedEditState?.maskExpansion ?? fallbackOptions.maskExpansion
            let inten = savedEditState?.restorationIntensity ?? fallbackOptions.restorationIntensity
            let ml = savedEditState?.allowML ?? fallbackOptions.allowML
            let captured = await session.capturePreparedState(
                maskExpansion: exp,
                restorationIntensity: inten,
                allowML: ml
            )
            preparedCache.store(
                url: url,
                editState: captured.editState,
                detection: captured.detection,
                deltaData: captured.deltaData,
                appliedDefectCount: captured.appliedDefectCount,
                changedPixelCount: captured.changedPixelCount,
                includeUncertain: false
            )
            let snap = await session.snapshot()
            let csName = await Self.colorSpaceDisplayName(session.originalBuffer.colorSpace)
            return (captured.editState, snap, csName)
        }.value
    }

    public func cancelGalleryPreparation() {
        prepareTask?.cancel()
        prepareTask = nil
        isPreparingGallery = false
        for idx in galleryItems.indices {
            if galleryItems[idx].preparationStatus == .queued || galleryItems[idx].preparationStatus == .preparing {
                galleryItems[idx].preparationStatus = .unprepared
            }
        }
    }

    public func cleanupSessionCacheSync() {
        prepareTask?.cancel()
        prepareTask = nil
        isPreparingGallery = false
        preparedCache.clearAllSync()
        for idx in galleryItems.indices {
            galleryItems[idx].preparationStatus = .unprepared
        }
    }

    public func editState(for url: URL) -> ImageEditState? {
        let key = url.standardizedFileURL.path
        if let cached = editStatesByURL[key] {
            return cached
        }
        if let loaded = loadEditStateFromDisk(for: url) {
            editStatesByURL[key] = loaded
            return loaded
        }
        return nil
    }

    public func storeEditState(_ state: ImageEditState, for url: URL, itemID: UUID?) {
        let stdURL = url.standardizedFileURL
        editStatesByURL[stdURL.path] = state
        if let itemID, let idx = galleryItems.firstIndex(where: { $0.id == itemID }) {
            galleryItems[idx].hasEdits = true
        } else if let idx = galleryItems.firstIndex(where: { $0.url.standardizedFileURL == stdURL }) {
            galleryItems[idx].hasEdits = true
        }
        persistEditStateToDisk(state, for: stdURL)
    }

    public func clearSavedEditState(for url: URL, itemID: UUID?) {
        let stdURL = url.standardizedFileURL
        editStatesByURL.removeValue(forKey: stdURL.path)
        preparedCache.invalidate(for: stdURL)
        if let itemID, let idx = galleryItems.firstIndex(where: { $0.id == itemID }) {
            galleryItems[idx].hasEdits = false
            galleryItems[idx].preparationStatus = .unprepared
        }
        if let cacheFile = sessionCacheURL(for: stdURL) {
            try? FileManager.default.removeItem(at: cacheFile)
        }
    }

    private func sessionsDirectoryURL() -> URL? {
        guard let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else {
            return nil
        }
        return appSupport
            .appendingPathComponent("DustGone", isDirectory: true)
            .appendingPathComponent("Sessions", isDirectory: true)
    }

    private func sessionCacheURL(for imageURL: URL) -> URL? {
        guard let dir = sessionsDirectoryURL() else { return nil }
        let digest = SHA256.hash(data: Data(imageURL.standardizedFileURL.path.utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return dir.appendingPathComponent("\(hex).json", isDirectory: false)
    }

    private func persistEditStateToDisk(_ state: ImageEditState, for imageURL: URL) {
        guard persistSessionsToDisk, let targetURL = sessionCacheURL(for: imageURL) else { return }
        Task.detached(priority: .utility) {
            do {
                let dir = targetURL.deletingLastPathComponent()
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                let data = try encoder.encode(state)
                try data.write(to: targetURL, options: .atomic)
            } catch {
                // Best-effort session cache persistence
            }
        }
    }

    private func loadEditStateFromDisk(for imageURL: URL) -> ImageEditState? {
        guard persistSessionsToDisk,
              let targetURL = sessionCacheURL(for: imageURL),
              FileManager.default.fileExists(atPath: targetURL.path),
              let data = try? Data(contentsOf: targetURL),
              let decoded = try? JSONDecoder().decode(ImageEditState.self, from: data),
              decoded.schemaVersion >= ImageEditState.currentSchemaVersion else {
            return nil
        }
        return decoded
    }

    public func copyCurrentEditSettings() {
        copiedEditClipboard = CopiedEditClipboard(
            profile: profile,
            mode: mode,
            settings: settings,
            zones: zones,
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML
        )
        statusMessage = L("status.copied_settings")
    }

    public func presentCopyApplySheet() {
        guard copiedEditClipboard != nil else {
            copyCurrentEditSettings()
            return
        }
        isCopyApplySheetPresented = true
    }

    public func applyCopiedEditSettings(scope: CopyApplyScope, target: CopyApplyTarget) {
        guard let clipboard = copiedEditClipboard else { return }
        let targets: [GalleryItem]
        switch target {
        case .selected:
            let chosen = galleryItems.filter { selectedGalleryIDs.contains($0.id) }
            targets = chosen.isEmpty ? (activeItem.map { [$0] } ?? []) : chosen
        case .all:
            targets = galleryItems
        }
        guard !targets.isEmpty else { return }

        for item in targets {
            var baseState = editState(for: item.url) ?? ImageEditState(
                profile: clipboard.profile,
                mode: clipboard.mode,
                settings: clipboard.settings,
                zones: []
            )
            if scope == .settings || scope == .both {
                baseState.profile = clipboard.profile
                baseState.mode = clipboard.mode
                baseState.settings = clipboard.settings
                baseState.maskExpansion = clipboard.maskExpansion
                baseState.restorationIntensity = clipboard.restorationIntensity
                baseState.allowML = clipboard.allowML
            }
            if scope == .zones || scope == .both {
                baseState.zones = clipboard.zones
            }
            storeEditState(baseState, for: item.url, itemID: item.id)
            preparedCache.invalidate(for: item.url)
            if let gIdx = galleryItems.firstIndex(where: { $0.id == item.id }) {
                galleryItems[gIdx].preparationStatus = .unprepared
            }

            if item.id == activeItemID, let session {
                if scope == .settings || scope == .both {
                    self.profile = clipboard.profile
                    self.mode = clipboard.mode
                    self.settings = clipboard.settings
                    self.maskExpansion = clipboard.maskExpansion
                    self.restorationIntensity = clipboard.restorationIntensity
                    self.allowML = clipboard.allowML
                    self.detectBrightDust = clipboard.settings.dustLightDetection
                    self.detectDarkDust = clipboard.settings.dustDarkDetection
                }
                let gen = sessionGeneration
                Task { [weak self] in
                    guard let self else { return }
                    try? await session.applyEditState(baseState, replayDetectionAndEdits: true)
                    await self.refreshSessionOutputs(session: session, generation: gen)
                }
            }
        }
        statusMessage = LF("status.applied_settings", targets.count)
    }

    // MARK: - Single Export

    public func exportPanel() {
        guard let session, let item = activeItem else { return }
        let panel = NSSavePanel()
        let baseName = item.url.deletingPathExtension().lastPathComponent + "_cleaned"
        let fmt = activeExportRecipe.effectiveFormat
        let depth = activeExportRecipe.effectiveBitDepth
        panel.nameFieldStringValue = baseName + "." + fmt.fileExtension
        panel.allowedContentTypes = [fmt.utType]
        panel.canCreateDirectories = true

        if panel.runModal() == .OK, let destURL = panel.url {
            isProcessing = true
            statusMessage = L("status.exporting")
            let postAction = activeExportRecipe.postExportAction
            Task { [weak self] in
                guard let self else { return }
                defer { self.isProcessing = false }
                do {
                    try await session.export(to: destURL, format: fmt, bitDepth: depth)
                    self.statusMessage = L("status.ready")
                    if postAction == .revealInFinder {
                        NSWorkspace.shared.activateFileViewerSelecting([destURL])
                    }
                } catch {
                    self.lastErrorMessage = error.localizedDescription
                }
            }
        }
    }

    // MARK: - Export Recipes & Non-Blocking Export Queue

    public func loadExportRecipes() {
        let defaults = UserDefaults.standard
        var custom: [ExportRecipe] = []
        if let data = defaults.data(forKey: Self.recipesDefaultsKey),
           let decoded = try? JSONDecoder().decode([ExportRecipe].self, from: data) {
            custom = decoded.filter { !$0.isBuiltIn }
        }
        savedExportRecipes = ExportRecipe.builtInPresets + custom

        if let activeIDStr = defaults.string(forKey: Self.activeRecipeIDDefaultsKey),
           let activeID = UUID(uuidString: activeIDStr),
           let matched = savedExportRecipes.first(where: { $0.id == activeID }) {
            activeExportRecipe = matched
        } else {
            activeExportRecipe = ExportRecipe.tiff16LZW
        }
    }

    public func persistExportRecipes() {
        let defaults = UserDefaults.standard
        let custom = savedExportRecipes.filter { !$0.isBuiltIn }
        if let data = try? JSONEncoder().encode(custom) {
            defaults.set(data, forKey: Self.recipesDefaultsKey)
        }
        defaults.set(activeExportRecipe.id.uuidString, forKey: Self.activeRecipeIDDefaultsKey)
    }

    public func selectExportRecipe(_ recipe: ExportRecipe) {
        activeExportRecipe = recipe
        persistExportRecipes()
    }

    public func saveActiveRecipeAsNewPreset(name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        var copy = activeExportRecipe
        copy = ExportRecipe(
            id: UUID(),
            name: trimmed,
            format: copy.format,
            bitDepth: copy.bitDepth,
            jpegQuality: copy.jpegQuality,
            convertToSRGB: copy.convertToSRGB,
            destinationMode: copy.destinationMode,
            namingTemplate: copy.namingTemplate,
            collisionPolicy: copy.collisionPolicy,
            postExportAction: copy.postExportAction,
            isBuiltIn: false
        )
        savedExportRecipes.append(copy)
        activeExportRecipe = copy
        persistExportRecipes()
    }

    public func updateCustomRecipe(_ recipe: ExportRecipe) {
        guard !recipe.isBuiltIn,
              let idx = savedExportRecipes.firstIndex(where: { $0.id == recipe.id }) else {
            activeExportRecipe = recipe
            return
        }
        savedExportRecipes[idx] = recipe
        activeExportRecipe = recipe
        persistExportRecipes()
    }

    public func deleteExportRecipe(id: UUID) {
        guard let idx = savedExportRecipes.firstIndex(where: { $0.id == id }),
              !savedExportRecipes[idx].isBuiltIn else { return }
        savedExportRecipes.remove(at: idx)
        if activeExportRecipe.id == id {
            activeExportRecipe = savedExportRecipes.first ?? .tiff16LZW
        }
        persistExportRecipes()
    }

    public func toggleExportQueue() {
        if !isExportQueuePresented {
            presentBatchSheet()
        } else {
            isExportQueuePresented = false
        }
    }

    public func presentBatchSheet() {
        syncBatchItemsWithGallery()
        if batchOutputFolder == nil {
            if let firstURL = galleryItems.first?.url {
                batchOutputFolder = firstURL.deletingLastPathComponent().appendingPathComponent("DustGone_Output", isDirectory: true)
            } else if let pics = FileManager.default.urls(for: .picturesDirectory, in: .userDomainMask).first {
                batchOutputFolder = pics.appendingPathComponent("DustGone_Output", isDirectory: true)
            }
        }
        isExportQueuePresented = true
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

    public func chooseRecipeCustomFolder() -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        return panel.runModal() == .OK ? panel.url : nil
    }

    public func syncBatchItemsWithGallery() {
        let existingByGalleryID = Dictionary(uniqueKeysWithValues: batchItems.map { ($0.galleryItemID, $0) })
        batchItems = galleryItems.map { item in
            if var prev = existingByGalleryID[item.id] {
                prev.isIncluded = selectedGalleryIDs.contains(item.id) || item.isSelectedForBatch
                return prev
            }
            return BatchUIItem(
                galleryItemID: item.id,
                inputURL: item.url,
                isIncluded: selectedGalleryIDs.contains(item.id) || item.isSelectedForBatch
            )
        }
    }

    public func openFullAutoBatchExport() {
        batchFullAutoForUntouched = true
        syncBatchItemsWithGallery()
        isExportQueuePresented = true
    }

    private func hasExplicitUserEdits(_ state: ImageEditState?) -> Bool {
        guard let state else { return false }
        if !state.zones.isEmpty || !state.candidateOverrides.isEmpty || !state.manualActions.isEmpty { return true }
        if state.profile != .autoMaterial || state.mode != .automatic { return true }
        if abs(state.restorationIntensity - 1.0) > 0.01 || state.maskExpansion != 0 { return true }
        if abs(state.sampleDustSensitivityBoost) > 0.001 || state.allowML { return true }
        let base = MaterialProfile.autoMaterial.defaultSettings
        if abs(state.settings.sensitivity - base.sensitivity) > 0.01 ||
           abs(state.settings.hairSensitivity - base.hairSensitivity) > 0.01 ||
           state.settings.dustLightDetection != base.dustLightDetection ||
           state.settings.dustDarkDetection != base.dustDarkDetection {
            return true
        }
        return false
    }

    public func startRecipeBatch(scope: ExportQueueScope) {
        guard !isBatchRunning else { return }
        if isPreparingGallery { cancelGalleryPreparation() }
        syncBatchItemsWithGallery()

        let chosenUIItems: [BatchUIItem]
        switch scope {
        case .selected:
            chosenUIItems = batchItems.filter { item in
                selectedGalleryIDs.contains(item.galleryItemID) || item.isIncluded
            }
        case .edited:
            let editedIDs = Set(galleryItems.filter(\.hasEdits).map(\.id))
            chosenUIItems = batchItems.filter { editedIDs.contains($0.galleryItemID) }
        case .all:
            chosenUIItems = batchItems
        }
        guard !chosenUIItems.isEmpty else { return }

        let recipeSnapshot = activeExportRecipe
        let useFullAutoForUntouched = batchFullAutoForUntouched
        let currentProfile = useFullAutoForUntouched ? MaterialProfile.autoMaterial : profile
        let currentMode = useFullAutoForUntouched ? ProcessingMode.automatic : mode
        var fullAutoSettings = MaterialProfile.autoMaterial.defaultSettings
        fullAutoSettings.smartAutoForeground = true
        fullAutoSettings.autoIsolateOnOpen = false
        fullAutoSettings.autoIsolateSubject = false
        fullAutoSettings.autoDetectMaterialZones = false
        fullAutoSettings.useZoneMasking = true
        fullAutoSettings.detectorBackend = .hybrid
        let currentSettings = useFullAutoForUntouched ? fullAutoSettings : settings
        let currentOptions = useFullAutoForUntouched ? RestorationOptions(allowML: allowML) : currentRestorationOptions()
        let includeUncertain = batchIncludeUncertain
        let manager = batchManager
        let prepCache = preparedCache
        let memSessions: [String: RetouchSession] = {
            if let s = session, let url = activeItem?.url {
                return [url.standardizedFileURL.path: s]
            }
            return [:]
        }()

        cancelledQueueItemIDs.removeAll()
        isBatchRunning = true
        batchCompletedCount = 0
        batchTotalCount = chosenUIItems.count
        batchFailedCount = 0
        batchActiveWorkers = 0
        batchETASeconds = nil
        batchSummary = nil
        let startTime = CFAbsoluteTimeGetCurrent()
        batchStartTime = startTime

        for ui in chosenUIItems {
            if let idx = batchItems.firstIndex(where: { $0.id == ui.id }) {
                batchItems[idx].status = .pending
                batchItems[idx].errorMessage = nil
            }
            if let gIdx = galleryItems.firstIndex(where: { $0.id == ui.galleryItemID }) {
                galleryItems[gIdx].exportStatus = .pending
            }
        }

        batchTask = Task { [weak self] in
            guard let self else { return }
            await self.saveCurrentEditState()

            // Resolve per-item specs with active ExportRecipe & saved ImageEditState
            var specs: [BatchItemSpec] = []
            var reservedPaths = Set<String>()
            var specIDToUIID: [UUID: UUID] = [:]

            for (index, ui) in chosenUIItems.enumerated() {
                let rawState = self.editState(for: ui.inputURL)
                let state = (!useFullAutoForUntouched || self.hasExplicitUserEdits(rawState) || self.preparedCache.hasValidEntry(for: ui.inputURL)) ? rawState : nil
                let itemProfile = state?.profile ?? currentProfile
                do {
                    let res = try recipeSnapshot.resolveOutputURL(
                        for: ui.inputURL,
                        profile: itemProfile,
                        counter: index + 1,
                        reservedPaths: reservedPaths
                    )
                    reservedPaths.insert(res.outputURL.resolvingSymlinksInPath().standardizedFileURL.path)
                    let spec = BatchItemSpec(
                        id: ui.id,
                        inputURL: ui.inputURL,
                        outputURL: res.outputURL,
                        format: recipeSnapshot.effectiveFormat,
                        bitDepth: recipeSnapshot.effectiveBitDepth,
                        editState: state,
                        convertToSRGB: recipeSnapshot.convertToSRGB,
                        shouldSkip: res.shouldSkip
                    )
                    specs.append(spec)
                    specIDToUIID[spec.id] = ui.id
                } catch {
                    if let idx = self.batchItems.firstIndex(where: { $0.id == ui.id }) {
                        self.batchItems[idx].status = .failed
                        self.batchItems[idx].errorMessage = error.localizedDescription
                    }
                    self.batchFailedCount += 1
                    self.batchCompletedCount += 1
                }
            }

            let summary = await manager.processBatch(
                items: specs,
                profile: currentProfile,
                mode: currentMode,
                settings: currentSettings,
                restorationOptions: currentOptions,
                requestedMaxConcurrency: nil,
                includeUncertainInBatch: includeUncertain,
                preparedCache: prepCache,
                inMemorySessionsByPath: memSessions,
                onStatus: { [weak self] itemID, status, result in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        if let idx = self.batchItems.firstIndex(where: { $0.id == itemID }) {
                            self.batchItems[idx].status = status
                            let gID = self.batchItems[idx].galleryItemID
                            if let gIdx = self.galleryItems.firstIndex(where: { $0.id == gID }) {
                                self.galleryItems[gIdx].exportStatus = status
                            }
                            if let result {
                                self.batchItems[idx].outputURL = URL(fileURLWithPath: result.outputPath)
                                self.batchItems[idx].detectedCount = result.detectedCount
                                self.batchItems[idx].appliedCount = result.appliedCount
                                self.batchItems[idx].elapsedSeconds = result.elapsedSeconds
                                self.batchItems[idx].errorMessage = result.errorMessage
                                self.batchItems[idx].skipped = result.skipped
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
                        if progress.completedCount > 0, let st = self.batchStartTime {
                            let elapsed = CFAbsoluteTimeGetCurrent() - st
                            let remaining = max(0, progress.totalCount - progress.completedCount)
                            self.batchETASeconds = (elapsed / Double(progress.completedCount)) * Double(remaining)
                        }
                    }
                }
            )

            self.batchSummary = summary
            self.isBatchRunning = false
            self.batchETASeconds = nil
            self.persistExportRecipes()

            if recipeSnapshot.postExportAction == .revealInFinder {
                let exportedURLs = summary.items
                    .filter { $0.status == .completed && !$0.skipped }
                    .map { URL(fileURLWithPath: $0.outputPath) }
                    .filter { FileManager.default.fileExists(atPath: $0.path) }
                if !exportedURLs.isEmpty {
                    NSWorkspace.shared.activateFileViewerSelecting(exportedURLs)
                }
            }
        }
    }

    public func startBatch(selectedOnly: Bool) {
        guard !isBatchRunning else { return }
        if isPreparingGallery { cancelGalleryPreparation() }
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
                bitDepth: formatOpt.bitDepth,
                editState: editState(for: item.inputURL)
            )
        }

        isBatchRunning = true
        batchCompletedCount = 0
        batchTotalCount = specs.count
        batchFailedCount = 0
        batchActiveWorkers = 0
        batchETASeconds = nil
        batchSummary = nil
        batchStartTime = CFAbsoluteTimeGetCurrent()

        let currentProfile = profile
        let currentMode = mode
        let currentSettings = settings
        let currentOptions = currentRestorationOptions()
        let includeUncertain = batchIncludeUncertain
        let manager = batchManager
        let prepCache = preparedCache
        let memSessions: [String: RetouchSession] = {
            if let s = session, let url = activeItem?.url {
                return [url.standardizedFileURL.path: s]
            }
            return [:]
        }()

        batchTask = Task { [weak self] in
            guard let self else { return }
            await self.saveCurrentEditState()
            let summary = await manager.processBatch(
                items: specs,
                profile: currentProfile,
                mode: currentMode,
                settings: currentSettings,
                restorationOptions: currentOptions,
                requestedMaxConcurrency: nil,
                includeUncertainInBatch: includeUncertain,
                preparedCache: prepCache,
                inMemorySessionsByPath: memSessions,
                onStatus: { [weak self] itemID, status, result in
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        if let idx = self.batchItems.firstIndex(where: { $0.id == itemID }) {
                            self.batchItems[idx].status = status
                            let gID = self.batchItems[idx].galleryItemID
                            if let gIdx = self.galleryItems.firstIndex(where: { $0.id == gID }) {
                                self.galleryItems[gIdx].exportStatus = status
                            }
                            if let result {
                                self.batchItems[idx].outputURL = URL(fileURLWithPath: result.outputPath)
                                self.batchItems[idx].detectedCount = result.detectedCount
                                self.batchItems[idx].appliedCount = result.appliedCount
                                self.batchItems[idx].elapsedSeconds = result.elapsedSeconds
                                self.batchItems[idx].errorMessage = result.errorMessage
                                self.batchItems[idx].skipped = result.skipped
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
                        if progress.completedCount > 0, let st = self.batchStartTime {
                            let elapsed = CFAbsoluteTimeGetCurrent() - st
                            let remaining = max(0, progress.totalCount - progress.completedCount)
                            self.batchETASeconds = (elapsed / Double(progress.completedCount)) * Double(remaining)
                        }
                    }
                }
            )
            self.batchSummary = summary
            self.isBatchRunning = false
            self.batchETASeconds = nil
        }
    }

    public func cancelBatch() {
        batchManager.requestCancellation()
        batchTask?.cancel()
    }

    public func cancelQueueItem(id: UUID) {
        guard let idx = batchItems.firstIndex(where: { $0.id == id }) else { return }
        if batchItems[idx].status == .pending || batchItems[idx].status == .processing {
            cancelledQueueItemIDs.insert(id)
            batchItems[idx].status = .cancelled
            batchItems[idx].errorMessage = "Cancelled"
            let gID = batchItems[idx].galleryItemID
            if let gIdx = galleryItems.firstIndex(where: { $0.id == gID }) {
                galleryItems[gIdx].exportStatus = .cancelled
            }
            if isBatchRunning && batchItems.allSatisfy({ $0.status != .pending }) {
                cancelBatch()
            }
        }
    }

    public func retryQueueItem(id: UUID) {
        guard !isBatchRunning,
              let idx = batchItems.firstIndex(where: { $0.id == id }) else { return }
        let ui = batchItems[idx]
        let recipeSnapshot = activeExportRecipe
        let currentProfile = profile
        let currentMode = mode
        let currentSettings = settings
        let currentOptions = currentRestorationOptions()
        let includeUncertain = batchIncludeUncertain
        let manager = batchManager
        let state = editState(for: ui.inputURL)

        batchItems[idx].status = .processing
        batchItems[idx].errorMessage = nil
        isBatchRunning = true
        batchTotalCount = 1
        batchCompletedCount = 0
        batchFailedCount = 0

        batchTask = Task { [weak self] in
            guard let self else { return }
            let summary = await manager.processBatch(
                items: [(inputURL: ui.inputURL, editState: state)],
                recipe: recipeSnapshot,
                profile: state?.profile ?? currentProfile,
                mode: state?.mode ?? currentMode,
                settings: state?.settings ?? currentSettings,
                restorationOptions: currentOptions,
                includeUncertainInBatch: includeUncertain,
                onStatus: { [weak self] _, status, result in
                    Task { @MainActor [weak self] in
                        guard let self,
                              let rowIdx = self.batchItems.firstIndex(where: { $0.id == id }) else { return }
                        self.batchItems[rowIdx].status = status
                        if let result {
                            self.batchItems[rowIdx].outputURL = URL(fileURLWithPath: result.outputPath)
                            self.batchItems[rowIdx].detectedCount = result.detectedCount
                            self.batchItems[rowIdx].appliedCount = result.appliedCount
                            self.batchItems[rowIdx].elapsedSeconds = result.elapsedSeconds
                            self.batchItems[rowIdx].errorMessage = result.errorMessage
                            self.batchItems[rowIdx].skipped = result.skipped
                        }
                    }
                }
            )
            self.batchSummary = summary
            self.batchCompletedCount = 1
            self.batchFailedCount = summary.failedCount
            self.isBatchRunning = false
        }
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
