import AppKit
import CoreGraphics
import DustGoneCore
import SwiftUI

public struct PhotoCanvasNSView: NSViewRepresentable {
    @MainActor public static var debugUpdateNSViewCount: Int = 0
    @Bindable var viewModel: AppViewModel

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public func makeNSView(context: Context) -> PhotoCanvasAppKitView {
        let view = PhotoCanvasAppKitView()
        view.coordinator = context.coordinator
        context.coordinator.attachCallbacks(to: view)
        return view
    }

    public func updateNSView(_ nsView: PhotoCanvasAppKitView, context: Context) {
        Self.debugUpdateNSViewCount += 1
        context.coordinator.viewModel = viewModel
        context.coordinator.attachCallbacks(to: nsView)

        var visualChanged = false
        if nsView.resultImage !== viewModel.previewResultCGImage {
            nsView.resultImage = viewModel.previewResultCGImage
            visualChanged = true
        }
        if nsView.originalImage !== viewModel.previewOriginalCGImage {
            nsView.originalImage = viewModel.previewOriginalCGImage
            visualChanged = true
        }
        if nsView.spotCheckResultImage !== viewModel.previewSpotCheckResultCGImage {
            nsView.spotCheckResultImage = viewModel.previewSpotCheckResultCGImage
            visualChanged = true
        }
        if nsView.spotCheckOriginalImage !== viewModel.previewSpotCheckOriginalCGImage {
            nsView.spotCheckOriginalImage = viewModel.previewSpotCheckOriginalCGImage
            visualChanged = true
        }
        if nsView.isSpotCheckEnabled != viewModel.isSpotCheckEnabled {
            nsView.isSpotCheckEnabled = viewModel.isSpotCheckEnabled
            visualChanged = true
        }
        if nsView.isHoldingBeforePreview != viewModel.isHoldingBeforePreview {
            nsView.isHoldingBeforePreview = viewModel.isHoldingBeforePreview
            visualChanged = true
        }
        let nextW = viewModel.snapshot?.width ?? viewModel.previewResultCGImage?.width ?? 0
        let nextH = viewModel.snapshot?.height ?? viewModel.previewResultCGImage?.height ?? 0
        if nsView.imagePixelWidth != nextW {
            nsView.imagePixelWidth = nextW
            visualChanged = true
        }
        if nsView.imagePixelHeight != nextH {
            nsView.imagePixelHeight = nextH
            visualChanged = true
        }
        if nsView.viewMode != viewModel.viewMode {
            nsView.viewMode = viewModel.viewMode
            visualChanged = true
        }
        if nsView.activeTool != viewModel.activeTool {
            nsView.activeTool = viewModel.activeTool
            visualChanged = true
        }
        if nsView.processingMode != viewModel.mode {
            nsView.processingMode = viewModel.mode
            visualChanged = true
        }
        if abs(nsView.splitPosition - viewModel.splitPosition) > 0.0001 {
            nsView.splitPosition = viewModel.splitPosition
            visualChanged = true
        }
        if abs(nsView.brushRadius - viewModel.brushRadius) > 0.01 {
            nsView.brushRadius = viewModel.brushRadius
            visualChanged = true
        }
        if nsView.zoomMode != viewModel.zoomMode {
            nsView.zoomMode = viewModel.zoomMode
            visualChanged = true
        }
        let clampedPan = nsView.clampedPanOffset(viewModel.panOffset)
        if abs(nsView.panOffset.width - clampedPan.width) > 0.01 || abs(nsView.panOffset.height - clampedPan.height) > 0.01 {
            nsView.panOffset = clampedPan
            visualChanged = true
        }
        if nsView.showPixelGrid != viewModel.showPixelGridAtHighZoom {
            nsView.showPixelGrid = viewModel.showPixelGridAtHighZoom
            visualChanged = true
        }
        if nsView.candidates != viewModel.candidates {
            nsView.candidates = viewModel.candidates
            visualChanged = true
        }
        if nsView.selectedCandidateID != viewModel.selectedCandidateID {
            nsView.selectedCandidateID = viewModel.selectedCandidateID
            visualChanged = true
        }
        if nsView.manualBrushMask != viewModel.manualBrushMask {
            nsView.manualBrushMask = viewModel.manualBrushMask
            visualChanged = true
        }
        if nsView.manualEraserMask != viewModel.manualEraserMask {
            nsView.manualEraserMask = viewModel.manualEraserMask
            visualChanged = true
        }
        if nsView.mergedMask != viewModel.mergedMask {
            nsView.mergedMask = viewModel.mergedMask
            visualChanged = true
        }
        if nsView.zones != viewModel.zones {
            nsView.zones = viewModel.zones
            visualChanged = true
        }
        if nsView.showZoneOverlay != viewModel.showZoneOverlay {
            nsView.showZoneOverlay = viewModel.showZoneOverlay
            visualChanged = true
        }
        if nsView.useZoneMasking != viewModel.settings.useZoneMasking {
            nsView.useZoneMasking = viewModel.settings.useZoneMasking
            visualChanged = true
        }
        if nsView.selectedZoneID != viewModel.selectedZoneID {
            nsView.selectedZoneID = viewModel.selectedZoneID
            visualChanged = true
        }
        if abs(nsView.autoBrushRadius - viewModel.autoBrushRadius) > 0.01 {
            nsView.autoBrushRadius = viewModel.autoBrushRadius
            visualChanged = true
        }
        let nextHalo = viewModel.settings.haloRefinementStrength > 0.01
        if nsView.haloRefinementEnabled != nextHalo {
            nsView.haloRefinementEnabled = nextHalo
            visualChanged = true
        }
        let nextBefore = L("split.before")
        let nextAfter = L("split.after")
        if nsView.beforeBadgeTitle != nextBefore {
            nsView.beforeBadgeTitle = nextBefore
            visualChanged = true
        }
        if nsView.afterBadgeTitle != nextAfter {
            nsView.afterBadgeTitle = nextAfter
            visualChanged = true
        }

        if let focusID = viewModel.focusRequestID,
           (focusID != context.coordinator.lastHandledFocusID || viewModel.focusRequestSeq != context.coordinator.lastHandledFocusSeq) {
            context.coordinator.lastHandledFocusID = focusID
            context.coordinator.lastHandledFocusSeq = viewModel.focusRequestSeq
            if let cand = viewModel.candidates.first(where: { $0.id == focusID }) {
                nsView.focus(on: cand.bounds)
                visualChanged = true
            }
        }

        nsView.recomputeMetricsAndOverlay()
        if visualChanged {
            nsView.needsDisplay = true
        }
    }

    public func makeCoordinator() -> Coordinator {
        Coordinator(viewModel: viewModel)
    }

    @MainActor
    public final class Coordinator {
        var viewModel: AppViewModel
        var lastHandledFocusID: UUID?
        var lastHandledFocusSeq: Int = 0
        var lastReportedZoomMode: ZoomMode?
        var lastReportedEffectiveZoom: CGFloat = -1
        var lastReportedFitZoom: CGFloat = -1

        init(viewModel: AppViewModel) {
            self.viewModel = viewModel
        }

        func attachCallbacks(to view: PhotoCanvasAppKitView) {
            view.onZoomChanged = { [weak self] mode, effective, fit in
                guard let self else { return }
                if self.lastReportedZoomMode == mode,
                   abs(self.lastReportedEffectiveZoom - effective) <= 0.001,
                   abs(self.lastReportedFitZoom - fit) <= 0.001 {
                    return
                }
                self.lastReportedZoomMode = mode
                self.lastReportedEffectiveZoom = effective
                self.lastReportedFitZoom = fit
                self.viewModel.updateZoomMetricsIfChanged(mode: mode, effective: effective, fit: fit)
            }
            view.onPanChanged = { [weak self] newPan in
                self?.viewModel.panOffset = newPan
            }
            view.onSplitPositionChanged = { [weak self] pos in
                self?.viewModel.splitPosition = pos
            }
            view.onBrushStroke = { [weak self] points in
                self?.viewModel.applyBrushStroke(points: points)
            }
            view.onEraserStroke = { [weak self] points in
                self?.viewModel.applyEraserStroke(points: points)
            }
            view.onSpotHeal = { [weak self] pt in
                self?.viewModel.applySpotHeal(at: pt)
            }
            view.onSmudgeSpot = { [weak self] pt in
                self?.viewModel.applySmartSmudgeSpot(at: pt)
            }
            view.onHairTrace = { [weak self] points in
                self?.viewModel.applyHairTrace(guidePoints: points)
            }
            view.onAutoBrushStroke = { [weak self] points, kind, isSubtract in
                self?.viewModel.applyAutoBrushStroke(points: points, kind: kind, isSubtract: isSubtract)
            }
            view.onSAM2Click = { [weak self] point, isForeground in
                self?.viewModel.segmentAtPointSAM2(at: point, isForeground: isForeground)
            }
            view.onSampleDust = { [weak self] point in
                self?.viewModel.sampleDust(at: point)
            }
            view.onToggleCandidate = { [weak self] id in
                self?.viewModel.toggleCandidate(id: id)
            }
            view.onFilesDropped = { [weak self] urls in
                self?.viewModel.openURLs(urls)
            }
        }
    }
}

// MARK: - Custom AppKit Canvas View

public final class PhotoCanvasAppKitView: NSView {
    weak var coordinator: PhotoCanvasNSView.Coordinator?

    // Data Inputs
    var resultImage: CGImage? {
        didSet {
            if resultImage !== oldValue {
                invalidateHighResTiles()
                needsDisplay = true
            }
        }
    }
    var originalImage: CGImage? {
        didSet {
            if originalImage !== oldValue {
                invalidateHighResTiles()
                needsDisplay = true
            }
        }
    }
    var spotCheckResultImage: CGImage? {
        didSet {
            if spotCheckResultImage !== oldValue {
                needsDisplay = true
            }
        }
    }
    var spotCheckOriginalImage: CGImage? {
        didSet {
            if spotCheckOriginalImage !== oldValue {
                needsDisplay = true
            }
        }
    }
    var isSpotCheckEnabled: Bool = false {
        didSet {
            if isSpotCheckEnabled != oldValue {
                needsDisplay = true
            }
        }
    }
    var isHoldingBeforePreview: Bool = false {
        didSet {
            if isHoldingBeforePreview != oldValue {
                needsDisplay = true
            }
        }
    }
    var imagePixelWidth: Int = 0
    var imagePixelHeight: Int = 0
    var viewMode: CanvasViewMode = .result {
        didSet {
            updatePulseTimerState()
            needsDisplay = true
        }
    }
    var activeTool: WorkspaceTool = .panInspect
    var processingMode: ProcessingMode = .automatic {
        didSet { updatePulseTimerState() }
    }
    var splitPosition: Double = 0.5
    var brushRadius: Float = 8.0
    var zoomMode: ZoomMode = .fit
    var panOffset: CGSize = .zero
    var showPixelGrid: Bool = true
    var candidates: [DefectCandidate] = [] {
        didSet {
            updatePulseTimerState()
            maskOverlayDirty = true
        }
    }
    var selectedCandidateID: UUID? {
        didSet {
            if selectedCandidateID != oldValue {
                updatePulseTimerState()
                needsDisplay = true
            }
        }
    }
    var manualBrushMask: BitMask? { didSet { maskOverlayDirty = true } }
    var manualEraserMask: BitMask? { didSet { maskOverlayDirty = true } }
    var mergedMask: BitMask? { didSet { maskOverlayDirty = true } }
    var zones: [RetouchZone] = [] {
        didSet {
            if zones != oldValue { zoneOverlayDirty = true }
        }
    }
    var showZoneOverlay: Bool = false {
        didSet {
            if showZoneOverlay != oldValue {
                if !showZoneOverlay {
                    zoneOverlayTask?.cancel()
                    cachedZoneOverlayImage = nil
                }
                zoneOverlayDirty = showZoneOverlay
                needsDisplay = true
            }
        }
    }
    var useZoneMasking: Bool = true {
        didSet {
            if useZoneMasking != oldValue { zoneOverlayDirty = true }
        }
    }
    var selectedZoneID: UUID? {
        didSet {
            if selectedZoneID != oldValue { zoneOverlayDirty = true }
        }
    }
    public var effectiveShowsZoneOverlayForTesting: Bool {
        showZoneOverlay && viewMode != .splitBeforeAfter && viewMode != .original && !isHoldingBeforePreview
    }

    public func currentSplitDividerXForTesting() -> CGFloat {
        let imgRect = imageDisplayRect()
        let refRect = splitReferenceRect(for: imgRect)
        let clampedSplit = max(0.0, min(1.0, splitPosition))
        return refRect.minX + refRect.width * CGFloat(clampedSplit)
    }
    var autoBrushRadius: Float = 24.0
    var haloRefinementEnabled: Bool = true {
        didSet {
            if oldValue != haloRefinementEnabled { maskOverlayDirty = true }
        }
    }
    var beforeBadgeTitle: String = "BEFORE"
    var afterBadgeTitle: String = "AFTER"

    // Callbacks
    var onZoomChanged: ((ZoomMode, CGFloat, CGFloat) -> Void)?
    var onPanChanged: ((CGSize) -> Void)?
    var onSplitPositionChanged: ((Double) -> Void)?
    var onBrushStroke: (([MaskPoint]) -> Void)?
    var onEraserStroke: (([MaskPoint]) -> Void)?
    var onSpotHeal: ((MaskPoint) -> Void)?
    var onSmudgeSpot: ((MaskPoint) -> Void)?
    var onHairTrace: (([MaskPoint]) -> Void)?
    var onAutoBrushStroke: (([MaskPoint], ZoneKind, Bool) -> Void)?
    var onSAM2Click: ((MaskPoint, Bool) -> Void)?
    var onSampleDust: ((MaskPoint) -> Void)?
    var onToggleCandidate: ((UUID) -> Void)?
    var onFilesDropped: (([URL]) -> Void)?

    // Internal Interaction State
    private var isSpacebarDown: Bool = false
    private var isDraggingSplitHandle: Bool = false
    private var isPanDragging: Bool = false
    private var lastDragPoint: CGPoint = .zero
    private var activeStrokeImagePoints: [MaskPoint] = []
    private var hoverViewPoint: CGPoint?
    private var trackingArea: NSTrackingArea?
    nonisolated(unsafe) private var keyMonitor: Any?

    // Cached Mask & Zone Overlay CGImages
    private var cachedMaskOverlayImage: CGImage?
    private var maskOverlayDirty: Bool = true
    private var cachedZoneOverlayImage: CGImage?
    private var zoneOverlayDirty: Bool = false
    private var zoneOverlayTask: Task<Void, Never>?
    private var zoneOverlayGeneration: UInt64 = 0

    // Pulsing animation for uncertain defects in Semi-Auto mode
    nonisolated(unsafe) private var pulseTimer: Timer?
    private var pulsePhase: Double = 0.0
    nonisolated(unsafe) private var notificationObservers: [NSObjectProtocol] = []

    // Cached zoom metrics to prevent redundant SwiftUI @Observable mutations
    private var lastReportedZoomMode: ZoomMode?
    private var lastReportedEffectiveZoom: CGFloat = -1
    private var lastReportedFitZoom: CGFloat = -1

    // Optional high-res tile cache for >3200px images zoomed >= 1.5x
    private var highResTileImage: CGImage?
    private var highResTileOriginalImage: CGImage?
    private var highResTileRect: PixelRect = .zero
    private var highResTileTask: Task<Void, Never>?

    public override var isFlipped: Bool { true }
    public override var acceptsFirstResponder: Bool { true }

    public override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        commonInit()
    }

    public required init?(coder: NSCoder) {
        super.init(coder: coder)
        commonInit()
    }

    deinit {
        pulseTimer?.invalidate()
        zoneOverlayTask?.cancel()
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
        }
        for observer in notificationObservers {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    private func commonInit() {
        wantsLayer = true
        clipsToBounds = true
        layer?.masksToBounds = true
        registerForDraggedTypes([.fileURL])
        let nc = NotificationCenter.default
        notificationObservers.append(nc.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in self?.updatePulseTimerState() }
        })
        notificationObservers.append(nc.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in self?.updatePulseTimerState() }
        })
        notificationObservers.append(nc.addObserver(forName: NSWindow.didChangeOcclusionStateNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.updatePulseTimerState()
            }
        })
        notificationObservers.append(nc.addObserver(forName: NSWindow.willCloseNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.updatePulseTimerState()
            }
        })
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
            guard let self, event.window === self.window else { return event }
            if Self.isTextInputFirstResponder(in: event.window) {
                return event
            }
            if event.keyCode == 49 { // Spacebar
                let down = (event.type == .keyDown)
                if self.isSpacebarDown != down {
                    self.isSpacebarDown = down
                    self.window?.invalidateCursorRects(for: self)
                    self.needsDisplay = true
                }
                return nil
            }
            return event
        }
    }

    private static func isTextInputFirstResponder(in window: NSWindow?) -> Bool {
        guard let responder = window?.firstResponder else { return false }
        return responder is NSTextView || responder is NSTextField
    }

    private func invalidateHighResTiles() {
        highResTileTask?.cancel()
        highResTileImage = nil
        highResTileOriginalImage = nil
        highResTileRect = .zero
    }

    private var hasUncertainOrSelectedOverlay: Bool {
        viewMode == .maskOverlay && (candidates.contains(where: { $0.tier == .uncertain }) || selectedCandidateID != nil)
    }

    private var shouldRunPulseTimer: Bool {
        hasUncertainOrSelectedOverlay && (window?.isVisible == true) && NSApp.isActive
    }

    private func stopPulseTimer() {
        if let timer = pulseTimer {
            timer.invalidate()
            pulseTimer = nil
        }
    }

    private func updatePulseTimerState() {
        if shouldRunPulseTimer && pulseTimer == nil {
            pulseTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 20.0, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if !self.shouldRunPulseTimer {
                        self.stopPulseTimer()
                        return
                    }
                    self.pulsePhase += 0.18
                    self.needsDisplay = true
                }
            }
        } else if !shouldRunPulseTimer {
            stopPulseTimer()
        }
    }

    public override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        updatePulseTimerState()
    }

    public override func viewDidHide() {
        super.viewDidHide()
        stopPulseTimer()
    }

    public override func viewDidUnhide() {
        super.viewDidUnhide()
        updatePulseTimerState()
    }

    public override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingArea {
            removeTrackingArea(existing)
        }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.activeInKeyWindow, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(area)
        trackingArea = area
    }

    public override func resetCursorRects() {
        discardCursorRects()
        if isDraggingSplitHandle {
            addCursorRect(bounds, cursor: .resizeLeftRight)
        } else if isSpacebarDown || isPanDragging {
            addCursorRect(bounds, cursor: isPanDragging ? .closedHand : .openHand)
        } else if viewMode == .splitBeforeAfter, let pt = hoverViewPoint, isNearSplitDivider(pt) {
            addCursorRect(bounds, cursor: .resizeLeftRight)
        } else if activeTool == .panInspect {
            addCursorRect(bounds, cursor: .arrow)
        } else {
            addCursorRect(bounds, cursor: .crosshair)
        }
    }

    public override func layout() {
        super.layout()
        clipsToBounds = true
        layer?.masksToBounds = true
        panOffset = clampedPanOffset(panOffset)
        recomputeMetricsAndOverlay()
    }

    func recomputeMetricsAndOverlay() {
        let fit = computeFitScale()
        let eff = computeEffectiveScale(fitScale: fit)
        if lastReportedZoomMode != zoomMode ||
           abs(eff - lastReportedEffectiveZoom) > 0.001 ||
           abs(fit - lastReportedFitZoom) > 0.001 {
            lastReportedZoomMode = zoomMode
            lastReportedEffectiveZoom = eff
            lastReportedFitZoom = fit
            let modeSnapshot = zoomMode
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.onZoomChanged?(modeSnapshot, eff, fit)
            }
        }
        if viewMode == .maskOverlay && maskOverlayDirty {
            rebuildMaskOverlayImage()
        }
        if zoneOverlayDirty {
            scheduleZoneOverlayRebuild()
        }
    }

    private func scheduleZoneOverlayRebuild() {
        zoneOverlayDirty = false
        zoneOverlayTask?.cancel()
        zoneOverlayGeneration &+= 1
        let gen = zoneOverlayGeneration

        guard showZoneOverlay, !zones.isEmpty, imagePixelWidth > 0, imagePixelHeight > 0 else {
            cachedZoneOverlayImage = nil
            return
        }

        let currentZones = zones
        let maskingEnabled = useZoneMasking
        let selZoneID = selectedZoneID
        let imgW = imagePixelWidth
        let imgH = imagePixelHeight

        zoneOverlayTask = Task.detached(priority: .userInitiated) { [weak self] in
            let maxDim = 1100
            let scale = min(1.0, Double(maxDim) / Double(max(imgW, imgH)))
            let ovW = max(1, Int((Double(imgW) * scale).rounded()))
            let ovH = max(1, Int((Double(imgH) * scale).rounded()))
            var state = [UInt8](repeating: 0, count: ovW * ovH)

            let protectZones = currentZones.filter { $0.enabled && $0.kind == .protect }
            let primaryZones = currentZones.filter {
                $0.enabled && ($0.kind == .subjectAuto || $0.kind == .autoBrush || $0.kind == .manualZone)
            }
            let materialZones = currentZones.filter {
                $0.enabled && ($0.kind == .materialFDM || $0.kind == .materialPlastic || $0.kind == .materialGlass)
            }
            let inclusionZones = primaryZones.isEmpty ? materialZones : primaryZones
            let selectedZone = selZoneID.flatMap { id in currentZones.first(where: { $0.id == id && $0.enabled }) }

            // 1 = active inclusion, 2 = protect, 3 = selected inclusion/material highlight
            for dy in 0..<ovH {
                if Task.isCancelled { return }
                let sy = min(imgH - 1, (dy * imgH) / ovH)
                let rowBase = dy * ovW
                for dx in 0..<ovW {
                    let sx = min(imgW - 1, (dx * imgW) / ovW)
                    var isProtect = false
                    for pz in protectZones where pz.contains(x: sx, y: sy) {
                        isProtect = true
                        break
                    }
                    if isProtect {
                        state[rowBase + dx] = 2
                        continue
                    }

                    if let sel = selectedZone, sel.kind != .protect, sel.contains(x: sx, y: sy) {
                        state[rowBase + dx] = 3
                        continue
                    }

                    if maskingEnabled {
                        for iz in inclusionZones where iz.contains(x: sx, y: sy) {
                            state[rowBase + dx] = 1
                            break
                        }
                    }
                }
            }

            if Task.isCancelled { return }

            var rgba = [UInt8](repeating: 0, count: ovW * ovH * 4)
            for dy in 0..<ovH {
                let rowBase = dy * ovW
                for dx in 0..<ovW {
                    let s = state[rowBase + dx]
                    guard s != 0 else { continue }
                    let idx = (rowBase + dx) * 4
                    let left = dx > 0 ? state[rowBase + dx - 1] : 0
                    let right = dx + 1 < ovW ? state[rowBase + dx + 1] : 0
                    let up = dy > 0 ? state[rowBase - ovW + dx] : 0
                    let down = dy + 1 < ovH ? state[rowBase + ovW + dx] : 0
                    let isEdge = (left != s || right != s || up != s || down != s)

                    switch s {
                    case 1: // Subtle teal/green inclusion zone
                        if isEdge {
                            rgba[idx] = 44; rgba[idx + 1] = 228; rgba[idx + 2] = 190; rgba[idx + 3] = 212
                        } else {
                            rgba[idx] = 32; rgba[idx + 1] = 196; rgba[idx + 2] = 164; rgba[idx + 3] = 48
                        }
                    case 2: // Ruby protect mask
                        if isEdge {
                            rgba[idx] = 255; rgba[idx + 1] = 90; rgba[idx + 2] = 122; rgba[idx + 3] = 230
                        } else {
                            rgba[idx] = 232; rgba[idx + 1] = 52; rgba[idx + 2] = 88; rgba[idx + 3] = 68
                        }
                    case 3: // Highlighted selected zone
                        if isEdge {
                            rgba[idx] = 86; rgba[idx + 1] = 245; rgba[idx + 2] = 205; rgba[idx + 3] = 238
                        } else {
                            rgba[idx] = 52; rgba[idx + 1] = 216; rgba[idx + 2] = 178; rgba[idx + 3] = 74
                        }
                    default:
                        break
                    }
                }
            }

            let data = Data(rgba)
            let cgImg: CGImage?
            if let provider = CGDataProvider(data: data as CFData),
               let cs = CGColorSpace(name: CGColorSpace.sRGB) {
                cgImg = CGImage(
                    width: ovW,
                    height: ovH,
                    bitsPerComponent: 8,
                    bitsPerPixel: 32,
                    bytesPerRow: ovW * 4,
                    space: cs,
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                    provider: provider,
                    decode: nil,
                    shouldInterpolate: false,
                    intent: .defaultIntent
                )
            } else {
                cgImg = nil
            }

            await MainActor.run { [weak self] in
                guard let self, self.zoneOverlayGeneration == gen else { return }
                self.cachedZoneOverlayImage = cgImg
                self.needsDisplay = true
            }
        }
    }

    func focus(on rect: PixelRect) {
        guard imagePixelWidth > 0, imagePixelHeight > 0 else { return }
        let fit = computeFitScale()
        let currentEff = computeEffectiveScale(fitScale: fit)
        let targetScale = max(currentEff, min(4.0, max(2.0, fit * 2.5)))
        let cx = CGFloat(rect.x) + CGFloat(rect.width) * 0.5
        let cy = CGFloat(rect.y) + CGFloat(rect.height) * 0.5
        let imgCenterX = CGFloat(imagePixelWidth) * 0.5
        let imgCenterY = CGFloat(imagePixelHeight) * 0.5
        let rawPan = CGSize(
            width: (imgCenterX - cx) * targetScale,
            height: (imgCenterY - cy) * targetScale
        )
        zoomMode = .custom(targetScale)
        let newPan = clampedPanOffset(rawPan, scale: targetScale)
        panOffset = newPan
        lastReportedZoomMode = zoomMode
        lastReportedEffectiveZoom = targetScale
        lastReportedFitZoom = fit
        onZoomChanged?(.custom(targetScale), targetScale, fit)
        onPanChanged?(newPan)
        needsDisplay = true
    }

    func clampedPanOffset(_ proposed: CGSize, scale overrideScale: CGFloat? = nil) -> CGSize {
        guard imagePixelWidth > 0, imagePixelHeight > 0, bounds.width > 0, bounds.height > 0 else {
            return .zero
        }
        if case .fit = zoomMode, overrideScale == nil {
            return .zero
        }
        let s = overrideScale ?? computeEffectiveScale()
        let drawW = CGFloat(imagePixelWidth) * s
        let drawH = CGFloat(imagePixelHeight) * s

        let maxPanX: CGFloat = drawW > bounds.width
            ? (drawW - bounds.width) * 0.5 + min(32.0, bounds.width * 0.08)
            : max(0.0, (bounds.width - drawW) * 0.5)
        let maxPanY: CGFloat = drawH > bounds.height
            ? (drawH - bounds.height) * 0.5 + min(32.0, bounds.height * 0.08)
            : max(0.0, (bounds.height - drawH) * 0.5)

        return CGSize(
            width: min(max(proposed.width, -maxPanX), maxPanX),
            height: min(max(proposed.height, -maxPanY), maxPanY)
        )
    }

    // MARK: - Coordinate Geometry

    private func computeFitScale() -> CGFloat {
        guard imagePixelWidth > 0, imagePixelHeight > 0, bounds.width > 40, bounds.height > 40 else {
            return 1.0
        }
        let availW = max(1.0, bounds.width - 48.0)
        let availH = max(1.0, bounds.height - 48.0)
        return min(availW / CGFloat(imagePixelWidth), availH / CGFloat(imagePixelHeight))
    }

    private func computeEffectiveScale(fitScale: CGFloat? = nil) -> CGFloat {
        switch zoomMode {
        case .fit:
            return fitScale ?? computeFitScale()
        case .custom(let z):
            return max(0.05, min(8.0, z))
        }
    }

    private func splitReferenceRect(for imgRect: CGRect) -> CGRect {
        let vis = imgRect.intersection(bounds)
        return vis.width > 20 ? vis : imgRect
    }

    private func isNearSplitDivider(_ pt: CGPoint) -> Bool {
        guard viewMode == .splitBeforeAfter else { return false }
        let imgRect = imageDisplayRect()
        let refRect = splitReferenceRect(for: imgRect)
        guard !refRect.isEmpty else { return false }
        let splitX = refRect.minX + refRect.width * CGFloat(max(0.0, min(1.0, splitPosition)))
        return abs(pt.x - splitX) <= 24.0
    }

    private func imageDisplayRect() -> CGRect {
        guard imagePixelWidth > 0, imagePixelHeight > 0 else { return .zero }
        let scale = computeEffectiveScale()
        let drawW = CGFloat(imagePixelWidth) * scale
        let drawH = CGFloat(imagePixelHeight) * scale
        let originX = (bounds.width - drawW) * 0.5 + panOffset.width
        let originY = (bounds.height - drawH) * 0.5 + panOffset.height
        return CGRect(x: originX, y: originY, width: drawW, height: drawH)
    }

    private func viewPointToImagePoint(_ pt: CGPoint) -> MaskPoint? {
        let rect = imageDisplayRect()
        guard rect.width > 0, rect.height > 0, imagePixelWidth > 0, imagePixelHeight > 0 else { return nil }
        let ix = Float((pt.x - rect.minX) / rect.width) * Float(imagePixelWidth)
        let iy = Float((pt.y - rect.minY) / rect.height) * Float(imagePixelHeight)
        return MaskPoint(
            x: min(max(ix, 0.0), Float(imagePixelWidth - 1)),
            y: min(max(iy, 0.0), Float(imagePixelHeight - 1))
        )
    }

    private func rebuildMaskOverlayImage() {
        maskOverlayDirty = false
        guard imagePixelWidth > 0, imagePixelHeight > 0 else {
            cachedMaskOverlayImage = nil
            return
        }
        // Build compact RGBA overlay (capped to <= 1600px max dim for fast GPU compositing)
        let maxDim = 1600
        let scale = min(1.0, Double(maxDim) / Double(max(imagePixelWidth, imagePixelHeight)))
        let ovW = max(1, Int((Double(imagePixelWidth) * scale).rounded()))
        let ovH = max(1, Int((Double(imagePixelHeight) * scale).rounded()))
        var maskState = [UInt8](repeating: 0, count: ovW * ovH)

        let confirmedMask = mergedMask
        let uncertain = candidates.filter { $0.tier == .uncertain }

        for dy in 0..<ovH {
            let sy = min(imagePixelHeight - 1, (dy * imagePixelHeight) / ovH)
            let rowBase = dy * ovW
            for dx in 0..<ovW {
                let sx = min(imagePixelWidth - 1, (dx * imagePixelWidth) / ovW)
                let isErased = manualEraserMask?[sx, sy] == true
                let isBrush = manualBrushMask?[sx, sy] == true
                let isConfirmed = confirmedMask?[sx, sy] == true

                if !isErased && (isConfirmed || isBrush) {
                    maskState[rowBase + dx] = 1
                }
            }
        }

        // Paint uncertain candidates (2 = pending/rejected, 3 = approved)
        for cand in uncertain {
            let stateVal: UInt8 = cand.isEnabled ? 3 : 2
            let bx0 = max(0, (cand.bounds.x * ovW) / imagePixelWidth)
            let bx1 = min(ovW - 1, ((cand.bounds.maxX) * ovW) / imagePixelWidth)
            let by0 = max(0, (cand.bounds.y * ovH) / imagePixelHeight)
            let by1 = min(ovH - 1, ((cand.bounds.maxY) * ovH) / imagePixelHeight)
            for dy in by0...by1 {
                let sy = min(imagePixelHeight - 1, (dy * imagePixelHeight) / ovH)
                for dx in bx0...bx1 {
                    let sx = min(imagePixelWidth - 1, (dx * imagePixelWidth) / ovW)
                    let lx = sx - cand.bounds.x
                    let ly = sy - cand.bounds.y
                    if lx >= 0, ly >= 0, lx < cand.localMask.width, ly < cand.localMask.height, cand.localMask[lx, ly] {
                        maskState[dy * ovW + dx] = stateVal
                    }
                }
            }
        }

        // Render translucent fill + crisp inner boundary + refined halo outer contour
        var rgba = [UInt8](repeating: 0, count: ovW * ovH * 4)
        for dy in 0..<ovH {
            let rowBase = dy * ovW
            for dx in 0..<ovW {
                let s = maskState[rowBase + dx]
                let idx = (rowBase + dx) * 4

                let left = dx > 0 ? maskState[rowBase + dx - 1] : 0
                let right = dx + 1 < ovW ? maskState[rowBase + dx + 1] : 0
                let up = dy > 0 ? maskState[rowBase - ovW + dx] : 0
                let down = dy + 1 < ovH ? maskState[rowBase + ovW + dx] : 0

                if s == 1 {
                    let isEdge = (left != 1 || right != 1 || up != 1 || down != 1)
                    if isEdge {
                        rgba[idx] = 255; rgba[idx + 1] = 104; rgba[idx + 2] = 136; rgba[idx + 3] = 236
                    } else {
                        rgba[idx] = 235; rgba[idx + 1] = 59; rgba[idx + 2] = 90; rgba[idx + 3] = 92
                    }
                } else if s == 2 {
                    let isEdge = (left != 2 || right != 2 || up != 2 || down != 2)
                    if isEdge {
                        rgba[idx] = 255; rgba[idx + 1] = 200; rgba[idx + 2] = 40; rgba[idx + 3] = 240
                    } else {
                        rgba[idx] = 255; rgba[idx + 1] = 179; rgba[idx + 2] = 0; rgba[idx + 3] = 112
                    }
                } else if s == 3 {
                    let isEdge = (left != 3 || right != 3 || up != 3 || down != 3)
                    if isEdge {
                        rgba[idx] = 64; rgba[idx + 1] = 232; rgba[idx + 2] = 112; rgba[idx + 3] = 240
                    } else {
                        rgba[idx] = 48; rgba[idx + 1] = 209; rgba[idx + 2] = 88; rgba[idx + 3] = 98
                    }
                } else if haloRefinementEnabled {
                    let touchesRefined = (left == 1 || right == 1 || up == 1 || down == 1 || left == 3 || right == 3 || up == 3 || down == 3)
                    if touchesRefined {
                        // Crisp 1-px cyan outer contour indicating HaloRefiner boundary
                        rgba[idx] = 56; rgba[idx + 1] = 214; rgba[idx + 2] = 255; rgba[idx + 3] = 220
                    }
                }
            }
        }

        let data = Data(rgba)
        if let provider = CGDataProvider(data: data as CFData),
           let cs = CGColorSpace(name: CGColorSpace.sRGB) {
            cachedMaskOverlayImage = CGImage(
                width: ovW,
                height: ovH,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: ovW * 4,
                space: cs,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
            )
        }
    }

    // MARK: - Drawing

    public override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard let ctx = NSGraphicsContext.current?.cgContext else { return }

        ctx.saveGState()
        ctx.clip(to: bounds)
        defer { ctx.restoreGState() }

        // Studio neutral backdrop
        let isDark = effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
        let backdropColor = isDark
            ? NSColor(srgbRed: 0.11, green: 0.11, blue: 0.12, alpha: 1.0)
            : NSColor(srgbRed: 0.90, green: 0.90, blue: 0.92, alpha: 1.0)
        ctx.setFillColor(backdropColor.cgColor)
        ctx.fill(bounds)

        guard let rawResImg = resultImage else { return }
        let rawOrigImg = originalImage ?? rawResImg
        let resImg = isSpotCheckEnabled ? (spotCheckResultImage ?? rawResImg) : rawResImg
        let origImg = isSpotCheckEnabled ? (spotCheckOriginalImage ?? rawOrigImg) : rawOrigImg

        let imgRect = imageDisplayRect()
        let scale = computeEffectiveScale()

        // Drop shadow behind canvas image
        ctx.saveGState()
        ctx.setShadow(
            offset: CGSize(width: 0, height: -2),
            blur: 14,
            color: NSColor.black.withAlphaComponent(isDark ? 0.45 : 0.18).cgColor
        )
        ctx.setFillColor(NSColor.black.cgColor)
        ctx.fill(imgRect)
        ctx.restoreGState()

        // High-quality vs crisp nearest-neighbor pixel inspection
        ctx.interpolationQuality = scale >= 1.0 ? .none : .high

        if isHoldingBeforePreview {
            drawImageFlippedAware(origImg, in: imgRect, context: ctx)
            if !isSpotCheckEnabled {
                drawHighResTileIfApplicable(showOriginal: true, imgRect: imgRect, scale: scale, context: ctx)
            }
            let badgeY = max(bounds.minY + 12, imgRect.minY + 12)
            drawBadge(text: beforeBadgeTitle, leftAlignedTo: max(bounds.minX + 12, imgRect.minX + 12), topY: badgeY)
        } else {
            switch viewMode {
            case .result:
                drawImageFlippedAware(resImg, in: imgRect, context: ctx)
                if !isSpotCheckEnabled {
                    drawHighResTileIfApplicable(showOriginal: false, imgRect: imgRect, scale: scale, context: ctx)
                }
                drawZoneOverlayIfEnabled(in: imgRect, context: ctx)

            case .original:
                drawImageFlippedAware(origImg, in: imgRect, context: ctx)
                if !isSpotCheckEnabled {
                    drawHighResTileIfApplicable(showOriginal: true, imgRect: imgRect, scale: scale, context: ctx)
                }

            case .splitBeforeAfter:
                let clampedSplit = max(0.0, min(1.0, splitPosition))
                let refRect = splitReferenceRect(for: imgRect)
                let splitX = refRect.minX + refRect.width * CGFloat(clampedSplit)

                // Left: Original (pure unmasked comparison)
                ctx.saveGState()
                ctx.clip(to: CGRect(x: imgRect.minX, y: imgRect.minY, width: max(0, splitX - imgRect.minX), height: imgRect.height))
                drawImageFlippedAware(origImg, in: imgRect, context: ctx)
                if !isSpotCheckEnabled {
                    drawHighResTileIfApplicable(showOriginal: true, imgRect: imgRect, scale: scale, context: ctx)
                }
                ctx.restoreGState()

                // Right: Result (pure unmasked comparison — zero zone overlays)
                ctx.saveGState()
                ctx.clip(to: CGRect(x: splitX, y: imgRect.minY, width: max(0, imgRect.maxX - splitX), height: imgRect.height))
                drawImageFlippedAware(resImg, in: imgRect, context: ctx)
                if !isSpotCheckEnabled {
                    drawHighResTileIfApplicable(showOriginal: false, imgRect: imgRect, scale: scale, context: ctx)
                }
                ctx.restoreGState()

                drawSplitDivider(at: splitX, refRect: refRect, context: ctx)

            case .maskOverlay:
                drawImageFlippedAware(resImg, in: imgRect, context: ctx)
                if !isSpotCheckEnabled {
                    drawHighResTileIfApplicable(showOriginal: false, imgRect: imgRect, scale: scale, context: ctx)
                }
                drawZoneOverlayIfEnabled(in: imgRect, context: ctx)
                if let overlay = cachedMaskOverlayImage {
                    ctx.saveGState()
                    ctx.interpolationQuality = .none
                    drawImageFlippedAware(overlay, in: imgRect, context: ctx)
                    ctx.restoreGState()
                }
                drawUncertainCandidateRings(imgRect: imgRect, scale: scale, context: ctx)
            }
        }

        // Pixel grid at >= 400% zoom
        if showPixelGrid && scale >= 4.0 {
            drawPixelGrid(imgRect: imgRect, scale: scale, context: ctx)
        }

        // Active manual stroke preview & hover brush ring
        drawActiveStrokePreview(imgRect: imgRect, scale: scale, context: ctx)
        drawBrushHoverCursor(scale: scale, context: ctx)
    }

    private func drawZoneOverlayIfEnabled(in imgRect: CGRect, context ctx: CGContext) {
        guard showZoneOverlay,
              let zoneOverlay = cachedZoneOverlayImage else { return }
        ctx.saveGState()
        ctx.interpolationQuality = .high
        drawImageFlippedAware(zoneOverlay, in: imgRect, context: ctx)
        ctx.restoreGState()
    }

    private func drawImageFlippedAware(_ cgImage: CGImage, in rect: CGRect, context ctx: CGContext) {
        ctx.saveGState()
        // NSView isFlipped == true flips Y downward, while CGContext.draw draws images upside-down unless flipped back locally.
        ctx.translateBy(x: rect.minX, y: rect.maxY)
        ctx.scaleBy(x: 1.0, y: -1.0)
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: rect.width, height: rect.height))
        ctx.restoreGState()
    }

    private func drawHighResTileIfApplicable(showOriginal: Bool, imgRect: CGRect, scale: CGFloat, context ctx: CGContext) {
        let maxSrcDim = max(imagePixelWidth, imagePixelHeight)
        guard maxSrcDim > 3200, scale >= 1.5 else { return }

        // Compute visible pixel rect
        let visView = imgRect.intersection(bounds)
        guard !visView.isEmpty else { return }
        let px0 = max(0, Int(floor((visView.minX - imgRect.minX) / scale)) - 8)
        let py0 = max(0, Int(floor((visView.minY - imgRect.minY) / scale)) - 8)
        let px1 = min(imagePixelWidth, Int(ceil((visView.maxX - imgRect.minX) / scale)) + 8)
        let py1 = min(imagePixelHeight, Int(ceil((visView.maxY - imgRect.minY) / scale)) + 8)
        let reqRect = PixelRect(x: px0, y: py0, width: max(0, px1 - px0), height: max(0, py1 - py0))
        guard !reqRect.isEmpty, reqRect.area <= 4_000_000 else { return }

        let tileImg = showOriginal ? highResTileOriginalImage : highResTileImage
        if let tileImg, highResTileRect == reqRect {
            let drawRect = CGRect(
                x: imgRect.minX + CGFloat(reqRect.x) * scale,
                y: imgRect.minY + CGFloat(reqRect.y) * scale,
                width: CGFloat(reqRect.width) * scale,
                height: CGFloat(reqRect.height) * scale
            )
            drawImageFlippedAware(tileImg, in: drawRect, context: ctx)
            return
        }

        if highResTileTask == nil || highResTileRect != reqRect {
            highResTileTask?.cancel()
            highResTileRect = reqRect
            highResTileTask = Task { @MainActor [weak self] in
                guard let self, let vm = self.coordinator?.viewModel else { return }
                let resTile = await vm.makeViewportTileCGImage(rect: reqRect, showOriginal: false)
                let origTile = await vm.makeViewportTileCGImage(rect: reqRect, showOriginal: true)
                if !Task.isCancelled {
                    self.highResTileImage = resTile
                    self.highResTileOriginalImage = origTile
                    self.needsDisplay = true
                }
            }
        }
    }

    private func drawSplitDivider(at splitX: CGFloat, refRect: CGRect, context ctx: CGContext) {
        let clampedX = max(refRect.minX, min(refRect.maxX, splitX))
        ctx.saveGState()

        // Vertical divider line with subtle shadow
        ctx.setShadow(offset: .zero, blur: 4, color: NSColor.black.withAlphaComponent(0.55).cgColor)
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.95).cgColor)
        ctx.setLineWidth(1.5)
        ctx.move(to: CGPoint(x: clampedX, y: refRect.minY))
        ctx.addLine(to: CGPoint(x: clampedX, y: refRect.maxY))
        ctx.strokePath()

        // Center draggable pill handle centered inside visible viewport
        let midY = refRect.midY
        let handleRect = CGRect(x: clampedX - 13, y: midY - 22, width: 26, height: 44)
        let handlePath = CGPath(roundedRect: handleRect, cornerWidth: 13, cornerHeight: 13, transform: nil)
        ctx.setFillColor(NSColor.controlBackgroundColor.withAlphaComponent(0.92).cgColor)
        ctx.addPath(handlePath)
        ctx.fillPath()
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.85).cgColor)
        ctx.setLineWidth(1.2)
        ctx.addPath(handlePath)
        ctx.strokePath()

        // Chevron arrows inside handle
        ctx.setShadow(offset: .zero, blur: 0, color: nil)
        ctx.setStrokeColor(NSColor.labelColor.cgColor)
        ctx.setLineWidth(1.6)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)
        // Left chevron
        ctx.move(to: CGPoint(x: clampedX - 4, y: midY - 4))
        ctx.addLine(to: CGPoint(x: clampedX - 8, y: midY))
        ctx.addLine(to: CGPoint(x: clampedX - 4, y: midY + 4))
        // Right chevron
        ctx.move(to: CGPoint(x: clampedX + 4, y: midY - 4))
        ctx.addLine(to: CGPoint(x: clampedX + 8, y: midY))
        ctx.addLine(to: CGPoint(x: clampedX + 4, y: midY + 4))
        ctx.strokePath()

        // BEFORE / AFTER pill labels near top of visible viewport
        let badgeY = max(bounds.minY + 12, refRect.minY + 12)
        drawBadge(text: beforeBadgeTitle, rightAlignedTo: clampedX - 10, topY: badgeY)
        drawBadge(text: afterBadgeTitle, leftAlignedTo: clampedX + 10, topY: badgeY)

        ctx.restoreGState()
    }

    private func drawBadge(text: String, leftAlignedTo lx: CGFloat? = nil, rightAlignedTo rx: CGFloat? = nil, topY: CGFloat) {
        let attrs: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: 10, weight: .semibold),
            .foregroundColor: NSColor.white
        ]
        let size = (text as NSString).size(withAttributes: attrs)
        let padX: CGFloat = 8
        let padY: CGFloat = 3
        let w = size.width + padX * 2
        let h = size.height + padY * 2
        let bx = lx ?? ((rx ?? 0) - w)
        let rect = CGRect(x: bx, y: topY, width: w, height: h)
        let path = NSBezierPath(roundedRect: rect, xRadius: h * 0.5, yRadius: h * 0.5)
        NSColor.black.withAlphaComponent(0.62).setFill()
        path.fill()
        (text as NSString).draw(at: CGPoint(x: bx + padX, y: topY + padY), withAttributes: attrs)
    }

    private func drawUncertainCandidateRings(imgRect: CGRect, scale: CGFloat, context ctx: CGContext) {
        let pulse = 0.55 + 0.45 * sin(pulsePhase)
        ctx.saveGState()
        for cand in candidates where cand.tier == .uncertain {
            let cx = imgRect.minX + (CGFloat(cand.bounds.x) + CGFloat(cand.bounds.width) * 0.5) * scale
            let cy = imgRect.minY + (CGFloat(cand.bounds.y) + CGFloat(cand.bounds.height) * 0.5) * scale
            let r = max(10.0, max(CGFloat(cand.bounds.width), CGFloat(cand.bounds.height)) * scale * 0.65 + 4.0)
            let ringRect = CGRect(x: cx - r, y: cy - r, width: r * 2, height: r * 2)

            let isSelected = (cand.id == selectedCandidateID)
            let baseColor: NSColor = cand.isEnabled
                ? NSColor(srgbRed: 0.19, green: 0.82, blue: 0.35, alpha: 0.95)
                : NSColor(srgbRed: 1.0, green: 0.70, blue: 0.0, alpha: CGFloat(pulse))

            ctx.setStrokeColor(baseColor.cgColor)
            ctx.setLineWidth(isSelected ? 2.6 : 1.8)
            ctx.strokeEllipse(in: ringRect)

            if isSelected {
                let outer = ringRect.insetBy(dx: -4, dy: -4)
                ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.9).cgColor)
                ctx.setLineWidth(1.2)
                ctx.strokeEllipse(in: outer)
            }
        }
        ctx.restoreGState()
    }

    private func drawPixelGrid(imgRect: CGRect, scale: CGFloat, context ctx: CGContext) {
        let vis = imgRect.intersection(bounds)
        guard !vis.isEmpty else { return }

        let xStart = max(0, Int(floor((vis.minX - imgRect.minX) / scale)))
        let xEnd = min(imagePixelWidth, Int(ceil((vis.maxX - imgRect.minX) / scale)))
        let yStart = max(0, Int(floor((vis.minY - imgRect.minY) / scale)))
        let yEnd = min(imagePixelHeight, Int(ceil((vis.maxY - imgRect.minY) / scale)))

        ctx.saveGState()
        ctx.setStrokeColor(NSColor.white.withAlphaComponent(0.14).cgColor)
        ctx.setLineWidth(0.5)
        for px in xStart...xEnd {
            let x = imgRect.minX + CGFloat(px) * scale
            ctx.move(to: CGPoint(x: x, y: vis.minY))
            ctx.addLine(to: CGPoint(x: x, y: vis.maxY))
        }
        for py in yStart...yEnd {
            let y = imgRect.minY + CGFloat(py) * scale
            ctx.move(to: CGPoint(x: vis.minX, y: y))
            ctx.addLine(to: CGPoint(x: vis.maxX, y: y))
        }
        ctx.strokePath()
        ctx.restoreGState()
    }

    private func drawActiveStrokePreview(imgRect: CGRect, scale: CGFloat, context ctx: CGContext) {
        guard !activeStrokeImagePoints.isEmpty else { return }
        ctx.saveGState()
        let strokeColor: NSColor
        let lineW: CGFloat
        switch activeTool {
        case .autoMaskBrush:
            strokeColor = NSColor(srgbRed: 0.14, green: 0.84, blue: 0.68, alpha: 0.62)
            lineW = max(2.0, CGFloat(autoBrushRadius) * 2.0 * scale)
        case .protectBrush:
            strokeColor = NSColor(srgbRed: 0.94, green: 0.23, blue: 0.38, alpha: 0.65)
            lineW = max(2.0, CGFloat(autoBrushRadius) * 2.0 * scale)
        case .maskBrush:
            strokeColor = NSColor(srgbRed: 0.92, green: 0.23, blue: 0.35, alpha: 0.65)
            lineW = max(2.0, CGFloat(brushRadius) * 2.0 * scale)
        case .maskEraser:
            strokeColor = NSColor(srgbRed: 0.25, green: 0.78, blue: 0.96, alpha: 0.65)
            lineW = max(2.0, CGFloat(brushRadius) * 2.0 * scale)
        case .hairTrace:
            strokeColor = NSColor(srgbRed: 1.0, green: 0.72, blue: 0.0, alpha: 0.85)
            lineW = max(2.0, CGFloat(max(1.5, brushRadius * 0.35)) * scale)
        case .panInspect, .spotHeal, .smudgeSpot, .sam2Click, .sampleDust:
            ctx.restoreGState()
            return
        }

        ctx.setStrokeColor(strokeColor.cgColor)
        ctx.setLineWidth(lineW)
        ctx.setLineCap(.round)
        ctx.setLineJoin(.round)

        let first = activeStrokeImagePoints[0]
        ctx.move(to: CGPoint(x: imgRect.minX + CGFloat(first.x) * scale, y: imgRect.minY + CGFloat(first.y) * scale))
        for pt in activeStrokeImagePoints.dropFirst() {
            ctx.addLine(to: CGPoint(x: imgRect.minX + CGFloat(pt.x) * scale, y: imgRect.minY + CGFloat(pt.y) * scale))
        }
        if activeStrokeImagePoints.count == 1 {
            ctx.addLine(to: CGPoint(x: imgRect.minX + CGFloat(first.x) * scale + 0.01, y: imgRect.minY + CGFloat(first.y) * scale))
        }
        ctx.strokePath()
        ctx.restoreGState()
    }

    private func drawBrushHoverCursor(scale: CGFloat, context ctx: CGContext) {
        guard !isSpacebarDown,
              activeTool != .panInspect,
              let pt = hoverViewPoint,
              bounds.contains(pt) else { return }

        let radiusPts: CGFloat
        let ringColor: NSColor
        switch activeTool {
        case .autoMaskBrush:
            radiusPts = max(4.0, CGFloat(autoBrushRadius) * scale)
            ringColor = NSColor(srgbRed: 0.22, green: 0.92, blue: 0.76, alpha: 0.95)
        case .protectBrush:
            radiusPts = max(4.0, CGFloat(autoBrushRadius) * scale)
            ringColor = NSColor(srgbRed: 1.0, green: 0.35, blue: 0.48, alpha: 0.95)
        case .sam2Click:
            radiusPts = 12.0
            ringColor = NSColor(srgbRed: 0.38, green: 0.82, blue: 1.0, alpha: 0.95)
        case .sampleDust:
            radiusPts = 9.0
            ringColor = NSColor(srgbRed: 1.0, green: 0.84, blue: 0.20, alpha: 0.95)
        case .maskBrush, .maskEraser:
            radiusPts = max(3.0, CGFloat(brushRadius) * scale)
            ringColor = NSColor.white.withAlphaComponent(0.95)
        case .spotHeal:
            radiusPts = max(6.0, CGFloat(brushRadius) * 1.4 * scale)
            ringColor = NSColor.white.withAlphaComponent(0.95)
        case .smudgeSpot:
            radiusPts = max(10.0, CGFloat(brushRadius) * 2.2 * scale)
            ringColor = NSColor(srgbRed: 0.30, green: 0.88, blue: 0.92, alpha: 0.95)
        case .hairTrace:
            radiusPts = max(3.0, CGFloat(max(2.0, brushRadius * 0.5)) * scale)
            ringColor = NSColor.white.withAlphaComponent(0.95)
        case .panInspect:
            return
        }

        let rect = CGRect(x: pt.x - radiusPts, y: pt.y - radiusPts, width: radiusPts * 2, height: radiusPts * 2)
        ctx.saveGState()
        ctx.setStrokeColor(NSColor.black.withAlphaComponent(0.55).cgColor)
        ctx.setLineWidth(2.4)
        ctx.strokeEllipse(in: rect)
        ctx.setStrokeColor(ringColor.cgColor)
        ctx.setLineWidth(1.25)
        ctx.strokeEllipse(in: rect)
        if activeTool.isZoneTool {
            ctx.setStrokeColor(ringColor.withAlphaComponent(0.85).cgColor)
            ctx.setLineWidth(1.0)
            ctx.move(to: CGPoint(x: pt.x - 4, y: pt.y))
            ctx.addLine(to: CGPoint(x: pt.x + 4, y: pt.y))
            ctx.move(to: CGPoint(x: pt.x, y: pt.y - 4))
            ctx.addLine(to: CGPoint(x: pt.x, y: pt.y + 4))
            ctx.strokePath()
        }
        ctx.restoreGState()
    }

    // MARK: - Mouse, Trackpad & Gesture Handling

    public override func mouseMoved(with event: NSEvent) {
        hoverViewPoint = convert(event.locationInWindow, from: nil)
        if viewMode == .splitBeforeAfter {
            window?.invalidateCursorRects(for: self)
        }
        if activeTool != .panInspect {
            needsDisplay = true
        }
    }

    public override func mouseExited(with event: NSEvent) {
        hoverViewPoint = nil
        needsDisplay = true
    }

    public override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        let pt = convert(event.locationInWindow, from: nil)
        lastDragPoint = pt
        hoverViewPoint = pt

        let imgRect = imageDisplayRect()

        // 1. Check split divider handle drag
        if viewMode == .splitBeforeAfter && !imgRect.isEmpty {
            let refRect = splitReferenceRect(for: imgRect)
            let splitX = refRect.minX + refRect.width * CGFloat(max(0.0, min(1.0, splitPosition)))
            if abs(pt.x - splitX) <= 24.0 {
                isDraggingSplitHandle = true
                window?.invalidateCursorRects(for: self)
                return
            }
        }

        // 2. Spacebar pan or Pan tool
        if isSpacebarDown || activeTool == .panInspect {
            // In maskOverlay mode, clicking an uncertain ring toggles approve/reject
            if !isSpacebarDown, viewMode == .maskOverlay, let imgPt = viewPointToImagePoint(pt) {
                if let hitID = hitTestUncertainCandidate(at: imgPt) {
                    onToggleCandidate?(hitID)
                    return
                }
            }
            isPanDragging = true
            window?.invalidateCursorRects(for: self)
            return
        }

        // 3. Manual & Zone Tools
        guard let imgPt = viewPointToImagePoint(pt) else { return }
        switch activeTool {
        case .spotHeal:
            onSpotHeal?(imgPt)
        case .smudgeSpot:
            onSmudgeSpot?(imgPt)
        case .sampleDust:
            onSampleDust?(imgPt)
        case .sam2Click:
            let isFg = !event.modifierFlags.contains(.option)
            onSAM2Click?(imgPt, isFg)
        case .autoMaskBrush, .protectBrush, .maskBrush, .maskEraser, .hairTrace:
            activeStrokeImagePoints = [imgPt]
            needsDisplay = true
        case .panInspect:
            break
        }
    }

    public override func mouseDragged(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        hoverViewPoint = pt

        if isDraggingSplitHandle {
            let imgRect = imageDisplayRect()
            let refRect = splitReferenceRect(for: imgRect)
            if refRect.width > 1 {
                let norm = Double((pt.x - refRect.minX) / refRect.width)
                let clamped = max(0.0, min(1.0, norm))
                splitPosition = clamped
                onSplitPositionChanged?(clamped)
                needsDisplay = true
            }
            return
        }

        if isPanDragging {
            let dx = pt.x - lastDragPoint.x
            let dy = pt.y - lastDragPoint.y
            lastDragPoint = pt
            panOffset = clampedPanOffset(CGSize(width: panOffset.width + dx, height: panOffset.height + dy))
            onPanChanged?(panOffset)
            needsDisplay = true
            return
        }

        if let imgPt = viewPointToImagePoint(pt) {
            switch activeTool {
            case .autoMaskBrush, .protectBrush, .maskBrush, .maskEraser, .hairTrace:
                if let prev = activeStrokeImagePoints.last {
                    let dist = hypot(imgPt.x - prev.x, imgPt.y - prev.y)
                    if dist >= 0.75 {
                        activeStrokeImagePoints.append(imgPt)
                        needsDisplay = true
                    }
                } else {
                    activeStrokeImagePoints.append(imgPt)
                    needsDisplay = true
                }
            default:
                break
            }
        }
    }

    public override func mouseUp(with event: NSEvent) {
        if isDraggingSplitHandle {
            isDraggingSplitHandle = false
            window?.invalidateCursorRects(for: self)
            return
        }

        if isPanDragging {
            isPanDragging = false
            window?.invalidateCursorRects(for: self)
            return
        }

        guard !activeStrokeImagePoints.isEmpty else { return }
        let points = activeStrokeImagePoints
        activeStrokeImagePoints.removeAll()
        needsDisplay = true

        let isSubtract = event.modifierFlags.contains(.option)
        switch activeTool {
        case .autoMaskBrush:
            onAutoBrushStroke?(points, .autoBrush, isSubtract)
        case .protectBrush:
            onAutoBrushStroke?(points, .protect, isSubtract)
        case .maskBrush:
            onBrushStroke?(points)
        case .maskEraser:
            onEraserStroke?(points)
        case .hairTrace:
            onHairTrace?(points)
        case .spotHeal, .smudgeSpot, .sam2Click, .sampleDust, .panInspect:
            break
        }
    }

    public override func magnify(with event: NSEvent) {
        let anchor = convert(event.locationInWindow, from: nil)
        let currentScale = computeEffectiveScale()
        let nextScale = max(0.05, min(8.0, currentScale * (1.0 + event.magnification)))
        applyZoom(nextScale, anchoredAt: anchor)
    }

    public override func scrollWheel(with event: NSEvent) {
        if event.modifierFlags.contains(.option) || event.modifierFlags.contains(.command) {
            let anchor = convert(event.locationInWindow, from: nil)
            let currentScale = computeEffectiveScale()
            let factor = exp(event.scrollingDeltaY * 0.012)
            let nextScale = max(0.05, min(8.0, currentScale * factor))
            applyZoom(nextScale, anchoredAt: anchor)
        } else {
            let dx = event.hasPreciseScrollingDeltas ? event.scrollingDeltaX : event.scrollingDeltaX * 12.0
            let dy = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : event.scrollingDeltaY * 12.0
            panOffset = clampedPanOffset(CGSize(width: panOffset.width + dx, height: panOffset.height + dy))
            onPanChanged?(panOffset)
            needsDisplay = true
        }
    }

    private func applyZoom(_ newScale: CGFloat, anchoredAt viewAnchor: CGPoint) {
        let oldScale = computeEffectiveScale()
        guard oldScale > 0 else { return }

        let oldRect = imageDisplayRect()
        let relX = (viewAnchor.x - oldRect.midX) / oldScale
        let relY = (viewAnchor.y - oldRect.midY) / oldScale

        let newCenterX = viewAnchor.x - relX * newScale
        let newCenterY = viewAnchor.y - relY * newScale

        let rawPan = CGSize(
            width: newCenterX - bounds.width * 0.5,
            height: newCenterY - bounds.height * 0.5
        )
        zoomMode = .custom(newScale)
        let newPan = clampedPanOffset(rawPan, scale: newScale)
        panOffset = newPan
        onZoomChanged?(.custom(newScale), newScale, computeFitScale())
        onPanChanged?(newPan)
        needsDisplay = true
    }

    private func hitTestUncertainCandidate(at point: MaskPoint) -> UUID? {
        let px = Int(point.x.rounded())
        let py = Int(point.y.rounded())
        let pad = max(8, Int((12.0 / max(0.25, computeEffectiveScale())).rounded()))
        var bestID: UUID?
        var bestDistSq = Int.max
        for cand in candidates where cand.tier == .uncertain {
            let expanded = cand.bounds.expanded(by: pad, clampedToWidth: max(1, imagePixelWidth), height: max(1, imagePixelHeight))
            if expanded.contains(x: px, y: py) {
                let cx = cand.bounds.x + cand.bounds.width / 2
                let cy = cand.bounds.y + cand.bounds.height / 2
                let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy)
                if d2 < bestDistSq {
                    bestDistSq = d2
                    bestID = cand.id
                }
            }
        }
        return bestID
    }

    // MARK: - Drag and Drop

    public override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        if let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL], !urls.isEmpty {
            return .copy
        }
        return []
    }

    public override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self]) as? [URL], !urls.isEmpty else {
            return false
        }
        onFilesDropped?(urls)
        return true
    }
}
