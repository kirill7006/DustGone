import DustGoneCore
import SwiftUI
import UniformTypeIdentifiers

public struct MainWorkspaceView: View {
    @Bindable var viewModel: AppViewModel
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    @State private var isDropTargeted: Bool = false

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebarGallery
                .navigationSplitViewColumnWidth(min: 210, ideal: 245, max: 300)
        } content: {
            centerCanvasStage
                .navigationSplitViewColumnWidth(min: 480, ideal: 760, max: .infinity)
        } detail: {
            InspectorView(viewModel: viewModel)
                .navigationSplitViewColumnWidth(min: 270, ideal: 310, max: 370)
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar {
            workspaceToolbar
        }
        .sheet(isPresented: $viewModel.isBatchSheetPresented) {
            BatchSheetView(viewModel: viewModel)
        }
        .alert(
            L("error.title"),
            isPresented: Binding(
                get: { viewModel.lastErrorMessage != nil },
                set: { if !$0 { viewModel.lastErrorMessage = nil } }
            )
        ) {
            Button("OK", role: .cancel) {
                viewModel.lastErrorMessage = nil
            }
        } message: {
            Text(viewModel.lastErrorMessage ?? "")
        }
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .background(hiddenShortcutButtons)
    }

    // MARK: - Left Sidebar Gallery

    private var sidebarGallery: some View {
        VStack(spacing: 0) {
            HStack {
                Text(L("sidebar.title"))
                    .font(.headline)
                Spacer()
                if !viewModel.galleryItems.isEmpty {
                    Text(LF("sidebar.items_count", viewModel.galleryItems.count))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)

            Divider()

            if viewModel.galleryItems.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "photo.stack")
                        .font(.system(size: 30))
                        .foregroundStyle(.secondary)
                    Text(L("sidebar.empty_title"))
                        .font(.subheadline.weight(.medium))
                    Text(L("sidebar.empty_subtitle"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                }
                .padding(20)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(selection: Binding(
                    get: { viewModel.activeItemID },
                    set: { newID in
                        if let newID { viewModel.selectGalleryItem(id: newID) }
                    }
                )) {
                    ForEach(viewModel.galleryItems) { item in
                        galleryRow(item)
                            .tag(item.id)
                            .contextMenu {
                                Button(role: .destructive) {
                                    viewModel.removeGalleryItem(id: item.id)
                                } label: {
                                    Label("Remove", systemImage: "trash")
                                }
                            }
                    }
                }
                .listStyle(.sidebar)
            }

            Divider()

            HStack(spacing: 8) {
                Button {
                    viewModel.openPanelForImages()
                } label: {
                    Label(L("sidebar.open_files"), systemImage: "plus")
                        .frame(maxWidth: .infinity)
                }
                .controlSize(.small)
                .accessibilityIdentifier("sidebar.add_images_button")

                Button {
                    viewModel.openPanelForFolder()
                } label: {
                    Label(L("sidebar.open_folder"), systemImage: "folder")
                        .frame(maxWidth: .infinity)
                }
                .controlSize(.small)
                .accessibilityIdentifier("sidebar.open_folder_button")
            }
            .padding(10)
        }
        .accessibilityIdentifier("sidebar.root")
    }

    private func galleryRow(_ item: GalleryItem) -> some View {
        HStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 5)
                    .fill(Color.secondary.opacity(0.12))
                if let thumb = item.thumbnail {
                    Image(decorative: thumb, scale: 1.0)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: 44, height: 44)
                        .clipped()
                } else {
                    Image(systemName: "photo")
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: 44, height: 44)
            .clipShape(RoundedRectangle(cornerRadius: 5))

            VStack(alignment: .leading, spacing: 3) {
                Text(item.fileName)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                    .truncationMode(.middle)

                HStack(spacing: 4) {
                    if let depth = item.bitDepth {
                        Text(LF("sidebar.bit_depth_badge", depth))
                            .font(.caption2.monospacedDigit().weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(Color.primary.opacity(0.10))
                            .foregroundStyle(.primary)
                            .clipShape(Capsule())
                    }
                    if let applied = item.appliedCount {
                        Text(LF("sidebar.defects_badge", applied))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }

    // MARK: - Center Canvas Stage

    private var centerCanvasStage: some View {
        VStack(spacing: 0) {
            if viewModel.activeItem != nil {
                canvasToolStrip
                Divider()
            }

            ZStack(alignment: .bottom) {
                if viewModel.activeItem != nil {
                    PhotoCanvasNSView(viewModel: viewModel)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .accessibilityIdentifier("canvas.viewport")
                } else {
                    emptyCanvasState
                }

                if viewModel.mode == .semiAutomatic && !viewModel.uncertainCandidates.isEmpty {
                    semiAutoReviewBar
                        .padding(.bottom, 16)
                        .padding(.horizontal, 16)
                }

                if isDropTargeted {
                    RoundedRectangle(cornerRadius: 12)
                        .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [8, 6]))
                        .background(Color.accentColor.opacity(0.08))
                        .padding(12)
                        .allowsHitTesting(false)
                }
            }

            Divider()
            bottomStatusBar
        }
    }

    private var canvasToolStrip: some View {
        HStack(spacing: 12) {
            // Manual, Zone & Inspect Tools
            HStack(spacing: 2) {
                ForEach(WorkspaceTool.allCases) { tool in
                    let isSAM2Unavailable = (tool == .sam2Click && !viewModel.isSAM2Available)
                    let helpText: String = isSAM2Unavailable
                        ? L("tool.sam2_not_installed_tip")
                        : "\(tool.localizedTitle) (\(tool.shortcutHint))"
                    Button {
                        viewModel.activeTool = tool
                        if isSAM2Unavailable {
                            viewModel.statusMessage = L("status.sam2_not_installed")
                        }
                    } label: {
                        Image(systemName: tool.systemImage)
                            .frame(width: 24, height: 22)
                            .opacity(isSAM2Unavailable ? 0.52 : 1.0)
                    }
                    .buttonStyle(.borderless)
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(viewModel.activeTool == tool ? Color.accentColor.opacity(0.22) : Color.clear)
                    )
                    .foregroundStyle(viewModel.activeTool == tool ? Color.accentColor : Color.primary)
                    .help(helpText)
                    .accessibilityLabel(tool.localizedTitle)
                    .accessibilityHint(isSAM2Unavailable ? L("status.sam2_not_installed") : "")
                    .accessibilityIdentifier("tool.\(tool.rawValue)")
                }

                Divider()
                    .frame(height: 16)
                    .padding(.horizontal, 2)

                Button {
                    viewModel.showZoneOverlay.toggle()
                } label: {
                    Image(systemName: viewModel.showZoneOverlay ? "eye" : "eye.slash")
                        .frame(width: 24, height: 22)
                }
                .buttonStyle(.borderless)
                .padding(.horizontal, 3)
                .padding(.vertical, 3)
                .background(
                    RoundedRectangle(cornerRadius: 6)
                        .fill(viewModel.showZoneOverlay && !viewModel.zones.isEmpty ? Color.teal.opacity(0.20) : Color.clear)
                )
                .foregroundStyle(viewModel.showZoneOverlay && !viewModel.zones.isEmpty ? Color.teal : Color.primary)
                .help(L("zones.show_overlay"))
                .accessibilityLabel(L("zones.show_overlay"))
                .accessibilityIdentifier("canvas.toggle_zone_overlay")
            }
            .padding(3)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))

            Spacer()

            // 4 View Modes
            Picker("", selection: $viewModel.viewMode) {
                ForEach(CanvasViewMode.allCases) { mode in
                    Text(mode.localizedTitle).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .id("view_mode_\(viewModel.localeRefreshToken)")
            .frame(maxWidth: 320)
            .accessibilityLabel("View Mode")
            .accessibilityIdentifier("canvas.view_mode_picker")

            Spacer()

            // Zoom Controls
            HStack(spacing: 6) {
                Button {
                    let next = max(0.1, viewModel.effectiveZoom / 1.5)
                    viewModel.setZoom(next)
                } label: {
                    Image(systemName: "minus.magnifyingglass")
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("Zoom Out")

                Menu {
                    Button(L("menu.zoom_fit")) { viewModel.setZoomToFit() }
                    Divider()
                    Button("50%") { viewModel.setZoom(0.5) }
                    Button("100%") { viewModel.setZoom(1.0) }
                    Button("200%") { viewModel.setZoom(2.0) }
                    Button("400%") { viewModel.setZoom(4.0) }
                    Button("800%") { viewModel.setZoom(8.0) }
                    Divider()
                    Toggle(L("zoom.pixel_grid"), isOn: $viewModel.showPixelGridAtHighZoom)
                } label: {
                    Text(viewModel.zoomPercentageText)
                        .font(.caption.monospacedDigit())
                }
                .menuStyle(.borderlessButton)
                .fixedSize()
                .accessibilityIdentifier("canvas.zoom_menu")

                Button {
                    let next = min(8.0, viewModel.effectiveZoom * 1.5)
                    viewModel.setZoom(next)
                } label: {
                    Image(systemName: "plus.magnifyingglass")
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("Zoom In")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.bar)
    }

    private var emptyCanvasState: some View {
        VStack(spacing: 16) {
            Image(systemName: "sparkles.rectangle.stack")
                .font(.system(size: 52))
                .foregroundStyle(.tint)

            Text(L("canvas.empty.title"))
                .font(.title2.weight(.semibold))

            Text(L("canvas.empty.subtitle"))
                .font(.callout)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)

            HStack(spacing: 12) {
                Button(L("canvas.empty.open_button")) {
                    viewModel.openPanelForImages()
                }
                .buttonStyle(.borderedProminent)
                .accessibilityIdentifier("empty.open_image_button")

                Button(L("canvas.empty.open_folder_button")) {
                    viewModel.openPanelForFolder()
                }
                .buttonStyle(.bordered)
                .accessibilityIdentifier("empty.open_folder_button")
            }
        }
        .padding(36)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var semiAutoReviewBar: some View {
        let uncertain = viewModel.uncertainCandidates
        let current = uncertain.first(where: { $0.id == viewModel.selectedCandidateID }) ?? uncertain.first

        return HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)

            Text(LF("review.remaining", uncertain.count))
                .font(.callout.weight(.semibold))

            if let current {
                let label = current.semanticClass == .unknown
                    ? L("defect.\(current.type.rawValue)")
                    : L("semantic.\(current.semanticClass.rawValue)")
                Text("• \(label) (\(current.area) px)")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                if let aneScore = current.classifierScore {
                    Text(LF("review.ane_badge", Int((aneScore * 100).rounded())))
                        .font(.caption2.monospacedDigit().weight(.semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Color.accentColor.opacity(0.16))
                        .foregroundStyle(Color.accentColor)
                        .clipShape(Capsule())
                }
            }

            Divider().frame(height: 16)

            Button {
                viewModel.selectAdjacentUncertain(step: -1)
            } label: {
                Image(systemName: "chevron.left")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help(L("review.previous"))
            .accessibilityLabel(L("review.previous"))

            Button {
                viewModel.selectAdjacentUncertain(step: 1)
            } label: {
                Image(systemName: "chevron.right")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help(L("review.next"))
            .accessibilityLabel(L("review.next"))

            if let current {
                Button(L("review.approve")) {
                    viewModel.approveCandidate(id: current.id)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .controlSize(.small)
                .accessibilityIdentifier("review.approve_current")

                Button(L("review.reject")) {
                    viewModel.rejectCandidate(id: current.id)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .accessibilityIdentifier("review.reject_current")
            }

            Divider().frame(height: 16)

            Button(L("review.approve_all")) {
                viewModel.approveAllUncertain()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .accessibilityIdentifier("review.approve_all")

            Button(L("review.reject_all")) {
                viewModel.rejectAllUncertain()
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .accessibilityIdentifier("review.reject_all")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.regularMaterial, in: Capsule())
        .shadow(color: .black.opacity(0.22), radius: 10, y: 4)
        .accessibilityIdentifier("canvas.semi_auto_review_bar")
    }

    private var bottomStatusBar: some View {
        HStack(spacing: 12) {
            if viewModel.isBusy {
                ProgressView(value: viewModel.processingProgress)
                    .progressViewStyle(.linear)
                    .frame(width: 110)
                Text(viewModel.statusMessage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Button(L("action.cancel")) {
                    viewModel.cancelCurrentOperation()
                }
                .buttonStyle(.borderless)
                .font(.caption.weight(.medium))
                .foregroundStyle(.red)
                .accessibilityIdentifier("status.cancel_button")
            } else {
                Circle()
                    .fill(viewModel.session != nil ? Color.green : Color.secondary.opacity(0.5))
                    .frame(width: 7, height: 7)
                Text(viewModel.statusMessage)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Spacer()

            aneStatusPill

            if let snap = viewModel.snapshot {
                Text("\(snap.width) × \(snap.height) px • \(snap.sourceBitDepth)-bit • \(viewModel.imageColorSpaceDescription)")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
        .background(.bar)
    }

    @State private var isANEStatusPopoverPresented: Bool = false

    private var aneStatusPill: some View {
        let tel = viewModel.aneTelemetry
        let isActive = tel.dustSegReport?.isANEActive ?? false
        let pctText: String = {
            if let r = tel.dustSegReport {
                let pct = Double(r.aneFraction) * 100.0
                if let ms = tel.lastDenseANEElapsedMs {
                    return String(format: "ANE %.1f%% (%d/%d ops, %.1f ms)", pct, r.anePreferredOps, r.totalOps, ms)
                }
                return String(format: "ANE %.1f%% (%d/%d ops)", pct, r.anePreferredOps, r.totalOps)
            }
            return L("ane.pill.fallback")
        }()

        return Button {
            isANEStatusPopoverPresented.toggle()
        } label: {
            HStack(spacing: 5) {
                Circle()
                    .fill(isActive ? Color.green : Color.orange)
                    .frame(width: 6, height: 6)
                Text(pctText)
                    .font(.caption2.monospacedDigit().weight(.medium))
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(
                Capsule().fill((isActive ? Color.green : Color.orange).opacity(0.14))
            )
            .foregroundStyle(isActive ? Color.green : Color.orange)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(pctText)
        .accessibilityIdentifier("status.ane_telemetry_pill")
        .popover(isPresented: $isANEStatusPopoverPresented, arrowEdge: .top) {
            aneTelemetryPopoverContent
        }
    }

    private var aneTelemetryPopoverContent: some View {
        let tel = viewModel.aneTelemetry
        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: "cpu")
                    .foregroundStyle(.tint)
                Text(L("ane.popover.title"))
                    .font(.headline)
                Spacer()
            }

            Divider()

            if let r = tel.dustSegReport {
                let pct = Double(r.aneFraction) * 100.0
                LabeledContent(L("ane.popover.dustseg")) {
                    Text(String(format: "%.1f%% ANE (%d/%d ops)", pct, r.anePreferredOps, r.totalOps))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(r.isANEActive ? .green : .orange)
                }
                .font(.caption)
            } else {
                LabeledContent(L("ane.popover.dustseg"), value: L("ane.popover.optional_missing"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            if let c = tel.classifierReport {
                let pct = Double(c.aneFraction) * 100.0
                LabeledContent(L("ane.popover.classifier")) {
                    Text(String(format: "%.1f%% ANE (%d/%d ops)", pct, c.anePreferredOps, c.totalOps))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(c.isANEActive ? .green : .secondary)
                }
                .font(.caption)
            }

            LabeledContent(L("ane.popover.vision")) {
                Text(L("ane.popover.ready"))
                    .font(.caption)
                    .foregroundStyle(.green)
            }
            .font(.caption)

            if let s = tel.sam2EncoderReport {
                let pct = Double(s.aneFraction) * 100.0
                LabeledContent(L("ane.popover.sam2")) {
                    Text(String(format: "%.1f%% ANE (%d/%d ops)", pct, s.anePreferredOps, s.totalOps))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.green)
                }
                .font(.caption)
            } else {
                LabeledContent(L("ane.popover.sam2"), value: L("ane.popover.optional_missing"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            if let ms = tel.lastDenseANEElapsedMs {
                LabeledContent(L("summary.elapsed"), value: String(format: "%.1f ms", ms))
                    .font(.caption)
            }

            HStack {
                Spacer()
                Button(L("ane.popover.refresh")) {
                    Task { await viewModel.refreshANETelemetry() }
                }
                .controlSize(.small)
                .disabled(tel.isInspecting)
            }
        }
        .padding(14)
        .frame(width: 340)
    }

    // MARK: - Window Toolbar

    @ToolbarContentBuilder
    private var workspaceToolbar: some ToolbarContent {
        ToolbarItemGroup(placement: .primaryAction) {
            Button {
                viewModel.selectSubjectAuto()
            } label: {
                Label(L("zones.select_subject"), systemImage: "person.crop.rectangle")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help(L("zones.select_subject"))
            .accessibilityIdentifier("toolbar.select_subject_button")

            Button {
                viewModel.autoDetectMaterialZones()
            } label: {
                Label(L("zones.auto_material"), systemImage: "rectangle.3.group")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help(L("zones.auto_material"))
            .accessibilityIdentifier("toolbar.auto_zones_button")

            Button {
                viewModel.undo()
            } label: {
                Label(L("menu.undo"), systemImage: "arrow.uturn.backward")
            }
            .disabled(!viewModel.canUndo || viewModel.isBusy)
            .help("\(L("menu.undo")) (⌘Z)")
            .accessibilityIdentifier("toolbar.undo_button")

            Button {
                viewModel.redo()
            } label: {
                Label(L("menu.redo"), systemImage: "arrow.uturn.forward")
            }
            .disabled(!viewModel.canRedo || viewModel.isBusy)
            .help("\(L("menu.redo")) (⇧⌘Z)")
            .accessibilityIdentifier("toolbar.redo_button")

            Button {
                viewModel.resetToOriginal()
            } label: {
                Label(L("action.reset"), systemImage: "arrow.counterclockwise")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help("\(L("menu.reset")) (⌘R)")
            .accessibilityIdentifier("toolbar.reset_button")

            Button {
                viewModel.rerunAutoClean()
            } label: {
                Label(L("action.clean"), systemImage: "wand.and.rays")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help(L("menu.rerun_clean"))
            .accessibilityIdentifier("toolbar.clean_button")

            Button {
                viewModel.presentBatchSheet()
            } label: {
                Label(L("action.batch"), systemImage: "square.stack.3d.up")
            }
            .disabled(viewModel.galleryItems.isEmpty)
            .help("\(L("menu.batch_export")) (⇧⌘E)")
            .accessibilityIdentifier("toolbar.batch_button")

            Button {
                viewModel.exportPanel()
            } label: {
                Label(L("action.export"), systemImage: "square.and.arrow.up")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help("\(L("menu.export")) (⌘E)")
            .accessibilityIdentifier("toolbar.export_button")
        }
    }

    // MARK: - Single-Key Shortcuts

    private var hiddenShortcutButtons: some View {
        Group {
            Button("") { viewModel.activeTool = .panInspect }.keyboardShortcut("v", modifiers: [])
            Button("") { viewModel.activeTool = .autoMaskBrush }.keyboardShortcut("a", modifiers: [])
            Button("") { viewModel.activeTool = .protectBrush }.keyboardShortcut("p", modifiers: [])
            Button("") { viewModel.activeTool = .sam2Click }.keyboardShortcut("s", modifiers: [])
            Button("") { viewModel.activeTool = .maskBrush }.keyboardShortcut("b", modifiers: [])
            Button("") { viewModel.activeTool = .maskEraser }.keyboardShortcut("e", modifiers: [])
            Button("") { viewModel.activeTool = .spotHeal }.keyboardShortcut("j", modifiers: [])
            Button("") { viewModel.activeTool = .hairTrace }.keyboardShortcut("l", modifiers: [])
            Button("") { viewModel.toggleBeforeAfter() }.keyboardShortcut("\\", modifiers: [])
            Button("") { viewModel.adjustBrushRadius(delta: -2.0) }.keyboardShortcut("[", modifiers: [])
            Button("") { viewModel.adjustBrushRadius(delta: 2.0) }.keyboardShortcut("]", modifiers: [])
        }
        .frame(width: 0, height: 0)
        .opacity(0)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    // MARK: - Drag & Drop Helper

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        var matched = false
        for provider in providers where provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            matched = true
            provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                let url: URL?
                if let data = item as? Data {
                    url = URL(dataRepresentation: data, relativeTo: nil)
                } else if let direct = item as? URL {
                    url = direct
                } else {
                    url = nil
                }
                if let url {
                    Task { @MainActor in
                        viewModel.openURLs([url])
                    }
                }
            }
        }
        return matched
    }
}
