import AppKit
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
                .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
                    handleDrop(providers: providers)
                }
                .navigationSplitViewColumnWidth(min: 215, ideal: 250, max: 305)
        } detail: {
            HSplitView {
                centerCanvasStage
                    .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
                        handleDrop(providers: providers)
                    }
                    .frame(minWidth: 420, maxWidth: .infinity, maxHeight: .infinity)
                    .layoutPriority(1)

                if viewModel.isInspectorPresented {
                    InspectorView(viewModel: viewModel)
                        .frame(minWidth: 280, idealWidth: 320, maxWidth: 380, maxHeight: .infinity)
                }
            }
        }
        .navigationSplitViewStyle(.balanced)
        .navigationTitle(viewModel.navigationTitleText)
        .navigationSubtitle(viewModel.navigationSubtitleText)
        .toolbar {
            workspaceToolbar
        }
        .sheet(isPresented: $viewModel.isCopyApplySheetPresented) {
            CopyApplySheetView(viewModel: viewModel)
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
        .background(
            WindowKeyMonitorView(viewModel: viewModel)
                .frame(width: 0, height: 0)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        )
    }

    // MARK: - Left Sidebar Gallery

    private var sidebarGallery: some View {
        VStack(spacing: 0) {
            VStack(spacing: 8) {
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

                if !viewModel.galleryItems.isEmpty {
                    Picker("", selection: $viewModel.galleryFilter) {
                        ForEach(GalleryFilter.allCases) { f in
                            Text(f.localizedTitle).tag(f)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)
                    .id("sidebar.filter.\(LocalizationManager.shared.effectiveLanguage)")
                    .accessibilityIdentifier("sidebar.filter_picker")

                    if viewModel.isPreparingGallery {
                        HStack(spacing: 6) {
                            ProgressView(
                                value: Double(viewModel.prepareCompletedCount),
                                total: Double(max(1, viewModel.prepareTotalCount))
                            )
                            .progressViewStyle(.linear)
                            Text(LF("sidebar.preparing_progress", viewModel.prepareCompletedCount, viewModel.prepareTotalCount))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Button {
                                viewModel.cancelGalleryPreparation()
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.borderless)
                            .accessibilityIdentifier("sidebar.cancel_prepare_button")
                        }
                    } else if viewModel.unpreparedGalleryCount > 0 {
                        Button {
                            viewModel.prepareUnprocessedGalleryItems()
                        } label: {
                            Label(LF("sidebar.clean_unprocessed", viewModel.unpreparedGalleryCount), systemImage: "sparkles")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .buttonStyle(.bordered)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("sidebar.clean_unprocessed_button")
                    } else {
                        Label(L("sidebar.all_prepared"), systemImage: "checkmark.circle.fill")
                            .font(.caption)
                            .foregroundStyle(.green)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .accessibilityIdentifier("sidebar.all_prepared_label")
                    }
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
                    get: { viewModel.selectedGalleryIDs },
                    set: { newSet in
                        let previous = viewModel.selectedGalleryIDs
                        viewModel.selectedGalleryIDs = newSet
                        viewModel.syncBatchSelectionFlags()
                        if newSet.count == 1, let single = newSet.first {
                            viewModel.selectGalleryItem(id: single)
                        } else if let added = newSet.subtracting(previous).first, newSet.count <= 2 {
                            // Keep active image or open newly clicked item when extending single selection
                            if previous.isEmpty {
                                viewModel.selectGalleryItem(id: added)
                            }
                        }
                    }
                )) {
                    ForEach(viewModel.filteredGalleryItems) { item in
                        galleryRow(item)
                            .tag(item.id)
                            .contextMenu {
                                Button {
                                    viewModel.selectGalleryItem(id: item.id)
                                } label: {
                                    Label(L("sidebar.open_item"), systemImage: "photo")
                                }
                                Button {
                                    viewModel.copyCurrentEditSettings()
                                } label: {
                                    Label(L("action.copy_settings"), systemImage: "doc.on.doc")
                                }
                                .disabled(viewModel.session == nil)
                                Divider()
                                Button(role: .destructive) {
                                    viewModel.removeGalleryItem(id: item.id)
                                } label: {
                                    Label(L("sidebar.remove_item"), systemImage: "trash")
                                }
                            }
                    }
                }
                .listStyle(.sidebar)
                .accessibilityIdentifier("sidebar.gallery_list")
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
        let isActive = (item.id == viewModel.activeItemID)
        return HStack(spacing: 10) {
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
            .overlay(
                RoundedRectangle(cornerRadius: 5)
                    .strokeBorder(isActive ? Color.accentColor : Color.clear, lineWidth: 2)
            )

            VStack(alignment: .leading, spacing: 3) {
                Text(item.fileName)
                    .font(.callout.weight(isActive ? .semibold : .medium))
                    .lineLimit(1)
                    .truncationMode(.middle)

                HStack(spacing: 4) {
                    if let depth = item.bitDepth {
                        Text(LF("sidebar.bit_depth_badge", depth))
                            .font(.caption2.monospacedDigit().weight(.medium))
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Color.primary.opacity(0.10))
                            .foregroundStyle(.primary)
                            .clipShape(Capsule())
                    }
                    if item.hasEdits {
                        Text(L("sidebar.badge.edited"))
                            .font(.caption2.weight(.medium))
                            .lineLimit(1)
                            .fixedSize(horizontal: true, vertical: false)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(isActive ? Color.white.opacity(0.24) : Color.accentColor.opacity(0.16))
                            .foregroundStyle(isActive ? Color.white : Color.accentColor)
                            .clipShape(Capsule())
                    }
                    if let exportStatus = item.exportStatus {
                        galleryExportBadge(exportStatus)
                    } else {
                        if item.preparationStatus == .preparing {
                            ProgressView()
                                .controlSize(.mini)
                        } else if item.preparationStatus == .queued {
                            Image(systemName: "clock")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        } else if item.preparationStatus == .prepared {
                            Image(systemName: "checkmark.circle.fill")
                                .font(.caption2)
                                .foregroundStyle(.green)
                        } else if item.preparationStatus == .failed {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }
                        if let applied = item.appliedCount {
                            Text(LF("sidebar.defects_badge", applied))
                                .font(.caption2.monospacedDigit())
                                .lineLimit(1)
                                .fixedSize(horizontal: true, vertical: false)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
        }
        .padding(.vertical, 2)
    }

    @ViewBuilder
    private func galleryExportBadge(_ status: BatchItemStatus) -> some View {
        let (title, color): (String, Color) = {
            switch status {
            case .pending: return (L("sidebar.badge.queued"), .secondary)
            case .processing: return (L("sidebar.badge.exporting"), .blue)
            case .completed: return (L("sidebar.badge.done"), .green)
            case .failed: return (L("batch.status.failed"), .red)
            case .cancelled: return (L("batch.status.cancelled"), .orange)
            }
        }()
        Text(title)
            .font(.caption2.weight(.medium))
            .padding(.horizontal, 5)
            .padding(.vertical, 1)
            .background(color.opacity(0.16))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }

    // MARK: - Center Canvas Stage

    private var centerCanvasStage: some View {
        VStack(spacing: 0) {
            if viewModel.activeItem != nil {
                studioToolStrip
                Divider()
            }

            ZStack(alignment: .bottom) {
                if viewModel.activeItem != nil {
                    PhotoCanvasNSView(viewModel: viewModel)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .clipped()
                        .accessibilityIdentifier("canvas.viewport")
                } else {
                    emptyCanvasState
                }

                if viewModel.isSpotCheckEnabled && viewModel.activeItem != nil {
                    VStack {
                        HStack {
                            Label(L("spot_check.banner"), systemImage: "eye.trianglebadge.exclamationmark")
                                .font(.caption.weight(.semibold))
                                .padding(.horizontal, 10)
                                .padding(.vertical, 5)
                                .background(.regularMaterial, in: Capsule())
                                .overlay(Capsule().strokeBorder(Color.accentColor.opacity(0.55), lineWidth: 1))
                                .shadow(color: .black.opacity(0.18), radius: 6, y: 2)
                                .padding(12)
                                .accessibilityIdentifier("canvas.spot_check_banner")
                            Spacer()
                        }
                        Spacer()
                    }
                    .allowsHitTesting(false)
                }

                if viewModel.selectedCandidatePositionText != nil && viewModel.activeItem != nil {
                    VStack {
                        HStack {
                            Spacer()
                            defectJumpHUD
                                .padding(12)
                        }
                        Spacer()
                    }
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
            .clipped()

            if viewModel.isExportQueuePresented {
                Divider()
                ExportQueuePanelView(viewModel: viewModel)
                    .frame(height: 290)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }

            Divider()
            bottomStatusBar
        }
        .clipped()
    }

    private func toolStripButton(for tool: WorkspaceTool) -> some View {
        let isSAM2Unavailable = (tool == .sam2Click && !viewModel.isSAM2Available)
        let helpText: String = isSAM2Unavailable
            ? L("tool.sam2_not_installed_tip")
            : "\(tool.localizedTitle) (\(tool.shortcutHint))"
        return Button {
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

    private var studioToolStrip: some View {
        let retouchTools: [WorkspaceTool] = [.panInspect, .spotHeal, .smudgeSpot, .hairTrace, .maskBrush, .maskEraser, .sampleDust]
        let zoneTools: [WorkspaceTool] = [.autoMaskBrush, .protectBrush, .sam2Click]
        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 10) {
                // Retouch & Inspection Tools
                HStack(spacing: 2) {
                    ForEach(retouchTools) { tool in
                        toolStripButton(for: tool)
                    }

                    Divider()
                        .frame(height: 16)
                        .padding(.horizontal, 3)

                    ForEach(zoneTools) { tool in
                        toolStripButton(for: tool)
                    }

                    Divider()
                        .frame(height: 16)
                        .padding(.horizontal, 3)

                    // Spot Check (H)
                    Button {
                        viewModel.toggleSpotCheck()
                    } label: {
                        Image(systemName: "sparkle.magnifyingglass")
                            .frame(width: 24, height: 22)
                    }
                    .buttonStyle(.borderless)
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(viewModel.isSpotCheckEnabled ? Color.orange.opacity(0.22) : Color.clear)
                    )
                    .foregroundStyle(viewModel.isSpotCheckEnabled ? Color.orange : Color.primary)
                    .help("\(L("tool.spot_check")) (H)")
                    .accessibilityLabel(L("tool.spot_check"))
                    .accessibilityIdentifier("tool.spot_check")

                    // Show/Hide Zones (Z)
                    Button {
                        viewModel.toggleZoneOverlay()
                    } label: {
                        Image(systemName: viewModel.showZoneOverlay ? "eye" : "eye.slash")
                            .frame(width: 24, height: 22)
                    }
                    .buttonStyle(.borderless)
                    .disabled(viewModel.zones.isEmpty)
                    .padding(.horizontal, 3)
                    .padding(.vertical, 3)
                    .background(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(viewModel.showZoneOverlay && !viewModel.zones.isEmpty ? Color.teal.opacity(0.20) : Color.clear)
                    )
                    .foregroundStyle(viewModel.showZoneOverlay && !viewModel.zones.isEmpty ? Color.teal : Color.primary)
                    .opacity(viewModel.zones.isEmpty ? 0.45 : 1.0)
                    .help("\(L("zones.show_overlay")) (Z)")
                    .accessibilityLabel(L("zones.show_overlay"))
                    .accessibilityIdentifier("canvas.toggle_zone_overlay")
                }
                .padding(3)
                .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))

                Divider()
                    .frame(height: 18)

                HStack(spacing: 4) {
                    Button {
                        viewModel.undo()
                    } label: {
                        Image(systemName: "arrow.uturn.backward")
                    }
                    .buttonStyle(.borderless)
                    .disabled(!viewModel.canUndo || viewModel.isBusy)
                    .help("\(L("menu.undo")) (⌘Z)")
                    .accessibilityLabel(L("menu.undo"))
                    .accessibilityIdentifier("studio.undo_button")

                    Button {
                        viewModel.redo()
                    } label: {
                        Image(systemName: "arrow.uturn.forward")
                    }
                    .buttonStyle(.borderless)
                    .disabled(!viewModel.canRedo || viewModel.isBusy)
                    .help("\(L("menu.redo")) (⇧⌘Z)")
                    .accessibilityLabel(L("menu.redo"))
                    .accessibilityIdentifier("studio.redo_button")

                    Button {
                        viewModel.resetToOriginal()
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                    }
                    .buttonStyle(.borderless)
                    .disabled(viewModel.session == nil || viewModel.isBusy)
                    .help("\(L("menu.reset")) (⌘R)")
                    .accessibilityLabel(L("action.reset"))
                    .accessibilityIdentifier("studio.reset_button")

                    Button {
                        viewModel.rerunAutoClean()
                    } label: {
                        Label(L("action.clean"), systemImage: "wand.and.rays")
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(viewModel.session == nil || viewModel.isBusy)
                    .help(L("menu.rerun_clean"))
                    .accessibilityIdentifier("studio.clean_button")
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
        }
        .background(.bar)
        .accessibilityIdentifier("studio.tool_strip")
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

    @ViewBuilder
    private var defectJumpHUD: some View {
        if let posText = viewModel.selectedCandidatePositionText,
           let current = viewModel.selectedCandidateID.flatMap({ id in viewModel.candidates.first(where: { $0.id == id }) }) {
            let label = current.semanticClass == .unknown
                ? L("defect.\(current.type.rawValue)")
                : L("semantic.\(current.semanticClass.rawValue)")
            HStack(spacing: 8) {
                Button {
                    viewModel.selectAdjacentCandidate(step: -1)
                } label: {
                    Image(systemName: "chevron.left")
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help("\(L("hud.defect_nav_prev")) (⇧Tab)")
                .accessibilityLabel(L("hud.defect_nav_prev"))

                Text("#\(posText)")
                    .font(.caption.monospacedDigit().weight(.semibold))

                Text("• \(label) (\(current.area) px)")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Button {
                    viewModel.toggleSelectedCandidateEnabled()
                } label: {
                    Label("X", systemImage: current.isEnabled ? "checkmark.circle.fill" : "circle.slash")
                        .font(.caption2.weight(.semibold))
                        .foregroundStyle(current.isEnabled ? Color.green : Color.secondary)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help("\(L("hud.defect_nav_toggle")) (X)")
                .accessibilityLabel(L("hud.defect_nav_toggle"))

                Button {
                    viewModel.selectAdjacentCandidate(step: 1)
                } label: {
                    Image(systemName: "chevron.right")
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help("\(L("hud.defect_nav_next")) (Tab)")
                .accessibilityLabel(L("hud.defect_nav_next"))

                Button {
                    viewModel.selectedCandidateID = nil
                } label: {
                    Image(systemName: "xmark")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .help(L("hud.defect_nav_close"))
                .accessibilityLabel(L("hud.defect_nav_close"))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.regularMaterial, in: Capsule())
            .shadow(color: .black.opacity(0.18), radius: 8, y: 2)
            .accessibilityIdentifier("canvas.defect_jump_hud")
        }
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
            .help("\(L("review.previous")) (⇧N)")
            .accessibilityLabel(L("review.previous"))

            Button {
                viewModel.selectAdjacentUncertain(step: 1)
            } label: {
                Image(systemName: "chevron.right")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .help("\(L("review.next")) (N)")
            .accessibilityLabel(L("review.next"))

            if let current {
                Button(L("review.approve")) {
                    viewModel.selectedCandidateID = current.id
                    viewModel.triageSelectedUncertainAndAdvance(approved: true)
                }
                .buttonStyle(.borderedProminent)
                .tint(.green)
                .controlSize(.small)
                .help("\(L("review.approve")) (Return)")
                .accessibilityIdentifier("review.approve_current")

                Button(L("review.reject")) {
                    viewModel.selectedCandidateID = current.id
                    viewModel.triageSelectedUncertainAndAdvance(approved: false)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("\(L("review.reject")) (Delete)")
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

    // MARK: - Apple macOS HIG Window Toolbar

    @ToolbarContentBuilder
    private var workspaceToolbar: some ToolbarContent {
        ToolbarItemGroup(placement: .principal) {
            Picker("", selection: $viewModel.viewMode) {
                ForEach(CanvasViewMode.allCases) { mode in
                    Text(mode.localizedTitle).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .id("view_mode_\(viewModel.localeRefreshToken)")
            .frame(minWidth: 260, maxWidth: 340)
            .disabled(viewModel.activeItem == nil)
            .accessibilityLabel("View Mode")
            .accessibilityIdentifier("canvas.view_mode_picker")
        }

        ToolbarItemGroup(placement: .primaryAction) {
            HStack(spacing: 2) {
                Button {
                    let next = max(0.1, viewModel.effectiveZoom / 1.5)
                    viewModel.setZoom(next)
                } label: {
                    Label("Zoom Out", systemImage: "minus.magnifyingglass")
                }
                .disabled(viewModel.session == nil)
                .accessibilityIdentifier("toolbar.zoom_out_button")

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
                        .frame(minWidth: 54)
                }
                .disabled(viewModel.session == nil)
                .accessibilityIdentifier("canvas.zoom_menu")

                Button {
                    let next = min(8.0, viewModel.effectiveZoom * 1.5)
                    viewModel.setZoom(next)
                } label: {
                    Label("Zoom In", systemImage: "plus.magnifyingglass")
                }
                .disabled(viewModel.session == nil)
                .accessibilityIdentifier("toolbar.zoom_in_button")
            }

            Button {
                viewModel.exportPanel()
            } label: {
                Label(L("action.export"), systemImage: "square.and.arrow.up")
            }
            .disabled(viewModel.session == nil || viewModel.isBusy)
            .help("\(L("menu.export")) (⌘E)")
            .accessibilityIdentifier("toolbar.export_button")

            Toggle(isOn: Binding(
                get: { viewModel.isExportQueuePresented },
                set: { _ in viewModel.toggleExportQueue() }
            )) {
                Label(L("action.export_queue"), systemImage: viewModel.isBatchRunning ? "arrow.triangle.2.circlepath" : "square.stack.3d.up")
            }
            .toggleStyle(.button)
            .disabled(viewModel.galleryItems.isEmpty)
            .help("\(L("menu.batch_export")) (⇧⌘E)")
            .accessibilityLabel(L("action.export_queue"))
            .accessibilityIdentifier("toolbar.batch_button")

            Button {
                viewModel.isInspectorPresented.toggle()
            } label: {
                Label(L("inspector.toggle"), systemImage: "sidebar.trailing")
            }
            .help("\(L("inspector.toggle")) (⌥⌘I)")
            .accessibilityLabel(L("inspector.toggle"))
            .accessibilityIdentifier("toolbar.inspector_toggle_button")
        }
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

// MARK: - Guarded Window Shortcut Monitor

/// Handles single-key studio shortcuts (`A`, `P`, `S`, `K`, `B`, `E`, `J`, `L`, `H`, `N`,
/// `Return`, `Delete`, `Hold \`, `[`, `]`, `←`, `→`) ONLY when no `NSTextView` / `NSTextField`
/// is `firstResponder` and no sheet is active, ensuring `TextField` editing in Export Recipes
/// never triggers studio tools or navigation.
private struct WindowKeyMonitorView: NSViewRepresentable {
    var viewModel: AppViewModel

    func makeNSView(context: Context) -> KeyMonitorNSView {
        let view = KeyMonitorNSView()
        view.viewModel = viewModel
        return view
    }

    func updateNSView(_ nsView: KeyMonitorNSView, context: Context) {
        nsView.viewModel = viewModel
    }

    final class KeyMonitorNSView: NSView {
        weak var viewModel: AppViewModel?
        nonisolated(unsafe) private var monitor: Any?

        override init(frame frameRect: NSRect) {
            super.init(frame: frameRect)
            installMonitor()
        }

        required init?(coder: NSCoder) {
            super.init(coder: coder)
            installMonitor()
        }

        deinit {
            if let monitor {
                NSEvent.removeMonitor(monitor)
            }
        }

        private func installMonitor() {
            monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
                guard let self,
                      let viewModel = self.viewModel,
                      let window = self.window,
                      event.window === window,
                      window.attachedSheet == nil else {
                    return event
                }

                // Critical guard: never intercept keys when a TextField / NSTextView is editing
                if let responder = window.firstResponder,
                   responder is NSTextView || responder is NSTextField {
                    return event
                }

                // Handle ⌘A for gallery multi-select when not editing text
                let cmdOnly = event.modifierFlags.intersection([.command, .control, .option, .shift])
                if event.type == .keyDown, cmdOnly == [.command],
                   event.charactersIgnoringModifiers?.lowercased() == "a" {
                    if !viewModel.galleryItems.isEmpty {
                        viewModel.selectAllGalleryItems()
                        return nil
                    }
                    return event
                }

                // Ignore events with Command, Control, or Option modifiers for single-key shortcuts
                let blockedMods = event.modifierFlags.intersection([.command, .control, .option])
                guard blockedMods.isEmpty else { return event }

                let chars = event.charactersIgnoringModifiers?.lowercased() ?? ""

                // Hold `\` (works on both EN & RU ANSI layouts via keyCode 42) for instant Before/Original preview
                if chars == "\\" || event.keyCode == 42 {
                    if event.type == .keyDown {
                        if !event.isARepeat {
                            viewModel.isHoldingBeforePreview = true
                        }
                    } else if event.type == .keyUp {
                        viewModel.isHoldingBeforePreview = false
                    }
                    return nil
                }

                guard event.type == .keyDown else { return event }

                switch event.keyCode {
                case 48: // Tab / Shift+Tab -> Navigate detected defects in reading order
                    guard !viewModel.candidates.isEmpty else { return event }
                    let step = event.modifierFlags.contains(.shift) ? -1 : 1
                    viewModel.selectAdjacentCandidate(step: step)
                    return nil
                case 123: // Left arrow
                    viewModel.selectAdjacentGalleryItem(step: -1)
                    return nil
                case 124: // Right arrow
                    viewModel.selectAdjacentGalleryItem(step: 1)
                    return nil
                case 36, 76: // Return / Enter -> Approve uncertain & advance
                    if !viewModel.uncertainCandidates.isEmpty,
                       (viewModel.mode == .semiAutomatic || viewModel.selectedCandidateID != nil) {
                        viewModel.triageSelectedUncertainAndAdvance(approved: true)
                        return nil
                    }
                    return event
                case 51, 117: // Delete / Forward Delete -> Reject uncertain & advance
                    if !viewModel.uncertainCandidates.isEmpty,
                       (viewModel.mode == .semiAutomatic || viewModel.selectedCandidateID != nil) {
                        viewModel.triageSelectedUncertainAndAdvance(approved: false)
                        return nil
                    }
                    return event
                default:
                    break
                }

                // Match both character AND physical ANSI keyCode so shortcuts work seamlessly in RU & EN keyboard layouts.
                switch (chars, event.keyCode) {
                case ("v", _), (_, 9):
                    viewModel.activeTool = .panInspect
                    return nil
                case ("a", _), (_, 0):
                    viewModel.activeTool = .autoMaskBrush
                    return nil
                case ("p", _), (_, 35):
                    viewModel.activeTool = .protectBrush
                    return nil
                case ("s", _), (_, 1):
                    viewModel.activeTool = .sam2Click
                    return nil
                case ("k", _), (_, 40):
                    viewModel.activeTool = .sampleDust
                    return nil
                case ("b", _), (_, 11):
                    viewModel.activeTool = .maskBrush
                    return nil
                case ("e", _), (_, 14):
                    viewModel.activeTool = .maskEraser
                    return nil
                case ("j", _), (_, 38):
                    viewModel.activeTool = .spotHeal
                    return nil
                case ("o", _), (_, 31):
                    viewModel.activeTool = .smudgeSpot
                    return nil
                case ("x", _), (_, 7):
                    if viewModel.selectedCandidateID != nil {
                        viewModel.toggleSelectedCandidateEnabled()
                        return nil
                    }
                    return event
                case ("l", _), (_, 37):
                    viewModel.activeTool = .hairTrace
                    return nil
                case ("h", _), (_, 4):
                    viewModel.toggleSpotCheck()
                    return nil
                case ("m", _), (_, 46):
                    viewModel.toggleMaskOverlay()
                    return nil
                case ("z", _), (_, 6):
                    viewModel.toggleZoneOverlay()
                    return nil
                case ("n", _), (_, 45):
                    let step = event.modifierFlags.contains(.shift) ? -1 : 1
                    viewModel.selectAdjacentUncertain(step: step)
                    return nil
                case ("[", _), (_, 33):
                    viewModel.adjustBrushRadius(delta: -2.0)
                    return nil
                case ("]", _), (_, 30):
                    viewModel.adjustBrushRadius(delta: 2.0)
                    return nil
                default:
                    return event
                }
            }
        }
    }
}
