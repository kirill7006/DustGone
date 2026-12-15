import AppKit
import DustGoneCore
import SwiftUI

private enum RecipeDestinationKind: String, CaseIterable, Identifiable {
    case subfolder
    case customFolder
    case mirrorTree

    var id: String { rawValue }
}

private enum RecipeFormatKind: String, CaseIterable, Identifiable {
    case tiffLZW
    case tiffUncompressed
    case tiffPackBits
    case png
    case jpeg

    var id: String { rawValue }

    init(from format: ImageFormat) {
        switch format {
        case .tiffLZW: self = .tiffLZW
        case .tiffUncompressed: self = .tiffUncompressed
        case .tiffPackBits: self = .tiffPackBits
        case .png: self = .png
        case .jpeg: self = .jpeg
        }
    }

    func toImageFormat(jpegQuality: Float) -> ImageFormat {
        switch self {
        case .tiffLZW: return .tiffLZW
        case .tiffUncompressed: return .tiffUncompressed
        case .tiffPackBits: return .tiffPackBits
        case .png: return .png
        case .jpeg: return .jpeg(quality: jpegQuality)
        }
    }

    @MainActor
    var localizedTitle: String {
        switch self {
        case .tiffLZW: return L("batch.format.tiff_lzw")
        case .tiffUncompressed: return L("batch.format.tiff_uncompressed")
        case .tiffPackBits: return L("batch.format.tiff_packbits")
        case .png: return L("batch.format.png16")
        case .jpeg: return L("batch.format.jpeg")
        }
    }
}

/// Non-blocking Export Recipes & Batch Queue drawer that docks inside `MainWorkspaceView`
/// so photographers can continue inspecting and retouching images while exports run.
public struct ExportQueuePanelView: View {
    @Bindable var viewModel: AppViewModel
    @State private var isSavePresetPopoverPresented: Bool = false
    @State private var newPresetName: String = ""

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        VStack(alignment: .leading, spacing: 10) {
            headerBar
            Divider()

            HStack(alignment: .top, spacing: 14) {
                recipeEditorColumn
                    .frame(minWidth: 330, idealWidth: 370, maxWidth: 420)

                Divider()

                queueListColumn
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .padding(12)
        .background(.bar)
        .accessibilityIdentifier("export_queue.panel")
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "square.stack.3d.up")
                .foregroundStyle(.tint)
            Text(L("batch.title"))
                .font(.headline)

            if viewModel.isBatchRunning {
                ProgressView()
                    .controlSize(.small)
                Text(LF("batch.workers_active", viewModel.batchActiveWorkers))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            Spacer()

            if viewModel.batchTotalCount > 0 {
                HStack(spacing: 8) {
                    ProgressView(
                        value: Double(viewModel.batchCompletedCount),
                        total: Double(max(1, viewModel.batchTotalCount))
                    )
                    .frame(width: 120)
                    Text(etaSummaryText)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }

            Button {
                viewModel.isExportQueuePresented = false
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
            .help(L("batch.close"))
            .accessibilityLabel(L("batch.close"))
            .accessibilityIdentifier("export_queue.close_button")
        }
    }

    private var etaSummaryText: String {
        let base = LF("batch.progress_summary", viewModel.batchCompletedCount, viewModel.batchTotalCount, viewModel.batchFailedCount)
        if let eta = viewModel.batchETASeconds, viewModel.isBatchRunning, eta >= 0.5 {
            return "\(base) • \(LF("batch.eta_seconds", Int(eta.rounded())))"
        }
        return base
    }

    // MARK: - Recipe Editor

    private var recipeEditorColumn: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Text(L("recipe.preset"))
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(.secondary)
                    Spacer()

                    Picker("", selection: Binding(
                        get: { viewModel.activeExportRecipe.id },
                        set: { newID in
                            if let found = viewModel.savedExportRecipes.first(where: { $0.id == newID }) {
                                viewModel.selectExportRecipe(found)
                            }
                        }
                    )) {
                        ForEach(viewModel.savedExportRecipes) { preset in
                            Text(preset.name).tag(preset.id)
                        }
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .controlSize(.small)
                    .frame(maxWidth: 190)
                    .accessibilityIdentifier("recipe.preset_picker")

                    Button {
                        newPresetName = viewModel.activeExportRecipe.name + " Copy"
                        isSavePresetPopoverPresented = true
                    } label: {
                        Image(systemName: "plus.square.on.square")
                    }
                    .buttonStyle(.borderless)
                    .help(L("recipe.save_as"))
                    .accessibilityLabel(L("recipe.save_as"))
                    .accessibilityIdentifier("recipe.save_preset_button")
                    .popover(isPresented: $isSavePresetPopoverPresented) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(L("recipe.save_as"))
                                .font(.headline)
                            TextField(L("recipe.preset_name_placeholder"), text: $newPresetName)
                                .textFieldStyle(.roundedBorder)
                                .frame(width: 220)
                                .accessibilityIdentifier("recipe.preset_name_field")
                            HStack {
                                Spacer()
                                Button(L("action.cancel")) {
                                    isSavePresetPopoverPresented = false
                                }
                                Button(L("recipe.save_confirm")) {
                                    viewModel.saveActiveRecipeAsNewPreset(name: newPresetName)
                                    isSavePresetPopoverPresented = false
                                }
                                .buttonStyle(.borderedProminent)
                                .disabled(newPresetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                            }
                        }
                        .padding(12)
                    }

                    if !viewModel.activeExportRecipe.isBuiltIn {
                        Button(role: .destructive) {
                            viewModel.deleteExportRecipe(id: viewModel.activeExportRecipe.id)
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .help(L("recipe.delete"))
                        .accessibilityLabel(L("recipe.delete"))
                        .accessibilityIdentifier("recipe.delete_preset_button")
                    }
                }

                // Destination Mode
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("recipe.destination"))
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)

                    Picker("", selection: destinationKindBinding) {
                        Text(L("recipe.dest.subfolder")).tag(RecipeDestinationKind.subfolder)
                        Text(L("recipe.dest.custom")).tag(RecipeDestinationKind.customFolder)
                        Text(L("recipe.dest.mirror")).tag(RecipeDestinationKind.mirrorTree)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .controlSize(.small)
                    .disabled(viewModel.isBatchRunning)
                    .accessibilityIdentifier("recipe.destination_mode_picker")

                    destinationDetailControls
                }

                // Naming Template + Live Preview
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        Text(L("recipe.naming_template"))
                            .font(.caption.weight(.medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text("{name} {profile} {counter}")
                            .font(.caption2.monospaced())
                            .foregroundStyle(.tertiary)
                    }
                    TextField("{name}", text: namingTemplateBinding)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.small)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("recipe.naming_template_field")

                    let previewSample = viewModel.activeItem?.fileName ?? "IMG_0001.tiff"
                    let previewStr = viewModel.activeExportRecipe.previewOutputPath(
                        sampleFileName: previewSample,
                        profile: viewModel.profile,
                        counter: 1
                    )
                    Text(LF("recipe.preview_path", previewStr))
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .accessibilityIdentifier("recipe.live_preview_label")
                }

                // Format, Bit Depth, JPEG Quality, sRGB
                HStack(spacing: 8) {
                    Picker(L("batch.format"), selection: formatKindBinding) {
                        ForEach(RecipeFormatKind.allCases) { kind in
                            Text(kind.localizedTitle).tag(kind)
                        }
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .controlSize(.small)
                    .disabled(viewModel.isBatchRunning)
                    .accessibilityIdentifier("recipe.format_picker")

                    if viewModel.activeExportRecipe.effectiveFormat.supports16Bit {
                        Picker("", selection: bitDepthBinding) {
                            Text("16-bit").tag(16)
                            Text("8-bit").tag(8)
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                        .controlSize(.small)
                        .frame(width: 78)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("recipe.bit_depth_picker")
                    }
                }

                if case .jpeg = viewModel.activeExportRecipe.format {
                    HStack {
                        Text(L("recipe.jpeg_quality"))
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Slider(value: jpegQualityBinding, in: 0.5...1.0, step: 0.02)
                            .controlSize(.small)
                            .accessibilityIdentifier("recipe.jpeg_quality_slider")
                        Text("\(Int((viewModel.activeExportRecipe.jpegQuality * 100).rounded()))%")
                            .font(.caption.monospacedDigit())
                            .frame(width: 38, alignment: .trailing)
                    }
                }

                Toggle(L("batch.full_auto_untouched"), isOn: $viewModel.batchFullAutoForUntouched)
                    .toggleStyle(.checkbox)
                    .font(.caption)
                    .disabled(viewModel.isBatchRunning)
                    .accessibilityIdentifier("batch.full_auto_untouched_toggle")

                HStack(spacing: 12) {
                    Toggle(L("recipe.convert_srgb"), isOn: convertToSRGBBinding)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("recipe.convert_srgb_toggle")

                    Toggle(L("batch.include_uncertain"), isOn: $viewModel.batchIncludeUncertain)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("batch.include_uncertain_toggle")
                }

                // Collision Policy & Post-Export Action (None / Reveal in Finder ONLY)
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("recipe.collision"))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Picker("", selection: collisionPolicyBinding) {
                            Text(L("recipe.collision.suffix")).tag(ExportCollisionPolicy.appendNumericSuffix)
                            Text(L("recipe.collision.skip")).tag(ExportCollisionPolicy.skipExisting)
                            Text(L("recipe.collision.overwrite")).tag(ExportCollisionPolicy.overwritePreviousExport)
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                        .controlSize(.small)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("recipe.collision_picker")
                    }

                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("recipe.post_action"))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Picker("", selection: postActionBinding) {
                            Text(L("recipe.post_action.none")).tag(ExportPostAction.none)
                            Text(L("recipe.post_action.reveal_in_finder")).tag(ExportPostAction.revealInFinder)
                        }
                        .pickerStyle(.menu)
                        .labelsHidden()
                        .controlSize(.small)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("recipe.post_action_picker")
                    }
                }
            }
            .padding(.trailing, 4)
        }
    }

    @ViewBuilder
    private var destinationDetailControls: some View {
        switch viewModel.activeExportRecipe.destinationMode {
        case .subfolderNextToOriginal(let sub):
            HStack(spacing: 6) {
                Text(L("recipe.subfolder_name"))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                TextField("Cleaned", text: Binding(
                    get: { sub },
                    set: { newSub in
                        updateRecipe { $0.destinationMode = .subfolderNextToOriginal(newSub) }
                    }
                ))
                .textFieldStyle(.roundedBorder)
                .controlSize(.small)
                .disabled(viewModel.isBatchRunning)
                .accessibilityIdentifier("recipe.subfolder_field")
            }

        case .customFolder(let folder):
            HStack(spacing: 6) {
                Text(folder.path)
                    .font(.caption)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(L("batch.choose_folder")) {
                    if let url = viewModel.chooseRecipeCustomFolder() {
                        updateRecipe { $0.destinationMode = .customFolder(url) }
                    }
                }
                .controlSize(.small)
                .disabled(viewModel.isBatchRunning)
                .accessibilityIdentifier("recipe.choose_custom_folder_button")
            }

        case .mirrorSubfolderTree(let baseRoot, let outRoot):
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(L("recipe.mirror_base"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .frame(width: 58, alignment: .leading)
                    Text(baseRoot.path)
                        .font(.caption2)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button(L("batch.choose_folder")) {
                        if let url = viewModel.chooseRecipeCustomFolder() {
                            updateRecipe { $0.destinationMode = .mirrorSubfolderTree(baseRoot: url, outputRoot: outRoot) }
                        }
                    }
                    .controlSize(.mini)
                    .disabled(viewModel.isBatchRunning)
                }
                HStack(spacing: 6) {
                    Text(L("recipe.mirror_output"))
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .frame(width: 58, alignment: .leading)
                    Text(outRoot.path)
                        .font(.caption2)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button(L("batch.choose_folder")) {
                        if let url = viewModel.chooseRecipeCustomFolder() {
                            updateRecipe { $0.destinationMode = .mirrorSubfolderTree(baseRoot: baseRoot, outputRoot: url) }
                        }
                    }
                    .controlSize(.mini)
                    .disabled(viewModel.isBatchRunning)
                }
            }
        }
    }

    // MARK: - Queue Table & Actions

    private var queueListColumn: some View {
        VStack(alignment: .leading, spacing: 8) {
            List {
                ForEach($viewModel.batchItems) { $item in
                    HStack(spacing: 8) {
                        Toggle("", isOn: $item.isIncluded)
                            .labelsHidden()
                            .toggleStyle(.checkbox)
                            .disabled(viewModel.isBatchRunning)

                        VStack(alignment: .leading, spacing: 1) {
                            Text(item.fileName)
                                .font(.callout)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            if let err = item.errorMessage, !err.isEmpty {
                                Text(err)
                                    .font(.caption2)
                                    .foregroundStyle(item.skipped ? Color.secondary : Color.red)
                                    .lineLimit(1)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)

                        statusPill(item.status, skipped: item.skipped)

                        Text(item.status == .completed && !item.skipped ? "\(item.appliedCount)/\(item.detectedCount)" : "—")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 56, alignment: .trailing)

                        Text(item.elapsedSeconds > 0 ? String(format: "%.2fs", item.elapsedSeconds) : "—")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 48, alignment: .trailing)

                        if item.status == .pending || item.status == .processing {
                            Button {
                                viewModel.cancelQueueItem(id: item.id)
                            } label: {
                                Image(systemName: "xmark.circle")
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .help(L("action.cancel"))
                            .accessibilityIdentifier("export_queue.cancel_item_\(item.fileName)")
                        } else if item.status == .failed || item.status == .cancelled {
                            Button {
                                viewModel.retryQueueItem(id: item.id)
                            } label: {
                                Image(systemName: "arrow.clockwise")
                                    .foregroundStyle(.tint)
                            }
                            .buttonStyle(.plain)
                            .disabled(viewModel.isBatchRunning)
                            .help(L("batch.retry"))
                            .accessibilityIdentifier("export_queue.retry_item_\(item.fileName)")
                        } else if item.status == .completed, let outURL = item.outputURL, !item.skipped {
                            Button {
                                NSWorkspace.shared.activateFileViewerSelecting([outURL])
                            } label: {
                                Image(systemName: "folder")
                                    .foregroundStyle(.secondary)
                            }
                            .buttonStyle(.plain)
                            .help(L("recipe.post_action.reveal_in_finder"))
                            .accessibilityIdentifier("export_queue.reveal_item_\(item.fileName)")
                        }
                    }
                    .padding(.vertical, 1)
                }
            }
            .listStyle(.bordered(alternatesRowBackgrounds: true))
            .accessibilityIdentifier("batch.queue_list")

            HStack(spacing: 8) {
                if viewModel.isBatchRunning {
                    Button(L("action.cancel"), role: .cancel) {
                        viewModel.cancelBatch()
                    }
                    .accessibilityIdentifier("batch.cancel_button")
                } else if let summary = viewModel.batchSummary,
                          let firstOut = summary.items.first(where: { $0.status == .completed && !$0.skipped })?.outputPath {
                    let outURL = URL(fileURLWithPath: firstOut)
                    Button {
                        NSWorkspace.shared.activateFileViewerSelecting([outURL])
                    } label: {
                        Label(L("recipe.post_action.reveal_in_finder"), systemImage: "folder")
                    }
                    .controlSize(.small)
                    .accessibilityIdentifier("batch.reveal_output_button")
                }

                Spacer()

                let editedCount = viewModel.galleryItems.filter(\.hasEdits).count
                Button(LF("batch.export_edited_count", editedCount)) {
                    viewModel.startRecipeBatch(scope: .edited)
                }
                .disabled(viewModel.isBatchRunning || editedCount == 0)
                .accessibilityIdentifier("batch.export_edited_button")

                Button(L("batch.export_selected")) {
                    viewModel.startRecipeBatch(scope: .selected)
                }
                .disabled(viewModel.isBatchRunning || viewModel.batchItems.allSatisfy { !$0.isIncluded })
                .accessibilityIdentifier("batch.export_selected_button")

                Button(L("batch.export_all")) {
                    viewModel.startRecipeBatch(scope: .all)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isBatchRunning || viewModel.batchItems.isEmpty)
                .accessibilityIdentifier("batch.export_all_button")
            }
        }
    }

    // MARK: - Bindings & Helpers

    private func updateRecipe(_ mutate: (inout ExportRecipe) -> Void) {
        var copy = viewModel.activeExportRecipe
        mutate(&copy)
        viewModel.updateCustomRecipe(copy)
    }

    private var destinationKindBinding: Binding<RecipeDestinationKind> {
        Binding(
            get: {
                switch viewModel.activeExportRecipe.destinationMode {
                case .subfolderNextToOriginal: return .subfolder
                case .customFolder: return .customFolder
                case .mirrorSubfolderTree: return .mirrorTree
                }
            },
            set: { kind in
                let fallbackDir = viewModel.galleryItems.first?.url.deletingLastPathComponent()
                    ?? FileManager.default.urls(for: .picturesDirectory, in: .userDomainMask).first
                    ?? URL(fileURLWithPath: NSTemporaryDirectory())
                let outDir = fallbackDir.appendingPathComponent("DustGone_Output", isDirectory: true)
                updateRecipe {
                    switch kind {
                    case .subfolder:
                        $0.destinationMode = .subfolderNextToOriginal("Cleaned")
                    case .customFolder:
                        $0.destinationMode = .customFolder(outDir)
                    case .mirrorTree:
                        $0.destinationMode = .mirrorSubfolderTree(baseRoot: fallbackDir, outputRoot: outDir)
                    }
                }
            }
        )
    }

    private var namingTemplateBinding: Binding<String> {
        Binding(
            get: { viewModel.activeExportRecipe.namingTemplate },
            set: { val in updateRecipe { $0.namingTemplate = val } }
        )
    }

    private var formatKindBinding: Binding<RecipeFormatKind> {
        Binding(
            get: { RecipeFormatKind(from: viewModel.activeExportRecipe.format) },
            set: { kind in
                updateRecipe {
                    $0.format = kind.toImageFormat(jpegQuality: $0.jpegQuality)
                    if !$0.format.supports16Bit {
                        $0.bitDepth = 8
                    }
                }
            }
        )
    }

    private var bitDepthBinding: Binding<Int> {
        Binding(
            get: { viewModel.activeExportRecipe.effectiveBitDepth ?? 16 },
            set: { depth in updateRecipe { $0.bitDepth = depth } }
        )
    }

    private var jpegQualityBinding: Binding<Double> {
        Binding(
            get: { Double(viewModel.activeExportRecipe.jpegQuality) },
            set: { q in
                updateRecipe {
                    $0.jpegQuality = Float(q)
                    if case .jpeg = $0.format {
                        $0.format = .jpeg(quality: Float(q))
                    }
                }
            }
        )
    }

    private var convertToSRGBBinding: Binding<Bool> {
        Binding(
            get: { viewModel.activeExportRecipe.convertToSRGB },
            set: { val in updateRecipe { $0.convertToSRGB = val } }
        )
    }

    private var collisionPolicyBinding: Binding<ExportCollisionPolicy> {
        Binding(
            get: { viewModel.activeExportRecipe.collisionPolicy },
            set: { val in updateRecipe { $0.collisionPolicy = val } }
        )
    }

    private var postActionBinding: Binding<ExportPostAction> {
        Binding(
            get: { viewModel.activeExportRecipe.postExportAction },
            set: { val in updateRecipe { $0.postExportAction = val } }
        )
    }

    @ViewBuilder
    private func statusPill(_ status: BatchItemStatus, skipped: Bool) -> some View {
        let (title, color): (String, Color) = {
            if skipped && status == .completed {
                return (L("batch.status.skipped"), .secondary)
            }
            switch status {
            case .pending: return (L("batch.status.pending"), .secondary)
            case .processing: return (L("batch.status.processing"), .blue)
            case .completed: return (L("batch.status.completed"), .green)
            case .failed: return (L("batch.status.failed"), .red)
            case .cancelled: return (L("batch.status.cancelled"), .orange)
            }
        }()

        Text(title)
            .font(.caption2.weight(.medium))
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(color.opacity(0.16))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }
}

/// Optional sheet wrapper around `ExportQueuePanelView` if invoked modally.
public struct BatchSheetView: View {
    @Bindable var viewModel: AppViewModel

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        ExportQueuePanelView(viewModel: viewModel)
            .frame(minWidth: 780, minHeight: 460)
    }
}

/// Copy / Apply Settings & Zones Sheet (`⇧⌘V`).
public struct CopyApplySheetView: View {
    @Bindable var viewModel: AppViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var scope: CopyApplyScope = .both
    @State private var target: CopyApplyTarget = .selected

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        VStack(alignment: .leading, spacing: 14) {
            Text(L("copy_apply.title"))
                .font(.title3.weight(.semibold))
            Text(L("copy_apply.subtitle"))
                .font(.callout)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 6) {
                Text(L("copy_apply.scope_label"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Picker("", selection: $scope) {
                    ForEach(CopyApplyScope.allCases) { s in
                        Text(s.localizedTitle).tag(s)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .accessibilityIdentifier("copy_apply.scope_picker")
            }

            VStack(alignment: .leading, spacing: 6) {
                Text(L("copy_apply.target_label"))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                Picker("", selection: $target) {
                    ForEach(CopyApplyTarget.allCases) { t in
                        Text(t.localizedTitle).tag(t)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .accessibilityIdentifier("copy_apply.target_picker")
            }

            HStack {
                Spacer()
                Button(L("action.cancel")) {
                    viewModel.isCopyApplySheetPresented = false
                    dismiss()
                }
                .keyboardShortcut(.cancelAction)

                Button(L("copy_apply.apply_button")) {
                    viewModel.applyCopiedEditSettings(scope: scope, target: target)
                    viewModel.isCopyApplySheetPresented = false
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .accessibilityIdentifier("copy_apply.confirm_button")
            }
        }
        .padding(20)
        .frame(width: 420)
        .accessibilityIdentifier("copy_apply.sheet")
    }
}
