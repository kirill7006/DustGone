import DustGoneCore
import SwiftUI

public struct BatchSheetView: View {
    @Bindable var viewModel: AppViewModel
    @Environment(\.dismiss) private var dismiss

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        VStack(alignment: .leading, spacing: 14) {
            // Header
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(L("batch.title"))
                        .font(.title2.weight(.semibold))
                    Text(L("batch.subtitle"))
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                if viewModel.isBatchRunning {
                    HStack(spacing: 6) {
                        ProgressView()
                            .controlSize(.small)
                        Text("\(viewModel.batchActiveWorkers)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }

            // Export configuration
            GroupBox {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        Text(L("batch.output_folder"))
                            .font(.callout.weight(.medium))
                            .frame(width: 120, alignment: .leading)
                        Text(viewModel.batchOutputFolder?.path ?? "—")
                            .font(.callout)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Button(L("batch.choose_folder")) {
                            viewModel.chooseBatchOutputFolder()
                        }
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("batch.choose_folder_button")
                    }

                    HStack {
                        Text(L("batch.format"))
                            .font(.callout.weight(.medium))
                            .frame(width: 120, alignment: .leading)
                        Picker(L("batch.format"), selection: $viewModel.batchFormatOption) {
                            ForEach(BatchExportFormatOption.allCases) { opt in
                                Text(opt.localizedTitle).tag(opt)
                            }
                        }
                        .labelsHidden()
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("batch.format_picker")
                        Spacer()
                    }

                    Toggle(L("batch.include_uncertain"), isOn: $viewModel.batchIncludeUncertain)
                        .disabled(viewModel.isBatchRunning)
                        .accessibilityIdentifier("batch.include_uncertain_toggle")
                }
                .padding(6)
            }

            // Queue Table
            List {
                ForEach($viewModel.batchItems) { $item in
                    HStack(spacing: 10) {
                        Toggle("", isOn: $item.isIncluded)
                            .labelsHidden()
                            .toggleStyle(.checkbox)
                            .disabled(viewModel.isBatchRunning)

                        Text(item.fileName)
                            .font(.body)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .frame(maxWidth: .infinity, alignment: .leading)

                        statusPill(item.status)
                            .frame(width: 105, alignment: .trailing)

                        Text(item.status == .completed ? "\(item.appliedCount)/\(item.detectedCount)" : "—")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 64, alignment: .trailing)

                        Text(item.elapsedSeconds > 0 ? String(format: "%.2fs", item.elapsedSeconds) : "—")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 56, alignment: .trailing)
                    }
                }
            }
            .listStyle(.bordered(alternatesRowBackgrounds: true))
            .frame(minHeight: 220)
            .accessibilityIdentifier("batch.queue_list")

            // Progress bar
            if viewModel.batchTotalCount > 0 {
                VStack(alignment: .leading, spacing: 4) {
                    ProgressView(
                        value: Double(viewModel.batchCompletedCount),
                        total: Double(max(1, viewModel.batchTotalCount))
                    )
                    Text(LF("batch.progress_summary", viewModel.batchCompletedCount, viewModel.batchTotalCount, viewModel.batchFailedCount))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            // Footer Buttons
            HStack {
                if viewModel.isBatchRunning {
                    Button(L("action.cancel"), role: .cancel) {
                        viewModel.cancelBatch()
                    }
                    .accessibilityIdentifier("batch.cancel_button")
                } else {
                    Button(L("batch.close")) {
                        viewModel.isBatchSheetPresented = false
                        dismiss()
                    }
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("batch.close_button")
                }

                Spacer()

                Button(L("batch.export_selected")) {
                    viewModel.startBatch(selectedOnly: true)
                }
                .disabled(viewModel.isBatchRunning || viewModel.batchItems.allSatisfy { !$0.isIncluded })
                .accessibilityIdentifier("batch.export_selected_button")

                Button(L("batch.export_all")) {
                    viewModel.startBatch(selectedOnly: false)
                }
                .buttonStyle(.borderedProminent)
                .disabled(viewModel.isBatchRunning || viewModel.batchItems.isEmpty)
                .accessibilityIdentifier("batch.export_all_button")
            }
        }
        .padding(20)
        .frame(minWidth: 700, minHeight: 500)
        .accessibilityIdentifier("batch.sheet_root")
    }

    @ViewBuilder
    private func statusPill(_ status: BatchItemStatus) -> some View {
        let (title, color): (String, Color) = {
            switch status {
            case .pending: return (L("batch.status.pending"), .secondary)
            case .processing: return (L("batch.status.processing"), .blue)
            case .completed: return (L("batch.status.completed"), .green)
            case .failed: return (L("batch.status.failed"), .red)
            case .cancelled: return (L("batch.status.cancelled"), .orange)
            }
        }()

        Text(title)
            .font(.caption.weight(.medium))
            .padding(.horizontal, 8)
            .padding(.vertical, 2)
            .background(color.opacity(0.16))
            .foregroundStyle(color)
            .clipShape(Capsule())
    }
}
