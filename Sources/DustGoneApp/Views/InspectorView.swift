import DustGoneCore
import SwiftUI

public struct InspectorView: View {
    @Bindable var viewModel: AppViewModel
    @State private var isAdvancedExpanded: Bool = false

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                workflowSection
                Divider()
                primarySection
                Divider()
                defectTypesSection
                Divider()
                advancedDisclosureSection
                if viewModel.snapshot != nil {
                    Divider()
                    summarySection
                }
                if viewModel.mode == .semiAutomatic || !viewModel.uncertainCandidates.isEmpty {
                    Divider()
                    uncertainQueueSection
                }
            }
            .padding(14)
        }
        .background(.regularMaterial)
        .accessibilityIdentifier("inspector.root")
    }

    // MARK: - Workflow & Material

    private var workflowSection: some View {
        VStack(alignment: .leading, spacing: 10) {
            sectionHeader(L("inspector.section.workflow"))

            VStack(alignment: .leading, spacing: 4) {
                Text(L("mode.label"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker(L("mode.label"), selection: Binding(
                    get: { viewModel.mode },
                    set: { viewModel.selectMode($0) }
                )) {
                    Text(L("mode.automatic")).tag(ProcessingMode.automatic)
                    Text(L("mode.semi_automatic")).tag(ProcessingMode.semiAutomatic)
                    Text(L("mode.manual")).tag(ProcessingMode.manual)
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .accessibilityLabel(L("mode.label"))
                .accessibilityValue(localizedModeName(viewModel.mode))
                .accessibilityIdentifier("inspector.mode_picker")
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(L("profile.label"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker(L("profile.label"), selection: Binding(
                    get: { viewModel.profile },
                    set: { viewModel.selectProfile($0) }
                )) {
                    ForEach(MaterialProfile.allCases, id: \.self) { prof in
                        Text(localizedProfileName(prof)).tag(prof)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityLabel(L("profile.label"))
                .accessibilityValue(localizedProfileName(viewModel.profile))
                .accessibilityIdentifier("inspector.profile_picker")
            }
        }
    }

    // MARK: - Primary Controls

    private var primarySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            sectionHeader(L("inspector.section.primary"))

            sliderRow(
                title: L("control.sensitivity"),
                valueText: "\(Int((viewModel.settings.sensitivity * 100).rounded()))%",
                value: Binding(
                    get: { Double(viewModel.settings.sensitivity) },
                    set: { val in
                        viewModel.updateSettings({ $0.sensitivity = Float(val) }, redetect: true)
                    }
                ),
                range: 0.10...1.00,
                step: 0.01,
                identifier: "inspector.sensitivity_slider"
            )

            sliderRow(
                title: L("control.restoration_intensity"),
                valueText: "\(Int((viewModel.restorationIntensity * 100).rounded()))%",
                value: Binding(
                    get: { Double(viewModel.restorationIntensity) },
                    set: { viewModel.setRestorationIntensity(Float($0)) }
                ),
                range: 0.0...1.0,
                step: 0.01,
                identifier: "inspector.intensity_slider"
            )

            sliderRow(
                title: L("tool.brush_size"),
                valueText: "\(Int(viewModel.brushRadius.rounded())) px",
                value: Binding(
                    get: { Double(viewModel.brushRadius) },
                    set: { viewModel.brushRadius = Float($0) }
                ),
                range: 1.0...64.0,
                step: 1.0,
                identifier: "inspector.brush_size_slider"
            )
        }
    }

    // MARK: - Defect Types

    private var defectTypesSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionHeader(L("inspector.section.defect_types"))

            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                GridRow {
                    Toggle(L("control.bright_dust"), isOn: Binding(
                        get: { viewModel.detectBrightDust },
                        set: { viewModel.setDefectTypeFilter(brightDust: $0) }
                    ))
                    .toggleStyle(.checkbox)
                    .accessibilityLabel(L("control.bright_dust"))
                    .accessibilityIdentifier("inspector.toggle_bright_dust")

                    Toggle(L("control.dark_dust"), isOn: Binding(
                        get: { viewModel.detectDarkDust },
                        set: { viewModel.setDefectTypeFilter(darkDust: $0) }
                    ))
                    .toggleStyle(.checkbox)
                    .accessibilityLabel(L("control.dark_dust"))
                    .accessibilityIdentifier("inspector.toggle_dark_dust")
                }
                GridRow {
                    Toggle(L("control.hairs"), isOn: Binding(
                        get: { viewModel.detectHairs },
                        set: { viewModel.setDefectTypeFilter(hairs: $0) }
                    ))
                    .toggleStyle(.checkbox)
                    .accessibilityLabel(L("control.hairs"))
                    .accessibilityIdentifier("inspector.toggle_hairs")

                    Toggle(L("control.smudges"), isOn: Binding(
                        get: { viewModel.detectSmudges },
                        set: { viewModel.setDefectTypeFilter(smudges: $0) }
                    ))
                    .toggleStyle(.checkbox)
                    .accessibilityLabel(L("control.smudges"))
                    .accessibilityIdentifier("inspector.toggle_smudges")
                }
            }
            .font(.callout)
        }
    }

    // MARK: - Advanced Disclosure

    private var advancedDisclosureSection: some View {
        DisclosureGroup(isExpanded: $isAdvancedExpanded) {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("control.min_area"))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Stepper(
                            "\(viewModel.settings.minDefectArea) px",
                            value: Binding(
                                get: { viewModel.settings.minDefectArea },
                                set: { val in
                                    let clamped = max(1, min(val, viewModel.settings.maxDefectArea))
                                    viewModel.updateSettings({ $0.minDefectArea = clamped }, redetect: true)
                                }
                            ),
                            in: 1...200
                        )
                        .font(.caption)
                        .accessibilityLabel(L("control.min_area"))
                        .accessibilityValue("\(viewModel.settings.minDefectArea) px")
                        .accessibilityIdentifier("inspector.min_area_stepper")
                    }

                    VStack(alignment: .leading, spacing: 2) {
                        Text(L("control.max_area"))
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Stepper(
                            "\(viewModel.settings.maxDefectArea)",
                            value: Binding(
                                get: { viewModel.settings.maxDefectArea },
                                set: { val in
                                    let clamped = max(viewModel.settings.minDefectArea, min(100_000, val))
                                    viewModel.updateSettings({ $0.maxDefectArea = clamped }, redetect: true)
                                }
                            ),
                            in: 500...100_000,
                            step: 5000
                        )
                        .font(.caption)
                        .accessibilityLabel(L("control.max_area"))
                        .accessibilityValue("\(viewModel.settings.maxDefectArea) px")
                        .accessibilityIdentifier("inspector.max_area_stepper")
                    }
                }

                sliderRow(
                    title: L("control.min_contrast_sigma"),
                    valueText: String(format: "%.1f σ", viewModel.settings.minContrastSigma),
                    value: Binding(
                        get: { Double(viewModel.settings.minContrastSigma) },
                        set: { val in viewModel.updateSettings({ $0.minContrastSigma = Float(val) }, redetect: true) }
                    ),
                    range: 1.5...8.0,
                    step: 0.1,
                    identifier: "inspector.contrast_sigma_slider"
                )

                Toggle(L("control.preserve_ridges"), isOn: Binding(
                    get: { viewModel.settings.preservePeriodicRidges },
                    set: { val in viewModel.updateSettings({ $0.preservePeriodicRidges = val }, redetect: true) }
                ))
                .font(.caption)
                .accessibilityLabel(L("control.preserve_ridges"))
                .accessibilityIdentifier("inspector.preserve_ridges_toggle")

                sliderRow(
                    title: L("control.ridge_suppression"),
                    valueText: "\(Int((viewModel.settings.ridgeSuppressionStrength * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.ridgeSuppressionStrength) },
                        set: { val in viewModel.updateSettings({ $0.ridgeSuppressionStrength = Float(val) }, redetect: true) }
                    ),
                    range: 0.0...1.0,
                    step: 0.05,
                    identifier: "inspector.ridge_suppression_slider"
                )

                sliderRow(
                    title: L("control.specular_protection"),
                    valueText: "\(Int((viewModel.settings.specularHighlightProtection * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.specularHighlightProtection) },
                        set: { val in viewModel.updateSettings({ $0.specularHighlightProtection = Float(val) }, redetect: true) }
                    ),
                    range: 0.0...1.0,
                    step: 0.05,
                    identifier: "inspector.specular_protection_slider"
                )

                sliderRow(
                    title: L("control.edge_protection"),
                    valueText: "\(Int((viewModel.settings.edgeProtectionStrength * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.edgeProtectionStrength) },
                        set: { val in viewModel.updateSettings({ $0.edgeProtectionStrength = Float(val) }, redetect: true) }
                    ),
                    range: 0.0...1.0,
                    step: 0.05,
                    identifier: "inspector.edge_protection_slider"
                )

                sliderRow(
                    title: L("control.hair_sensitivity"),
                    valueText: "\(Int((viewModel.settings.hairSensitivity * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.hairSensitivity) },
                        set: { val in viewModel.updateSettings({ $0.hairSensitivity = Float(val) }, redetect: true) }
                    ),
                    range: 0.1...1.0,
                    step: 0.05,
                    identifier: "inspector.hair_sensitivity_slider"
                )

                Stepper(
                    "\(L("control.mask_expansion")): \(viewModel.maskExpansion) px",
                    value: Binding(
                        get: { viewModel.maskExpansion },
                        set: { viewModel.setMaskExpansion($0) }
                    ),
                    in: 0...6
                )
                .font(.caption)
                .accessibilityLabel(L("control.mask_expansion"))
                .accessibilityValue("\(viewModel.maskExpansion) px")
                .accessibilityIdentifier("inspector.mask_expansion_stepper")

                sliderRow(
                    title: L("control.feather_radius"),
                    valueText: String(format: "%.2f px", viewModel.settings.featherRadius),
                    value: Binding(
                        get: { Double(viewModel.settings.featherRadius) },
                        set: { val in viewModel.updateSettings({ $0.featherRadius = Float(val) }, redetect: false) }
                    ),
                    range: 0.0...6.0,
                    step: 0.25,
                    identifier: "inspector.feather_radius_slider"
                )

                sliderRow(
                    title: L("control.confidence_threshold"),
                    valueText: "\(Int((viewModel.settings.confidenceAutoThreshold * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.confidenceAutoThreshold) },
                        set: { val in viewModel.updateSettings({ $0.confidenceAutoThreshold = Float(val) }, redetect: true) }
                    ),
                    range: 0.40...0.95,
                    step: 0.02,
                    identifier: "inspector.confidence_threshold_slider"
                )

                VStack(alignment: .leading, spacing: 4) {
                    Text(L("control.algorithm"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker(L("control.algorithm"), selection: Binding(
                        get: { viewModel.settings.preferredAlgorithm },
                        set: { algo in viewModel.updateSettings({ $0.preferredAlgorithm = algo }, redetect: false) }
                    )) {
                        ForEach(RestorationAlgorithm.allCases, id: \.self) { algo in
                            Text(localizedAlgorithmName(algo)).tag(algo)
                        }
                    }
                    .labelsHidden()
                    .accessibilityLabel(L("control.algorithm"))
                    .accessibilityValue(localizedAlgorithmName(viewModel.settings.preferredAlgorithm))
                    .accessibilityIdentifier("inspector.algorithm_picker")
                }

                HStack {
                    Toggle(L("control.allow_ml"), isOn: Binding(
                        get: { viewModel.allowML },
                        set: { viewModel.setAllowML($0) }
                    ))
                    .font(.caption)
                    .disabled(!viewModel.isCoreMLAvailable)
                    .accessibilityLabel(L("control.allow_ml"))
                    .accessibilityIdentifier("inspector.allow_ml_toggle")

                    Spacer()
                    Text(viewModel.isCoreMLAvailable ? L("control.ml_ready") : L("control.ml_not_installed"))
                        .font(.caption2)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(viewModel.isCoreMLAvailable ? Color.green.opacity(0.18) : Color.secondary.opacity(0.15))
                        .foregroundStyle(viewModel.isCoreMLAvailable ? .green : .secondary)
                        .clipShape(Capsule())
                }
            }
            .padding(.top, 8)
        } label: {
            Text(L("inspector.section.advanced"))
                .font(.subheadline.weight(.semibold))
        }
        .accessibilityIdentifier("inspector.advanced_disclosure")
    }

    // MARK: - Summary

    private var summarySection: some View {
        VStack(alignment: .leading, spacing: 6) {
            sectionHeader(L("inspector.section.summary"))
            if let snap = viewModel.snapshot {
                LabeledContent(L("summary.confirmed"), value: "\(snap.confirmedCount)")
                    .font(.caption)
                LabeledContent(L("summary.uncertain"), value: "\(snap.uncertainCount)")
                    .font(.caption)
                LabeledContent(L("summary.enabled"), value: "\(snap.enabledCount)")
                    .font(.caption)
                LabeledContent(L("summary.changed_pixels"), value: "\(snap.changedPixelCount)")
                    .font(.caption)
                LabeledContent(L("summary.elapsed"), value: String(format: "%.0f ms", viewModel.lastElapsedSeconds * 1000.0))
                    .font(.caption)
            }
        }
        .accessibilityIdentifier("inspector.summary_section")
    }

    // MARK: - Uncertain Queue

    private var uncertainQueueSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                sectionHeader(L("inspector.section.uncertain"))
                Spacer()
                Text("\(viewModel.uncertainCandidates.count)")
                    .font(.caption2.monospacedDigit())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.orange.opacity(0.2))
                    .foregroundStyle(.orange)
                    .clipShape(Capsule())
            }

            if viewModel.uncertainCandidates.isEmpty {
                Text(L("review.empty"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                HStack(spacing: 6) {
                    Button(L("review.approve_all")) {
                        viewModel.approveAllUncertain()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .accessibilityIdentifier("inspector.approve_all_button")

                    Button(L("review.reject_all")) {
                        viewModel.rejectAllUncertain()
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .accessibilityIdentifier("inspector.reject_all_button")
                }

                LazyVStack(spacing: 4) {
                    ForEach(viewModel.uncertainCandidates.prefix(50)) { cand in
                        HStack(spacing: 6) {
                            Image(systemName: iconForDefect(cand.type))
                                .font(.caption)
                                .foregroundStyle(cand.isEnabled ? .green : .orange)
                                .frame(width: 14)

                            VStack(alignment: .leading, spacing: 1) {
                                Text(localizedDefectName(cand.type))
                                    .font(.caption.weight(.medium))
                                Text("\(cand.area) px • \(Int((cand.confidence * 100).rounded()))%")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()

                            Button {
                                viewModel.setCandidateApproved(id: cand.id, approved: !cand.isEnabled)
                            } label: {
                                Image(systemName: cand.isEnabled ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(cand.isEnabled ? .green : .orange)
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(cand.isEnabled ? L("review.reject") : L("review.approve"))
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(
                            RoundedRectangle(cornerRadius: 6)
                                .fill(viewModel.selectedCandidateID == cand.id ? Color.accentColor.opacity(0.15) : Color.primary.opacity(0.04))
                        )
                        .contentShape(Rectangle())
                        .onTapGesture {
                            viewModel.selectedCandidateID = cand.id
                            viewModel.focusRequestID = cand.id
                            if viewModel.viewMode != .maskOverlay {
                                viewModel.viewMode = .maskOverlay
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.primary)
    }

    private func sliderRow(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double,
        identifier: String
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(title)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Spacer()
                Text(valueText)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.primary)
            }
            Slider(value: value, in: range, step: step)
                .controlSize(.small)
                .accessibilityLabel(title)
                .accessibilityValue(valueText)
                .accessibilityIdentifier(identifier)
        }
    }

    private func localizedModeName(_ mode: ProcessingMode) -> String {
        switch mode {
        case .automatic: return L("mode.automatic")
        case .semiAutomatic: return L("mode.semi_automatic")
        case .manual: return L("mode.manual")
        }
    }

    private func localizedProfileName(_ prof: MaterialProfile) -> String {
        L("profile.\(prof.rawValue)")
    }

    private func localizedAlgorithmName(_ algo: RestorationAlgorithm) -> String {
        L("algo.\(algo.rawValue)")
    }

    private func localizedDefectName(_ type: DefectType) -> String {
        L("defect.\(type.rawValue)")
    }

    private func iconForDefect(_ type: DefectType) -> String {
        switch type {
        case .brightDust: return "sparkles"
        case .darkDust: return "circle.inset.filled"
        case .hairOrLint: return "scribble"
        case .smudge: return "drop"
        }
    }
}
