import DustGoneCore
import SwiftUI

public struct InspectorView: View {
    @Bindable var viewModel: AppViewModel
    @State private var isAdvancedExpanded: Bool = false
    @State private var isConfirmedExpanded: Bool = false

    public init(viewModel: AppViewModel) {
        self.viewModel = viewModel
    }

    public var body: some View {
        let _ = viewModel.localeRefreshToken
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                workflowSection
                Divider()
                zonesSection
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
                if viewModel.mode == .semiAutomatic && !viewModel.confirmedCandidates.isEmpty {
                    Divider()
                    confirmedQueueSection
                }
            }
            .padding(14)
        }
        .background(Color(nsColor: .windowBackgroundColor))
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
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityLabel(L("profile.label"))
                .accessibilityValue(localizedProfileName(viewModel.profile))
                .accessibilityIdentifier("inspector.profile_picker")
            }

            HStack(spacing: 6) {
                Button {
                    viewModel.copyCurrentEditSettings()
                } label: {
                    Label(L("action.copy_settings"), systemImage: "doc.on.doc")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.session == nil)
                .help("\(L("action.copy_settings")) (⇧⌘C)")
                .accessibilityIdentifier("inspector.copy_settings_button")

                Button {
                    viewModel.presentCopyApplySheet()
                } label: {
                    Label(L("action.apply_settings"), systemImage: "doc.on.clipboard")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.galleryItems.isEmpty)
                .help("\(L("action.apply_settings")) (⇧⌘V)")
                .accessibilityIdentifier("inspector.apply_settings_button")
            }

            let totalCalSamples = viewModel.calibrationSampleCount.positives + viewModel.calibrationSampleCount.negatives
            if totalCalSamples > 0 || viewModel.settings.sessionCalibration != nil {
                HStack(spacing: 6) {
                    Button {
                        viewModel.calibrateForSeries()
                    } label: {
                        Label(L("action.calibrate_series"), systemImage: "wand.and.stars")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(viewModel.session == nil || totalCalSamples < 2)
                    .accessibilityIdentifier("inspector.calibrate_series_button")

                    if viewModel.settings.sessionCalibration != nil {
                        Text(L("calibration.active_badge"))
                            .font(.caption2.weight(.medium))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color.accentColor.opacity(0.16))
                            .foregroundStyle(Color.accentColor)
                            .clipShape(Capsule())

                        Button(L("action.reset_calibration")) {
                            viewModel.resetSeriesCalibration()
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                        .font(.caption)
                        .accessibilityIdentifier("inspector.reset_calibration_button")
                    } else {
                        Text(LF("calibration.samples_hint", viewModel.calibrationSampleCount.positives, viewModel.calibrationSampleCount.negatives))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }
            }
        }
    }

    // MARK: - Zones Layer Card

    private var zonesSection: some View {
        let coveragePct = Double(viewModel.zoneCoverageFraction) * 100.0
        let coverageLabel = coveragePct >= 99.95
            ? L("zones.coverage_full")
            : LF("zones.coverage_badge", coveragePct)

        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                sectionHeader(L("zones.section"))
                Spacer()
                Text(coverageLabel)
                    .font(.caption2.monospacedDigit().weight(.medium))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.teal.opacity(0.16))
                    .foregroundStyle(.teal)
                    .clipShape(Capsule())
                    .accessibilityIdentifier("inspector.zone_coverage_badge")
            }

            HStack(spacing: 6) {
                Button {
                    viewModel.selectSubjectAuto()
                } label: {
                    Label(L("zones.select_subject"), systemImage: "person.crop.rectangle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.session == nil || viewModel.isLoading)
                .accessibilityLabel(L("zones.select_subject"))
                .accessibilityIdentifier("inspector.select_subject_button")

                Button {
                    viewModel.autoDetectMaterialZones()
                } label: {
                    Label(L("zones.auto_material"), systemImage: "rectangle.3.group")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(viewModel.session == nil || viewModel.isLoading)
                .accessibilityLabel(L("zones.auto_material"))
                .accessibilityIdentifier("inspector.auto_zones_button")
            }

            if !viewModel.zones.isEmpty {
                HStack(spacing: 12) {
                    Toggle(L("zones.use_masking"), isOn: Binding(
                        get: { viewModel.settings.useZoneMasking },
                        set: { viewModel.setUseZoneMasking($0) }
                    ))
                    .toggleStyle(.checkbox)
                    .font(.caption)
                    .accessibilityLabel(L("zones.use_masking"))
                    .accessibilityIdentifier("inspector.use_zone_masking_toggle")

                    Spacer()

                    Toggle(L("zones.show_overlay"), isOn: $viewModel.showZoneOverlay)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .accessibilityLabel(L("zones.show_overlay"))
                        .accessibilityIdentifier("inspector.show_zone_overlay_toggle")
                }
            }

            if viewModel.activeTool == .autoMaskBrush || viewModel.activeTool == .protectBrush {
                VStack(alignment: .leading, spacing: 6) {
                    sliderRow(
                        title: L("tool.auto_brush_size"),
                        valueText: "\(Int(viewModel.autoBrushRadius.rounded())) px",
                        value: Binding(
                            get: { Double(viewModel.autoBrushRadius) },
                            set: { viewModel.autoBrushRadius = Float($0) }
                        ),
                        range: 4.0...128.0,
                        step: 1.0,
                        identifier: "inspector.auto_brush_size_slider"
                    )

                    sliderRow(
                        title: L("tool.edge_sensitivity"),
                        valueText: "\(Int((viewModel.autoBrushEdgeSensitivity * 100).rounded()))%",
                        value: Binding(
                            get: { Double(viewModel.autoBrushEdgeSensitivity) },
                            set: { viewModel.autoBrushEdgeSensitivity = Float($0) }
                        ),
                        range: 0.0...1.0,
                        step: 0.05,
                        identifier: "inspector.edge_sensitivity_slider"
                    )

                    Toggle(L("tool.brush_subtract"), isOn: $viewModel.autoBrushSubtractMode)
                        .toggleStyle(.checkbox)
                        .font(.caption)
                        .accessibilityLabel(L("tool.brush_subtract"))
                        .accessibilityIdentifier("inspector.auto_brush_subtract_toggle")
                }
                .padding(8)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8))
            }

            if viewModel.zones.isEmpty {
                Text(L("zones.empty"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(spacing: 4) {
                    ForEach(viewModel.zones) { zone in
                        zoneRow(zone)
                    }
                }

                HStack {
                    Spacer()
                    Button(L("zones.clear_all"), role: .destructive) {
                        viewModel.clearZones()
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .disabled(viewModel.isLoading)
                    .accessibilityIdentifier("inspector.clear_zones_button")
                }
            }
        }
        .accessibilityIdentifier("inspector.zones_section")
    }

    private func zoneRow(_ zone: RetouchZone) -> some View {
        let isSelected = (viewModel.selectedZoneID == zone.id)
        let imgArea = max(1, (viewModel.snapshot?.width ?? 1) * (viewModel.snapshot?.height ?? 1))
        let pct = viewModel.snapshot != nil
            ? Double(zone.activePixelCount(imageSize: PixelSize(width: viewModel.snapshot!.width, height: viewModel.snapshot!.height))) * 100.0 / Double(imgArea)
            : 0.0

        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                HStack(spacing: 6) {
                    Image(systemName: iconForZoneKind(zone.kind))
                        .font(.caption)
                        .foregroundStyle(colorForZoneKind(zone.kind))
                        .frame(width: 14)

                    VStack(alignment: .leading, spacing: 1) {
                        Text(zone.name)
                            .font(.caption.weight(.medium))
                            .lineLimit(1)
                        HStack(spacing: 4) {
                            Text(localizedZoneKindName(zone.kind))
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                            if viewModel.snapshot != nil {
                                Text(String(format: "• %.1f%%", pct))
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                    }
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    viewModel.selectedZoneID = zone.id
                    viewModel.showZoneOverlay = true
                }

                Button {
                    viewModel.setZoneEnabled(id: zone.id, enabled: !zone.enabled)
                } label: {
                    Image(systemName: zone.enabled ? "eye" : "eye.slash")
                        .font(.caption)
                        .foregroundStyle(zone.enabled ? .primary : .secondary)
                }
                .buttonStyle(.plain)
                .help(L("zones.toggle_enable"))
                .accessibilityLabel(L("zones.toggle_enable"))
                .accessibilityIdentifier("inspector.zone_enable_\(zone.id.uuidString)")

                Button {
                    viewModel.setZoneInverted(id: zone.id, inverted: !zone.inverted)
                } label: {
                    Image(systemName: "circle.lefthalf.filled")
                        .font(.caption)
                        .foregroundStyle(zone.inverted ? Color.accentColor : .secondary)
                }
                .buttonStyle(.plain)
                .help(L("zones.invert"))
                .accessibilityLabel(L("zones.invert"))
                .accessibilityIdentifier("inspector.zone_invert_\(zone.id.uuidString)")

                Button {
                    viewModel.deleteZone(id: zone.id)
                } label: {
                    Image(systemName: "trash")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
                .help(L("zones.delete"))
                .accessibilityLabel(L("zones.delete"))
                .accessibilityIdentifier("inspector.zone_delete_\(zone.id.uuidString)")
            }

            HStack(spacing: 6) {
                Picker("", selection: Binding<ZoneKind>(
                    get: { zone.kind },
                    set: { viewModel.setZoneKind(id: zone.id, kind: $0) }
                )) {
                    Text(localizedZoneKindName(.autoBrush)).tag(ZoneKind.autoBrush)
                    Text(localizedZoneKindName(.protect)).tag(ZoneKind.protect)
                    Text(localizedZoneKindName(.materialFDM)).tag(ZoneKind.materialFDM)
                    Text(localizedZoneKindName(.materialPlastic)).tag(ZoneKind.materialPlastic)
                    Text(localizedZoneKindName(.materialGlass)).tag(ZoneKind.materialGlass)
                    if zone.kind == .subjectAuto {
                        Text(localizedZoneKindName(.subjectAuto)).tag(ZoneKind.subjectAuto)
                    } else if zone.kind == .manualZone {
                        Text(localizedZoneKindName(.manualZone)).tag(ZoneKind.manualZone)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .controlSize(.mini)
                .accessibilityLabel("\(zone.name) \(L("zones.type_label"))")
                .accessibilityIdentifier("inspector.zone_kind_\(zone.id.uuidString)")

                if zone.kind != .protect {
                    Picker("", selection: Binding<MaterialProfile?>(
                        get: { zone.materialOverride },
                        set: { viewModel.updateZoneMaterial(id: zone.id, material: $0) }
                    )) {
                        Text(L("zones.material_inherit")).tag(MaterialProfile?.none)
                        ForEach(MaterialProfile.allCases.filter { $0 != .custom }, id: \.self) { prof in
                            Text(localizedProfileName(prof)).tag(MaterialProfile?.some(prof))
                        }
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .controlSize(.mini)
                    .accessibilityLabel("\(zone.name) \(L("profile.label"))")
                    .accessibilityIdentifier("inspector.zone_material_\(zone.id.uuidString)")
                }
            }
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(isSelected ? Color.accentColor.opacity(0.14) : Color.primary.opacity(0.04))
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(zone.name), \(localizedZoneKindName(zone.kind))")
        .accessibilityIdentifier("inspector.zone_row_\(zone.kind.rawValue)")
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
                    set: { viewModel.setSensitivity(Float($0)) }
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
                Toggle(L("control.smart_auto_foreground"), isOn: Binding(
                    get: { viewModel.settings.smartAutoForeground },
                    set: { viewModel.setSmartAutoForeground($0) }
                ))
                .font(.caption)
                .accessibilityLabel(L("control.smart_auto_foreground"))
                .accessibilityIdentifier("inspector.smart_auto_foreground_toggle")

                Toggle(L("zones.auto_isolate_on_open"), isOn: Binding(
                    get: { viewModel.settings.autoIsolateOnOpen },
                    set: { viewModel.setAutoIsolateOnOpen($0) }
                ))
                .font(.caption)
                .accessibilityLabel(L("zones.auto_isolate_on_open"))
                .accessibilityHint(L("a11y.auto_isolate_on_open.hint"))
                .accessibilityIdentifier("inspector.auto_isolate_on_open_toggle")

                VStack(alignment: .leading, spacing: 4) {
                    Text(L("backend.label"))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Picker(L("backend.label"), selection: Binding(
                        get: { viewModel.settings.detectorBackend },
                        set: { viewModel.setDetectorBackend($0) }
                    )) {
                        ForEach(DetectorBackend.allCases, id: \.self) { backend in
                            Text(localizedBackendName(backend)).tag(backend)
                        }
                    }
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .accessibilityLabel(L("backend.label"))
                    .accessibilityValue(localizedBackendName(viewModel.settings.detectorBackend))
                    .accessibilityIdentifier("inspector.backend_picker")
                }

                sliderRow(
                    title: L("control.defocus_dust"),
                    valueText: "\(Int((viewModel.settings.defocusDustSensitivity * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.defocusDustSensitivity) },
                        set: { viewModel.setDefocusDustSensitivity(Float($0)) }
                    ),
                    range: 0.0...1.0,
                    step: 0.02,
                    identifier: "inspector.defocus_dust_slider",
                    hint: L("a11y.defocus_dust.hint")
                )

                sliderRow(
                    title: L("control.halo_refinement"),
                    valueText: "\(Int((viewModel.settings.haloRefinementStrength * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.haloRefinementStrength) },
                        set: { viewModel.setHaloRefinementStrength(Float($0)) }
                    ),
                    range: 0.0...1.0,
                    step: 0.05,
                    identifier: "inspector.halo_refinement_slider",
                    hint: L("a11y.halo_refinement.hint")
                )

                sliderRow(
                    title: L("control.text_protection"),
                    valueText: "\(Int((viewModel.settings.textProtectionStrength * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.textProtectionStrength) },
                        set: { viewModel.setTextProtectionStrength(Float($0)) }
                    ),
                    range: 0.0...1.0,
                    step: 0.05,
                    identifier: "inspector.text_protection_slider"
                )

                HStack {
                    Toggle(L("control.ane_cascade"), isOn: Binding(
                        get: { viewModel.settings.useANECascade },
                        set: { viewModel.setUseANECascade($0) }
                    ))
                    .font(.caption)
                    .accessibilityLabel(L("control.ane_cascade"))
                    .accessibilityHint(L("a11y.ane_cascade.hint"))
                    .accessibilityIdentifier("inspector.ane_cascade_toggle")

                    Spacer()
                    let badgeText: String = {
                        if let r = viewModel.aneTelemetry.dustSegReport, r.isANEActive {
                            return LF("ane.pill.active", Double(r.aneFraction) * 100.0)
                        }
                        return viewModel.isClassifierCoreMLAvailable ? L("control.ane_ready") : L("control.ane_fallback")
                    }()
                    let badgeReady = (viewModel.aneTelemetry.dustSegReport?.isANEActive ?? false) || viewModel.isClassifierCoreMLAvailable
                    Text(badgeText)
                        .font(.caption2.monospacedDigit())
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(badgeReady ? Color.accentColor.opacity(0.16) : Color.secondary.opacity(0.15))
                        .foregroundStyle(badgeReady ? Color.accentColor : .secondary)
                        .clipShape(Capsule())
                        .accessibilityIdentifier("inspector.ane_status_badge")
                }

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

                Toggle(L("control.hair_tip_tracking"), isOn: Binding(
                    get: { viewModel.settings.enableHairTipTracking },
                    set: { viewModel.setEnableHairTipTracking($0) }
                ))
                .font(.caption)
                .accessibilityLabel(L("control.hair_tip_tracking"))
                .accessibilityHint(L("a11y.hair_tip_tracking.hint"))
                .accessibilityIdentifier("inspector.hair_tip_tracking_toggle")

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
                    title: L("control.inpaint_radius"),
                    valueText: String(format: "%.1f px", viewModel.settings.inpaintRadius),
                    value: Binding(
                        get: { Double(viewModel.settings.inpaintRadius) },
                        set: { viewModel.setInpaintRadius(Float($0)) }
                    ),
                    range: 1.0...16.0,
                    step: 0.5,
                    identifier: "inspector.inpaint_radius_slider"
                )

                sliderRow(
                    title: L("control.confidence_threshold"),
                    valueText: "\(Int((viewModel.settings.confidenceAutoThreshold * 100).rounded()))%",
                    value: Binding(
                        get: { Double(viewModel.settings.confidenceAutoThreshold) },
                        set: { viewModel.setConfidenceAutoThreshold(Float($0)) }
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
                    .pickerStyle(.menu)
                    .labelsHidden()
                    .accessibilityLabel(L("control.algorithm"))
                    .accessibilityValue(localizedAlgorithmName(viewModel.settings.preferredAlgorithm))
                    .accessibilityIdentifier("inspector.algorithm_picker")
                }

                Toggle(L("control.linear_light"), isOn: Binding(
                    get: { viewModel.settings.linearLightRestoration },
                    set: { viewModel.setLinearLightRestoration($0) }
                ))
                .font(.caption)
                .accessibilityLabel(L("control.linear_light"))
                .accessibilityHint(L("a11y.linear_light.hint"))
                .accessibilityIdentifier("inspector.linear_light_toggle")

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
                        candidateRow(cand, accentColor: .orange)
                    }
                }
            }
        }
    }

    private var confirmedQueueSection: some View {
        DisclosureGroup(isExpanded: $isConfirmedExpanded) {
            LazyVStack(spacing: 4) {
                ForEach(viewModel.confirmedCandidates.prefix(50)) { cand in
                    candidateRow(cand, accentColor: .green)
                }
            }
            .padding(.top, 6)
        } label: {
            HStack {
                Text(L("inspector.section.confirmed"))
                    .font(.subheadline.weight(.semibold))
                Spacer()
                Text("\(viewModel.confirmedCandidates.count)")
                    .font(.caption2.monospacedDigit())
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Color.green.opacity(0.18))
                    .foregroundStyle(.green)
                    .clipShape(Capsule())
            }
        }
        .accessibilityIdentifier("inspector.confirmed_disclosure")
    }

    private func candidateRow(_ cand: DefectCandidate, accentColor: Color) -> some View {
        let semLabel = localizedSemanticClassName(cand)
        let confPct = Int((cand.confidence * 100).rounded())
        return HStack(spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: iconForDefect(cand.type))
                    .font(.caption)
                    .foregroundStyle(cand.isEnabled ? .green : accentColor)
                    .frame(width: 14)

                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 5) {
                        Text(semLabel)
                            .font(.caption.weight(.medium))
                            .lineLimit(1)
                        if let aneScore = cand.classifierScore {
                            Text(LF("review.ane_badge", Int((aneScore * 100).rounded())))
                                .font(.caption2.monospacedDigit().weight(.semibold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(Color.accentColor.opacity(0.16))
                                .foregroundStyle(Color.accentColor)
                                .clipShape(Capsule())
                                .accessibilityIdentifier("inspector.candidate_ane_badge")
                        }
                    }
                    Text("\(cand.area) px • \(confPct)%")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
            .accessibilityElement(children: .combine)
            .accessibilityLabel(candidateAccessibilityLabel(cand, semLabel: semLabel, confPct: confPct))
            .onTapGesture {
                viewModel.selectedCandidateID = cand.id
                viewModel.focusRequestID = cand.id
                if viewModel.viewMode != .maskOverlay {
                    viewModel.viewMode = .maskOverlay
                }
            }

            Button {
                viewModel.setCandidateApproved(id: cand.id, approved: !cand.isEnabled)
            } label: {
                Image(systemName: cand.isEnabled ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(cand.isEnabled ? .green : accentColor)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(cand.isEnabled ? L("review.reject") : L("review.approve"))
            .accessibilityIdentifier("inspector.candidate_toggle_\(cand.id.uuidString)")
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 5)
        .background(
            RoundedRectangle(cornerRadius: 6)
                .fill(viewModel.selectedCandidateID == cand.id ? Color.accentColor.opacity(0.15) : Color.primary.opacity(0.04))
        )
        .accessibilityElement(children: .contain)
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
        identifier: String,
        hint: String? = nil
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
                .accessibilityHint(hint ?? "")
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

    private func localizedBackendName(_ backend: DetectorBackend) -> String {
        L("backend.\(backend.rawValue)")
    }

    private func localizedZoneKindName(_ kind: ZoneKind) -> String {
        L("zones.kind.\(kind.rawValue)")
    }

    private func iconForZoneKind(_ kind: ZoneKind) -> String {
        switch kind {
        case .subjectAuto: return "person.crop.rectangle"
        case .autoBrush: return "lasso"
        case .manualZone: return "scope"
        case .materialFDM: return "waveform.path"
        case .materialPlastic: return "cube"
        case .materialGlass: return "rectangle.inset.filled"
        case .protect: return "shield.lefthalf.filled"
        }
    }

    private func colorForZoneKind(_ kind: ZoneKind) -> Color {
        switch kind {
        case .subjectAuto: return .teal
        case .autoBrush: return .mint
        case .manualZone: return .blue
        case .materialFDM: return .indigo
        case .materialPlastic: return .cyan
        case .materialGlass: return .teal
        case .protect: return .pink
        }
    }

    private func localizedAlgorithmName(_ algo: RestorationAlgorithm) -> String {
        L("algo.\(algo.rawValue)")
    }

    private func localizedDefectName(_ type: DefectType) -> String {
        L("defect.\(type.rawValue)")
    }

    private func localizedSemanticClassName(_ cand: DefectCandidate) -> String {
        if cand.semanticClass == .unknown {
            return localizedDefectName(cand.type)
        }
        return L("semantic.\(cand.semanticClass.rawValue)")
    }

    private func candidateAccessibilityLabel(_ cand: DefectCandidate, semLabel: String, confPct: Int) -> String {
        var parts = [semLabel, "\(cand.area) px", "\(confPct)%"]
        if let ane = cand.classifierScore {
            parts.append(LF("review.ane_badge", Int((ane * 100).rounded())))
        }
        parts.append(cand.isEnabled ? L("review.approve") : L("review.reject"))
        return parts.joined(separator: ", ")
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
