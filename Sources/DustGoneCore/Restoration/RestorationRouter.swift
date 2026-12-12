import CoreGraphics
import Foundation

public struct RestorationOptions: Codable, Equatable, Sendable {
    public var allowML: Bool
    public var algorithmOverride: RestorationAlgorithm?
    public var restorationIntensity: Float
    public var featherRadiusOverride: Float?
    public var roiPaddingOverride: Int?
    public var maskExpansion: Int

    public init(
        allowML: Bool = false,
        algorithmOverride: RestorationAlgorithm? = nil,
        restorationIntensity: Float = 1.0,
        featherRadiusOverride: Float? = nil,
        roiPaddingOverride: Int? = nil,
        maskExpansion: Int = 0
    ) {
        self.allowML = allowML
        self.algorithmOverride = algorithmOverride
        self.restorationIntensity = min(max(restorationIntensity, 0.0), 1.0)
        self.featherRadiusOverride = featherRadiusOverride
        self.roiPaddingOverride = roiPaddingOverride
        self.maskExpansion = max(0, maskExpansion)
    }
}

public struct RestorationRegion: Sendable {
    public let id: UUID
    public let defectType: DefectType
    public let bounds: PixelRect
    public let area: Int
    public let roiRect: PixelRect
    public let mask: [Bool]
    public let featherAlpha: [Float]?
    public let recommendedAlgorithm: RestorationAlgorithm

    public init(
        id: UUID = UUID(),
        defectType: DefectType,
        bounds: PixelRect,
        area: Int,
        roiRect: PixelRect,
        mask: [Bool],
        featherAlpha: [Float]? = nil,
        recommendedAlgorithm: RestorationAlgorithm = .adaptive
    ) {
        precondition(mask.count == roiRect.area, "mask.count must equal roiRect.area")
        if let featherAlpha {
            precondition(featherAlpha.count == roiRect.area, "featherAlpha.count must equal roiRect.area")
        }
        self.id = id
        self.defectType = defectType
        self.bounds = bounds
        self.area = area
        self.roiRect = roiRect
        self.mask = mask
        self.featherAlpha = featherAlpha
        self.recommendedAlgorithm = recommendedAlgorithm
    }
}

public struct RestorationResult: Sendable {
    public let changedMask: BitMask
    public let appliedDefectCount: Int
    public let algorithmsUsed: [UUID: RestorationAlgorithm]
    public let usedLaMa: Bool
    public let elapsedSeconds: Double

    public init(
        changedMask: BitMask,
        appliedDefectCount: Int,
        algorithmsUsed: [UUID: RestorationAlgorithm],
        usedLaMa: Bool,
        elapsedSeconds: Double
    ) {
        self.changedMask = changedMask
        self.appliedDefectCount = appliedDefectCount
        self.algorithmsUsed = algorithmsUsed
        self.usedLaMa = usedLaMa
        self.elapsedSeconds = elapsedSeconds
    }
}

/// Adaptive per-defect restoration orchestrator operating strictly on padded local
/// Float32 ROIs (`PlanarFloatROI`) and compositing via `ImageBuffer16.applyRestoredROI`
/// so all pixels outside `changedMask` remain 100% bit-for-bit identical.
public struct RestorationRouter: Sendable {
    public init() {}

    // MARK: - Public Restoration Entry Points

    public func restore(
        buffer: inout ImageBuffer16,
        candidates: [DefectCandidate],
        manualMask: BitMask? = nil,
        settings: RetouchSettings,
        profile: MaterialProfile = .custom,
        options: RestorationOptions = RestorationOptions(),
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        let startTime = CFAbsoluteTimeGetCurrent()
        var changedMask = BitMask(width: buffer.width, height: buffer.height)

        let intensity = min(max(options.restorationIntensity, 0.0), 1.0)
        if intensity <= 0.0 {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        let enabledCandidates = candidates.filter { $0.isEnabled && !$0.bounds.isEmpty && $0.area > 0 }
        let manualComponents: [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)]
        if let manualMask, !manualMask.isEmpty {
            manualComponents = extractManualComponents(from: manualMask)
        } else {
            manualComponents = []
        }

        let totalWork = enabledCandidates.count + manualComponents.count
        guard totalWork > 0 else {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        // Track pending unrestored pixels globally in a compact BitMask so neighboring
        // dirty defects inside an ROI padding ring are never sampled as clean donors.
        var pendingDirtyMask = BitMask(width: buffer.width, height: buffer.height)
        for c in enabledCandidates {
            pendingDirtyMask.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
        }
        for m in manualComponents {
            pendingDirtyMask.union(m.localMask, offsetX: m.bounds.x, offsetY: m.bounds.y)
        }

        let basePadding = max(options.roiPaddingOverride ?? settings.roiPadding, 12)
        let featherRadius = options.featherRadiusOverride ?? settings.featherRadius
        var algorithmsUsed: [UUID: RestorationAlgorithm] = [:]
        algorithmsUsed.reserveCapacity(totalWork)
        var usedLaMa = false
        var completed = 0

        // Process enabled defect candidates
        for candidate in enabledCandidates {
            try Task.checkCancellation()

            let targetBounds = candidate.bounds.clamped(toWidth: buffer.width, height: buffer.height)
            guard !targetBounds.isEmpty else { continue }

            // Preliminary algorithm check to size ROI padding (512x512 context if LaMa).
            let prelimAlgo = selectAlgorithm(
                defectType: candidate.type,
                area: candidate.area,
                aspectRatio: candidate.aspectRatio,
                recommended: candidate.recommendedAlgorithm,
                annulusCoherence: nil,
                settings: settings,
                profile: profile,
                options: options
            )

            let pad = prelimAlgo == .lamaCoreML
                ? max(basePadding, min(192, max(64, (512 - max(targetBounds.width, targetBounds.height)) / 2)))
                : basePadding
            let roiRect = targetBounds.expanded(by: pad, clampedToWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty else { continue }

            let roi = buffer.extractFloat32ROI(rect: roiRect)

            // Build target mask inside roiRect (optionally dilated by maskExpansion)
            var targetMask = [Bool](repeating: false, count: roiRect.area)
            for ly in 0..<candidate.localMask.height {
                let gy = candidate.bounds.y + ly
                guard gy >= roiRect.y, gy < roiRect.maxY else { continue }
                let ry = gy - roiRect.y
                for lx in 0..<candidate.localMask.width where candidate.localMask[lx, ly] {
                    let gx = candidate.bounds.x + lx
                    guard gx >= roiRect.x, gx < roiRect.maxX else { continue }
                    targetMask[ry * roiRect.width + (gx - roiRect.x)] = true
                }
            }

            if options.maskExpansion > 0 {
                targetMask = dilateMask(targetMask, width: roiRect.width, height: roiRect.height, radius: options.maskExpansion)
            }

            // Build donor exclusion mask (targetMask UNION any other still-pending defects in roiRect)
            var combinedMask = ROIOps.extractLocalMask(from: pendingDirtyMask, rect: roiRect)
            for i in 0..<targetMask.count where targetMask[i] {
                combinedMask[i] = true
            }

            // Measure clean annulus coherence to finalize adaptive selection
            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: combinedMask, annulusRadius: 12)
            let chosenAlgo = selectAlgorithm(
                defectType: candidate.type,
                area: candidate.area,
                aspectRatio: candidate.aspectRatio,
                recommended: candidate.recommendedAlgorithm,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: profile,
                options: options
            )
            algorithmsUsed[candidate.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: combinedMask,
                sourceColorSpace: buffer.colorSpace,
                profile: profile,
                annulusStats: annulusStats
            )

            let featherAlpha = ROIOps.buildFeatheredAlpha(
                defectMask: targetMask,
                width: roiRect.width,
                height: roiRect.height,
                featherRadius: featherRadius,
                intensity: intensity
            )

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: restoredROI,
                featherAlpha: featherAlpha,
                changedMask: &changedMask
            )

            // Clear candidate pixels from pendingDirtyMask so subsequent neighbors can sample clean restored pixels.
            clearMask(&pendingDirtyMask, localMask: candidate.localMask, offsetX: candidate.bounds.x, offsetY: candidate.bounds.y)

            completed += 1
            progress?(Float(completed) / Float(totalWork))
        }

        // Process manual mask components (each independently bounded to its local ROI)
        for comp in manualComponents {
            try Task.checkCancellation()

            let targetBounds = comp.bounds.clamped(toWidth: buffer.width, height: buffer.height)
            guard !targetBounds.isEmpty else { continue }

            let manualType: DefectType = comp.area > 300 ? .smudge : .brightDust
            let prelimAlgo = selectAlgorithm(
                defectType: manualType,
                area: comp.area,
                aspectRatio: Float(max(targetBounds.width, targetBounds.height)) / Float(max(1, min(targetBounds.width, targetBounds.height))),
                recommended: .adaptive,
                annulusCoherence: nil,
                settings: settings,
                profile: profile,
                options: options
            )

            let pad = prelimAlgo == .lamaCoreML
                ? max(basePadding, min(192, max(64, (512 - max(targetBounds.width, targetBounds.height)) / 2)))
                : basePadding
            let roiRect = targetBounds.expanded(by: pad, clampedToWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty else { continue }

            let roi = buffer.extractFloat32ROI(rect: roiRect)
            var targetMask = [Bool](repeating: false, count: roiRect.area)
            for ly in 0..<comp.localMask.height {
                let gy = comp.bounds.y + ly
                guard gy >= roiRect.y, gy < roiRect.maxY else { continue }
                let ry = gy - roiRect.y
                for lx in 0..<comp.localMask.width where comp.localMask[lx, ly] {
                    let gx = comp.bounds.x + lx
                    guard gx >= roiRect.x, gx < roiRect.maxX else { continue }
                    targetMask[ry * roiRect.width + (gx - roiRect.x)] = true
                }
            }

            var combinedMask = ROIOps.extractLocalMask(from: pendingDirtyMask, rect: roiRect)
            for i in 0..<targetMask.count where targetMask[i] {
                combinedMask[i] = true
            }

            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: combinedMask, annulusRadius: 12)
            let chosenAlgo = selectAlgorithm(
                defectType: manualType,
                area: comp.area,
                aspectRatio: Float(max(targetBounds.width, targetBounds.height)) / Float(max(1, min(targetBounds.width, targetBounds.height))),
                recommended: .adaptive,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: profile,
                options: options
            )
            algorithmsUsed[comp.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: combinedMask,
                sourceColorSpace: buffer.colorSpace,
                profile: profile,
                annulusStats: annulusStats
            )

            let featherAlpha = ROIOps.buildFeatheredAlpha(
                defectMask: targetMask,
                width: roiRect.width,
                height: roiRect.height,
                featherRadius: featherRadius,
                intensity: intensity
            )

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: restoredROI,
                featherAlpha: featherAlpha,
                changedMask: &changedMask
            )

            clearMask(&pendingDirtyMask, localMask: comp.localMask, offsetX: comp.bounds.x, offsetY: comp.bounds.y)

            completed += 1
            progress?(Float(completed) / Float(totalWork))
        }

        return RestorationResult(
            changedMask: changedMask,
            appliedDefectCount: completed,
            algorithmsUsed: algorithmsUsed,
            usedLaMa: usedLaMa,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
        )
    }

    /// Restores pre-extracted/pre-feathered `RestorationRegion` items (e.g. from `MaskProcessor`).
    public func restore(
        buffer: inout ImageBuffer16,
        regions: [RestorationRegion],
        settings: RetouchSettings,
        profile: MaterialProfile = .custom,
        options: RestorationOptions = RestorationOptions(),
        progress: (@Sendable (Float) -> Void)? = nil
    ) async throws -> RestorationResult {
        let startTime = CFAbsoluteTimeGetCurrent()
        var changedMask = BitMask(width: buffer.width, height: buffer.height)
        let intensity = min(max(options.restorationIntensity, 0.0), 1.0)
        guard !regions.isEmpty, intensity > 0.0 else {
            return RestorationResult(
                changedMask: changedMask,
                appliedDefectCount: 0,
                algorithmsUsed: [:],
                usedLaMa: false,
                elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
            )
        }

        let featherRadius = options.featherRadiusOverride ?? settings.featherRadius
        var algorithmsUsed: [UUID: RestorationAlgorithm] = [:]
        var usedLaMa = false

        for (index, region) in regions.enumerated() {
            try Task.checkCancellation()
            let roiRect = region.roiRect.clamped(toWidth: buffer.width, height: buffer.height)
            guard !roiRect.isEmpty, roiRect == region.roiRect else { continue }

            let roi = buffer.extractFloat32ROI(rect: roiRect)
            let annulusStats = ROIOps.analyzeAnnulus(roi: roi, mask: region.mask, annulusRadius: 12)
            let aspect = Float(max(region.bounds.width, region.bounds.height)) / Float(max(1, min(region.bounds.width, region.bounds.height)))

            let chosenAlgo = selectAlgorithm(
                defectType: region.defectType,
                area: region.area,
                aspectRatio: aspect,
                recommended: region.recommendedAlgorithm,
                annulusCoherence: annulusStats.coherence,
                annulusHighFreqStdDev: annulusStats.highFreqStdDev,
                settings: settings,
                profile: profile,
                options: options
            )
            algorithmsUsed[region.id] = chosenAlgo
            if chosenAlgo == .lamaCoreML { usedLaMa = true }

            let restoredROI = try await runAlgorithm(
                chosenAlgo,
                roi: roi,
                mask: region.mask,
                sourceColorSpace: buffer.colorSpace,
                profile: profile,
                annulusStats: annulusStats
            )

            let alpha: [Float]
            if let precomputed = region.featherAlpha {
                if intensity >= 0.9999 {
                    alpha = precomputed
                } else {
                    alpha = precomputed.map { $0 * intensity }
                }
            } else {
                alpha = ROIOps.buildFeatheredAlpha(
                    defectMask: region.mask,
                    width: roiRect.width,
                    height: roiRect.height,
                    featherRadius: featherRadius,
                    intensity: intensity
                )
            }

            buffer.applyRestoredROI(
                rect: roiRect,
                restored: restoredROI,
                featherAlpha: alpha,
                changedMask: &changedMask
            )

            progress?(Float(index + 1) / Float(regions.count))
        }

        return RestorationResult(
            changedMask: changedMask,
            appliedDefectCount: regions.count,
            algorithmsUsed: algorithmsUsed,
            usedLaMa: usedLaMa,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startTime
        )
    }

    /// Directly restores a single `PlanarFloatROI` using the specified `RestorationAlgorithm`.
    public func restoreSingleROI(
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace,
        algorithm: RestorationAlgorithm,
        profile: MaterialProfile = .custom
    ) async throws -> PlanarFloatROI {
        let stats = ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 12)
        return try await runAlgorithm(
            algorithm,
            roi: roi,
            mask: mask,
            sourceColorSpace: sourceColorSpace,
            profile: profile,
            annulusStats: stats
        )
    }

    // MARK: - Adaptive Algorithm Selector

    public func selectAlgorithm(
        defectType: DefectType,
        area: Int,
        aspectRatio: Float,
        recommended: RestorationAlgorithm,
        annulusCoherence: Float?,
        annulusHighFreqStdDev: Float? = nil,
        settings: RetouchSettings,
        profile: MaterialProfile,
        options: RestorationOptions
    ) -> RestorationAlgorithm {
        if let override = options.algorithmOverride, override != .adaptive {
            return override
        }

        // Honor explicit non-default algorithm choice in RetouchSettings.
        if settings.preferredAlgorithm != .adaptive &&
            settings.preferredAlgorithm != profile.defaultSettings.preferredAlgorithm {
            if settings.preferredAlgorithm == .lamaCoreML && !(options.allowML && LaMaInpainter.isModelAvailable()) {
                return .patchTexture
            }
            return settings.preferredAlgorithm
        }

        let coh = annulusCoherence ?? (settings.preservePeriodicRidges ? 0.65 : 0.0)
        let hfStd = annulusHighFreqStdDev ?? (settings.preservePeriodicRidges ? 0.01 : 0.0)
        // Only infer an anisotropic surface from coherence when high-frequency texture/edge
        // energy is genuinely present; smooth 16-bit gradients naturally have coherence ~ 1.0
        // with near-zero high-frequency variance.
        let isAnisotropicSurface = profile == .fdmPrint || profile == .brushedMetal ||
            (settings.preservePeriodicRidges && settings.ridgeSuppressionStrength >= 0.5) ||
            (coh >= 0.65 && hfStd > 0.004)

        // 1. Hair / lint or coherent anisotropic surface (FDM layer lines, brushed metal, sharp edges)
        if defectType == .hairOrLint || (isAnisotropicSurface && area <= 1_800 && defectType != .smudge) {
            return .directional
        }

        // 2. Micro-speck (<= 36 px) on non-anisotropic surface
        if area <= 36 && defectType != .smudge {
            return .harmonic
        }

        // 3. Large or complex defect
        let isLargeOrComplex = area > 900 ||
            (profile == .complexTexture && area > 220) ||
            (defectType == .smudge && area > 400) ||
            (aspectRatio > 6.0 && area > 600)

        if isLargeOrComplex {
            if options.allowML && LaMaInpainter.isModelAvailable() {
                return .lamaCoreML
            }
            return .patchTexture
        }

        // 4. Medium dust / smudge
        if profile == .complexTexture {
            return .patchTexture
        }

        if recommended != .adaptive && recommended != .lamaCoreML {
            return recommended
        }

        return .telea
    }

    // MARK: - Algorithm Execution

    private func runAlgorithm(
        _ algorithm: RestorationAlgorithm,
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace,
        profile: MaterialProfile,
        annulusStats: (theta: Float, coherence: Float, highFreqStdDev: Float)
    ) async throws -> PlanarFloatROI {
        switch algorithm {
        case .harmonic, .adaptive:
            let base = HarmonicInpainter.inpaint(
                roi: roi,
                mask: mask,
                maxIterations: 550,
                tolerance: 1e-6,
                useBiharmonicRefinement: true
            )
            // Preserve calibrated micro-texture if surface has meaningful grain
            if annulusStats.highFreqStdDev > 5e-4 && profile != .glossyPlastic {
                return PatchTextureInpainter.transferMicroTexture(
                    baseRestored: base,
                    originalROI: roi,
                    mask: mask,
                    patchRadius: 3,
                    sigma: 1.8
                )
            }
            return base

        case .directional:
            return DirectionalInpainter.inpaint(
                roi: roi,
                mask: mask,
                overrideTheta: annulusStats.coherence > 0.35 ? annulusStats.theta : nil,
                anisotropicSmoothingPasses: 3
            )

        case .telea:
            let base = TeleaInpainter.inpaint(roi: roi, mask: mask, radius: 4)
            if annulusStats.highFreqStdDev > 4e-4 && profile != .glossyPlastic {
                return PatchTextureInpainter.transferMicroTexture(
                    baseRestored: base,
                    originalROI: roi,
                    mask: mask,
                    patchRadius: 3,
                    sigma: 2.0
                )
            }
            return base

        case .navierStokes:
            return NavierStokesInpainter.inpaint(roi: roi, mask: mask)

        case .patchTexture:
            return PatchTextureInpainter.inpaint(
                roi: roi,
                mask: mask,
                patchRadius: 4,
                lowFreqSigma: 2.6,
                multiScale: true
            )

        case .lamaCoreML:
            return try await LaMaInpainter.shared.inpaint(
                roi: roi,
                mask: mask,
                sourceColorSpace: sourceColorSpace
            )
        }
    }

    // MARK: - Mask Utilities

    private func dilateMask(_ mask: [Bool], width: Int, height: Int, radius: Int) -> [Bool] {
        guard radius > 0 else { return mask }
        let dist = ROIOps.distanceToDefect(mask: mask, width: width, height: height)
        let r = Float(radius) + 0.25
        var out = mask
        for i in 0..<mask.count where !out[i] {
            if dist[i] <= r {
                out[i] = true
            }
        }
        return out
    }

    private func clearMask(_ global: inout BitMask, localMask: BitMask, offsetX: Int, offsetY: Int) {
        for ly in 0..<localMask.height {
            let gy = offsetY + ly
            guard gy >= 0, gy < global.height else { continue }
            for lx in 0..<localMask.width where localMask[lx, ly] {
                let gx = offsetX + lx
                if gx >= 0, gx < global.width {
                    global.set(gx, gy, false)
                }
            }
        }
    }

    private func extractManualComponents(
        from mask: BitMask
    ) -> [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)] {
        guard let overall = mask.boundingRect(), !overall.isEmpty else { return [] }
        let w = overall.width
        let h = overall.height
        var visited = [Bool](repeating: false, count: w * h)
        var components: [(id: UUID, bounds: PixelRect, localMask: BitMask, area: Int)] = []

        var queueX: [Int] = []
        var queueY: [Int] = []

        for sy in 0..<h {
            for sx in 0..<w {
                let idx = sy * w + sx
                guard !visited[idx], mask[overall.x + sx, overall.y + sy] else { continue }

                visited[idx] = true
                queueX.removeAll(keepingCapacity: true)
                queueY.removeAll(keepingCapacity: true)
                queueX.append(sx)
                queueY.append(sy)

                var head = 0
                var minX = sx, maxX = sx, minY = sy, maxY = sy
                while head < queueX.count {
                    let cx = queueX[head]
                    let cy = queueY[head]
                    head += 1

                    if cx < minX { minX = cx }
                    if cx > maxX { maxX = cx }
                    if cy < minY { minY = cy }
                    if cy > maxY { maxY = cy }

                    for dy in -1...1 {
                        let ny = cy + dy
                        guard ny >= 0, ny < h else { continue }
                        for dx in -1...1 where !(dx == 0 && dy == 0) {
                            let nx = cx + dx
                            guard nx >= 0, nx < w else { continue }
                            let nIdx = ny * w + nx
                            if !visited[nIdx] && mask[overall.x + nx, overall.y + ny] {
                                visited[nIdx] = true
                                queueX.append(nx)
                                queueY.append(ny)
                            }
                        }
                    }
                }

                let compRect = PixelRect(
                    x: overall.x + minX,
                    y: overall.y + minY,
                    width: maxX - minX + 1,
                    height: maxY - minY + 1
                )
                var local = BitMask(width: compRect.width, height: compRect.height)
                for i in 0..<queueX.count {
                    local.set(queueX[i] - minX, queueY[i] - minY, true)
                }
                components.append((id: UUID(), bounds: compRect, localMask: local, area: queueX.count))
            }
        }
        return components
    }
}
