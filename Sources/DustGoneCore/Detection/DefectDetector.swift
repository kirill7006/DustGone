import Accelerate
import Foundation

public struct DetectionResult: Sendable {
    public let width: Int
    public let height: Int
    public let candidates: [DefectCandidate]
    public let confirmedMask: BitMask
    public let uncertainMask: BitMask
    public let protectionMaps: ProtectionMapSet?

    public init(
        width: Int,
        height: Int,
        candidates: [DefectCandidate],
        confirmedMask: BitMask,
        uncertainMask: BitMask,
        protectionMaps: ProtectionMapSet? = nil
    ) {
        self.width = width
        self.height = height
        self.candidates = candidates
        self.confirmedMask = confirmedMask
        self.uncertainMask = uncertainMask
        self.protectionMaps = protectionMaps
    }

    public var allDetectedMask: BitMask {
        var combined = confirmedMask
        combined.union(uncertainMask)
        return combined
    }
}

/// Memory-bounded, cooperatively-cancellable multi-cue defect detector combining
/// multi-scale Top-Hat/DoG morphology, Hessian curvilinear hair tracking, and
/// precision-first protection shields.
public enum DefectDetector: Sendable {

    private static let singleTileMaxPixels = 4_500_000
    private static let tileCoreSize = 1536
    private static let tileOverlap = 80
    public static let defaultMaxProposalsPerTile = 800
    private static let detectMaxProposalsPerTile = 450

    public static func detect(
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings? = nil,
        includeProtectionMaps: Bool = false
    ) async throws -> DetectionResult {
        try Task.checkCancellation()

        let effectiveSettings = settings ?? profile.defaultSettings
        let width = buffer.width
        let height = buffer.height

        guard width > 0, height > 0 else {
            return DetectionResult(
                width: width,
                height: height,
                candidates: [],
                confirmedMask: BitMask(width: width, height: height),
                uncertainMask: BitMask(width: width, height: height),
                protectionMaps: nil
            )
        }

        let highRecallMode = effectiveSettings.useANECascade && DustPatchClassifier.isCoreMLAvailable()
        let totalPixels = width * height
        if totalPixels <= singleTileMaxPixels {
            let fullRect = PixelRect(x: 0, y: 0, width: width, height: height)
            let needMapsForHalo = effectiveSettings.haloRefinementStrength > 0.01
            let tileOut = try detectInTile(
                buffer: buffer,
                tileRect: fullRect,
                coreRect: fullRect,
                profile: profile,
                settings: effectiveSettings,
                retainProtectionMaps: includeProtectionMaps || needMapsForHalo,
                highRecallMode: highRecallMode,
                maxProposalsPerTile: defaultMaxProposalsPerTile
            )
            var finalized = finalizeCandidates(
                tileOut.candidates,
                buffer: buffer,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
            finalized = try refineCandidatesWithHaloRefiner(
                finalized,
                buffer: buffer,
                tileMaps: tileOut.protectionMaps,
                settings: effectiveSettings
            )
            return buildResult(
                width: width,
                height: height,
                candidates: finalized,
                protectionMaps: includeProtectionMaps ? tileOut.protectionMaps : nil
            )
        }

        // Tiled processing for 12-60 MP frames (bounded concurrency keeps peak memory < 1.8 GB)
        var tileSpecs: [(index: Int, coreRect: PixelRect, tileRect: PixelRect)] = []
        var y = 0
        while y < height {
            var x = 0
            let coreH = min(tileCoreSize, height - y)
            while x < width {
                let coreW = min(tileCoreSize, width - x)
                let coreRect = PixelRect(x: x, y: y, width: coreW, height: coreH)
                let tileRect = coreRect.expanded(by: tileOverlap, clampedToWidth: width, height: height)
                tileSpecs.append((tileSpecs.count, coreRect, tileRect))
                x += tileCoreSize
            }
            y += tileCoreSize
        }

        let tileCount = tileSpecs.count
        let maxConcurrent = min(3, max(1, ProcessInfo.processInfo.activeProcessorCount / 2))
        var tileResults = [[TileCandidate]](repeating: [], count: tileCount)

        try await withThrowingTaskGroup(of: (Int, [TileCandidate]).self) { group in
            var nextIdx = 0
            let initial = min(maxConcurrent, tileCount)
            for _ in 0..<initial {
                let spec = tileSpecs[nextIdx]
                nextIdx += 1
                group.addTask {
                    let out = try autoreleasepool {
                        try detectInTile(
                            buffer: buffer,
                            tileRect: spec.tileRect,
                            coreRect: spec.coreRect,
                            profile: profile,
                            settings: effectiveSettings,
                            retainProtectionMaps: false,
                            highRecallMode: highRecallMode,
                            maxProposalsPerTile: detectMaxProposalsPerTile
                        )
                    }
                    return (spec.index, out.candidates)
                }
            }
            for try await (idx, cands) in group {
                tileResults[idx] = cands
                if nextIdx < tileCount {
                    let spec = tileSpecs[nextIdx]
                    nextIdx += 1
                    group.addTask {
                        let out = try autoreleasepool {
                            try detectInTile(
                                buffer: buffer,
                                tileRect: spec.tileRect,
                                coreRect: spec.coreRect,
                                profile: profile,
                                settings: effectiveSettings,
                                retainProtectionMaps: false,
                                highRecallMode: highRecallMode,
                                maxProposalsPerTile: detectMaxProposalsPerTile
                            )
                        }
                        return (spec.index, out.candidates)
                    }
                }
            }
        }

        var rawTileCandidates: [TileCandidate] = []
        rawTileCandidates.reserveCapacity(tileResults.reduce(0) { $0 + $1.count })
        for list in tileResults {
            rawTileCandidates.append(contentsOf: list)
        }

        try Task.checkCancellation()
        let merged = mergeSeamTouchingCandidates(
            rawTileCandidates,
            imageWidth: width,
            imageHeight: height,
            settings: effectiveSettings
        )
        var finalized = finalizeCandidates(
            merged,
            buffer: buffer,
            imageWidth: width,
            imageHeight: height,
            settings: effectiveSettings
        )
        finalized = try refineCandidatesWithHaloRefiner(
            finalized,
            buffer: buffer,
            tileMaps: nil,
            settings: effectiveSettings
        )

        let globalMaps: ProtectionMapSet? = includeProtectionMaps
            ? ProtectionMaps.compute(from: buffer, rect: nil, settings: effectiveSettings)
            : nil

        return buildResult(
            width: width,
            height: height,
            candidates: finalized,
            protectionMaps: globalMaps
        )
    }

    /// Runs Stage 1 High-Recall Proposal Mode and extracts `[8, 64, 64]` dual-scale patches
    /// and 16 normalized classical features for every proposal (used by CLI / ANE trainer).
    public static func extractProposalPatches(
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings? = nil,
        maxProposalsPerTile: Int = defaultMaxProposalsPerTile
    ) async throws -> [ProposalDumpItem] {
        try Task.checkCancellation()

        var effectiveSettings = settings ?? profile.defaultSettings
        effectiveSettings.useANECascade = true

        let width = buffer.width
        let height = buffer.height
        guard width > 0, height > 0 else { return [] }

        let rawProposals: [TileCandidate]
        if width * height <= singleTileMaxPixels {
            let fullRect = PixelRect(x: 0, y: 0, width: width, height: height)
            let tileOut = try detectInTile(
                buffer: buffer,
                tileRect: fullRect,
                coreRect: fullRect,
                profile: profile,
                settings: effectiveSettings,
                retainProtectionMaps: false,
                highRecallMode: true,
                maxProposalsPerTile: maxProposalsPerTile
            )
            rawProposals = tileOut.candidates
        } else {
            var collected: [TileCandidate] = []
            var y = 0
            while y < height {
                var x = 0
                let coreH = min(tileCoreSize, height - y)
                while x < width {
                    try Task.checkCancellation()
                    let coreW = min(tileCoreSize, width - x)
                    let coreRect = PixelRect(x: x, y: y, width: coreW, height: coreH)
                    let tileRect = coreRect.expanded(by: tileOverlap, clampedToWidth: width, height: height)
                    let tileOut = try detectInTile(
                        buffer: buffer,
                        tileRect: tileRect,
                        coreRect: coreRect,
                        profile: profile,
                        settings: effectiveSettings,
                        retainProtectionMaps: false,
                        highRecallMode: true,
                        maxProposalsPerTile: maxProposalsPerTile
                    )
                    collected.append(contentsOf: tileOut.candidates)
                    x += tileCoreSize
                }
                y += tileCoreSize
            }
            rawProposals = mergeSeamTouchingCandidates(
                collected,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
        }

        var items: [ProposalDumpItem] = []
        items.reserveCapacity(rawProposals.count)
        for (idx, item) in rawProposals.enumerated() {
            try Task.checkCancellation()
            guard item.area >= effectiveSettings.minDefectArea && item.area <= effectiveSettings.maxDefectArea else {
                continue
            }
            let eval = evaluateTileCandidate(
                item,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
            let patch = DustPatchClassifier.extractDualScalePatch(
                from: buffer,
                bounds: eval.clampedBounds,
                localMask: item.localMask
            )
            items.append(ProposalDumpItem(
                candidateIndex: idx,
                bounds: eval.clampedBounds,
                area: item.area,
                stage1Type: eval.defectType,
                features: eval.features,
                patch8x64x64: patch,
                stage1Confidence: eval.stage1Confidence,
                stage1SemanticGuess: DustPatchClassifier.semanticClass(from: eval.defectType),
                localMask: item.localMask
            ))
        }
        return items
    }

    // MARK: - Internal Tile Structures & Pipeline

    private struct TileCandidate: Sendable {
        var bounds: PixelRect
        var localMask: BitMask
        var area: Int
        var brightVotes: Int
        var darkVotes: Int
        var hairVotes: Int
        var smudgeVotes: Int
        var sumZ: Float
        var maxZ: Float
        var sumEdge: Float
        var sumEdgeBand16: Float
        var sumEdgeTanX: Float
        var sumEdgeTanY: Float
        var sumText: Float
        var sumTexture: Float
        var sumSpecular: Float
        var sumCrossTexture: Float
        var sumRawContrast: Float
        var sumChromaContrast: Float
        var sumBilateralSym: Float
        var sumBgNoise: Float
        var sumTexTanX: Float
        var sumTexTanY: Float
        var touchesInternalSeam: Bool
    }

    private struct TileDetectionOutput: Sendable {
        let candidates: [TileCandidate]
        let protectionMaps: ProtectionMapSet?
    }

    private static func detectInTile(
        buffer: ImageBuffer16,
        tileRect: PixelRect,
        coreRect: PixelRect,
        profile: MaterialProfile,
        settings: RetouchSettings,
        retainProtectionMaps: Bool,
        highRecallMode: Bool,
        maxProposalsPerTile: Int
    ) throws -> TileDetectionOutput {
        try Task.checkCancellation()

        let w = tileRect.width
        let h = tileRect.height
        let count = w * h

        let (luma, chroma, labA, labB) = MorphologyEngine.extractLuminanceChromaAndLabAB(from: buffer, rect: tileRect)

        try Task.checkCancellation()
        let maps = ProtectionMaps.compute(
            luma: luma,
            chroma: chroma,
            width: w,
            height: h,
            settings: settings
        )

        let analysisLuma: [Float]
        if settings.preservePeriodicRidges {
            analysisLuma = ProtectionMaps.destripePeriodicTexture(luma: luma, width: w, height: h, maps: maps)
        } else {
            analysisLuma = luma
        }
        let hfNoise = HairDetector.estimateHighFreqNoise(luma: analysisLuma, width: w, height: h)
        // Erode high-freq noise over r=18 so internal particulate grain of 15-35px dust specks
        // does not inflate the surrounding background noise estimate.
        let bgNoise = MorphologyEngine.erode(hfNoise, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

        try Task.checkCancellation()
        let effectiveHairSens = highRecallMode ? max(0.72, min(1.0, settings.hairSensitivity + 0.12)) : settings.hairSensitivity
        let hair = HairDetector.detect(
            luma: analysisLuma,
            width: w,
            height: h,
            scales: [1.0, 2.0, 3.2],
            sensitivity: effectiveHairSens,
            localNoiseSigma: bgNoise,
            highRecall: highRecallMode
        )

        try Task.checkCancellation()

        // Multi-scale White & Black Top-Hat on destriped luma for bright/dark dust (scoped to free temp buffers)
        let down2x = highRecallMode ? MorphologyEngine.downsample2xMean(analysisLuma, width: w, height: h) : (data: [Float](), width: 0, height: 0)
        let (wthMax, bthMax, wth4): ([Float], [Float], [Float]) = {
            let w4 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let wth10 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 10, usePyramidForLargeRadii: false)
            let wth18 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

            let bth4 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let bth10 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 10, usePyramidForLargeRadii: false)
            let bth18 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

            var wm = [Float](repeating: 0, count: count)
            var bm = [Float](repeating: 0, count: count)
            if highRecallMode {
                let wth26 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 26, usePyramidForLargeRadii: false)
                let bth26 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 26, usePyramidForLargeRadii: false)
                for i in 0..<count {
                    wm[i] = max(max(w4[i], wth10[i]), max(wth18[i], wth26[i]))
                    bm[i] = max(max(bth4[i], bth10[i]), max(bth18[i], bth26[i]))
                }
            } else {
                for i in 0..<count {
                    wm[i] = max(w4[i], max(wth10[i], wth18[i]))
                    bm[i] = max(bth4[i], max(bth10[i], bth18[i]))
                }
            }
            return (wm, bm, highRecallMode ? [] : w4)
        }()

        let zWhite = robustZWithNoiseCap(
            wthMax,
            hfNoise: bgNoise,
            edgeShield: nil,
            width: w,
            height: h,
            windowRadius: 48,
            sigmaFloor: 0.0038,
            minNoiseCap: highRecallMode ? 0.0085 : nil
        )
        let zBlack = robustZWithNoiseCap(
            bthMax,
            hfNoise: bgNoise,
            edgeShield: nil,
            width: w,
            height: h,
            windowRadius: 48,
            sigmaFloor: 0.0038,
            minNoiseCap: highRecallMode ? 0.0085 : nil
        )

        // Opponent-chroma (CIE Lab a*, b*) local top-hat anomaly (2x downsampled for r=14, scoped to free temp buffers)
        let (chromaAnomaly, chromaDomChannel, zChroma): ([Float], [UInt8], [Float]) = {
            let wthA4 = MorphologyEngine.whiteTopHat(labA, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let bthA4 = MorphologyEngine.blackTopHat(labA, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let wthB4 = MorphologyEngine.whiteTopHat(labB, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
            let bthB4 = MorphologyEngine.blackTopHat(labB, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)

            let dA = MorphologyEngine.downsample2xMean(labA, width: w, height: h)
            let dB = MorphologyEngine.downsample2xMean(labB, width: w, height: h)
            let wA14d = MorphologyEngine.whiteTopHat(dA.data, width: dA.width, height: dA.height, radius: 7, usePyramidForLargeRadii: false)
            let bA14d = MorphologyEngine.blackTopHat(dA.data, width: dA.width, height: dA.height, radius: 7, usePyramidForLargeRadii: false)
            let wB14d = MorphologyEngine.whiteTopHat(dB.data, width: dB.width, height: dB.height, radius: 7, usePyramidForLargeRadii: false)
            let bB14d = MorphologyEngine.blackTopHat(dB.data, width: dB.width, height: dB.height, radius: 7, usePyramidForLargeRadii: false)

            var cAnom = [Float](repeating: 0, count: count)
            var cDom = [UInt8](repeating: 0, count: count)
            let dw = dA.width
            let dh = dA.height
            for y in 0..<h {
                let dy = min(y >> 1, dh - 1)
                let dRow = dy * dw
                let row = y * w
                for x in 0..<w {
                    let i = row + x
                    let di = dRow + min(x >> 1, dw - 1)
                    let pa = max(wthA4[i], wA14d[di])
                    let na = max(bthA4[i], bA14d[di])
                    let pb = max(wthB4[i], wB14d[di])
                    let nb = max(bthB4[i], bB14d[di])
                    let ma = max(pa, na)
                    let mb = max(pb, nb)
                    cAnom[i] = hypot(ma, mb)
                    if ma >= mb {
                        cDom[i] = (pa >= na) ? 0 : 1
                    } else {
                        cDom[i] = (pb >= nb) ? 2 : 3
                    }
                }
            }
            let chromaHf = HairDetector.estimateHighFreqNoise(luma: cAnom, width: w, height: h)
            let chromaBgNoise = MorphologyEngine.erode(chromaHf, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)
            let zC = robustZWithNoiseCap(cAnom, hfNoise: chromaBgNoise, edgeShield: nil, width: w, height: h, windowRadius: 48, sigmaFloor: 0.012)
            return (cAnom, cDom, zC)
        }()

        let zDir: [Float]
        if settings.preservePeriodicRidges {
            zDir = robustZWithNoiseCap(maps.directionalResidual, hfNoise: bgNoise, edgeShield: nil, width: w, height: h, windowRadius: 36, sigmaFloor: 0.0040)
        } else {
            zDir = []
        }

        // Smudge cue (large low-contrast soft region)
        let zSmudge: [Float]
        let smudgeResp: [Float]
        let smudgeBrightMap: [Bool]
        let smudgeTextZone: [Float]
        if settings.smudgeSensitivity > 0.05 {
            let wSm = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 32, usePyramidForLargeRadii: true)
            let bSm = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 32, usePyramidForLargeRadii: true)
            var resp = [Float](repeating: 0, count: count)
            var isBr = [Bool](repeating: false, count: count)
            for i in 0..<count {
                if wSm[i] >= bSm[i] {
                    resp[i] = wSm[i]
                    isBr[i] = true
                } else {
                    resp[i] = bSm[i]
                    isBr[i] = false
                }
            }
            smudgeResp = resp
            smudgeBrightMap = isBr
            zSmudge = robustZWithNoiseCap(resp, hfNoise: bgNoise, edgeShield: maps.edgeShield, width: w, height: h, windowRadius: 64, sigmaFloor: 0.0048)
            smudgeTextZone = MorphologyEngine.dilate(maps.textShield, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)
        } else {
            smudgeResp = []
            smudgeBrightMap = []
            zSmudge = []
            smudgeTextZone = []
        }

        try Task.checkCancellation()

        // Pixel-level foreground mask restricted to coreRect in local tile coordinates
        let coreLocalX0 = coreRect.x - tileRect.x
        let coreLocalY0 = coreRect.y - tileRect.y
        let cw = coreRect.width
        let ch = coreRect.height
        let coreCount = cw * ch

        var fgMask = BitMask(width: cw, height: ch)
        var pixelRole = [UInt8](repeating: 0, count: coreCount) // bitmask: 1=bright, 2=dark, 4=hair, 8=smudge
        var pixelZ = [Float](repeating: 0, count: coreCount)
        var pixelContrast = [Float](repeating: 0, count: coreCount)

        let sens = min(max(settings.sensitivity, 0.0), 1.0)
        let zDustThresh: Float = highRecallMode
            ? min(2.45, max(1.90, settings.minContrastSigma * (0.95 - 0.38 * sens)))
            : max(2.2, settings.minContrastSigma * (1.25 - 0.45 * sens))
        let zSmudgeThresh: Float = highRecallMode
            ? min(2.45, max(1.90, settings.minContrastSigma * (0.85 - 0.38 * settings.smudgeSensitivity)))
            : max(2.3, settings.minContrastSigma * (1.05 - 0.45 * settings.smudgeSensitivity))
        let zChromaThresh: Float = highRecallMode
            ? max(2.1, zDustThresh)
            : max(3.0, zDustThresh + 0.5)
        let edgeGate: Float = highRecallMode ? 0.68 : 0.42
        let textGate: Float = highRecallMode ? 0.88 : 0.42
        let hardEdgeGate: Float = highRecallMode ? 0.82 : 0.65
        let hairEdgeGate: Float = highRecallMode ? 0.45 : 0.24
        let hairShieldGate: Float = highRecallMode ? 0.52 : 0.30
        let hairTextGate: Float = highRecallMode ? 0.85 : 0.65
        let dustScales: [Float] = highRecallMode ? [5.0, 11.0, 19.0, 28.0, 38.0, 48.0] : [5.0, 11.0, 19.0, 28.0, 38.0]
        let hasDir = !zDir.isEmpty
        let hasSmudge = !zSmudge.isEmpty

        for cy in 0..<ch {
            let ty = coreLocalY0 + cy
            let tileRow = ty * w
            let coreRow = cy * cw

            for cx in 0..<cw {
                let tx = coreLocalX0 + cx
                let tIdx = tileRow + tx
                let cIdx = coreRow + cx

                let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                let textPen = maps.textShield[tIdx]
                let specPen = maps.specularShield[tIdx] * settings.specularHighlightProtection
                let texStrength = maps.textureShield[tIdx]

                // Common hard shield reject for structural edges/bevels on dust & smudges
                if edgePen >= hardEdgeGate {
                    continue
                }

                let texSuppression = settings.preservePeriodicRidges
                    ? texStrength * settings.ridgeSuppressionStrength
                    : 0.0
                let baseDustAmp: Float = highRecallMode
                    ? (analysisLuma[tIdx] < 0.14 ? 0.0065 : 0.009)
                    : 0.014
                let texDustSlope: Float = highRecallMode ? 0.005 : 0.016
                let minDustAmp: Float = baseDustAmp + texDustSlope * texSuppression
                let minChromaAmp: Float = (highRecallMode ? 0.038 : 0.055) + 0.018 * texSuppression

                // Near strong text/bevel zones in highRecallMode, require crisp SNR/contrast so markings/bevels don't bridge,
                // while allowing embossed low-contrast darkDust near text/logos (`textPen >= 0.52 && edgePen < 0.48`).
                let inShieldZone = highRecallMode && (textPen >= 0.52 || edgePen >= 0.48)
                let localZDust = inShieldZone ? max(zDustThresh, 2.40) : zDustThresh
                let localAmpDust = inShieldZone ? max(minDustAmp, 0.018) : minDustAmp
                let localZDarkDust = (highRecallMode && textPen >= 0.52 && edgePen < 0.48) ? max(zDustThresh, 2.25) : localZDust
                let localAmpDarkDust = (highRecallMode && textPen >= 0.52 && edgePen < 0.48) ? max(minDustAmp, 0.012) : localAmpDust

                var role: UInt8 = 0
                var zBest: Float = 0
                var cBest: Float = 0

                // Bright dust (verified against 4-axis ramp-invariant baseline)
                let specBlockedBright = !highRecallMode
                    && (specPen >= 0.30 || (maps.specularShield[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                    && wth4[tIdx] < 0.065
                if edgePen < edgeGate
                    && textPen < textGate
                    && !specBlockedBright
                    && zWhite[tIdx] >= localZDust
                    && wthMax[tIdx] >= localAmpDust
                    && passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: true,
                        scales: dustScales,
                        minContrast: localAmpDust * 0.55,
                        minRequiredAxes: 3
                    )
                {
                    role |= 1
                    zBest = max(zBest, zWhite[tIdx])
                    cBest = max(cBest, wthMax[tIdx])
                }

                // Dark dust (never suppressed by specular highlight shield)
                if edgePen < edgeGate
                    && textPen < textGate
                    && zBlack[tIdx] >= localZDarkDust
                    && bthMax[tIdx] >= localAmpDarkDust
                    && passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: false,
                        scales: dustScales,
                        minContrast: localAmpDarkDust * 0.55,
                        minRequiredAxes: 3
                    )
                {
                    role |= 2
                    zBest = max(zBest, zBlack[tIdx])
                    var darkContrast = bthMax[tIdx]
                    if analysisLuma[tIdx] < 0.10 && bgNoise[tIdx] < 0.002 && maps.edgeShield[tIdx] < 0.15 && maps.textShield[tIdx] < 0.15 {
                        let localBg = max(0.035, analysisLuma[tIdx] + bthMax[tIdx])
                        darkContrast = max(darkContrast, 0.12 * (bthMax[tIdx] / localBg))
                    }
                    cBest = max(cBest, darkContrast)
                }

                // Opponent-chroma anomaly cue for colored lint/fibers matching background luminance
                if role == 0
                    && edgePen < edgeGate
                    && textPen < textGate
                    && specPen < 0.40
                    && zChroma[tIdx] >= zChromaThresh
                    && chromaAnomaly[tIdx] >= minChromaAmp
                {
                    let dom = chromaDomChannel[tIdx]
                    let domField = (dom <= 1) ? labA : labB
                    let domPos = (dom == 0 || dom == 2)
                    if passesSymmetricBaselineCheck(
                        luma: domField, width: w, height: h,
                        x: tx, y: ty, isBright: domPos,
                        scales: [5.0, 11.0, 19.0, 28.0],
                        minContrast: minChromaAmp * 0.45,
                        minRequiredAxes: 3
                    ) {
                        role |= (analysisLuma[tIdx] >= 0.5 ? 2 : 1)
                        zBest = max(zBest, zChroma[tIdx])
                        cBest = max(cBest, chromaAnomaly[tIdx] * 0.65)
                    }
                }

                // Curvilinear hair/lint
                let isBrightHair = hair.brightHairMask[tx, ty]
                let isDarkHair = hair.darkHairMask[tx, ty]
                if (isBrightHair || isDarkHair) && edgePen < hairEdgeGate && maps.edgeShield[tIdx] < hairShieldGate && textPen < hairTextGate {
                    let alignedWithTex = !highRecallMode && settings.preservePeriodicRidges
                        && maps.isAlignedWithTexture(
                            tx: hair.orientationX[tIdx],
                            ty: hair.orientationY[tIdx],
                            at: tIdx,
                            toleranceDegrees: 15.0,
                            minTextureShield: 0.35
                        )
                    let alignedWithBevel = !highRecallMode && settings.edgeProtectionStrength >= 0.25
                        && maps.isAlignedWithEdge(
                            tx: hair.orientationX[tIdx],
                            ty: hair.orientationY[tIdx],
                            at: tIdx,
                            toleranceDegrees: 32.0,
                            minEdgeBand: 0.15
                        )
                    let hairSpecBlocked = !highRecallMode && isBrightHair && !isDarkHair && specPen >= 0.45
                    if !alignedWithTex && !alignedWithBevel && !hairSpecBlocked {
                        role |= 4
                        role |= (isBrightHair ? 1 : 2)
                        let hairZ = max(hair.ridgeStrength[tIdx], isBrightHair ? zWhite[tIdx] : zBlack[tIdx])
                        zBest = max(zBest, hairZ)
                        cBest = max(cBest, max(wthMax[tIdx], bthMax[tIdx]))
                    }
                }

                // Semi-transparent smudge (always guard bevels, glare, and text blocks so r=32 top-hat never bridges)
                let smudgeMinAmp = (highRecallMode ? 0.010 : 0.013) + 0.010 * texSuppression
                if hasSmudge
                    && edgePen < (highRecallMode ? 0.50 : edgeGate)
                    && maps.edgeBand16[tIdx] < (highRecallMode ? 0.45 : 0.35)
                    && zSmudge[tIdx] >= zSmudgeThresh
                    && smudgeResp[tIdx] >= smudgeMinAmp
                    && smudgeResp[tIdx] <= 0.25
                    && specPen < (highRecallMode ? 0.30 : 0.22)
                    && maps.specularShield[tIdx] < (highRecallMode ? 0.30 : 0.22)
                    && textPen < (highRecallMode ? 0.50 : 0.35)
                    && smudgeTextZone[tIdx] < (highRecallMode ? 0.50 : 0.35)
                {
                    let smudgeBright = smudgeBrightMap[tIdx]
                    if passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: smudgeBright,
                        scales: [22.0, 34.0, 48.0],
                        minContrast: smudgeMinAmp * 0.55,
                        minRequiredAxes: 3
                    ) {
                        role |= 8
                        role |= (smudgeBright ? 1 : 2)
                        zBest = max(zBest, zSmudge[tIdx])
                        cBest = max(cBest, smudgeResp[tIdx])
                    }
                }

                if role != 0 {
                    fgMask.set(cx, cy, true)
                    pixelRole[cIdx] = role
                    pixelZ[cIdx] = zBest
                    pixelContrast[cIdx] = cBest
                }
            }
        }

        // Symmetric-core dust region growth: expand verified dust seeds into adjacent same-polarity
        // foreground pixels that meet full SNR & amplitude thresholds (which outer skirt pixels of
        // 15-35px specks can fail in the 4-axis check simply because the core peak sits to one side).
        var dustQueue: [(idx: Int, dist: Int)] = []
        dustQueue.reserveCapacity(1024)
        for cIdx in 0..<coreCount {
            let r = pixelRole[cIdx]
            if (r & 3) != 0 && (r & 4) == 0 {
                dustQueue.append((cIdx, 0))
            }
        }
        var dHead = 0
        while dHead < dustQueue.count {
            let entry = dustQueue[dHead]
            dHead += 1
            guard entry.dist < (highRecallMode ? 14 : 18) else { continue }
            let cIdx = entry.idx
            let cx = cIdx % cw
            let cy = cIdx / cw
            let sRole = pixelRole[cIdx]
            let wantBright = (sRole & 1) != 0 && (sRole & 2) == 0
            let wantDark = (sRole & 2) != 0 && (sRole & 1) == 0

            for dy in -1...1 {
                let ny = cy + dy
                guard ny >= 0, ny < ch else { continue }
                for dx in -1...1 where (dx != 0 || dy != 0) {
                    let nx = cx + dx
                    guard nx >= 0, nx < cw else { continue }
                    let nCore = ny * cw + nx
                    guard pixelRole[nCore] == 0 else { continue }
                    let tx = coreLocalX0 + nx
                    let ty = coreLocalY0 + ny
                    let tIdx = ty * w + tx
                    let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                    let textPen = maps.textShield[tIdx]
                    let growEdgeGate: Float = highRecallMode ? 0.46 : 0.36
                    let growTextGate: Float = highRecallMode ? 0.52 : 0.42
                    guard edgePen < growEdgeGate && textPen < growTextGate else { continue }
                    let texStrength = maps.textureShield[tIdx]
                    let texSupp = settings.preservePeriodicRidges ? texStrength * settings.ridgeSuppressionStrength : 0.0
                    let minAmp: Float = (highRecallMode ? 0.012 : 0.014) + (highRecallMode ? 0.008 : 0.016) * texSupp
                    let growZThresh: Float = highRecallMode ? max(2.15, zDustThresh) : zDustThresh
                    let specPen = maps.specularShield[tIdx] * settings.specularHighlightProtection
                    let specBlocked = !highRecallMode
                        && (specPen >= 0.30 || (maps.specularShield[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                        && wth4[tIdx] < 0.065

                    if wantBright && !specBlocked && zWhite[tIdx] >= growZThresh && wthMax[tIdx] >= minAmp {
                        fgMask.set(nx, ny, true)
                        pixelRole[nCore] = 1
                        pixelZ[nCore] = zWhite[tIdx]
                        pixelContrast[nCore] = wthMax[tIdx]
                        dustQueue.append((nCore, entry.dist + 1))
                    } else if wantDark && zBlack[tIdx] >= growZThresh && bthMax[tIdx] >= minAmp {
                        fgMask.set(nx, ny, true)
                        pixelRole[nCore] = 2
                        pixelZ[nCore] = zBlack[tIdx]
                        pixelContrast[nCore] = bthMax[tIdx]
                        dustQueue.append((nCore, entry.dist + 1))
                    }
                }
            }
        }

        // Contrast-gated 1-pixel rim recovery so soft anti-aliased defect borders aren't clipped
        let seedRole = pixelRole
        let rimEdgeGate: Float = highRecallMode ? 0.55 : 0.42
        let rimTextGate: Float = highRecallMode ? 0.60 : 0.42
        for cy in 1..<(ch - 1) {
            let ty = coreLocalY0 + cy
            let tileRow = ty * w
            let coreRow = cy * cw
            for cx in 1..<(cw - 1) {
                let cIdx = coreRow + cx
                guard seedRole[cIdx] == 0 else { continue }
                let tx = coreLocalX0 + cx
                let tIdx = tileRow + tx
                let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                let textPen = maps.textShield[tIdx]
                guard textPen < rimTextGate && edgePen < rimEdgeGate else { continue }

                var neighborRole: UInt8 = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let r = seedRole[(cy + dy) * cw + (cx + dx)]
                        if r != 0 { neighborRole |= r }
                    }
                }
                guard neighborRole != 0 else { continue }

                let amp = max(wthMax[tIdx], max(bthMax[tIdx], hasSmudge ? smudgeResp[tIdx] : 0.0))
                let zMax = max(zWhite[tIdx], max(zBlack[tIdx], hasSmudge ? zSmudge[tIdx] : 0.0))
                if amp >= 0.012 && zMax >= 0.58 * zDustThresh {
                    let isBright = (neighborRole & 1) != 0 && (neighborRole & 2) == 0
                    let isDark = (neighborRole & 2) != 0 && (neighborRole & 1) == 0
                    let passesSym: Bool
                    if isBright {
                        passesSym = passesSymmetricBaselineCheck(
                            luma: analysisLuma, width: w, height: h,
                            x: tx, y: ty, isBright: true,
                            scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                            minContrast: 0.008
                        )
                    } else if isDark {
                        passesSym = passesSymmetricBaselineCheck(
                            luma: analysisLuma, width: w, height: h,
                            x: tx, y: ty, isBright: false,
                            scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                            minContrast: 0.008
                        )
                    } else {
                        passesSym = true
                    }
                    if passesSym {
                        fgMask.set(cx, cy, true)
                        pixelRole[cIdx] = neighborRole
                        pixelZ[cIdx] = zMax
                        pixelContrast[cIdx] = amp
                    }
                }
            }
        }

        // Pass B (High-Recall mode only): 2x-downsampled coarse smoothed-luma (sigma = 1.1 @ 2x, r = 6, 12)
        // rescuing >= 24 px dust on 2D knurled weave / defocused optical blur at 4x speed/memory
        // without smearing Pass A sharp specks (enforced via a 4 px moat around all Pass A pixels).
        if highRecallMode, down2x.width >= 8, down2x.height >= 8 {
            try Task.checkCancellation()
            let dw = down2x.width
            let dh = down2x.height
            let dCount = dw * dh
            let coarseLuma = MorphologyEngine.gaussianBlur(down2x.data, width: dw, height: dh, sigma: 1.1)
            let hfCoarse = HairDetector.estimateHighFreqNoise(luma: coarseLuma, width: dw, height: dh)
            let bgCoarse = MorphologyEngine.erode(hfCoarse, width: dw, height: dh, radius: 9, usePyramidForLargeRadii: false)
            let wc6 = MorphologyEngine.whiteTopHat(coarseLuma, width: dw, height: dh, radius: 6, usePyramidForLargeRadii: false)
            let wc12 = MorphologyEngine.whiteTopHat(coarseLuma, width: dw, height: dh, radius: 12, usePyramidForLargeRadii: false)
            let bc6 = MorphologyEngine.blackTopHat(coarseLuma, width: dw, height: dh, radius: 6, usePyramidForLargeRadii: false)
            let bc12 = MorphologyEngine.blackTopHat(coarseLuma, width: dw, height: dh, radius: 12, usePyramidForLargeRadii: false)

            var wthCoarse = [Float](repeating: 0, count: dCount)
            var bthCoarse = [Float](repeating: 0, count: dCount)
            for i in 0..<dCount {
                wthCoarse[i] = max(wc6[i], wc12[i])
                bthCoarse[i] = max(bc6[i], bc12[i])
            }
            let zWC = robustZWithNoiseCap(wthCoarse, hfNoise: bgCoarse, edgeShield: nil, width: dw, height: dh, windowRadius: 24, sigmaFloor: 0.0030, minNoiseCap: 0.0050)
            let zBC = robustZWithNoiseCap(bthCoarse, hfNoise: bgCoarse, edgeShield: nil, width: dw, height: dh, windowRadius: 24, sigmaFloor: 0.0030, minNoiseCap: 0.0050)

            var passAMoat = [Bool](repeating: false, count: coreCount)
            for cy in 0..<ch {
                let row = cy * cw
                for cx in 0..<cw where pixelRole[row + cx] != 0 {
                    let y0 = max(0, cy - 4), y1 = min(ch - 1, cy + 4)
                    let x0 = max(0, cx - 4), x1 = min(cw - 1, cx + 4)
                    for ny in y0...y1 {
                        let nRow = ny * cw
                        for nx in x0...x1 {
                            passAMoat[nRow + nx] = true
                        }
                    }
                }
            }

            var coarseRole = [UInt8](repeating: 0, count: coreCount)
            var coarseZ = [Float](repeating: 0, count: coreCount)
            var coarseAmp = [Float](repeating: 0, count: coreCount)
            var coarseQueue: [(idx: Int, dist: Int)] = []
            coarseQueue.reserveCapacity(512)

            for cy in 0..<ch {
                let ty = coreLocalY0 + cy
                let dy2 = min(ty >> 1, dh - 1)
                let tileRow = ty * w
                let dRow = dy2 * dw
                let coreRow = cy * cw
                for cx in 0..<cw {
                    let cIdx = coreRow + cx
                    guard !passAMoat[cIdx] else { continue }
                    let tx = coreLocalX0 + cx
                    let tIdx = tileRow + tx
                    let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                    let textPen = maps.textShield[tIdx]
                    guard edgePen < 0.50 && textPen < 0.55 else { continue }

                    let dx2 = min(tx >> 1, dw - 1)
                    let dIdx = dRow + dx2
                    var roleC: UInt8 = 0
                    var zC: Float = 0
                    var aC: Float = 0
                    if zWC[dIdx] >= 2.55 && wthCoarse[dIdx] >= 0.014
                        && passesSymmetricBaselineCheck(
                            luma: coarseLuma, width: dw, height: dh,
                            x: dx2, y: dy2, isBright: true,
                            scales: [5.0, 9.0, 14.0, 19.0],
                            minContrast: 0.010,
                            minRequiredAxes: 3
                        )
                    {
                        roleC = 1
                        zC = zWC[dIdx]
                        aC = wthCoarse[dIdx]
                    } else if zBC[dIdx] >= 2.55 && bthCoarse[dIdx] >= 0.014
                        && passesSymmetricBaselineCheck(
                            luma: coarseLuma, width: dw, height: dh,
                            x: dx2, y: dy2, isBright: false,
                            scales: [5.0, 9.0, 14.0, 19.0],
                            minContrast: 0.010,
                            minRequiredAxes: 3
                        )
                    {
                        roleC = 2
                        zC = zBC[dIdx]
                        aC = bthCoarse[dIdx]
                    }

                    if roleC != 0 {
                        coarseRole[cIdx] = roleC
                        coarseZ[cIdx] = zC
                        coarseAmp[cIdx] = aC
                        coarseQueue.append((cIdx, 0))
                    }
                }
            }

            var cHead = 0
            while cHead < coarseQueue.count {
                let entry = coarseQueue[cHead]
                cHead += 1
                guard entry.dist < 22 else { continue }
                let cIdx = entry.idx
                let cx = cIdx % cw
                let cy = cIdx / cw
                let sRole = coarseRole[cIdx]
                for dy in -1...1 {
                    let ny = cy + dy
                    guard ny >= 0, ny < ch else { continue }
                    for dx in -1...1 where (dx != 0 || dy != 0) {
                        let nx = cx + dx
                        guard nx >= 0, nx < cw else { continue }
                        let nCore = ny * cw + nx
                        guard !passAMoat[nCore], coarseRole[nCore] == 0 else { continue }
                        let tx = coreLocalX0 + nx
                        let ty = coreLocalY0 + ny
                        let tIdx = ty * w + tx
                        let edgePen = maps.edgeShield[tIdx] * settings.edgeProtectionStrength
                        let textPen = maps.textShield[tIdx]
                        guard edgePen < 0.48 && textPen < 0.52 else { continue }
                        let dIdx = min(ty >> 1, dh - 1) * dw + min(tx >> 1, dw - 1)
                        if sRole == 1 && zWC[dIdx] >= 2.10 && wthCoarse[dIdx] >= 0.011 {
                            coarseRole[nCore] = 1
                            coarseZ[nCore] = zWC[dIdx]
                            coarseAmp[nCore] = wthCoarse[dIdx]
                            coarseQueue.append((nCore, entry.dist + 1))
                        } else if sRole == 2 && zBC[dIdx] >= 2.10 && bthCoarse[dIdx] >= 0.011 {
                            coarseRole[nCore] = 2
                            coarseZ[nCore] = zBC[dIdx]
                            coarseAmp[nCore] = bthCoarse[dIdx]
                            coarseQueue.append((nCore, entry.dist + 1))
                        }
                    }
                }
            }

            // Commit only Pass B components with area >= 24
            var cVisited = [UInt8](repeating: 0, count: coreCount)
            var cQueue = [Int]()
            var cComp = [Int]()
            for startIdx in 0..<coreCount where cVisited[startIdx] == 0 && coarseRole[startIdx] != 0 {
                cVisited[startIdx] = 1
                cQueue.removeAll(keepingCapacity: true)
                cComp.removeAll(keepingCapacity: true)
                cQueue.append(startIdx)
                var qHead = 0
                while qHead < cQueue.count {
                    let cur = cQueue[qHead]
                    qHead += 1
                    cComp.append(cur)
                    let cx = cur % cw
                    let cy = cur / cw
                    for dy in -1...1 {
                        let ny = cy + dy
                        guard ny >= 0, ny < ch else { continue }
                        for dx in -1...1 where (dx != 0 || dy != 0) {
                            let nx = cx + dx
                            guard nx >= 0, nx < cw else { continue }
                            let nIdx = ny * cw + nx
                            if cVisited[nIdx] == 0 && coarseRole[nIdx] != 0 {
                                cVisited[nIdx] = 1
                                cQueue.append(nIdx)
                            }
                        }
                    }
                }
                if cComp.count >= 24 && cComp.count <= settings.maxDefectArea {
                    for p in cComp {
                        fgMask.set(p % cw, p / cw, true)
                        pixelRole[p] = coarseRole[p]
                        pixelZ[p] = coarseZ[p]
                        pixelContrast[p] = coarseAmp[p]
                    }
                }
            }
        }

        try Task.checkCancellation()

        // 8-Connected Component Labeling on coreRect
        var visited = [UInt8](repeating: 0, count: coreCount)
        var queue = [Int]()
        var compIndices = [Int]()
        var candidates: [TileCandidate] = []

        let hasLeftSeam = coreRect.x > 0
        let hasRightSeam = coreRect.maxX < buffer.width
        let hasTopSeam = coreRect.y > 0
        let hasBottomSeam = coreRect.maxY < buffer.height

        let offsets: [(Int, Int)] = [
            (-1, -1), (0, -1), (1, -1),
            (-1,  0),          (1,  0),
            (-1,  1), (0,  1), (1,  1)
        ]

        for startIdx in 0..<coreCount {
            guard visited[startIdx] == 0, pixelRole[startIdx] != 0 else { continue }

            visited[startIdx] = 1
            queue.removeAll(keepingCapacity: true)
            compIndices.removeAll(keepingCapacity: true)
            queue.append(startIdx)
            var head = 0

            var minX = cw
            var minY = ch
            var maxX = -1
            var maxY = -1

            var brightVotes = 0
            var darkVotes = 0
            var hairVotes = 0
            var smudgeVotes = 0
            var sumZ: Float = 0
            var maxZ: Float = 0
            var sumEdge: Float = 0
            var sumEdgeBand16: Float = 0
            var sumEdgeTanX: Float = 0
            var sumEdgeTanY: Float = 0
            var refEdgeTanX: Float = 0
            var refEdgeTanY: Float = 0
            var hasEdgeTanRef = false
            var sumText: Float = 0
            var sumTexture: Float = 0
            var sumSpecular: Float = 0
            var sumCrossTex: Float = 0
            var sumRawContrast: Float = 0
            var sumChromaContrast: Float = 0
            var sumBilateralSym: Float = 0
            var sumBgNoise: Float = 0
            var sumTexTanX: Float = 0
            var sumTexTanY: Float = 0
            var refTexTanX: Float = 0
            var refTexTanY: Float = 0
            var hasTexTanRef = false
            var touchesSeam = false

            while head < queue.count {
                let cur = queue[head]
                head += 1
                compIndices.append(cur)

                let cx = cur % cw
                let cy = cur / cw
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }

                if (hasLeftSeam && cx == 0) ||
                   (hasRightSeam && cx == cw - 1) ||
                   (hasTopSeam && cy == 0) ||
                   (hasBottomSeam && cy == ch - 1) {
                    touchesSeam = true
                }

                let role = pixelRole[cur]
                if (role & 1) != 0 { brightVotes += 1 }
                if (role & 2) != 0 { darkVotes += 1 }
                if (role & 4) != 0 { hairVotes += 1 }
                if (role & 8) != 0 { smudgeVotes += 1 }

                let zVal = pixelZ[cur]
                sumZ += zVal
                if zVal > maxZ { maxZ = zVal }
                sumRawContrast += pixelContrast[cur]

                let tx = coreLocalX0 + cx
                let ty = coreLocalY0 + cy
                let tIdx = ty * w + tx
                sumChromaContrast += chromaAnomaly[tIdx]
                sumBgNoise += bgNoise[tIdx]
                let isBrightSym = (role & 1) != 0 && (role & 2) == 0
                let lumaSym = symmetricBaselineRatio(
                    luma: analysisLuma, width: w, height: h,
                    x: tx, y: ty, isBright: isBrightSym,
                    scales: [5.0, 11.0, 19.0, 28.0]
                )
                let chromaSym: Float = chromaAnomaly[tIdx] >= 0.04
                    ? symmetricBaselineRatio(
                        luma: chromaAnomaly, width: w, height: h,
                        x: tx, y: ty, isBright: true,
                        scales: [5.0, 11.0, 19.0, 28.0]
                    )
                    : 0.0
                sumBilateralSym += max(lumaSym, chromaSym)
                sumEdge += maps.edgeShield[tIdx]
                let eb16 = maps.edgeBand16[tIdx]
                sumEdgeBand16 += eb16
                if eb16 > 0.05 {
                    var etx = maps.edgeTangentX[tIdx]
                    var ety = maps.edgeTangentY[tIdx]
                    if !hasEdgeTanRef {
                        refEdgeTanX = etx
                        refEdgeTanY = ety
                        hasEdgeTanRef = true
                    } else if etx * refEdgeTanX + ety * refEdgeTanY < 0 {
                        etx = -etx
                        ety = -ety
                    }
                    sumEdgeTanX += etx * eb16
                    sumEdgeTanY += ety * eb16
                }
                sumText += maps.textShield[tIdx]
                sumTexture += maps.textureShield[tIdx]
                sumSpecular += maps.specularShield[tIdx]
                if hasDir && zDir[tIdx] >= zDustThresh * 0.78 {
                    sumCrossTex += 1.0
                }
                var ttx = maps.textureTangentX[tIdx]
                var tty = maps.textureTangentY[tIdx]
                if !hasTexTanRef {
                    refTexTanX = ttx
                    refTexTanY = tty
                    hasTexTanRef = true
                } else if ttx * refTexTanX + tty * refTexTanY < 0 {
                    ttx = -ttx
                    tty = -tty
                }
                sumTexTanX += ttx
                sumTexTanY += tty

                for (dx, dy) in offsets {
                    let nx = cx + dx
                    let ny = cy + dy
                    guard nx >= 0, nx < cw, ny >= 0, ny < ch else { continue }
                    let nIdx = ny * cw + nx
                    if visited[nIdx] == 0 && pixelRole[nIdx] != 0 {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                    }
                }
            }

            let area = compIndices.count
            // Allow small seam fragments so they can merge with adjacent tiles; non-seam fragments
            // below minDefectArea are discarded immediately.
            if !touchesSeam && (area < settings.minDefectArea || area > settings.maxDefectArea) {
                continue
            }

            let bw = maxX - minX + 1
            let bh = maxY - minY + 1
            var localMask = BitMask(width: bw, height: bh)
            for p in compIndices {
                let lx = (p % cw) - minX
                let ly = (p / cw) - minY
                localMask.set(lx, ly, true)
            }

            let globalBounds = PixelRect(
                x: coreRect.x + minX,
                y: coreRect.y + minY,
                width: bw,
                height: bh
            )

            candidates.append(TileCandidate(
                bounds: globalBounds,
                localMask: localMask,
                area: area,
                brightVotes: brightVotes,
                darkVotes: darkVotes,
                hairVotes: hairVotes,
                smudgeVotes: smudgeVotes,
                sumZ: sumZ,
                maxZ: maxZ,
                sumEdge: sumEdge,
                sumEdgeBand16: sumEdgeBand16,
                sumEdgeTanX: sumEdgeTanX,
                sumEdgeTanY: sumEdgeTanY,
                sumText: sumText,
                sumTexture: sumTexture,
                sumSpecular: sumSpecular,
                sumCrossTexture: sumCrossTex,
                sumRawContrast: sumRawContrast,
                sumChromaContrast: sumChromaContrast,
                sumBilateralSym: sumBilateralSym,
                sumBgNoise: sumBgNoise,
                sumTexTanX: sumTexTanX,
                sumTexTanY: sumTexTanY,
                touchesInternalSeam: touchesSeam
            ))
        }

        if highRecallMode && candidates.count > maxProposalsPerTile {
            candidates.sort { lhs, rhs in
                if lhs.touchesInternalSeam != rhs.touchesInternalSeam {
                    return lhs.touchesInternalSeam && !rhs.touchesInternalSeam
                }
                let pL = proposalProminence(lhs)
                let pR = proposalProminence(rhs)
                if abs(pL - pR) > 1e-5 { return pL > pR }
                if lhs.bounds.y != rhs.bounds.y { return lhs.bounds.y < rhs.bounds.y }
                return lhs.bounds.x < rhs.bounds.x
            }
            candidates.removeSubrange(maxProposalsPerTile..<candidates.count)
        }

        return TileDetectionOutput(
            candidates: candidates,
            protectionMaps: retainProtectionMaps ? maps : nil
        )
    }

    @inline(__always)
    private static func proposalProminence(_ c: TileCandidate) -> Float {
        let fArea = Float(max(1, c.area))
        let meanZ = c.sumZ / fArea
        let meanChroma = c.sumChromaContrast / fArea
        let meanText = c.sumText / fArea
        let meanEdge = c.sumEdge / fArea
        let shieldWeight = max(0.25, 1.0 - 0.50 * meanText - 0.40 * meanEdge)
        return (meanZ * sqrt(Float(min(c.area, 400))) + meanChroma * 15.0 + c.maxZ * 0.5) * shieldWeight
    }

    @inline(__always)
    private static func symmetricBaselineRatio(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        isBright: Bool,
        scales: [Float]
    ) -> Float {
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0
        let fx = Float(x)
        let fy = Float(y)
        var bestRatio: Float = 0.0

        for d in scales {
            let diag = d * 0.70710677
            @inline(__always)
            func sample(_ sx: Float, _ sy: Float) -> Float {
                let ix = min(max(Int(sx.rounded()), 0), width - 1)
                let iy = min(max(Int(sy.rounded()), 0), height - 1)
                return luma[iy * width + ix]
            }
            @inline(__always)
            func axis(_ dx: Float, _ dy: Float) -> Float {
                let dp = sign * (center - sample(fx + dx, fy + dy))
                let dn = sign * (center - sample(fx - dx, fy - dy))
                guard dp > 0.002 && dn > 0.002 else { return 0.0 }
                return 0.5 * (dp + dn)
            }
            var c0 = axis(d, 0)
            var c1 = axis(0, d)
            var c2 = axis(diag, diag)
            var c3 = axis(-diag, diag)
            if c0 > c1 { swap(&c0, &c1) }
            if c2 > c3 { swap(&c2, &c3) }
            if c0 > c2 { swap(&c0, &c2) }
            if c1 > c3 { swap(&c1, &c3) }
            if c1 > c2 { swap(&c1, &c2) }
            if c3 > 1e-5 {
                let ratio = c1 / c3
                if ratio > bestRatio { bestRatio = ratio }
            }
        }
        return min(max(bestRatio, 0.0), 1.0)
    }

    /// 4-axis bipolar ramp-invariant contrast check.
    /// Evaluates `L(p) - 0.5*(L(p+d*u) + L(p-d*u))` along 0, 45, 90, 135 deg and requires
    /// at least 3 of 4 axes (2nd smallest >= minContrast) to show matching polarity.
    @inline(__always)
    private static func passesSymmetricBaselineCheck(
        luma: [Float],
        width: Int,
        height: Int,
        x: Int,
        y: Int,
        isBright: Bool,
        scales: [Float],
        minContrast: Float,
        minRequiredAxes: Int = 3
    ) -> Bool {
        let center = luma[y * width + x]
        let sign: Float = isBright ? 1.0 : -1.0

        @inline(__always)
        func sampleExtrap(_ sx: Float, _ sy: Float) -> Float {
            let ix = Int(sx.rounded())
            let iy = Int(sy.rounded())
            let mx: Int
            let rx: Int
            if ix < 0 {
                mx = 0
                rx = min(-ix, width - 1)
            } else if ix >= width {
                mx = width - 1
                rx = max(width - 1 - (ix - (width - 1)), 0)
            } else {
                mx = -1
                rx = ix
            }
            let my: Int
            let ry: Int
            if iy < 0 {
                my = 0
                ry = min(-iy, height - 1)
            } else if iy >= height {
                my = height - 1
                ry = max(height - 1 - (iy - (height - 1)), 0)
            } else {
                my = -1
                ry = iy
            }
            if mx == -1 && my == -1 {
                return luma[ry * width + rx]
            }
            let edgeX = mx == -1 ? rx : mx
            let edgeY = my == -1 ? ry : my
            return 2.0 * luma[edgeY * width + edgeX] - luma[ry * width + rx]
        }

        let fx = Float(x)
        let fy = Float(y)
        let sideFloor = max(0.003, minContrast * 0.20)
        for d in scales {
            let diag = d * 0.70710677
            @inline(__always)
            func axisScore(_ dx: Float, _ dy: Float) -> Float {
                let lp = sampleExtrap(fx + dx, fy + dy)
                let ln = sampleExtrap(fx - dx, fy - dy)
                let dp = sign * (center - lp)
                let dn = sign * (center - ln)
                // Must stand out on both sides (rejects step-edge flanking halos)
                guard dp >= sideFloor && dn >= sideFloor else { return 0.0 }
                return 0.5 * (dp + dn)
            }

            var c0 = axisScore(d, 0)
            var c1 = axisScore(0, d)
            var c2 = axisScore(diag, diag)
            var c3 = axisScore(-diag, diag)

            // Sort 4 floats in-place using a minimal sorting network
            if c0 > c1 { swap(&c0, &c1) }
            if c2 > c3 { swap(&c2, &c3) }
            if c0 > c2 { swap(&c0, &c2) }
            if c1 > c3 { swap(&c1, &c3) }
            if c1 > c2 { swap(&c1, &c2) }

            let axisVal = minRequiredAxes <= 2 ? c2 : c1
            if axisVal >= minContrast {
                return true
            }
        }
        return false
    }

    private static func robustZWithNoiseCap(
        _ response: [Float],
        hfNoise: [Float],
        edgeShield: [Float]?,
        width: Int,
        height: Int,
        windowRadius: Int,
        sigmaFloor: Float,
        minNoiseCap: Float? = nil
    ) -> [Float] {
        let count = width * height
        guard count > 0 else { return [] }
        let (unmaskedMu, unmaskedMad) = MorphologyEngine.localMeanAndMAD(response, width: width, height: height, windowRadius: windowRadius)
        let mu: [Float]
        let mad: [Float]
        if let es = edgeShield {
            var validMask = [Float](repeating: 0, count: count)
            var maskedResp = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let v: Float = es[i] < 0.45 ? 1.0 : 0.0
                validMask[i] = v
                maskedResp[i] = response[i] * v
            }
            let validFrac = MorphologyEngine.boxFilter(validMask, width: width, height: height, radius: windowRadius)
            let numMu = MorphologyEngine.boxFilter(maskedResp, width: width, height: height, radius: windowRadius)
            var muArr = [Float](repeating: 0, count: count)
            var maskedAbsDev = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let mVal = validFrac[i] >= 0.25 ? (numMu[i] / validFrac[i]) : unmaskedMu[i]
                muArr[i] = mVal
                maskedAbsDev[i] = abs(response[i] - mVal) * validMask[i]
            }
            let numMad = MorphologyEngine.boxFilter(maskedAbsDev, width: width, height: height, radius: windowRadius)
            var madArr = [Float](repeating: 0, count: count)
            for i in 0..<count {
                madArr[i] = validFrac[i] >= 0.25 ? (numMad[i] / validFrac[i]) : unmaskedMad[i]
            }
            mu = muArr
            mad = madArr
        } else {
            mu = unmaskedMu
            mad = unmaskedMad
        }

        var z = [Float](repeating: 0, count: count)
        let floorVal = max(sigmaFloor, 1e-6)
        response.withUnsafeBufferPointer { rPtr in
            mu.withUnsafeBufferPointer { mPtr in
                mad.withUnsafeBufferPointer { sPtr in
                    hfNoise.withUnsafeBufferPointer { hPtr in
                        z.withUnsafeMutableBufferPointer { zPtr in
                            guard let r = rPtr.baseAddress,
                                  let m = mPtr.baseAddress,
                                  let s = sPtr.baseAddress,
                                  let hf = hPtr.baseAddress,
                                  let out = zPtr.baseAddress else { return }
                            for i in 0..<count {
                                // Cap local MAD using high-frequency noise & local mean so isolated large specks
                                // do not self-mask while repeating knurled/periodic textures retain full variance.
                                let defaultFloor: Float = (windowRadius <= 48 && hf[i] < 0.0012 && m[i] < 0.010) ? 0.006 : 0.014
                                let baseNoiseFloor: Float = minNoiseCap ?? defaultFloor
                                let noiseCap = max(baseNoiseFloor, max(2.4 * hf[i], 0.95 * m[i]))
                                let localSig = min(s[i], noiseCap)
                                let denom = localSig > floorVal ? localSig : floorVal
                                out[i] = (r[i] - m[i]) / denom
                            }
                        }
                    }
                }
            }
        }
        return z
    }

    // MARK: - Cross-Tile Seam Merging

    private static func mergeSeamTouchingCandidates(
        _ input: [TileCandidate],
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> [TileCandidate] {
        var seamIndices: [Int] = []
        var nonSeam: [TileCandidate] = []
        seamIndices.reserveCapacity(input.count / 4)
        nonSeam.reserveCapacity(input.count)

        for (i, c) in input.enumerated() {
            if c.touchesInternalSeam {
                seamIndices.append(i)
            } else {
                nonSeam.append(c)
            }
        }
        guard seamIndices.count > 1 else {
            return input
        }

        let seamItems = seamIndices.map { input[$0] }
        let n = seamItems.count
        var parent = Array(0..<n)

        func find(_ x: Int) -> Int {
            var cur = x
            while parent[cur] != cur {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }

        func unite(_ a: Int, _ b: Int) {
            let ra = find(a)
            let rb = find(b)
            if ra != rb { parent[rb] = ra }
        }

        for i in 0..<n {
            let a = seamItems[i]
            let aExp = a.bounds.expanded(by: 1, clampedToWidth: imageWidth, height: imageHeight)
            for j in (i + 1)..<n {
                let b = seamItems[j]
                if aExp.intersection(b.bounds).isEmpty { continue }
                if masksAre8Adjacent(a, b) {
                    unite(i, j)
                }
            }
        }

        var groups: [Int: [TileCandidate]] = [:]
        for i in 0..<n {
            groups[find(i), default: []].append(seamItems[i])
        }

        var result = nonSeam
        for (_, group) in groups {
            if group.count == 1 {
                result.append(group[0])
                continue
            }
            var unionRect = group[0].bounds
            for item in group.dropFirst() {
                unionRect = unionRect.union(item.bounds)
            }
            var unionMask = BitMask(width: unionRect.width, height: unionRect.height)
            var area = 0
            var brightVotes = 0
            var darkVotes = 0
            var hairVotes = 0
            var smudgeVotes = 0
            var sumZ: Float = 0
            var maxZ: Float = 0
            var sumEdge: Float = 0
            var sumEdgeBand16: Float = 0
            var sumEdgeTanX: Float = 0
            var sumEdgeTanY: Float = 0
            var refEdgeTanX: Float = 0
            var refEdgeTanY: Float = 0
            var hasEdgeTanRef = false
            var sumText: Float = 0
            var sumTexture: Float = 0
            var sumSpecular: Float = 0
            var sumCrossTex: Float = 0
            var sumRawContrast: Float = 0
            var sumChromaContrast: Float = 0
            var sumBilateralSym: Float = 0
            var sumBgNoise: Float = 0
            var sumTexTanX: Float = 0
            var sumTexTanY: Float = 0
            var refTexTanX: Float = 0
            var refTexTanY: Float = 0
            var hasTexTanRef = false

            for item in group {
                unionMask.union(
                    item.localMask,
                    offsetX: item.bounds.x - unionRect.x,
                    offsetY: item.bounds.y - unionRect.y
                )
                area += item.area
                brightVotes += item.brightVotes
                darkVotes += item.darkVotes
                hairVotes += item.hairVotes
                smudgeVotes += item.smudgeVotes
                sumZ += item.sumZ
                maxZ = max(maxZ, item.maxZ)
                sumEdge += item.sumEdge
                sumEdgeBand16 += item.sumEdgeBand16
                var etx = item.sumEdgeTanX
                var ety = item.sumEdgeTanY
                let eMag = hypot(etx, ety)
                if eMag > 1e-4 {
                    if !hasEdgeTanRef {
                        refEdgeTanX = etx / eMag
                        refEdgeTanY = ety / eMag
                        hasEdgeTanRef = true
                    } else if etx * refEdgeTanX + ety * refEdgeTanY < 0 {
                        etx = -etx
                        ety = -ety
                    }
                    sumEdgeTanX += etx
                    sumEdgeTanY += ety
                }
                sumText += item.sumText
                sumTexture += item.sumTexture
                sumSpecular += item.sumSpecular
                sumCrossTex += item.sumCrossTexture
                sumRawContrast += item.sumRawContrast
                sumChromaContrast += item.sumChromaContrast
                sumBilateralSym += item.sumBilateralSym
                sumBgNoise += item.sumBgNoise
                var ttx = item.sumTexTanX
                var tty = item.sumTexTanY
                let tMag = hypot(ttx, tty)
                if tMag > 1e-4 {
                    if !hasTexTanRef {
                        refTexTanX = ttx / tMag
                        refTexTanY = tty / tMag
                        hasTexTanRef = true
                    } else if ttx * refTexTanX + tty * refTexTanY < 0 {
                        ttx = -ttx
                        tty = -tty
                    }
                    sumTexTanX += ttx
                    sumTexTanY += tty
                }
            }

            result.append(TileCandidate(
                bounds: unionRect,
                localMask: unionMask,
                area: area,
                brightVotes: brightVotes,
                darkVotes: darkVotes,
                hairVotes: hairVotes,
                smudgeVotes: smudgeVotes,
                sumZ: sumZ,
                maxZ: maxZ,
                sumEdge: sumEdge,
                sumEdgeBand16: sumEdgeBand16,
                sumEdgeTanX: sumEdgeTanX,
                sumEdgeTanY: sumEdgeTanY,
                sumText: sumText,
                sumTexture: sumTexture,
                sumSpecular: sumSpecular,
                sumCrossTexture: sumCrossTex,
                sumRawContrast: sumRawContrast,
                sumChromaContrast: sumChromaContrast,
                sumBilateralSym: sumBilateralSym,
                sumBgNoise: sumBgNoise,
                sumTexTanX: sumTexTanX,
                sumTexTanY: sumTexTanY,
                touchesInternalSeam: false
            ))
        }

        return result
    }

    private static func masksAre8Adjacent(_ a: TileCandidate, _ b: TileCandidate) -> Bool {
        let overlap = a.bounds.expanded(by: 1, clampedToWidth: Int.max, height: Int.max).intersection(b.bounds)
        guard !overlap.isEmpty else { return false }

        for gy in overlap.y..<overlap.maxY {
            let by = gy - b.bounds.y
            for gx in overlap.x..<overlap.maxX {
                let bx = gx - b.bounds.x
                guard b.localMask[bx, by] else { continue }
                for dy in -1...1 {
                    let ay = (gy + dy) - a.bounds.y
                    guard ay >= 0, ay < a.bounds.height else { continue }
                    for dx in -1...1 {
                        let ax = (gx + dx) - a.bounds.x
                        if ax >= 0, ax < a.bounds.width, a.localMask[ax, ay] {
                            return true
                        }
                    }
                }
            }
        }
        return false
    }

    // MARK: - Geometry, Classification & Calibrated Confidence

    private struct EvaluatedProposal: Sendable {
        let clampedBounds: PixelRect
        let area: Int
        let aspectRatio: Float
        let meanZ: Float
        let meanRawContrast: Float
        let meanChromaContrast: Float
        let meanTexture: Float
        let texAlignDot: Float
        let defectType: DefectType
        let stage1Confidence: Float
        let passesClassicalGuards: Bool
        let features: [Float]
        let recommendedAlgorithm: RestorationAlgorithm
    }

    private static func evaluateTileCandidate(
        _ item: TileCandidate,
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> EvaluatedProposal {
        let geom = measureShapeGeometry(mask: item.localMask, area: item.area)
        let fArea = Float(max(1, item.area))

        let hairFrac = Float(item.hairVotes) / fArea
        let smudgeFrac = Float(item.smudgeVotes) / fArea
        let meanZ = item.sumZ / fArea
        let meanEdge = item.sumEdge / fArea
        let meanEdgeBand16 = item.sumEdgeBand16 / fArea
        let meanText = item.sumText / fArea
        let meanTexture = item.sumTexture / fArea
        let meanSpecular = item.sumSpecular / fArea
        let crossTexFrac = item.sumCrossTexture / fArea
        let meanRawContrast = item.sumRawContrast / fArea
        let meanChromaContrast = item.sumChromaContrast / fArea
        let meanBilateralSym = item.sumBilateralSym / fArea
        let meanBgNoise = item.sumBgNoise / fArea

        let texLen = hypot(item.sumTexTanX, item.sumTexTanY)
        let texAlignDot: Float
        if texLen > 1e-4 {
            let ttx = item.sumTexTanX / texLen
            let tty = item.sumTexTanY / texLen
            texAlignDot = abs(geom.majorAxisX * ttx + geom.majorAxisY * tty)
        } else {
            texAlignDot = 0.0
        }

        var passesClassical = true

        if settings.preservePeriodicRidges && meanTexture >= 0.28 {
            if texLen > 1e-4 && geom.aspectRatio >= 2.0 && texAlignDot >= 0.927
                && (hairFrac < 0.50 || item.area < 30 || meanRawContrast < 0.12) {
                passesClassical = false
            }
            if item.hairVotes == 0 && meanRawContrast < 0.048 && crossTexFrac < 0.15 && meanChromaContrast < 0.055 {
                passesClassical = false
            }
            if meanTexture >= 0.35 && item.hairVotes == 0 && item.area <= 24 && meanRawContrast < 0.10 && meanChromaContrast < 0.055 {
                passesClassical = false
            }
        }

        let maxSpan = max(item.bounds.width, item.bounds.height)
        let defectType: DefectType
        if hairFrac >= 0.28 || (geom.aspectRatio >= 3.2 && geom.skeletonLength >= 12.0 && geom.meanWidth <= 7.5) {
            defectType = .hairOrLint
        } else if (smudgeFrac >= 0.55 && item.area >= 120) || (smudgeFrac >= 0.42 && item.area >= 250) {
            if item.area > 4500 || meanRawContrast > 0.24 || (meanEdge >= 0.12 && geom.aspectRatio >= 2.5) {
                passesClassical = false
            }
            defectType = .smudge
        } else if item.brightVotes >= item.darkVotes {
            defectType = .brightDust
        } else {
            defectType = .darkDust
        }

        if defectType == .hairOrLint && maxSpan < 10 {
            if item.area < 14 && (meanText >= 0.08 || meanEdgeBand16 >= 0.30 || meanTexture >= 0.25) {
                passesClassical = false
            }
            if item.area < 28 && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 {
                passesClassical = false
            }
        }

        if settings.edgeProtectionStrength >= 0.25 && meanEdgeBand16 >= 0.72 {
            let edgeLen = hypot(item.sumEdgeTanX, item.sumEdgeTanY)
            if edgeLen > 1e-4 {
                let etx = item.sumEdgeTanX / edgeLen
                let ety = item.sumEdgeTanY / edgeLen
                let edgeAlignDot = abs(geom.majorAxisX * etx + geom.majorAxisY * ety)
                if defectType != .hairOrLint || item.hairVotes == 0 {
                    if geom.aspectRatio >= 2.6 && edgeAlignDot >= 0.94 {
                        passesClassical = false
                    }
                } else if meanEdgeBand16 >= 0.92 && geom.aspectRatio >= 2.5 && edgeAlignDot >= 0.97 && meanZ < 6.5 {
                    passesClassical = false
                }
            }
            if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.75 && meanTexture >= 0.65 && item.hairVotes == 0 && meanRawContrast < 0.25 {
                passesClassical = false
            }
            if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 && hairFrac < 0.35 && meanRawContrast < 0.22 {
                passesClassical = false
            }
        }

        // Classical alignment guards for hairs on periodic ridges or bevel edges (for pure-Swift fallback)
        if defectType == .hairOrLint {
            if settings.preservePeriodicRidges && meanTexture >= 0.35 && texAlignDot >= 0.966 {
                passesClassical = false
            }
            if settings.edgeProtectionStrength >= 0.25 && meanEdgeBand16 >= 0.15 {
                let edgeLen = hypot(item.sumEdgeTanX, item.sumEdgeTanY)
                if edgeLen > 1e-4 {
                    let etx = item.sumEdgeTanX / edgeLen
                    let ety = item.sumEdgeTanY / edgeLen
                    let edgeAlignDot = abs(geom.majorAxisX * etx + geom.majorAxisY * ety)
                    if edgeAlignDot >= 0.848 {
                        passesClassical = false
                    }
                }
            }
        } else if meanRawContrast < 0.014 && meanChromaContrast < 0.042 {
            passesClassical = false
        }

        let effectiveZ = 0.72 * meanZ + 0.28 * min(item.maxZ, meanZ * 1.65)
        let zDiff = effectiveZ - settings.minContrastSigma * 0.68
        let snrScore = 1.0 / (1.0 + exp(-0.78 * zDiff))
        let contrastBase: Float = 0.012
        let contrastDenom: Float = defectType == .smudge ? 0.045 : 0.078
        let effectiveContrast = max(meanRawContrast, meanChromaContrast * 0.75)
        let contrastT = min(max((effectiveContrast - contrastBase) / contrastDenom, 0.0), 1.0)
        let contrastSupport = contrastT * contrastT * (3.0 - 2.0 * contrastT)
        let areaSupport: Float = item.area <= 3 ? 0.84 : (item.area <= 6 ? 0.94 : 1.0)
        let hairBonus: Float = (defectType == .hairOrLint && geom.skeletonLength >= 18.0) ? 0.08 : 0.0
        let smudgeBonus: Float = (defectType == .smudge && item.area >= 300) ? 0.07 : 0.0

        let verifiedCrossEdgeHair = defectType == .hairOrLint
            && hairFrac >= 0.55
            && meanEdge < 0.15
            && meanEdgeBand16 < 0.65
            && maxSpan < 250
            && item.area < 1400
        if !verifiedCrossEdgeHair
            && ((maxSpan >= 250 && (item.area >= 1400 || geom.aspectRatio >= 3.8))
                || (maxSpan >= 190 && meanEdgeBand16 >= 0.30 && (item.area >= 1200 || geom.aspectRatio >= 3.8))) {
            passesClassical = false
        }

        let exemptStrongCompactDust = defectType != .hairOrLint
            && meanRawContrast >= 0.24
            && geom.aspectRatio < 2.2
            && meanEdge < 0.55
        let applyEdgeCliff = (defectType != .hairOrLint || maxSpan >= 220)
            && !exemptStrongCompactDust
            && (meanEdge * settings.edgeProtectionStrength >= 0.24 && item.area >= 15)
        let edgePenalty = 0.38 * meanEdge * settings.edgeProtectionStrength + (applyEdgeCliff ? 0.55 : 0.0)
        let textPenalty = 0.65 * meanText
        let rawSpecPenalty = (defectType == .darkDust)
            ? 0.0
            : 0.42 * meanSpecular * settings.specularHighlightProtection
        let specPenalty = (defectType == .hairOrLint && meanZ >= 12.0) ? 0.35 * rawSpecPenalty : rawSpecPenalty
        let texPenalty: Float
        if settings.preservePeriodicRidges {
            if defectType == .hairOrLint {
                texPenalty = 0.0
            } else {
                let residualRescue = min(1.0, crossTexFrac * 2.0)
                let strongContrastRescue: Float = meanRawContrast >= 0.06 ? 0.80 : 0.0
                let rescue = max(residualRescue, strongContrastRescue)
                texPenalty = 0.28 * meanTexture * settings.ridgeSuppressionStrength * (1.0 - 0.90 * rescue)
            }
        } else {
            texPenalty = 0.0
        }

        let rawConf = snrScore * (0.74 + 0.26 * contrastSupport) * areaSupport + hairBonus + smudgeBonus - edgePenalty - textPenalty - specPenalty - texPenalty
        let stage1Confidence = min(max(rawConf, 0.0), 0.99)

        let features = ProposalFeatureVector(
            logArea: log1p(Float(item.area)) / 10.0,
            aspectRatio: min(1.0, log1p(max(0.0, geom.aspectRatio - 1.0)) / 3.0),
            circularity: min(max(geom.circularity, 0.0), 1.0),
            skeletonLength: min(1.0, log1p(geom.skeletonLength) / 6.0),
            meanWidth: min(1.0, geom.meanWidth / 32.0),
            zScore: min(max(meanZ / 12.0, 0.0), 1.0),
            rawContrast: min(max(meanRawContrast, 0.0), 1.0),
            chromaContrast: min(max(meanChromaContrast, 0.0), 1.0),
            bilateralSymmetry: min(max(meanBilateralSym, 0.0), 1.0),
            edgeOverlap: min(max(meanEdge, 0.0), 1.0),
            textOverlap: min(max(meanText, 0.0), 1.0),
            textureCoherence: min(max(meanTexture, 0.0), 1.0),
            textureAlignmentCos: min(max(texAlignDot, 0.0), 1.0),
            specularOverlap: min(max(meanSpecular, 0.0), 1.0),
            edgeBandOverlap: min(max(meanEdgeBand16, 0.0), 1.0),
            localNoise: min(max(meanBgNoise / 0.05, 0.0), 1.0)
        ).values

        let recommended: RestorationAlgorithm = recommendedAlgorithm(
            for: defectType,
            area: item.area,
            meanTexture: meanTexture,
            settings: settings
        )

        return EvaluatedProposal(
            clampedBounds: item.bounds.clamped(toWidth: imageWidth, height: imageHeight),
            area: item.area,
            aspectRatio: geom.aspectRatio,
            meanZ: meanZ,
            meanRawContrast: meanRawContrast,
            meanChromaContrast: meanChromaContrast,
            meanTexture: meanTexture,
            texAlignDot: texAlignDot,
            defectType: defectType,
            stage1Confidence: stage1Confidence,
            passesClassicalGuards: passesClassical,
            features: features,
            recommendedAlgorithm: recommended
        )
    }

    private static func recommendedAlgorithm(
        for defectType: DefectType,
        area: Int,
        meanTexture: Float,
        settings: RetouchSettings
    ) -> RestorationAlgorithm {
        if settings.preferredAlgorithm != .adaptive {
            return settings.preferredAlgorithm
        }
        switch defectType {
        case .hairOrLint:
            return .directional
        case .smudge:
            return .patchTexture
        case .brightDust, .darkDust:
            if meanTexture > 0.42 && settings.preservePeriodicRidges {
                return .directional
            } else if area <= 36 {
                return .harmonic
            } else if area <= 600 {
                return .telea
            } else {
                return .patchTexture
            }
        }
    }

    private static func finalizeCandidates(
        _ raw: [TileCandidate],
        buffer: ImageBuffer16,
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> [DefectCandidate] {
        var validItems: [(item: TileCandidate, eval: EvaluatedProposal)] = []
        validItems.reserveCapacity(raw.count)

        for item in raw {
            guard item.area >= settings.minDefectArea && item.area <= settings.maxDefectArea else { continue }
            let eval = evaluateTileCandidate(item, imageWidth: imageWidth, imageHeight: imageHeight, settings: settings)
            validItems.append((item, eval))
        }

        var out: [DefectCandidate] = []
        out.reserveCapacity(validItems.count)

        let useCoreML = settings.useANECascade && DustPatchClassifier.isCoreMLAvailable()

        if useCoreML {
            // Pre-prune obvious sub-floor periodic ridge clutter & deeply shielded junk before ANE patch extraction
            var aneItems: [(item: TileCandidate, eval: EvaluatedProposal)] = []
            aneItems.reserveCapacity(validItems.count)
            for entry in validItems {
                let e = entry.eval
                if settings.preservePeriodicRidges
                    && e.meanTexture >= 0.55
                    && e.texAlignDot >= 0.965
                    && entry.item.hairVotes == 0
                    && e.meanRawContrast < 0.04
                    && e.meanChromaContrast < 0.04
                {
                    continue
                }
                if e.stage1Confidence < 0.03 && e.meanChromaContrast < 0.035 {
                    continue
                }
                aneItems.append(entry)
            }

            final class BatchSlotBox: @unchecked Sendable {
                var items: [ProposalDumpItem?]
                init(count: Int) { self.items = [ProposalDumpItem?](repeating: nil, count: count) }
            }

            // Stream in batches of batchSize (32) so patch memory stays <= ~4 MB
            let batchSize = DustPatchClassifier.batchSize
            let itemsSlice = aneItems
            var start = 0
            while start < aneItems.count {
                let batchStart = start
                let end = min(batchStart + batchSize, aneItems.count)
                let countInBatch = end - batchStart

                let box = BatchSlotBox(count: countInBatch)
                DispatchQueue.concurrentPerform(iterations: countInBatch) { offset in
                    let idx = batchStart + offset
                    let entry = itemsSlice[idx]
                    let patch = DustPatchClassifier.extractDualScalePatch(
                        from: buffer,
                        bounds: entry.eval.clampedBounds,
                        localMask: entry.item.localMask
                    )
                    box.items[offset] = ProposalDumpItem(
                        candidateIndex: idx,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        stage1Type: entry.eval.defectType,
                        features: entry.eval.features,
                        patch8x64x64: patch,
                        stage1Confidence: entry.eval.stage1Confidence,
                        stage1SemanticGuess: DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                    )
                }
                let batchProposals = box.items.compactMap { $0 }

                let preds = DustPatchClassifier.shared.classify(proposals: batchProposals, settings: settings)
                for (offset, pred) in preds.enumerated() {
                    guard pred.isDefect else { continue }
                    let entry = aneItems[start + offset]
                    let finalType = pred.mappedDefectType ?? entry.eval.defectType
                    let minConfFloor: Float = 0.48
                    guard pred.confidence >= minConfFloor else { continue }

                    let tier: ConfidenceTier = pred.confidence >= settings.confidenceAutoThreshold ? .confirmed : .uncertain
                    let rec = recommendedAlgorithm(
                        for: finalType,
                        area: entry.eval.area,
                        meanTexture: entry.eval.meanTexture,
                        settings: settings
                    )
                    out.append(DefectCandidate(
                        type: finalType,
                        confidence: pred.confidence,
                        tier: tier,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        aspectRatio: entry.eval.aspectRatio,
                        meanContrastSigma: entry.eval.meanZ,
                        recommendedAlgorithm: rec,
                        isEnabled: true,
                        localMask: entry.item.localMask,
                        semanticClass: pred.semanticClass,
                        classifierScore: pred.usedCoreML ? pred.confidence : nil,
                        chromaContrast: entry.eval.meanChromaContrast
                    ))
                }
                start = end
            }
        } else {
            for (idx, entry) in validItems.enumerated() {
                guard entry.eval.passesClassicalGuards else { continue }
                let finalConf: Float
                let semClass: SemanticCandidateClass
                if settings.useANECascade {
                    let proposal = ProposalDumpItem(
                        candidateIndex: idx,
                        bounds: entry.eval.clampedBounds,
                        area: entry.eval.area,
                        stage1Type: entry.eval.defectType,
                        features: entry.eval.features,
                        patch8x64x64: [],
                        stage1Confidence: entry.eval.stage1Confidence,
                        stage1SemanticGuess: DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                    )
                    let pred = DustPatchClassifier.fallbackClassify(proposal: proposal, settings: settings)
                    guard pred.isDefect else { continue }
                    finalConf = pred.confidence
                    semClass = pred.semanticClass
                } else {
                    let chromaBoost: Float = entry.eval.meanChromaContrast >= 0.045
                        ? min(0.18, (entry.eval.meanChromaContrast - 0.03) * 1.4)
                        : 0.0
                    finalConf = min(max(entry.eval.stage1Confidence + chromaBoost, 0.0), 0.99)
                    let minConfFloor: Float = entry.eval.area <= 8 ? 0.66 : 0.52
                    guard finalConf >= minConfFloor else { continue }
                    semClass = DustPatchClassifier.semanticClass(from: entry.eval.defectType)
                }

                let tier: ConfidenceTier = finalConf >= settings.confidenceAutoThreshold ? .confirmed : .uncertain
                out.append(DefectCandidate(
                    type: entry.eval.defectType,
                    confidence: finalConf,
                    tier: tier,
                    bounds: entry.eval.clampedBounds,
                    area: entry.eval.area,
                    aspectRatio: entry.eval.aspectRatio,
                    meanContrastSigma: entry.eval.meanZ,
                    recommendedAlgorithm: entry.eval.recommendedAlgorithm,
                    isEnabled: true,
                    localMask: entry.item.localMask,
                    semanticClass: semClass,
                    classifierScore: nil,
                    chromaContrast: entry.eval.meanChromaContrast
                ))
            }
        }

        // Deterministic sort: highest confidence first, then top-left spatial order
        out.sort { lhs, rhs in
            if abs(lhs.confidence - rhs.confidence) > 1e-4 {
                return lhs.confidence > rhs.confidence
            }
            if lhs.bounds.y != rhs.bounds.y { return lhs.bounds.y < rhs.bounds.y }
            return lhs.bounds.x < rhs.bounds.x
        }
        return out
    }

    private struct ShapeGeometry {
        let circularity: Float
        let aspectRatio: Float
        let skeletonLength: Float
        let meanWidth: Float
        let majorAxisX: Float
        let majorAxisY: Float
    }

    private static func measureShapeGeometry(mask: BitMask, area: Int) -> ShapeGeometry {
        let w = mask.width
        let h = mask.height
        guard w > 0, h > 0, area > 0 else {
            return ShapeGeometry(circularity: 1, aspectRatio: 1, skeletonLength: 1, meanWidth: 1, majorAxisX: 1, majorAxisY: 0)
        }

        var sumX = 0.0
        var sumY = 0.0
        var perimeter = 0

        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                sumX += Double(x)
                sumY += Double(y)
                let isBoundary = (x == 0 || !mask[x - 1, y])
                    || (x == w - 1 || !mask[x + 1, y])
                    || (y == 0 || !mask[x, y - 1])
                    || (y == h - 1 || !mask[x, y + 1])
                if isBoundary {
                    perimeter += 1
                }
            }
        }

        let invA = 1.0 / Double(area)
        let mx = sumX * invA
        let my = sumY * invA

        var cxx = 0.0
        var cxy = 0.0
        var cyy = 0.0
        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                let dx = Double(x) - mx
                let dy = Double(y) - my
                cxx += dx * dx
                cxy += dx * dy
                cyy += dy * dy
            }
        }
        cxx *= invA
        cxy *= invA
        cyy *= invA

        let trace = cxx + cyy
        let diff = cxx - cyy
        let disc = sqrt(diff * diff + 4.0 * cxy * cxy)
        let eigMax = max(0.08, 0.5 * (trace + disc))
        let eigMin = max(0.08, 0.5 * (trace - disc))
        let aspectRatio = Float(sqrt(eigMax / eigMin))

        let evx = cxy
        let evy = eigMax - cxx
        let ev2x = eigMax - cyy
        let ev2y = cxy
        let n1 = hypot(evx, evy)
        let n2 = hypot(ev2x, ev2y)
        let majorX: Float
        let majorY: Float
        if n1 >= n2 && n1 > 1e-6 {
            majorX = Float(evx / n1)
            majorY = Float(evy / n1)
        } else if n2 > 1e-6 {
            majorX = Float(ev2x / n2)
            majorY = Float(ev2y / n2)
        } else {
            majorX = 1.0
            majorY = 0.0
        }

        let pSq = Float(max(1, perimeter * perimeter))
        let circularity = min(1.0, 4.0 * Float.pi * Float(area) / pSq)

        // Estimate skeleton length via fast bounding/PCA or Zhang-Suen thinning on moderate ROIs
        let skelLen: Float
        if w * h <= 120_000 && area >= 12 {
            skelLen = Float(zhangSuenSkeletonLength(mask: mask))
        } else {
            skelLen = max(Float(4.0 * sqrt(eigMax)), Float(max(w, h)))
        }
        let meanWidth = Float(area) / max(skelLen, 1.0)

        return ShapeGeometry(
            circularity: circularity,
            aspectRatio: aspectRatio,
            skeletonLength: skelLen,
            meanWidth: meanWidth,
            majorAxisX: majorX,
            majorAxisY: majorY
        )
    }

    private static func zhangSuenSkeletonLength(mask: BitMask) -> Int {
        let w = mask.width
        let h = mask.height
        let pw = w + 2
        let ph = h + 2
        var grid = [UInt8](repeating: 0, count: pw * ph)
        for y in 0..<h {
            for x in 0..<w where mask[x, y] {
                grid[(y + 1) * pw + (x + 1)] = 1
            }
        }

        var toRemove: [Int] = []
        var changed = true
        var maxIter = 24
        while changed && maxIter > 0 {
            changed = false
            maxIter -= 1

            for step in 0..<2 {
                toRemove.removeAll(keepingCapacity: true)
                for y in 1...h {
                    let r = y * pw
                    for x in 1...w where grid[r + x] == 1 {
                        let p2 = grid[(y - 1) * pw + x]
                        let p3 = grid[(y - 1) * pw + x + 1]
                        let p4 = grid[r + x + 1]
                        let p5 = grid[(y + 1) * pw + x + 1]
                        let p6 = grid[(y + 1) * pw + x]
                        let p7 = grid[(y + 1) * pw + x - 1]
                        let p8 = grid[r + x - 1]
                        let p9 = grid[(y - 1) * pw + x - 1]

                        let b = Int(p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9)
                        guard b >= 2 && b <= 6 else { continue }

                        var a = 0
                        if p2 == 0 && p3 == 1 { a += 1 }
                        if p3 == 0 && p4 == 1 { a += 1 }
                        if p4 == 0 && p5 == 1 { a += 1 }
                        if p5 == 0 && p6 == 1 { a += 1 }
                        if p6 == 0 && p7 == 1 { a += 1 }
                        if p7 == 0 && p8 == 1 { a += 1 }
                        if p8 == 0 && p9 == 1 { a += 1 }
                        if p9 == 0 && p2 == 1 { a += 1 }
                        guard a == 1 else { continue }

                        if step == 0 {
                            if (p2 & p4 & p6) == 0 && (p4 & p6 & p8) == 0 {
                                toRemove.append(r + x)
                            }
                        } else {
                            if (p2 & p4 & p8) == 0 && (p2 & p6 & p8) == 0 {
                                toRemove.append(r + x)
                            }
                        }
                    }
                }
                if !toRemove.isEmpty {
                    changed = true
                    for idx in toRemove {
                        grid[idx] = 0
                    }
                }
            }
        }

        var count = 0
        for v in grid where v == 1 { count += 1 }
        return max(1, count)
    }

    private static func refineCandidatesWithHaloRefiner(
        _ candidates: [DefectCandidate],
        buffer: ImageBuffer16,
        tileMaps: ProtectionMapSet?,
        settings: RetouchSettings
    ) throws -> [DefectCandidate] {
        guard settings.haloRefinementStrength > 0.01, !candidates.isEmpty else {
            return candidates
        }

        let w = buffer.width
        let h = buffer.height
        var allMask = BitMask(width: w, height: h)
        for c in candidates where c.isEnabled {
            allMask.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
        }

        let hasFullMaps = tileMaps != nil && tileMaps!.width == w && tileMaps!.height == h
        let pad = max(14, min(24, settings.roiPadding))

        var refined: [DefectCandidate] = []
        refined.reserveCapacity(candidates.count)

        for var candidate in candidates {
            try Task.checkCancellation()
            let roiRect = candidate.bounds.expanded(by: pad, clampedToWidth: w, height: h)
            guard !roiRect.isEmpty else {
                refined.append(candidate)
                continue
            }

            let roi = buffer.extractFloat32ROI(rect: roiRect)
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

            var otherMask = [Bool](repeating: false, count: roiRect.area)
            for ry in 0..<roiRect.height {
                let gy = roiRect.y + ry
                let row = ry * roiRect.width
                for rx in 0..<roiRect.width {
                    let idx = row + rx
                    if !targetMask[idx] && allMask[roiRect.x + rx, gy] {
                        otherMask[idx] = true
                    }
                }
            }

            var localEdge: [Float]? = nil
            var localText: [Float]? = nil
            if hasFullMaps, let maps = tileMaps {
                var eSlice = [Float](repeating: 0, count: roiRect.area)
                var tSlice = [Float](repeating: 0, count: roiRect.area)
                for ry in 0..<roiRect.height {
                    let srcRow = (roiRect.y + ry) * w + roiRect.x
                    let dstRow = ry * roiRect.width
                    for rx in 0..<roiRect.width {
                        eSlice[dstRow + rx] = maps.edgeShield[srcRow + rx]
                        tSlice[dstRow + rx] = maps.textShield[srcRow + rx]
                    }
                }
                localEdge = eSlice
                localText = tSlice
            }

            let res = HaloRefiner.refineCandidateMask(
                roi: roi,
                targetMask: targetMask,
                otherDefectsMask: otherMask,
                edgeShield: localEdge,
                textShield: localText,
                haloRefinementStrength: settings.haloRefinementStrength,
                featherRadius: 0.0,
                settings: settings
            )

            if res.addedHaloPixelCount > 0, let tight = res.coreMask.boundingRect() {
                var cropped = BitMask(width: tight.width, height: tight.height)
                for y in 0..<tight.height {
                    for x in 0..<tight.width where res.coreMask[tight.x + x, tight.y + y] {
                        cropped.set(x, y, true)
                    }
                }
                let newBounds = PixelRect(
                    x: roiRect.x + tight.x,
                    y: roiRect.y + tight.y,
                    width: tight.width,
                    height: tight.height
                )
                candidate.bounds = newBounds
                candidate.localMask = cropped
                candidate.area = cropped.setPixelCount
            }

            refined.append(candidate)
        }

        return refined
    }

    private static func buildResult(
        width: Int,
        height: Int,
        candidates: [DefectCandidate],
        protectionMaps: ProtectionMapSet?
    ) -> DetectionResult {
        var confirmed = BitMask(width: width, height: height)
        var uncertain = BitMask(width: width, height: height)

        for c in candidates where c.isEnabled {
            switch c.tier {
            case .confirmed:
                confirmed.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
            case .uncertain:
                uncertain.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
            }
        }

        return DetectionResult(
            width: width,
            height: height,
            candidates: candidates,
            confirmedMask: confirmed,
            uncertainMask: uncertain,
            protectionMaps: protectionMaps
        )
    }
}
