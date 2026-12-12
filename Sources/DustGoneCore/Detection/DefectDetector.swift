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

        let totalPixels = width * height
        if totalPixels <= singleTileMaxPixels {
            let fullRect = PixelRect(x: 0, y: 0, width: width, height: height)
            let tileOut = try detectInTile(
                buffer: buffer,
                tileRect: fullRect,
                coreRect: fullRect,
                profile: profile,
                settings: effectiveSettings,
                retainProtectionMaps: includeProtectionMaps
            )
            let finalized = finalizeCandidates(
                tileOut.candidates,
                imageWidth: width,
                imageHeight: height,
                settings: effectiveSettings
            )
            return buildResult(
                width: width,
                height: height,
                candidates: finalized,
                protectionMaps: tileOut.protectionMaps
            )
        }

        // Tiled processing for 12-60 MP frames to keep peak memory strictly bounded
        var rawTileCandidates: [TileCandidate] = []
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
                    retainProtectionMaps: false
                )
                rawTileCandidates.append(contentsOf: tileOut.candidates)
                x += tileCoreSize
            }
            y += tileCoreSize
        }

        try Task.checkCancellation()
        let merged = mergeSeamTouchingCandidates(
            rawTileCandidates,
            imageWidth: width,
            imageHeight: height,
            settings: effectiveSettings
        )
        let finalized = finalizeCandidates(
            merged,
            imageWidth: width,
            imageHeight: height,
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
        retainProtectionMaps: Bool
    ) throws -> TileDetectionOutput {
        try Task.checkCancellation()

        let w = tileRect.width
        let h = tileRect.height
        let count = w * h

        let (luma, chroma) = MorphologyEngine.extractLuminanceAndChroma(from: buffer, rect: tileRect)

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
        let hair = HairDetector.detect(
            luma: analysisLuma,
            width: w,
            height: h,
            scales: [1.0, 2.0, 3.2],
            sensitivity: settings.hairSensitivity,
            localNoiseSigma: bgNoise
        )

        try Task.checkCancellation()

        // Multi-scale White & Black Top-Hat on destriped luma for bright/dark dust
        let wth4 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
        let wth10 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 10, usePyramidForLargeRadii: false)
        let wth18 = MorphologyEngine.whiteTopHat(analysisLuma, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

        let bth4 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 4, usePyramidForLargeRadii: false)
        let bth10 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 10, usePyramidForLargeRadii: false)
        let bth18 = MorphologyEngine.blackTopHat(analysisLuma, width: w, height: h, radius: 18, usePyramidForLargeRadii: false)

        var wthMax = [Float](repeating: 0, count: count)
        var bthMax = [Float](repeating: 0, count: count)
        for i in 0..<count {
            wthMax[i] = max(wth4[i], max(wth10[i], wth18[i]))
            bthMax[i] = max(bth4[i], max(bth10[i], bth18[i]))
        }

        let zWhite = robustZWithNoiseCap(wthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h, windowRadius: 48, sigmaFloor: 0.0038)
        let zBlack = robustZWithNoiseCap(bthMax, hfNoise: bgNoise, edgeShield: nil, width: w, height: h, windowRadius: 48, sigmaFloor: 0.0038)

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
        let zDustThresh = max(2.2, settings.minContrastSigma * (1.25 - 0.45 * sens))
        let zSmudgeThresh = max(2.3, settings.minContrastSigma * (1.05 - 0.45 * settings.smudgeSensitivity))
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
                if edgePen >= 0.65 {
                    continue
                }

                let texSuppression = settings.preservePeriodicRidges
                    ? texStrength * settings.ridgeSuppressionStrength
                    : 0.0
                let minDustAmp: Float = 0.014 + 0.016 * texSuppression

                var role: UInt8 = 0
                var zBest: Float = 0
                var cBest: Float = 0

                // Bright dust (verified against 4-axis ramp-invariant baseline to reject opposite-polarity halos).
                // Smooth optical highlights are blocked by specularShield; only crisp high-freq bright dust
                // particles (wth4 >= 0.065) can bypass specular halo shielding.
                let specBlockedBright = (specPen >= 0.30 || (maps.specularShield[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                    && wth4[tIdx] < 0.065
                if edgePen < 0.42
                    && textPen < 0.42
                    && zWhite[tIdx] >= zDustThresh
                    && wthMax[tIdx] >= minDustAmp
                    && !specBlockedBright
                    && passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: true,
                        scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                        minContrast: minDustAmp * 0.55
                    )
                {
                    role |= 1
                    zBest = max(zBest, zWhite[tIdx])
                    cBest = max(cBest, wthMax[tIdx])
                }

                // Dark dust (never suppressed by specular highlight shield)
                if edgePen < 0.42
                    && textPen < 0.42
                    && zBlack[tIdx] >= zDustThresh
                    && bthMax[tIdx] >= minDustAmp
                    && passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: false,
                        scales: [5.0, 11.0, 19.0, 28.0, 38.0],
                        minContrast: minDustAmp * 0.55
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

                // Curvilinear hair/lint (bilateral symmetry already rejects step edges; block edge/bevel shoulders and dense text cores)
                let isBrightHair = hair.brightHairMask[tx, ty]
                let isDarkHair = hair.darkHairMask[tx, ty]
                if (isBrightHair || isDarkHair) && edgePen < 0.24 && maps.edgeShield[tIdx] < 0.30 && textPen < 0.65 {
                    let alignedWithTex = settings.preservePeriodicRidges
                        && maps.isAlignedWithTexture(
                            tx: hair.orientationX[tIdx],
                            ty: hair.orientationY[tIdx],
                            at: tIdx,
                            toleranceDegrees: 15.0,
                            minTextureShield: 0.35
                        )
                    let alignedWithBevel = settings.edgeProtectionStrength >= 0.25
                        && maps.isAlignedWithEdge(
                            tx: hair.orientationX[tIdx],
                            ty: hair.orientationY[tIdx],
                            at: tIdx,
                            toleranceDegrees: 32.0,
                            minEdgeBand: 0.15
                        )
                    let hairSpecBlocked = isBrightHair && !isDarkHair && specPen >= 0.45
                    if !alignedWithTex && !alignedWithBevel && !hairSpecBlocked {
                        role |= 4
                        role |= (isBrightHair ? 1 : 2)
                        let hairZ = max(hair.ridgeStrength[tIdx], isBrightHair ? zWhite[tIdx] : zBlack[tIdx])
                        zBest = max(zBest, hairZ)
                        cBest = max(cBest, max(wthMax[tIdx], bthMax[tIdx]))
                    }
                }

                // Semi-transparent smudge (never bridge across multi-stroke text/barcode blocks or specular/shadow cavities)
                let smudgeMinAmp = 0.013 + 0.010 * texSuppression
                if hasSmudge
                    && edgePen < 0.42
                    && maps.edgeBand16[tIdx] < 0.35
                    && zSmudge[tIdx] >= zSmudgeThresh
                    && smudgeResp[tIdx] >= smudgeMinAmp
                    && smudgeResp[tIdx] <= 0.25
                    && specPen < 0.22
                    && maps.specularShield[tIdx] < 0.22
                    && textPen < 0.35
                    && smudgeTextZone[tIdx] < 0.35
                {
                    let smudgeBright = smudgeBrightMap[tIdx]
                    if passesSymmetricBaselineCheck(
                        luma: analysisLuma, width: w, height: h,
                        x: tx, y: ty, isBright: smudgeBright,
                        scales: [22.0, 34.0, 48.0],
                        minContrast: smudgeMinAmp * 0.55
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
            guard entry.dist < 18 else { continue }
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
                    guard edgePen < 0.36 && textPen < 0.42 else { continue }
                    let texStrength = maps.textureShield[tIdx]
                    let texSupp = settings.preservePeriodicRidges ? texStrength * settings.ridgeSuppressionStrength : 0.0
                    let minAmp: Float = 0.014 + 0.016 * texSupp
                    let specPen = maps.specularShield[tIdx] * settings.specularHighlightProtection
                    let specBlocked = (specPen >= 0.30 || (maps.specularShield[tIdx] >= 0.55 && settings.specularHighlightProtection >= 0.30))
                        && wth4[tIdx] < 0.065

                    if wantBright && !specBlocked && zWhite[tIdx] >= zDustThresh && wthMax[tIdx] >= minAmp {
                        fgMask.set(nx, ny, true)
                        pixelRole[nCore] = 1
                        pixelZ[nCore] = zWhite[tIdx]
                        pixelContrast[nCore] = wthMax[tIdx]
                        dustQueue.append((nCore, entry.dist + 1))
                    } else if wantDark && zBlack[tIdx] >= zDustThresh && bthMax[tIdx] >= minAmp {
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
                guard textPen < 0.42 && edgePen < 0.42 else { continue }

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
                sumTexTanX: sumTexTanX,
                sumTexTanY: sumTexTanY,
                touchesInternalSeam: touchesSeam
            ))
        }

        return TileDetectionOutput(
            candidates: candidates,
            protectionMaps: retainProtectionMaps ? maps : nil
        )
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
        minContrast: Float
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

            // Sort 4 floats in-place using a minimal sorting network to read 2nd smallest
            if c0 > c1 { swap(&c0, &c1) }
            if c2 > c3 { swap(&c2, &c3) }
            if c0 > c2 { swap(&c0, &c2) }
            if c1 > c3 { swap(&c1, &c3) }
            if c1 > c2 { swap(&c1, &c2) }

            if c1 >= minContrast {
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
        sigmaFloor: Float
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
                                let baseNoiseFloor: Float = (windowRadius <= 48 && hf[i] < 0.0012 && m[i] < 0.010) ? 0.006 : 0.014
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

    private static func finalizeCandidates(
        _ raw: [TileCandidate],
        imageWidth: Int,
        imageHeight: Int,
        settings: RetouchSettings
    ) -> [DefectCandidate] {
        var out: [DefectCandidate] = []
        out.reserveCapacity(raw.count)

        for item in raw {
            guard item.area >= settings.minDefectArea && item.area <= settings.maxDefectArea else { continue }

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

            // Reject elongated FDM ridge chips & brushed-metal striations aligned with periodic texture tangent
            if settings.preservePeriodicRidges && meanTexture >= 0.28 {
                let texLen = hypot(item.sumTexTanX, item.sumTexTanY)
                if texLen > 1e-4 {
                    let ttx = item.sumTexTanX / texLen
                    let tty = item.sumTexTanY / texLen
                    let alignDot = abs(geom.majorAxisX * ttx + geom.majorAxisY * tty)
                    if geom.aspectRatio >= 2.0 && alignDot >= 0.927 && (hairFrac < 0.50 || item.area < 30 || meanRawContrast < 0.12) { // +-22 deg
                        continue
                    }
                }
                if item.hairVotes == 0 && meanRawContrast < 0.048 && crossTexFrac < 0.15 {
                    continue
                }
                if meanTexture >= 0.35 && item.hairVotes == 0 && item.area <= 24 && meanRawContrast < 0.10 {
                    continue
                }
            }

            // Classify defect type from shape, skeleton length/width, and cue votes
            let maxSpan = max(item.bounds.width, item.bounds.height)
            let defectType: DefectType
            if hairFrac >= 0.28 || (geom.aspectRatio >= 3.2 && geom.skeletonLength >= 12.0 && geom.meanWidth <= 7.5) {
                defectType = .hairOrLint
            } else if (smudgeFrac >= 0.55 && item.area >= 120) || (smudgeFrac >= 0.42 && item.area >= 250) {
                // Reject structural recessed shadow cavities / broad lighting patches or elongated bevel ramps
                if item.area > 4500 || meanRawContrast > 0.24 || (meanEdge >= 0.12 && geom.aspectRatio >= 2.5) {
                    continue
                }
                defectType = .smudge
            } else if item.brightVotes >= item.darkVotes {
                defectType = .brightDust
            } else {
                defectType = .darkDust
            }

            // Reject tiny isolated hair-detector chips from text/barcode/ridge/bevel tips
            if defectType == .hairOrLint && maxSpan < 10 {
                if item.area < 14 && (meanText >= 0.08 || meanEdgeBand16 >= 0.30 || meanTexture >= 0.25) {
                    continue
                }
                if item.area < 28 && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 {
                    continue
                }
            }

            // Reject product bevel rims & edge-parallel crease strips inside the 22px edge band
            if settings.edgeProtectionStrength >= 0.25 && meanEdgeBand16 >= 0.72 {
                let edgeLen = hypot(item.sumEdgeTanX, item.sumEdgeTanY)
                if edgeLen > 1e-4 {
                    let etx = item.sumEdgeTanX / edgeLen
                    let ety = item.sumEdgeTanY / edgeLen
                    let edgeAlignDot = abs(geom.majorAxisX * etx + geom.majorAxisY * ety)
                    if defectType != .hairOrLint || item.hairVotes == 0 {
                        if geom.aspectRatio >= 2.6 && edgeAlignDot >= 0.94 {
                            continue
                        }
                    } else if meanEdgeBand16 >= 0.92 && geom.aspectRatio >= 2.5 && edgeAlignDot >= 0.97 && meanZ < 6.5 {
                        continue
                    }
                }
                if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.75 && meanTexture >= 0.65 && item.hairVotes == 0 && meanRawContrast < 0.25 {
                    continue
                }
                if settings.preservePeriodicRidges && meanEdgeBand16 >= 0.85 && meanTexture >= 0.75 && hairFrac < 0.35 && meanRawContrast < 0.22 {
                    continue
                }
            }

            // Calibrated confidence in [0, 1] combining local SNR (with core-peak blend so rim recovery
            // does not dilute small specks) and physical contrast prominence.
            let effectiveZ = 0.72 * meanZ + 0.28 * min(item.maxZ, meanZ * 1.65)
            let zDiff = effectiveZ - settings.minContrastSigma * 0.68
            let snrScore = 1.0 / (1.0 + exp(-0.78 * zDiff))
            let contrastBase: Float = 0.012
            let contrastDenom: Float = defectType == .smudge ? 0.045 : 0.078
            let contrastT = min(max((meanRawContrast - contrastBase) / contrastDenom, 0.0), 1.0)
            let contrastSupport = contrastT * contrastT * (3.0 - 2.0 * contrastT)
            let areaSupport: Float = item.area <= 3 ? 0.84 : (item.area <= 6 ? 0.94 : 1.0)
            let hairBonus: Float = (defectType == .hairOrLint && geom.skeletonLength >= 18.0) ? 0.08 : 0.0
            let smudgeBonus: Float = (defectType == .smudge && item.area >= 300) ? 0.07 : 0.0

            // Reject long structural perimeter/bevel/shadow frames (preserve strong cross-edge hairs up to 240px)
            let verifiedCrossEdgeHair = defectType == .hairOrLint
                && hairFrac >= 0.55
                && meanEdge < 0.15
                && meanEdgeBand16 < 0.65
                && maxSpan < 250
                && item.area < 1400
            if !verifiedCrossEdgeHair
                && ((maxSpan >= 250 && (item.area >= 1400 || geom.aspectRatio >= 3.8))
                    || (maxSpan >= 190 && meanEdgeBand16 >= 0.30 && (item.area >= 1200 || geom.aspectRatio >= 3.8))) {
                continue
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
                    texPenalty = 0.0 // already orientation-gated at pixel level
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
            let confidence = min(max(rawConf, 0.0), 0.99)

            // Suppress low-confidence background noise / shield clutter
            let minConfFloor: Float = item.area <= 8 ? 0.66 : 0.52
            guard confidence >= minConfFloor else { continue }

            let tier: ConfidenceTier = confidence >= settings.confidenceAutoThreshold ? .confirmed : .uncertain

            let recommended: RestorationAlgorithm
            if settings.preferredAlgorithm != .adaptive {
                recommended = settings.preferredAlgorithm
            } else {
                switch defectType {
                case .hairOrLint:
                    recommended = .directional
                case .smudge:
                    recommended = .patchTexture
                case .brightDust, .darkDust:
                    if meanTexture > 0.42 && settings.preservePeriodicRidges {
                        recommended = .directional
                    } else if item.area <= 36 {
                        recommended = .harmonic
                    } else if item.area <= 600 {
                        recommended = .telea
                    } else {
                        recommended = .patchTexture
                    }
                }
            }

            out.append(DefectCandidate(
                type: defectType,
                confidence: confidence,
                tier: tier,
                bounds: item.bounds.clamped(toWidth: imageWidth, height: imageHeight),
                area: item.area,
                aspectRatio: geom.aspectRatio,
                meanContrastSigma: meanZ,
                recommendedAlgorithm: recommended,
                isEnabled: true,
                localMask: item.localMask
            ))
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
