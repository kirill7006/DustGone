import Accelerate
import CoreGraphics
import Foundation

// MARK: - Detection Evaluation Types

public struct GroundTruthDefect: Codable, Sendable, Equatable {
    public let id: Int
    public let type: DefectType
    public let bounds: PixelRect
    public let area: Int
    public let mask: BitMask?

    public init(
        id: Int,
        type: DefectType,
        bounds: PixelRect,
        area: Int,
        mask: BitMask? = nil
    ) {
        self.id = id
        self.type = type
        self.bounds = bounds
        self.area = area
        self.mask = mask
    }
}

public struct ProtectionShieldMasks: Sendable, Equatable {
    public var edgeShield: BitMask?
    public var textShield: BitMask?
    public var textureShield: BitMask?

    public init(
        edgeShield: BitMask? = nil,
        textShield: BitMask? = nil,
        textureShield: BitMask? = nil
    ) {
        self.edgeShield = edgeShield
        self.textShield = textShield
        self.textureShield = textureShield
    }

    public init(from mapSet: ProtectionMapSet, threshold: Float = 0.45) {
        self.edgeShield = mapSet.edgeShieldMask(threshold: threshold)
        self.textShield = mapSet.textShieldMask(threshold: threshold)
        self.textureShield = mapSet.textureShieldMask(threshold: threshold)
    }
}

public struct DetectionQualityReport: Codable, Sendable, Equatable {
    public let pixelTP: Int
    public let pixelFP: Int
    public let pixelFN: Int
    public let pixelPrecision: Double
    public let pixelRecall: Double
    public let pixelF1: Double
    public let pixelIoU: Double

    public let objectTP: Int
    public let objectFP: Int
    public let objectFN: Int
    public let objectPrecision: Double
    public let objectRecall: Double
    public let objectF1: Double

    public let totalGroundTruthDust: Int
    public let matchedGroundTruthDust: Int
    public let dustRecall: Double

    public let totalGroundTruthHair: Int
    public let matchedGroundTruthHair: Int
    public let hairRecall: Double

    public let fpOverlappingEdgeShield: Int
    public let fpOverlappingTextShield: Int
    public let fpOverlappingTextureShield: Int
    public let fpOverlappingAnyShield: Int

    public let fpPixelsInEdgeShield: Int
    public let fpPixelsInTextShield: Int
    public let fpPixelsInTextureShield: Int
}

// MARK: - Restoration Evaluation Types

public struct RestorationQualityReport: Codable, Sendable, Equatable {
    public let evaluatedPixelCount: Int
    public let psnr16Bit: Double
    public let ssimLocal: Double
    public let maeNormalized: Double
    public let rmseNormalized: Double
    public let mae16Bit: Double
    public let rmse16Bit: Double
    public let deltaE2000Mean: Double
    public let deltaE2000P95: Double
    public let deltaE2000Max: Double
    public let sharpnessPreservationRatio: Double
    public let boundarySeamJumpRatio: Double
    public let boundarySeamMeanDelta: Double

    public let outsideMaskDiffCount: Int
    public let outsideMaskAlphaDiffCount: Int
    public let bitDepthMatch: Bool
    public let iccProfileByteMatch: Bool
    public let isBitExactOutsideMask: Bool
}

public struct ExportVerificationReport: Codable, Sendable, Equatable {
    public let outsideMaskDiffCount: Int
    public let sourceBitDepth: Int
    public let exportedBitDepth: Int
    public let bitDepthMatch: Bool
    public let iccProfileByteMatch: Bool
    public let dimensionsMatch: Bool
    public let colorSpaceEquivalent: Bool
    public let passed: Bool
}

// MARK: - QualityEvaluator

public enum QualityEvaluator {

    // MARK: - Detection Evaluation

    /// Evaluates detection accuracy at both pixel and object level, including per-type recall
    /// (dust, hair) and false positives overlapping protection shields.
    public static func evaluateDetection(
        predictedCandidates: [DefectCandidate],
        predictedMask: BitMask? = nil,
        groundTruthMask: BitMask,
        groundTruthObjects: [GroundTruthDefect] = [],
        shields: ProtectionShieldMasks? = nil,
        objectOverlapThreshold: Double = 0.15
    ) -> DetectionQualityReport {
        let width = groundTruthMask.width
        let height = groundTruthMask.height

        let predMask: BitMask
        if let provided = predictedMask {
            predMask = provided
        } else {
            var m = BitMask(width: width, height: height)
            for c in predictedCandidates where c.isEnabled {
                m.union(c.localMask, offsetX: c.bounds.x, offsetY: c.bounds.y)
            }
            predMask = m
        }

        // Pixel-level confusion matrix & FP shield overlap
        var pxTP = 0
        var pxFP = 0
        var pxFN = 0
        var fpPxEdge = 0
        var fpPxText = 0
        var fpPxTexture = 0

        for y in 0..<height {
            for x in 0..<width {
                let p = predMask[x, y]
                let g = groundTruthMask[x, y]
                if p && g {
                    pxTP += 1
                } else if p && !g {
                    pxFP += 1
                    if shields?.edgeShield?[x, y] == true { fpPxEdge += 1 }
                    if shields?.textShield?[x, y] == true { fpPxText += 1 }
                    if shields?.textureShield?[x, y] == true { fpPxTexture += 1 }
                } else if !p && g {
                    pxFN += 1
                }
            }
        }

        let pxPrecision = safeDivide(pxTP, pxTP + pxFP, zeroZero: 1.0)
        let pxRecall = safeDivide(pxTP, pxTP + pxFN, zeroZero: 1.0)
        let pxF1 = (pxPrecision + pxRecall) > 0 ? (2.0 * pxPrecision * pxRecall / (pxPrecision + pxRecall)) : 0.0
        let pxIoU = safeDivide(pxTP, pxTP + pxFP + pxFN, zeroZero: 1.0)

        // Object-level ground truth list (use provided or connected components of GT mask)
        let gtComponents: [GroundTruthDefect]
        if !groundTruthObjects.isEmpty {
            gtComponents = groundTruthObjects
        } else {
            gtComponents = extractConnectedComponents(from: groundTruthMask).enumerated().map { idx, comp in
                let inferredType: DefectType = comp.aspectRatio >= 3.2 ? .hairOrLint : .brightDust
                return GroundTruthDefect(
                    id: idx,
                    type: inferredType,
                    bounds: comp.bounds,
                    area: comp.area,
                    mask: comp.localMask
                )
            }
        }

        // Predicted objects (use enabled candidates or connected components of predMask)
        struct PredObj {
            let bounds: PixelRect
            let area: Int
            let localMask: BitMask
        }

        let predObjects: [PredObj]
        let enabledCandidates = predictedCandidates.filter { $0.isEnabled }
        if !enabledCandidates.isEmpty {
            predObjects = enabledCandidates.map {
                PredObj(bounds: $0.bounds, area: max(1, $0.area), localMask: $0.localMask)
            }
        } else {
            predObjects = extractConnectedComponents(from: predMask).map {
                PredObj(bounds: $0.bounds, area: max(1, $0.area), localMask: $0.localMask)
            }
        }

        // Match GT objects against predicted mask/objects
        var gtMatchedCount = 0
        var totalDust = 0
        var matchedDust = 0
        var totalHair = 0
        var matchedHair = 0

        for gt in gtComponents {
            let isMatched = isGroundTruthMatched(
                gt: gt,
                groundTruthMask: groundTruthMask,
                predictedMask: predMask,
                overlapThreshold: objectOverlapThreshold
            )
            if isMatched { gtMatchedCount += 1 }

            switch gt.type {
            case .brightDust, .darkDust:
                totalDust += 1
                if isMatched { matchedDust += 1 }
            case .hairOrLint:
                totalHair += 1
                if isMatched { matchedHair += 1 }
            case .smudge:
                break
            }
        }

        // Match predicted objects against groundTruthMask for FP count & shield breakdown
        var predTPCount = 0
        var objFP = 0
        var fpObjEdge = 0
        var fpObjText = 0
        var fpObjTexture = 0
        var fpObjAnyShield = 0

        for pred in predObjects {
            var overlapGT = 0
            var overlapEdge = false
            var overlapText = false
            var overlapTexture = false

            let bx = pred.bounds.x
            let by = pred.bounds.y
            let bw = pred.localMask.width
            let bh = pred.localMask.height

            for ly in 0..<bh {
                let gy = by + ly
                guard gy >= 0, gy < height else { continue }
                for lx in 0..<bw where pred.localMask[lx, ly] {
                    let gx = bx + lx
                    guard gx >= 0, gx < width else { continue }
                    if groundTruthMask[gx, gy] {
                        overlapGT += 1
                    }
                    if shields?.edgeShield?[gx, gy] == true { overlapEdge = true }
                    if shields?.textShield?[gx, gy] == true { overlapText = true }
                    if shields?.textureShield?[gx, gy] == true { overlapTexture = true }
                }
            }

            // Also check bounding box overlap with GT objects that might sit within 1px
            let predArea = max(1, pred.localMask.setPixelCount)
            let ratio = Double(overlapGT) / Double(predArea)
            if overlapGT > 0 && (ratio >= 0.05 || overlapGT >= 2) {
                predTPCount += 1
            } else {
                objFP += 1
                if overlapEdge { fpObjEdge += 1 }
                if overlapText { fpObjText += 1 }
                if overlapTexture { fpObjTexture += 1 }
                if overlapEdge || overlapText || overlapTexture { fpObjAnyShield += 1 }
            }
        }

        let objTP = gtMatchedCount
        let objFN = max(0, gtComponents.count - gtMatchedCount)
        let objPrecision = safeDivide(predTPCount, predTPCount + objFP, zeroZero: 1.0)
        let objRecall = safeDivide(objTP, objTP + objFN, zeroZero: 1.0)
        let objF1 = (objPrecision + objRecall) > 0 ? (2.0 * objPrecision * objRecall / (objPrecision + objRecall)) : 0.0

        return DetectionQualityReport(
            pixelTP: pxTP,
            pixelFP: pxFP,
            pixelFN: pxFN,
            pixelPrecision: pxPrecision,
            pixelRecall: pxRecall,
            pixelF1: pxF1,
            pixelIoU: pxIoU,
            objectTP: objTP,
            objectFP: objFP,
            objectFN: objFN,
            objectPrecision: objPrecision,
            objectRecall: objRecall,
            objectF1: objF1,
            totalGroundTruthDust: totalDust,
            matchedGroundTruthDust: matchedDust,
            dustRecall: totalDust > 0 ? Double(matchedDust) / Double(totalDust) : 1.0,
            totalGroundTruthHair: totalHair,
            matchedGroundTruthHair: matchedHair,
            hairRecall: totalHair > 0 ? Double(matchedHair) / Double(totalHair) : 1.0,
            fpOverlappingEdgeShield: fpObjEdge,
            fpOverlappingTextShield: fpObjText,
            fpOverlappingTextureShield: fpObjTexture,
            fpOverlappingAnyShield: fpObjAnyShield,
            fpPixelsInEdgeShield: fpPxEdge,
            fpPixelsInTextShield: fpPxText,
            fpPixelsInTextureShield: fpPxTexture
        )
    }

    private static func isGroundTruthMatched(
        gt: GroundTruthDefect,
        groundTruthMask: BitMask,
        predictedMask: BitMask,
        overlapThreshold: Double
    ) -> Bool {
        let clamped = gt.bounds.clamped(toWidth: predictedMask.width, height: predictedMask.height)
        guard !clamped.isEmpty else { return false }

        var gtArea = 0
        var overlap = 0

        if let local = gt.mask {
            for ly in 0..<local.height {
                let gy = gt.bounds.y + ly
                guard gy >= 0, gy < predictedMask.height else { continue }
                for lx in 0..<local.width where local[lx, ly] {
                    let gx = gt.bounds.x + lx
                    guard gx >= 0, gx < predictedMask.width else { continue }
                    gtArea += 1
                    if predictedMask[gx, gy] { overlap += 1 }
                }
            }
        } else {
            for gy in clamped.y..<clamped.maxY {
                for gx in clamped.x..<clamped.maxX where groundTruthMask[gx, gy] {
                    gtArea += 1
                    if predictedMask[gx, gy] { overlap += 1 }
                }
            }
        }

        guard gtArea > 0 else { return false }
        let recallInObj = Double(overlap) / Double(gtArea)
        return recallInObj >= overlapThreshold || overlap >= min(gtArea, 3)
    }

    private struct ConnectedComponent {
        let bounds: PixelRect
        let area: Int
        let aspectRatio: Float
        let localMask: BitMask
    }

    private static func extractConnectedComponents(from mask: BitMask) -> [ConnectedComponent] {
        let w = mask.width
        let h = mask.height
        guard w > 0, h > 0 else { return [] }

        var visited = [UInt8](repeating: 0, count: w * h)
        var components: [ConnectedComponent] = []
        var stack: [Int] = []
        stack.reserveCapacity(256)

        for sy in 0..<h {
            for sx in 0..<w {
                let startIdx = sy * w + sx
                guard visited[startIdx] == 0, mask[sx, sy] else { continue }

                visited[startIdx] = 1
                stack.removeAll(keepingCapacity: true)
                stack.append(startIdx)

                var points: [(Int, Int)] = []
                var minX = sx, maxX = sx, minY = sy, maxY = sy

                while let idx = stack.popLast() {
                    let x = idx % w
                    let y = idx / w
                    points.append((x, y))
                    if x < minX { minX = x }
                    if x > maxX { maxX = x }
                    if y < minY { minY = y }
                    if y > maxY { maxY = y }

                    for dy in -1...1 {
                        let ny = y + dy
                        guard ny >= 0, ny < h else { continue }
                        for dx in -1...1 {
                            if dx == 0 && dy == 0 { continue }
                            let nx = x + dx
                            guard nx >= 0, nx < w else { continue }
                            let nIdx = ny * w + nx
                            if visited[nIdx] == 0 && mask[nx, ny] {
                                visited[nIdx] = 1
                                stack.append(nIdx)
                            }
                        }
                    }
                }

                let rect = PixelRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
                var local = BitMask(width: rect.width, height: rect.height)
                for (px, py) in points {
                    local.set(px - rect.x, py - rect.y, true)
                }
                let shortSide = Float(max(1, min(rect.width, rect.height)))
                let longSide = Float(max(rect.width, rect.height))
                components.append(ConnectedComponent(
                    bounds: rect,
                    area: points.count,
                    aspectRatio: longSide / shortSide,
                    localMask: local
                ))
            }
        }
        return components
    }

    // MARK: - Restoration Evaluation

    /// Evaluates restoration quality strictly inside `evaluationMask`, and verifies 100% bit-exact
    /// preservation of every pixel outside `changedMask ?? evaluationMask` against `dirtyInput`.
    public static func evaluateRestoration(
        dirtyInput: ImageBuffer16,
        restored: ImageBuffer16,
        cleanGroundTruth: ImageBuffer16,
        evaluationMask: BitMask,
        changedMask: BitMask? = nil
    ) throws -> RestorationQualityReport {
        precondition(dirtyInput.width == restored.width && dirtyInput.height == restored.height,
                     "dirtyInput and restored dimensions must match")
        precondition(cleanGroundTruth.width == restored.width && cleanGroundTruth.height == restored.height,
                     "cleanGroundTruth and restored dimensions must match")
        precondition(evaluationMask.width == restored.width && evaluationMask.height == restored.height,
                     "evaluationMask dimensions must match images")

        let w = restored.width
        let h = restored.height
        let invarianceMask = changedMask ?? evaluationMask

        // 1. Verify bit-exact outside-mask invariance against dirtyInput
        var outsideDiffCount = 0
        var outsideAlphaDiffCount = 0
        for y in 0..<h {
            for x in 0..<w where !invarianceMask[x, y] {
                let pxIdx = y * w + x
                let rgbIdx = pxIdx * 3
                let diff16 = restored.pixels[rgbIdx] != dirtyInput.pixels[rgbIdx] ||
                             restored.pixels[rgbIdx + 1] != dirtyInput.pixels[rgbIdx + 1] ||
                             restored.pixels[rgbIdx + 2] != dirtyInput.pixels[rgbIdx + 2]
                var diff8 = false
                if let r8 = restored.pixels8, let d8 = dirtyInput.pixels8 {
                    diff8 = r8[rgbIdx] != d8[rgbIdx] ||
                            r8[rgbIdx + 1] != d8[rgbIdx + 1] ||
                            r8[rgbIdx + 2] != d8[rgbIdx + 2]
                }
                if diff16 || diff8 {
                    outsideDiffCount += 1
                }
                if let ra = restored.alpha, let da = dirtyInput.alpha, ra[pxIdx] != da[pxIdx] {
                    outsideAlphaDiffCount += 1
                }
            }
        }

        let bitDepthMatch = restored.sourceBitDepth == dirtyInput.sourceBitDepth
        let iccMatch = restored.iccProfileData == dirtyInput.iccProfileData

        // 2. Collect strictly inside-mask pixel metrics
        var maskedCoords: [(Int, Int)] = []
        maskedCoords.reserveCapacity(evaluationMask.setPixelCount)

        var sumAbsErrNorm = 0.0
        var sumSqErrNorm = 0.0
        var sumAbsErr16 = 0.0
        var sumSqErr16 = 0.0
        let inv65535 = 1.0 / 65535.0

        for y in 0..<h {
            for x in 0..<w where evaluationMask[x, y] {
                maskedCoords.append((x, y))
                let base = (y * w + x) * 3
                for c in 0..<3 {
                    let rVal = Double(restored.pixels[base + c])
                    let gVal = Double(cleanGroundTruth.pixels[base + c])
                    let d16 = rVal - gVal
                    let dNorm = d16 * inv65535
                    sumAbsErr16 += abs(d16)
                    sumSqErr16 += d16 * d16
                    sumAbsErrNorm += abs(dNorm)
                    sumSqErrNorm += dNorm * dNorm
                }
            }
        }

        let nPix = maskedCoords.count
        guard nPix > 0 else {
            return RestorationQualityReport(
                evaluatedPixelCount: 0,
                psnr16Bit: .infinity,
                ssimLocal: 1.0,
                maeNormalized: 0.0,
                rmseNormalized: 0.0,
                mae16Bit: 0.0,
                rmse16Bit: 0.0,
                deltaE2000Mean: 0.0,
                deltaE2000P95: 0.0,
                deltaE2000Max: 0.0,
                sharpnessPreservationRatio: 1.0,
                boundarySeamJumpRatio: 1.0,
                boundarySeamMeanDelta: 0.0,
                outsideMaskDiffCount: outsideDiffCount,
                outsideMaskAlphaDiffCount: outsideAlphaDiffCount,
                bitDepthMatch: bitDepthMatch,
                iccProfileByteMatch: iccMatch,
                isBitExactOutsideMask: outsideDiffCount == 0 && outsideAlphaDiffCount == 0
            )
        }

        let nSamples = Double(nPix * 3)
        let mae16 = sumAbsErr16 / nSamples
        let mse16 = sumSqErr16 / nSamples
        let rmse16 = sqrt(mse16)
        let maeNorm = sumAbsErrNorm / nSamples
        let mseNorm = sumSqErrNorm / nSamples
        let rmseNorm = sqrt(mseNorm)
        let psnr16 = mse16 > 0.0 ? (10.0 * log10((65535.0 * 65535.0) / mse16)) : 120.0

        // 3. CIEDE2000 strictly inside mask via tiled ColorSpaceManager.roiToCIELab (bounded memory)
        let deltaEValues = try computeMaskedDeltaE2000(
            restored: restored,
            groundTruth: cleanGroundTruth,
            mask: evaluationMask
        )
        let deltaEMean: Double
        let deltaEP95: Double
        let deltaEMax: Double
        if deltaEValues.isEmpty {
            deltaEMean = 0; deltaEP95 = 0; deltaEMax = 0
        } else {
            let sorted = deltaEValues.sorted()
            deltaEMean = sorted.reduce(0.0) { $0 + Double($1) } / Double(sorted.count)
            let p95Index = min(sorted.count - 1, max(0, Int((Double(sorted.count - 1) * 0.95).rounded())))
            deltaEP95 = Double(sorted[p95Index])
            deltaEMax = Double(sorted[sorted.count - 1])
        }

        // 4. Local SSIM, Laplacian sharpness preservation, and boundary seam jump strictly inside/around mask
        let (ssimLocal, sharpnessRatio, seamJumpRatio, seamMeanDelta) = computeLocalStructuralMetrics(
            restored: restored,
            groundTruth: cleanGroundTruth,
            mask: evaluationMask,
            maskedCoords: maskedCoords
        )

        return RestorationQualityReport(
            evaluatedPixelCount: nPix,
            psnr16Bit: psnr16,
            ssimLocal: ssimLocal,
            maeNormalized: maeNorm,
            rmseNormalized: rmseNorm,
            mae16Bit: mae16,
            rmse16Bit: rmse16,
            deltaE2000Mean: deltaEMean,
            deltaE2000P95: deltaEP95,
            deltaE2000Max: deltaEMax,
            sharpnessPreservationRatio: sharpnessRatio,
            boundarySeamJumpRatio: seamJumpRatio,
            boundarySeamMeanDelta: seamMeanDelta,
            outsideMaskDiffCount: outsideDiffCount,
            outsideMaskAlphaDiffCount: outsideAlphaDiffCount,
            bitDepthMatch: bitDepthMatch,
            iccProfileByteMatch: iccMatch,
            isBitExactOutsideMask: outsideDiffCount == 0 && outsideAlphaDiffCount == 0
        )
    }

    /// Verifies that an exported image file matches the source buffer outside `changedMask`
    /// and preserves bit depth, dimensions, ICC profile bytes, and color space equivalence.
    public static func verifyExportIntegrity(
        original: ImageBuffer16,
        restoredInMemory: ImageBuffer16,
        exportedURL: URL,
        changedMask: BitMask?
    ) throws -> ExportVerificationReport {
        let reloaded = try PrecisionImageIO.load(url: exportedURL)
        let dimensionsMatch = reloaded.width == original.width && reloaded.height == original.height
        var outsideDiffCount = 0

        if dimensionsMatch {
            for y in 0..<original.height {
                for x in 0..<original.width {
                    if let mask = changedMask, mask[x, y] { continue }
                    let idx = (y * original.width + x) * 3
                    if reloaded.pixels[idx] != original.pixels[idx] ||
                       reloaded.pixels[idx + 1] != original.pixels[idx + 1] ||
                       reloaded.pixels[idx + 2] != original.pixels[idx + 2] {
                        outsideDiffCount += 1
                    }
                }
            }
        }

        let bitDepthMatch = reloaded.sourceBitDepth == restoredInMemory.sourceBitDepth
        let iccMatch = reloaded.iccProfileData == original.iccProfileData
        let csEquivalent = ColorSpaceManager.areEquivalent(reloaded.colorSpace, original.colorSpace)
        let passed = dimensionsMatch && bitDepthMatch && (iccMatch || csEquivalent) && outsideDiffCount == 0

        return ExportVerificationReport(
            outsideMaskDiffCount: outsideDiffCount,
            sourceBitDepth: original.sourceBitDepth,
            exportedBitDepth: reloaded.sourceBitDepth,
            bitDepthMatch: bitDepthMatch,
            iccProfileByteMatch: iccMatch,
            dimensionsMatch: dimensionsMatch,
            colorSpaceEquivalent: csEquivalent,
            passed: passed
        )
    }

    // MARK: - Helpers

    private static func computeMaskedDeltaE2000(
        restored: ImageBuffer16,
        groundTruth: ImageBuffer16,
        mask: BitMask
    ) throws -> [Float] {
        guard let bbox = mask.boundingRect(), !bbox.isEmpty else { return [] }
        let tileSize = 512
        var values: [Float] = []
        values.reserveCapacity(mask.setPixelCount)

        var ty = bbox.y
        while ty < bbox.maxY {
            let th = min(tileSize, bbox.maxY - ty)
            var tx = bbox.x
            while tx < bbox.maxX {
                let tw = min(tileSize, bbox.maxX - tx)
                let tileRect = PixelRect(x: tx, y: ty, width: tw, height: th)

                var hasMaskPixel = false
                loopCheck: for py in tileRect.y..<tileRect.maxY {
                    for px in tileRect.x..<tileRect.maxX where mask[px, py] {
                        hasMaskPixel = true
                        break loopCheck
                    }
                }

                if hasMaskPixel {
                    let rROI = restored.extractFloat32ROI(rect: tileRect)
                    let gROI = groundTruth.extractFloat32ROI(rect: tileRect)
                    let rLab = try ColorSpaceManager.roiToCIELab(rROI, sourceColorSpace: restored.colorSpace)
                    let gLab = try ColorSpaceManager.roiToCIELab(gROI, sourceColorSpace: groundTruth.colorSpace)

                    for py in tileRect.y..<tileRect.maxY {
                        let ly = py - tileRect.y
                        for px in tileRect.x..<tileRect.maxX where mask[px, py] {
                            let lx = px - tileRect.x
                            let i = ly * tw + lx
                            let de = ColorSpaceManager.deltaE2000(
                                lab1: (rLab.l[i], rLab.a[i], rLab.b[i]),
                                lab2: (gLab.l[i], gLab.a[i], gLab.b[i])
                            )
                            values.append(de)
                        }
                    }
                }
                tx += tileSize
            }
            ty += tileSize
        }
        return values
    }

    private static func computeLocalStructuralMetrics(
        restored: ImageBuffer16,
        groundTruth: ImageBuffer16,
        mask: BitMask,
        maskedCoords: [(Int, Int)]
    ) -> (ssim: Double, sharpnessRatio: Double, seamJumpRatio: Double, seamMeanDelta: Double) {
        let w = restored.width
        let h = restored.height
        let inv65535 = 1.0 / 65535.0

        @inline(__always)
        func luma(_ buf: ImageBuffer16, x: Int, y: Int) -> Double {
            let cx = max(0, min(w - 1, x))
            let cy = max(0, min(h - 1, y))
            let i = (cy * w + cx) * 3
            let r = Double(buf.pixels[i]) * inv65535
            let g = Double(buf.pixels[i + 1]) * inv65535
            let b = Double(buf.pixels[i + 2]) * inv65535
            return 0.2126 * r + 0.7152 * g + 0.0722 * b
        }

        // Local 7x7 window SSIM strictly evaluated on masked pixels
        let radius = 3
        let c1 = 0.01 * 0.01
        let c2 = 0.03 * 0.03
        var ssimSum = 0.0

        // Laplacian responses strictly inside mask
        var lapRestored: [Double] = []
        var lapGT: [Double] = []
        lapRestored.reserveCapacity(maskedCoords.count)
        lapGT.reserveCapacity(maskedCoords.count)

        // Boundary seam pairs: (in-mask, 4-neighbor out-of-mask)
        var seamStepRestoredSum = 0.0
        var seamStepGTSum = 0.0
        var seamDeltaSum = 0.0
        var seamCount = 0

        for (x, y) in maskedCoords {
            // SSIM 7x7 local patch
            var sumR = 0.0
            var sumG = 0.0
            var sumRR = 0.0
            var sumGG = 0.0
            var sumRG = 0.0
            var cnt = 0.0

            for dy in -radius...radius {
                let ny = y + dy
                guard ny >= 0, ny < h else { continue }
                for dx in -radius...radius {
                    let nx = x + dx
                    guard nx >= 0, nx < w else { continue }
                    let vr = luma(restored, x: nx, y: ny)
                    let vg = luma(groundTruth, x: nx, y: ny)
                    sumR += vr
                    sumG += vg
                    sumRR += vr * vr
                    sumGG += vg * vg
                    sumRG += vr * vg
                    cnt += 1.0
                }
            }

            let muR = sumR / cnt
            let muG = sumG / cnt
            let varR = max(0.0, sumRR / cnt - muR * muR)
            let varG = max(0.0, sumGG / cnt - muG * muG)
            let covRG = sumRG / cnt - muR * muG
            let num = (2.0 * muR * muG + c1) * (2.0 * covRG + c2)
            let den = (muR * muR + muG * muG + c1) * (varR + varG + c2)
            ssimSum += (den > 0 ? num / den : 1.0)

            // 4-neighbor Laplacian inside mask
            let cr = luma(restored, x: x, y: y)
            let lr = 4.0 * cr - luma(restored, x: x - 1, y: y) - luma(restored, x: x + 1, y: y)
                - luma(restored, x: x, y: y - 1) - luma(restored, x: x, y: y + 1)
            let cg = luma(groundTruth, x: x, y: y)
            let lg = 4.0 * cg - luma(groundTruth, x: x - 1, y: y) - luma(groundTruth, x: x + 1, y: y)
                - luma(groundTruth, x: x, y: y - 1) - luma(groundTruth, x: x, y: y + 1)
            lapRestored.append(lr)
            lapGT.append(lg)

            // Boundary seam check against out-of-mask 4-neighbors
            let neighbors = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
            for (nx, ny) in neighbors {
                guard nx >= 0, nx < w, ny >= 0, ny < h, !mask[nx, ny] else { continue }
                let stepR = abs(cr - luma(restored, x: nx, y: ny))
                let stepG = abs(cg - luma(groundTruth, x: nx, y: ny))
                seamStepRestoredSum += stepR
                seamStepGTSum += stepG
                seamDeltaSum += abs(stepR - stepG)
                seamCount += 1
            }
        }

        let meanSSIM = ssimSum / Double(maskedCoords.count)

        let varLapR = variance(lapRestored)
        let varLapG = variance(lapGT)
        let sharpnessRatio: Double
        if varLapG < 1e-10 {
            sharpnessRatio = varLapR < 1e-10 ? 1.0 : max(0.0, 1.0 - min(1.0, sqrt(varLapR) * 10.0))
        } else {
            sharpnessRatio = varLapR / varLapG
        }

        let seamJumpRatio: Double
        let seamMeanDelta: Double
        if seamCount > 0 {
            let meanStepR = seamStepRestoredSum / Double(seamCount)
            let meanStepG = seamStepGTSum / Double(seamCount)
            seamMeanDelta = seamDeltaSum / Double(seamCount)
            seamJumpRatio = (meanStepR + 1e-4) / (meanStepG + 1e-4)
        } else {
            seamMeanDelta = 0.0
            seamJumpRatio = 1.0
        }

        return (meanSSIM, sharpnessRatio, seamJumpRatio, seamMeanDelta)
    }

    private static func variance(_ values: [Double]) -> Double {
        guard values.count > 1 else { return 0.0 }
        let n = Double(values.count)
        let mean = values.reduce(0.0, +) / n
        let sumSq = values.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) }
        return sumSq / n
    }

    private static func safeDivide(_ num: Int, _ den: Int, zeroZero: Double) -> Double {
        if den == 0 { return zeroZero }
        return Double(num) / Double(den)
    }
}
