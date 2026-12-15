import Foundation

/// Output of `HaloRefiner`, containing the refined core defect mask (including any
/// optical PSF halo tail and opposite-polarity USM sharpening ring) plus raised-cosine feather alpha.
public struct HaloRefinementResult: Sendable {
    public let rect: PixelRect
    /// Refined binary defect core mask in local `rect` coordinates (excluding outer feather band).
    public let coreMask: BitMask
    /// Bool array matching `coreMask` (`rect.area` elements) for direct use by inpainters.
    public let coreBoolMask: [Bool]
    /// Combined active mask (`coreMask` union pixels with `featherAlpha > 0`).
    public let binaryMask: BitMask
    /// Smooth raised-cosine Float32 alpha in [0, 1] (`1.0` inside `coreMask`, cosine falloff over `featherRadius`, `0.0` outside).
    public let featherAlpha: [Float]
    /// Background luminance MAD `sigma_bg` estimated from the clean annulus.
    public let backgroundSigma: Float
    /// Number of optical halo / USM ring pixels added beyond the input mask.
    public let addedHaloPixelCount: Int

    public init(
        rect: PixelRect,
        coreMask: BitMask,
        coreBoolMask: [Bool],
        binaryMask: BitMask,
        featherAlpha: [Float],
        backgroundSigma: Float,
        addedHaloPixelCount: Int
    ) {
        self.rect = rect
        self.coreMask = coreMask
        self.coreBoolMask = coreBoolMask
        self.binaryMask = binaryMask
        self.featherAlpha = featherAlpha
        self.backgroundSigma = backgroundSigma
        self.addedHaloPixelCount = addedHaloPixelCount
    }

    public var processedROIMask: ProcessedROIMask {
        ProcessedROIMask(rect: rect, binaryMask: binaryMask, featherAlpha: featherAlpha)
    }
}

/// Refines a defect mask by fitting a clean-annulus local background plane `B(x, y)` and
/// growing radially over Euclidean distance shells to capture optical Airy/Gaussian PSF halos
/// and 1-2 px opposite-polarity USM sharpening rings while stopping at structural edges and text.
public enum HaloRefiner: Sendable {

    public static func refineCandidateMask(
        roi: PlanarFloatROI,
        candidate: DefectCandidate,
        otherDefectsMask: [Bool]? = nil,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil,
        settings: RetouchSettings = RetouchSettings(),
        featherRadiusOverride: Float? = nil,
        localDefocusSigma: Float? = nil
    ) -> HaloRefinementResult {
        let w = roi.rect.width
        var targetMask = [Bool](repeating: false, count: roi.rect.area)
        for ly in 0..<candidate.localMask.height {
            let gy = candidate.bounds.y + ly
            guard gy >= roi.rect.y, gy < roi.rect.maxY else { continue }
            let ry = gy - roi.rect.y
            for lx in 0..<candidate.localMask.width where candidate.localMask[lx, ly] {
                let gx = candidate.bounds.x + lx
                guard gx >= roi.rect.x, gx < roi.rect.maxX else { continue }
                targetMask[ry * w + (gx - roi.rect.x)] = true
            }
        }
        return refineCandidateMask(
            roi: roi,
            targetMask: targetMask,
            otherDefectsMask: otherDefectsMask,
            edgeShield: edgeShield,
            textShield: textShield,
            haloRefinementStrength: settings.haloRefinementStrength,
            featherRadius: featherRadiusOverride ?? settings.featherRadius,
            localDefocusSigma: localDefocusSigma,
            defectType: candidate.type,
            settings: settings
        )
    }

    /// Estimates an effective optical defocus / skirt roll-off scale (`sigma <= 1.0` for crisp specks,
    /// `1.2..6.0` for slightly defocused dust and soft smudges) by verifying BOTH monotonic same-polarity
    /// radial roll-off in the immediate 1-3 px outer skirt and boundary transition width.
    public static func estimateEffectiveDefocusSigma(
        roi: PlanarFloatROI,
        targetMask: [Bool],
        otherDefectsMask: [Bool]? = nil,
        defocusMapSigma: Float? = nil,
        edgeShield: [Float]? = nil
    ) -> Float {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = roi.rect.area
        guard w >= 9, h >= 9, count > 0, targetMask.count == count else {
            return min(defocusMapSigma ?? 1.0, 1.0)
        }

        let luma = MorphologyEngine.extractLuminance(from: roi)
        var coreCount = 0
        var sumCX: Double = 0
        var sumCY: Double = 0
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where targetMask[row + x] {
                coreCount += 1
                sumCX += Double(x)
                sumCY += Double(y)
            }
        }
        guard coreCount > 0 else { return min(defocusMapSigma ?? 1.0, 1.0) }
        let centX = Float(sumCX / Double(coreCount))
        let centY = Float(sumCY / Double(coreCount))

        let dist = ROIOps.distanceToDefect(mask: targetMask, width: w, height: h)

        var bgSum: Double = 0
        var bgCnt = 0
        for i in 0..<count {
            guard !targetMask[i], !(otherDefectsMask?[i] ?? false) else { continue }
            if dist[i] >= 5.5 && dist[i] <= 14.0 {
                bgSum += Double(luma[i])
                bgCnt += 1
            }
        }
        if bgCnt < 12 {
            bgSum = 0
            bgCnt = 0
            for i in 0..<count where !targetMask[i] && !(otherDefectsMask?[i] ?? false) && dist[i] >= 3.5 {
                bgSum += Double(luma[i])
                bgCnt += 1
            }
        }
        guard bgCnt > 0 else { return min(defocusMapSigma ?? 1.0, 1.0) }
        let bgMean = Float(bgSum / Double(bgCnt))

        var signedCoreSum: Double = 0
        var peakCoreContrast: Float = 0
        for i in 0..<count where targetMask[i] {
            let dl = luma[i] - bgMean
            signedCoreSum += Double(dl)
            let adl = abs(dl)
            if adl > peakCoreContrast { peakCoreContrast = adl }
        }
        guard peakCoreContrast >= 0.014 else {
            return min(defocusMapSigma ?? 1.0, 1.0)
        }
        let coreSign: Float = signedCoreSum >= 0.0 ? 1.0 : -1.0

        var r1Sum: Double = 0
        var r1Cnt = 0
        var r1PosCnt = 0
        var r2Sum: Double = 0
        var r2Cnt = 0
        var qTot = (0, 0, 0, 0)
        var qPos = (0, 0, 0, 0)
        var grads: [Float] = []
        grads.reserveCapacity(64)

        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let i = row + x
                guard !targetMask[i], !(otherDefectsMask?[i] ?? false) else { continue }
                if let edgeShield, i < edgeShield.count, edgeShield[i] > 0.25 { continue }
                let d = dist[i]
                let signedC = (luma[i] - bgMean) * coreSign
                if d > 0.4 && d <= 1.85 {
                    r1Sum += Double(signedC)
                    r1Cnt += 1
                    let isPos = signedC >= 0.12 * peakCoreContrast
                    if isPos { r1PosCnt += 1 }
                    let dx = Float(x) - centX
                    let dy = Float(y) - centY
                    if dx >= 0 {
                        if dy >= 0 {
                            qTot.0 += 1
                            if isPos { qPos.0 += 1 }
                        } else {
                            qTot.1 += 1
                            if isPos { qPos.1 += 1 }
                        }
                    } else {
                        if dy >= 0 {
                            qTot.2 += 1
                            if isPos { qPos.2 += 1 }
                        } else {
                            qTot.3 += 1
                            if isPos { qPos.3 += 1 }
                        }
                    }
                    let gx = 0.5 * (luma[i + 1] - luma[i - 1])
                    let gy = 0.5 * (luma[i + w] - luma[i - w])
                    grads.append(hypotf(gx, gy))
                } else if d > 1.85 && d <= 3.4 {
                    r2Sum += Double(signedC)
                    r2Cnt += 1
                }
            }
        }

        let r1Mean = r1Cnt > 0 ? Float(r1Sum / Double(r1Cnt)) : 0.0
        let r2Mean = r2Cnt > 0 ? Float(r2Sum / Double(r2Cnt)) : 0.0

        // Require isotropic 4-quadrant directional uniformity so asymmetric macro chamfers/ridges are rejected.
        let quadCounts = [(qTot.0, qPos.0), (qTot.1, qPos.1), (qTot.2, qPos.2), (qTot.3, qPos.3)]
        var eligibleQuads = 0
        var passingQuads = 0
        for (qt, qp) in quadCounts where qt >= 2 {
            eligibleQuads += 1
            if Float(qp) >= 0.55 * Float(qt) {
                passingQuads += 1
            }
        }
        let posFrac = r1Cnt > 0 ? Float(r1PosCnt) / Float(r1Cnt) : 0.0
        let isotropicSkirt = eligibleQuads >= 3 && passingQuads >= 3 && posFrac >= 0.60

        // Require genuine same-polarity monotonic skirt (excludes sharp specks and USM overshoot rings).
        let monotonicSkirt = isotropicSkirt
            && r1Mean >= 0.22 * peakCoreContrast
            && r1Mean <= 0.92 * peakCoreContrast
            && r2Mean >= 0.06 * peakCoreContrast
            && r2Mean <= r1Mean * 1.02 + 0.003
        guard monotonicSkirt else {
            return min(defocusMapSigma ?? 1.0, 1.0)
        }

        var radialSigma: Float = 1.0
        if !grads.isEmpty {
            grads.sort()
            let p85Grad = grads[min(grads.count - 1, Int(Float(grads.count - 1) * 0.85))]
            let transitionWidth = peakCoreContrast / max(p85Grad, 1e-4)
            if transitionWidth >= 2.8 {
                radialSigma = min(6.0, max(1.0, 0.55 * transitionWidth))
            }
        }
        let ratioBoost = r1Mean / max(peakCoreContrast, 1e-4)
        if ratioBoost >= 0.34 && radialSigma < 1.8 {
            radialSigma = max(radialSigma, min(3.5, 1.0 + 3.2 * (ratioBoost - 0.25)))
        }
        let validatedMapSig = (defocusMapSigma ?? 0.5) >= 1.25 ? (defocusMapSigma ?? 1.0) : 1.0
        return max(validatedMapSig, radialSigma)
    }

    public static func refineCandidateMask(
        roi: PlanarFloatROI,
        targetMask: [Bool],
        otherDefectsMask: [Bool]? = nil,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil,
        haloRefinementStrength: Float = 0.75,
        featherRadius: Float = 1.75,
        localDefocusSigma: Float? = nil,
        defectType: DefectType? = nil,
        settings: RetouchSettings = RetouchSettings()
    ) -> HaloRefinementResult {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = roi.rect.area

        guard w > 0, h > 0, count > 0, targetMask.count == count else {
            return HaloRefinementResult(
                rect: roi.rect,
                coreMask: BitMask(width: w, height: h),
                coreBoolMask: [Bool](repeating: false, count: max(0, count)),
                binaryMask: BitMask(width: w, height: h),
                featherAlpha: [Float](repeating: 0, count: max(0, count)),
                backgroundSigma: 0,
                addedHaloPixelCount: 0
            )
        }

        var coreBitMask = BitMask(width: w, height: h)
        var coreBool = [Bool](repeating: false, count: count)
        var coreArea = 0
        for y in 0..<h {
            let row = y * w
            for x in 0..<w {
                let idx = row + x
                if targetMask[idx] {
                    coreBitMask.set(x, y, true)
                    coreBool[idx] = true
                    coreArea += 1
                }
            }
        }

        guard coreArea > 0 else {
            return HaloRefinementResult(
                rect: roi.rect,
                coreMask: coreBitMask,
                coreBoolMask: coreBool,
                binaryMask: coreBitMask,
                featherAlpha: [Float](repeating: 0, count: count),
                backgroundSigma: 0,
                addedHaloPixelCount: 0
            )
        }

        let strength = min(max(haloRefinementStrength, 0.0), 1.0)
        let fRad = max(0.0, featherRadius)

        let luma = MorphologyEngine.extractLuminance(from: roi)
        let resolvedEdge: [Float]
        let resolvedText: [Float]
        if let edgeShield, edgeShield.count == count, let textShield, textShield.count == count {
            resolvedEdge = edgeShield
            resolvedText = textShield
        } else {
            let chroma = MorphologyEngine.extractChroma(from: roi)
            let maps = ProtectionMaps.compute(luma: luma, chroma: chroma, width: w, height: h, settings: settings)
            resolvedEdge = (edgeShield?.count == count) ? edgeShield! : maps.edgeShield
            resolvedText = (textShield?.count == count) ? textShield! : maps.textShield
        }

        var otherMask = [Bool](repeating: false, count: count)
        if let otherDefectsMask, otherDefectsMask.count == count {
            for i in 0..<count where otherDefectsMask[i] && !coreBool[i] {
                otherMask[i] = true
            }
        }

        let distSq = MaskProcessor.euclideanSquaredDistanceTransform(mask: coreBitMask)
        var dist = [Float](repeating: 0, count: count)
        for i in 0..<count {
            dist[i] = sqrt(distSq[i])
        }

        var addedCount = 0
        var bgSigma: Float = 0.004
        let excessBlur = max(0.0, (localDefocusSigma ?? 0.0) - 1.0)
        let isSmudge = (defectType == .smudge)
        let isSoftDefocus = !isSmudge && (defectType != .hairOrLint) && (excessBlur > 0.45)
        var coreSign: Float = 1.0
        var cleanRingMeanLuma: Float? = nil

        if strength > 0.01 {
            let rCore = sqrt(Float(coreArea) / Float.pi)
            let annulusInner: Float
            let annulusOuter: Float
            if isSmudge {
                annulusInner = max(5.5, min(12.0, 0.35 * rCore + 3.0))
                annulusOuter = max(annulusInner + 7.0, min(40.0, annulusInner + 14.0 + 0.35 * rCore))
            } else if isSoftDefocus {
                annulusInner = max(3.2, 2.5 + min(7.0, 1.55 * excessBlur))
                annulusOuter = max(annulusInner + 5.0, min(32.0, 7.0 + 0.60 * rCore + 2.6 * excessBlur))
            } else {
                annulusInner = 2.5 + min(6.0, 1.1 * excessBlur)
                annulusOuter = max(annulusInner + 4.0, min(28.0, 6.0 + 0.55 * rCore + 2.2 * excessBlur))
            }
            let bgFit = fitAnnulusBackgroundPlane(
                roi: roi,
                luma: luma,
                dist: dist,
                coreMask: coreBool,
                otherMask: otherMask,
                edgeShield: resolvedEdge,
                textShield: resolvedText,
                innerRadius: annulusInner,
                outerRadius: annulusOuter
            )
            bgSigma = bgFit.sigmaBg

            // Calibrate substrate tone (dark vs bright ground) from the fitted clean annulus plane.
            var bgLumaSum: Double = 0
            var bgLumaCount = 0
            for i in 0..<count where !coreBool[i] && !otherMask[i] && dist[i] >= 1.5 && dist[i] <= annulusOuter {
                let bl = 0.2126 * bgFit.bR[i] + 0.7152 * bgFit.bG[i] + 0.0722 * bgFit.bB[i]
                bgLumaSum += Double(bl)
                bgLumaCount += 1
            }
            let bgMeanLuma: Float = bgLumaCount > 0 ? Float(bgLumaSum / Double(bgLumaCount)) : 0.35
            cleanRingMeanLuma = bgMeanLuma
            let darkGroundFactor = min(max((0.32 - bgMeanLuma) / 0.24, 0.0), 1.0)
            let brightGroundFactor = min(max((bgMeanLuma - 0.55) / 0.30, 0.0), 1.0)

            // Evaluate core polarity and peak contrast relative to fitted background plane B(x,y)
            var sumSignedLumaRes: Double = 0
            var peakCoreContrast: Float = 0
            for i in 0..<count where coreBool[i] {
                let bLuma = 0.2126 * bgFit.bR[i] + 0.7152 * bgFit.bG[i] + 0.0722 * bgFit.bB[i]
                let dl = luma[i] - bLuma
                sumSignedLumaRes += Double(dl)
                let absDl = abs(dl)
                if absDl > peakCoreContrast {
                    peakCoreContrast = absDl
                }
            }
            coreSign = sumSignedLumaRes >= 0.0 ? 1.0 : -1.0

            // Dark-ground bright dust needs tighter residual floor so subtle gray PSF skirts on
            // black FDM/glossy plastic are fully captured; defocus blur expands capture radius.
            let isBrightOnDark = (coreSign > 0.0) ? darkGroundFactor : 0.0
            let defocusExtraRadius = isSoftDefocus ? min(14.0, 2.1 * excessBlur) : min(14.0, 1.85 * excessBlur)
            let darkExtraRadius: Float = 1.5 * isBrightOnDark
            let baseRawRadius = isSmudge ? min(12.0, max(4.5, 2.5 + 0.45 * rCore)) : min(10.0, max(2.5, 2.5 + 0.45 * rCore))
            let rawMaxRadius = strength * (baseRawRadius + darkExtraRadius + defocusExtraRadius)
            let sizeCap: Float
            if isSmudge {
                sizeCap = min(10.0, max(5.0, 0.40 * rCore + 3.0))
            } else if isSoftDefocus {
                sizeCap = min(7.0, max(3.0, 2.0 + 1.7 * excessBlur))
            } else if coreArea > 400 {
                sizeCap = 1.25
            } else if coreArea > 120 {
                sizeCap = 2.0
            } else {
                let defocusCap: Float = excessBlur > 0.5 ? 6.5 : 4.5
                sizeCap = min(defocusCap, max(2.2, 0.85 * rCore + 1.5))
            }
            let maxRadius = min(rawMaxRadius, sizeCap)
            let maxShell = max(1, Int(ceil(maxRadius)))

            let baseKThresh = max(1.5, 1.75 - 0.25 * strength)
            let darkKScale: Float = 1.0 - 0.20 * isBrightOnDark
            let defocusKScale: Float = (isSmudge || isSoftDefocus) ? max(0.68, 1.0 - 0.08 * min(excessBlur + (isSmudge ? 1.5 : 0.0), 4.0)) : max(0.75, 1.0 - 0.06 * min(excessBlur, 4.0))
            let kThresh = baseKThresh * darkKScale * defocusKScale

            let contrastRatio: Float = (0.016 - 0.0105 * isBrightOnDark) * max(0.45, 1.0 - 0.12 * min(excessBlur, 4.0))
            let residFloor: Float = (isSmudge ? 0.0028 : 0.0038) - 0.0020 * isBrightOnDark + 0.0004 * brightGroundFactor
            let residThresh = max(kThresh * bgSigma, max(residFloor, contrastRatio * peakCoreContrast))

            let usmFloor: Float = 0.0065 - 0.0022 * brightGroundFactor + 0.0015 * darkGroundFactor
            let usmThresh = max((1.55 - 0.15 * brightGroundFactor) * bgSigma, usmFloor)
            let allowUSMRing = !isSmudge && peakCoreContrast >= (0.08 - 0.02 * brightGroundFactor) && excessBlur < 1.5
            let decayRatio: Float = (isSmudge || excessBlur > 0.5 || isBrightOnDark > 0.35) ? 0.99 : 0.96
            let decayNoiseSlack: Float = (isSmudge ? max(0.35 * bgSigma, 0.0022) : (0.25 * min(excessBlur, 2.0) + 0.20 * isBrightOnDark) * bgSigma)

            var resR = [Float](repeating: 0, count: count)
            var resG = [Float](repeating: 0, count: count)
            var resB = [Float](repeating: 0, count: count)
            var residualMag = [Float](repeating: 0, count: count)
            var lumaRes = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let dr = roi.red[i] - bgFit.bR[i]
                let dg = roi.green[i] - bgFit.bG[i]
                let db = roi.blue[i] - bgFit.bB[i]
                resR[i] = dr
                resG[i] = dg
                resB[i] = db
                let dl = 0.2126 * dr + 0.7152 * dg + 0.0722 * db
                lumaRes[i] = dl
                let rms = sqrt((dr * dr + dg * dg + db * db) / 3.0)
                residualMag[i] = max(abs(dl), rms)
            }

            // Tangent-guided halo reference for periodic ridges (FDM, brushed metal) or near-edge ROIs
            // where planar bgFit inflates bgSigma across ridges/borders and hides 1-2px dust skirts.
            var useTangentMode = false
            var tanResMag = [Float](repeating: 0, count: count)
            var tanLumaRes = [Float](repeating: 0, count: count)
            var tanHasRef = [Bool](repeating: false, count: count)
            var tangentThresh: Float = 1.0
            if bgSigma > 0.012 && w >= 9 && h >= 9 {
                var exMask = [Bool](repeating: false, count: count)
                for i in 0..<count { exMask[i] = coreBool[i] || otherMask[i] }
                let tensor = ROIOps.analyzeAnnulus(roi: roi, mask: exMask, annulusRadius: 12)
                if tensor.coherence >= 0.40 {
                    let tx = cosf(tensor.theta)
                    let ty = sinf(tensor.theta)
                    var diffs: [Float] = []
                    diffs.reserveCapacity(128)
                    for y in 2..<(h - 2) {
                        let row = y * w
                        for x in 2..<(w - 2) {
                            let idx = row + x
                            guard !exMask[idx], dist[idx] >= 2.0, dist[idx] <= 7.5,
                                  resolvedEdge[idx] <= 0.35, resolvedText[idx] <= 0.35 else { continue }
                            let px1 = Int((Float(x) + 2.0 * tx).rounded())
                            let py1 = Int((Float(y) + 2.0 * ty).rounded())
                            let px2 = Int((Float(x) - 2.0 * tx).rounded())
                            let py2 = Int((Float(y) - 2.0 * ty).rounded())
                            guard px1 >= 0, px1 < w, py1 >= 0, py1 < h,
                                  px2 >= 0, px2 < w, py2 >= 0, py2 < h else { continue }
                            let i1 = py1 * w + px1
                            let i2 = py2 * w + px2
                            guard !exMask[i1], !exMask[i2],
                                  resolvedEdge[i1] <= 0.35, resolvedEdge[i2] <= 0.35,
                                  resolvedText[i1] <= 0.35, resolvedText[i2] <= 0.35 else { continue }
                            if abs(luma[i1] - luma[i2]) < 0.08 {
                                let est = 0.5 * (luma[i1] + luma[i2])
                                diffs.append(abs(luma[idx] - est))
                            }
                        }
                    }
                    if diffs.count >= 12 {
                        diffs.sort()
                        let p70 = diffs[min(diffs.count - 1, (diffs.count * 7) / 10)]
                        let tanSigma = max(0.002, p70)
                        tangentThresh = max(2.4 * tanSigma, max(0.014, 0.025 * peakCoreContrast))
                        if tangentThresh < residThresh * 0.85 {
                            useTangentMode = true
                            for y in 0..<h {
                                let row = y * w
                                for x in 0..<w {
                                    let idx = row + x
                                    guard !coreBool[idx], !otherMask[idx],
                                          dist[idx] <= 2.3,
                                          resolvedEdge[idx] <= 0.35, resolvedText[idx] <= 0.35 else { continue }
                                    var posSamples: [(Float, Float, Float, Float)] = []
                                    var negSamples: [(Float, Float, Float, Float)] = []
                                    for step in [Float(3.0), Float(4.0), Float(5.0)] {
                                        let px = Int((Float(x) + step * tx).rounded())
                                        let py = Int((Float(y) + step * ty).rounded())
                                        if px >= 0 && px < w && py >= 0 && py < h {
                                            let pi = py * w + px
                                            if !exMask[pi] && dist[pi] >= 2.2 && resolvedEdge[pi] <= 0.35 && resolvedText[pi] <= 0.35 {
                                                posSamples.append((roi.red[pi], roi.green[pi], roi.blue[pi], luma[pi]))
                                            }
                                        }
                                        let nx = Int((Float(x) - step * tx).rounded())
                                        let ny = Int((Float(y) - step * ty).rounded())
                                        if nx >= 0 && nx < w && ny >= 0 && ny < h {
                                            let ni = ny * w + nx
                                            if !exMask[ni] && dist[ni] >= 2.2 && resolvedEdge[ni] <= 0.35 && resolvedText[ni] <= 0.35 {
                                                negSamples.append((roi.red[ni], roi.green[ni], roi.blue[ni], luma[ni]))
                                            }
                                        }
                                    }
                                    if let sp = posSamples.first, let sn = negSamples.first, abs(sp.3 - sn.3) < 0.08 {
                                        let rr = 0.5 * (sp.0 + sn.0)
                                        let rg = 0.5 * (sp.1 + sn.1)
                                        let rb = 0.5 * (sp.2 + sn.2)
                                        let dr = roi.red[idx] - rr
                                        let dg = roi.green[idx] - rg
                                        let db = roi.blue[idx] - rb
                                        let dl = 0.2126 * dr + 0.7152 * dg + 0.0722 * db
                                        let rms = sqrt((dr * dr + dg * dg + db * db) / 3.0)
                                        tanLumaRes[idx] = dl
                                        tanResMag[idx] = max(abs(dl), rms)
                                        tanHasRef[idx] = true
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Masked 3x3 smoothed residual over non-core, non-other, unshielded pixels so
            // uncorrelated sensor shot noise drops ~2.5x without any bleed from the defect core.
            var smoothResMag = [Float](repeating: 0, count: count)
            var smoothLumaRes = [Float](repeating: 0, count: count)
            for y in 0..<h {
                let row = y * w
                for x in 0..<w {
                    let idx = row + x
                    guard !coreBool[idx], !otherMask[idx] else { continue }
                    var wSum: Float = 0
                    var sR: Float = 0, sG: Float = 0, sB: Float = 0
                    for dy in -1...1 {
                        let ny = y + dy
                        guard ny >= 0, ny < h else { continue }
                        let wy: Float = (dy == 0) ? 2.0 : 1.0
                        for dx in -1...1 {
                            let nx = x + dx
                            guard nx >= 0, nx < w else { continue }
                            let nIdx = ny * w + nx
                            guard !otherMask[nIdx],
                                  resolvedEdge[nIdx] <= 0.35, resolvedText[nIdx] <= 0.35 else { continue }
                            let wx: Float = (dx == 0) ? 2.0 : 1.0
                            let wt = wx * wy
                            wSum += wt
                            // Clamp every 3x3 neighbor residual to <= 2.5x center residual so boundary smoothing
                            // is invariant to small targetMask expansions and never leaks core peaks outward.
                            let nMag = residualMag[nIdx]
                            let clampScale = nMag > 1e-6 ? min(Float(1.0), (2.5 * residualMag[idx]) / nMag) : 1.0
                            sR += wt * resR[nIdx] * clampScale
                            sG += wt * resG[nIdx] * clampScale
                            sB += wt * resB[nIdx] * clampScale
                        }
                    }
                    if wSum > 0 {
                        let inv = 1.0 / wSum
                        let mr = sR * inv
                        let mg = sG * inv
                        let mb = sB * inv
                        let ml = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
                        let mrms = sqrt((mr * mr + mg * mg + mb * mb) / 3.0)
                        smoothLumaRes[idx] = ml
                        smoothResMag[idx] = max(abs(ml), mrms)
                    } else {
                        smoothLumaRes[idx] = lumaRes[idx]
                        smoothResMag[idx] = residualMag[idx]
                    }
                }
            }

            // Track maximum residual of adjacent inner shell for monotonic decay guard beyond d > 1.5
            for shell in 1...maxShell {
                let dMax = min(maxRadius, Float(shell))
                let dMin = Float(shell - 1)
                var newlyAccepted: [Int] = []

                for y in 0..<h {
                    let row = y * w
                    for x in 0..<w {
                        let idx = row + x
                        guard !coreBool[idx], !otherMask[idx] else { continue }
                        let d = dist[idx]
                        guard d > dMin && d <= dMax else { continue }
                        let edgeLimit: Float = isSoftDefocus ? 0.22 : 0.35
                        guard resolvedEdge[idx] <= edgeLimit && resolvedText[idx] <= 0.35 else { continue }

                        // Require 8-connectivity to current refined core so growth stays connected to this defect
                        var maxInnerRes: Float = -1
                        var hasAcceptedNeighbor = false
                        for dy in -1...1 {
                            let ny = y + dy
                            guard ny >= 0, ny < h else { continue }
                            for dx in -1...1 where (dx != 0 || dy != 0) {
                                let nx = x + dx
                                guard nx >= 0, nx < w else { continue }
                                let nIdx = ny * w + nx
                                if coreBool[nIdx] {
                                    hasAcceptedNeighbor = true
                                    let innerVal = (dist[nIdx] <= 0.5) ? residualMag[nIdx] : smoothResMag[nIdx]
                                    if innerVal > maxInnerRes {
                                        maxInnerRes = innerVal
                                    }
                                }
                            }
                        }
                        guard hasAcceptedNeighbor else { continue }

                        let dl = smoothLumaRes[idx]
                        let rMag = smoothResMag[idx]
                        let rawDl = lumaRes[idx]
                        let samePolarity = (dl * coreSign) > 0.0
                        let chromaOnlyDominant = rMag > abs(dl) * 1.35 + 0.006

                        var accept = false
                        if rMag > residThresh && (samePolarity || chromaOnlyDominant) {
                            // Beyond immediate 1.5px skirt, enforce continuous monotonic radial decay so sharp edges
                            // and smooth shading ramps stop immediately while PSF / bokeh halos are captured.
                            if d <= 1.5 || rMag <= maxInnerRes * decayRatio + decayNoiseSlack {
                                accept = true
                            }
                        } else if allowUSMRing && d <= 2.5 {
                            // Capture 1-2px opposite-polarity USM sharpening halo bordering high-contrast cores
                            let oppRes = -coreSign * rawDl
                            if oppRes > usmThresh && oppRes <= 0.65 * peakCoreContrast {
                                accept = true
                            }
                        } else if useTangentMode && tanHasRef[idx] && d <= 2.2 {
                            // Along-tangent PSF skirt check for periodic FDM/brushed & near-edge surfaces
                            let tMag = tanResMag[idx]
                            let tSamePol = (tanLumaRes[idx] * coreSign) > 0.0
                            if tMag > tangentThresh && tSamePol {
                                if d <= 1.5 || tMag <= maxInnerRes * 0.96 + 0.008 {
                                    accept = true
                                }
                            }
                        }

                        if accept {
                            newlyAccepted.append(idx)
                        }
                    }
                }

                if newlyAccepted.isEmpty && shell >= 2 {
                    break
                }
                for idx in newlyAccepted {
                    coreBool[idx] = true
                    coreBitMask.set(idx % w, idx / w, true)
                    addedCount += 1
                }
            }
        }

        // Compute clean border reference luma to block outer feathering across unshielded studio borders.
        let borderRefLuma: Float
        if let cleanRingMeanLuma {
            borderRefLuma = cleanRingMeanLuma
        } else {
            var bSum: Double = 0
            var bCnt = 0
            for i in 0..<count where !coreBool[i] && !otherMask[i] && dist[i] >= 1.0 && dist[i] <= 3.0 && resolvedEdge[i] <= 0.35 && resolvedText[i] <= 0.35 {
                bSum += Double(luma[i])
                bCnt += 1
            }
            borderRefLuma = bCnt > 0 ? Float(bSum / Double(bCnt)) : 0.5
        }
        let borderLumaTol = max(0.06, 4.0 * bgSigma)

        // Smooth raised-cosine featherAlpha outside the refined core mask (strictly bounded, zero unconditional dark-ground bloat)
        let effectiveFRad: Float = fRad > 0.01
            ? min(fRad, 1.25) + min(4.0, 0.50 * excessBlur)
            : 0.0
        var featherAlpha = MaskProcessor.computeFeatherAlpha(coreMask: coreBitMask, featherRadius: effectiveFRad, mode: .cosine)

        // Strictly prevent added feathering from bleeding across structural edges, text shields, or sharp tonal steps
        for i in 0..<count where !coreBool[i] && featherAlpha[i] > 0.0 {
            if resolvedEdge[i] > 0.35 || resolvedText[i] > 0.35 || otherMask[i] || abs(luma[i] - borderRefLuma) > borderLumaTol {
                featherAlpha[i] = 0.0
            }
        }

        var binaryMask = coreBitMask
        if effectiveFRad > 0 {
            for y in 0..<h {
                let row = y * w
                for x in 0..<w where featherAlpha[row + x] > 0.0 {
                    binaryMask.set(x, y, true)
                }
            }
        }

        return HaloRefinementResult(
            rect: roi.rect,
            coreMask: coreBitMask,
            coreBoolMask: coreBool,
            binaryMask: binaryMask,
            featherAlpha: featherAlpha,
            backgroundSigma: bgSigma,
            addedHaloPixelCount: addedCount
        )
    }

    // MARK: - Clean-Annulus Local Plane & MAD Estimation

    private struct AnnulusPlaneFit {
        let bR: [Float]
        let bG: [Float]
        let bB: [Float]
        let sigmaBg: Float
    }

    private static func fitAnnulusBackgroundPlane(
        roi: PlanarFloatROI,
        luma: [Float],
        dist: [Float],
        coreMask: [Bool],
        otherMask: [Bool],
        edgeShield: [Float],
        textShield: [Float],
        innerRadius: Float,
        outerRadius: Float
    ) -> AnnulusPlaneFit {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        // Prefer annulus starting at innerRadius (>= 2.5, wider for defocused blobs) so PSF/USM halo doesn't bias B(x,y) or sigma_bg
        var samples: [Int] = []
        samples.reserveCapacity(min(count, 512))
        for i in 0..<count {
            if !coreMask[i] && !otherMask[i] && dist[i] >= innerRadius && dist[i] <= outerRadius
                && edgeShield[i] <= 0.50 && textShield[i] <= 0.50 {
                samples.append(i)
            }
        }

        if samples.count < 12 {
            samples.removeAll(keepingCapacity: true)
            for i in 0..<count {
                if !coreMask[i] && !otherMask[i] && dist[i] >= 1.5 && dist[i] <= max(outerRadius, 12.0)
                    && edgeShield[i] <= 0.55 {
                    samples.append(i)
                }
            }
        }

        if samples.count < 6 {
            samples.removeAll(keepingCapacity: true)
            for i in 0..<count where !coreMask[i] && !otherMask[i] {
                samples.append(i)
            }
        }

        guard !samples.isEmpty else {
            return AnnulusPlaneFit(bR: roi.red, bG: roi.green, bB: roi.blue, sigmaBg: 0.004)
        }

        // Compute sample centroid and min/max clamping envelope
        var meanX = 0.0
        var meanY = 0.0
        var minR: Float = 1.0, maxR: Float = 0.0
        var minG: Float = 1.0, maxG: Float = 0.0
        var minB: Float = 1.0, maxB: Float = 0.0
        for idx in samples {
            let x = idx % w
            let y = idx / w
            meanX += Double(x)
            meanY += Double(y)
            let rv = roi.red[idx], gv = roi.green[idx], bv = roi.blue[idx]
            if rv < minR { minR = rv }; if rv > maxR { maxR = rv }
            if gv < minG { minG = gv }; if gv > maxG { maxG = gv }
            if bv < minB { minB = bv }; if bv > maxB { maxB = bv }
        }
        meanX /= Double(samples.count)
        meanY /= Double(samples.count)

        let planeR = solveWeightedPlane(values: roi.red, samples: samples, width: w, meanX: meanX, meanY: meanY, luma: luma)
        let planeG = solveWeightedPlane(values: roi.green, samples: samples, width: w, meanX: meanX, meanY: meanY, luma: luma)
        let planeB = solveWeightedPlane(values: roi.blue, samples: samples, width: w, meanX: meanX, meanY: meanY, luma: luma)

        var bR = [Float](repeating: 0, count: count)
        var bG = [Float](repeating: 0, count: count)
        var bB = [Float](repeating: 0, count: count)

        let clampPad: Float = 0.06
        let rLo = max(0.0, minR - clampPad), rHi = min(1.0, maxR + clampPad)
        let gLo = max(0.0, minG - clampPad), gHi = min(1.0, maxG + clampPad)
        let bLo = max(0.0, minB - clampPad), bHi = min(1.0, maxB + clampPad)

        for y in 0..<h {
            let dy = Double(y) - meanY
            let row = y * w
            for x in 0..<w {
                let dx = Double(x) - meanX
                let idx = row + x
                let vr = Float(planeR.c0 + planeR.cx * dx + planeR.cy * dy)
                let vg = Float(planeG.c0 + planeG.cx * dx + planeG.cy * dy)
                let vb = Float(planeB.c0 + planeB.cx * dx + planeB.cy * dy)
                bR[idx] = min(max(vr, rLo), rHi)
                bG[idx] = min(max(vg, gLo), gHi)
                bB[idx] = min(max(vb, bLo), bHi)
            }
        }

        // Background MAD sigma_bg on clean-annulus luminance residuals
        var resVals = [Float]()
        resVals.reserveCapacity(samples.count)
        for idx in samples {
            let bl = 0.2126 * bR[idx] + 0.7152 * bG[idx] + 0.0722 * bB[idx]
            resVals.append(luma[idx] - bl)
        }
        resVals.sort()
        let med = resVals[resVals.count / 2]
        var absDevs = resVals.map { abs($0 - med) }
        absDevs.sort()
        let mad = absDevs[absDevs.count / 2]
        let sigmaBg = max(1.4826 * mad, 0.0005)

        return AnnulusPlaneFit(bR: bR, bG: bG, bB: bB, sigmaBg: sigmaBg)
    }

    private static func solveWeightedPlane(
        values: [Float],
        samples: [Int],
        width: Int,
        meanX: Double,
        meanY: Double,
        luma: [Float]
    ) -> (c0: Double, cx: Double, cy: Double) {
        var meanVal = 0.0
        for idx in samples {
            meanVal += Double(values[idx])
        }
        meanVal /= Double(samples.count)

        guard samples.count >= 12 else {
            return (meanVal, 0.0, 0.0)
        }

        // First OLS pass
        func fitPass(weights: [Double]) -> (c0: Double, cx: Double, cy: Double)? {
            var m00 = 0.0, m01 = 0.0, m02 = 0.0
            var m11 = 0.0, m12 = 0.0, m22 = 0.0
            var b0 = 0.0, b1 = 0.0, b2 = 0.0

            for (k, idx) in samples.enumerated() {
                let w = weights[k]
                let dx = Double(idx % width) - meanX
                let dy = Double(idx / width) - meanY
                let v = Double(values[idx])
                m00 += w
                m01 += w * dx
                m02 += w * dy
                m11 += w * dx * dx
                m12 += w * dx * dy
                m22 += w * dy * dy
                b0 += w * v
                b1 += w * dx * v
                b2 += w * dy * v
            }

            // Symmetric 3x3 determinant
            let c00 = m11 * m22 - m12 * m12
            let c01 = -(m01 * m22 - m02 * m12)
            let c02 = m01 * m12 - m02 * m11
            let det = m00 * c00 + m01 * c01 + m02 * c02
            guard abs(det) > 1e-9 else { return nil }

            let c11 = m00 * m22 - m02 * m02
            let c12 = -(m00 * m12 - m01 * m02)
            let c22 = m00 * m11 - m01 * m01

            let invDet = 1.0 / det
            let x0 = (c00 * b0 + c01 * b1 + c02 * b2) * invDet
            let x1 = (c01 * b0 + c11 * b1 + c12 * b2) * invDet
            let x2 = (c02 * b0 + c12 * b1 + c22 * b2) * invDet
            return (x0, x1, x2)
        }

        let unitWeights = [Double](repeating: 1.0, count: samples.count)
        guard let p1 = fitPass(weights: unitWeights) else {
            return (meanVal, 0.0, 0.0)
        }

        // One robust Huber reweighting pass to ignore unmasked outlier specks/fringes
        var residuals = [Double](repeating: 0, count: samples.count)
        var absRes = [Double](repeating: 0, count: samples.count)
        for (k, idx) in samples.enumerated() {
            let dx = Double(idx % width) - meanX
            let dy = Double(idx / width) - meanY
            let pred = p1.c0 + p1.cx * dx + p1.cy * dy
            let r = Double(values[idx]) - pred
            residuals[k] = r
            absRes[k] = abs(r)
        }
        absRes.sort()
        let huberDelta = max(2.0 * 1.4826 * absRes[absRes.count / 2], 0.005)
        var huberWeights = [Double](repeating: 1.0, count: samples.count)
        for k in 0..<samples.count {
            let ar = abs(residuals[k])
            if ar > huberDelta {
                huberWeights[k] = huberDelta / ar
            }
        }

        if let p2 = fitPass(weights: huberWeights) {
            // Sanity-check slope magnitude
            if hypot(p2.cx, p2.cy) <= 0.12 {
                return p2
            }
        }
        if hypot(p1.cx, p1.cy) <= 0.12 {
            return p1
        }
        return (meanVal, 0.0, 0.0)
    }
}
