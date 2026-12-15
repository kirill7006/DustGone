import Accelerate
import Foundation

/// Adaptive spine-aware inpainter for curved, wide, and shadow-rimmed hairs/lint.
///
/// - For hairs fitting cleanly within a single donor context (`max(maskW, maskH) <= 160`
///   and `maskCount <= 2200`), runs the locally optimal solver directly on the full ROI
///   (`FrequencySelectiveInpainter` near structural shields or periodic FDM/brushed substrates,
///   `PatchTextureInpainter` on matte/textured/defocused surfaces, `Harmonic` + `SensorNoiseModel`
///   on ultra-smooth gloss/glass) without multi-window averaging that attenuates HF phase.
/// - For mega-strands (`> 160 px`), partitions the ribbon by Voronoi nearest spine anchor into
///   `48x48` local sub-ROIs (preserving crisp donor texture per segment) and blends illumination
///   seamlessly via `PoissonBlender.seamlessHeal`.
/// Pixels outside `mask` remain 100% bit-identical to `roi`.
public enum RibbonHairInpainter: Sendable {

    public static func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        profile: MaterialProfile = .autoMaterial,
        annulusStats: (theta: Float, coherence: Float, highFreqStdDev: Float)? = nil,
        zoneLayerAngleDeg: Float? = nil,
        defectID: UUID? = nil,
        edgeShield: [Float]? = nil,
        textShield: [Float]? = nil
    ) -> PlanarFloatROI {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h
        guard w >= 5, h >= 5, mask.count == count else {
            return TeleaInpainter.inpaint(roi: roi, mask: mask)
        }

        var minX = w, maxX = -1, minY = h, maxY = -1
        var maskCount = 0
        for y in 0..<h {
            let row = y * w
            for x in 0..<w where mask[row + x] {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
                maskCount += 1
            }
        }
        guard maskCount > 0 else { return roi }

        let maskW = maxX - minX + 1
        let maskH = maxY - minY + 1
        let globalStats = annulusStats ?? ROIOps.analyzeAnnulus(roi: roi, mask: mask, annulusRadius: 12)
        let isPeriodicProfile = (
            profile == .fdmPrint ||
            profile == .fdmDark ||
            profile == .fdmLight ||
            profile == .brushedMetal ||
            zoneLayerAngleDeg != nil
        )

        // Direct full-ROI restoration preserves exact HF texture & periodic wave phase without overlap blurring.
        if max(maskW, maskH) <= 220 && maskCount <= 4000 {
            var out = solveLocalWindow(
                subROI: roi,
                subMask: mask,
                subEdge: edgeShield,
                subText: textShield,
                profile: profile,
                isPeriodicProfile: isPeriodicProfile,
                fallbackCoherence: globalStats.coherence,
                fallbackHFStd: globalStats.highFreqStdDev,
                seedOffset: defectID?.hashValue ?? 0,
                allowMultiScalePatch: true
            )
            for i in 0..<count where !mask[i] {
                out.red[i] = roi.red[i]
                out.green[i] = roi.green[i]
                out.blue[i] = roi.blue[i]
            }
            return out
        }

        // Mega-strand mode (> 160 px): Voronoi nearest-spine partitioning across overlapping 48x48 windows
        // + Poisson gradient-domain harmonization so long sweeping hairs track varying illumination smoothly.
        let anchors = extractSpineAnchors(mask: mask, width: w, height: h, spacing: 22.0)
        guard !anchors.isEmpty else {
            return PatchTextureInpainter.inpaint(roi: roi, mask: mask, patchRadius: 4, lowFreqSigma: 2.6, multiScale: true)
        }

        let estHalfThickness = max(2, min(8, Int(round(Float(maskCount) / max(10.0, 2.0 * hypot(Float(maskW), Float(maskH)))))))
        let halfWin = min(28, max(20, 18 + estHalfThickness))

        var donorR = roi.red
        var donorG = roi.green
        var donorB = roi.blue
        var bestDistSq = [Float](repeating: Float.greatestFiniteMagnitude, count: count)

        for (stepIdx, anchor) in anchors.enumerated() {
            let cx = Int(anchor.x.rounded())
            let cy = Int(anchor.y.rounded())
            let x0 = max(0, cx - halfWin)
            let y0 = max(0, cy - halfWin)
            let x1 = min(w, cx + halfWin)
            let y1 = min(h, cy + halfWin)
            let sw = x1 - x0
            let sh = y1 - y0
            guard sw >= 9, sh >= 9 else { continue }

            let subRect = PixelRect(x: roi.rect.x + x0, y: roi.rect.y + y0, width: sw, height: sh)
            let sCount = sw * sh
            var subR = [Float](repeating: 0, count: sCount)
            var subG = [Float](repeating: 0, count: sCount)
            var subB = [Float](repeating: 0, count: sCount)
            var subMask = [Bool](repeating: false, count: sCount)
            var subEdge: [Float]? = edgeShield != nil ? [Float](repeating: 0, count: sCount) : nil
            var subText: [Float]? = textShield != nil ? [Float](repeating: 0, count: sCount) : nil

            var localMaskCount = 0
            for sy in 0..<sh {
                let srcRow = (y0 + sy) * w + x0
                let dstRow = sy * sw
                for sx in 0..<sw {
                    let sIdx = dstRow + sx
                    let gIdx = srcRow + sx
                    subR[sIdx] = roi.red[gIdx]
                    subG[sIdx] = roi.green[gIdx]
                    subB[sIdx] = roi.blue[gIdx]
                    let m = mask[gIdx]
                    subMask[sIdx] = m
                    if m { localMaskCount += 1 }
                    if let es = edgeShield, gIdx < es.count { subEdge?[sIdx] = es[gIdx] }
                    if let ts = textShield, gIdx < ts.count { subText?[sIdx] = ts[gIdx] }
                }
            }
            guard localMaskCount > 0 else { continue }

            let subROI = PlanarFloatROI(rect: subRect, red: subR, green: subG, blue: subB)
            let subSolved = solveLocalWindow(
                subROI: subROI,
                subMask: subMask,
                subEdge: subEdge,
                subText: subText,
                profile: profile,
                isPeriodicProfile: isPeriodicProfile,
                fallbackCoherence: globalStats.coherence,
                fallbackHFStd: globalStats.highFreqStdDev,
                seedOffset: (defectID?.hashValue ?? 0) ^ (stepIdx &* 2654435761),
                allowMultiScalePatch: false
            )

            // Voronoi hard ownership: nearest spine anchor supplies donor pixels verbatim (zero HF averaging loss)
            for sy in 0..<sh {
                let dy = Float(y0 + sy) - anchor.y
                let srcRow = sy * sw
                let dstRow = (y0 + sy) * w + x0
                for sx in 0..<sw {
                    let sIdx = srcRow + sx
                    guard subMask[sIdx] else { continue }
                    let dx = Float(x0 + sx) - anchor.x
                    let d2 = dx * dx + dy * dy
                    let gIdx = dstRow + sx
                    if d2 < bestDistSq[gIdx] {
                        bestDistSq[gIdx] = d2
                        donorR[gIdx] = subSolved.red[sIdx]
                        donorG[gIdx] = subSolved.green[sIdx]
                        donorB[gIdx] = subSolved.blue[sIdx]
                    }
                }
            }
        }

        let donor = PlanarFloatROI(rect: roi.rect, red: donorR, green: donorG, blue: donorB)
        var healed = PoissonBlender.seamlessHeal(
            donor: donor,
            target: roi,
            coreMask: mask,
            mixedGradients: false,
            lambda: 0.02,
            maxIterations: 200,
            tolerance: 1e-5,
            clampMargin: 0.04
        )

        for i in 0..<count where !mask[i] {
            healed.red[i] = roi.red[i]
            healed.green[i] = roi.green[i]
            healed.blue[i] = roi.blue[i]
        }
        return healed
    }

    // MARK: - Local Window Solver Selection

    private static func solveLocalWindow(
        subROI: PlanarFloatROI,
        subMask: [Bool],
        subEdge: [Float]?,
        subText: [Float]?,
        profile: MaterialProfile,
        isPeriodicProfile: Bool,
        fallbackCoherence: Float,
        fallbackHFStd: Float,
        seedOffset: Int,
        allowMultiScalePatch: Bool
    ) -> PlanarFloatROI {
        let sw = subROI.rect.width
        let sh = subROI.rect.height
        let sCount = sw * sh

        var shieldNearMask = false
        if subEdge != nil || subText != nil {
            outer: for y in 0..<sh {
                let row = y * sw
                for x in 0..<sw where subMask[row + x] {
                    for dy in -2...2 {
                        let ny = min(max(y + dy, 0), sh - 1)
                        let nRow = ny * sw
                        for dx in -2...2 {
                            let nx = min(max(x + dx, 0), sw - 1)
                            let nIdx = nRow + nx
                            if !subMask[nIdx] {
                                if let es = subEdge, es[nIdx] >= 0.42 { shieldNearMask = true; break outer }
                                if let ts = subText, ts[nIdx] >= 0.40 { shieldNearMask = true; break outer }
                            }
                        }
                    }
                }
            }
        }

        let localStats = ROIOps.analyzeAnnulus(roi: subROI, mask: subMask, annulusRadius: 10)
        let coh = localStats.coherence > 0.01 ? localStats.coherence : fallbackCoherence
        let hfStd = localStats.highFreqStdDev > 0.0001 ? localStats.highFreqStdDev : fallbackHFStd

        if isPeriodicProfile || shieldNearMask || (profile == .autoMaterial && coh >= 0.68 && hfStd > 0.0025) {
            return FrequencySelectiveInpainter.inpaint(
                roi: subROI,
                mask: subMask,
                edgeShield: subEdge,
                textShield: subText
            )
        }

        if profile == .glassDisplay && hfStd <= 0.003 {
            let harm = HarmonicInpainter.inpaint(
                roi: subROI,
                mask: subMask,
                maxIterations: 320,
                tolerance: 1e-6,
                useBiharmonicRefinement: true
            )
            let noiseModel = SensorNoiseModel.fit(roi: subROI, mask: subMask, annulusRadius: 10)
            if noiseModel.stdDev(atIntensity: 0.5) > 0.001 {
                let seed = UInt64(bitPattern: Int64(subROI.rect.x &* 73856093 ^ subROI.rect.y &* 19349663 ^ seedOffset))
                return SensorNoiseModel.synthesizeDeficitNoise(restored: harm, mask: subMask, model: noiseModel, seed: seed)
            }
            return harm
        }

        var restored = PatchTextureInpainter.inpaint(
            roi: subROI,
            mask: subMask,
            patchRadius: 4,
            lowFreqSigma: 2.6,
            multiScale: allowMultiScalePatch
        )
        for i in 0..<sCount where !subMask[i] {
            restored.red[i] = subROI.red[i]
            restored.green[i] = subROI.green[i]
            restored.blue[i] = subROI.blue[i]
        }
        return restored
    }

    // MARK: - Spine Anchor Extraction

    private static func extractSpineAnchors(
        mask: [Bool],
        width: Int,
        height: Int,
        spacing: Float
    ) -> [MaskPoint] {
        var pts: [MaskPoint] = []
        pts.reserveCapacity(128)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width where mask[row + x] {
                pts.append(MaskPoint(x: Float(x), y: Float(y)))
            }
        }
        guard pts.count >= 2 else { return pts }

        var anchors: [MaskPoint] = []
        anchors.reserveCapacity(max(4, Int(Float(pts.count) / spacing)))

        var mx: Float = 0, my: Float = 0
        for p in pts { mx += p.x; my += p.y }
        mx /= Float(pts.count)
        my /= Float(pts.count)
        var startIdx = 0
        var maxDistSq: Float = -1
        for (i, p) in pts.enumerated() {
            let d2 = (p.x - mx) * (p.x - mx) + (p.y - my) * (p.y - my)
            if d2 > maxDistSq {
                maxDistSq = d2
                startIdx = i
            }
        }
        anchors.append(pts[startIdx])

        var minDistSq = [Float](repeating: Float.greatestFiniteMagnitude, count: pts.count)
        let thresholdSq = spacing * spacing

        while anchors.count < 64 {
            let last = anchors[anchors.count - 1]
            var farthestIdx = -1
            var farthestDistSq: Float = -1
            for i in 0..<pts.count {
                let dx = pts[i].x - last.x
                let dy = pts[i].y - last.y
                let d2 = dx * dx + dy * dy
                if d2 < minDistSq[i] {
                    minDistSq[i] = d2
                }
                if minDistSq[i] > farthestDistSq {
                    farthestDistSq = minDistSq[i]
                    farthestIdx = i
                }
            }
            if farthestIdx < 0 || farthestDistSq < thresholdSq {
                break
            }
            anchors.append(pts[farthestIdx])
        }

        return anchors
    }
}
