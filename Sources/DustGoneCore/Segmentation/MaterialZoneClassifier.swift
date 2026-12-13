import Foundation

/// Automatically partitions an image (or isolated subject zone) into material-specific
/// `RetouchZone`s (`.materialGlass`, `.materialFDM`, `.materialPlastic`, plus `.metal` and
/// `.brushedMetal` overrides for `.autoMaterial` dispatch) and automatic `.protect`
/// digit/label zones inside glass/display panels.
public enum MaterialZoneClassifier: Sendable {

    public static let defaultMaxAnalysisDimension = 1024

    public static func classifyZones(
        in buffer: ImageBuffer16,
        subjectZone: RetouchZone? = nil,
        maxDimension: Int = defaultMaxAnalysisDimension,
        startingOrder: Int = 100
    ) throws -> [RetouchZone] {
        try Task.checkCancellation()
        guard buffer.width >= 16, buffer.height >= 16 else { return [] }

        let analysisRect: PixelRect
        if let subject = subjectZone, !subject.inverted, !subject.rect.isEmpty {
            analysisRect = subject.rect.clamped(toWidth: buffer.width, height: buffer.height)
        } else {
            analysisRect = PixelRect(x: 0, y: 0, width: buffer.width, height: buffer.height)
        }
        guard analysisRect.width >= 16, analysisRect.height >= 16 else { return [] }

        let maxDim = max(analysisRect.width, analysisRect.height)
        let scale = maxDim > maxDimension ? Float(maxDimension) / Float(maxDim) : 1.0
        let gridW = max(16, Int((Float(analysisRect.width) * scale).rounded()))
        let gridH = max(16, Int((Float(analysisRect.height) * scale).rounded()))
        let count = gridW * gridH

        var luma = [Float](repeating: 0, count: count)
        var chroma = [Float](repeating: 0, count: count)
        var insideSubject = [UInt8](repeating: 1, count: count)
        let inv65535: Float = 1.0 / 65535.0

        buffer.pixels.withUnsafeBufferPointer { pxPtr in
            guard let px = pxPtr.baseAddress else { return }
            for gy in 0..<gridH {
                let sy = min(buffer.height - 1, analysisRect.y + (gy * analysisRect.height) / gridH)
                let srcRow = sy * buffer.width
                let dstRow = gy * gridW
                for gx in 0..<gridW {
                    let sx = min(buffer.width - 1, analysisRect.x + (gx * analysisRect.width) / gridW)
                    let idx = dstRow + gx
                    if let subject = subjectZone, !subject.contains(x: sx, y: sy) {
                        insideSubject[idx] = 0
                    }
                    let idx3 = (srcRow + sx) * 3
                    let r = Float(px[idx3]) * inv65535
                    let g = Float(px[idx3 + 1]) * inv65535
                    let b = Float(px[idx3 + 2]) * inv65535
                    luma[idx] = 0.2126 * r + 0.7152 * g + 0.0722 * b
                    chroma[idx] = max(r, max(g, b)) - min(r, min(g, b))
                }
            }
        }

        let subjectPixels = insideSubject.reduce(0) { $0 + Int($1) }
        guard subjectPixels >= 64 else { return [] }

        try Task.checkCancellation()

        // Local statistics on the working grid.
        let meanL = boxBlur(luma, width: gridW, height: gridH, radius: 5)
        let bgMeanL = boxBlur(luma, width: gridW, height: gridH, radius: 16)
        var lumaSq = [Float](repeating: 0, count: count)
        for i in 0..<count { lumaSq[i] = luma[i] * luma[i] }
        let meanL2 = boxBlur(lumaSq, width: gridW, height: gridH, radius: 5)
        var localStd = [Float](repeating: 0, count: count)
        for i in 0..<count {
            localStd[i] = sqrt(max(0.0, meanL2[i] - meanL[i] * meanL[i]))
        }
        let meanChroma = boxBlur(chroma, width: gridW, height: gridH, radius: 5)

        // Gradients & structure tensor for periodic FDM layer coherence + dominant angle.
        let (gx, gy, gradMag) = sobelGradients(luma, width: gridW, height: gridH)
        var jxxRaw = [Float](repeating: 0, count: count)
        var jxyRaw = [Float](repeating: 0, count: count)
        var jyyRaw = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let dx = gx[i]
            let dy = gy[i]
            // Suppress hard outer step edges so bevels do not masquerade as FDM striations.
            let g2 = dx * dx + dy * dy
            let w: Float = g2 > 0.008 ? 0.0 : 1.0
            jxxRaw[i] = dx * dx * w
            jxyRaw[i] = dx * dy * w
            jyyRaw[i] = dy * dy * w
        }
        let jxx = boxBlur(jxxRaw, width: gridW, height: gridH, radius: 7)
        let jxy = boxBlur(jxyRaw, width: gridW, height: gridH, radius: 7)
        let jyy = boxBlur(jyyRaw, width: gridW, height: gridH, radius: 7)

        var coherence = [Float](repeating: 0, count: count)
        var energy = [Float](repeating: 0, count: count)
        var ridgeAngleDeg = [Float](repeating: 0, count: count)
        for i in 0..<count {
            let a = jxx[i]
            let b = jxy[i]
            let c = jyy[i]
            let tr = a + c
            energy[i] = tr
            if tr > 1e-7 {
                let diff = a - c
                let disc = sqrt(diff * diff + 4.0 * b * b)
                let lPlus = 0.5 * (tr + disc)
                let lMinus = 0.5 * (tr - disc)
                let ratio = (lPlus - lMinus) / tr
                coherence[i] = ratio * ratio
                // Ridge tangent is perpendicular to dominant gradient direction.
                let thetaGrad = 0.5 * atan2(2.0 * b, diff)
                var deg = (-thetaGrad) * (180.0 / Float.pi) + 90.0
                while deg > 90.0 { deg -= 180.0 }
                while deg <= -90.0 { deg += 180.0 }
                ridgeAngleDeg[i] = deg
            }
        }

        // Compute inward chamfer safety margin (~14 full-res px from outer subject boundary)
        // for .materialFDM and .materialPlastic when subjectZone is provided.
        var interiorFromSubject = insideSubject
        if subjectZone != nil && min(analysisRect.width, analysisRect.height) >= 128 {
            let baseMargin: Float = min(analysisRect.width, analysisRect.height) >= 256 ? 14.0 : 10.0
            let marginGrid = max(1, Int((baseMargin * scale).rounded()))
            erodeFromZeros(&interiorFromSubject, width: gridW, height: gridH, radius: marginGrid)
        }

        // 1. Detect dark glossy OLED/glass AND passive reflective monochrome LCD panels FIRST.
        var glassGrid = [UInt8](repeating: 0, count: count)
        var strokeInd = [Float](repeating: 0, count: count)
        for i in 0..<count where insideSubject[i] != 0 {
            if meanL[i] <= 0.30 && meanChroma[i] <= 0.11 && localStd[i] <= 0.045 && coherence[i] < 0.48 {
                glassGrid[i] = 1
            }
            if gradMag[i] >= 0.028 && abs(luma[i] - bgMeanL[i]) >= 0.075 && meanChroma[i] <= 0.24 && coherence[i] < 0.44 {
                strokeInd[i] = 1.0
            }
        }

        // Passive reflective / olive-gray LCD panels (e.g. hygrometer displays with dark digits)
        // contain dense multi-character stroke clusters inside a smooth-to-fine low-coherence panel.
        let strokeDensity = boxBlur(strokeInd, width: gridW, height: gridH, radius: 18)
        var lcdCluster = [UInt8](repeating: 0, count: count)
        var lcdUniform = [UInt8](repeating: 0, count: count)
        for i in 0..<count where insideSubject[i] != 0 {
            let maxAllowedStd: Float = strokeDensity[i] >= 0.030 ? 0.145 : 0.085
            if coherence[i] < 0.44 && meanChroma[i] <= 0.22 && localStd[i] <= maxAllowedStd {
                lcdUniform[i] = 1
                if strokeDensity[i] >= 0.034 {
                    lcdCluster[i] = 1
                }
            }
        }
        // Grow from confirmed digit clusters across contiguous uniform LCD background.
        let lcdGrown = growConnectedMask(
            seeds: lcdCluster,
            domain: lcdUniform,
            bgLuma: bgMeanL,
            width: gridW,
            height: gridH,
            maxLumaDrift: 0.18
        )
        for i in 0..<count where lcdGrown[i] != 0 {
            glassGrid[i] = 1
        }

        // Close small gaps & fill enclosed LCD digits inside the glass display panel.
        morphClose(&glassGrid, width: gridW, height: gridH, iterations: 3)
        let minGlassPixels = max(64, Int(Float(subjectPixels) * 0.015))
        keepLargeComponents(&glassGrid, width: gridW, height: gridH, minArea: minGlassPixels)
        fillEnclosedHolesInMask(&glassGrid, width: gridW, height: gridH, maxHolePixels: max(32, subjectPixels / 4))
        for i in 0..<count where insideSubject[i] == 0 {
            glassGrid[i] = 0
        }

        // Carve out internal high-contrast LCD digits / icons / text inside glass as `.protect`.
        var glassDigitProtectGrid = [UInt8](repeating: 0, count: count)
        if glassGrid.contains(where: { $0 != 0 }) {
            // Compute local glass background luminance ignoring dark/bright stroke outliers.
            let localGlassBg = computeMaskedLocalBackground(luma: luma, mask: glassGrid, width: gridW, height: gridH, radius: 22)
            var rawDigits = [UInt8](repeating: 0, count: count)
            for y in 1..<(gridH - 1) {
                let row = y * gridW
                for x in 1..<(gridW - 1) {
                    let i = row + x
                    guard glassGrid[i] != 0 else { continue }
                    let bgL = localGlassBg[i]
                    let darkDelta = bgL - luma[i]
                    let brightDelta = luma[i] - bgL
                    // Dark passive LCD digits/icons OR bright active OLED/LED segments
                    if darkDelta >= 0.065
                        || (darkDelta >= 0.042 && gradMag[i] >= 0.020)
                        || (brightDelta >= 0.11 && (gradMag[i] >= 0.020 || localStd[i] >= 0.035)) {
                        rawDigits[i] = 1
                    }
                }
            }
            // Only protect connected digit/icon clusters (area >= 3 grid px), keeping isolated 1-2px dust specks detectable.
            keepLargeComponents(&rawDigits, width: gridW, height: gridH, minArea: 3)
            let digitDilateRadius = max(2, Int((7.5 * scale).rounded()))
            dilateBinary(&rawDigits, into: &glassDigitProtectGrid, width: gridW, height: gridH, radius: digitDilateRadius)
            for i in 0..<count where glassGrid[i] == 0 {
                glassDigitProtectGrid[i] = 0
            }
        }

        // Safety buffer around glass/LCD so metal/brushedMetal never steal LCD borders or digits.
        var glassSafetyGrid = [UInt8](repeating: 0, count: count)
        if glassGrid.contains(where: { $0 != 0 }) {
            let safetyRad = max(2, Int((8.0 * scale).rounded()))
            dilateBinary(&glassGrid, into: &glassSafetyGrid, width: gridW, height: gridH, radius: safetyRad)
        }

        // 2. Detect periodic FDM 3D-print surfaces vs fine brushed metal (inside chamfer-trimmed interior).
        let smoothLuma2 = boxBlur(luma, width: gridW, height: gridH, radius: 2)
        let (gxMed, gyMed, _) = sobelGradients(smoothLuma2, width: gridW, height: gridH)
        var fineE = [Float](repeating: 0, count: count)
        var medE = [Float](repeating: 0, count: count)
        for i in 0..<count {
            fineE[i] = gx[i] * gx[i] + gy[i] * gy[i]
            medE[i] = gxMed[i] * gxMed[i] + gyMed[i] * gyMed[i]
        }
        let fineEMean = boxBlur(fineE, width: gridW, height: gridH, radius: 7)
        let medEMean = boxBlur(medE, width: gridW, height: gridH, radius: 7)

        // Local luminance range over radius 24 captures broad metallic sheen gradients
        let minL24 = MorphologyEngine.erode(luma, width: gridW, height: gridH, radius: 18, usePyramidForLargeRadii: false)
        let maxL24 = MorphologyEngine.dilate(luma, width: gridW, height: gridH, radius: 18, usePyramidForLargeRadii: false)

        var fdmGrid = [UInt8](repeating: 0, count: count)
        var brushedMetalGrid = [UInt8](repeating: 0, count: count)
        let minAnisoEnergy: Float = 0.000018
        for i in 0..<count where interiorFromSubject[i] != 0 && glassGrid[i] == 0 {
            if coherence[i] >= 0.42 && energy[i] >= minAnisoEnergy {
                let periodRatio = medEMean[i] / max(fineEMean[i], 1e-7)
                let lRange = maxL24[i] - minL24[i]
                let isMetallicBrushed = glassSafetyGrid[i] == 0
                    && strokeDensity[i] < 0.020
                    && meanChroma[i] <= 0.10
                    && coherence[i] >= 0.46
                    && (periodRatio < 0.24 || (lRange >= 0.30 && maxL24[i] >= 0.70 && periodRatio < 0.36))
                if isMetallicBrushed {
                    brushedMetalGrid[i] = 1
                } else {
                    fdmGrid[i] = 1
                }
            }
        }
        morphClose(&fdmGrid, width: gridW, height: gridH, iterations: 1)
        morphClose(&brushedMetalGrid, width: gridW, height: gridH, iterations: 1)
        let minFDMPixels = max(64, Int(Float(subjectPixels) * 0.02))
        keepLargeComponents(&fdmGrid, width: gridW, height: gridH, minArea: minFDMPixels)
        keepLargeComponents(&brushedMetalGrid, width: gridW, height: gridH, minArea: minFDMPixels)
        for i in 0..<count where glassGrid[i] != 0 || interiorFromSubject[i] == 0 {
            fdmGrid[i] = 0
            brushedMetalGrid[i] = 0
        }
        for i in 0..<count where glassSafetyGrid[i] != 0 || fdmGrid[i] != 0 {
            brushedMetalGrid[i] = 0
        }

        // 3. Detect smooth / anodized metal vs molded plastic in remaining interior pixels.
        var metalGrid = [UInt8](repeating: 0, count: count)
        var plasticGrid = [UInt8](repeating: 0, count: count)
        for i in 0..<count where interiorFromSubject[i] != 0 && glassGrid[i] == 0 && fdmGrid[i] == 0 && brushedMetalGrid[i] == 0 {
            let lRange = maxL24[i] - minL24[i]
            let isAnodizedMetal = glassSafetyGrid[i] == 0
                && strokeDensity[i] < 0.015
                && meanChroma[i] <= 0.08
                && localStd[i] >= 0.006 && localStd[i] <= 0.058
                && ((lRange >= 0.30 && maxL24[i] >= 0.70) || (meanL[i] >= 0.35 && meanL[i] <= 0.78 && lRange >= 0.24))
            if isAnodizedMetal {
                metalGrid[i] = 1
            } else {
                plasticGrid[i] = 1
            }
        }
        let minPlasticPixels = max(64, Int(Float(subjectPixels) * 0.015))
        keepLargeComponents(&metalGrid, width: gridW, height: gridH, minArea: minPlasticPixels)
        keepLargeComponents(&plasticGrid, width: gridW, height: gridH, minArea: minPlasticPixels)

        // Build RetouchZone outputs, strictly clipped to subjectZone when provided.
        var zones: [RetouchZone] = []
        var nextOrder = startingOrder

        if let fdmZone = buildZone(
            gridMask: fdmGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .materialFDM,
            name: "FDM Surface",
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(fdmZone)
            nextOrder += 1
        }

        if let brushedZone = buildZone(
            gridMask: brushedMetalGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .materialFDM,
            name: "Brushed Metal",
            explicitMaterialOverride: .brushedMetal,
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(brushedZone)
            nextOrder += 1
        }

        if let metalZone = buildZone(
            gridMask: metalGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .materialPlastic,
            name: "Anodized Metal",
            explicitMaterialOverride: .metal,
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(metalZone)
            nextOrder += 1
        }

        if let plasticZone = buildZone(
            gridMask: plasticGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .materialPlastic,
            name: "Plastic Housing",
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(plasticZone)
            nextOrder += 1
        }

        if let glassZone = buildZone(
            gridMask: glassGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .materialGlass,
            name: "Glass / Display",
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(glassZone)
            nextOrder += 1
        }

        if let digitProtectZone = buildZone(
            gridMask: glassDigitProtectGrid,
            gridW: gridW,
            gridH: gridH,
            analysisRect: analysisRect,
            bufferWidth: buffer.width,
            bufferHeight: buffer.height,
            subjectZone: subjectZone,
            kind: .protect,
            name: "Display Digits Protect",
            order: nextOrder,
            luma: luma,
            coherence: coherence,
            ridgeAngleDeg: ridgeAngleDeg
        ) {
            zones.append(digitProtectZone)
        }

        return zones
    }

    // MARK: - Zone Construction

    private static func buildZone(
        gridMask: [UInt8],
        gridW: Int,
        gridH: Int,
        analysisRect: PixelRect,
        bufferWidth: Int,
        bufferHeight: Int,
        subjectZone: RetouchZone?,
        kind: ZoneKind,
        name: String,
        explicitMaterialOverride: MaterialProfile? = nil,
        order: Int,
        luma: [Float],
        coherence: [Float],
        ridgeAngleDeg: [Float]
    ) -> RetouchZone? {
        var minGX = gridW
        var minGY = gridH
        var maxGX = -1
        var maxGY = -1
        var lumaSamples = [Float]()
        var angleHist = [Float](repeating: 0, count: 180)
        var cohSum: Float = 0
        var pxCount = 0

        for y in 0..<gridH {
            let row = y * gridW
            for x in 0..<gridW where gridMask[row + x] != 0 {
                let idx = row + x
                if x < minGX { minGX = x }
                if x > maxGX { maxGX = x }
                if y < minGY { minGY = y }
                if y > maxGY { maxGY = y }
                lumaSamples.append(luma[idx])
                cohSum += coherence[idx]
                pxCount += 1

                if kind == .materialFDM {
                    var deg = Int(ridgeAngleDeg[idx].rounded())
                    if deg < -90 { deg += 180 }
                    if deg >= 90 { deg -= 180 }
                    let bin = min(179, max(0, deg + 90))
                    angleHist[bin] += coherence[idx]
                }
            }
        }
        guard pxCount >= 6, maxGX >= minGX, maxGY >= minGY else { return nil }

        let scaleX = Float(analysisRect.width) / Float(gridW)
        let scaleY = Float(analysisRect.height) / Float(gridH)
        let pad = max(1, Int(ceil(max(scaleX, scaleY))))
        let targetRect = PixelRect(
            x: analysisRect.x + Int(floor(Float(minGX) * scaleX)) - pad,
            y: analysisRect.y + Int(floor(Float(minGY) * scaleY)) - pad,
            width: Int(ceil(Float(maxGX - minGX + 1) * scaleX)) + pad * 2,
            height: Int(ceil(Float(maxGY - minGY + 1) * scaleY)) + pad * 2
        ).clamped(toWidth: bufferWidth, height: bufferHeight)
        guard !targetRect.isEmpty else { return nil }

        var localMask = BitMask(width: targetRect.width, height: targetRect.height)
        let invScaleX = Float(gridW) / Float(analysisRect.width)
        let invScaleY = Float(gridH) / Float(analysisRect.height)
        for ly in 0..<targetRect.height {
            let globalY = targetRect.y + ly
            let gy = min(gridH - 1, max(0, Int((Float(globalY - analysisRect.y) + 0.5) * invScaleY)))
            let gRow = gy * gridW
            for lx in 0..<targetRect.width {
                let globalX = targetRect.x + lx
                if let subject = subjectZone, !subject.contains(x: globalX, y: globalY) {
                    continue
                }
                let gx = min(gridW - 1, max(0, Int((Float(globalX - analysisRect.x) + 0.5) * invScaleX)))
                if gridMask[gRow + gx] != 0 {
                    localMask.set(lx, ly, true)
                }
            }
        }

        lumaSamples.sort()
        let medianL = lumaSamples[lumaSamples.count / 2]
        let p98L = lumaSamples[min(lumaSamples.count - 1, Int(Float(lumaSamples.count - 1) * 0.98))]

        let materialOverride: MaterialProfile?
        let dominantAngle: Float?
        switch kind {
        case .materialFDM:
            materialOverride = explicitMaterialOverride ?? (medianL < 0.42 ? .fdmDark : .fdmLight)
            var bestBin = 90
            var bestWeight: Float = -1
            for b in 0..<180 where angleHist[b] > bestWeight {
                bestWeight = angleHist[b]
                bestBin = b
            }
            dominantAngle = Float(bestBin - 90)
        case .materialPlastic:
            materialOverride = explicitMaterialOverride ?? (p98L > 0.88 ? .glossyPlastic : .mattePlastic)
            dominantAngle = nil
        case .materialGlass:
            materialOverride = explicitMaterialOverride ?? .glassDisplay
            dominantAngle = nil
        default:
            materialOverride = explicitMaterialOverride
            dominantAngle = nil
        }

        let avgCoh = cohSum / Float(max(1, pxCount))
        let confidence: Float = kind == .materialFDM ? min(1.0, max(0.5, avgCoh)) : 0.85

        var zone = RetouchZone(
            rect: targetRect,
            mask: localMask,
            kind: kind,
            name: name,
            materialOverride: materialOverride,
            enabled: true,
            inverted: false,
            featherPx: kind == .protect ? 1.0 : 2.0,
            order: order,
            dominantAngleDeg: dominantAngle,
            confidence: confidence
        )
        zone.compactToMaskBounds()
        guard !zone.rect.isEmpty, !zone.mask.isEmpty else { return nil }
        return zone
    }

    // MARK: - Grid Filters & Morphology

    private static func growConnectedMask(
        seeds: [UInt8],
        domain: [UInt8],
        bgLuma: [Float],
        width: Int,
        height: Int,
        maxLumaDrift: Float
    ) -> [UInt8] {
        let count = width * height
        var out = [UInt8](repeating: 0, count: count)
        var queue = [Int]()
        var seedRefLuma = [Float](repeating: 0, count: count)
        for i in 0..<count where seeds[i] != 0 && domain[i] != 0 {
            out[i] = 1
            seedRefLuma[i] = bgLuma[i]
            queue.append(i)
        }
        var head = 0
        while head < queue.count {
            let idx = queue[head]
            head += 1
            let x = idx % width
            let y = idx / width
            let refL = seedRefLuma[idx]

            func tryPush(_ nIdx: Int) {
                if domain[nIdx] != 0 && out[nIdx] == 0 && abs(bgLuma[nIdx] - refL) <= maxLumaDrift {
                    out[nIdx] = 1
                    seedRefLuma[nIdx] = refL
                    queue.append(nIdx)
                }
            }
            if x > 0 { tryPush(idx - 1) }
            if x + 1 < width { tryPush(idx + 1) }
            if y > 0 { tryPush(idx - width) }
            if y + 1 < height { tryPush(idx + width) }
        }
        return out
    }

    private static func computeMaskedLocalBackground(
        luma: [Float],
        mask: [UInt8],
        width: Int,
        height: Int,
        radius: Int
    ) -> [Float] {
        let count = width * height
        var num = [Float](repeating: 0, count: count)
        var den = [Float](repeating: 0, count: count)
        for i in 0..<count where mask[i] != 0 {
            num[i] = luma[i]
            den[i] = 1.0
        }
        let blurNum = boxBlur(num, width: width, height: height, radius: radius)
        let blurDen = boxBlur(den, width: width, height: height, radius: radius)
        var out = luma
        for i in 0..<count where mask[i] != 0 && blurDen[i] > 1e-4 {
            out[i] = blurNum[i] / blurDen[i]
        }
        return out
    }

    private static func erodeFromZeros(_ mask: inout [UInt8], width: Int, height: Int, radius: Int) {
        guard radius > 0, width > 0, height > 0 else { return }
        let src = mask
        for y in 0..<height {
            let y0 = max(0, y - radius)
            let y1 = min(height - 1, y + radius)
            let row = y * width
            for x in 0..<width where src[row + x] != 0 {
                let x0 = max(0, x - radius)
                let x1 = min(width - 1, x + radius)
                var hasZero = false
                outer: for ny in y0...y1 {
                    let nRow = ny * width
                    for nx in x0...x1 {
                        if src[nRow + nx] == 0 {
                            hasZero = true
                            break outer
                        }
                    }
                }
                if hasZero {
                    mask[row + x] = 0
                }
            }
        }
    }

    private static func boxBlur(_ src: [Float], width: Int, height: Int, radius: Int) -> [Float] {
        guard width > 0, height > 0, radius > 0 else { return src }
        let count = width * height
        var horiz = [Float](repeating: 0, count: count)
        var out = [Float](repeating: 0, count: count)

        for y in 0..<height {
            let row = y * width
            var sum: Float = 0
            var winCount = 0
            for x in 0...min(width - 1, radius) {
                sum += src[row + x]
                winCount += 1
            }
            for x in 0..<width {
                horiz[row + x] = sum / Float(max(1, winCount))
                let addX = x + radius + 1
                let remX = x - radius
                if addX < width {
                    sum += src[row + addX]
                    winCount += 1
                }
                if remX >= 0 {
                    sum -= src[row + remX]
                    winCount -= 1
                }
            }
        }

        for x in 0..<width {
            var sum: Float = 0
            var winCount = 0
            for y in 0...min(height - 1, radius) {
                sum += horiz[y * width + x]
                winCount += 1
            }
            for y in 0..<height {
                out[y * width + x] = sum / Float(max(1, winCount))
                let addY = y + radius + 1
                let remY = y - radius
                if addY < height {
                    sum += horiz[addY * width + x]
                    winCount += 1
                }
                if remY >= 0 {
                    sum -= horiz[remY * width + x]
                    winCount -= 1
                }
            }
        }
        return out
    }

    private static func sobelGradients(
        _ src: [Float],
        width: Int,
        height: Int
    ) -> (gx: [Float], gy: [Float], mag: [Float]) {
        let count = width * height
        var gx = [Float](repeating: 0, count: count)
        var gy = [Float](repeating: 0, count: count)
        var mag = [Float](repeating: 0, count: count)
        for y in 1..<(height - 1) {
            let ym = (y - 1) * width
            let yc = y * width
            let yp = (y + 1) * width
            for x in 1..<(width - 1) {
                let dx = ((src[ym + x + 1] - src[ym + x - 1])
                          + 2.0 * (src[yc + x + 1] - src[yc + x - 1])
                          + (src[yp + x + 1] - src[yp + x - 1])) * 0.125
                let dy = ((src[yp + x - 1] - src[ym + x - 1])
                          + 2.0 * (src[yp + x] - src[ym + x])
                          + (src[yp + x + 1] - src[ym + x + 1])) * 0.125
                let idx = yc + x
                gx[idx] = dx
                gy[idx] = dy
                mag[idx] = hypot(dx, dy)
            }
        }
        return (gx, gy, mag)
    }

    private static func morphClose(_ mask: inout [UInt8], width: Int, height: Int, iterations: Int) {
        guard iterations > 0 else { return }
        var tmp = [UInt8](repeating: 0, count: width * height)
        for _ in 0..<iterations {
            dilateBinary(&mask, into: &tmp, width: width, height: height, radius: 1)
            mask = tmp
        }
        for _ in 0..<iterations {
            erodeBinary(&mask, into: &tmp, width: width, height: height, radius: 1)
            mask = tmp
        }
    }

    private static func dilateBinary(_ src: inout [UInt8], into dst: inout [UInt8], width: Int, height: Int, radius: Int) {
        let count = width * height
        if dst.count != count { dst = [UInt8](repeating: 0, count: count) }
        for i in 0..<count { dst[i] = 0 }
        for y in 0..<height {
            let y0 = max(0, y - radius)
            let y1 = min(height - 1, y + radius)
            for x in 0..<width where src[y * width + x] != 0 {
                let x0 = max(0, x - radius)
                let x1 = min(width - 1, x + radius)
                for ny in y0...y1 {
                    let row = ny * width
                    for nx in x0...x1 {
                        dst[row + nx] = 1
                    }
                }
            }
        }
    }

    private static func erodeBinary(_ src: inout [UInt8], into dst: inout [UInt8], width: Int, height: Int, radius: Int) {
        let count = width * height
        if dst.count != count { dst = [UInt8](repeating: 0, count: count) }
        for y in 0..<height {
            let y0 = max(0, y - radius)
            let y1 = min(height - 1, y + radius)
            for x in 0..<width {
                let x0 = max(0, x - radius)
                let x1 = min(width - 1, x + radius)
                var allSet: UInt8 = 1
                outer: for ny in y0...y1 {
                    let row = ny * width
                    for nx in x0...x1 {
                        if src[row + nx] == 0 {
                            allSet = 0
                            break outer
                        }
                    }
                }
                dst[y * width + x] = allSet
            }
        }
    }

    private static func keepLargeComponents(_ mask: inout [UInt8], width: Int, height: Int, minArea: Int) {
        let count = width * height
        var visited = [UInt8](repeating: 0, count: count)
        var queue = [Int]()
        var component = [Int]()
        for start in 0..<count where mask[start] != 0 && visited[start] == 0 {
            queue.removeAll(keepingCapacity: true)
            component.removeAll(keepingCapacity: true)
            visited[start] = 1
            queue.append(start)
            var head = 0
            while head < queue.count {
                let idx = queue[head]
                head += 1
                component.append(idx)
                let x = idx % width
                let y = idx / width
                if x > 0 && mask[idx - 1] != 0 && visited[idx - 1] == 0 { visited[idx - 1] = 1; queue.append(idx - 1) }
                if x + 1 < width && mask[idx + 1] != 0 && visited[idx + 1] == 0 { visited[idx + 1] = 1; queue.append(idx + 1) }
                if y > 0 && mask[idx - width] != 0 && visited[idx - width] == 0 { visited[idx - width] = 1; queue.append(idx - width) }
                if y + 1 < height && mask[idx + width] != 0 && visited[idx + width] == 0 { visited[idx + width] = 1; queue.append(idx + width) }
            }
            if component.count < minArea {
                for idx in component {
                    mask[idx] = 0
                }
            }
        }
    }

    private static func fillEnclosedHolesInMask(
        _ mask: inout [UInt8],
        width: Int,
        height: Int,
        maxHolePixels: Int
    ) {
        let count = width * height
        var visited = [UInt8](repeating: 0, count: count)
        var queue = [Int]()
        var component = [Int]()
        for start in 0..<count where mask[start] == 0 && visited[start] == 0 {
            queue.removeAll(keepingCapacity: true)
            component.removeAll(keepingCapacity: true)
            visited[start] = 1
            queue.append(start)
            var touchesBorder = false
            var head = 0
            while head < queue.count {
                let idx = queue[head]
                head += 1
                component.append(idx)
                let x = idx % width
                let y = idx / width
                if x == 0 || x == width - 1 || y == 0 || y == height - 1 {
                    touchesBorder = true
                }
                if x > 0 && mask[idx - 1] == 0 && visited[idx - 1] == 0 { visited[idx - 1] = 1; queue.append(idx - 1) }
                if x + 1 < width && mask[idx + 1] == 0 && visited[idx + 1] == 0 { visited[idx + 1] = 1; queue.append(idx + 1) }
                if y > 0 && mask[idx - width] == 0 && visited[idx - width] == 0 { visited[idx - width] = 1; queue.append(idx - width) }
                if y + 1 < height && mask[idx + width] == 0 && visited[idx + width] == 0 { visited[idx + width] = 1; queue.append(idx + width) }
            }
            if !touchesBorder && component.count <= maxHolePixels {
                for idx in component {
                    mask[idx] = 1
                }
            }
        }
    }
}
