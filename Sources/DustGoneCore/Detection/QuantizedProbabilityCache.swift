import Foundation

/// Quantized `4 bytes/pixel` (`UInt8` × 4) probability cache over the active detection ROI.
/// Enables `< 50 ms` slider/filter/calibration re-thresholding without re-running Core ML/ANE
/// or protection map passes, while bounding memory at `4 B/px` (`~96 MB` worst-case full 24 MP).
public struct QuantizedProbabilityCache: Sendable, Equatable {
    public let rect: PixelRect
    public var brightDust: [UInt8]
    public var darkDust: [UInt8]
    public var hair: [UInt8]
    public var protect: [UInt8]

    public var byteCount: Int {
        brightDust.count + darkDust.count + hair.count + protect.count
    }

    public init(rect: PixelRect) {
        self.rect = rect
        let count = max(0, rect.area)
        self.brightDust = [UInt8](repeating: 0, count: count)
        self.darkDust = [UInt8](repeating: 0, count: count)
        self.hair = [UInt8](repeating: 0, count: count)
        self.protect = [UInt8](repeating: 0, count: count)
    }

    public init(maps: DenseANEProbabilityMaps, clipRect: PixelRect? = nil) {
        let targetRect = clipRect.map { $0.intersection(maps.rect) } ?? maps.rect
        self.rect = targetRect
        let w = targetRect.width
        let h = targetRect.height
        let count = max(0, w * h)

        var bright = [UInt8](repeating: 0, count: count)
        var dark = [UInt8](repeating: 0, count: count)
        var hairArr = [UInt8](repeating: 0, count: count)
        var prot = [UInt8](repeating: 0, count: count)

        if count > 0 {
            let mapW = maps.rect.width
            let dx0 = targetRect.x - maps.rect.x
            let dy0 = targetRect.y - maps.rect.y
            maps.brightDust.withUnsafeBufferPointer { bIn in
                maps.darkDust.withUnsafeBufferPointer { dIn in
                    maps.hair.withUnsafeBufferPointer { hIn in
                        maps.protect.withUnsafeBufferPointer { pIn in
                            bright.withUnsafeMutableBufferPointer { bOut in
                                dark.withUnsafeMutableBufferPointer { dOut in
                                    hairArr.withUnsafeMutableBufferPointer { hOut in
                                        prot.withUnsafeMutableBufferPointer { pOut in
                                            guard let sB = bIn.baseAddress, let sD = dIn.baseAddress,
                                                  let sH = hIn.baseAddress, let sP = pIn.baseAddress,
                                                  let dB = bOut.baseAddress, let dD = dOut.baseAddress,
                                                  let dH = hOut.baseAddress, let dP = pOut.baseAddress else { return }
                                            for ly in 0..<h {
                                                let srcRow = (dy0 + ly) * mapW + dx0
                                                let dstRow = ly * w
                                                for lx in 0..<w {
                                                    let sIdx = srcRow + lx
                                                    let dIdx = dstRow + lx
                                                    dB[dIdx] = Self.quantize(sB[sIdx])
                                                    dD[dIdx] = Self.quantize(sD[sIdx])
                                                    dH[dIdx] = Self.quantize(sH[sIdx])
                                                    dP[dIdx] = Self.quantize(sP[sIdx])
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self.brightDust = bright
        self.darkDust = dark
        self.hair = hairArr
        self.protect = prot
    }

    public mutating func merge(_ tileCache: QuantizedProbabilityCache) {
        let overlap = rect.intersection(tileCache.rect)
        guard !overlap.isEmpty else { return }

        let dstW = rect.width
        let srcW = tileCache.rect.width
        let oxDst = overlap.x - rect.x
        let oyDst = overlap.y - rect.y
        let oxSrc = overlap.x - tileCache.rect.x
        let oySrc = overlap.y - tileCache.rect.y
        let copyW = overlap.width
        let copyH = overlap.height

        tileCache.brightDust.withUnsafeBufferPointer { sb in
            tileCache.darkDust.withUnsafeBufferPointer { sd in
                tileCache.hair.withUnsafeBufferPointer { sh in
                    tileCache.protect.withUnsafeBufferPointer { sp in
                        brightDust.withUnsafeMutableBufferPointer { db in
                            darkDust.withUnsafeMutableBufferPointer { dd in
                                hair.withUnsafeMutableBufferPointer { dh in
                                    protect.withUnsafeMutableBufferPointer { dp in
                                        guard let sB = sb.baseAddress, let sD = sd.baseAddress,
                                              let sH = sh.baseAddress, let sP = sp.baseAddress,
                                              let dB = db.baseAddress, let dD = dd.baseAddress,
                                              let dH = dh.baseAddress, let dP = dp.baseAddress else { return }
                                        for ly in 0..<copyH {
                                            let dOff = (oyDst + ly) * dstW + oxDst
                                            let sOff = (oySrc + ly) * srcW + oxSrc
                                            dB.advanced(by: dOff).update(from: sB.advanced(by: sOff), count: copyW)
                                            dD.advanced(by: dOff).update(from: sD.advanced(by: sOff), count: copyW)
                                            dH.advanced(by: dOff).update(from: sH.advanced(by: sOff), count: copyW)
                                            dP.advanced(by: dOff).update(from: sP.advanced(by: sOff), count: copyW)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    public func probabilities(atX x: Int, y: Int) -> (bright: Float, dark: Float, hair: Float, protect: Float)? {
        guard rect.contains(x: x, y: y) else { return nil }
        let idx = (y - rect.y) * rect.width + (x - rect.x)
        guard idx >= 0 && idx < brightDust.count else { return nil }
        return (
            Float(brightDust[idx]) / 255.0,
            Float(darkDust[idx]) / 255.0,
            Float(hair[idx]) / 255.0,
            Float(protect[idx]) / 255.0
        )
    }

    /// Computes mean `(bright, dark, hair, protect)` across set pixels inside `mask` (in global coords `bounds`).
    public func meanProbabilities(in bounds: PixelRect, mask: BitMask) -> (bright: Float, dark: Float, hair: Float, protect: Float) {
        var sumB: Float = 0
        var sumD: Float = 0
        var sumH: Float = 0
        var sumP: Float = 0
        var hits = 0
        for ly in 0..<min(bounds.height, mask.height) {
            let gy = bounds.y + ly
            for lx in 0..<min(bounds.width, mask.width) where mask[lx, ly] {
                if let p = probabilities(atX: bounds.x + lx, y: gy) {
                    sumB += p.bright
                    sumD += p.dark
                    sumH += p.hair
                    sumP += p.protect
                    hits += 1
                }
            }
        }
        guard hits > 0 else { return (0, 0, 0, 0) }
        let denom = Float(hits)
        return (sumB / denom, sumD / denom, sumH / denom, sumP / denom)
    }

    @inline(__always)
    private static func quantize(_ value: Float) -> UInt8 {
        if value <= 0.0 { return 0 }
        if value >= 1.0 { return 255 }
        return UInt8(min(255, max(0, Int(value * 255.0 + 0.5))))
    }
}

/// Cached post-detection candidate metadata used to re-apply sensitivity sliders,
/// confidence thresholds, defect-type filters, and `SessionCalibrationWeights` in `< 5 ms`.
public struct CachedDetectionCandidate: Sendable {
    public var baseCandidate: DefectCandidate
    public let featureVector: CalibrationFeatureVector
    public let isHybridANE: Bool
    public let isConfidentANEPath: Bool
    public let aneCore: Float
    public let aneProtMean: Float
    public let meanText: Float
    public let meanRawContrast: Float
    public let basePhysConf: Float
    public let allowPhysBoost: Bool
    public let usesClassicalFallback: Bool
    public var baseConfidence: Float

    public init(
        baseCandidate: DefectCandidate,
        featureVector: CalibrationFeatureVector,
        isHybridANE: Bool,
        isConfidentANEPath: Bool,
        aneCore: Float,
        aneProtMean: Float,
        meanText: Float,
        meanRawContrast: Float,
        basePhysConf: Float,
        allowPhysBoost: Bool,
        usesClassicalFallback: Bool,
        baseConfidence: Float
    ) {
        self.baseCandidate = baseCandidate
        self.featureVector = featureVector
        self.isHybridANE = isHybridANE
        self.isConfidentANEPath = isConfidentANEPath
        self.aneCore = aneCore
        self.aneProtMean = aneProtMean
        self.meanText = meanText
        self.meanRawContrast = meanRawContrast
        self.basePhysConf = basePhysConf
        self.allowPhysBoost = allowPhysBoost
        self.usesClassicalFallback = usesClassicalFallback
        self.baseConfidence = baseConfidence
    }
}
