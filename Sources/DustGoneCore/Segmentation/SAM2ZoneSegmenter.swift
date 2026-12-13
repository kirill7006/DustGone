import CoreGraphics
@preconcurrency import CoreML
import CoreVideo
import Foundation

public struct SAM2PromptPoint: Codable, Equatable, Sendable {
    public var x: Float
    public var y: Float
    /// `1.0` = foreground, `0.0` = background, `2.0` = box top-left, `3.0` = box bottom-right.
    public var label: Float

    public init(x: Float, y: Float, isForeground: Bool = true) {
        self.x = x
        self.y = y
        self.label = isForeground ? 1.0 : 0.0
    }

    public init(x: Float, y: Float, label: Float) {
        self.x = x
        self.y = y
        self.label = label
    }
}

public enum SAM2SegmenterError: Error, LocalizedError, Sendable {
    case modelsNotInstalled(searchPaths: [String])
    case invalidImageDimensions
    case pixelBufferCreationFailed
    case missingOutputTensor(String)
    case emptyPromptPoints

    public var errorDescription: String? {
        switch self {
        case .modelsNotInstalled(let paths):
            return "SAM 2.1 Tiny models not found. Searched: \(paths.joined(separator: ", "))"
        case .invalidImageDimensions:
            return "Cannot segment an image with zero dimensions."
        case .pixelBufferCreationFailed:
            return "Failed to allocate 1024x1024 BGRA CVPixelBuffer for SAM 2.1."
        case .missingOutputTensor(let name):
            return "SAM 2.1 model output missing tensor '\(name)'."
        case .emptyPromptPoints:
            return "SAM 2.1 segmentation requires at least 1 prompt point."
        }
    }
}

/// Interactive Core ML SAM 2.1 Tiny segmenter (`apple/coreml-sam2.1-tiny`) with
/// embedding caching per buffer identity, `MLComputePlan`-compatible `.all` config,
/// and automatic idle model unloading to keep memory minimal.
public actor SAM2ZoneSegmenter {
    public static let shared = SAM2ZoneSegmenter()

    public static let encoderFilename = "SAM2_1TinyImageEncoderFLOAT16.mlmodelc"
    public static let promptFilename = "SAM2_1TinyPromptEncoderFLOAT16.mlmodelc"
    public static let decoderFilename = "SAM2_1TinyMaskDecoderFLOAT16.mlmodelc"
    public static let encoderInputSize = 1024
    public static let maskLogitSize = 256
    public static let maxPromptPoints = 14

    private struct LoadedModels {
        let directory: URL
        let encoder: MLModel
        let promptEncoder: MLModel
        let maskDecoder: MLModel
    }

    private struct CachedImageFeatures {
        let cacheKey: String
        let width: Int
        let height: Int
        let featsS0: MLMultiArray
        let featsS1: MLMultiArray
        let imageEmbedding: MLMultiArray
    }

    private var models: LoadedModels?
    private var cachedFeatures: CachedImageFeatures?
    private var unloadTask: Task<Void, Never>?
    private let idleUnloadNanoseconds: UInt64

    public init(idleUnloadSeconds: TimeInterval = 60.0) {
        self.idleUnloadNanoseconds = UInt64(max(1.0, idleUnloadSeconds) * 1_000_000_000)
    }

    // MARK: - Model Discovery & Diagnostics

    public static func candidateModelDirectories() -> [URL] {
        var dirs: [URL] = []
        if let envDir = ProcessInfo.processInfo.environment["DUSTGONE_SAM2_DIR"], !envDir.isEmpty {
            dirs.append(URL(fileURLWithPath: envDir, isDirectory: true))
        }
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            dirs.append(
                appSupport
                    .appendingPathComponent("DustGone", isDirectory: true)
                    .appendingPathComponent("Models", isDirectory: true)
                    .appendingPathComponent("SAM2_1Tiny", isDirectory: true)
            )
        }
        if let resourceURL = Bundle.main.resourceURL {
            dirs.append(resourceURL.appendingPathComponent("SAM2_1Tiny", isDirectory: true))
        }
        return dirs
    }

    public static func resolveModelDirectory() -> URL? {
        let fm = FileManager.default
        for dir in candidateModelDirectories() {
            let enc = dir.appendingPathComponent(encoderFilename, isDirectory: true).path
            let prm = dir.appendingPathComponent(promptFilename, isDirectory: true).path
            let dec = dir.appendingPathComponent(decoderFilename, isDirectory: true).path
            if fm.fileExists(atPath: enc) && fm.fileExists(atPath: prm) && fm.fileExists(atPath: dec) {
                return dir
            }
        }
        return nil
    }

    public static func isAvailable() -> Bool {
        resolveModelDirectory() != nil
    }

    public static func diagnoseANE() async throws -> [String: ANEDiagnosticsReport] {
        guard let dir = resolveModelDirectory() else {
            throw SAM2SegmenterError.modelsNotInstalled(searchPaths: candidateModelDirectories().map(\.path))
        }
        var reports: [String: ANEDiagnosticsReport] = [:]
        reports["imageEncoder"] = try await ANEDiagnostics.inspect(
            modelURL: dir.appendingPathComponent(encoderFilename, isDirectory: true),
            computeUnits: .all
        )
        reports["promptEncoder"] = try await ANEDiagnostics.inspect(
            modelURL: dir.appendingPathComponent(promptFilename, isDirectory: true),
            computeUnits: .all
        )
        reports["maskDecoder"] = try await ANEDiagnostics.inspect(
            modelURL: dir.appendingPathComponent(decoderFilename, isDirectory: true),
            computeUnits: .all
        )
        return reports
    }

    // MARK: - Lifecycle

    public func unloadModels() {
        unloadTask?.cancel()
        unloadTask = nil
        cachedFeatures = nil
        models = nil
    }

    public func invalidateCachedEmbeddings() {
        cachedFeatures = nil
    }

    private func scheduleIdleUnload() {
        unloadTask?.cancel()
        let delay = idleUnloadNanoseconds
        unloadTask = Task { [weak self] in
            do {
                try await Task.sleep(nanoseconds: delay)
            } catch {
                return
            }
            await self?.unloadModels()
        }
    }

    private func ensureModelsLoaded() throws -> LoadedModels {
        if let models {
            return models
        }
        guard let dir = Self.resolveModelDirectory() else {
            throw SAM2SegmenterError.modelsNotInstalled(searchPaths: Self.candidateModelDirectories().map(\.path))
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all

        let encoder = try MLModel(contentsOf: dir.appendingPathComponent(Self.encoderFilename, isDirectory: true), configuration: config)
        let promptEncoder = try MLModel(contentsOf: dir.appendingPathComponent(Self.promptFilename, isDirectory: true), configuration: config)
        let maskDecoder = try MLModel(contentsOf: dir.appendingPathComponent(Self.decoderFilename, isDirectory: true), configuration: config)

        let loaded = LoadedModels(
            directory: dir,
            encoder: encoder,
            promptEncoder: promptEncoder,
            maskDecoder: maskDecoder
        )
        self.models = loaded
        return loaded
    }

    // MARK: - Interactive Point/Box Segmentation

    /// Segments an object in `buffer` using 1..14 interactive `SAM2PromptPoint`s.
    /// `cacheToken` allows multiple interactive clicks on the same unmodified photo
    /// to reuse the 1024x1024 image embedding in ~5-15 ms.
    public func segment(
        in buffer: ImageBuffer16,
        points: [SAM2PromptPoint],
        cacheToken: String? = nil,
        kind: ZoneKind = .manualZone,
        name: String = "SAM 2 Selection",
        materialOverride: MaterialProfile? = nil,
        featherPx: Float = 2.0,
        order: Int = 20
    ) throws -> RetouchZone? {
        try Task.checkCancellation()
        guard buffer.width > 0, buffer.height > 0 else {
            throw SAM2SegmenterError.invalidImageDimensions
        }
        guard !points.isEmpty else {
            throw SAM2SegmenterError.emptyPromptPoints
        }

        defer { scheduleIdleUnload() }

        let loaded = try ensureModelsLoaded()
        let effectiveKey = cacheToken ?? Self.makeFallbackCacheKey(for: buffer)

        let features: CachedImageFeatures
        if let cached = cachedFeatures,
           cached.cacheKey == effectiveKey,
           cached.width == buffer.width,
           cached.height == buffer.height {
            features = cached
        } else {
            features = try encodeImage(buffer: buffer, cacheKey: effectiveKey, encoder: loaded.encoder)
            cachedFeatures = features
        }

        try Task.checkCancellation()

        // Cap prompt count to SAM2 MaskDecoder enumerated K=2..15 (N <= 14).
        let clippedPoints = Array(points.prefix(Self.maxPromptPoints))
        let n = clippedPoints.count

        let scaleX = Float(Self.encoderInputSize) / Float(buffer.width)
        let scaleY = Float(Self.encoderInputSize) / Float(buffer.height)

        let (lowResMasks, scores, bestIdx) = try autoreleasepool { () -> (MLMultiArray, MLMultiArray, Int) in
            let pointsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 2], dataType: .float16)
            let labelsArray = try MLMultiArray(shape: [1, NSNumber(value: n)], dataType: .float16)

            let pStrideN = pointsArray.strides[1].intValue
            let pStrideC = pointsArray.strides[2].intValue
            let pPtr = pointsArray.dataPointer.assumingMemoryBound(to: Float16.self)

            let lStrideN = labelsArray.strides[1].intValue
            let lPtr = labelsArray.dataPointer.assumingMemoryBound(to: Float16.self)

            for (i, pt) in clippedPoints.enumerated() {
                let sx = min(max(pt.x * scaleX, 0.0), Float(Self.encoderInputSize - 1))
                let sy = min(max(pt.y * scaleY, 0.0), Float(Self.encoderInputSize - 1))
                pPtr[i * pStrideN] = Float16(sx)
                pPtr[i * pStrideN + pStrideC] = Float16(sy)
                lPtr[i * lStrideN] = Float16(pt.label)
            }

            let promptInput = try MLDictionaryFeatureProvider(dictionary: [
                "points": MLFeatureValue(multiArray: pointsArray),
                "labels": MLFeatureValue(multiArray: labelsArray)
            ])
            let promptOut = try loaded.promptEncoder.prediction(from: promptInput)

            guard let denseEmbeddings = promptOut.featureValue(for: "dense_embeddings")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("dense_embeddings")
            }
            guard let sparseEmbeddings = promptOut.featureValue(for: "sparse_embeddings")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("sparse_embeddings")
            }

            // MaskDecoder uses singular names `dense_embedding` and `sparse_embedding`.
            let decoderInput = try MLDictionaryFeatureProvider(dictionary: [
                "image_embedding": MLFeatureValue(multiArray: features.imageEmbedding),
                "feats_s0": MLFeatureValue(multiArray: features.featsS0),
                "feats_s1": MLFeatureValue(multiArray: features.featsS1),
                "dense_embedding": MLFeatureValue(multiArray: denseEmbeddings),
                "sparse_embedding": MLFeatureValue(multiArray: sparseEmbeddings)
            ])
            let decoderOut = try loaded.maskDecoder.prediction(from: decoderInput)

            guard let lowRes = decoderOut.featureValue(for: "low_res_masks")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("low_res_masks")
            }
            guard let scoresArr = decoderOut.featureValue(for: "scores")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("scores")
            }

            let maskCount = lowRes.shape.count >= 2 ? lowRes.shape[1].intValue : 3
            let sStride = scoresArr.strides.count >= 2 ? scoresArr.strides[1].intValue : 1
            let sPtr = scoresArr.dataPointer.assumingMemoryBound(to: Float16.self)

            var best = 0
            var bestScore: Float = -Float.greatestFiniteMagnitude
            for m in 0..<maskCount {
                let sc = Float(sPtr[m * sStride])
                if sc > bestScore {
                    bestScore = sc
                    best = m
                }
            }
            return (lowRes, scoresArr, best)
        }

        // Extract selected 256x256 logit slice and score.
        let mSize = Self.maskLogitSize
        let sStride = scores.strides.count >= 2 ? scores.strides[1].intValue : 1
        let bestConfidence = min(1.0, max(0.0, Float(scores.dataPointer.assumingMemoryBound(to: Float16.self)[bestIdx * sStride])))

        let mPtr = lowResMasks.dataPointer.assumingMemoryBound(to: Float16.self)
        let strideC = lowResMasks.strides[1].intValue
        let strideY = lowResMasks.strides[2].intValue
        let strideX = lowResMasks.strides[3].intValue
        let baseOffset = bestIdx * strideC

        var logits = [Float](repeating: -10.0, count: mSize * mSize)
        var minLX = mSize
        var minLY = mSize
        var maxLX = -1
        var maxLY = -1

        for y in 0..<mSize {
            let yOff = baseOffset + y * strideY
            let dstRow = y * mSize
            for x in 0..<mSize {
                let val = Float(mPtr[yOff + x * strideX])
                logits[dstRow + x] = val
                if val > 0.0 {
                    if x < minLX { minLX = x }
                    if x > maxLX { maxLX = x }
                    if y < minLY { minLY = y }
                    if y > maxLY { maxLY = y }
                }
            }
        }

        guard maxLX >= minLX, maxLY >= minLY else {
            return nil
        }

        // Map 256x256 bbox to full resolution with small bilinear upsampling pad.
        let upScaleX = Float(buffer.width) / Float(mSize)
        let upScaleY = Float(buffer.height) / Float(mSize)
        let pad = max(2, Int(ceil(max(upScaleX, upScaleY) * 1.5)))
        let approxRect = PixelRect(
            x: Int(floor(Float(minLX) * upScaleX)) - pad,
            y: Int(floor(Float(minLY) * upScaleY)) - pad,
            width: Int(ceil(Float(maxLX - minLX + 1) * upScaleX)) + pad * 2,
            height: Int(ceil(Float(maxLY - minLY + 1) * upScaleY)) + pad * 2
        ).clamped(toWidth: buffer.width, height: buffer.height)
        guard !approxRect.isEmpty else { return nil }

        var localMask = BitMask(width: approxRect.width, height: approxRect.height)
        let invScaleX = Float(mSize) / Float(buffer.width)
        let invScaleY = Float(mSize) / Float(buffer.height)
        for ly in 0..<approxRect.height {
            let gy = approxRect.y + ly
            let sy = min(max((Float(gy) + 0.5) * invScaleY - 0.5, 0.0), Float(mSize - 1))
            let y0 = Int(floor(sy))
            let y1 = min(y0 + 1, mSize - 1)
            let wy = sy - Float(y0)
            for lx in 0..<approxRect.width {
                let gx = approxRect.x + lx
                let sx = min(max((Float(gx) + 0.5) * invScaleX - 0.5, 0.0), Float(mSize - 1))
                let x0 = Int(floor(sx))
                let x1 = min(x0 + 1, mSize - 1)
                let wx = sx - Float(x0)

                let v00 = logits[y0 * mSize + x0]
                let v10 = logits[y0 * mSize + x1]
                let v01 = logits[y1 * mSize + x0]
                let v11 = logits[y1 * mSize + x1]
                let interp = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy
                if interp > 0.0 {
                    localMask.set(lx, ly, true)
                }
            }
        }

        var zone = RetouchZone(
            rect: approxRect,
            mask: localMask,
            kind: kind,
            name: name,
            materialOverride: materialOverride,
            enabled: true,
            inverted: false,
            featherPx: featherPx,
            order: order,
            confidence: bestConfidence
        )
        zone.compactToMaskBounds()
        guard !zone.rect.isEmpty, !zone.mask.isEmpty else { return nil }
        return zone
    }

    // MARK: - Image Encoder Helper

    private func encodeImage(
        buffer: ImageBuffer16,
        cacheKey: String,
        encoder: MLModel
    ) throws -> CachedImageFeatures {
        try autoreleasepool {
            let pixelBuffer = try Self.make1024BGRAPixelBuffer(from: buffer)
            let input = try MLDictionaryFeatureProvider(dictionary: [
                "image": MLFeatureValue(pixelBuffer: pixelBuffer)
            ])
            let output = try encoder.prediction(from: input)

            guard let featsS0 = output.featureValue(for: "feats_s0")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("feats_s0")
            }
            guard let featsS1 = output.featureValue(for: "feats_s1")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("feats_s1")
            }
            guard let imageEmbedding = output.featureValue(for: "image_embedding")?.multiArrayValue else {
                throw SAM2SegmenterError.missingOutputTensor("image_embedding")
            }

            return CachedImageFeatures(
                cacheKey: cacheKey,
                width: buffer.width,
                height: buffer.height,
                featsS0: featsS0,
                featsS1: featsS1,
                imageEmbedding: imageEmbedding
            )
        }
    }

    private static func make1024BGRAPixelBuffer(from buffer: ImageBuffer16) throws -> CVPixelBuffer {
        let size = encoderInputSize
        var pbOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:]
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            size,
            size,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pbOpt
        )
        guard status == kCVReturnSuccess, let pb = pbOpt else {
            throw SAM2SegmenterError.pixelBufferCreationFailed
        }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pb) else {
            throw SAM2SegmenterError.pixelBufferCreationFailed
        }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        let dstBase = baseAddr.assumingMemoryBound(to: UInt8.self)
        let inv257: Float = 1.0 / 257.0
        let srcW = buffer.width
        let srcH = buffer.height

        buffer.pixels.withUnsafeBufferPointer { pxPtr in
            guard let px = pxPtr.baseAddress else { return }
            for dy in 0..<size {
                let sy = min(srcH - 1, (dy * srcH) / size)
                let srcRow = sy * srcW
                let dstRow = dstBase.advanced(by: dy * bytesPerRow)
                for dx in 0..<size {
                    let sx = min(srcW - 1, (dx * srcW) / size)
                    let sIdx = (srcRow + sx) * 3
                    let r = UInt8(min(255.0, max(0.0, (Float(px[sIdx]) * inv257).rounded())))
                    let g = UInt8(min(255.0, max(0.0, (Float(px[sIdx + 1]) * inv257).rounded())))
                    let b = UInt8(min(255.0, max(0.0, (Float(px[sIdx + 2]) * inv257).rounded())))

                    let dIdx = dx * 4
                    dstRow[dIdx] = b
                    dstRow[dIdx + 1] = g
                    dstRow[dIdx + 2] = r
                    dstRow[dIdx + 3] = 255
                }
            }
        }
        return pb
    }

    private static func makeFallbackCacheKey(for buffer: ImageBuffer16) -> String {
        let count = buffer.pixels.count
        var sampleHash: UInt64 = UInt64(buffer.width) &* 0x9E3779B97F4A7C15 ^ UInt64(buffer.height)
        if count >= 3 {
            let step = max(3, (count / 64) * 3)
            var i = 0
            while i < count {
                sampleHash = (sampleHash &* 1099511628211) ^ UInt64(buffer.pixels[i])
                i += step
            }
        }
        return "\(buffer.width)x\(buffer.height)-\(sampleHash)"
    }
}
