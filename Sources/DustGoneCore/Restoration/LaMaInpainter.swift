import Accelerate
import CoreGraphics
import CoreML
import Foundation

public enum LaMaError: Error, LocalizedError, Sendable {
    case modelNotAvailable
    case invalidDimensions(Int, Int)
    case predictionOutputMissing(String)
    case arrayCreationFailed

    public var errorDescription: String? {
        switch self {
        case .modelNotAvailable:
            return "LaMaFP32.mlmodelc was not found in Application Support, Bundle resources, or build/models/."
        case .invalidDimensions(let w, let h):
            return "Invalid ROI dimensions for LaMaInpainter: \(w)x\(h)"
        case .predictionOutputMissing(let name):
            return "Core ML prediction did not return expected Float32 tensor '\(name)'."
        case .arrayCreationFailed:
            return "Failed to allocate MLMultiArray for LaMaFP32 inference."
        }
    }
}

/// Actor-managed on-demand Core ML (`LaMaFP32.mlmodelc`) Float32 Tensor I/O inpainter.
/// Operates exclusively on local ROIs (`[1, 3, 512, 512]` Float32 NCHW in `[0, 1]` sRGB,
/// `[1, 1, 512, 512]` Float32 `{0, 1}` mask) without uint8 rounding, and automatically
/// releases unified memory via `unload()` on batch completion or after 30s of inactivity.
public actor LaMaInpainter {
    public static let shared = LaMaInpainter()
    public static let inputSize = 512

    private let customModelURL: URL?
    private let idleTimeoutSeconds: Double
    private var model: MLModel?
    private var activeInferences: Int = 0
    private var activityGeneration: UInt64 = 0
    private var idleUnloadTask: Task<Void, Never>?

    public init(idleTimeoutSeconds: Double = 30.0, customModelURL: URL? = nil) {
        self.idleTimeoutSeconds = max(1.0, idleTimeoutSeconds)
        self.customModelURL = customModelURL
    }

    public var isLoaded: Bool {
        model != nil
    }

    // MARK: - Model Discovery

    public static func candidateModelURLs() -> [URL] {
        var candidates: [URL] = []

        if let envPath = ProcessInfo.processInfo.environment["DUSTGONE_LAMA_MODEL_PATH"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }

        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            candidates.append(
                appSupport
                    .appendingPathComponent("DustGone", isDirectory: true)
                    .appendingPathComponent("Models", isDirectory: true)
                    .appendingPathComponent("LaMaFP32.mlmodelc", isDirectory: true)
            )
        }

        if let bundleURL = Bundle.main.url(forResource: "LaMaFP32", withExtension: "mlmodelc") {
            candidates.append(bundleURL)
        }

        for bundle in Bundle.allBundles {
            if let url = bundle.url(forResource: "LaMaFP32", withExtension: "mlmodelc") {
                candidates.append(url)
            }
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        candidates.append(
            cwd
                .appendingPathComponent("build", isDirectory: true)
                .appendingPathComponent("models", isDirectory: true)
                .appendingPathComponent("LaMaFP32.mlmodelc", isDirectory: true)
        )

        return candidates
    }

    public static func resolveModelURL() -> URL? {
        let fm = FileManager.default
        for url in candidateModelURLs() {
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                return url
            }
        }
        return nil
    }

    public static func isModelAvailable() -> Bool {
        resolveModelURL() != nil
    }

    // MARK: - Lifecycle

    public func preload() throws {
        _ = try ensureModelLoaded()
    }

    public func unload() {
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        model = nil
    }

    private func ensureModelLoaded() throws -> MLModel {
        if let existing = model {
            return existing
        }
        let url: URL?
        if let customModelURL {
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: customModelURL.path, isDirectory: &isDir), isDir.boolValue {
                url = customModelURL
            } else {
                url = nil
            }
        } else {
            url = Self.resolveModelURL()
        }

        guard let resolvedURL = url else {
            throw LaMaError.modelNotAvailable
        }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndGPU
        let loaded = try MLModel(contentsOf: resolvedURL, configuration: config)
        self.model = loaded
        return loaded
    }

    private func scheduleIdleUnload() {
        idleUnloadTask?.cancel()
        let generation = activityGeneration
        let timeout = idleTimeoutSeconds
        idleUnloadTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(timeout))
            guard !Task.isCancelled else { return }
            await self?.unloadIfIdle(generation: generation)
        }
    }

    private func unloadIfIdle(generation: UInt64) {
        if activeInferences == 0 && activityGeneration == generation {
            model = nil
            idleUnloadTask = nil
        }
    }

    // MARK: - Float32 Inference

    /// Runs Float32 Core ML LaMa inpainting on `roi` inside `mask`, converting wide-gamut
    /// ROIs to sRGB Float32 and back to `sourceColorSpace` with zero uint8 quantization.
    public func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace
    ) throws -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        guard width > 0, height > 0 else {
            throw LaMaError.invalidDimensions(width, height)
        }

        var hasMask = false
        for m in mask where m {
            hasMask = true
            break
        }
        guard hasMask else { return roi }

        activeInferences += 1
        idleUnloadTask?.cancel()
        idleUnloadTask = nil
        defer {
            activeInferences = max(0, activeInferences - 1)
            activityGeneration &+= 1
            if activeInferences == 0 {
                scheduleIdleUnload()
            }
        }

        let mlModel = try ensureModelLoaded()

        // 1. Convert wide-gamut ROI to sRGB Float32 without uint8 rounding.
        let srgbROI = try ColorSpaceManager.convertROI(
            roi,
            from: sourceColorSpace,
            to: ColorSpaceManager.sRGB
        )

        let modelSize = Self.inputSize
        let needsDownsample = width > modelSize || height > modelSize

        let restoredSRGB: PlanarFloatROI
        if !needsDownsample {
            // Reflect-pad ROI into 512x512 canvas so LaMa receives natural context borders.
            let offsetX = (modelSize - width) / 2
            let offsetY = (modelSize - height) / 2
            var padR = [Float](repeating: 0, count: modelSize * modelSize)
            var padG = [Float](repeating: 0, count: modelSize * modelSize)
            var padB = [Float](repeating: 0, count: modelSize * modelSize)
            var padM = [Float](repeating: 0, count: modelSize * modelSize)

            for cy in 0..<modelSize {
                let sy = reflectIndex(cy - offsetY, limit: height)
                let srcRow = sy * width
                let dstRow = cy * modelSize
                let inY = (cy >= offsetY && cy < offsetY + height)
                for cx in 0..<modelSize {
                    let sx = reflectIndex(cx - offsetX, limit: width)
                    let sIdx = srcRow + sx
                    let dIdx = dstRow + cx
                    padR[dIdx] = min(max(srgbROI.red[sIdx], 0.0), 1.0)
                    padG[dIdx] = min(max(srgbROI.green[sIdx], 0.0), 1.0)
                    padB[dIdx] = min(max(srgbROI.blue[sIdx], 0.0), 1.0)
                    if inY && cx >= offsetX && cx < offsetX + width {
                        padM[dIdx] = mask[sIdx] ? 1.0 : 0.0
                    }
                }
            }

            let (outR512, outG512, outB512) = try runModel512(
                model: mlModel,
                r: padR,
                g: padG,
                b: padB,
                mask: padM
            )

            var outR = srgbROI.red
            var outG = srgbROI.green
            var outB = srgbROI.blue
            for ly in 0..<height {
                let dstRow = ly * width
                let srcRow = (ly + offsetY) * modelSize + offsetX
                for lx in 0..<width {
                    let idx = dstRow + lx
                    if mask[idx] {
                        outR[idx] = outR512[srcRow + lx]
                        outG[idx] = outG512[srcRow + lx]
                        outB[idx] = outB512[srcRow + lx]
                    }
                }
            }
            restoredSRGB = PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
        } else {
            // Downsample ROI + mask smoothly to 512x512 in Float32, infer, then residual-upsample.
            let dsR = resizePlanarFloat(srgbROI.red, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let dsG = resizePlanarFloat(srgbROI.green, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let dsB = resizePlanarFloat(srgbROI.blue, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let maskFloat = mask.map { $0 ? Float(1.0) : Float(0.0) }
            let dsMaskRaw = resizePlanarFloat(maskFloat, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let dsMask = dsMaskRaw.map { $0 >= 0.25 ? Float(1.0) : Float(0.0) }

            let (outR512, outG512, outB512) = try runModel512(
                model: mlModel,
                r: dsR,
                g: dsG,
                b: dsB,
                mask: dsMask
            )

            // Upsample LaMa prediction back to full ROI resolution in Float32.
            let upR = resizePlanarFloat(outR512, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)
            let upG = resizePlanarFloat(outG512, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)
            let upB = resizePlanarFloat(outB512, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)

            var baseR = srgbROI.red
            var baseG = srgbROI.green
            var baseB = srgbROI.blue
            for i in 0..<(width * height) where mask[i] {
                baseR[i] = upR[i]
                baseG[i] = upG[i]
                baseB[i] = upB[i]
            }
            let upsampledROI = PlanarFloatROI(rect: roi.rect, red: baseR, green: baseG, blue: baseB)

            // Restore micro-texture detail lost during >512 downsampling via clean-annulus HF transfer.
            restoredSRGB = PatchTextureInpainter.transferMicroTexture(
                baseRestored: upsampledROI,
                originalROI: srgbROI,
                mask: mask,
                patchRadius: 3,
                sigma: 2.0
            )
        }

        // 2. Convert restored sRGB Float32 ROI back to original source CGColorSpace.
        let convertedBack = try ColorSpaceManager.convertROI(
            restoredSRGB,
            from: ColorSpaceManager.sRGB,
            to: sourceColorSpace
        )

        // Ensure clean pixels outside mask remain bit-exact to original ROI.
        var finalR = convertedBack.red
        var finalG = convertedBack.green
        var finalB = convertedBack.blue
        for i in 0..<(width * height) where !mask[i] {
            finalR[i] = roi.red[i]
            finalG[i] = roi.green[i]
            finalB[i] = roi.blue[i]
        }
        return PlanarFloatROI(rect: roi.rect, red: finalR, green: finalG, blue: finalB)
    }

    // MARK: - Core ML Tensor Execution

    private func runModel512(
        model: MLModel,
        r: [Float],
        g: [Float],
        b: [Float],
        mask: [Float]
    ) throws -> (r: [Float], g: [Float], b: [Float]) {
        let size = Self.inputSize
        let planeCount = size * size

        guard let imageArray = try? MLMultiArray(
            shape: [1, 3, NSNumber(value: size), NSNumber(value: size)],
            dataType: .float32
        ),
        let maskArray = try? MLMultiArray(
            shape: [1, 1, NSNumber(value: size), NSNumber(value: size)],
            dataType: .float32
        ) else {
            throw LaMaError.arrayCreationFailed
        }

        // Fill NCHW [1, 3, 512, 512] image tensor
        let imgPtr = imageArray.dataPointer.assumingMemoryBound(to: Float.self)
        let cStride = imageArray.strides[1].intValue
        let yStride = imageArray.strides[2].intValue
        let xStride = imageArray.strides[3].intValue

        if cStride == planeCount && yStride == size && xStride == 1 {
            r.withUnsafeBufferPointer { imgPtr.update(from: $0.baseAddress!, count: planeCount) }
            g.withUnsafeBufferPointer { imgPtr.advanced(by: planeCount).update(from: $0.baseAddress!, count: planeCount) }
            b.withUnsafeBufferPointer { imgPtr.advanced(by: planeCount * 2).update(from: $0.baseAddress!, count: planeCount) }
        } else {
            for y in 0..<size {
                for x in 0..<size {
                    let srcIdx = y * size + x
                    let base = y * yStride + x * xStride
                    imgPtr[base] = r[srcIdx]
                    imgPtr[cStride + base] = g[srcIdx]
                    imgPtr[2 * cStride + base] = b[srcIdx]
                }
            }
        }

        // Fill NCHW [1, 1, 512, 512] mask tensor
        let mskPtr = maskArray.dataPointer.assumingMemoryBound(to: Float.self)
        let myStride = maskArray.strides[2].intValue
        let mxStride = maskArray.strides[3].intValue
        if myStride == size && mxStride == 1 {
            mask.withUnsafeBufferPointer { mskPtr.update(from: $0.baseAddress!, count: planeCount) }
        } else {
            for y in 0..<size {
                for x in 0..<size {
                    mskPtr[y * myStride + x * mxStride] = mask[y * size + x]
                }
            }
        }

        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "image": MLFeatureValue(multiArray: imageArray),
            "mask": MLFeatureValue(multiArray: maskArray)
        ])

        let prediction = try model.prediction(from: inputProvider)
        guard let outputArray = prediction.featureValue(for: "output")?.multiArrayValue else {
            throw LaMaError.predictionOutputMissing("output")
        }

        let outPtr = outputArray.dataPointer.assumingMemoryBound(to: Float.self)
        let outCStride = outputArray.strides[1].intValue
        let outYStride = outputArray.strides[2].intValue
        let outXStride = outputArray.strides[3].intValue

        var outR = [Float](repeating: 0, count: planeCount)
        var outG = [Float](repeating: 0, count: planeCount)
        var outB = [Float](repeating: 0, count: planeCount)

        if outCStride == planeCount && outYStride == size && outXStride == 1 {
            for i in 0..<planeCount {
                outR[i] = min(max(outPtr[i], 0.0), 1.0)
                outG[i] = min(max(outPtr[planeCount + i], 0.0), 1.0)
                outB[i] = min(max(outPtr[planeCount * 2 + i], 0.0), 1.0)
            }
        } else {
            for y in 0..<size {
                for x in 0..<size {
                    let dstIdx = y * size + x
                    let base = y * outYStride + x * outXStride
                    outR[dstIdx] = min(max(outPtr[base], 0.0), 1.0)
                    outG[dstIdx] = min(max(outPtr[outCStride + base], 0.0), 1.0)
                    outB[dstIdx] = min(max(outPtr[2 * outCStride + base], 0.0), 1.0)
                }
            }
        }

        return (outR, outG, outB)
    }

    // MARK: - Reflect Padding & vImage Float32 Scaling

    @inline(__always)
    private func reflectIndex(_ i: Int, limit: Int) -> Int {
        guard limit > 1 else { return 0 }
        var idx = i
        while idx < 0 || idx >= limit {
            if idx < 0 { idx = -idx }
            if idx >= limit { idx = 2 * limit - 2 - idx }
        }
        return idx
    }

    private func resizePlanarFloat(
        _ src: [Float],
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ) -> [Float] {
        var mutableSrc = src
        var dst = [Float](repeating: 0, count: dstW * dstH)
        let srcRowBytes = srcW * MemoryLayout<Float>.stride
        let dstRowBytes = dstW * MemoryLayout<Float>.stride

        let status = mutableSrc.withUnsafeMutableBytes { sRaw in
            dst.withUnsafeMutableBytes { dRaw in
                var sBuf = vImage_Buffer(
                    data: sRaw.baseAddress,
                    height: vImagePixelCount(srcH),
                    width: vImagePixelCount(srcW),
                    rowBytes: srcRowBytes
                )
                var dBuf = vImage_Buffer(
                    data: dRaw.baseAddress,
                    height: vImagePixelCount(dstH),
                    width: vImagePixelCount(dstW),
                    rowBytes: dstRowBytes
                )
                return vImageScale_PlanarF(&sBuf, &dBuf, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }

        if status != kvImageNoError {
            // Pure Float32 bilinear fallback
            let scaleX = Float(srcW - 1) / Float(max(1, dstW - 1))
            let scaleY = Float(srcH - 1) / Float(max(1, dstH - 1))
            for y in 0..<dstH {
                let fy = Float(y) * scaleY
                let row = y * dstW
                for x in 0..<dstW {
                    dst[row + x] = ROIOps.sampleBilinear(src, width: srcW, height: srcH, x: Float(x) * scaleX, y: fy)
                }
            }
        }
        return dst
    }
}
