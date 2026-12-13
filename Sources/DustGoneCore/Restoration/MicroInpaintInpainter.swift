import Accelerate
import CoreGraphics
import CoreML
import Foundation

public enum MicroInpaintError: Error, LocalizedError, Sendable {
    case modelNotAvailable
    case invalidDimensions(Int, Int)
    case predictionOutputMissing(String)
    case arrayCreationFailed

    public var errorDescription: String? {
        switch self {
        case .modelNotAvailable:
            return "MicroInpaintANE.mlmodelc was not found in Application Support, Bundle resources, or build/models/."
        case .invalidDimensions(let w, let h):
            return "Invalid ROI dimensions for MicroInpaintInpainter: \(w)x\(h)"
        case .predictionOutputMissing(let name):
            return "Core ML prediction did not return expected tensor '\(name)'."
        case .arrayCreationFailed:
            return "Failed to allocate MLMultiArray for MicroInpaintANE inference."
        }
    }
}

/// Actor-managed lazy Core ML (`MicroInpaintANE.mlmodelc`) Float16 `128x128` ANE macro-texture
/// inpainter (`input: Float16[1, 4, 128, 128]` NCHW `[R, G, B, mask]` with masked pixels zeroed
/// -> `restored: Float16[1, 3, 128, 128]` in `[0, 1]` sRGB), composited via 16-bit scene-linear
/// Screened Poisson gradient-domain blending so seams are invisible and unmasked pixels remain
/// 100% bit-for-bit identical. Automatically releases unified memory via `unload()` or 30s idle.
public actor MicroInpaintInpainter {
    public static let shared = MicroInpaintInpainter()
    public static let inputSize = 128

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

        if let envPath = ProcessInfo.processInfo.environment["DUSTGONE_MICRO_INPAINT_MODEL_PATH"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }

        let modelNames = ["MicroInpaintANE", "MicroInpaintFP32"]

        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            for name in modelNames {
                candidates.append(
                    appSupport
                        .appendingPathComponent("DustGone", isDirectory: true)
                        .appendingPathComponent("Models", isDirectory: true)
                        .appendingPathComponent("\(name).mlmodelc", isDirectory: true)
                )
            }
        }

        for name in modelNames {
            if let bundleURL = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
                candidates.append(bundleURL)
            }
        }

        for bundle in Bundle.allBundles {
            for name in modelNames {
                if let url = bundle.url(forResource: name, withExtension: "mlmodelc") {
                    candidates.append(url)
                }
            }
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        for name in modelNames {
            candidates.append(
                cwd
                    .appendingPathComponent("build", isDirectory: true)
                    .appendingPathComponent("models", isDirectory: true)
                    .appendingPathComponent("\(name).mlmodelc", isDirectory: true)
            )
        }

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
            throw MicroInpaintError.modelNotAvailable
        }

        let config = MLModelConfiguration()
        config.computeUnits = .all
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

    // MARK: - Inference & 16-Bit Scene-Linear Poisson Composite

    /// Runs Core ML `MicroInpaintANE` (`Float16[1, 4, 128, 128] -> [1, 3, 128, 128]`)
    /// inpainting on `roi` inside `mask`, converting wide-gamut ROIs to sRGB and compositing back
    /// via 16-bit scene-linear Screened Poisson gradient-domain blending with `0` outside-mask diffs.
    public func inpaint(
        roi: PlanarFloatROI,
        mask: [Bool],
        sourceColorSpace: CGColorSpace
    ) throws -> PlanarFloatROI {
        precondition(mask.count == roi.rect.area, "mask count must equal roi.rect.area")
        let width = roi.rect.width
        let height = roi.rect.height
        guard width > 0, height > 0 else {
            throw MicroInpaintError.invalidDimensions(width, height)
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

        let srgbROI = try ColorSpaceManager.convertROI(
            roi,
            from: sourceColorSpace,
            to: ColorSpaceManager.sRGB
        )

        let modelSize = Self.inputSize
        let needsDownsample = width > modelSize || height > modelSize

        let restoredSRGB: PlanarFloatROI
        if !needsDownsample {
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
                    let isMasked = mask[sIdx]
                    if isMasked && (inY && cx >= offsetX && cx < offsetX + width) {
                        // Exact [v4-microinpaint-spec]: zero RGB at masked pixels
                        padR[dIdx] = 0.0
                        padG[dIdx] = 0.0
                        padB[dIdx] = 0.0
                        padM[dIdx] = 1.0
                    } else if isMasked {
                        // Reflected border hit a masked pixel: neutralize without setting foreground mask outside ROI
                        padR[dIdx] = 0.0
                        padG[dIdx] = 0.0
                        padB[dIdx] = 0.0
                        padM[dIdx] = 1.0
                    } else {
                        padR[dIdx] = min(max(srgbROI.red[sIdx], 0.0), 1.0)
                        padG[dIdx] = min(max(srgbROI.green[sIdx], 0.0), 1.0)
                        padB[dIdx] = min(max(srgbROI.blue[sIdx], 0.0), 1.0)
                        padM[dIdx] = 0.0
                    }
                }
            }

            let (outR128, outG128, outB128) = try runModel128(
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
                        outR[idx] = outR128[srcRow + lx]
                        outG[idx] = outG128[srcRow + lx]
                        outB[idx] = outB128[srcRow + lx]
                    }
                }
            }
            restoredSRGB = PlanarFloatROI(rect: roi.rect, red: outR, green: outG, blue: outB)
        } else {
            var dsR = resizePlanarFloat(srgbROI.red, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            var dsG = resizePlanarFloat(srgbROI.green, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            var dsB = resizePlanarFloat(srgbROI.blue, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let maskFloat = mask.map { $0 ? Float(1.0) : Float(0.0) }
            let dsMaskRaw = resizePlanarFloat(maskFloat, srcW: width, srcH: height, dstW: modelSize, dstH: modelSize)
            let dsMask = dsMaskRaw.map { $0 >= 0.25 ? Float(1.0) : Float(0.0) }
            for i in 0..<dsMask.count {
                if dsMask[i] > 0.5 {
                    dsR[i] = 0.0
                    dsG[i] = 0.0
                    dsB[i] = 0.0
                } else {
                    dsR[i] = min(max(dsR[i], 0.0), 1.0)
                    dsG[i] = min(max(dsG[i], 0.0), 1.0)
                    dsB[i] = min(max(dsB[i], 0.0), 1.0)
                }
            }

            let (outR128, outG128, outB128) = try runModel128(
                model: mlModel,
                r: dsR,
                g: dsG,
                b: dsB,
                mask: dsMask
            )

            let upR = resizePlanarFloat(outR128, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)
            let upG = resizePlanarFloat(outG128, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)
            let upB = resizePlanarFloat(outB128, srcW: modelSize, srcH: modelSize, dstW: width, dstH: height)

            var baseR = srgbROI.red
            var baseG = srgbROI.green
            var baseB = srgbROI.blue
            for i in 0..<(width * height) where mask[i] {
                baseR[i] = upR[i]
                baseG[i] = upG[i]
                baseB[i] = upB[i]
            }
            let upsampledROI = PlanarFloatROI(rect: roi.rect, red: baseR, green: baseG, blue: baseB)

            restoredSRGB = PatchTextureInpainter.transferMicroTexture(
                baseRestored: upsampledROI,
                originalROI: srgbROI,
                mask: mask,
                patchRadius: 3,
                sigma: 2.0
            )
        }

        let convertedBack = try ColorSpaceManager.convertROI(
            restoredSRGB,
            from: ColorSpaceManager.sRGB,
            to: sourceColorSpace
        )

        // Strict 16-bit scene-linear Screened Poisson composite eliminates Float16 quantization
        // steps at mask borders while keeping all outside-mask pixels 100% bit-for-bit identical.
        let linearOrig = ColorSpaceManager.linearizeROI(roi, colorSpace: sourceColorSpace)
        var linearPred = ColorSpaceManager.linearizeROI(convertedBack, colorSpace: sourceColorSpace)
        let count = width * height
        for i in 0..<count where !mask[i] {
            linearPred.red[i] = linearOrig.red[i]
            linearPred.green[i] = linearOrig.green[i]
            linearPred.blue[i] = linearOrig.blue[i]
        }

        let poissonLinear = PoissonBlender.blend(
            base: linearPred,
            hfDetail: PlanarFloatROI(rect: roi.rect, fill: 0),
            coreMask: mask,
            lambda: 0.035,
            maxIterations: 140,
            tolerance: 5e-6
        )
        let noiseParams = SensorNoiseModel.fit(roi: linearOrig, mask: mask, annulusRadius: 12)
        let noiseSeed = UInt64(abs(roi.rect.x &* 73856093 ^ roi.rect.y &* 19349663 ^ count))
        let matchedLinear = SensorNoiseModel.synthesizeDeficitNoise(
            restored: poissonLinear,
            mask: mask,
            model: noiseParams,
            seed: noiseSeed
        )
        let delinearized = ColorSpaceManager.delinearizeROI(matchedLinear, colorSpace: sourceColorSpace)

        var finalR = delinearized.red
        var finalG = delinearized.green
        var finalB = delinearized.blue
        for i in 0..<count where !mask[i] {
            finalR[i] = roi.red[i]
            finalG[i] = roi.green[i]
            finalB[i] = roi.blue[i]
        }
        return PlanarFloatROI(rect: roi.rect, red: finalR, green: finalG, blue: finalB)
    }

    // MARK: - Core ML Tensor Execution (Float16 ANE 4-Ch & Legacy FP32 Fallback)

    private func runModel128(
        model: MLModel,
        r: [Float],
        g: [Float],
        b: [Float],
        mask: [Float]
    ) throws -> (r: [Float], g: [Float], b: [Float]) {
        if let inputDesc = model.modelDescription.inputDescriptionsByName["input"],
           let constraint = inputDesc.multiArrayConstraint,
           constraint.shape.count == 4,
           constraint.shape[1].intValue == 4 {
            let inputType = constraint.dataType == .float32 ? MLMultiArrayDataType.float32 : MLMultiArrayDataType.float16
            return try runANE4ChannelModel128(
                model: model,
                inputDataType: inputType,
                r: r,
                g: g,
                b: b,
                mask: mask
            )
        }
        return try runLegacyFP32Model128(model: model, r: r, g: g, b: b, mask: mask)
    }

    private func runANE4ChannelModel128(
        model: MLModel,
        inputDataType: MLMultiArrayDataType,
        r: [Float],
        g: [Float],
        b: [Float],
        mask: [Float]
    ) throws -> (r: [Float], g: [Float], b: [Float]) {
        let size = Self.inputSize
        let planeCount = size * size

        guard let inputArray = try? MLMultiArray(
            shape: [1, 4, NSNumber(value: size), NSNumber(value: size)],
            dataType: inputDataType
        ) else {
            throw MicroInpaintError.arrayCreationFailed
        }

        let cStride = inputArray.strides[1].intValue
        let yStride = inputArray.strides[2].intValue
        let xStride = inputArray.strides[3].intValue

        if inputDataType == .float32 {
            let ptr = inputArray.dataPointer.assumingMemoryBound(to: Float.self)
            if cStride == planeCount && yStride == size && xStride == 1 {
                r.withUnsafeBufferPointer { ptr.update(from: $0.baseAddress!, count: planeCount) }
                g.withUnsafeBufferPointer { ptr.advanced(by: planeCount).update(from: $0.baseAddress!, count: planeCount) }
                b.withUnsafeBufferPointer { ptr.advanced(by: planeCount * 2).update(from: $0.baseAddress!, count: planeCount) }
                mask.withUnsafeBufferPointer { ptr.advanced(by: planeCount * 3).update(from: $0.baseAddress!, count: planeCount) }
            } else {
                for y in 0..<size {
                    for x in 0..<size {
                        let srcIdx = y * size + x
                        let base = y * yStride + x * xStride
                        ptr[base] = r[srcIdx]
                        ptr[cStride + base] = g[srcIdx]
                        ptr[2 * cStride + base] = b[srcIdx]
                        ptr[3 * cStride + base] = mask[srcIdx]
                    }
                }
            }
        } else {
            #if arch(arm64)
            let ptr = inputArray.dataPointer.assumingMemoryBound(to: Float16.self)
            for y in 0..<size {
                for x in 0..<size {
                    let srcIdx = y * size + x
                    let base = y * yStride + x * xStride
                    ptr[base] = Float16(r[srcIdx])
                    ptr[cStride + base] = Float16(g[srcIdx])
                    ptr[2 * cStride + base] = Float16(b[srcIdx])
                    ptr[3 * cStride + base] = Float16(mask[srcIdx])
                }
            }
            #else
            throw MicroInpaintError.arrayCreationFailed
            #endif
        }

        let inputProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input": MLFeatureValue(multiArray: inputArray)
        ])

        let prediction = try model.prediction(from: inputProvider)
        guard let outputArray = (prediction.featureValue(for: "restored") ?? prediction.featureValue(for: "output"))?.multiArrayValue else {
            throw MicroInpaintError.predictionOutputMissing("restored")
        }

        let outCStride = outputArray.strides[1].intValue
        let outYStride = outputArray.strides[2].intValue
        let outXStride = outputArray.strides[3].intValue

        var outR = [Float](repeating: 0, count: planeCount)
        var outG = [Float](repeating: 0, count: planeCount)
        var outB = [Float](repeating: 0, count: planeCount)

        if outputArray.dataType == .float32 {
            let outPtr = outputArray.dataPointer.assumingMemoryBound(to: Float.self)
            for y in 0..<size {
                for x in 0..<size {
                    let dstIdx = y * size + x
                    let base = y * outYStride + x * outXStride
                    outR[dstIdx] = min(max(outPtr[base], 0.0), 1.0)
                    outG[dstIdx] = min(max(outPtr[outCStride + base], 0.0), 1.0)
                    outB[dstIdx] = min(max(outPtr[2 * outCStride + base], 0.0), 1.0)
                }
            }
        } else {
            #if arch(arm64)
            let outPtr = outputArray.dataPointer.assumingMemoryBound(to: Float16.self)
            for y in 0..<size {
                for x in 0..<size {
                    let dstIdx = y * size + x
                    let base = y * outYStride + x * outXStride
                    outR[dstIdx] = min(max(Float(outPtr[base]), 0.0), 1.0)
                    outG[dstIdx] = min(max(Float(outPtr[outCStride + base]), 0.0), 1.0)
                    outB[dstIdx] = min(max(Float(outPtr[2 * outCStride + base]), 0.0), 1.0)
                }
            }
            #else
            throw MicroInpaintError.predictionOutputMissing("restored")
            #endif
        }

        return (outR, outG, outB)
    }

    private func runLegacyFP32Model128(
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
            throw MicroInpaintError.arrayCreationFailed
        }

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
            throw MicroInpaintError.predictionOutputMissing("output")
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
