import Accelerate
import CoreML
import Foundation

/// Dense fixed-shape `[1, 6, 512, 512]` -> `[1, 4, 512, 512]` probability maps
/// produced by `DustSegANEDetector` over a bounded ROI.
public struct DenseANEProbabilityMaps: Sendable {
    public let rect: PixelRect
    public let brightDust: [Float]
    public let darkDust: [Float]
    public let hair: [Float]
    public let protect: [Float]
    public let tileCount: Int
    public let skippedTileCount: Int
    public let elapsedMs: Double
    public let featuresMs: Double
    public let predictMs: Double
    public let modelStatus: String

    public init(
        rect: PixelRect,
        brightDust: [Float],
        darkDust: [Float],
        hair: [Float],
        protect: [Float],
        tileCount: Int,
        skippedTileCount: Int,
        elapsedMs: Double,
        modelStatus: String,
        featuresMs: Double = 0,
        predictMs: Double = 0
    ) {
        self.rect = rect
        self.brightDust = brightDust
        self.darkDust = darkDust
        self.hair = hair
        self.protect = protect
        self.tileCount = tileCount
        self.skippedTileCount = skippedTileCount
        self.elapsedMs = elapsedMs
        self.featuresMs = featuresMs
        self.predictMs = predictMs
        self.modelStatus = modelStatus
    }
}

/// Global `0.5×` (bounded `<= 960 px`, `<= 4` `512×512` ANE tiles) context probability maps
/// used for dual-scale fusion (`1.0×` native + `0.5×` global context).
public struct DualScaleContextMaps: Sendable {
    public let activeRect: PixelRect
    public let width: Int
    public let height: Int
    public let brightDust: [Float]
    public let darkDust: [Float]
    public let hair: [Float]
    public let protect: [Float]
    public let tileCount: Int
    public let elapsedMs: Double
}

/// Sensitivity-driven hysteresis thresholds for `DustSegANEDetector` and `.hybrid` fusion.
public struct ANEHysteresisThresholds: Sendable, Equatable {
    public let seedThresh: Float
    public let growThresh: Float
    public let hairSeedThresh: Float
    public let hairGrowThresh: Float
    public let minCoreScore: Float
}

/// Core ML dense semantic dust/hair/protect segmentation wrapper targeting Apple Neural Engine (v2).
///
/// Tensor contract (`[v4-dustseg-spec]`):
/// - Input `[1, 6, 512, 512]` (`Float16` or `Float32`):
///   - `ch0..2`: sRGB R, G, B clamped to `[0, 1]`
///   - `ch3`: perceptual CIE L* 2D local residual `clamp((lStar - median15(lStar)) * 4.0 + 0.5, 0, 1)`
///   - `ch4`: perceptual CIE L* 0°…180° structure-tensor tangent 1D median residual `clamp((lStar - tangentMedian19(lStar, tx, ty)) * 4.0 + 0.5, 0, 1)`
///   - `ch5`: Sobel edge/gradient magnitude of CIE L* `clamp(sobel(lStar), 0, 1)`
/// - Output `[1, 4, 512, 512]` (`Float16` or `Float32`):
///   - `ch0`: `brightDust` probability
///   - `ch1`: `darkDust` probability
///   - `ch2`: `hair` probability
///   - `ch3`: `protect` probability (wood grain, digits/text, specular edges, FDM layer peaks)
public final class DustSegANEDetector: @unchecked Sendable {
    public static let shared = DustSegANEDetector()
    public static let tileSize = 512
    public static let tileStride = 448
    public static let inputChannels = 6
    public static let outputChannels = 4

    private let lock = NSLock()
    private let inferLock = NSLock()
    private static let compileCacheLock = NSLock()
    private nonisolated(unsafe) static var compiledPackageCache: [String: URL] = [:]

    private let customModelURL: URL?
    private var loadedModel: MLModel?
    private var resolvedSourceURL: URL?
    private var inputName: String = "input"
    private var outputName: String = "probabilities"
    private var inputDataType: MLMultiArrayDataType = .float16
    private var outputIsLogits: Bool = false
    private var pooledInputArray: MLMultiArray?

    private static let hannWeight1D: [Float] = {
        let n = tileSize
        var w = [Float](repeating: 0, count: n)
        let denom = Float(n - 1)
        for i in 0..<n {
            let h = 0.5 * (1.0 - cosf(2.0 * Float.pi * Float(i) / denom))
            w[i] = max(0.04, h)
        }
        return w
    }()

    public init(customModelURL: URL? = nil) {
        self.customModelURL = customModelURL
    }

    // MARK: - Model Discovery & Loading

    public static func candidateModelURLs() -> [URL] {
        var candidates: [URL] = []

        if let envPath = ProcessInfo.processInfo.environment["DUSTGONE_SEG_ANE_PATH"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }

        #if SWIFT_PACKAGE
        if let modCompiled = Bundle.module.url(forResource: "DustSegANE", withExtension: "mlmodelc") {
            candidates.append(modCompiled)
        }
        if let modPkg = Bundle.module.url(forResource: "DustSegANE", withExtension: "mlpackage") {
            candidates.append(modPkg)
        }
        #endif

        if let mainCompiled = Bundle.main.url(forResource: "DustSegANE", withExtension: "mlmodelc") {
            candidates.append(mainCompiled)
        }
        if let mainPkg = Bundle.main.url(forResource: "DustSegANE", withExtension: "mlpackage") {
            candidates.append(mainPkg)
        }

        for bundle in Bundle.allBundles {
            if let url = bundle.url(forResource: "DustSegANE", withExtension: "mlmodelc") {
                candidates.append(url)
            }
            if let pkg = bundle.url(forResource: "DustSegANE", withExtension: "mlpackage") {
                candidates.append(pkg)
            }
        }

        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            let modelsDir = appSupport
                .appendingPathComponent("DustGone", isDirectory: true)
                .appendingPathComponent("Models", isDirectory: true)
            candidates.append(modelsDir.appendingPathComponent("DustSegANE.mlmodelc", isDirectory: true))
            candidates.append(modelsDir.appendingPathComponent("DustSegANE.mlpackage", isDirectory: true))
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let buildModels = cwd
            .appendingPathComponent("build", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        candidates.append(buildModels.appendingPathComponent("DustSegANE.mlmodelc", isDirectory: true))
        candidates.append(buildModels.appendingPathComponent("DustSegANE.mlpackage", isDirectory: true))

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

    public func isModelAvailableForInstance() -> Bool {
        if let customModelURL {
            var isDir: ObjCBool = false
            return FileManager.default.fileExists(atPath: customModelURL.path, isDirectory: &isDir) && isDir.boolValue
        }
        return Self.isModelAvailable()
    }

    public func modelStatusDescription() -> String {
        if let url = customModelURL ?? Self.resolveModelURL() {
            return "Ready (\(url.lastPathComponent))"
        }
        return "Not installed (fallback to classicalPhysics)"
    }

    public func unload() {
        lock.lock()
        loadedModel = nil
        resolvedSourceURL = nil
        pooledInputArray = nil
        lock.unlock()
    }

    private struct LoadedModelInfo {
        let model: MLModel
        let inputKey: String
        let outputKey: String
        let inputType: MLMultiArrayDataType
        let outputIsLogits: Bool
        let sourceName: String
    }

    private func ensureModelLoaded() -> LoadedModelInfo? {
        lock.lock()
        defer { lock.unlock() }

        if let loadedModel {
            return LoadedModelInfo(
                model: loadedModel,
                inputKey: inputName,
                outputKey: outputName,
                inputType: inputDataType,
                outputIsLogits: outputIsLogits,
                sourceName: resolvedSourceURL?.lastPathComponent ?? "DustSegANE.mlmodelc"
            )
        }

        guard let url = customModelURL ?? Self.resolveModelURL() else {
            return nil
        }

        do {
            let compiledURL: URL
            if url.pathExtension == "mlpackage" || url.pathExtension == "mlmodel" {
                let cacheKey = url.standardizedFileURL.path
                Self.compileCacheLock.lock()
                let cached = Self.compiledPackageCache[cacheKey]
                Self.compileCacheLock.unlock()
                if let cached, FileManager.default.fileExists(atPath: cached.path) {
                    compiledURL = cached
                } else {
                    let compiled = try MLModel.compileModel(at: url)
                    Self.compileCacheLock.lock()
                    Self.compiledPackageCache[cacheKey] = compiled
                    Self.compileCacheLock.unlock()
                    compiledURL = compiled
                }
            } else {
                compiledURL = url
            }

            let config = MLModelConfiguration()
            config.computeUnits = .all
            let model = try MLModel(contentsOf: compiledURL, configuration: config)

            let inputs = model.modelDescription.inputDescriptionsByName
            var inKey = "input"
            var inType: MLMultiArrayDataType = .float16
            if let desc = inputs["input"], desc.type == .multiArray {
                inKey = "input"
                inType = desc.multiArrayConstraint?.dataType ?? .float16
            } else {
                for (name, desc) in inputs where desc.type == .multiArray {
                    if let shape = desc.multiArrayConstraint?.shape,
                       shape.count == 4,
                       shape[1].intValue == Self.inputChannels {
                        inKey = name
                        inType = desc.multiArrayConstraint?.dataType ?? .float16
                        break
                    }
                }
            }

            let outputs = model.modelDescription.outputDescriptionsByName
            var outKey = "probabilities"
            var isLogits = false
            if outputs["probabilities"] != nil {
                outKey = "probabilities"
            } else if outputs["probs"] != nil {
                outKey = "probs"
            } else if outputs["logits"] != nil {
                outKey = "logits"
                isLogits = true
            } else {
                for (name, desc) in outputs where desc.type == .multiArray {
                    outKey = name
                    if name.lowercased().contains("logit") {
                        isLogits = true
                    }
                    break
                }
            }

            self.loadedModel = model
            self.resolvedSourceURL = url
            self.inputName = inKey
            self.outputName = outKey
            self.inputDataType = (inType == .float32) ? .float32 : .float16
            self.outputIsLogits = isLogits
            self.pooledInputArray = nil

            return LoadedModelInfo(
                model: model,
                inputKey: inKey,
                outputKey: outKey,
                inputType: self.inputDataType,
                outputIsLogits: isLogits,
                sourceName: url.lastPathComponent
            )
        } catch {
            return nil
        }
    }

    public static func hysteresisThresholds(for settings: RetouchSettings) -> ANEHysteresisThresholds {
        let sens = min(max(settings.sensitivity, 0.0), 1.0)
        let hSens = min(max(0.65 * settings.hairSensitivity + 0.35 * sens, 0.0), 1.0)
        let seedThresh: Float = max(0.32, 0.58 - 0.26 * sens)
        let growThresh: Float = max(0.26, 0.42 - 0.15 * sens)
        let hairSeedThresh: Float = max(0.28, 0.54 - 0.24 * hSens)
        let hairGrowThresh: Float = max(0.16, 0.32 - 0.15 * hSens)
        let minCoreScore: Float = max(0.28, seedThresh - 0.08)
        return ANEHysteresisThresholds(
            seedThresh: seedThresh,
            growThresh: growThresh,
            hairSeedThresh: hairSeedThresh,
            hairGrowThresh: hairGrowThresh,
            minCoreScore: minCoreScore
        )
    }

    // MARK: - Overlapping 512x512 Tile Inference Over Active ROI

    private func buildDownsampledROIAndZone(
        in buffer: ImageBuffer16,
        activeRect: PixelRect,
        scale: Double,
        zones: [RetouchZone],
        useZoneMasking: Bool
    ) -> (width: Int, height: Int, roi: PlanarFloatROI, zoneMask: [UInt8])? {
        let clamped = activeRect.clamped(toWidth: buffer.width, height: buffer.height)
        guard !clamped.isEmpty, scale > 0.0 else { return nil }
        guard buffer.pixels.count >= buffer.width * buffer.height * 3 else { return nil }

        let dstW = max(16, Int((Double(clamped.width) * scale).rounded()))
        let dstH = max(16, Int((Double(clamped.height) * scale).rounded()))
        let dstCount = dstW * dstH
        let stepX = Double(clamped.width) / Double(dstW)
        let stepY = Double(clamped.height) / Double(dstH)
        let imgW = buffer.width
        let imgH = buffer.height

        var red = [Float](repeating: 0, count: dstCount)
        var green = [Float](repeating: 0, count: dstCount)
        var blue = [Float](repeating: 0, count: dstCount)
        let inv65535: Float = 1.0 / 65535.0

        buffer.pixels.withUnsafeBufferPointer { pxPtr in
            guard let px = pxPtr.baseAddress else { return }
            red.withUnsafeMutableBufferPointer { rPtr in
                green.withUnsafeMutableBufferPointer { gPtr in
                    blue.withUnsafeMutableBufferPointer { bPtr in
                        guard let rDst = rPtr.baseAddress,
                              let gDst = gPtr.baseAddress,
                              let bDst = bPtr.baseAddress else { return }
                        for dy in 0..<dstH {
                            let sy0 = min(max(Int(Double(clamped.y) + (Double(dy) + 0.25) * stepY), 0), imgH - 1)
                            let sy1 = min(max(Int(Double(clamped.y) + (Double(dy) + 0.75) * stepY), 0), imgH - 1)
                            let row0 = sy0 * imgW
                            let row1 = sy1 * imgW
                            let dRow = dy * dstW
                            for dx in 0..<dstW {
                                let sx0 = min(max(Int(Double(clamped.x) + (Double(dx) + 0.25) * stepX), 0), imgW - 1)
                                let sx1 = min(max(Int(Double(clamped.x) + (Double(dx) + 0.75) * stepX), 0), imgW - 1)
                                let i00 = (row0 + sx0) * 3
                                let i01 = (row0 + sx1) * 3
                                let i10 = (row1 + sx0) * 3
                                let i11 = (row1 + sx1) * 3
                                let dIdx = dRow + dx
                                rDst[dIdx] = (0.25 * inv65535) * (Float(px[i00]) + Float(px[i01]) + Float(px[i10]) + Float(px[i11]))
                                gDst[dIdx] = (0.25 * inv65535) * (Float(px[i00 + 1]) + Float(px[i01 + 1]) + Float(px[i10 + 1]) + Float(px[i11 + 1]))
                                bDst[dIdx] = (0.25 * inv65535) * (Float(px[i00 + 2]) + Float(px[i01 + 2]) + Float(px[i10 + 2]) + Float(px[i11 + 2]))
                            }
                        }
                    }
                }
            }
        }

        let hasConstraints = !zones.isEmpty && (useZoneMasking || zones.contains { $0.enabled && $0.kind == .protect })
        var dstZone = [UInt8](repeating: 255, count: dstCount)
        if hasConstraints {
            for dy in 0..<dstH {
                let sy0 = min(max(clamped.y + Int((Double(dy) + 0.25) * stepY), 0), imgH - 1)
                let sy1 = min(max(clamped.y + Int((Double(dy) + 0.75) * stepY), 0), imgH - 1)
                let dRow = dy * dstW
                for dx in 0..<dstW {
                    let sx0 = min(max(clamped.x + Int((Double(dx) + 0.25) * stepX), 0), imgW - 1)
                    let sx1 = min(max(clamped.x + Int((Double(dx) + 0.75) * stepX), 0), imgW - 1)
                    let allowed = ZoneMaskCombiner.isPixelAllowed(x: sx0, y: sy0, zones: zones, useZoneMasking: useZoneMasking)
                        || ZoneMaskCombiner.isPixelAllowed(x: sx1, y: sy0, zones: zones, useZoneMasking: useZoneMasking)
                        || ZoneMaskCombiner.isPixelAllowed(x: sx0, y: sy1, zones: zones, useZoneMasking: useZoneMasking)
                        || ZoneMaskCombiner.isPixelAllowed(x: sx1, y: sy1, zones: zones, useZoneMasking: useZoneMasking)
                    if !allowed {
                        dstZone[dRow + dx] = 0
                    }
                }
            }
        }

        let dstRect = PixelRect(x: 0, y: 0, width: dstW, height: dstH)
        let roi = PlanarFloatROI(rect: dstRect, red: red, green: green, blue: blue)
        return (dstW, dstH, roi, dstZone)
    }

    /// Runs a true tiled `0.5×` mid-scale pass (`1024×1024` effective FOV per `512×512` tile, skipping
    /// empty background tiles) over `activeRect`, activating genuine `0.5×` long-hair/bokeh defect lift
    /// and mid-scale geometry protection across 12–60 MP images.
    public func predictMidScaleMaps(
        in buffer: ImageBuffer16,
        activeRect: PixelRect,
        zones: [RetouchZone] = [],
        useZoneMasking: Bool = true
    ) throws -> DualScaleContextMaps? {
        try Task.checkCancellation()
        guard let modelInfo = ensureModelLoaded() else { return nil }

        let clamped = activeRect.clamped(toWidth: buffer.width, height: buffer.height)
        let maxSide = max(clamped.width, clamped.height)
        guard !clamped.isEmpty, maxSide >= 768 else { return nil }

        let startTime = CFAbsoluteTimeGetCurrent()
        let scale = min(0.5, 2048.0 / Double(maxSide))
        guard let down = buildDownsampledROIAndZone(
            in: buffer,
            activeRect: clamped,
            scale: scale,
            zones: zones,
            useZoneMasking: useZoneMasking
        ) else { return nil }

        guard let maps = try predictMapsForROI(
            roiRGB: down.roi,
            outputRect: down.roi.rect,
            effectiveZone: down.zoneMask,
            modelInfo: modelInfo
        ) else { return nil }

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return DualScaleContextMaps(
            activeRect: clamped,
            width: down.width,
            height: down.height,
            brightDust: maps.brightDust,
            darkDust: maps.darkDust,
            hair: maps.hair,
            protect: maps.protect,
            tileCount: maps.tileCount,
            elapsedMs: elapsedMs
        )
    }

    /// Runs a compact `<= 512 px` single-tile global context pass over `activeRect`.
    public func predictContextMaps(
        in buffer: ImageBuffer16,
        activeRect: PixelRect,
        zones: [RetouchZone] = [],
        useZoneMasking: Bool = true
    ) throws -> DualScaleContextMaps? {
        try Task.checkCancellation()
        guard let modelInfo = ensureModelLoaded() else { return nil }

        let clamped = activeRect.clamped(toWidth: buffer.width, height: buffer.height)
        let maxSide = max(clamped.width, clamped.height)
        guard !clamped.isEmpty, maxSide >= 768 else { return nil }

        let startTime = CFAbsoluteTimeGetCurrent()
        let scale = min(0.5, 512.0 / Double(maxSide))
        guard let down = buildDownsampledROIAndZone(
            in: buffer,
            activeRect: clamped,
            scale: scale,
            zones: zones,
            useZoneMasking: useZoneMasking
        ) else { return nil }

        guard let maps = try predictMapsForROI(
            roiRGB: down.roi,
            outputRect: down.roi.rect,
            effectiveZone: down.zoneMask,
            modelInfo: modelInfo
        ) else { return nil }

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return DualScaleContextMaps(
            activeRect: clamped,
            width: down.width,
            height: down.height,
            brightDust: maps.brightDust,
            darkDust: maps.darkDust,
            hair: maps.hair,
            protect: maps.protect,
            tileCount: maps.tileCount,
            elapsedMs: elapsedMs
        )
    }

    /// Runs `DustSegANE` across `roiRect` using overlapping `512x512` (stride `448`) Hann-blended
    /// tiles, skipping any tile whose `effectiveZoneMask` has 0 allowed pixels, and optionally
    /// fusing a `0.5×` global context pass (`DualScaleContextMaps`).
    /// Returns `nil` cleanly if `DustSegANE.mlmodelc` is not available or fails to load.
    public func predictMaps(
        in buffer: ImageBuffer16,
        roiRect: PixelRect,
        zones: [RetouchZone] = [],
        useZoneMasking: Bool = true,
        precomputedLStar: [Float]? = nil,
        precomputedROI: PlanarFloatROI? = nil,
        precomputedEffectiveZone: [UInt8]? = nil,
        contextMaps: DualScaleContextMaps? = nil,
        enableDualScaleContext: Bool = true,
        defocusLiftStrength: Float = 0.58
    ) throws -> DenseANEProbabilityMaps? {
        try Task.checkCancellation()
        guard let modelInfo = ensureModelLoaded() else { return nil }

        let clampedROI = roiRect.clamped(toWidth: buffer.width, height: buffer.height)
        guard !clampedROI.isEmpty else { return nil }

        let resolvedContext: DualScaleContextMaps?
        if let contextMaps {
            resolvedContext = contextMaps
        } else if enableDualScaleContext && max(clampedROI.width, clampedROI.height) >= 768 {
            resolvedContext = try predictMidScaleMaps(
                in: buffer,
                activeRect: clampedROI,
                zones: zones,
                useZoneMasking: useZoneMasking
            )
        } else {
            resolvedContext = nil
        }

        let effectiveZone: [UInt8]
        if let preZone = precomputedEffectiveZone, preZone.count == clampedROI.area {
            effectiveZone = preZone
        } else {
            let imageSize = PixelSize(width: buffer.width, height: buffer.height)
            effectiveZone = ZoneMaskCombiner.effectiveMask(
                for: clampedROI,
                imageSize: imageSize,
                zones: zones,
                useZoneMasking: useZoneMasking
            )
        }
        let roiRGB: PlanarFloatROI
        if let preROI = precomputedROI, preROI.rect == clampedROI {
            roiRGB = preROI
        } else {
            roiRGB = buffer.extractFloat32ROI(rect: clampedROI)
        }
        guard let nativeMaps = try predictMapsForROI(
            roiRGB: roiRGB,
            outputRect: clampedROI,
            effectiveZone: effectiveZone,
            modelInfo: modelInfo,
            precomputedLStar: precomputedLStar
        ) else {
            return nil
        }

        if let ctx = resolvedContext, ctx.width > 0, ctx.height > 0 {
            return fuseDualScaleMaps(
                native: nativeMaps,
                context: ctx,
                addedContextMs: contextMaps == nil ? ctx.elapsedMs : 0.0,
                defocusLiftStrength: defocusLiftStrength
            )
        }
        return nativeMaps
    }

    private func fuseDualScaleMaps(
        native: DenseANEProbabilityMaps,
        context ctx: DualScaleContextMaps,
        addedContextMs: Double,
        defocusLiftStrength: Float = 0.58
    ) -> DenseANEProbabilityMaps {
        let w = native.rect.width
        let h = native.rect.height
        let area = w * h
        guard area > 0, ctx.width > 0, ctx.height > 0 else { return native }

        let cw = ctx.width
        let ch = ctx.height
        let scaleX = Float(cw) / Float(max(1, ctx.activeRect.width))
        let scaleY = Float(ch) / Float(max(1, ctx.activeRect.height))
        let ctxScale = min(scaleX, scaleY)
        let defocusClamped = min(max(defocusLiftStrength, 0.0), 1.0)
        let allowDefectLift = (ctxScale >= 0.35) && (defocusClamped > 0.01)
        let maxCx = Float(cw - 1)
        let maxCy = Float(ch - 1)

        var x0Arr = [Int](repeating: 0, count: w)
        var x1Arr = [Int](repeating: 0, count: w)
        var wxArr = [Float](repeating: 0, count: w)
        for rx in 0..<w {
            let gx = native.rect.x + rx
            let fx = max(0, min(maxCx, (Float(gx - ctx.activeRect.x) + 0.5) * scaleX - 0.5))
            let x0 = Int(floor(fx))
            x0Arr[rx] = x0
            x1Arr[rx] = min(x0 + 1, cw - 1)
            wxArr[rx] = fx - Float(x0)
        }

        var fusedB = [Float](repeating: 0, count: area)
        var fusedD = [Float](repeating: 0, count: area)
        var fusedH = [Float](repeating: 0, count: area)
        var fusedP = [Float](repeating: 0, count: area)

        native.brightDust.withUnsafeBufferPointer { nBPtr in
            native.darkDust.withUnsafeBufferPointer { nDPtr in
                native.hair.withUnsafeBufferPointer { nHPtr in
                    native.protect.withUnsafeBufferPointer { nPPtr in
                        ctx.brightDust.withUnsafeBufferPointer { cBPtr in
                            ctx.darkDust.withUnsafeBufferPointer { cDPtr in
                                ctx.hair.withUnsafeBufferPointer { cHPtr in
                                    ctx.protect.withUnsafeBufferPointer { cPPtr in
                                        guard let nBA = nBPtr.baseAddress, let nDA = nDPtr.baseAddress,
                                              let nHA = nHPtr.baseAddress, let nPA = nPPtr.baseAddress,
                                              let cBA = cBPtr.baseAddress, let cDA = cDPtr.baseAddress,
                                              let cHA = cHPtr.baseAddress, let cPA = cPPtr.baseAddress else { return }

                                        for ry in 0..<h {
                                            let gy = native.rect.y + ry
                                            let fy = max(0, min(maxCy, (Float(gy - ctx.activeRect.y) + 0.5) * scaleY - 0.5))
                                            let y0 = Int(floor(fy))
                                            let y1 = min(y0 + 1, ch - 1)
                                            let wy = fy - Float(y0)
                                            let cRow0 = y0 * cw
                                            let cRow1 = y1 * cw
                                            let dRow = ry * w

                                            for rx in 0..<w {
                                                let i = dRow + rx
                                                let x0 = x0Arr[rx]
                                                let x1 = x1Arr[rx]
                                                let wx = wxArr[rx]

                                                let i00 = cRow0 + x0
                                                let i10 = cRow0 + x1
                                                let i01 = cRow1 + x0
                                                let i11 = cRow1 + x1

                                                @inline(__always)
                                                func bilerp(_ p: UnsafePointer<Float>) -> Float {
                                                    let top = p[i00] + wx * (p[i10] - p[i00])
                                                    let bot = p[i01] + wx * (p[i11] - p[i01])
                                                    return top + wy * (bot - top)
                                                }

                                                let cB = bilerp(cBA)
                                                let cD = bilerp(cDA)
                                                let cH = bilerp(cHA)
                                                let cP = bilerp(cPA)

                                                let nB = nBA[i]
                                                let nD = nDA[i]
                                                let nH = nHA[i]
                                                let nP = nPA[i]
                                                let nDef = max(nB, max(nD, nH))

                                                // Context protect vetoes broad wood grain, bevels, text headers & glares;
                                                // crisp native specks resist mild context border spillover.
                                                let cProtEff: Float = (nDef >= 0.65 && nP < 0.20 && cP < 0.72) ? (cP * 0.55) : cP
                                                let outP = max(nP, cProtEff)
                                                let ctxProtGate = max(0.0, min(1.0, (cProtEff - 0.45) / 0.30))
                                                let natDamp = 1.0 - 0.78 * ctxProtGate

                                                // Context defect lifts broad out-of-focus bokeh dust & long hairs ONLY at true ~0.5x
                                                // multi-scale context (ctxScale >= 0.35) without overriding clear 1.0x geometry rejections.
                                                let liftB: Float
                                                let liftD: Float
                                                let liftH: Float
                                                if allowDefectLift {
                                                    let ctxNotProt = 1.0 - min(1.0, max(0.0, cP - 0.26) / 0.26)
                                                    let natNotProt = 1.0 - min(1.0, max(0.0, nP - 0.26) / 0.26)
                                                    let liftScale = (0.72 + 0.28 * defocusClamped) * ctxNotProt * natNotProt
                                                    liftB = (cB >= 0.48 && (nB >= 0.06 || cB >= 0.56)) ? (0.82 * cB + 0.18 * nB) * liftScale : 0.0
                                                    liftD = (cD >= 0.54 && (nD >= 0.10 || cD >= 0.68)) ? (0.72 * cD + 0.28 * nD) * liftScale : 0.0
                                                    liftH = (cH >= 0.44 && (nH >= 0.10 || cH >= 0.60)) ? (0.78 * cH + 0.22 * nH) * liftScale : 0.0
                                                } else {
                                                    liftB = 0.0
                                                    liftD = 0.0
                                                    liftH = 0.0
                                                }
                                                fusedB[i] = max(nB * natDamp, liftB)
                                                fusedD[i] = max(nD * natDamp, liftD)
                                                fusedH[i] = max(nH * natDamp, liftH)
                                                fusedP[i] = outP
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

        return DenseANEProbabilityMaps(
            rect: native.rect,
            brightDust: fusedB,
            darkDust: fusedD,
            hair: fusedH,
            protect: fusedP,
            tileCount: native.tileCount,
            skippedTileCount: native.skippedTileCount,
            elapsedMs: native.elapsedMs + addedContextMs,
            modelStatus: native.modelStatus,
            featuresMs: native.featuresMs,
            predictMs: native.predictMs
        )
    }

    /// Optional 2x zoomed sub-pass inside a bounded confirmed focus rect (`<= 512x512` -> `<= 1024x1024`)
    /// so tiny `1..2 px` specks become `2..4 px` in `DustSegANE` without blowing latency or RAM.
    public func predictZoomedSubPassMaps(
        in buffer: ImageBuffer16,
        focusRect: PixelRect,
        zones: [RetouchZone] = [],
        useZoneMasking: Bool = true
    ) throws -> DenseANEProbabilityMaps? {
        try Task.checkCancellation()
        guard let modelInfo = ensureModelLoaded() else { return nil }

        let clamped = focusRect.clamped(toWidth: buffer.width, height: buffer.height)
        guard !clamped.isEmpty, clamped.width <= 512, clamped.height <= 512 else { return nil }

        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let effectiveZone = ZoneMaskCombiner.effectiveMask(
            for: clamped,
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: useZoneMasking
        )
        guard effectiveZone.contains(where: { $0 != 0 }) else { return nil }

        let srcROI = buffer.extractFloat32ROI(rect: clamped)
        let zw = clamped.width * 2
        let zh = clamped.height * 2
        let zRect = PixelRect(x: 0, y: 0, width: zw, height: zh)
        let zRed = MorphologyEngine.upsampleBilinear(srcROI.red, srcWidth: clamped.width, srcHeight: clamped.height, dstWidth: zw, dstHeight: zh)
        let zGreen = MorphologyEngine.upsampleBilinear(srcROI.green, srcWidth: clamped.width, srcHeight: clamped.height, dstWidth: zw, dstHeight: zh)
        let zBlue = MorphologyEngine.upsampleBilinear(srcROI.blue, srcWidth: clamped.width, srcHeight: clamped.height, dstWidth: zw, dstHeight: zh)
        let zROI = PlanarFloatROI(rect: zRect, red: zRed, green: zGreen, blue: zBlue)

        var zZone = [UInt8](repeating: 0, count: zw * zh)
        for y in 0..<clamped.height {
            let sRow = y * clamped.width
            let dRow0 = (2 * y) * zw
            let dRow1 = (2 * y + 1) * zw
            for x in 0..<clamped.width where effectiveZone[sRow + x] != 0 {
                let x2 = 2 * x
                zZone[dRow0 + x2] = 255
                zZone[dRow0 + x2 + 1] = 255
                zZone[dRow1 + x2] = 255
                zZone[dRow1 + x2 + 1] = 255
            }
        }

        guard let zoomed = try predictMapsForROI(
            roiRGB: zROI,
            outputRect: zRect,
            effectiveZone: zZone,
            modelInfo: modelInfo
        ) else { return nil }

        let area = clamped.area
        var outB = [Float](repeating: 0, count: area)
        var outD = [Float](repeating: 0, count: area)
        var outH = [Float](repeating: 0, count: area)
        var outP = [Float](repeating: 0, count: area)
        for y in 0..<clamped.height {
            let dRow = y * clamped.width
            let z0 = (2 * y) * zw
            let z1 = (2 * y + 1) * zw
            for x in 0..<clamped.width {
                let x2 = 2 * x
                let i00 = z0 + x2
                let i01 = i00 + 1
                let i10 = z1 + x2
                let i11 = i10 + 1
                let dIdx = dRow + x
                outB[dIdx] = max(max(zoomed.brightDust[i00], zoomed.brightDust[i01]), max(zoomed.brightDust[i10], zoomed.brightDust[i11]))
                outD[dIdx] = max(max(zoomed.darkDust[i00], zoomed.darkDust[i01]), max(zoomed.darkDust[i10], zoomed.darkDust[i11]))
                outH[dIdx] = max(max(zoomed.hair[i00], zoomed.hair[i01]), max(zoomed.hair[i10], zoomed.hair[i11]))
                outP[dIdx] = 0.25 * (zoomed.protect[i00] + zoomed.protect[i01] + zoomed.protect[i10] + zoomed.protect[i11])
            }
        }

        return DenseANEProbabilityMaps(
            rect: clamped,
            brightDust: outB,
            darkDust: outD,
            hair: outH,
            protect: outP,
            tileCount: zoomed.tileCount,
            skippedTileCount: zoomed.skippedTileCount,
            elapsedMs: zoomed.elapsedMs,
            modelStatus: zoomed.modelStatus
        )
    }

    private func predictMapsForROI(
        roiRGB: PlanarFloatROI,
        outputRect: PixelRect,
        effectiveZone: [UInt8],
        modelInfo: LoadedModelInfo,
        precomputedLStar: [Float]? = nil
    ) throws -> DenseANEProbabilityMaps? {
        let startTime = CFAbsoluteTimeGetCurrent()
        let w = outputRect.width
        let h = outputRect.height
        let area = w * h

        let tileOriginsX = computeTileOrigins(length: w, tileSize: Self.tileSize, stride: Self.tileStride)
        let tileOriginsY = computeTileOrigins(length: h, tileSize: Self.tileSize, stride: Self.tileStride)
        var activeTiles: [(tx: Int, ty: Int)] = []
        activeTiles.reserveCapacity(tileOriginsX.count * tileOriginsY.count)
        var skippedTiles = 0
        var minFX = w, minFY = h, maxFX = -1, maxFY = -1

        effectiveZone.withUnsafeBufferPointer { zPtr in
            guard let zp = zPtr.baseAddress else { return }
            for ty in tileOriginsY {
                let coverH = min(Self.tileSize, h - ty)
                for tx in tileOriginsX {
                    let coverW = min(Self.tileSize, w - tx)
                    var tileHasActive = false
                    outerCheck: for ly in 0..<coverH {
                        let row = (ty + ly) * w + tx
                        for lx in 0..<coverW {
                            if zp[row + lx] != 0 {
                                tileHasActive = true
                                break outerCheck
                            }
                        }
                    }
                    if tileHasActive {
                        activeTiles.append((tx, ty))
                        if tx < minFX { minFX = tx }
                        if ty < minFY { minFY = ty }
                        if tx + coverW - 1 > maxFX { maxFX = tx + coverW - 1 }
                        if ty + coverH - 1 > maxFY { maxFY = ty + coverH - 1 }
                    } else {
                        skippedTiles += 1
                    }
                }
            }
        }

        guard !activeTiles.isEmpty, maxFX >= minFX, maxFY >= minFY else {
            return DenseANEProbabilityMaps(
                rect: outputRect,
                brightDust: [Float](repeating: 0, count: area),
                darkDust: [Float](repeating: 0, count: area),
                hair: [Float](repeating: 0, count: area),
                protect: [Float](repeating: 0, count: area),
                tileCount: 0,
                skippedTileCount: skippedTiles,
                elapsedMs: (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0,
                modelStatus: modelInfo.sourceName
            )
        }

        // Crop feature engineering to union bbox of active 512x512 tiles (+16px context pad for exact 15x15 median/9x9 tensor)
        let featPad = 16
        let fx0 = max(0, minFX - featPad)
        let fy0 = max(0, minFY - featPad)
        let fx1 = min(w - 1, maxFX + featPad)
        let fy1 = min(h - 1, maxFY + featPad)
        let fw = fx1 - fx0 + 1
        let fh = fy1 - fy0 + 1

        let featStart = CFAbsoluteTimeGetCurrent()
        let features: SixChannelFeatures
        if fw * fh < (area * 82) / 100 {
            let fArea = fw * fh
            var subR = [Float](repeating: 0, count: fArea)
            var subG = [Float](repeating: 0, count: fArea)
            var subB = [Float](repeating: 0, count: fArea)
            var subL = (precomputedLStar?.count == area) ? [Float](repeating: 0, count: fArea) : nil
            for sy in 0..<fh {
                let sOff = (fy0 + sy) * w + fx0
                let dOff = sy * fw
                subR[dOff..<(dOff + fw)] = roiRGB.red[sOff..<(sOff + fw)]
                subG[dOff..<(dOff + fw)] = roiRGB.green[sOff..<(sOff + fw)]
                subB[dOff..<(dOff + fw)] = roiRGB.blue[sOff..<(sOff + fw)]
                if subL != nil, let pre = precomputedLStar {
                    subL![dOff..<(dOff + fw)] = pre[sOff..<(sOff + fw)]
                }
            }
            let subROI = PlanarFloatROI(
                rect: PixelRect(x: 0, y: 0, width: fw, height: fh),
                red: subR,
                green: subG,
                blue: subB
            )
            features = buildSixChannelFeatures(roi: subROI, precomputedLStar: subL)
        } else {
            features = buildSixChannelFeatures(roi: roiRGB, precomputedLStar: precomputedLStar)
        }
        let featuresMs = (CFAbsoluteTimeGetCurrent() - featStart) * 1000.0
        let featOffsetX = (fw * fh < (area * 82) / 100) ? fx0 : 0
        let featOffsetY = (fw * fh < (area * 82) / 100) ? fy0 : 0
        let featW = (fw * fh < (area * 82) / 100) ? fw : w
        let featH = (fw * fh < (area * 82) / 100) ? fh : h

        let predStart = CFAbsoluteTimeGetCurrent()

        var accumBright = [Float](repeating: 0, count: area)
        var accumDark = [Float](repeating: 0, count: area)
        var accumHair = [Float](repeating: 0, count: area)
        var accumProtect = [Float](repeating: 0, count: area)
        var accumWeight = [Float](repeating: 0, count: area)

        var tileCount = 0

        inferLock.lock()
        defer { inferLock.unlock() }

        if pooledInputArray == nil || pooledInputArray?.dataType != modelInfo.inputType {
            pooledInputArray = try? MLMultiArray(
                shape: [1, NSNumber(value: Self.inputChannels), NSNumber(value: Self.tileSize), NSNumber(value: Self.tileSize)],
                dataType: modelInfo.inputType
            )
        }
        guard let inputArray = pooledInputArray else { return nil }

        let plane512 = Self.tileSize * Self.tileSize
        let predOpts = MLPredictionOptions()

        for (tx, ty) in activeTiles {
            try Task.checkCancellation()

            // Fill [1, 6, 512, 512] pooled buffer with edge-clamped ROI channels
            fillInputTile(
                features: features,
                roiWidth: featW,
                roiHeight: featH,
                tileX: tx - featOffsetX,
                tileY: ty - featOffsetY,
                into: inputArray,
                dataType: modelInfo.inputType
            )

            let outFeature: MLFeatureProvider? = autoreleasepool {
                guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
                    modelInfo.inputKey: MLFeatureValue(multiArray: inputArray)
                ]) else {
                    return nil
                }
                return try? modelInfo.model.prediction(from: provider, options: predOpts)
            }

            guard let outArr = outFeature?.featureValue(for: modelInfo.outputKey)?.multiArrayValue,
                  outArr.count >= Self.outputChannels * plane512 else {
                return nil
            }

            tileCount += 1

            accumulateTileOutput(
                outArr: outArr,
                applySigmoid: modelInfo.outputIsLogits,
                roiWidth: w,
                roiHeight: h,
                tileX: tx,
                tileY: ty,
                accumBright: &accumBright,
                accumDark: &accumDark,
                accumHair: &accumHair,
                accumProtect: &accumProtect,
                accumWeight: &accumWeight
            )
        }

        // Normalize by accumulated Hann weights
        for i in 0..<area {
            let invW = accumWeight[i] > 1e-6 ? (1.0 / accumWeight[i]) : 0.0
            accumBright[i] *= invW
            accumDark[i] *= invW
            accumHair[i] *= invW
            accumProtect[i] *= invW
        }

        let predictMs = (CFAbsoluteTimeGetCurrent() - predStart) * 1000.0
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        return DenseANEProbabilityMaps(
            rect: outputRect,
            brightDust: accumBright,
            darkDust: accumDark,
            hair: accumHair,
            protect: accumProtect,
            tileCount: tileCount,
            skippedTileCount: skippedTiles,
            elapsedMs: elapsedMs,
            modelStatus: modelInfo.sourceName,
            featuresMs: featuresMs,
            predictMs: predictMs
        )
    }

    // MARK: - Standalone Dense ANE Candidate Extraction

    /// Runs `DustSegANE` in bounded macro-chunks (`1408x1408`, stride `1344`) across the active
    /// zone bounding rect and converts probability maps into `DefectCandidate`s.
    public func detectCandidates(
        in buffer: ImageBuffer16,
        profile: MaterialProfile,
        settings: RetouchSettings,
        zones: [RetouchZone]
    ) throws -> (candidates: [DefectCandidate], diagnostics: DetectionDiagnostics)? {
        try Task.checkCancellation()
        guard ensureModelLoaded() != nil else { return nil }

        let startTime = CFAbsoluteTimeGetCurrent()
        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let activeRect = ZoneMaskCombiner.activeBoundingRect(
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )
        let coverage = ZoneMaskCombiner.zoneCoverageFraction(
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )

        guard !activeRect.isEmpty else {
            let diag = DetectionDiagnostics(
                requestedBackend: settings.detectorBackend,
                effectiveBackend: .denseANE,
                aneModelAvailable: true,
                aneModelStatus: modelStatusDescription(),
                zoneCoverageFraction: coverage,
                stageTimingsMs: ["aneTotal": 0],
                rawProposalCount: 0,
                keptCandidateCount: 0
            )
            return ([], diag)
        }

        let contextMaps = try predictMidScaleMaps(
            in: buffer,
            activeRect: activeRect,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )

        let macroCore = Self.tileStride * 3 // 1344
        let macroOverlap = Self.tileSize - Self.tileStride // 64
        var allCandidates: [DefectCandidate] = []
        var totalANEMs: Double = 0
        let contextANEMs: Double = contextMaps?.elapsedMs ?? 0
        var rawProposals = 0
        var suppressedZone = 0
        var suppressedProtect = 0

        if activeRect.width <= 1856 && activeRect.height <= 1856 {
            guard let maps = try predictMaps(
                in: buffer,
                roiRect: activeRect,
                zones: zones,
                useZoneMasking: settings.useZoneMasking,
                contextMaps: contextMaps
            ) else {
                return nil
            }
            totalANEMs += maps.elapsedMs
            let extracted = extractCandidates(
                from: maps,
                coreRect: activeRect,
                imageSize: imageSize,
                zones: zones,
                defaultProfile: profile,
                settings: settings,
                rawCount: &rawProposals,
                suppressedZone: &suppressedZone,
                suppressedProtect: &suppressedProtect
            )
            allCandidates = extracted
        } else {
            var y = activeRect.y
            while y < activeRect.maxY {
                let ch = min(macroCore, activeRect.maxY - y)
                var x = activeRect.x
                while x < activeRect.maxX {
                    try Task.checkCancellation()
                    let cw = min(macroCore, activeRect.maxX - x)
                    let core = PixelRect(x: x, y: y, width: cw, height: ch)
                    let expanded = core.expanded(by: macroOverlap, clampedToWidth: buffer.width, height: buffer.height)
                    if let maps = try predictMaps(
                        in: buffer,
                        roiRect: expanded,
                        zones: zones,
                        useZoneMasking: settings.useZoneMasking,
                        contextMaps: contextMaps
                    ) {
                        totalANEMs += maps.elapsedMs
                        let extracted = extractCandidates(
                            from: maps,
                            coreRect: core,
                            imageSize: imageSize,
                            zones: zones,
                            defaultProfile: profile,
                            settings: settings,
                            rawCount: &rawProposals,
                            suppressedZone: &suppressedZone,
                            suppressedProtect: &suppressedProtect
                        )
                        allCandidates.append(contentsOf: extracted)
                    }
                    x += macroCore
                }
                y += macroCore
            }
        }

        allCandidates.sort { lhs, rhs in
            if abs(lhs.confidence - rhs.confidence) > 1e-4 {
                return lhs.confidence > rhs.confidence
            }
            if lhs.bounds.y != rhs.bounds.y { return lhs.bounds.y < rhs.bounds.y }
            return lhs.bounds.x < rhs.bounds.x
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000.0
        let diag = DetectionDiagnostics(
            requestedBackend: settings.detectorBackend,
            effectiveBackend: .denseANE,
            aneModelAvailable: true,
            aneModelStatus: modelStatusDescription(),
            zoneCoverageFraction: coverage,
            stageTimingsMs: [
                "aneContext": contextANEMs,
                "aneInference": totalANEMs,
                "total": totalMs
            ],
            rawProposalCount: rawProposals,
            keptCandidateCount: allCandidates.count,
            suppressedByZoneCount: suppressedZone,
            suppressedByProtectCount: suppressedProtect
        )
        return (allCandidates, diag)
    }

    private func extractCandidates(
        from maps: DenseANEProbabilityMaps,
        coreRect: PixelRect,
        imageSize: PixelSize,
        zones: [RetouchZone],
        defaultProfile: MaterialProfile,
        settings: RetouchSettings,
        rawCount: inout Int,
        suppressedZone: inout Int,
        suppressedProtect: inout Int
    ) -> [DefectCandidate] {
        let mapW = maps.rect.width
        let cw = coreRect.width
        let ch = coreRect.height
        let coreArea = cw * ch
        guard coreArea > 0 else { return [] }

        let incMask = ZoneMaskCombiner.inclusionMask(
            for: coreRect,
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: settings.useZoneMasking
        )
        let protMask = ZoneMaskCombiner.protectMask(
            for: coreRect,
            imageSize: imageSize,
            zones: zones
        )

        let sens = min(max(settings.sensitivity, 0.0), 1.0)
        let thresh = Self.hysteresisThresholds(for: settings)
        let seedThresh = thresh.seedThresh
        let growThresh = thresh.growThresh
        let hairSeedThresh = thresh.hairSeedThresh
        let hairGrowThresh = thresh.hairGrowThresh
        let pixelProtectGate: Float = max(0.55, 0.72 - 0.12 * settings.textProtectionStrength)
        let componentProtectMeanGate: Float = max(0.46, 0.58 - 0.08 * settings.textProtectionStrength)

        var fgType = [UInt8](repeating: 0, count: coreArea) // 1=bright, 2=dark, 3=hair
        var fgProb = [Float](repeating: 0, count: coreArea)
        var fgProt = [Float](repeating: 0, count: coreArea)
        var isSeed = [Bool](repeating: false, count: coreArea)

        for cy in 0..<ch {
            let gy = coreRect.y + cy
            let my = gy - maps.rect.y
            let mRow = my * mapW
            let cRow = cy * cw
            for cx in 0..<cw {
                let gx = coreRect.x + cx
                let mx = gx - maps.rect.x
                let mIdx = mRow + mx
                let cIdx = cRow + cx

                let pProt = maps.protect[mIdx]
                let pB = settings.dustLightDetection ? maps.brightDust[mIdx] : 0.0
                let pD = settings.dustDarkDetection ? maps.darkDust[mIdx] : 0.0
                let pH = maps.hair[mIdx]

                let maxDefect = max(pB, max(pD, pH))
                let isHairDom = (pH >= pB && pH >= pD)
                let minGrow = isHairDom ? hairGrowThresh : growThresh
                let minSeed = isHairDom ? hairSeedThresh : seedThresh
                guard maxDefect >= minGrow else { continue }

                if incMask[cIdx] == 0 {
                    suppressedZone += 1
                    continue
                }
                if protMask[cIdx] != 0 || pProt >= pixelProtectGate {
                    suppressedProtect += 1
                    continue
                }

                fgType[cIdx] = isHairDom ? 3 : (pB >= pD ? 1 : 2)
                fgProb[cIdx] = maxDefect
                fgProt[cIdx] = pProt
                isSeed[cIdx] = maxDefect >= minSeed
            }
        }

        // Hysteresis connected components: start from seeds (>= 0.42), grow into >= 0.24
        var visited = [UInt8](repeating: 0, count: coreArea)
        var queue = [Int]()
        var comp = [Int]()
        var compProbs = [Float]()
        var out: [DefectCandidate] = []
        let offsets = [(-1,-1),(0,-1),(1,-1),(-1,0),(1,0),(-1,1),(0,1),(1,1)]

        for start in 0..<coreArea where visited[start] == 0 && isSeed[start] {
            visited[start] = 1
            queue.removeAll(keepingCapacity: true)
            comp.removeAll(keepingCapacity: true)
            compProbs.removeAll(keepingCapacity: true)
            queue.append(start)
            var head = 0

            var minX = cw, maxX = -1, minY = ch, maxY = -1
            var bVotes = 0, dVotes = 0, hVotes = 0
            var protSum: Float = 0

            while head < queue.count {
                let cur = queue[head]
                head += 1
                comp.append(cur)
                compProbs.append(fgProb[cur])
                protSum += fgProt[cur]

                let cx = cur % cw
                let cy = cur / cw
                if cx < minX { minX = cx }
                if cx > maxX { maxX = cx }
                if cy < minY { minY = cy }
                if cy > maxY { maxY = cy }

                switch fgType[cur] {
                case 1: bVotes += 1
                case 2: dVotes += 1
                default: hVotes += 1
                }

                for (dx, dy) in offsets {
                    let nx = cx + dx
                    let ny = cy + dy
                    guard nx >= 0, nx < cw, ny >= 0, ny < ch else { continue }
                    let nIdx = ny * cw + nx
                    if visited[nIdx] == 0 && fgType[nIdx] != 0 {
                        visited[nIdx] = 1
                        queue.append(nIdx)
                    }
                }
            }

            rawCount += 1
            let area = comp.count
            guard area >= settings.minDefectArea && area <= settings.maxDefectArea else { continue }

            let pProtMean = protSum / Float(area)
            if pProtMean >= componentProtectMeanGate {
                suppressedProtect += 1
                continue
            }

            compProbs.sort(by: >)
            let maxProb = compProbs[0]
            let topQCount = max(1, (area + 3) / 4)
            var topQSum: Float = 0
            for k in 0..<topQCount { topQSum += compProbs[k] }
            let topQuartileProb = topQSum / Float(topQCount)
            let coreScore = 0.65 * maxProb + 0.35 * topQuartileProb
            guard coreScore >= thresh.minCoreScore else { continue }

            // Smooth continuous confidence curve (no dead-zone cliff around 0.43..0.55)
            let adjCore = coreScore + (sens - 0.60) * 0.14
            let confidence: Float
            if adjCore >= 0.43 {
                let t = min(1.0, (adjCore - 0.43) / 0.42)
                confidence = min(0.99, 0.78 + t * 0.20)
            } else {
                let denom = max(0.05, 0.43 - thresh.minCoreScore)
                let t = max(0.0, (adjCore - thresh.minCoreScore) / denom)
                confidence = 0.46 + t * 0.30
            }

            let bw = maxX - minX + 1
            let bh = maxY - minY + 1
            var localMask = BitMask(width: bw, height: bh)
            for p in comp {
                localMask.set((p % cw) - minX, (p / cw) - minY, true)
            }

            let bounds = PixelRect(x: coreRect.x + minX, y: coreRect.y + minY, width: bw, height: bh)
            let aspect = Float(max(bw, bh)) / Float(max(1, min(bw, bh)))
            let defectType: DefectType
            if hVotes * 3 >= area || (aspect >= 3.2 && max(bw, bh) >= 12) {
                defectType = .hairOrLint
            } else if bVotes >= dVotes {
                defectType = .brightDust
            } else {
                defectType = .darkDust
            }

            let centerProf = ZoneMaskCombiner.dominantMaterialProfile(
                atX: bounds.x + bounds.width / 2,
                y: bounds.y + bounds.height / 2,
                zones: zones,
                defaultProfile: defaultProfile
            )
            let recAlgo: RestorationAlgorithm
            if defectType == .hairOrLint || centerProf == .fdmPrint || centerProf == .fdmDark || centerProf == .fdmLight || centerProf == .brushedMetal {
                recAlgo = .directional
            } else if area <= 36 {
                recAlgo = .harmonic
            } else {
                recAlgo = .patchTexture
            }

            let tier: ConfidenceTier = confidence >= settings.confidenceAutoThreshold ? .confirmed : .uncertain
            let semClass: SemanticCandidateClass = {
                switch defectType {
                case .brightDust: return .brightDust
                case .darkDust: return .darkDust
                case .hairOrLint: return .hairOrLint
                case .smudge: return .smudge
                }
            }()

            out.append(DefectCandidate(
                type: defectType,
                confidence: confidence,
                tier: tier,
                bounds: bounds,
                area: area,
                aspectRatio: aspect,
                meanContrastSigma: 4.0 + 6.0 * coreScore,
                recommendedAlgorithm: recAlgo,
                isEnabled: true,
                localMask: localMask,
                semanticClass: semClass,
                classifierScore: coreScore,
                chromaContrast: 0
            ))
        }

        return out
    }

    // MARK: - 6-Channel Feature Engineering & Tile I/O

    private struct SixChannelFeatures {
        let ch0R: [Float]
        let ch1G: [Float]
        let ch2B: [Float]
        let ch3Residual2D: [Float]
        let ch4Residual1D: [Float]
        let ch5Sobel: [Float]
    }

    private func buildSixChannelFeatures(roi: PlanarFloatROI, precomputedLStar: [Float]? = nil) -> SixChannelFeatures {
        let w = roi.rect.width
        let h = roi.rect.height
        let count = w * h

        // [v4-dustseg-spec] Exact CIE L* + 15x15 2D median + 0..180 deg tangent 1D median + Sobel magnitude
        let lStar: [Float]
        if let pre = precomputedLStar, pre.count == count {
            lStar = pre
        } else {
            lStar = LocalTangentField.computeCIELStar(roi: roi)
        }
        let med15 = SpecializedDetectors.median2D12Bit(lStar, width: w, height: h, radius: 7)
        let tangentField = LocalTangentField.computeForDustSegANE(lStar: lStar, width: w, height: h)
        let tangentMed19 = LocalTangentField.tangent1DMedian(
            values: lStar,
            tx: tangentField.tx,
            ty: tangentField.ty,
            width: w,
            height: h,
            halfWindow: 9
        )

        var ch0 = [Float](repeating: 0, count: count)
        var ch1 = [Float](repeating: 0, count: count)
        var ch2 = [Float](repeating: 0, count: count)
        var res2D = [Float](repeating: 0.5, count: count)
        var res1D = [Float](repeating: 0.5, count: count)
        var edgeMag = [Float](repeating: 0, count: count)

        roi.red.withUnsafeBufferPointer { rPtr in
            roi.green.withUnsafeBufferPointer { gPtr in
                roi.blue.withUnsafeBufferPointer { bPtr in
                    lStar.withUnsafeBufferPointer { lPtr in
                        med15.withUnsafeBufferPointer { m15Ptr in
                            tangentMed19.withUnsafeBufferPointer { m19Ptr in
                                tangentField.sobelGradMag.withUnsafeBufferPointer { sobPtr in
                                    ch0.withUnsafeMutableBufferPointer { c0Ptr in
                                        ch1.withUnsafeMutableBufferPointer { c1Ptr in
                                            ch2.withUnsafeMutableBufferPointer { c2Ptr in
                                                res2D.withUnsafeMutableBufferPointer { r2Ptr in
                                                    res1D.withUnsafeMutableBufferPointer { r1Ptr in
                                                        edgeMag.withUnsafeMutableBufferPointer { emPtr in
                                                            guard let r = rPtr.baseAddress,
                                                                  let g = gPtr.baseAddress,
                                                                  let b = bPtr.baseAddress,
                                                                  let ls = lPtr.baseAddress,
                                                                  let m15 = m15Ptr.baseAddress,
                                                                  let m19 = m19Ptr.baseAddress,
                                                                  let sob = sobPtr.baseAddress,
                                                                  let c0 = c0Ptr.baseAddress,
                                                                  let c1 = c1Ptr.baseAddress,
                                                                  let c2 = c2Ptr.baseAddress,
                                                                  let o2 = r2Ptr.baseAddress,
                                                                  let o1 = r1Ptr.baseAddress,
                                                                  let em = emPtr.baseAddress else { return }
                                                            for i in 0..<count {
                                                                let rv = r[i]
                                                                c0[i] = rv < 0.0 ? 0.0 : (rv > 1.0 ? 1.0 : rv)
                                                                let gv = g[i]
                                                                c1[i] = gv < 0.0 ? 0.0 : (gv > 1.0 ? 1.0 : gv)
                                                                let bv = b[i]
                                                                c2[i] = bv < 0.0 ? 0.0 : (bv > 1.0 ? 1.0 : bv)
                                                                let lv = ls[i]
                                                                let d2 = (lv - m15[i]) * 4.0 + 0.5
                                                                o2[i] = d2 < 0.0 ? 0.0 : (d2 > 1.0 ? 1.0 : d2)
                                                                let d1 = (lv - m19[i]) * 4.0 + 0.5
                                                                o1[i] = d1 < 0.0 ? 0.0 : (d1 > 1.0 ? 1.0 : d1)
                                                                let sv = sob[i]
                                                                em[i] = sv < 0.0 ? 0.0 : (sv > 1.0 ? 1.0 : sv)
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
                }
            }
        }

        return SixChannelFeatures(
            ch0R: ch0,
            ch1G: ch1,
            ch2B: ch2,
            ch3Residual2D: res2D,
            ch4Residual1D: res1D,
            ch5Sobel: edgeMag
        )
    }

    private func computeTileOrigins(length: Int, tileSize: Int, stride: Int) -> [Int] {
        if length <= tileSize { return [0] }
        var origins: [Int] = []
        var pos = 0
        while pos + tileSize < length {
            origins.append(pos)
            pos += stride
        }
        let last = max(0, length - tileSize)
        if origins.last != last {
            origins.append(last)
        }
        return origins
    }

    private func fillInputTile(
        features: SixChannelFeatures,
        roiWidth: Int,
        roiHeight: Int,
        tileX: Int,
        tileY: Int,
        into array: MLMultiArray,
        dataType: MLMultiArrayDataType
    ) {
        let t = Self.tileSize
        let plane = t * t
        let channels = [
            features.ch0R,
            features.ch1G,
            features.ch2B,
            features.ch3Residual2D,
            features.ch4Residual1D,
            features.ch5Sobel
        ]

        if dataType == .float32 {
            let dst = array.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<Self.inputChannels {
                let cBase = c * plane
                channels[c].withUnsafeBufferPointer { srcPtr in
                    guard let s = srcPtr.baseAddress else { return }
                    for ty in 0..<t {
                        let sy = min(max(tileY + ty, 0), roiHeight - 1)
                        let sRow = sy * roiWidth
                        let dRow = cBase + ty * t
                        for tx in 0..<t {
                            let sx = min(max(tileX + tx, 0), roiWidth - 1)
                            dst[dRow + tx] = s[sRow + sx]
                        }
                    }
                }
            }
        } else {
            #if arch(arm64)
            let dst = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<Self.inputChannels {
                let cBase = c * plane
                channels[c].withUnsafeBufferPointer { srcPtr in
                    guard let s = srcPtr.baseAddress else { return }
                    for ty in 0..<t {
                        let sy = min(max(tileY + ty, 0), roiHeight - 1)
                        let sRow = sy * roiWidth
                        let dRow = cBase + ty * t
                        for tx in 0..<t {
                            let sx = min(max(tileX + tx, 0), roiWidth - 1)
                            dst[dRow + tx] = Float16(s[sRow + sx])
                        }
                    }
                }
            }
            #else
            let dst = array.dataPointer.assumingMemoryBound(to: UInt16.self)
            for c in 0..<Self.inputChannels {
                let cBase = c * plane
                channels[c].withUnsafeBufferPointer { srcPtr in
                    guard let s = srcPtr.baseAddress else { return }
                    for ty in 0..<t {
                        let sy = min(max(tileY + ty, 0), roiHeight - 1)
                        let sRow = sy * roiWidth
                        let dRow = cBase + ty * t
                        for tx in 0..<t {
                            let sx = min(max(tileX + tx, 0), roiWidth - 1)
                            dst[dRow + tx] = floatToHalfBits(s[sRow + sx])
                        }
                    }
                }
            }
            #endif
        }
    }

    private func accumulateTileOutput(
        outArr: MLMultiArray,
        applySigmoid: Bool,
        roiWidth: Int,
        roiHeight: Int,
        tileX: Int,
        tileY: Int,
        accumBright: inout [Float],
        accumDark: inout [Float],
        accumHair: inout [Float],
        accumProtect: inout [Float],
        accumWeight: inout [Float]
    ) {
        let t = Self.tileSize
        let plane = t * t
        let coverW = min(t, roiWidth - tileX)
        let coverH = min(t, roiHeight - tileY)
        let isFloat32 = (outArr.dataType == .float32)

        @inline(__always)
        func decode(_ v: Float) -> Float {
            if applySigmoid {
                return 1.0 / (1.0 + expf(-v))
            }
            return min(max(v, 0.0), 1.0)
        }

        if isFloat32 {
            let src = outArr.dataPointer.assumingMemoryBound(to: Float.self)
            for ly in 0..<coverH {
                let wy = Self.hannWeight1D[ly]
                let dRow = (tileY + ly) * roiWidth + tileX
                let sRow = ly * t
                for lx in 0..<coverW {
                    let w = wy * Self.hannWeight1D[lx]
                    let sIdx = sRow + lx
                    let dIdx = dRow + lx
                    accumBright[dIdx] += w * decode(src[sIdx])
                    accumDark[dIdx] += w * decode(src[plane + sIdx])
                    accumHair[dIdx] += w * decode(src[2 * plane + sIdx])
                    accumProtect[dIdx] += w * decode(src[3 * plane + sIdx])
                    accumWeight[dIdx] += w
                }
            }
        } else {
            #if arch(arm64)
            let src = outArr.dataPointer.assumingMemoryBound(to: Float16.self)
            for ly in 0..<coverH {
                let wy = Self.hannWeight1D[ly]
                let dRow = (tileY + ly) * roiWidth + tileX
                let sRow = ly * t
                for lx in 0..<coverW {
                    let w = wy * Self.hannWeight1D[lx]
                    let sIdx = sRow + lx
                    let dIdx = dRow + lx
                    accumBright[dIdx] += w * decode(Float(src[sIdx]))
                    accumDark[dIdx] += w * decode(Float(src[plane + sIdx]))
                    accumHair[dIdx] += w * decode(Float(src[2 * plane + sIdx]))
                    accumProtect[dIdx] += w * decode(Float(src[3 * plane + sIdx]))
                    accumWeight[dIdx] += w
                }
            }
            #else
            let src = outArr.dataPointer.assumingMemoryBound(to: UInt16.self)
            for ly in 0..<coverH {
                let wy = Self.hannWeight1D[ly]
                let dRow = (tileY + ly) * roiWidth + tileX
                let sRow = ly * t
                for lx in 0..<coverW {
                    let w = wy * Self.hannWeight1D[lx]
                    let sIdx = sRow + lx
                    let dIdx = dRow + lx
                    accumBright[dIdx] += w * decode(halfBitsToFloat(src[sIdx]))
                    accumDark[dIdx] += w * decode(halfBitsToFloat(src[plane + sIdx]))
                    accumHair[dIdx] += w * decode(halfBitsToFloat(src[2 * plane + sIdx]))
                    accumProtect[dIdx] += w * decode(halfBitsToFloat(src[3 * plane + sIdx]))
                    accumWeight[dIdx] += w
                }
            }
            #endif
        }
    }

    #if !arch(arm64)
    @inline(__always)
    private func floatToHalfBits(_ val: Float) -> UInt16 {
        let bits = val.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let mant = (bits >> 13) & 0x3FF
        if exp <= 0 { return sign }
        if exp >= 31 { return sign | 0x7C00 }
        return sign | UInt16(exp << 10) | UInt16(mant)
    }

    @inline(__always)
    private func halfBitsToFloat(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exp = (h >> 10) & 0x1F
        let mant = UInt32(h & 0x03FF)
        if exp == 0 {
            if mant == 0 { return Float(bitPattern: sign) }
            var m = mant
            var e: UInt32 = 127 - 15 + 1
            while (m & 0x0400) == 0 { m <<= 1; e &-= 1 }
            return Float(bitPattern: sign | (e << 23) | ((m & 0x03FF) << 13))
        }
        if exp == 0x1F {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        }
        return Float(bitPattern: sign | (UInt32(exp + 127 - 15) << 23) | (mant << 13))
    }
    #endif
}
