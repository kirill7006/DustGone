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
        modelStatus: String
    ) {
        self.rect = rect
        self.brightDust = brightDust
        self.darkDust = darkDust
        self.hair = hair
        self.protect = protect
        self.tileCount = tileCount
        self.skippedTileCount = skippedTileCount
        self.elapsedMs = elapsedMs
        self.modelStatus = modelStatus
    }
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

    // MARK: - Overlapping 512x512 Tile Inference Over Active ROI

    /// Runs `DustSegANE` across `roiRect` using overlapping `512x512` (stride `448`) Hann-blended
    /// tiles, skipping any tile whose `effectiveZoneMask` has 0 allowed pixels.
    /// Returns `nil` cleanly if `DustSegANE.mlmodelc` is not available or fails to load.
    public func predictMaps(
        in buffer: ImageBuffer16,
        roiRect: PixelRect,
        zones: [RetouchZone] = [],
        useZoneMasking: Bool = true,
        precomputedLStar: [Float]? = nil
    ) throws -> DenseANEProbabilityMaps? {
        try Task.checkCancellation()
        guard let modelInfo = ensureModelLoaded() else { return nil }

        let clampedROI = roiRect.clamped(toWidth: buffer.width, height: buffer.height)
        guard !clampedROI.isEmpty else { return nil }

        let imageSize = PixelSize(width: buffer.width, height: buffer.height)
        let effectiveZone = ZoneMaskCombiner.effectiveMask(
            for: clampedROI,
            imageSize: imageSize,
            zones: zones,
            useZoneMasking: useZoneMasking
        )
        let roiRGB = buffer.extractFloat32ROI(rect: clampedROI)
        return try predictMapsForROI(
            roiRGB: roiRGB,
            outputRect: clampedROI,
            effectiveZone: effectiveZone,
            modelInfo: modelInfo,
            precomputedLStar: precomputedLStar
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

        var anyActive = false
        for v in effectiveZone where v != 0 {
            anyActive = true
            break
        }
        guard anyActive else {
            return DenseANEProbabilityMaps(
                rect: outputRect,
                brightDust: [Float](repeating: 0, count: area),
                darkDust: [Float](repeating: 0, count: area),
                hair: [Float](repeating: 0, count: area),
                protect: [Float](repeating: 0, count: area),
                tileCount: 0,
                skippedTileCount: 0,
                elapsedMs: 0,
                modelStatus: modelInfo.sourceName
            )
        }

        let features = buildSixChannelFeatures(roi: roiRGB, precomputedLStar: precomputedLStar)

        let tileOriginsX = computeTileOrigins(length: w, tileSize: Self.tileSize, stride: Self.tileStride)
        let tileOriginsY = computeTileOrigins(length: h, tileSize: Self.tileSize, stride: Self.tileStride)

        var accumBright = [Float](repeating: 0, count: area)
        var accumDark = [Float](repeating: 0, count: area)
        var accumHair = [Float](repeating: 0, count: area)
        var accumProtect = [Float](repeating: 0, count: area)
        var accumWeight = [Float](repeating: 0, count: area)

        var tileCount = 0
        var skippedTiles = 0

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

        for ty in tileOriginsY {
            for tx in tileOriginsX {
                try Task.checkCancellation()

                // Check if this tile intersects any active zone pixel; never waste ANE cycles on background!
                let coverW = min(Self.tileSize, w - tx)
                let coverH = min(Self.tileSize, h - ty)
                var tileHasActive = false
                outerCheck: for ly in 0..<coverH {
                    let row = (ty + ly) * w + tx
                    for lx in 0..<coverW {
                        if effectiveZone[row + lx] != 0 {
                            tileHasActive = true
                            break outerCheck
                        }
                    }
                }
                guard tileHasActive else {
                    skippedTiles += 1
                    continue
                }

                // Fill [1, 6, 512, 512] pooled buffer with edge-clamped ROI channels
                fillInputTile(
                    features: features,
                    roiWidth: w,
                    roiHeight: h,
                    tileX: tx,
                    tileY: ty,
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
        }

        // Normalize by accumulated Hann weights
        for i in 0..<area {
            let invW = accumWeight[i] > 1e-6 ? (1.0 / accumWeight[i]) : 0.0
            accumBright[i] *= invW
            accumDark[i] *= invW
            accumHair[i] *= invW
            accumProtect[i] *= invW
        }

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
            modelStatus: modelInfo.sourceName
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

        let macroCore = Self.tileStride * 3 // 1344
        let macroOverlap = Self.tileSize - Self.tileStride // 64
        var allCandidates: [DefectCandidate] = []
        var totalANEMs: Double = 0
        var rawProposals = 0
        var suppressedZone = 0
        var suppressedProtect = 0

        if activeRect.width <= 1856 && activeRect.height <= 1856 {
            guard let maps = try predictMaps(
                in: buffer,
                roiRect: activeRect,
                zones: zones,
                useZoneMasking: settings.useZoneMasking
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
                        useZoneMasking: settings.useZoneMasking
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
        let seedThresh: Float = max(0.34, 0.50 - 0.14 * sens)
        let growThresh: Float = max(0.20, 0.30 - 0.10 * sens)
        let hairSeedThresh: Float = max(0.30, 0.46 - 0.14 * min(max(settings.hairSensitivity, 0), 1))
        let hairGrowThresh: Float = max(0.18, 0.28 - 0.10 * min(max(settings.hairSensitivity, 0), 1))
        let pixelProtectGate: Float = max(0.45, 0.72 - 0.20 * settings.textProtectionStrength)
        let componentProtectMeanGate: Float = max(0.38, 0.58 - 0.12 * settings.textProtectionStrength)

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
            guard coreScore >= 0.34 else { continue }

            // Map coreScore smoothly so >= 0.55 confirms across all profiles (0.72..0.80)
            // while 0.34..0.55 stays cleanly in .uncertain.
            let confidence: Float
            if coreScore >= 0.55 {
                let t = min(1.0, (coreScore - 0.55) / 0.35)
                confidence = min(0.99, 0.81 + t * 0.17)
            } else {
                let t = (coreScore - 0.34) / 0.21
                confidence = 0.46 + t * 0.24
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

        for i in 0..<count {
            ch0[i] = min(max(roi.red[i], 0.0), 1.0)
            ch1[i] = min(max(roi.green[i], 0.0), 1.0)
            ch2[i] = min(max(roi.blue[i], 0.0), 1.0)
            let l = lStar[i]
            res2D[i] = min(max((l - med15[i]) * 4.0 + 0.5, 0.0), 1.0)
            res1D[i] = min(max((l - tangentMed19[i]) * 4.0 + 0.5, 0.0), 1.0)
            edgeMag[i] = min(max(tangentField.sobelGradMag[i], 0.0), 1.0)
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
