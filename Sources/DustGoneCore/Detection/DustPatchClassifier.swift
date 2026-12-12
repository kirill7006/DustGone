import Accelerate
import CoreML
import Foundation

/// 16 normalized classical features extracted for each Stage 1 defect proposal.
public struct ProposalFeatureVector: Codable, Equatable, Sendable {
    public static let featureCount = 16
    public static let featureNames: [String] = [
        "logArea",
        "aspectRatio",
        "circularity",
        "skeletonLength",
        "meanWidth",
        "zScore",
        "rawContrast",
        "chromaContrast",
        "bilateralSymmetry",
        "edgeOverlap",
        "textOverlap",
        "textureCoherence",
        "textureAlignmentCos",
        "specularOverlap",
        "edgeBandOverlap",
        "localNoise"
    ]

    public var values: [Float]

    public init(values: [Float]) {
        precondition(values.count == Self.featureCount, "ProposalFeatureVector requires exactly 16 features")
        self.values = values
    }

    public init(
        logArea: Float,
        aspectRatio: Float,
        circularity: Float,
        skeletonLength: Float,
        meanWidth: Float,
        zScore: Float,
        rawContrast: Float,
        chromaContrast: Float,
        bilateralSymmetry: Float,
        edgeOverlap: Float,
        textOverlap: Float,
        textureCoherence: Float,
        textureAlignmentCos: Float,
        specularOverlap: Float,
        edgeBandOverlap: Float,
        localNoise: Float
    ) {
        self.values = [
            logArea,
            aspectRatio,
            circularity,
            skeletonLength,
            meanWidth,
            zScore,
            rawContrast,
            chromaContrast,
            bilateralSymmetry,
            edgeOverlap,
            textOverlap,
            textureCoherence,
            textureAlignmentCos,
            specularOverlap,
            edgeBandOverlap,
            localNoise
        ]
    }
}

/// Complete Stage 1 proposal tensor bundle for Stage 2 ANE classification or dataset dumping.
public struct ProposalDumpItem: Sendable {
    public let candidateIndex: Int
    public let bounds: PixelRect
    public let area: Int
    public let stage1Type: DefectType
    public let features: [Float]
    public let patch8x64x64: [Float]
    public let stage1Confidence: Float
    public let stage1SemanticGuess: SemanticCandidateClass
    public let localMask: BitMask

    public init(
        candidateIndex: Int,
        bounds: PixelRect,
        area: Int,
        stage1Type: DefectType,
        features: [Float],
        patch8x64x64: [Float],
        stage1Confidence: Float,
        stage1SemanticGuess: SemanticCandidateClass,
        localMask: BitMask = BitMask(width: 0, height: 0)
    ) {
        self.candidateIndex = candidateIndex
        self.bounds = bounds
        self.area = area
        self.stage1Type = stage1Type
        self.features = features
        self.patch8x64x64 = patch8x64x64
        self.stage1Confidence = stage1Confidence
        self.stage1SemanticGuess = stage1SemanticGuess
        self.localMask = localMask
    }
}

/// Output of `DustPatchClassifier` for one Stage 1 proposal.
public struct ClassifierPrediction: Sendable {
    public let semanticClass: SemanticCandidateClass
    public let confidence: Float
    public let classProbabilities: [Float]
    public let usedCoreML: Bool

    public init(
        semanticClass: SemanticCandidateClass,
        confidence: Float,
        classProbabilities: [Float],
        usedCoreML: Bool
    ) {
        self.semanticClass = semanticClass
        self.confidence = confidence
        self.classProbabilities = classProbabilities
        self.usedCoreML = usedCoreML
    }

    public var isDefect: Bool {
        switch semanticClass {
        case .brightDust, .darkDust, .hairOrLint, .smudge:
            return true
        case .cleanSurfaceTexture, .structuralEdgeOrBevel, .textLogoOrBarcode, .specularGlare, .unknown:
            return false
        }
    }

    public var mappedDefectType: DefectType? {
        switch semanticClass {
        case .brightDust: return .brightDust
        case .darkDust: return .darkDust
        case .hairOrLint: return .hairOrLint
        case .smudge: return .smudge
        default: return nil
        }
    }
}

/// Batched (`batchSize = 32`) Stage 2 semantic defect patch classifier powered by Core ML `.all` (ANE + GPU)
/// with a calibrated pure-Swift 16-feature fallback when `DustClassifierANE.mlmodelc` is not installed.
public final class DustPatchClassifier: @unchecked Sendable {
    public static let shared = DustPatchClassifier()
    public static let patchChannels = 8
    public static let patchSize = 64
    public static let batchSize = 32

    public static let classOrder: [SemanticCandidateClass] = [
        .brightDust,
        .darkDust,
        .hairOrLint,
        .smudge,
        .cleanSurfaceTexture,
        .structuralEdgeOrBevel,
        .textLogoOrBarcode,
        .specularGlare
    ]

    private let lock = NSLock()
    private let inferLock = NSLock()
    private static let compileCacheLock = NSLock()
    private nonisolated(unsafe) static var compiledPackageCache: [String: URL] = [:]
    private let customModelURL: URL?
    private var loadedModel: MLModel?
    private var resolvedSourceURL: URL?
    private var patchInputName: String = "patch"
    private var featuresInputName: String = "features"
    private var outputName: String = "logits"
    private var supportsBatch32Tensor: Bool = true
    private var pooledPatch32: MLMultiArray?
    private var pooledFeat32: MLMultiArray?
    private var pooledUnitPatches: [MLMultiArray] = []
    private var pooledUnitFeats: [MLMultiArray] = []

    public init(customModelURL: URL? = nil) {
        self.customModelURL = customModelURL
    }

    // MARK: - Model Discovery & Loading

    public static func candidateModelURLs() -> [URL] {
        var candidates: [URL] = []

        if let envPath = ProcessInfo.processInfo.environment["DUSTGONE_CLASSIFIER_PATH"], !envPath.isEmpty {
            candidates.append(URL(fileURLWithPath: envPath))
        }

        #if SWIFT_PACKAGE
        if let modCompiled = Bundle.module.url(forResource: "DustClassifierANE", withExtension: "mlmodelc") {
            candidates.append(modCompiled)
        }
        if let modPkg = Bundle.module.url(forResource: "DustClassifierANE", withExtension: "mlpackage") {
            candidates.append(modPkg)
        }
        #endif

        if let mainCompiled = Bundle.main.url(forResource: "DustClassifierANE", withExtension: "mlmodelc") {
            candidates.append(mainCompiled)
        }
        if let mainPkg = Bundle.main.url(forResource: "DustClassifierANE", withExtension: "mlpackage") {
            candidates.append(mainPkg)
        }

        for bundle in Bundle.allBundles {
            if let url = bundle.url(forResource: "DustClassifierANE", withExtension: "mlmodelc") {
                candidates.append(url)
            }
            if let pkg = bundle.url(forResource: "DustClassifierANE", withExtension: "mlpackage") {
                candidates.append(pkg)
            }
        }

        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            let modelsDir = appSupport
                .appendingPathComponent("DustGone", isDirectory: true)
                .appendingPathComponent("Models", isDirectory: true)
            candidates.append(modelsDir.appendingPathComponent("DustClassifierANE.mlmodelc", isDirectory: true))
            candidates.append(modelsDir.appendingPathComponent("DustClassifierANE.mlpackage", isDirectory: true))
        }

        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        let buildModels = cwd
            .appendingPathComponent("build", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        candidates.append(buildModels.appendingPathComponent("DustClassifierANE.mlmodelc", isDirectory: true))
        candidates.append(buildModels.appendingPathComponent("DustClassifierANE.mlpackage", isDirectory: true))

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

    public static func isCoreMLAvailable() -> Bool {
        resolveModelURL() != nil
    }

    public func isModelLoaded() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return loadedModel != nil
    }

    public func unload() {
        lock.lock()
        loadedModel = nil
        resolvedSourceURL = nil
        pooledPatch32 = nil
        pooledFeat32 = nil
        pooledUnitPatches.removeAll()
        pooledUnitFeats.removeAll()
        lock.unlock()
    }

    private func ensureModelLoaded() -> (model: MLModel, patchKey: String, featKey: String, outKey: String)? {
        lock.lock()
        defer { lock.unlock() }

        if let loadedModel {
            return (loadedModel, patchInputName, featuresInputName, outputName)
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

            // Resolve input/output names flexibly
            let inputs = model.modelDescription.inputDescriptionsByName
            var pKey = "patch"
            var fKey = "features"
            if inputs["patch"] == nil {
                for (name, desc) in inputs where desc.type == .multiArray {
                    if let shape = desc.multiArrayConstraint?.shape, shape.count == 4 {
                        pKey = name
                        break
                    }
                }
            }
            if inputs["features"] == nil {
                for (name, desc) in inputs where desc.type == .multiArray {
                    if let shape = desc.multiArrayConstraint?.shape, shape.count == 2 {
                        fKey = name
                        break
                    }
                }
            }

            let outputs = model.modelDescription.outputDescriptionsByName
            var oKey = "logits"
            if outputs["probabilities"] != nil {
                oKey = "probabilities"
            } else if outputs["logits"] == nil, let firstOut = outputs.keys.first {
                oKey = firstOut
            }

            self.loadedModel = model
            self.resolvedSourceURL = url
            self.patchInputName = pKey
            self.featuresInputName = fKey
            self.outputName = oKey
            self.supportsBatch32Tensor = true
            return (model, pKey, fKey, oKey)
        } catch {
            return nil
        }
    }

    // MARK: - Classification

    public func classifySingle(_ proposal: ProposalDumpItem, settings: RetouchSettings) -> ClassifierPrediction {
        classify(proposals: [proposal], settings: settings).first
            ?? Self.fallbackClassify(proposal: proposal, settings: settings)
    }

    public func classify(proposals: [ProposalDumpItem], settings: RetouchSettings) -> [ClassifierPrediction] {
        guard !proposals.isEmpty else { return [] }

        if let modelInfo = ensureModelLoaded(),
           let mlResults = runCoreMLBatched(proposals: proposals, modelInfo: modelInfo) {
            return mlResults
        }

        return proposals.map { Self.fallbackClassify(proposal: $0, settings: settings) }
    }

    private func runCoreMLBatched(
        proposals: [ProposalDumpItem],
        modelInfo: (model: MLModel, patchKey: String, featKey: String, outKey: String)
    ) -> [ClassifierPrediction]? {
        let patchElemCount = Self.patchChannels * Self.patchSize * Self.patchSize
        let featCount = ProposalFeatureVector.featureCount
        let classCount = Self.classOrder.count

        for item in proposals {
            guard item.patch8x64x64.count == patchElemCount, item.features.count == featCount else {
                return nil
            }
        }

        inferLock.lock()
        defer { inferLock.unlock() }

        var allPredictions: [ClassifierPrediction] = []
        allPredictions.reserveCapacity(proposals.count)

        @inline(__always)
        func predictionFromRaw(_ raw: [Float]) -> ClassifierPrediction {
            let probs = softmaxIfNeeded(raw)
            var bestDefectIdx = 0
            var bestDefectProb: Float = -1
            for k in 0..<4 {
                if probs[k] > bestDefectProb {
                    bestDefectProb = probs[k]
                    bestDefectIdx = k
                }
            }
            var bestNonDefectIdx = 4
            var bestNonDefectProb: Float = -1
            for k in 4..<classCount {
                if probs[k] > bestNonDefectProb {
                    bestNonDefectProb = probs[k]
                    bestNonDefectIdx = k
                }
            }
            let defectProbSum = probs[0] + probs[1] + probs[2] + probs[3]
            let isDefect = defectProbSum >= 0.48 || defectProbSum >= bestNonDefectProb
            let semantic = isDefect ? Self.classOrder[bestDefectIdx] : Self.classOrder[bestNonDefectIdx]
            let conf = isDefect
                ? min(max(defectProbSum, 0.0), 0.99)
                : min(max(bestNonDefectProb, 0.0), 0.99)
            return ClassifierPrediction(
                semanticClass: semantic,
                confidence: conf,
                classProbabilities: probs,
                usedCoreML: true
            )
        }

        // Fast path: single pooled [32, 8, 64, 64] + [32, 16] prediction dispatch (zero per-batch allocations)
        if supportsBatch32Tensor {
            if pooledPatch32 == nil {
                pooledPatch32 = try? MLMultiArray(shape: [NSNumber(value: Self.batchSize), 8, 64, 64], dataType: .float32)
            }
            if pooledFeat32 == nil {
                pooledFeat32 = try? MLMultiArray(shape: [NSNumber(value: Self.batchSize), 16], dataType: .float32)
            }
        }

        if supportsBatch32Tensor, let patchArr = pooledPatch32, let featArr = pooledFeat32,
           let batchProviderInput = try? MLDictionaryFeatureProvider(dictionary: [
               modelInfo.patchKey: MLFeatureValue(multiArray: patchArr),
               modelInfo.featKey: MLFeatureValue(multiArray: featArr)
           ])
        {
            let pBase = patchArr.dataPointer.assumingMemoryBound(to: Float.self)
            let fBase = featArr.dataPointer.assumingMemoryBound(to: Float.self)
            let predOpts = MLPredictionOptions()
            var start = 0
            var fastPathOK = true

            while start < proposals.count {
                let end = min(start + Self.batchSize, proposals.count)
                let countInBatch = end - start

                for b in 0..<countInBatch {
                    let item = proposals[start + b]
                    item.patch8x64x64.withUnsafeBufferPointer { src in
                        pBase.advanced(by: b * patchElemCount).update(from: src.baseAddress!, count: patchElemCount)
                    }
                    item.features.withUnsafeBufferPointer { src in
                        fBase.advanced(by: b * featCount).update(from: src.baseAddress!, count: featCount)
                    }
                }
                if countInBatch < Self.batchSize {
                    let tailPatches = (Self.batchSize - countInBatch) * patchElemCount
                    let tailFeats = (Self.batchSize - countInBatch) * featCount
                    pBase.advanced(by: countInBatch * patchElemCount).initialize(repeating: 0, count: tailPatches)
                    fBase.advanced(by: countInBatch * featCount).initialize(repeating: 0, count: tailFeats)
                }

                let batchOut: MLFeatureProvider? = autoreleasepool {
                    try? modelInfo.model.prediction(from: batchProviderInput, options: predOpts)
                }
                guard let outFeat = batchOut,
                      let outArr = outFeat.featureValue(for: modelInfo.outKey)?.multiArrayValue,
                      outArr.count >= countInBatch * classCount else {
                    fastPathOK = false
                    break
                }

                let oPtr = outArr.dataPointer.assumingMemoryBound(to: Float.self)
                for b in 0..<countInBatch {
                    var raw = [Float](repeating: 0, count: classCount)
                    let rowPtr = oPtr.advanced(by: b * classCount)
                    for k in 0..<classCount {
                        raw[k] = rowPtr[k]
                    }
                    allPredictions.append(predictionFromRaw(raw))
                }
                start = end
            }

            if fastPathOK {
                return allPredictions
            }
            supportsBatch32Tensor = false
            allPredictions.removeAll(keepingCapacity: true)
        }

        // Fallback path for fixed-batch-1 custom models using pooled unit MLMultiArrays
        if pooledUnitPatches.count < Self.batchSize {
            pooledUnitPatches.removeAll(keepingCapacity: true)
            pooledUnitFeats.removeAll(keepingCapacity: true)
            for _ in 0..<Self.batchSize {
                guard let p = try? MLMultiArray(shape: [1, 8, 64, 64], dataType: .float32),
                      let f = try? MLMultiArray(shape: [1, 16], dataType: .float32) else {
                    return nil
                }
                pooledUnitPatches.append(p)
                pooledUnitFeats.append(f)
            }
        }

        let predOpts = MLPredictionOptions()
        var start = 0
        while start < proposals.count {
            let end = min(start + Self.batchSize, proposals.count)
            let countInBatch = end - start

            let ok: Bool = autoreleasepool {
                var providers: [MLFeatureProvider] = []
                providers.reserveCapacity(countInBatch)
                for b in 0..<countInBatch {
                    let item = proposals[start + b]
                    let patchArr = pooledUnitPatches[b]
                    let featArr = pooledUnitFeats[b]
                    let pPtr = patchArr.dataPointer.assumingMemoryBound(to: Float.self)
                    item.patch8x64x64.withUnsafeBufferPointer { src in
                        pPtr.update(from: src.baseAddress!, count: patchElemCount)
                    }
                    let fPtr = featArr.dataPointer.assumingMemoryBound(to: Float.self)
                    item.features.withUnsafeBufferPointer { src in
                        fPtr.update(from: src.baseAddress!, count: featCount)
                    }
                    guard let provider = try? MLDictionaryFeatureProvider(dictionary: [
                        modelInfo.patchKey: MLFeatureValue(multiArray: patchArr),
                        modelInfo.featKey: MLFeatureValue(multiArray: featArr)
                    ]) else {
                        return false
                    }
                    providers.append(provider)
                }

                let batchProvider = MLArrayBatchProvider(array: providers)
                guard let batchOut = try? modelInfo.model.predictions(from: batchProvider, options: predOpts) else {
                    return false
                }
                for j in 0..<batchOut.count {
                    let outFeat = batchOut.features(at: j)
                    guard let outArr = outFeat.featureValue(for: modelInfo.outKey)?.multiArrayValue else {
                        return false
                    }
                    let count = min(classCount, outArr.count)
                    var raw = [Float](repeating: 0, count: classCount)
                    let ptr = outArr.dataPointer.assumingMemoryBound(to: Float.self)
                    for k in 0..<count {
                        raw[k] = ptr[k]
                    }
                    allPredictions.append(predictionFromRaw(raw))
                }
                return true
            }
            guard ok else { return nil }
            start = end
        }

        return allPredictions
    }

    private func softmaxIfNeeded(_ values: [Float]) -> [Float] {
        var sum: Float = 0
        var inUnitRange = true
        for v in values {
            if v < -1e-4 || v > 1.0001 {
                inUnitRange = false
                break
            }
            sum += v
        }
        if inUnitRange && abs(sum - 1.0) < 1e-2 {
            return values.map { min(max($0, 0.0), 1.0) }
        }
        guard let maxV = values.max() else { return values }
        var exps = [Float](repeating: 0, count: values.count)
        var expSum: Float = 0
        for i in values.indices {
            let e = exp(values[i] - maxV)
            exps[i] = e
            expSum += e
        }
        let inv = expSum > 1e-12 ? (1.0 / expSum) : (1.0 / Float(max(1, values.count)))
        return exps.map { $0 * inv }
    }

    // MARK: - Pure-Swift 16-Feature Calibrated Fallback

    public static func fallbackClassify(
        proposal: ProposalDumpItem,
        settings: RetouchSettings
    ) -> ClassifierPrediction {
        let f = proposal.features
        guard f.count == ProposalFeatureVector.featureCount else {
            return ClassifierPrediction(
                semanticClass: semanticClass(from: proposal.stage1Type),
                confidence: proposal.stage1Confidence,
                classProbabilities: [Float](repeating: 0, count: classOrder.count),
                usedCoreML: false
            )
        }

        // Unpack normalized 16 features
        let area = max(1, proposal.area)
        let aspectRatio = exp(f[1] * 3.0) // encoded as log1p(aspect - 1) / 3.0 or clamped; check decode below
        _ = aspectRatio
        let rawContrast = f[6]
        let chromaContrast = f[7]
        let bilateralSym = f[8]
        let edgeOverlap = f[9]
        let textOverlap = f[10]
        let textureCoherence = f[11]
        let textureAlignCos = f[12]
        let specularOverlap = f[13]
        let edgeBandOverlap = f[14]
        let maxSpan = max(proposal.bounds.width, proposal.bounds.height)

        var probs = [Float](repeating: 0.01, count: classOrder.count)

        // Check hard protection / FP semantic classes using the 16 features + calibrated stage1 confidence
        let isCompactStrong = rawContrast >= 0.24 && f[1] < 0.35 && edgeOverlap < 0.55
        if textOverlap >= 0.36 && proposal.stage1Type != .hairOrLint {
            probs[6] = 0.85
            return ClassifierPrediction(semanticClass: .textLogoOrBarcode, confidence: 0.85, classProbabilities: probs, usedCoreML: false)
        }
        if proposal.stage1Type == .hairOrLint && maxSpan < 10 && area < 14 && (textOverlap >= 0.08 || edgeBandOverlap >= 0.30 || textureCoherence >= 0.25) {
            let fpClass: SemanticCandidateClass = textOverlap >= 0.08 ? .textLogoOrBarcode : (edgeBandOverlap >= 0.30 ? .structuralEdgeOrBevel : .cleanSurfaceTexture)
            let idx = classOrder.firstIndex(of: fpClass) ?? 4
            probs[idx] = 0.80
            return ClassifierPrediction(semanticClass: fpClass, confidence: 0.80, classProbabilities: probs, usedCoreML: false)
        }
        if !isCompactStrong && edgeOverlap * settings.edgeProtectionStrength >= 0.24 && (area >= 15 || edgeOverlap * settings.edgeProtectionStrength >= 0.30) && (proposal.stage1Type != .hairOrLint || maxSpan >= 220) {
            probs[5] = 0.85
            return ClassifierPrediction(semanticClass: .structuralEdgeOrBevel, confidence: 0.85, classProbabilities: probs, usedCoreML: false)
        }
        if (proposal.stage1Type == .brightDust || proposal.stage1Type == .smudge)
            && (specularOverlap * settings.specularHighlightProtection >= 0.28 || (specularOverlap >= 0.50 && settings.specularHighlightProtection >= 0.30))
            && (proposal.stage1Type == .smudge || rawContrast < 0.45)
        {
            probs[7] = 0.82
            return ClassifierPrediction(semanticClass: .specularGlare, confidence: 0.82, classProbabilities: probs, usedCoreML: false)
        }
        if settings.preservePeriodicRidges && textureCoherence >= 0.28 && textureAlignCos >= 0.927 && f[1] >= 0.23 && (proposal.stage1Type != .hairOrLint || area < 30 || rawContrast < 0.12) {
            probs[4] = 0.84
            return ClassifierPrediction(semanticClass: .cleanSurfaceTexture, confidence: 0.84, classProbabilities: probs, usedCoreML: false)
        }
        if settings.preservePeriodicRidges && textureCoherence >= 0.35 && proposal.stage1Type != .hairOrLint && area <= 24 && rawContrast < 0.10 && chromaContrast < 0.05 {
            probs[4] = 0.78
            return ClassifierPrediction(semanticClass: .cleanSurfaceTexture, confidence: 0.78, classProbabilities: probs, usedCoreML: false)
        }

        // Colored lint/dust rescue boost when chromaContrast is strong even if luma contrast is modest
        let chromaBoost: Float = chromaContrast >= 0.045 ? min(0.18, (chromaContrast - 0.03) * 1.4) : 0.0
        let symBoost: Float = bilateralSym >= 0.55 ? 0.03 : 0.0
        let conf = min(max(proposal.stage1Confidence + chromaBoost + symBoost, 0.0), 0.99)

        let minConfFloor: Float = area <= 8 ? 0.66 : 0.52
        if conf < minConfFloor {
            let fpClass: SemanticCandidateClass
            if textOverlap > 0.18 {
                fpClass = .textLogoOrBarcode
            } else if edgeOverlap > 0.18 || edgeBandOverlap > 0.45 {
                fpClass = .structuralEdgeOrBevel
            } else if specularOverlap > 0.20 {
                fpClass = .specularGlare
            } else {
                fpClass = .cleanSurfaceTexture
            }
            let idx = classOrder.firstIndex(of: fpClass) ?? 4
            probs[idx] = 1.0 - conf
            return ClassifierPrediction(semanticClass: fpClass, confidence: 1.0 - conf, classProbabilities: probs, usedCoreML: false)
        }

        let sem = semanticClass(from: proposal.stage1Type)
        if let idx = classOrder.firstIndex(of: sem) {
            probs[idx] = conf
        }
        return ClassifierPrediction(semanticClass: sem, confidence: conf, classProbabilities: probs, usedCoreML: false)
    }

    public static func semanticClass(from type: DefectType) -> SemanticCandidateClass {
        switch type {
        case .brightDust: return .brightDust
        case .darkDust: return .darkDust
        case .hairOrLint: return .hairOrLint
        case .smudge: return .smudge
        }
    }

    // MARK: - Dual-Scale [8, 64, 64] Patch Extraction

    /// Extracts the dual-scale `[8, 64, 64]` Float32 patch (`32768` floats in `[C, H, W]` layout)
    /// centered on `bounds`:
    /// - `0..2`: 1x (`64x64`) RGB residual relative to masked local smooth background
    /// - `3`: 1x (`64x64`) candidate binary mask
    /// - `4..6`: 3x zoomed-out (`192x192 -> 64x64`) context RGB
    /// - `7`: 3x zoomed-out Scharr gradient magnitude
    public static func extractDualScalePatch(
        from buffer: ImageBuffer16,
        bounds: PixelRect,
        localMask: BitMask
    ) -> [Float] {
        let size = patchSize
        let plane = size * size
        var out = [Float](repeating: 0, count: patchChannels * plane)
        guard buffer.width > 0, buffer.height > 0, !bounds.isEmpty else { return out }

        let boxCx = Float(bounds.width) * 0.5
        let boxCy = Float(bounds.height) * 0.5
        var bestLx = bounds.width / 2
        var bestLy = bounds.height / 2
        if localMask.width == bounds.width && localMask.height == bounds.height {
            var bestDistSq = Float.greatestFiniteMagnitude
            for ly in 0..<localMask.height {
                for lx in 0..<localMask.width where localMask[lx, ly] {
                    let dx = Float(lx) - boxCx
                    let dy = Float(ly) - boxCy
                    let d2 = dx * dx + dy * dy
                    if d2 < bestDistSq {
                        bestDistSq = d2
                        bestLx = lx
                        bestLy = ly
                    }
                }
            }
        }
        let cx = bounds.x + bestLx
        let cy = bounds.y + bestLy

        // Extract one 192x192 window around (cx, cy) clamped to image bounds
        let win192 = PixelRect(x: cx - 96, y: cy - 96, width: 192, height: 192)
            .clamped(toWidth: buffer.width, height: buffer.height)
        guard !win192.isEmpty else { return out }
        let roi192 = buffer.extractFloat32ROI(rect: win192)

        @inline(__always)
        func sampleClampedRGB(_ gx: Int, _ gy: Int) -> (r: Float, g: Float, b: Float) {
            let sx = min(max(gx, win192.x), win192.maxX - 1) - win192.x
            let sy = min(max(gy, win192.y), win192.maxY - 1) - win192.y
            let idx = sy * win192.width + sx
            return (roi192.red[idx], roi192.green[idx], roi192.blue[idx])
        }

        // 1. 1x 64x64 RGB & binary mask
        let x0_1x = cx - 32
        let y0_1x = cy - 32
        var r1x = [Float](repeating: 0, count: plane)
        var g1x = [Float](repeating: 0, count: plane)
        var b1x = [Float](repeating: 0, count: plane)
        var cleanWeight = [Float](repeating: 0, count: plane)

        var cleanSumR: Double = 0, cleanSumG: Double = 0, cleanSumB: Double = 0
        var cleanCount = 0

        for py in 0..<size {
            let gy = y0_1x + py
            let row = py * size
            for px in 0..<size {
                let gx = x0_1x + px
                let idx = row + px
                let rgb = sampleClampedRGB(gx, gy)
                r1x[idx] = rgb.r
                g1x[idx] = rgb.g
                b1x[idx] = rgb.b

                let inMask: Bool
                if bounds.contains(x: gx, y: gy) {
                    inMask = localMask[gx - bounds.x, gy - bounds.y]
                } else {
                    inMask = false
                }
                if inMask {
                    out[3 * plane + idx] = 1.0
                    cleanWeight[idx] = 0.0
                } else {
                    cleanWeight[idx] = 1.0
                    cleanSumR += Double(rgb.r)
                    cleanSumG += Double(rgb.g)
                    cleanSumB += Double(rgb.b)
                    cleanCount += 1
                }
            }
        }

        // Masked local background RGB via Gaussian normalized convolution (sigma = 7.0)
        let fallbackR: Float = cleanCount > 0 ? Float(cleanSumR / Double(cleanCount)) : 0.5
        let fallbackG: Float = cleanCount > 0 ? Float(cleanSumG / Double(cleanCount)) : 0.5
        let fallbackB: Float = cleanCount > 0 ? Float(cleanSumB / Double(cleanCount)) : 0.5

        var wr = [Float](repeating: 0, count: plane)
        var wg = [Float](repeating: 0, count: plane)
        var wb = [Float](repeating: 0, count: plane)
        for i in 0..<plane {
            let w = cleanWeight[i]
            wr[i] = r1x[i] * w
            wg[i] = g1x[i] * w
            wb[i] = b1x[i] * w
        }
        let den = MorphologyEngine.gaussianBlur(cleanWeight, width: size, height: size, sigma: 7.0)
        let numR = MorphologyEngine.gaussianBlur(wr, width: size, height: size, sigma: 7.0)
        let numG = MorphologyEngine.gaussianBlur(wg, width: size, height: size, sigma: 7.0)
        let numB = MorphologyEngine.gaussianBlur(wb, width: size, height: size, sigma: 7.0)

        for i in 0..<plane {
            let d = den[i]
            let bgR = d > 0.05 ? (numR[i] / d) : fallbackR
            let bgG = d > 0.05 ? (numG[i] / d) : fallbackG
            let bgB = d > 0.05 ? (numB[i] / d) : fallbackB
            out[0 * plane + i] = r1x[i] - bgR
            out[1 * plane + i] = g1x[i] - bgG
            out[2 * plane + i] = b1x[i] - bgB
        }

        // 2. 3x zoomed-out 192x192 -> 64x64 context RGB + luma
        let x0_3x = cx - 96
        let y0_3x = cy - 96
        var luma3x = [Float](repeating: 0, count: plane)
        let inv9: Float = 1.0 / 9.0

        for py in 0..<size {
            let baseGY = y0_3x + py * 3
            let row = py * size
            for px in 0..<size {
                let baseGX = x0_3x + px * 3
                var sr: Float = 0, sg: Float = 0, sb: Float = 0
                for dy in 0..<3 {
                    for dx in 0..<3 {
                        let rgb = sampleClampedRGB(baseGX + dx, baseGY + dy)
                        sr += rgb.r
                        sg += rgb.g
                        sb += rgb.b
                    }
                }
                let mr = sr * inv9
                let mg = sg * inv9
                let mb = sb * inv9
                let idx = row + px
                out[4 * plane + idx] = mr
                out[5 * plane + idx] = mg
                out[6 * plane + idx] = mb
                luma3x[idx] = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
            }
        }

        // 3. Channel 7: 3x zoomed-out Scharr gradient magnitude
        let inv32: Float = 1.0 / 32.0
        for y in 0..<size {
            let ym = max(0, y - 1) * size
            let yc = y * size
            let yp = min(size - 1, y + 1) * size
            for x in 0..<size {
                let xm = max(0, x - 1)
                let xp = min(size - 1, x + 1)

                let tl = luma3x[ym + xm], tc = luma3x[ym + x], tr = luma3x[ym + xp]
                let ml = luma3x[yc + xm],                      mr = luma3x[yc + xp]
                let bl = luma3x[yp + xm], bc = luma3x[yp + x], br = luma3x[yp + xp]

                let gx = (3.0 * (tr - tl) + 10.0 * (mr - ml) + 3.0 * (br - bl)) * inv32
                let gy = (3.0 * (bl - tl) + 10.0 * (bc - tc) + 3.0 * (br - tr)) * inv32
                out[7 * plane + yc + x] = hypot(gx, gy)
            }
        }

        return out
    }
}
