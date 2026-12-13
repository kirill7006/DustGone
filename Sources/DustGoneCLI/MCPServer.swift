import DustGoneCore
import Foundation

/// Stdio JSON-RPC 2.0 Model Context Protocol (MCP) server exposing DustGoneCore
/// inspection, restoration, batch processing, material profiles, and 16-bit verification.
public enum MCPServer {
    public static func run() async {
        while let line = readLine(strippingNewline: true) {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }

            guard let data = trimmed.data(using: .utf8),
                  let req = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                writeResponse([
                    "jsonrpc": "2.0",
                    "id": NSNull(),
                    "error": [
                        "code": -32700,
                        "message": "Parse error"
                    ]
                ])
                continue
            }

            let idValue = req["id"]
            let method = req["method"] as? String ?? ""
            let params = req["params"] as? [String: Any] ?? [:]

            // JSON-RPC notifications (no id) must not receive a response
            if idValue == nil || idValue is NSNull {
                continue
            }

            let response = await handleRequest(id: idValue!, method: method, params: params)
            writeResponse(response)
        }
    }

    static func handleRequest(id: Any, method: String, params: [String: Any]) async -> [String: Any] {
        switch method {
        case "initialize":
            return [
                "jsonrpc": "2.0",
                "id": id,
                "result": [
                    "protocolVersion": "2024-11-05",
                    "capabilities": [
                        "tools": [:]
                    ],
                    "serverInfo": [
                        "name": "dustgone",
                        "version": "1.0.0"
                    ]
                ]
            ]

        case "ping":
            return [
                "jsonrpc": "2.0",
                "id": id,
                "result": [:]
            ]

        case "tools/list":
            return [
                "jsonrpc": "2.0",
                "id": id,
                "result": [
                    "tools": toolDefinitions()
                ]
            ]

        case "tools/call":
            let toolName = params["name"] as? String ?? ""
            let arguments = params["arguments"] as? [String: Any] ?? [:]
            let result = await callTool(name: toolName, arguments: arguments)
            return [
                "jsonrpc": "2.0",
                "id": id,
                "result": result
            ]

        default:
            return [
                "jsonrpc": "2.0",
                "id": id,
                "error": [
                    "code": -32601,
                    "message": "Method not found: \(method)"
                ]
            ]
        }
    }

    private static func toolDefinitions() -> [[String: Any]] {
        [
            [
                "name": "dustgone_analyze",
                "description": "Analyze a 16-bit or 8-bit image for dust, hairs/lint, and smudges without modifying files.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "path": ["type": "string", "description": "Absolute path to input image"],
                        "profile": ["type": "string", "description": "Material profile (mattePlastic, glossyPlastic, metal, brushedMetal, fdmPrint, fdmDark, fdmLight, glassDisplay, complexTexture, custom)"],
                        "mode": ["type": "string", "description": "Processing mode (automatic, semiAutomatic, manual)"],
                        "detectorBackend": ["type": "string", "description": "Detector backend (hybrid, classicalPhysics, denseANE)"],
                        "autoIsolateSubject": ["type": "boolean", "description": "Auto-isolate foreground subject via Vision ANE (default: true)"],
                        "autoDetectMaterialZones": ["type": "boolean", "description": "Auto-classify FDM/Plastic/Glass & LCD digit zones (default: true)"],
                        "useZoneMasking": ["type": "boolean", "description": "Restrict detection/restoration to active inclusion zones (default: true)"],
                        "dustLightDetection": ["type": "boolean", "description": "Enable bright dust detection"],
                        "dustDarkDetection": ["type": "boolean", "description": "Enable dark dust detection"],
                        "textProtectionStrength": ["type": "number", "description": "Text & digit protection strength 0.0-1.0"],
                        "useANECascade": ["type": "boolean", "description": "Enable Stage 2 ANE semantic cascade classifier (default: true)"],
                        "haloRefinementStrength": ["type": "number", "description": "HaloRefiner optical+USM halo capture strength 0.0-1.0 (default: 0.75)"],
                        "linearLightRestoration": ["type": "boolean", "description": "Use scene-linear light restoration (default: true)"]
                    ],
                    "required": ["path"]
                ]
            ],
            [
                "name": "dustgone_clean",
                "description": "Detect and non-destructively clean dust/hairs from an image, preserving 16-bit precision, ICC profile, and bit-exact pixels outside defect masks.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "inputPath": ["type": "string", "description": "Absolute path to source image"],
                        "outputPath": ["type": "string", "description": "Non-destructive output file path (required unless dryRun is true)"],
                        "profile": ["type": "string", "description": "Material profile (mattePlastic, glossyPlastic, metal, brushedMetal, fdmPrint, fdmDark, fdmLight, glassDisplay, complexTexture, custom)"],
                        "mode": ["type": "string", "description": "Processing mode"],
                        "detectorBackend": ["type": "string", "description": "Detector backend (hybrid, classicalPhysics, denseANE)"],
                        "autoIsolateSubject": ["type": "boolean", "description": "Auto-isolate foreground subject via Vision ANE (default: true)"],
                        "autoDetectMaterialZones": ["type": "boolean", "description": "Auto-classify FDM/Plastic/Glass & LCD digit zones (default: true)"],
                        "useZoneMasking": ["type": "boolean", "description": "Restrict detection/restoration to active inclusion zones (default: true)"],
                        "dustLightDetection": ["type": "boolean", "description": "Enable bright dust detection"],
                        "dustDarkDetection": ["type": "boolean", "description": "Enable dark dust detection"],
                        "textProtectionStrength": ["type": "number", "description": "Text & digit protection strength 0.0-1.0"],
                        "algorithm": ["type": "string", "description": "Restoration algorithm override (adaptive, harmonic, directional, telea, navierStokes, patchTexture, lamaCoreML)"],
                        "allowML": ["type": "boolean", "description": "Allow optional CoreML LaMaFP32 model when available"],
                        "useANECascade": ["type": "boolean", "description": "Enable Stage 2 ANE semantic cascade classifier (default: true)"],
                        "haloRefinementStrength": ["type": "number", "description": "HaloRefiner optical+USM halo capture strength 0.0-1.0 (default: 0.75)"],
                        "linearLightRestoration": ["type": "boolean", "description": "Use scene-linear light restoration (default: true)"],
                        "format": ["type": "string", "description": "Output format (tiff-lzw, tiff-uncompressed, tiff-packbits, png, jpeg)"],
                        "dryRun": ["type": "boolean", "description": "Run detection and restoration in memory without writing output file"]
                    ],
                    "required": ["inputPath"]
                ]
            ],
            [
                "name": "dustgone_batch",
                "description": "Process a directory or list of images with adaptive bounded concurrency and automatic CoreML memory unload on completion.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "inputDir": ["type": "string", "description": "Directory of images to clean"],
                        "inputPaths": ["type": "array", "items": ["type": "string"], "description": "Explicit list of input image paths"],
                        "outputDir": ["type": "string", "description": "Output directory for cleaned images"],
                        "profile": ["type": "string", "description": "Material profile (mattePlastic, glossyPlastic, metal, brushedMetal, fdmPrint, fdmDark, fdmLight, glassDisplay, complexTexture, custom)"],
                        "mode": ["type": "string", "description": "Processing mode"],
                        "detectorBackend": ["type": "string", "description": "Detector backend (hybrid, classicalPhysics, denseANE)"],
                        "autoIsolateSubject": ["type": "boolean", "description": "Auto-isolate foreground subject via Vision ANE (default: true)"],
                        "autoDetectMaterialZones": ["type": "boolean", "description": "Auto-classify FDM/Plastic/Glass & LCD digit zones (default: true)"],
                        "useZoneMasking": ["type": "boolean", "description": "Restrict detection/restoration to active inclusion zones (default: true)"],
                        "dustLightDetection": ["type": "boolean", "description": "Enable bright dust detection"],
                        "dustDarkDetection": ["type": "boolean", "description": "Enable dark dust detection"],
                        "textProtectionStrength": ["type": "number", "description": "Text & digit protection strength 0.0-1.0"],
                        "algorithm": ["type": "string", "description": "Restoration algorithm override"],
                        "allowML": ["type": "boolean", "description": "Allow optional CoreML LaMaFP32"],
                        "useANECascade": ["type": "boolean", "description": "Enable Stage 2 ANE semantic cascade classifier (default: true)"],
                        "haloRefinementStrength": ["type": "number", "description": "HaloRefiner optical+USM halo capture strength 0.0-1.0 (default: 0.75)"],
                        "linearLightRestoration": ["type": "boolean", "description": "Use scene-linear light restoration (default: true)"],
                        "format": ["type": "string", "description": "Output format"],
                        "concurrency": ["type": "integer", "description": "Optional max concurrent workers"],
                        "dryRun": ["type": "boolean", "description": "Analyze/simulate without writing files"]
                    ],
                    "required": ["outputDir"]
                ]
            ],
            [
                "name": "dustgone_profiles",
                "description": "List all available DustGone material profiles and their tuned detection/restoration settings.",
                "inputSchema": [
                    "type": "object",
                    "properties": [:]
                ]
            ],
            [
                "name": "dustgone_verify_16bit",
                "description": "Verify 16-bit depth preservation, ICC profile match, dimensions, and bit-exact pixel preservation outside the defect mask.",
                "inputSchema": [
                    "type": "object",
                    "properties": [
                        "originalPath": ["type": "string", "description": "Path to original input image"],
                        "exportedPath": ["type": "string", "description": "Path to exported cleaned image"],
                        "maskPath": ["type": "string", "description": "Optional path to defect mask image"]
                    ],
                    "required": ["originalPath", "exportedPath"]
                ]
            ]
        ]
    }

    private static func callTool(name: String, arguments: [String: Any]) async -> [String: Any] {
        do {
            switch name {
            case "dustgone_analyze":
                guard let path = arguments["path"] as? String, !path.isEmpty else {
                    return toolError("Missing required parameter 'path'")
                }
                let profile = parseProfile(arguments["profile"] as? String) ?? .mattePlastic
                let mode = parseMode(arguments["mode"] as? String) ?? .automatic
                var settings = profile.defaultSettings
                applyV020Arguments(arguments, to: &settings)
                let url = URL(fileURLWithPath: path)
                let session = try await RetouchSession.load(url: url, profile: profile, mode: mode, settings: settings)
                if settings.autoIsolateSubject { _ = try await session.selectSubjectAuto() }
                if settings.autoDetectMaterialZones { _ = try await session.autoDetectMaterialZones() }
                let result = try await session.detect(includeProtectionMaps: false)
                let zones = await session.zones
                let snap = await session.snapshot()
                let payload = CLIAnalyzeSummary(
                    inputPath: url.path,
                    width: result.width,
                    height: result.height,
                    sourceBitDepth: await session.originalBuffer.sourceBitDepth,
                    profile: profile.rawValue,
                    mode: mode.rawValue,
                    detectorBackend: (result.diagnostics?.effectiveBackend ?? settings.detectorBackend).rawValue,
                    useANECascade: settings.useANECascade,
                    haloRefinementStrength: settings.haloRefinementStrength,
                    aneCoreMLAvailable: DustPatchClassifier.isCoreMLAvailable(),
                    dustSegANEAvailable: DustSegANEDetector.isModelAvailable(),
                    zoneCount: zones.count,
                    zoneCoverageFraction: snap.zoneCoverageFraction,
                    zones: zones.map { CLIZoneSummary(from: $0) },
                    diagnostics: result.diagnostics,
                    candidateCount: result.candidates.count,
                    confirmedCount: result.candidates.filter { $0.tier == .confirmed }.count,
                    uncertainCount: result.candidates.filter { $0.tier == .uncertain }.count,
                    brightDustCount: result.candidates.filter { $0.type == .brightDust }.count,
                    darkDustCount: result.candidates.filter { $0.type == .darkDust }.count,
                    hairOrLintCount: result.candidates.filter { $0.type == .hairOrLint }.count,
                    smudgeCount: result.candidates.filter { $0.type == .smudge }.count,
                    totalDetectedPixels: result.allDetectedMask.setPixelCount,
                    maskOutputPath: nil,
                    candidates: result.candidates.map { CLICandidateSummary(from: $0) }
                )
                return try toolSuccessJSON(payload)

            case "dustgone_clean":
                guard let inputPath = arguments["inputPath"] as? String, !inputPath.isEmpty else {
                    return toolError("Missing required parameter 'inputPath'")
                }
                let inputURL = URL(fileURLWithPath: inputPath)
                let dryRun = (arguments["dryRun"] as? Bool) ?? false
                let profile = parseProfile(arguments["profile"] as? String) ?? .mattePlastic
                let mode = parseMode(arguments["mode"] as? String) ?? .automatic
                let algorithm = parseAlgorithm(arguments["algorithm"] as? String)
                let allowML = (arguments["allowML"] as? Bool) ?? false
                let format = parseImageFormat(arguments["format"] as? String)
                var settings = profile.defaultSettings
                applyV020Arguments(arguments, to: &settings)

                let outputURL: URL
                if let outPath = arguments["outputPath"] as? String, !outPath.isEmpty {
                    outputURL = URL(fileURLWithPath: outPath)
                } else {
                    outputURL = defaultNonDestructiveOutputURL(for: inputURL, format: format)
                }

                let session = try await RetouchSession.load(url: inputURL, profile: profile, mode: mode, settings: settings)
                if settings.autoIsolateSubject { _ = try await session.selectSubjectAuto() }
                if settings.autoDetectMaterialZones { _ = try await session.autoDetectMaterialZones() }
                let detection = try await session.detect(includeProtectionMaps: false)
                let options = RestorationOptions(allowML: allowML, algorithmOverride: algorithm)
                let restoration = try await session.restore(options: options)
                if !dryRun {
                    try await session.export(to: outputURL, format: format ?? inferImageFormat(for: outputURL))
                }
                if restoration.usedLaMa {
                    await LaMaInpainter.shared.unload()
                }

                let zones = await session.zones
                let snap = await session.snapshot()
                let payload = CLICleanSummary(
                    inputPath: inputURL.path,
                    outputPath: dryRun ? nil : outputURL.path,
                    maskOutputPath: nil,
                    dryRun: dryRun,
                    width: await session.workingBuffer.width,
                    height: await session.workingBuffer.height,
                    sourceBitDepth: await session.workingBuffer.sourceBitDepth,
                    profile: profile.rawValue,
                    mode: mode.rawValue,
                    detectorBackend: (detection.diagnostics?.effectiveBackend ?? settings.detectorBackend).rawValue,
                    useANECascade: settings.useANECascade,
                    haloRefinementStrength: settings.haloRefinementStrength,
                    linearLightRestoration: settings.linearLightRestoration,
                    zoneCount: zones.count,
                    zoneCoverageFraction: snap.zoneCoverageFraction,
                    zones: zones.map { CLIZoneSummary(from: $0) },
                    diagnostics: detection.diagnostics,
                    detectedCount: detection.candidates.count,
                    appliedCount: restoration.appliedDefectCount,
                    changedPixelCount: restoration.changedMask.setPixelCount,
                    usedLaMa: restoration.usedLaMa,
                    elapsedSeconds: restoration.elapsedSeconds,
                    candidates: detection.candidates.map { CLICandidateSummary(from: $0) }
                )
                return try toolSuccessJSON(payload)

            case "dustgone_batch":
                guard let outputDirStr = arguments["outputDir"] as? String, !outputDirStr.isEmpty else {
                    return toolError("Missing required parameter 'outputDir'")
                }
                let outputDir = URL(fileURLWithPath: outputDirStr, isDirectory: true)
                var inputURLs: [URL] = []
                if let paths = arguments["inputPaths"] as? [String] {
                    inputURLs.append(contentsOf: paths.map { URL(fileURLWithPath: $0) })
                }
                if let dirStr = arguments["inputDir"] as? String, !dirStr.isEmpty {
                    inputURLs.append(contentsOf: collectImageURLs(in: URL(fileURLWithPath: dirStr, isDirectory: true)))
                }
                guard !inputURLs.isEmpty else {
                    return toolError("Provide 'inputDir' or non-empty 'inputPaths'")
                }

                let profile = parseProfile(arguments["profile"] as? String) ?? .mattePlastic
                let mode = parseMode(arguments["mode"] as? String) ?? .automatic
                let algorithm = parseAlgorithm(arguments["algorithm"] as? String)
                let allowML = (arguments["allowML"] as? Bool) ?? false
                let format = parseImageFormat(arguments["format"] as? String) ?? .tiffLZW
                let concurrency = arguments["concurrency"] as? Int
                let dryRun = (arguments["dryRun"] as? Bool) ?? false
                var settings = profile.defaultSettings
                applyV020Arguments(arguments, to: &settings)

                if dryRun {
                    var dryItems: [MCPBatchItemPayload] = []
                    for url in inputURLs {
                        let session = try await RetouchSession.load(url: url, profile: profile, mode: mode, settings: settings)
                        if settings.autoIsolateSubject { _ = try await session.selectSubjectAuto() }
                        if settings.autoDetectMaterialZones { _ = try await session.autoDetectMaterialZones() }
                        let det = try await session.detect()
                        let zones = await session.zones
                        let snap = await session.snapshot()
                        dryItems.append(MCPBatchItemPayload(
                            id: UUID(),
                            inputPath: url.path,
                            outputPath: outputDir.appendingPathComponent(url.lastPathComponent).path,
                            status: .completed,
                            detectedCount: det.candidates.count,
                            appliedCount: 0,
                            usedLaMa: false,
                            elapsedSeconds: 0,
                            errorMessage: nil,
                            zoneCount: zones.count,
                            zoneCoverageFraction: snap.zoneCoverageFraction,
                            diagnostics: det.diagnostics,
                            candidates: det.candidates.map { CLICandidateSummary(from: $0) }
                        ))
                    }
                    let summary = MCPBatchSummaryPayload(
                        totalCount: dryItems.count,
                        completedCount: dryItems.count,
                        failedCount: 0,
                        cancelledCount: 0,
                        elapsedSeconds: 0,
                        peakFootprintBytes: ResourceGovernor.currentFootprintBytes(),
                        detectorBackend: settings.detectorBackend.rawValue,
                        autoIsolateSubject: settings.autoIsolateSubject,
                        autoDetectMaterialZones: settings.autoDetectMaterialZones,
                        useANECascade: settings.useANECascade,
                        haloRefinementStrength: settings.haloRefinementStrength,
                        linearLightRestoration: settings.linearLightRestoration,
                        items: dryItems
                    )
                    return try toolSuccessJSON(summary)
                }

                let specs = inputURLs.map { url in
                    let stem = url.deletingPathExtension().lastPathComponent
                    let outFile = outputDir.appendingPathComponent("\(stem)_cleaned.\(format.fileExtension)")
                    return BatchItemSpec(inputURL: url, outputURL: outFile, format: format)
                }
                if !settings.autoIsolateSubject && !settings.autoDetectMaterialZones {
                    let manager = BatchQueueManager()
                    let summary = await manager.processBatch(
                        items: specs,
                        profile: profile,
                        mode: mode,
                        settings: settings,
                        restorationOptions: RestorationOptions(allowML: allowML, algorithmOverride: algorithm),
                        requestedMaxConcurrency: concurrency
                    )
                    return try toolSuccessJSON(summary)
                }
                let batchStart = CFAbsoluteTimeGetCurrent()
                var batchItems: [MCPBatchItemPayload] = []
                var peakFootprint = ResourceGovernor.currentFootprintBytes()
                var completedCount = 0
                var failedCount = 0
                for spec in specs {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    do {
                        let session = try await RetouchSession.load(url: spec.inputURL, profile: profile, mode: mode, settings: settings)
                        if settings.autoIsolateSubject { _ = try await session.selectSubjectAuto() }
                        if settings.autoDetectMaterialZones { _ = try await session.autoDetectMaterialZones() }
                        let det = try await session.detect(includeProtectionMaps: false)
                        let rest = try await session.restore(options: RestorationOptions(allowML: allowML, algorithmOverride: algorithm))
                        try await session.export(to: spec.outputURL, format: spec.format)
                        let zones = await session.zones
                        let snap = await session.snapshot()
                        completedCount += 1
                        batchItems.append(MCPBatchItemPayload(
                            id: spec.id,
                            inputPath: spec.inputURL.path,
                            outputPath: spec.outputURL.path,
                            status: .completed,
                            detectedCount: det.candidates.count,
                            appliedCount: rest.appliedDefectCount,
                            usedLaMa: rest.usedLaMa,
                            elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                            errorMessage: nil,
                            zoneCount: zones.count,
                            zoneCoverageFraction: snap.zoneCoverageFraction,
                            diagnostics: det.diagnostics,
                            candidates: det.candidates.map { CLICandidateSummary(from: $0) }
                        ))
                    } catch {
                        failedCount += 1
                        batchItems.append(MCPBatchItemPayload(
                            id: spec.id,
                            inputPath: spec.inputURL.path,
                            outputPath: spec.outputURL.path,
                            status: .failed,
                            detectedCount: 0,
                            appliedCount: 0,
                            usedLaMa: false,
                            elapsedSeconds: CFAbsoluteTimeGetCurrent() - t0,
                            errorMessage: error.localizedDescription,
                            zoneCount: 0,
                            zoneCoverageFraction: 1.0,
                            diagnostics: nil,
                            candidates: []
                        ))
                    }
                    let fp = ResourceGovernor.currentFootprintBytes()
                    if fp > peakFootprint { peakFootprint = fp }
                }
                await LaMaInpainter.shared.unload()
                let summary = MCPBatchSummaryPayload(
                    totalCount: specs.count,
                    completedCount: completedCount,
                    failedCount: failedCount,
                    cancelledCount: 0,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - batchStart,
                    peakFootprintBytes: peakFootprint,
                    detectorBackend: settings.detectorBackend.rawValue,
                    autoIsolateSubject: settings.autoIsolateSubject,
                    autoDetectMaterialZones: settings.autoDetectMaterialZones,
                    useANECascade: settings.useANECascade,
                    haloRefinementStrength: settings.haloRefinementStrength,
                    linearLightRestoration: settings.linearLightRestoration,
                    items: batchItems
                )
                return try toolSuccessJSON(summary)

            case "dustgone_profiles":
                let list = MaterialProfile.allCases.map { p in
                    CLIProfileEntry(name: p.rawValue, displayName: p.displayName, settings: p.defaultSettings)
                }
                return try toolSuccessJSON(list)

            case "dustgone_verify_16bit":
                guard let origPath = arguments["originalPath"] as? String,
                      let expPath = arguments["exportedPath"] as? String else {
                    return toolError("Missing required parameters 'originalPath' and 'exportedPath'")
                }
                let orig = try PrecisionImageIO.load(url: URL(fileURLWithPath: origPath))
                let exp = try PrecisionImageIO.load(url: URL(fileURLWithPath: expPath))
                var mask: BitMask?
                if let maskPath = arguments["maskPath"] as? String, !maskPath.isEmpty {
                    let maskImg = try PrecisionImageIO.load(url: URL(fileURLWithPath: maskPath))
                    var bm = BitMask(width: maskImg.width, height: maskImg.height)
                    for y in 0..<maskImg.height {
                        for x in 0..<maskImg.width {
                            let idx = (y * maskImg.width + x) * 3
                            if maskImg.pixels[idx] > 32767 {
                                bm.set(x, y, true)
                            }
                        }
                    }
                    mask = bm
                }
                let report = try QualityEvaluator.verifyExportIntegrity(
                    original: orig,
                    restoredInMemory: exp,
                    exportedURL: URL(fileURLWithPath: expPath),
                    changedMask: mask
                )
                return try toolSuccessJSON(report)

            default:
                return toolError("Unknown tool: \(name)")
            }
        } catch {
            return toolError(error.localizedDescription)
        }
    }

    private static func applyV020Arguments(_ arguments: [String: Any], to settings: inout RetouchSettings) {
        if let useANE = arguments["useANECascade"] as? Bool {
            settings.useANECascade = useANE
        }
        if let haloNum = arguments["haloRefinementStrength"] as? NSNumber {
            settings.haloRefinementStrength = min(max(haloNum.floatValue, 0.0), 1.0)
        }
        if let linearLight = arguments["linearLightRestoration"] as? Bool {
            settings.linearLightRestoration = linearLight
        }
        if let backendStr = arguments["detectorBackend"] as? String,
           let backend = parseDetectorBackend(backendStr) {
            settings.detectorBackend = backend
        }
        if let autoSubj = arguments["autoIsolateSubject"] as? Bool {
            settings.autoIsolateSubject = autoSubj
        }
        if let autoZones = arguments["autoDetectMaterialZones"] as? Bool {
            settings.autoDetectMaterialZones = autoZones
        }
        if let useZones = arguments["useZoneMasking"] as? Bool {
            settings.useZoneMasking = useZones
        }
        if let lightDust = arguments["dustLightDetection"] as? Bool {
            settings.dustLightDetection = lightDust
        }
        if let darkDust = arguments["dustDarkDetection"] as? Bool {
            settings.dustDarkDetection = darkDust
        }
        if let textProt = arguments["textProtectionStrength"] as? NSNumber {
            settings.textProtectionStrength = min(max(textProt.floatValue, 0.0), 1.0)
        }
        if let radius = arguments["inpaintRadius"] as? NSNumber {
            settings.inpaintRadius = min(max(radius.floatValue, 1.0), 16.0)
        }
    }

    private struct MCPBatchItemPayload: Codable, Sendable {
        let id: UUID
        let inputPath: String
        let outputPath: String
        let status: BatchItemStatus
        let detectedCount: Int
        let appliedCount: Int
        let usedLaMa: Bool
        let elapsedSeconds: Double
        let errorMessage: String?
        let zoneCount: Int
        let zoneCoverageFraction: Float
        let diagnostics: DetectionDiagnostics?
        let candidates: [CLICandidateSummary]
    }

    private struct MCPBatchSummaryPayload: Codable, Sendable {
        let totalCount: Int
        let completedCount: Int
        let failedCount: Int
        let cancelledCount: Int
        let elapsedSeconds: Double
        let peakFootprintBytes: UInt64
        let detectorBackend: String
        let autoIsolateSubject: Bool
        let autoDetectMaterialZones: Bool
        let useANECascade: Bool
        let haloRefinementStrength: Float
        let linearLightRestoration: Bool
        let items: [MCPBatchItemPayload]
    }

    private static func toolSuccessJSON<T: Encodable>(_ value: T) throws -> [String: Any] {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        let text = String(data: data, encoding: .utf8) ?? "{}"
        return [
            "content": [
                [
                    "type": "text",
                    "text": text
                ]
            ],
            "isError": false
        ]
    }

    private static func toolError(_ message: String) -> [String: Any] {
        [
            "content": [
                [
                    "type": "text",
                    "text": message
                ]
            ],
            "isError": true
        ]
    }

    private static func writeResponse(_ object: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]),
              let text = String(data: data, encoding: .utf8) else {
            return
        }
        print(text)
        fflush(stdout)
    }
}
