import CoreGraphics
import CoreML
import DustGoneCore
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers
import Vision

// MARK: - Shared CLI / MCP Summary DTOs

struct CLICandidateSummary: Codable, Sendable {
    let id: UUID
    let type: String
    let semanticClass: String
    let classifierScore: Float?
    let tier: String
    let confidence: Float
    let area: Int
    let bounds: PixelRect
    let aspectRatio: Float
    let recommendedAlgorithm: String

    init(from c: DefectCandidate) {
        self.id = c.id
        self.type = c.type.rawValue
        self.semanticClass = c.semanticClass.rawValue
        self.classifierScore = c.classifierScore
        self.tier = c.tier.rawValue
        self.confidence = c.confidence
        self.area = c.area
        self.bounds = c.bounds
        self.aspectRatio = c.aspectRatio
        self.recommendedAlgorithm = c.recommendedAlgorithm.rawValue
    }
}

struct CLIZoneSummary: Codable, Sendable {
    let id: UUID
    let kind: String
    let name: String
    let enabled: Bool
    let inverted: Bool
    let materialOverride: String?
    let rect: PixelRect

    init(from z: RetouchZone) {
        self.id = z.id
        self.kind = z.kind.rawValue
        self.name = z.name
        self.enabled = z.enabled
        self.inverted = z.inverted
        self.materialOverride = z.materialOverride?.rawValue
        self.rect = z.rect
    }
}

struct CLIAnalyzeSummary: Codable, Sendable {
    let inputPath: String
    let width: Int
    let height: Int
    let sourceBitDepth: Int
    let profile: String
    let mode: String
    let detectorBackend: String
    let useANECascade: Bool
    let haloRefinementStrength: Float
    let aneCoreMLAvailable: Bool
    let dustSegANEAvailable: Bool
    let zoneCount: Int
    let zoneCoverageFraction: Float
    let zones: [CLIZoneSummary]
    let diagnostics: DetectionDiagnostics?
    let candidateCount: Int
    let confirmedCount: Int
    let uncertainCount: Int
    let brightDustCount: Int
    let darkDustCount: Int
    let hairOrLintCount: Int
    let smudgeCount: Int
    let totalDetectedPixels: Int
    let maskOutputPath: String?
    let candidates: [CLICandidateSummary]
}

struct CLICleanSummary: Codable, Sendable {
    let inputPath: String
    let outputPath: String?
    let maskOutputPath: String?
    let dryRun: Bool
    let width: Int
    let height: Int
    let sourceBitDepth: Int
    let profile: String
    let mode: String
    let detectorBackend: String
    let useANECascade: Bool
    let haloRefinementStrength: Float
    let linearLightRestoration: Bool
    let zoneCount: Int
    let zoneCoverageFraction: Float
    let zones: [CLIZoneSummary]
    let diagnostics: DetectionDiagnostics?
    let detectedCount: Int
    let appliedCount: Int
    let changedPixelCount: Int
    let usedLaMa: Bool
    let elapsedSeconds: Double
    let candidates: [CLICandidateSummary]
}

struct CLIProfileEntry: Codable, Sendable {
    let name: String
    let displayName: String
    let settings: RetouchSettings
}

struct CLIDoctorReport: Codable, Sendable {
    let osVersion: String
    let activeProcessorCount: Int
    let physicalMemoryGB: Double
    let physFootprintMB: Double
    let thermalState: String
    let recommendedBatchConcurrency: Int
    let metalAvailable: Bool
    let metalDeviceName: String?
    let visionSubjectAvailable: Bool
    let lamaCoreMLAvailable: Bool
    let lamaModelPath: String?
    let lamaCandidatePaths: [String]
    let classifierCoreMLAvailable: Bool
    let classifierModelPath: String?
    let classifierCandidatePaths: [String]
    let classifierANEAudit: ANEDiagnosticsReport?
    let dustSegANEAvailable: Bool
    let dustSegModelPath: String?
    let dustSegCandidatePaths: [String]
    let dustSegANEAudit: ANEDiagnosticsReport?
    let sam2Available: Bool
    let sam2DirectoryPath: String?
    let sam2CandidateDirectories: [String]
    let sam2ANEAudit: [String: ANEDiagnosticsReport]?
    let microInpaintCoreMLAvailable: Bool
    let microInpaintModelPath: String?
    let microInpaintANEAudit: ANEDiagnosticsReport?
}

// MARK: - Shared Parsers & Helpers

func parseProfile(_ raw: String?) -> MaterialProfile? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
    let norm = raw.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
    switch norm {
    case "automaterial", "auto": return .autoMaterial
    case "matteplastic", "matte": return .mattePlastic
    case "glossyplastic", "glossy": return .glossyPlastic
    case "metal", "anodizedmetal", "anodized": return .metal
    case "brushedmetal", "brushed": return .brushedMetal
    case "fdmprint", "fdm", "3dprint": return .fdmPrint
    case "fdmdark", "fdmdarkprint": return .fdmDark
    case "fdmlight", "fdmlightprint": return .fdmLight
    case "glassdisplay", "glass", "lcd", "display", "glasslcd": return .glassDisplay
    case "complextexture", "complex", "texture": return .complexTexture
    case "custom": return .custom
    default: return nil
    }
}

func parseDetectorBackend(_ raw: String?) -> DetectorBackend? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
    let norm = raw.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
    switch norm {
    case "hybrid": return .hybrid
    case "classicalphysics", "classical", "physics": return .classicalPhysics
    case "denseane", "dense", "ane": return .denseANE
    default: return nil
    }
}

func parseMode(_ raw: String?) -> ProcessingMode? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
    let norm = raw.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
    switch norm {
    case "automatic", "auto": return .automatic
    case "semiautomatic", "semi": return .semiAutomatic
    case "manual": return .manual
    default: return nil
    }
}

func parseAlgorithm(_ raw: String?) -> RestorationAlgorithm? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
    let norm = raw.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
    switch norm {
    case "adaptive": return .adaptive
    case "harmonic": return .harmonic
    case "directional": return .directional
    case "frequencyselective", "fsr": return .frequencySelective
    case "telea": return .telea
    case "navierstokes", "ns": return .navierStokes
    case "patchtexture", "patch": return .patchTexture
    case "lamacoreml", "lama", "ml": return .lamaCoreML
    default: return nil
    }
}

func parseImageFormat(_ raw: String?) -> ImageFormat? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else { return nil }
    switch raw {
    case "tiff", "tif", "tiff-lzw": return .tiffLZW
    case "tiff-uncompressed", "uncompressed": return .tiffUncompressed
    case "tiff-packbits", "packbits": return .tiffPackBits
    case "png": return .png
    case "jpg", "jpeg": return .jpeg(quality: 0.95)
    default: return nil
    }
}

func inferImageFormat(for url: URL) -> ImageFormat {
    switch url.pathExtension.lowercased() {
    case "png": return .png
    case "jpg", "jpeg": return .jpeg(quality: 0.95)
    default: return .tiffLZW
    }
}

func defaultNonDestructiveOutputURL(for inputURL: URL, format: ImageFormat?) -> URL {
    let fmt = format ?? inferImageFormat(for: inputURL)
    let dir = inputURL.deletingLastPathComponent()
    let stem = inputURL.deletingPathExtension().lastPathComponent
    return dir.appendingPathComponent("\(stem)_cleaned.\(fmt.fileExtension)")
}

func collectImageURLs(in directory: URL) -> [URL] {
    let fm = FileManager.default
    guard let items = try? fm.contentsOfDirectory(
        at: directory,
        includingPropertiesForKeys: [.isRegularFileKey],
        options: [.skipsHiddenFiles]
    ) else {
        return []
    }
    let supported = Set(["tif", "tiff", "png", "jpg", "jpeg"])
    return items
        .filter { supported.contains($0.pathExtension.lowercased()) }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
}

// MARK: - CLI Entry Point

@main
struct DustGoneCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            return
        }

        if subcommand == "--help" || subcommand == "-h" || subcommand == "help" {
            printUsage()
            return
        }
        if subcommand == "--version" || subcommand == "-v" {
            print("dustgone 1.0.0")
            return
        }

        let rest = Array(args.dropFirst())

        do {
            switch subcommand {
            case "analyze":
                try await runAnalyze(args: rest)
            case "mask":
                try await runMask(args: rest)
            case "clean":
                try await runClean(args: rest)
            case "batch":
                try await runBatch(args: rest)
            case "profiles":
                try runProfiles(args: rest)
            case "benchmark":
                try await runBenchmark(args: rest)
            case "dump-proposals":
                try await runDumpProposals(args: rest)
            case "bench-restore":
                try await runBenchRestore(args: rest)
            case "doctor":
                try await runDoctor(args: rest)
            case "mcp":
                await MCPServer.run()
            default:
                fail("Unknown subcommand '\(subcommand)'. Run 'dustgone --help' for usage.")
            }
        } catch {
            fail(error.localizedDescription)
        }
    }

    // MARK: - Argument Parser

    private struct ParsedArgs {
        var positionals: [String] = []
        var options: [String: String] = [:]
        var flags: Set<String> = []

        func hasFlag(_ name: String) -> Bool {
            flags.contains(name)
        }

        func option(_ name: String) -> String? {
            options[name]
        }
    }

    private static func parse(_ args: [String], valueOptions: Set<String>) throws -> ParsedArgs {
        var parsed = ParsedArgs()
        var i = 0
        while i < args.count {
            let arg = args[i]
            if arg.hasPrefix("--") {
                if let eqIdx = arg.firstIndex(of: "=") {
                    let key = String(arg[arg.index(arg.startIndex, offsetBy: 2)..<eqIdx])
                    let val = String(arg[arg.index(after: eqIdx)...])
                    parsed.options[key] = val
                } else {
                    let key = String(arg.dropFirst(2))
                    if valueOptions.contains(key) {
                        guard i + 1 < args.count else {
                            throw NSError(domain: "DustGoneCLI", code: 2, userInfo: [
                                NSLocalizedDescriptionKey: "Option --\(key) requires a value"
                            ])
                        }
                        parsed.options[key] = args[i + 1]
                        i += 1
                    } else {
                        parsed.flags.insert(key)
                    }
                }
            } else if arg == "-o" {
                let targetKey = valueOptions.contains("out") ? "out" : (valueOptions.contains("out-dir") ? "out-dir" : "out")
                guard i + 1 < args.count else {
                    throw NSError(domain: "DustGoneCLI", code: 2, userInfo: [
                        NSLocalizedDescriptionKey: "Option -o requires a value"
                    ])
                }
                parsed.options[targetKey] = args[i + 1]
                i += 1
            } else if arg.hasPrefix("-o=") {
                let targetKey = valueOptions.contains("out") ? "out" : (valueOptions.contains("out-dir") ? "out-dir" : "out")
                parsed.options[targetKey] = String(arg.dropFirst(3))
            } else if arg == "-h" {
                parsed.flags.insert("help")
            } else {
                parsed.positionals.append(arg)
            }
            i += 1
        }
        return parsed
    }

    private static func applyV020SettingsFlags(_ parsed: ParsedArgs, to settings: inout RetouchSettings) {
        if parsed.hasFlag("no-ane-cascade") {
            settings.useANECascade = false
        } else if parsed.hasFlag("ane-cascade") {
            settings.useANECascade = true
        }
        if parsed.hasFlag("no-halo-refinement") {
            settings.haloRefinementStrength = 0.0
        } else if let raw = parsed.option("halo-strength") ?? parsed.option("halo-refinement"),
                  let f = Float(raw) {
            settings.haloRefinementStrength = min(max(f, 0.0), 1.0)
        } else if parsed.hasFlag("halo-refinement") {
            settings.haloRefinementStrength = max(settings.haloRefinementStrength, 0.75)
        }
        if parsed.hasFlag("no-linear-light") {
            settings.linearLightRestoration = false
        } else if parsed.hasFlag("linear-light") {
            settings.linearLightRestoration = true
        }
        if let rawBackend = parsed.option("backend") ?? parsed.option("detector"),
           let backend = parseDetectorBackend(rawBackend) {
            settings.detectorBackend = backend
        }
        if let rawSens = parsed.option("sensitivity"), let sens = Float(rawSens) {
            settings.sensitivity = min(max(sens, 0.10), 1.0)
        }
        if let rawHairSens = parsed.option("hair-sensitivity"), let hs = Float(rawHairSens) {
            settings.hairSensitivity = min(max(hs, 0.10), 1.0)
        }
        if let rawConf = parsed.option("confidence-threshold"), let ct = Float(rawConf) {
            settings.confidenceAutoThreshold = min(max(ct, 0.40), 0.95)
        }
        if parsed.hasFlag("no-smart-auto") {
            settings.smartAutoForeground = false
        } else if parsed.hasFlag("smart-auto") {
            settings.smartAutoForeground = true
        }
        if parsed.hasFlag("no-auto-subject") {
            settings.autoIsolateSubject = false
            settings.smartAutoForeground = false
        } else if parsed.hasFlag("auto-subject") {
            settings.autoIsolateSubject = true
        }
        if parsed.hasFlag("no-auto-zones") {
            settings.autoDetectMaterialZones = false
            settings.smartAutoForeground = false
        } else if parsed.hasFlag("auto-zones") {
            settings.autoDetectMaterialZones = true
        }
        if parsed.hasFlag("no-zone-masking") {
            settings.useZoneMasking = false
        } else if parsed.hasFlag("zone-masking") {
            settings.useZoneMasking = true
        }
        if parsed.hasFlag("no-light-dust") {
            settings.dustLightDetection = false
        } else if parsed.hasFlag("light-dust") {
            settings.dustLightDetection = true
        }
        if parsed.hasFlag("no-dark-dust") {
            settings.dustDarkDetection = false
        } else if parsed.hasFlag("dark-dust") {
            settings.dustDarkDetection = true
        }
        if let rawTextProt = parsed.option("text-protection"), let tp = Float(rawTextProt) {
            settings.textProtectionStrength = min(max(tp, 0.0), 1.0)
        }
        if let rawRadius = parsed.option("inpaint-radius"), let rad = Float(rawRadius) {
            settings.inpaintRadius = min(max(rad, 1.0), 16.0)
        }
        if let rawDefocus = parsed.option("defocus-dust"), let df = Float(rawDefocus) {
            settings.defocusDustSensitivity = min(max(df, 0.0), 1.0)
        }
        if parsed.hasFlag("no-hair-tip-tracking") {
            settings.enableHairTipTracking = false
        } else if parsed.hasFlag("hair-tip-tracking") {
            settings.enableHairTipTracking = true
        }
        if parsed.hasFlag("no-auto-isolate-on-open") {
            settings.autoIsolateOnOpen = false
        } else if parsed.hasFlag("auto-isolate-on-open") {
            settings.autoIsolateOnOpen = true
        }
        if parsed.hasFlag("no-tangent-filter") {
            settings.tangentFilterEnabled = false
        } else if parsed.hasFlag("tangent-filter") {
            settings.tangentFilterEnabled = true
        }
    }

    private static func parseCollisionPolicy(_ raw: String?) -> ExportCollisionPolicy? {
        guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !raw.isEmpty else { return nil }
        switch raw {
        case "suffix", "append", "appendnumericsuffix": return .appendNumericSuffix
        case "skip", "skipexisting": return .skipExisting
        case "overwrite", "overwritepreviousexport": return .overwritePreviousExport
        default: return nil
        }
    }

    private static func prepareZonesIfRequested(on session: RetouchSession, settings: RetouchSettings) async throws {
        if settings.autoIsolateSubject {
            _ = try await session.selectSubjectAuto()
        }
        if settings.autoDetectMaterialZones {
            _ = try await session.autoDetectMaterialZones()
        }
    }

    // MARK: - Subcommands

    private static func runAnalyze(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "halo-strength", "backend", "detector", "mask-out", "text-protection", "inpaint-radius", "defocus-dust", "sensitivity", "hair-sensitivity", "confidence-threshold"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone analyze <input> [--profile <name>] [--mode <mode>] [--backend <hybrid|classicalPhysics|denseANE>] [--defocus-dust <0..1>] [--no-hair-tip-tracking] [--auto-subject|--no-auto-subject] [--auto-zones|--no-auto-zones] [--mask-out <path>] [--no-ane-cascade] [--json]")
        }
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let jsonOut = parsed.hasFlag("json")
        let maskOutPath = parsed.option("mask-out")
        let dryRun = parsed.hasFlag("dry-run")
        var settings = profile.defaultSettings
        applyV020SettingsFlags(parsed, to: &settings)

        let url = URL(fileURLWithPath: inputPath)
        let session = try await RetouchSession.load(url: url, profile: profile, mode: mode, settings: settings)
        try await prepareZonesIfRequested(on: session, settings: settings)
        let result = try await session.detect(includeProtectionMaps: false)
        let bitDepth = await session.originalBuffer.sourceBitDepth
        let zones = await session.zones
        let snap = await session.snapshot()

        if let maskOutPath, !dryRun {
            let maskOutURL = URL(fileURLWithPath: maskOutPath)
            try PrecisionImageIO.validateNonDestructive(sourceURL: url, destinationURL: maskOutURL)
            let mask = await session.currentMergedMask(includeUncertain: parsed.hasFlag("include-uncertain"), maskExpansion: 1)
            try saveBinaryMaskPNG(mask, to: maskOutURL)
        }

        let summary = CLIAnalyzeSummary(
            inputPath: url.path,
            width: result.width,
            height: result.height,
            sourceBitDepth: bitDepth,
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
            maskOutputPath: dryRun ? nil : maskOutPath,
            candidates: result.candidates.map { CLICandidateSummary(from: $0) }
        )

        if jsonOut {
            try printJSON(summary)
        } else {
            print("Analyze: \(url.lastPathComponent) (\(summary.width)x\(summary.height), \(summary.sourceBitDepth)-bit, profile=\(profile.rawValue), backend=\(summary.detectorBackend))")
            print("  Zones:      \(summary.zoneCount) (\(String(format: "%.1f%%", summary.zoneCoverageFraction * 100.0)) coverage)")
            print("  Candidates: \(summary.candidateCount) (confirmed=\(summary.confirmedCount), uncertain=\(summary.uncertainCount))")
            print("  Breakdown:  brightDust=\(summary.brightDustCount), darkDust=\(summary.darkDustCount), hairOrLint=\(summary.hairOrLintCount), smudge=\(summary.smudgeCount)")
            print("  Mask area:  \(summary.totalDetectedPixels) px")
        }
    }

    private static func runMask(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "out", "mask-out", "expansion", "halo-strength", "backend", "detector", "text-protection", "inpaint-radius", "defocus-dust", "sensitivity", "hair-sensitivity", "confidence-threshold"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone mask <input> [--out <mask.png>] [--profile <name>] [--backend <name>] [--include-uncertain] [--expansion <px>] [--no-ane-cascade] [--json]")
        }
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let includeUncertain = parsed.hasFlag("include-uncertain")
        let expansion = Int(parsed.option("expansion") ?? "1") ?? 1
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")
        var settings = profile.defaultSettings
        applyV020SettingsFlags(parsed, to: &settings)

        let inputURL = URL(fileURLWithPath: inputPath)
        let outURL: URL
        if let out = parsed.option("out") ?? parsed.option("mask-out") {
            outURL = URL(fileURLWithPath: out)
        } else {
            let stem = inputURL.deletingPathExtension().lastPathComponent
            outURL = inputURL.deletingLastPathComponent().appendingPathComponent("\(stem)_mask.png")
        }

        let session = try await RetouchSession.load(url: inputURL, profile: profile, mode: mode, settings: settings)
        try await prepareZonesIfRequested(on: session, settings: settings)
        let detection = try await session.detect(includeProtectionMaps: false)
        let mask = await session.currentMergedMask(includeUncertain: includeUncertain, maskExpansion: expansion)

        if !dryRun {
            try PrecisionImageIO.validateNonDestructive(sourceURL: inputURL, destinationURL: outURL)
            try saveBinaryMaskPNG(mask, to: outURL)
        }

        if jsonOut {
            struct MaskReport: Codable {
                let inputPath: String
                let outputPath: String?
                let dryRun: Bool
                let width: Int
                let height: Int
                let detectorBackend: String
                let zoneCount: Int
                let candidateCount: Int
                let maskPixelCount: Int
            }
            let zCount = await session.zones.count
            try printJSON(MaskReport(
                inputPath: inputURL.path,
                outputPath: dryRun ? nil : outURL.path,
                dryRun: dryRun,
                width: mask.width,
                height: mask.height,
                detectorBackend: (detection.diagnostics?.effectiveBackend ?? settings.detectorBackend).rawValue,
                zoneCount: zCount,
                candidateCount: detection.candidates.count,
                maskPixelCount: mask.setPixelCount
            ))
        } else {
            print("Mask: \(mask.setPixelCount) px from \(detection.candidates.count) candidates -> \(dryRun ? "(dry-run)" : outURL.path)")
        }
    }

    private static func runClean(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "algorithm", "out", "mask-out", "format", "intensity", "bit-depth", "halo-strength", "backend", "detector", "text-protection", "inpaint-radius", "defocus-dust", "sensitivity", "hair-sensitivity", "confidence-threshold", "naming-template", "subfolder", "collision"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone clean <input> [--out <output>] [--mask-out <mask.png>] [--profile <name>] [--mode <mode>] [--backend <hybrid|classicalPhysics|denseANE>] [--algorithm <alg>] [--defocus-dust <0..1>] [--no-hair-tip-tracking] [--auto-subject|--no-auto-subject] [--auto-zones|--no-auto-zones] [--allow-ml] [--allow-micro-inpaint] [--no-ane-cascade] [--no-halo-refinement] [--no-linear-light] [--format <fmt>] [--dry-run] [--json]")
        }
        let inputURL = URL(fileURLWithPath: inputPath)
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let algorithm = parseAlgorithm(parsed.option("algorithm"))
        let allowML = parsed.hasFlag("allow-ml")
        let allowMicroInpaint = parsed.hasFlag("allow-micro-inpaint")
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")
        let includeUncertain = parsed.hasFlag("include-uncertain")
        let intensity = Float(parsed.option("intensity") ?? "1.0") ?? 1.0
        let bitDepth = parsed.option("bit-depth").flatMap { Int($0) }
        let requestedFormat = parseImageFormat(parsed.option("format"))
        let namingTemplateOpt = parsed.option("naming-template")
        let subfolderOpt = parsed.option("subfolder")
        let collisionPolicy = parseCollisionPolicy(parsed.option("collision")) ?? .appendNumericSuffix
        let outURL: URL
        if let explicitOut = parsed.option("out") {
            outURL = URL(fileURLWithPath: explicitOut)
        } else if namingTemplateOpt != nil || subfolderOpt != nil {
            let destMode: ExportDestinationMode = subfolderOpt.map { .subfolderNextToOriginal($0) } ?? .customFolder(inputURL.deletingLastPathComponent())
            let fmt = requestedFormat ?? inferImageFormat(for: inputURL)
            let recipe = ExportRecipe(
                name: "CLI Clean",
                format: fmt,
                bitDepth: bitDepth,
                convertToSRGB: parsed.hasFlag("srgb"),
                destinationMode: destMode,
                namingTemplate: namingTemplateOpt ?? "{name}_cleaned",
                collisionPolicy: collisionPolicy
            )
            outURL = try recipe.resolveOutputURL(for: inputURL, profile: profile, counter: 1).outputURL
        } else {
            outURL = defaultNonDestructiveOutputURL(for: inputURL, format: requestedFormat)
        }
        let maskOutPath = parsed.option("mask-out")
        let exportFormat = requestedFormat ?? inferImageFormat(for: outURL)
        var settings = profile.defaultSettings
        applyV020SettingsFlags(parsed, to: &settings)

        let session = try await RetouchSession.load(url: inputURL, profile: profile, mode: mode, settings: settings)
        try await prepareZonesIfRequested(on: session, settings: settings)
        let detection = try await session.detect(includeProtectionMaps: false)
        if includeUncertain {
            await session.approveAllUncertain()
        }
        let options = RestorationOptions(
            allowML: allowML,
            allowMicroInpaint: allowMicroInpaint,
            algorithmOverride: algorithm,
            restorationIntensity: intensity
        )
        let restoration = try await session.restore(options: options)
        if !dryRun {
            try await session.export(to: outURL, format: exportFormat, bitDepth: bitDepth)
            if let maskOutPath {
                let maskOutURL = URL(fileURLWithPath: maskOutPath)
                try PrecisionImageIO.validateNonDestructive(sourceURL: inputURL, destinationURL: maskOutURL)
                try saveBinaryMaskPNG(restoration.changedMask, to: maskOutURL)
            }
        }
        if restoration.usedLaMa {
            await LaMaInpainter.shared.unload()
        }
        if allowMicroInpaint {
            await MicroInpaintInpainter.shared.unload()
        }

        let buf = await session.workingBuffer
        let zones = await session.zones
        let snap = await session.snapshot()
        let summary = CLICleanSummary(
            inputPath: inputURL.path,
            outputPath: dryRun ? nil : outURL.path,
            maskOutputPath: dryRun ? nil : maskOutPath,
            dryRun: dryRun,
            width: buf.width,
            height: buf.height,
            sourceBitDepth: buf.sourceBitDepth,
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

        if jsonOut {
            try printJSON(summary)
        } else {
            print("Cleaned \(inputURL.lastPathComponent): \(summary.appliedCount)/\(summary.detectedCount) defects (\(summary.changedPixelCount) px) in \(String(format: "%.2f", summary.elapsedSeconds))s [\(summary.detectorBackend)]\(summary.usedLaMa ? " [LaMa]" : "")")
            print("  Output: \(dryRun ? "(dry-run)" : outURL.path)")
        }
    }

    private static func runBatch(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "algorithm", "out-dir", "format", "concurrency", "halo-strength", "backend", "detector", "text-protection", "inpaint-radius", "defocus-dust", "sensitivity", "hair-sensitivity", "confidence-threshold", "naming-template", "subfolder", "mirror-tree", "collision", "bit-depth"])
        guard !parsed.positionals.isEmpty else {
            fail("Usage: dustgone batch <dir-or-files...> [--out-dir <dir>] [--profile <name>] [--mode <mode>] [--backend <name>] [--algorithm <alg>] [--defocus-dust <0..1>] [--no-hair-tip-tracking] [--naming-template <tmpl>] [--subfolder <name>] [--mirror-tree <baseDir>] [--collision <suffix|skip|overwrite>] [--srgb] [--bit-depth <8|16>] [--auto-subject|--no-auto-subject] [--auto-zones|--no-auto-zones] [--allow-ml] [--allow-micro-inpaint] [--no-ane-cascade] [--no-halo-refinement] [--no-linear-light] [--concurrency <n>] [--dry-run] [--json]")
        }

        let fm = FileManager.default
        var inputURLs: [URL] = []
        var firstDir: URL?
        for p in parsed.positionals {
            let url = URL(fileURLWithPath: p)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
                if firstDir == nil { firstDir = url }
                inputURLs.append(contentsOf: collectImageURLs(in: url))
            } else {
                inputURLs.append(url)
            }
        }
        guard !inputURLs.isEmpty else {
            fail("No supported image files found for batch processing.")
        }

        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let algorithm = parseAlgorithm(parsed.option("algorithm"))
        let allowML = parsed.hasFlag("allow-ml")
        let allowMicroInpaint = parsed.hasFlag("allow-micro-inpaint")
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")
        let concurrency = parsed.option("concurrency").flatMap { Int($0) }
        let format = parseImageFormat(parsed.option("format")) ?? .tiffLZW
        let bitDepth = parsed.option("bit-depth").flatMap { Int($0) }
        let convertToSRGB = parsed.hasFlag("srgb")
        let namingTemplate = parsed.option("naming-template") ?? "{name}_cleaned"
        let subfolder = parsed.option("subfolder")
        let mirrorTreeBase = parsed.option("mirror-tree")
        let collisionPolicy = parseCollisionPolicy(parsed.option("collision")) ?? .appendNumericSuffix
        let includeUncertain = parsed.hasFlag("include-uncertain")
        var settings = profile.defaultSettings
        applyV020SettingsFlags(parsed, to: &settings)

        let outDir: URL
        if let explicitOutDir = parsed.option("out-dir") {
            outDir = URL(fileURLWithPath: explicitOutDir, isDirectory: true)
        } else if let firstDir {
            outDir = firstDir.appendingPathComponent("cleaned", isDirectory: true)
        } else {
            outDir = inputURLs[0].deletingLastPathComponent().appendingPathComponent("cleaned", isDirectory: true)
        }

        let destinationMode: ExportDestinationMode
        if let mirrorTreeBase {
            destinationMode = .mirrorSubfolderTree(
                baseRoot: URL(fileURLWithPath: mirrorTreeBase, isDirectory: true),
                outputRoot: outDir
            )
        } else if let subfolder {
            destinationMode = .subfolderNextToOriginal(subfolder)
        } else {
            destinationMode = .customFolder(outDir)
        }

        let recipe = ExportRecipe(
            name: "CLI Batch",
            format: format,
            bitDepth: bitDepth,
            convertToSRGB: convertToSRGB,
            destinationMode: destinationMode,
            namingTemplate: namingTemplate,
            collisionPolicy: collisionPolicy
        )

        if dryRun {
            var items: [BatchItemResult] = []
            var reserved = Set<String>()
            for (index, url) in inputURLs.enumerated() {
                let start = CFAbsoluteTimeGetCurrent()
                let session = try await RetouchSession.load(url: url, profile: profile, mode: mode, settings: settings)
                try await prepareZonesIfRequested(on: session, settings: settings)
                let det = try await session.detect(includeProtectionMaps: false)
                let resolved = try recipe.resolveOutputURL(for: url, profile: profile, counter: index + 1, reservedPaths: reserved)
                reserved.insert(resolved.outputURL.resolvingSymlinksInPath().standardizedFileURL.path)
                items.append(BatchItemResult(
                    id: UUID(),
                    inputPath: url.path,
                    outputPath: resolved.outputURL.path,
                    status: .completed,
                    detectedCount: det.candidates.count,
                    appliedCount: 0,
                    usedLaMa: false,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - start,
                    skipped: resolved.shouldSkip
                ))
            }
            let summary = BatchSummary(
                totalCount: items.count,
                completedCount: items.count,
                failedCount: 0,
                cancelledCount: 0,
                elapsedSeconds: items.reduce(0) { $0 + $1.elapsedSeconds },
                peakFootprintBytes: ResourceGovernor.currentFootprintBytes(),
                items: items
            )
            if jsonOut {
                try printJSON(summary)
            } else {
                print("Batch dry-run: \(summary.completedCount)/\(summary.totalCount) analyzed -> target \(outDir.path)")
            }
            return
        }

        let manager = BatchQueueManager()
        let batchInputPairs: [(inputURL: URL, editState: ImageEditState?)] = inputURLs.map { ($0, nil) }
        let summary = await manager.processBatch(
            items: batchInputPairs,
            recipe: recipe,
            profile: profile,
            mode: mode,
            settings: settings,
            restorationOptions: RestorationOptions(
                allowML: allowML,
                allowMicroInpaint: allowMicroInpaint,
                algorithmOverride: algorithm
            ),
            requestedMaxConcurrency: concurrency,
            includeUncertainInBatch: includeUncertain
        )

        if jsonOut {
            try printJSON(summary)
        } else {
            let peakMB = Double(summary.peakFootprintBytes) / (1024.0 * 1024.0)
            print("Batch complete: \(summary.completedCount)/\(summary.totalCount) succeeded, \(summary.failedCount) failed in \(String(format: "%.2f", summary.elapsedSeconds))s (peak footprint \(String(format: "%.1f", peakMB)) MB)")
        }
    }

    private static func runProfiles(args: [String]) throws {
        let parsed = try parse(args, valueOptions: [])
        let entries = MaterialProfile.allCases.map {
            CLIProfileEntry(name: $0.rawValue, displayName: $0.displayName, settings: $0.defaultSettings)
        }
        if parsed.hasFlag("json") {
            try printJSON(entries)
        } else {
            for e in entries {
                let s = e.settings
                print("\(e.name) (\(e.displayName)): algorithm=\(s.preferredAlgorithm.rawValue), sensitivity=\(s.sensitivity), minContrastSigma=\(s.minContrastSigma), periodicRidges=\(s.preservePeriodicRidges), feather=\(s.featherRadius)")
            }
        }
    }

    private static func runBenchmark(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "algorithm", "limit", "halo-strength", "failures-out"])
        guard let datasetPath = parsed.positionals.first else {
            fail("Usage: dustgone benchmark <dataset_dir> [--profile <name|auto>] [--algorithm <alg>] [--allow-ml] [--allow-micro-inpaint] [--no-ane-cascade] [--no-halo-refinement] [--halo-refinement] [--no-linear-light] [--limit <n>] [--failures-out <path.json>] [--json]")
        }
        let explicitProfile = parsed.option("profile").flatMap { parseProfile($0) }
        let algorithm = parseAlgorithm(parsed.option("algorithm"))
        let allowML = parsed.hasFlag("allow-ml")
        let allowMicroInpaint = parsed.hasFlag("allow-micro-inpaint")
        let limit = parsed.option("limit").flatMap { Int($0) }
        let failuresOutPath = parsed.option("failures-out")
        let jsonOut = parsed.hasFlag("json")

        let datasetDir = URL(fileURLWithPath: datasetPath, isDirectory: true)
        let indexURL = datasetDir.appendingPathComponent("dataset_manifest.json")

        struct BenchDefect: Codable {
            let id: Int
            let type: String
            let bbox: PixelRect
            let area: Int
            let hardCaseFlags: [String]?
        }
        struct BenchManifest: Codable {
            let sampleId: String
            let surface: String
            let cleanGTPath: String
            let dirtyInputPath: String
            let gtMaskPath: String
            let defects: [BenchDefect]
        }
        struct BenchIndex: Codable {
            let split: String
            let samples: [BenchManifest]
        }

        let decoder = JSONDecoder()
        let manifests: [BenchManifest]
        if FileManager.default.fileExists(atPath: indexURL.path) {
            let index = try decoder.decode(BenchIndex.self, from: Data(contentsOf: indexURL))
            manifests = Array(index.samples.prefix(limit ?? index.samples.count))
        } else {
            let singleURL = datasetDir.appendingPathComponent("manifest.json")
            let single = try decoder.decode(BenchManifest.self, from: Data(contentsOf: singleURL))
            manifests = [single]
        }

        struct SampleBenchmarkResult: Codable {
            let sampleId: String
            let surface: String
            let profileUsed: String
            let elapsedSeconds: Double
            let detection: DetectionQualityReport
            let restoration: RestorationQualityReport
        }
        struct AggregateBenchmarkReport: Codable {
            let sampleCount: Int
            let classifierUsedCoreML: Bool
            let microInpaintEnabled: Bool
            let meanPixelPrecision: Double
            let meanPixelRecall: Double
            let meanPixelF1: Double
            let meanPixelIoU: Double
            let meanObjectPrecision: Double
            let meanObjectRecall: Double
            let simpleSurfaceObjectPrecision: Double
            let matteGlossyObjectPrecision: Double
            let totalObjectTP: Int
            let totalObjectFP: Int
            let totalObjectFN: Int
            let meanDustRecall: Double
            let meanHairRecall: Double
            let totalFPOverlappingTextShield: Int
            let totalFPOverlappingEdgeShield: Int
            let totalFPOverlappingTextureShield: Int
            let meanPSNR16Bit: Double
            let meanSSIMLocal: Double
            let meanDeltaE2000: Double
            let p95DeltaE2000: Double
            let meanSharpnessRatio: Double
            let meanBoundarySeamJumpRatio: Double
            let totalOutsideMaskDiffs: Int
            let allBitDepthMatch: Bool
            let allICCMatch: Bool
            let totalElapsedSeconds: Double
            let peakFootprintMB: Double
            let samples: [SampleBenchmarkResult]
        }

        struct FalsePositiveFailure: Codable {
            let sampleId: String
            let surface: String
            let bounds: PixelRect
            let area: Int
            let predictedType: String
            let semanticClass: String
            let confidence: Float
            let classifierScore: Float?
            let overlapsEdgeShield: Bool
            let overlapsTextShield: Bool
            let overlapsTextureShield: Bool
        }
        struct MissedDefectFailure: Codable {
            let sampleId: String
            let surface: String
            let defectId: Int
            let type: String
            let bbox: PixelRect
            let area: Int
            let hardCaseFlags: [String]
            let overlappedByUncertain: Bool
        }
        struct FailureExportReport: Codable {
            let datasetPath: String
            let sampleCount: Int
            let falsePositives: [FalsePositiveFailure]
            let missedDefects: [MissedDefectFailure]
        }

        let startAll = CFAbsoluteTimeGetCurrent()
        var sampleResults: [SampleBenchmarkResult] = []
        var peakFootprint = ResourceGovernor.currentFootprintBytes()
        var anyClassifierCoreML = false
        var fpFailures: [FalsePositiveFailure] = []
        var fnFailures: [MissedDefectFailure] = []

        for m in manifests {
            let sampleDir = FileManager.default.fileExists(atPath: indexURL.path)
                ? datasetDir.appendingPathComponent(m.sampleId, isDirectory: true)
                : datasetDir
            let dirtyURL = resolvePath(m.dirtyInputPath, relativeTo: sampleDir)
            let cleanURL = resolvePath(m.cleanGTPath, relativeTo: sampleDir)
            let maskURL = resolvePath(m.gtMaskPath, relativeTo: sampleDir)

            let dirty = try PrecisionImageIO.load(url: dirtyURL)
            let clean = try PrecisionImageIO.load(url: cleanURL)
            let gtMaskImg = try PrecisionImageIO.load(url: maskURL)

            var gtMask = BitMask(width: gtMaskImg.width, height: gtMaskImg.height)
            for y in 0..<gtMaskImg.height {
                for x in 0..<gtMaskImg.width {
                    let idx = (y * gtMaskImg.width + x) * 3
                    if gtMaskImg.pixels[idx] > 32767 {
                        gtMask.set(x, y, true)
                    }
                }
            }

            let gtObjects: [GroundTruthDefect] = m.defects.map { d in
                let dt = DefectType(rawValue: d.type) ?? .brightDust
                return GroundTruthDefect(id: d.id, type: dt, bounds: d.bbox, area: d.area)
            }

            let profile = explicitProfile ?? parseProfile(m.surface) ?? .mattePlastic
            var settings = profile.defaultSettings
            applyV020SettingsFlags(parsed, to: &settings)

            let t0 = CFAbsoluteTimeGetCurrent()
            let det = try await DefectDetector.detect(
                in: dirty,
                profile: profile,
                settings: settings,
                includeProtectionMaps: true
            )
            if det.candidates.contains(where: { $0.classifierScore != nil }) {
                anyClassifierCoreML = true
            }
            let shields = det.protectionMaps.map { ProtectionShieldMasks(from: $0) }
            let confirmedCandidates = det.candidates.filter { $0.tier == .confirmed }
            let detReport = QualityEvaluator.evaluateDetection(
                predictedCandidates: confirmedCandidates,
                predictedMask: det.confirmedMask,
                groundTruthMask: gtMask,
                groundTruthObjects: gtObjects,
                shields: shields
            )

            if failuresOutPath != nil {
                for c in confirmedCandidates {
                    var gtOverlap = 0
                    var ovEdge = false
                    var ovText = false
                    var ovTex = false
                    for ly in 0..<c.localMask.height {
                        let gy = c.bounds.y + ly
                        guard gy >= 0, gy < gtMask.height else { continue }
                        for lx in 0..<c.localMask.width where c.localMask[lx, ly] {
                            let gx = c.bounds.x + lx
                            guard gx >= 0, gx < gtMask.width else { continue }
                            if gtMask[gx, gy] { gtOverlap += 1 }
                            if shields?.edgeShield?[gx, gy] == true { ovEdge = true }
                            if shields?.textShield?[gx, gy] == true { ovText = true }
                            if shields?.textureShield?[gx, gy] == true { ovTex = true }
                        }
                    }
                    let ratio = Double(gtOverlap) / Double(max(1, c.localMask.setPixelCount))
                    if !(gtOverlap > 0 && (ratio >= 0.05 || gtOverlap >= 2)) {
                        fpFailures.append(FalsePositiveFailure(
                            sampleId: m.sampleId,
                            surface: m.surface,
                            bounds: c.bounds,
                            area: c.area,
                            predictedType: c.type.rawValue,
                            semanticClass: c.semanticClass.rawValue,
                            confidence: c.confidence,
                            classifierScore: c.classifierScore,
                            overlapsEdgeShield: ovEdge,
                            overlapsTextShield: ovText,
                            overlapsTextureShield: ovTex
                        ))
                    }
                }

                for d in m.defects {
                    let clamped = d.bbox.clamped(toWidth: gtMask.width, height: gtMask.height)
                    var gtArea = 0
                    var ovConfirmed = 0
                    var ovUncertain = 0
                    for gy in clamped.y..<clamped.maxY {
                        for gx in clamped.x..<clamped.maxX where gtMask[gx, gy] {
                            gtArea += 1
                            if det.confirmedMask[gx, gy] { ovConfirmed += 1 }
                            if det.uncertainMask[gx, gy] { ovUncertain += 1 }
                        }
                    }
                    if gtArea > 0 {
                        let rec = Double(ovConfirmed) / Double(gtArea)
                        if rec < 0.15 && ovConfirmed < min(gtArea, 3) {
                            fnFailures.append(MissedDefectFailure(
                                sampleId: m.sampleId,
                                surface: m.surface,
                                defectId: d.id,
                                type: d.type,
                                bbox: d.bbox,
                                area: d.area,
                                hardCaseFlags: d.hardCaseFlags ?? [],
                                overlappedByUncertain: ovUncertain > 0
                            ))
                        }
                    }
                }
            }

            var restored = dirty
            let router = RestorationRouter()
            let restRes = try await router.restore(
                buffer: &restored,
                candidates: confirmedCandidates,
                settings: settings,
                profile: profile,
                options: RestorationOptions(
                    allowML: allowML,
                    allowMicroInpaint: allowMicroInpaint,
                    algorithmOverride: algorithm
                ),
                protectionMaps: det.protectionMaps
            )

            let restReport = try QualityEvaluator.evaluateRestoration(
                dirtyInput: dirty,
                restored: restored,
                cleanGroundTruth: clean,
                evaluationMask: gtMask,
                changedMask: restRes.changedMask
            )

            let elapsed = CFAbsoluteTimeGetCurrent() - t0
            let fp = ResourceGovernor.currentFootprintBytes()
            if fp > peakFootprint { peakFootprint = fp }

            sampleResults.append(SampleBenchmarkResult(
                sampleId: m.sampleId,
                surface: m.surface,
                profileUsed: profile.rawValue,
                elapsedSeconds: elapsed,
                detection: detReport,
                restoration: restReport
            ))
        }

        await LaMaInpainter.shared.unload()
        if allowMicroInpaint {
            await MicroInpaintInpainter.shared.unload()
        }

        if let failuresOutPath {
            let exportReport = FailureExportReport(
                datasetPath: datasetDir.path,
                sampleCount: sampleResults.count,
                falsePositives: fpFailures,
                missedDefects: fnFailures
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let outURL = URL(fileURLWithPath: failuresOutPath)
            try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try encoder.encode(exportReport).write(to: outURL, options: .atomic)
        }

        let count = max(1, sampleResults.count)
        let simpleSurfaces = Set(["mattePlastic", "glossyPlastic", "anodizedMetal"])
        let simpleSamples = sampleResults.filter { simpleSurfaces.contains($0.surface) }
        let mgSamples = sampleResults.filter { $0.surface == "mattePlastic" || $0.surface == "glossyPlastic" }
        let simpleObjPrec = simpleSamples.isEmpty ? 1.0 : simpleSamples.reduce(0.0) { $0 + $1.detection.objectPrecision } / Double(simpleSamples.count)
        let mgObjPrec = mgSamples.isEmpty ? 1.0 : mgSamples.reduce(0.0) { $0 + $1.detection.objectPrecision } / Double(mgSamples.count)

        let aggregate = AggregateBenchmarkReport(
            sampleCount: sampleResults.count,
            classifierUsedCoreML: anyClassifierCoreML,
            microInpaintEnabled: allowMicroInpaint && MicroInpaintInpainter.isModelAvailable(),
            meanPixelPrecision: sampleResults.reduce(0.0) { $0 + $1.detection.pixelPrecision } / Double(count),
            meanPixelRecall: sampleResults.reduce(0.0) { $0 + $1.detection.pixelRecall } / Double(count),
            meanPixelF1: sampleResults.reduce(0.0) { $0 + $1.detection.pixelF1 } / Double(count),
            meanPixelIoU: sampleResults.reduce(0.0) { $0 + $1.detection.pixelIoU } / Double(count),
            meanObjectPrecision: sampleResults.reduce(0.0) { $0 + $1.detection.objectPrecision } / Double(count),
            meanObjectRecall: sampleResults.reduce(0.0) { $0 + $1.detection.objectRecall } / Double(count),
            simpleSurfaceObjectPrecision: simpleObjPrec,
            matteGlossyObjectPrecision: mgObjPrec,
            totalObjectTP: sampleResults.reduce(0) { $0 + $1.detection.objectTP },
            totalObjectFP: sampleResults.reduce(0) { $0 + $1.detection.objectFP },
            totalObjectFN: sampleResults.reduce(0) { $0 + $1.detection.objectFN },
            meanDustRecall: sampleResults.reduce(0.0) { $0 + $1.detection.dustRecall } / Double(count),
            meanHairRecall: sampleResults.reduce(0.0) { $0 + $1.detection.hairRecall } / Double(count),
            totalFPOverlappingTextShield: sampleResults.reduce(0) { $0 + $1.detection.fpOverlappingTextShield },
            totalFPOverlappingEdgeShield: sampleResults.reduce(0) { $0 + $1.detection.fpOverlappingEdgeShield },
            totalFPOverlappingTextureShield: sampleResults.reduce(0) { $0 + $1.detection.fpOverlappingTextureShield },
            meanPSNR16Bit: sampleResults.reduce(0.0) { $0 + min(120.0, $1.restoration.psnr16Bit) } / Double(count),
            meanSSIMLocal: sampleResults.reduce(0.0) { $0 + $1.restoration.ssimLocal } / Double(count),
            meanDeltaE2000: sampleResults.reduce(0.0) { $0 + $1.restoration.deltaE2000Mean } / Double(count),
            p95DeltaE2000: sampleResults.map { $0.restoration.deltaE2000P95 }.max() ?? 0.0,
            meanSharpnessRatio: sampleResults.reduce(0.0) { $0 + $1.restoration.sharpnessPreservationRatio } / Double(count),
            meanBoundarySeamJumpRatio: sampleResults.reduce(0.0) { $0 + $1.restoration.boundarySeamJumpRatio } / Double(count),
            totalOutsideMaskDiffs: sampleResults.reduce(0) { $0 + $1.restoration.outsideMaskDiffCount },
            allBitDepthMatch: sampleResults.allSatisfy { $0.restoration.bitDepthMatch },
            allICCMatch: sampleResults.allSatisfy { $0.restoration.iccProfileByteMatch },
            totalElapsedSeconds: CFAbsoluteTimeGetCurrent() - startAll,
            peakFootprintMB: Double(peakFootprint) / (1024.0 * 1024.0),
            samples: sampleResults
        )

        if jsonOut {
            try printJSON(aggregate)
        } else {
            print("Benchmark (\(aggregate.sampleCount) samples, coreML=\(aggregate.classifierUsedCoreML), microInpaint=\(aggregate.microInpaintEnabled)) in \(String(format: "%.2f", aggregate.totalElapsedSeconds))s, peak \(String(format: "%.1f", aggregate.peakFootprintMB)) MB")
            print("  Detection:   ObjPrec=\(String(format: "%.3f", aggregate.meanObjectPrecision)) (simple=\(String(format: "%.3f", aggregate.simpleSurfaceObjectPrecision)), m/g=\(String(format: "%.3f", aggregate.matteGlossyObjectPrecision))), PixRec=\(String(format: "%.3f", aggregate.meanPixelRecall)), IoU=\(String(format: "%.3f", aggregate.meanPixelIoU)), DustRec=\(String(format: "%.3f", aggregate.meanDustRecall)), HairRec=\(String(format: "%.3f", aggregate.meanHairRecall))")
            print("  Shield FPs:  totalObjFP=\(aggregate.totalObjectFP), text=\(aggregate.totalFPOverlappingTextShield), edge=\(aggregate.totalFPOverlappingEdgeShield), texture=\(aggregate.totalFPOverlappingTextureShield)")
            print("  Restoration: PSNR16=\(String(format: "%.2f", aggregate.meanPSNR16Bit)) dB, SSIM=\(String(format: "%.4f", aggregate.meanSSIMLocal)), dE2000=\(String(format: "%.3f", aggregate.meanDeltaE2000)) (P95 \(String(format: "%.3f", aggregate.p95DeltaE2000))), Sharp=\(String(format: "%.3f", aggregate.meanSharpnessRatio)), SeamJump=\(String(format: "%.3f", aggregate.meanBoundarySeamJumpRatio))")
            print("  Invariance:  outsideMaskDiffs=\(aggregate.totalOutsideMaskDiffs), bitDepthMatch=\(aggregate.allBitDepthMatch), iccMatch=\(aggregate.allICCMatch)")
        }
    }

    private static func runDumpProposals(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["out", "profile", "limit", "halo-strength"])
        guard let inputPath = parsed.positionals.first, let outPath = parsed.option("out") else {
            fail("Usage: dustgone dump-proposals <dataset_or_image_dir> --out <dir> [--profile <name|auto>] [--unlabeled] [--real-dev] [--limit <n>] [--json]")
        }
        let explicitProfile = parsed.option("profile").flatMap { parseProfile($0) }
        let limit = parsed.option("limit").flatMap { Int($0) }
        let isRealDev = parsed.hasFlag("real-dev")
        let isUnlabeledFlag = parsed.hasFlag("unlabeled") || isRealDev
        let jsonOut = parsed.hasFlag("json")

        let inputURL = URL(fileURLWithPath: inputPath, isDirectory: true)
        let outDir = URL(fileURLWithPath: outPath, isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let patchesURL = outDir.appendingPathComponent("patches.f32")
        let featuresURL = outDir.appendingPathComponent("features.f32")
        let labelsURL = outDir.appendingPathComponent("labels.i32")
        FileManager.default.createFile(atPath: patchesURL.path, contents: nil)
        FileManager.default.createFile(atPath: featuresURL.path, contents: nil)
        FileManager.default.createFile(atPath: labelsURL.path, contents: nil)

        let patchHandle = try FileHandle(forWritingTo: patchesURL)
        let featHandle = try FileHandle(forWritingTo: featuresURL)
        let labelHandle = try FileHandle(forWritingTo: labelsURL)
        defer {
            try? patchHandle.close()
            try? featHandle.close()
            try? labelHandle.close()
        }

        let classOrder = DustPatchClassifier.classOrder.map { $0.rawValue }
        func classIndex(_ sem: SemanticCandidateClass) -> Int32 {
            if let idx = DustPatchClassifier.classOrder.firstIndex(of: sem) {
                return Int32(idx)
            }
            return 4
        }

        struct DumpDefect: Codable {
            let id: Int
            let type: String
            let bbox: PixelRect
            let area: Int
            let hardCaseFlags: [String]?
        }
        struct DumpManifest: Codable {
            let sampleId: String
            let surface: String
            let colorSpace: String?
            let dirtyInputPath: String
            let gtMaskPath: String
            let defects: [DumpDefect]
        }
        struct DumpIndex: Codable {
            let split: String
            let samples: [DumpManifest]
        }

        struct DumpedProposalMeta: Codable {
            let index: Int
            let sampleId: String
            let surface: String
            let colorSpace: String
            let bounds: PixelRect
            let area: Int
            let label: Int32
            let labelName: String
            let protectionGuess: String
            let isPositive: Bool
            let isAmbiguous: Bool
            let gtOverlapPixels: Int
            let gtOverlapRatio: Double
            let gtDefectId: Int?
            let gtDefectType: String?
            let hardCaseFlags: [String]
            let stage1Type: String
            let stage1Confidence: Float
            let meanEdgeShield: Float
            let meanEdgeBand16: Float
            let meanTextShield: Float
            let meanTextureShield: Float
            let meanSpecularShield: Float
        }

        struct DumpSummary: Codable {
            let inputPath: String
            let outDir: String
            let sampleCount: Int
            let proposalCount: Int
            let patchShape: [Int]
            let featuresShape: [Int]
            let featureNames: [String]
            let classOrder: [String]
            let classCounts: [String: Int]
            let elapsedSeconds: Double
            let items: [DumpedProposalMeta]
        }

        let startAll = CFAbsoluteTimeGetCurrent()
        var dumpedItems: [DumpedProposalMeta] = []
        var classCounts: [String: Int] = [:]
        var sampleCount = 0

        func writeSampleProposals(
            sampleId: String,
            surfaceLabel: String,
            colorSpaceLabel: String,
            dirty: ImageBuffer16,
            profile: MaterialProfile,
            gtMask: BitMask?,
            defects: [DumpDefect]
        ) async throws {
            var settings = profile.defaultSettings
            applyV020SettingsFlags(parsed, to: &settings)

            let proposals = try await DefectDetector.extractProposalPatches(
                in: dirty,
                profile: profile,
                settings: settings
            )
            let maps = ProtectionMaps.compute(from: dirty, rect: nil, settings: settings)
            let w = dirty.width
            let h = dirty.height

            for p in proposals {
                var sumEdge: Float = 0
                var sumEdgeBand: Float = 0
                var sumText: Float = 0
                var sumTex: Float = 0
                var sumSpec: Float = 0
                var maskPxCount = 0
                var gtOverlap = 0

                for ly in 0..<p.localMask.height {
                    let gy = p.bounds.y + ly
                    guard gy >= 0, gy < h else { continue }
                    let row = gy * w
                    for lx in 0..<p.localMask.width where p.localMask[lx, ly] {
                        let gx = p.bounds.x + lx
                        guard gx >= 0, gx < w else { continue }
                        let idx = row + gx
                        maskPxCount += 1
                        sumEdge += maps.edgeShield[idx]
                        sumEdgeBand += idx < maps.edgeBand16.count ? maps.edgeBand16[idx] : 0
                        sumText += maps.textShield[idx]
                        sumTex += maps.textureShield[idx]
                        sumSpec += maps.specularShield[idx]
                        if gtMask?[gx, gy] == true {
                            gtOverlap += 1
                        }
                    }
                }

                let denom = Float(max(1, maskPxCount))
                let meanEdge = sumEdge / denom
                let meanEdgeBand = sumEdgeBand / denom
                let meanText = sumText / denom
                let meanTex = sumTex / denom
                let meanSpec = sumSpec / denom

                let protSem: SemanticCandidateClass
                if meanText >= 0.22 || p.features[10] >= 0.22 {
                    protSem = .textLogoOrBarcode
                } else if meanSpec >= 0.30 && p.stage1Type != .darkDust {
                    protSem = .specularGlare
                } else if meanEdge >= 0.20 || meanEdgeBand >= 0.45 {
                    protSem = .structuralEdgeOrBevel
                } else {
                    protSem = .cleanSurfaceTexture
                }

                let gtOverlapRatio = Double(gtOverlap) / Double(max(1, p.area))
                var label: Int32 = -1
                var labelName = "unlabeled"
                var isPositive = false
                var isAmbiguous = false
                var matchedDefect: DumpDefect? = nil

                if let gtMask {
                    let isPosMatch = gtOverlap >= 3 || (gtOverlap >= 1 && gtOverlapRatio >= 0.15)
                    if isPosMatch {
                        isPositive = true
                        var bestScore = -1
                        for d in defects {
                            let inter = p.bounds.intersection(d.bbox)
                            guard !inter.isEmpty else { continue }
                            var dOverlap = 0
                            for gy in inter.y..<inter.maxY {
                                let ly = gy - p.bounds.y
                                guard ly >= 0, ly < p.localMask.height else { continue }
                                for gx in inter.x..<inter.maxX {
                                    let lx = gx - p.bounds.x
                                    if lx >= 0, lx < p.localMask.width, p.localMask[lx, ly], gtMask[gx, gy] {
                                        dOverlap += 1
                                    }
                                }
                            }
                            let score = dOverlap > 0 ? dOverlap * 1000 + inter.area : inter.area
                            if score > bestScore {
                                bestScore = score
                                matchedDefect = d
                            }
                        }
                        let dt = matchedDefect.flatMap { DefectType(rawValue: $0.type) } ?? p.stage1Type
                        let sem = DustPatchClassifier.semanticClass(from: dt)
                        label = classIndex(sem)
                        labelName = sem.rawValue
                    } else {
                        isPositive = false
                        isAmbiguous = gtOverlap > 0
                        label = classIndex(protSem)
                        labelName = protSem.rawValue
                    }
                }

                // Write contiguous little-endian Float32 / Int32 binary data
                p.patch8x64x64.withUnsafeBytes { raw in
                    patchHandle.write(Data(raw))
                }
                p.features.withUnsafeBytes { raw in
                    featHandle.write(Data(raw))
                }
                var lbl = label.littleEndian
                withUnsafeBytes(of: &lbl) { raw in
                    labelHandle.write(Data(raw))
                }

                classCounts[labelName, default: 0] += 1
                dumpedItems.append(DumpedProposalMeta(
                    index: dumpedItems.count,
                    sampleId: sampleId,
                    surface: surfaceLabel,
                    colorSpace: colorSpaceLabel,
                    bounds: p.bounds,
                    area: p.area,
                    label: label,
                    labelName: labelName,
                    protectionGuess: protSem.rawValue,
                    isPositive: isPositive,
                    isAmbiguous: isAmbiguous,
                    gtOverlapPixels: gtOverlap,
                    gtOverlapRatio: gtOverlapRatio,
                    gtDefectId: matchedDefect?.id,
                    gtDefectType: matchedDefect?.type,
                    hardCaseFlags: matchedDefect?.hardCaseFlags ?? [],
                    stage1Type: p.stage1Type.rawValue,
                    stage1Confidence: p.stage1Confidence,
                    meanEdgeShield: meanEdge,
                    meanEdgeBand16: meanEdgeBand,
                    meanTextShield: meanText,
                    meanTextureShield: meanTex,
                    meanSpecularShield: meanSpec
                ))
            }
        }

        let indexURL = inputURL.appendingPathComponent("dataset_manifest.json")
        let singleManifestURL = inputURL.appendingPathComponent("manifest.json")
        let fm = FileManager.default

        if !isUnlabeledFlag && (fm.fileExists(atPath: indexURL.path) || fm.fileExists(atPath: singleManifestURL.path)) {
            let decoder = JSONDecoder()
            let manifests: [DumpManifest]
            if fm.fileExists(atPath: indexURL.path) {
                let idx = try decoder.decode(DumpIndex.self, from: Data(contentsOf: indexURL))
                manifests = Array(idx.samples.prefix(limit ?? idx.samples.count))
            } else {
                let single = try decoder.decode(DumpManifest.self, from: Data(contentsOf: singleManifestURL))
                manifests = [single]
            }

            sampleCount = manifests.count
            for m in manifests {
                let sampleDir = fm.fileExists(atPath: indexURL.path)
                    ? inputURL.appendingPathComponent(m.sampleId, isDirectory: true)
                    : inputURL
                let dirtyURL = resolvePath(m.dirtyInputPath, relativeTo: sampleDir)
                let maskURL = resolvePath(m.gtMaskPath, relativeTo: sampleDir)
                let dirty = try PrecisionImageIO.load(url: dirtyURL)
                let gtMaskImg = try PrecisionImageIO.load(url: maskURL)
                var gtMask = BitMask(width: gtMaskImg.width, height: gtMaskImg.height)
                for y in 0..<gtMaskImg.height {
                    for x in 0..<gtMaskImg.width {
                        if gtMaskImg.pixels[(y * gtMaskImg.width + x) * 3] > 32767 {
                            gtMask.set(x, y, true)
                        }
                    }
                }
                let profile = explicitProfile ?? parseProfile(m.surface) ?? .mattePlastic
                try await writeSampleProposals(
                    sampleId: m.sampleId,
                    surfaceLabel: m.surface,
                    colorSpaceLabel: m.colorSpace ?? "unknown",
                    dirty: dirty,
                    profile: profile,
                    gtMask: gtMask,
                    defects: m.defects
                )
            }
        } else {
            let realDevProfiles: [String: MaterialProfile] = [
                "anodized_carabiners.jpg": .metal,
                "brushed_metal.jpg": .brushedMetal,
                "fdm_3d_print.jpg": .fdmPrint,
                "knurled_metal.jpg": .complexTexture,
                "molded_plastic.jpg": .mattePlastic,
                "cast_beveled_metal.jpg": .metal,
                "black_leather_macro.jpg": .complexTexture
            ]
            var urls = collectImageURLs(in: inputURL)
            if isRealDev {
                urls = urls.filter { realDevProfiles[$0.lastPathComponent] != nil }
            }
            if let limit {
                urls = Array(urls.prefix(limit))
            }
            sampleCount = urls.count
            for url in urls {
                let dirty = try PrecisionImageIO.load(url: url)
                let profile = explicitProfile ?? realDevProfiles[url.lastPathComponent] ?? .mattePlastic
                try await writeSampleProposals(
                    sampleId: url.deletingPathExtension().lastPathComponent,
                    surfaceLabel: profile.rawValue,
                    colorSpaceLabel: (dirty.colorSpace.name as String?) ?? "ICC",
                    dirty: dirty,
                    profile: profile,
                    gtMask: nil,
                    defects: []
                )
            }
        }

        let summary = DumpSummary(
            inputPath: inputURL.path,
            outDir: outDir.path,
            sampleCount: sampleCount,
            proposalCount: dumpedItems.count,
            patchShape: [dumpedItems.count, DustPatchClassifier.patchChannels, DustPatchClassifier.patchSize, DustPatchClassifier.patchSize],
            featuresShape: [dumpedItems.count, ProposalFeatureVector.featureCount],
            featureNames: ProposalFeatureVector.featureNames,
            classOrder: classOrder,
            classCounts: classCounts,
            elapsedSeconds: CFAbsoluteTimeGetCurrent() - startAll,
            items: dumpedItems
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let metaURL = outDir.appendingPathComponent("metadata.json")
        try encoder.encode(summary).write(to: metaURL, options: .atomic)

        if jsonOut {
            struct CompactOut: Codable {
                let outDir: String
                let sampleCount: Int
                let proposalCount: Int
                let classCounts: [String: Int]
                let elapsedSeconds: Double
                let patchesPath: String
                let featuresPath: String
                let labelsPath: String
                let metadataPath: String
            }
            try printJSON(CompactOut(
                outDir: outDir.path,
                sampleCount: sampleCount,
                proposalCount: dumpedItems.count,
                classCounts: classCounts,
                elapsedSeconds: summary.elapsedSeconds,
                patchesPath: patchesURL.path,
                featuresPath: featuresURL.path,
                labelsPath: labelsURL.path,
                metadataPath: metaURL.path
            ))
        } else {
            print("Dumped \(dumpedItems.count) proposals from \(sampleCount) samples to \(outDir.path) in \(String(format: "%.2f", summary.elapsedSeconds))s")
            print("  Class counts: \(classCounts)")
        }
    }

    private static func inspectANEAudit(modelURL: URL?) async -> ANEDiagnosticsReport? {
        guard let url = modelURL else { return nil }
        do {
            let compiledURL: URL
            if url.pathExtension == "mlpackage" || url.pathExtension == "mlmodel" {
                compiledURL = try await MLModel.compileModel(at: url)
            } else {
                compiledURL = url
            }
            return try await ANEDiagnostics.inspect(modelURL: compiledURL, computeUnits: .all)
        } catch {
            return nil
        }
    }

    private static func runBenchRestore(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["algorithms", "regimes", "real-dir", "out", "strips-dir"])
        let algoList: [RestorationAlgorithm]
        if let raw = parsed.option("algorithms") {
            let parts = raw.split(separator: ",").map { String($0) }
            let resolved = parts.compactMap { parseAlgorithm($0) }
            guard !resolved.isEmpty else {
                fail("No valid algorithms in --algorithms '\(raw)'")
            }
            algoList = resolved
        } else {
            algoList = RestorationAlgorithm.allCases.filter { $0 != .lamaCoreML }
        }
        let regimesFilter: Set<String>? = parsed.option("regimes").map {
            Set($0.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) })
        }
        let defaultReal = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("testdata/real_samples", isDirectory: true)
        let realDir = parsed.option("real-dir").map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? (FileManager.default.fileExists(atPath: defaultReal.path) ? defaultReal : nil)
        let outURL = parsed.option("out").map { URL(fileURLWithPath: $0) }
        let stripsDir = parsed.option("strips-dir").map { URL(fileURLWithPath: $0, isDirectory: true) }

        let report = try await RestorationBenchmarker.run(
            algorithms: algoList,
            regimesFilter: regimesFilter,
            realSamplesDir: realDir,
            outURL: outURL,
            stripsDir: stripsDir
        )
        try printJSON(report)
    }

    private static func runDoctor(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: [])
        let snap = ResourceGovernor.shared.snapshot()
        let metalDev = MTLCreateSystemDefaultDevice()
        let lamaURL = LaMaInpainter.resolveModelURL()
        let clsURL = DustPatchClassifier.resolveModelURL()
        let dustSegURL = DustSegANEDetector.resolveModelURL()
        let sam2Dir = SAM2ZoneSegmenter.resolveModelDirectory()
        let microURL = MicroInpaintInpainter.resolveModelURL()

        let clsAudit = await inspectANEAudit(modelURL: clsURL)
        let dustSegAudit = await inspectANEAudit(modelURL: dustSegURL)
        let microAudit = await inspectANEAudit(modelURL: microURL)
        let sam2Audit = SAM2ZoneSegmenter.isAvailable() ? (try? await SAM2ZoneSegmenter.diagnoseANE()) : nil
        let visionAvailable = ((try? VNGenerateForegroundInstanceMaskRequest().supportedComputeStageDevices.isEmpty) == false)

        let report = CLIDoctorReport(
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            activeProcessorCount: snap.activeProcessorCount,
            physicalMemoryGB: Double(snap.physicalMemoryBytes) / (1024.0 * 1024.0 * 1024.0),
            physFootprintMB: snap.physFootprintMB,
            thermalState: snap.thermalStateLabel,
            recommendedBatchConcurrency: snap.recommendedConcurrency,
            metalAvailable: metalDev != nil,
            metalDeviceName: metalDev?.name,
            visionSubjectAvailable: visionAvailable,
            lamaCoreMLAvailable: lamaURL != nil,
            lamaModelPath: lamaURL?.path,
            lamaCandidatePaths: LaMaInpainter.candidateModelURLs().map { $0.path },
            classifierCoreMLAvailable: clsURL != nil,
            classifierModelPath: clsURL?.path,
            classifierCandidatePaths: DustPatchClassifier.candidateModelURLs().map { $0.path },
            classifierANEAudit: clsAudit,
            dustSegANEAvailable: dustSegURL != nil,
            dustSegModelPath: dustSegURL?.path,
            dustSegCandidatePaths: DustSegANEDetector.candidateModelURLs().map { $0.path },
            dustSegANEAudit: dustSegAudit,
            sam2Available: sam2Dir != nil,
            sam2DirectoryPath: sam2Dir?.path,
            sam2CandidateDirectories: SAM2ZoneSegmenter.candidateModelDirectories().map { $0.path },
            sam2ANEAudit: sam2Audit,
            microInpaintCoreMLAvailable: microURL != nil,
            microInpaintModelPath: microURL?.path,
            microInpaintANEAudit: microAudit
        )

        if parsed.hasFlag("json") {
            try printJSON(report)
        } else {
            print("DustGone Doctor (MLComputePlan Live Telemetry)")
            print("  macOS:             \(report.osVersion)")
            print("  CPU / RAM:         \(report.activeProcessorCount) cores, \(String(format: "%.1f", report.physicalMemoryGB)) GB RAM")
            print("  Footprint:         \(String(format: "%.1f", report.physFootprintMB)) MB (thermal: \(report.thermalState), recommended batch concurrency: \(report.recommendedBatchConcurrency))")
            print("  Metal GPU:         \(report.metalAvailable ? (report.metalDeviceName ?? "available") : "unavailable")")
            print("  Vision ANE:        \(report.visionSubjectAvailable ? "available (VNGenerateForegroundInstanceMaskRequest)" : "unavailable")")
            if let segPath = report.dustSegModelPath {
                let auditStr = dustSegAudit.map { " [MLComputePlan \($0.summaryDescription)]" } ?? ""
                print("  DustSegANE:        \(segPath)\(auditStr)")
            } else {
                print("  DustSegANE:        not found (fallback to classicalPhysics)")
            }
            if let clsPath = report.classifierModelPath {
                let auditStr = clsAudit.map { " [MLComputePlan \($0.summaryDescription)]" } ?? ""
                print("  DustClassifierANE: \(clsPath)\(auditStr)")
            } else {
                print("  DustClassifierANE: not found (pure-Swift fallback)")
            }
            if let samPath = report.sam2DirectoryPath {
                if let sam2Audit {
                    let summary = sam2Audit.keys.sorted().compactMap { key in
                        sam2Audit[key].map { "\(key)=\(String(format: "%.1f%%", $0.aneFraction * 100))(\($0.anePreferredOps)/\($0.totalOps))" }
                    }.joined(separator: ", ")
                    print("  SAM2_1Tiny:        \(samPath) [\(summary)]")
                } else {
                    print("  SAM2_1Tiny:        \(samPath)")
                }
            } else {
                print("  SAM2_1Tiny:        not installed (optional)")
            }
            if let microPath = report.microInpaintModelPath {
                let auditStr = microAudit.map { " [MLComputePlan \($0.summaryDescription)]" } ?? ""
                print("  MicroInpaint:      \(microPath)\(auditStr) (optional, unbundled)")
            } else {
                print("  MicroInpaint:      not installed (optional, unbundled)")
            }
            print("  LaMa CoreML:       \(report.lamaCoreMLAvailable ? (report.lamaModelPath ?? "available") : "not installed (optional)")")
        }
    }

    // MARK: - Helpers

    private static func resolvePath(_ raw: String, relativeTo dir: URL) -> URL {
        if raw.hasPrefix("/") {
            return URL(fileURLWithPath: raw)
        }
        let direct = dir.appendingPathComponent(raw)
        if FileManager.default.fileExists(atPath: direct.path) {
            return direct
        }
        return dir.appendingPathComponent(URL(fileURLWithPath: raw).lastPathComponent)
    }

    private static func saveBinaryMaskPNG(_ mask: BitMask, to url: URL) throws {
        let w = mask.width
        let h = mask.height
        let bytes = mask.toUInt8Mask(foregroundValue: 255)
        let data = Data(bytes)
        guard let provider = CGDataProvider(data: data as CFData),
              let graySpace = CGColorSpace(name: CGColorSpace.genericGrayGamma2_2),
              let cgImage = CGImage(
                  width: w,
                  height: h,
                  bitsPerComponent: 8,
                  bitsPerPixel: 8,
                  bytesPerRow: w,
                  space: graySpace,
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                  provider: provider,
                  decode: nil,
                  shouldInterpolate: false,
                  intent: .defaultIntent
              ) else {
            throw PrecisionImageIOError.failedToCreateCGImage
        }

        let dir = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw PrecisionImageIOError.failedToCreateDestination(url)
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        guard CGImageDestinationFinalize(dest) else {
            throw PrecisionImageIOError.failedToFinalizeDestination(url)
        }
    }

    private static func printJSON<T: Encodable>(_ value: T) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(value)
        print(String(data: data, encoding: .utf8) ?? "{}")
    }

    private static func fail(_ message: String) -> Never {
        fputs("Error: \(message)\n", stderr)
        exit(1)
    }

    private static func printUsage() {
        print("""
        DustGone CLI — 16-bit Precision Dust, Lint & Hair Removal

        USAGE:
          dustgone <subcommand> [options]

        SUBCOMMANDS:
          analyze <input>            Detect defects and report candidate metadata
          mask <input>               Export detected binary defect mask PNG
          clean <input>              Detect and non-destructively restore an image
          batch <dir-or-files...>    Batch process images with adaptive concurrency
          profiles                   List material profiles and tuned defaults
          benchmark <dataset_dir>    Evaluate detection & restoration on paired dataset
          dump-proposals <dir>       Export Stage 1 [8,64,64] + 16-feature binary dataset
          bench-restore [opts]       Benchmark restoration accuracy & neighbor preservation
          doctor                     Inspect system, Metal, memory, and CoreML status
          mcp                        Run stdio JSON-RPC 2.0 MCP server

        COMMON OPTIONS:
          --profile <name>           autoMaterial, mattePlastic, glossyPlastic, metal, brushedMetal, fdmPrint, fdmDark, fdmLight, glassDisplay, complexTexture, custom
          --mode <mode>              automatic, semiAutomatic, manual
          --backend <name>           hybrid, classicalPhysics, denseANE (alias: --detector)
          --algorithm <alg>          adaptive, harmonic, directional, frequencySelective, telea, navierStokes, patchTexture, lamaCoreML
          --defocus-dust <0..1>      Out-of-focus bokeh dust sensitivity (0.0-1.0)
          --no-hair-tip-tracking     Disable geodesic hair-tip tracking
          --auto-subject             Isolate primary subject via Vision ANE (default)
          --no-auto-subject          Disable automatic subject isolation
          --auto-zones               Classify FDM/Plastic/Glass & Display Digits zones (default)
          --no-auto-zones            Disable automatic material zone splitting
          --light-dust / --no-light-dust   Toggle bright dust detection
          --dark-dust / --no-dark-dust     Toggle dark dust detection
          --text-protection <0..1>   Text & digit protection strength (default varies by profile)
          --mask-out <path>          Write binary defect mask PNG to <path>
          --allow-ml                 Enable optional CoreML LaMaFP32 when installed
          --allow-micro-inpaint      Enable optional CoreML MicroInpaintFP32 for macro-texture regions
          --no-ane-cascade           Disable Stage 2 ANE cascade (v0.1.0-style Stage 1 detection)
          --halo-strength <0..1>     HaloRefiner optical+USM halo strength (default 0.75)
          --halo-refinement          Enable HaloRefiner optical+USM halo capture (default)
          --no-halo-refinement       Disable HaloRefiner (v0.1.0-style raw mask)
          --no-linear-light          Disable scene-linear light restoration (v0.1.0-style encoded RGB)
          -o, --out <path>           Output file/directory path (clean / mask / dump-proposals)
          --out-dir <dir>            Output directory (batch)
          --subfolder <name>         Export into subfolder next to each source file (batch/clean)
          --mirror-tree <baseDir>    Mirror input subfolder hierarchy relative to <baseDir> into --out-dir
          --naming-template <tmpl>   Filename template with {name}, {profile}, {counter}
          --collision <policy>       Collision handling: suffix, skip, overwrite
          --srgb                     Convert output color profile to sRGB
          --bit-depth <8|16>         Target output bit depth (when supported by format)
          --format <fmt>             tiff-lzw, tiff-uncompressed, tiff-packbits, png, jpeg
          --dry-run                  Simulate without writing output files
          --json                     Emit machine-readable JSON output
        """)
    }
}
