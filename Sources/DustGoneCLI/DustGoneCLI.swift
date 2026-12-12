import CoreGraphics
import DustGoneCore
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

// MARK: - Shared CLI / MCP Summary DTOs

struct CLICandidateSummary: Codable, Sendable {
    let id: UUID
    let type: String
    let tier: String
    let confidence: Float
    let area: Int
    let bounds: PixelRect
    let aspectRatio: Float
    let recommendedAlgorithm: String

    init(from c: DefectCandidate) {
        self.id = c.id
        self.type = c.type.rawValue
        self.tier = c.tier.rawValue
        self.confidence = c.confidence
        self.area = c.area
        self.bounds = c.bounds
        self.aspectRatio = c.aspectRatio
        self.recommendedAlgorithm = c.recommendedAlgorithm.rawValue
    }
}

struct CLIAnalyzeSummary: Codable, Sendable {
    let inputPath: String
    let width: Int
    let height: Int
    let sourceBitDepth: Int
    let profile: String
    let mode: String
    let candidateCount: Int
    let confirmedCount: Int
    let uncertainCount: Int
    let brightDustCount: Int
    let darkDustCount: Int
    let hairOrLintCount: Int
    let smudgeCount: Int
    let totalDetectedPixels: Int
    let candidates: [CLICandidateSummary]
}

struct CLICleanSummary: Codable, Sendable {
    let inputPath: String
    let outputPath: String?
    let dryRun: Bool
    let width: Int
    let height: Int
    let sourceBitDepth: Int
    let profile: String
    let mode: String
    let detectedCount: Int
    let appliedCount: Int
    let changedPixelCount: Int
    let usedLaMa: Bool
    let elapsedSeconds: Double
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
    let lamaCoreMLAvailable: Bool
    let lamaModelPath: String?
    let lamaCandidatePaths: [String]
}

// MARK: - Shared Parsers & Helpers

func parseProfile(_ raw: String?) -> MaterialProfile? {
    guard let raw = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
    let norm = raw.lowercased().replacingOccurrences(of: "-", with: "").replacingOccurrences(of: "_", with: "")
    switch norm {
    case "matteplastic", "matte": return .mattePlastic
    case "glossyplastic", "glossy": return .glossyPlastic
    case "metal", "anodizedmetal", "anodized": return .metal
    case "brushedmetal", "brushed": return .brushedMetal
    case "fdmprint", "fdm", "3dprint": return .fdmPrint
    case "complextexture", "complex", "texture": return .complexTexture
    case "custom": return .custom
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
            case "doctor":
                try runDoctor(args: rest)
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
            } else if arg == "-h" {
                parsed.flags.insert("help")
            } else {
                parsed.positionals.append(arg)
            }
            i += 1
        }
        return parsed
    }

    // MARK: - Subcommands

    private static func runAnalyze(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone analyze <input> [--profile <name>] [--mode <mode>] [--json]")
        }
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let jsonOut = parsed.hasFlag("json")

        let url = URL(fileURLWithPath: inputPath)
        let session = try await RetouchSession.load(url: url, profile: profile, mode: mode)
        let result = try await session.detect(includeProtectionMaps: false)
        let bitDepth = await session.originalBuffer.sourceBitDepth

        let summary = CLIAnalyzeSummary(
            inputPath: url.path,
            width: result.width,
            height: result.height,
            sourceBitDepth: bitDepth,
            profile: profile.rawValue,
            mode: mode.rawValue,
            candidateCount: result.candidates.count,
            confirmedCount: result.candidates.filter { $0.tier == .confirmed }.count,
            uncertainCount: result.candidates.filter { $0.tier == .uncertain }.count,
            brightDustCount: result.candidates.filter { $0.type == .brightDust }.count,
            darkDustCount: result.candidates.filter { $0.type == .darkDust }.count,
            hairOrLintCount: result.candidates.filter { $0.type == .hairOrLint }.count,
            smudgeCount: result.candidates.filter { $0.type == .smudge }.count,
            totalDetectedPixels: result.allDetectedMask.setPixelCount,
            candidates: result.candidates.map { CLICandidateSummary(from: $0) }
        )

        if jsonOut {
            try printJSON(summary)
        } else {
            print("Analyze: \(url.lastPathComponent) (\(summary.width)x\(summary.height), \(summary.sourceBitDepth)-bit, profile=\(profile.rawValue))")
            print("  Candidates: \(summary.candidateCount) (confirmed=\(summary.confirmedCount), uncertain=\(summary.uncertainCount))")
            print("  Breakdown:  brightDust=\(summary.brightDustCount), darkDust=\(summary.darkDustCount), hairOrLint=\(summary.hairOrLintCount), smudge=\(summary.smudgeCount)")
            print("  Mask area:  \(summary.totalDetectedPixels) px")
        }
    }

    private static func runMask(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "out", "expansion"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone mask <input> [--out <mask.png>] [--profile <name>] [--include-uncertain] [--expansion <px>] [--json]")
        }
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let includeUncertain = parsed.hasFlag("include-uncertain")
        let expansion = Int(parsed.option("expansion") ?? "1") ?? 1
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")

        let inputURL = URL(fileURLWithPath: inputPath)
        let outURL: URL
        if let out = parsed.option("out") {
            outURL = URL(fileURLWithPath: out)
        } else {
            let stem = inputURL.deletingPathExtension().lastPathComponent
            outURL = inputURL.deletingLastPathComponent().appendingPathComponent("\(stem)_mask.png")
        }

        let session = try await RetouchSession.load(url: inputURL, profile: profile, mode: mode)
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
                let candidateCount: Int
                let maskPixelCount: Int
            }
            try printJSON(MaskReport(
                inputPath: inputURL.path,
                outputPath: dryRun ? nil : outURL.path,
                dryRun: dryRun,
                width: mask.width,
                height: mask.height,
                candidateCount: detection.candidates.count,
                maskPixelCount: mask.setPixelCount
            ))
        } else {
            print("Mask: \(mask.setPixelCount) px from \(detection.candidates.count) candidates -> \(dryRun ? "(dry-run)" : outURL.path)")
        }
    }

    private static func runClean(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "algorithm", "out", "format", "intensity", "bit-depth"])
        guard let inputPath = parsed.positionals.first else {
            fail("Usage: dustgone clean <input> [--out <output>] [--profile <name>] [--mode <mode>] [--algorithm <alg>] [--allow-ml] [--format <fmt>] [--dry-run] [--json]")
        }
        let inputURL = URL(fileURLWithPath: inputPath)
        let profile = parseProfile(parsed.option("profile")) ?? .mattePlastic
        let mode = parseMode(parsed.option("mode")) ?? .automatic
        let algorithm = parseAlgorithm(parsed.option("algorithm"))
        let allowML = parsed.hasFlag("allow-ml")
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")
        let includeUncertain = parsed.hasFlag("include-uncertain")
        let intensity = Float(parsed.option("intensity") ?? "1.0") ?? 1.0
        let bitDepth = parsed.option("bit-depth").flatMap { Int($0) }
        let requestedFormat = parseImageFormat(parsed.option("format"))
        let outURL = parsed.option("out").map { URL(fileURLWithPath: $0) }
            ?? defaultNonDestructiveOutputURL(for: inputURL, format: requestedFormat)
        let exportFormat = requestedFormat ?? inferImageFormat(for: outURL)

        let session = try await RetouchSession.load(url: inputURL, profile: profile, mode: mode)
        let detection = try await session.detect(includeProtectionMaps: false)
        if includeUncertain {
            await session.approveAllUncertain()
        }
        let options = RestorationOptions(
            allowML: allowML,
            algorithmOverride: algorithm,
            restorationIntensity: intensity
        )
        let restoration = try await session.restore(options: options)
        if !dryRun {
            try await session.export(to: outURL, format: exportFormat, bitDepth: bitDepth)
        }
        if restoration.usedLaMa {
            await LaMaInpainter.shared.unload()
        }

        let buf = await session.workingBuffer
        let summary = CLICleanSummary(
            inputPath: inputURL.path,
            outputPath: dryRun ? nil : outURL.path,
            dryRun: dryRun,
            width: buf.width,
            height: buf.height,
            sourceBitDepth: buf.sourceBitDepth,
            profile: profile.rawValue,
            mode: mode.rawValue,
            detectedCount: detection.candidates.count,
            appliedCount: restoration.appliedDefectCount,
            changedPixelCount: restoration.changedMask.setPixelCount,
            usedLaMa: restoration.usedLaMa,
            elapsedSeconds: restoration.elapsedSeconds
        )

        if jsonOut {
            try printJSON(summary)
        } else {
            print("Cleaned \(inputURL.lastPathComponent): \(summary.appliedCount)/\(summary.detectedCount) defects (\(summary.changedPixelCount) px) in \(String(format: "%.2f", summary.elapsedSeconds))s\(summary.usedLaMa ? " [LaMa]" : "")")
            print("  Output: \(dryRun ? "(dry-run)" : outURL.path)")
        }
    }

    private static func runBatch(args: [String]) async throws {
        let parsed = try parse(args, valueOptions: ["profile", "mode", "algorithm", "out-dir", "format", "concurrency"])
        guard !parsed.positionals.isEmpty else {
            fail("Usage: dustgone batch <dir-or-files...> [--out-dir <dir>] [--profile <name>] [--mode <mode>] [--algorithm <alg>] [--allow-ml] [--concurrency <n>] [--dry-run] [--json]")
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
        let dryRun = parsed.hasFlag("dry-run")
        let jsonOut = parsed.hasFlag("json")
        let concurrency = parsed.option("concurrency").flatMap { Int($0) }
        let format = parseImageFormat(parsed.option("format")) ?? .tiffLZW

        let outDir: URL
        if let explicitOutDir = parsed.option("out-dir") {
            outDir = URL(fileURLWithPath: explicitOutDir, isDirectory: true)
        } else if let firstDir {
            outDir = firstDir.appendingPathComponent("cleaned", isDirectory: true)
        } else {
            outDir = inputURLs[0].deletingLastPathComponent().appendingPathComponent("cleaned", isDirectory: true)
        }

        if dryRun {
            var items: [BatchItemResult] = []
            for url in inputURLs {
                let start = CFAbsoluteTimeGetCurrent()
                let session = try await RetouchSession.load(url: url, profile: profile, mode: mode)
                let det = try await session.detect(includeProtectionMaps: false)
                let stem = url.deletingPathExtension().lastPathComponent
                let outFile = outDir.appendingPathComponent("\(stem)_cleaned.\(format.fileExtension)")
                items.append(BatchItemResult(
                    id: UUID(),
                    inputPath: url.path,
                    outputPath: outFile.path,
                    status: .completed,
                    detectedCount: det.candidates.count,
                    appliedCount: 0,
                    usedLaMa: false,
                    elapsedSeconds: CFAbsoluteTimeGetCurrent() - start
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

        let specs = inputURLs.map { url in
            let stem = url.deletingPathExtension().lastPathComponent
            let outFile = outDir.appendingPathComponent("\(stem)_cleaned.\(format.fileExtension)")
            return BatchItemSpec(inputURL: url, outputURL: outFile, format: format)
        }

        let manager = BatchQueueManager()
        let summary = await manager.processBatch(
            items: specs,
            profile: profile,
            mode: mode,
            restorationOptions: RestorationOptions(allowML: allowML, algorithmOverride: algorithm),
            requestedMaxConcurrency: concurrency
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
        let parsed = try parse(args, valueOptions: ["profile", "algorithm", "limit"])
        guard let datasetPath = parsed.positionals.first else {
            fail("Usage: dustgone benchmark <dataset_dir> [--profile <name|auto>] [--algorithm <alg>] [--allow-ml] [--limit <n>] [--json]")
        }
        let explicitProfile = parsed.option("profile").flatMap { parseProfile($0) }
        let algorithm = parseAlgorithm(parsed.option("algorithm"))
        let allowML = parsed.hasFlag("allow-ml")
        let limit = parsed.option("limit").flatMap { Int($0) }
        let jsonOut = parsed.hasFlag("json")

        let datasetDir = URL(fileURLWithPath: datasetPath, isDirectory: true)
        let indexURL = datasetDir.appendingPathComponent("dataset_manifest.json")

        struct BenchDefect: Codable {
            let id: Int
            let type: String
            let bbox: PixelRect
            let area: Int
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
            let meanPixelPrecision: Double
            let meanPixelRecall: Double
            let meanPixelF1: Double
            let meanPixelIoU: Double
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
            let totalOutsideMaskDiffs: Int
            let allBitDepthMatch: Bool
            let allICCMatch: Bool
            let totalElapsedSeconds: Double
            let peakFootprintMB: Double
            let samples: [SampleBenchmarkResult]
        }

        let startAll = CFAbsoluteTimeGetCurrent()
        var sampleResults: [SampleBenchmarkResult] = []
        var peakFootprint = ResourceGovernor.currentFootprintBytes()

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
            let t0 = CFAbsoluteTimeGetCurrent()
            let det = try await DefectDetector.detect(
                in: dirty,
                profile: profile,
                settings: profile.defaultSettings,
                includeProtectionMaps: true
            )
            let shields = det.protectionMaps.map { ProtectionShieldMasks(from: $0) }
            let confirmedCandidates = det.candidates.filter { $0.tier == .confirmed }
            let detReport = QualityEvaluator.evaluateDetection(
                predictedCandidates: confirmedCandidates,
                predictedMask: det.confirmedMask,
                groundTruthMask: gtMask,
                groundTruthObjects: gtObjects,
                shields: shields
            )

            var restored = dirty
            let router = RestorationRouter()
            let restRes = try await router.restore(
                buffer: &restored,
                candidates: confirmedCandidates,
                settings: profile.defaultSettings,
                profile: profile,
                options: RestorationOptions(allowML: allowML, algorithmOverride: algorithm)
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

        let count = max(1, sampleResults.count)
        let aggregate = AggregateBenchmarkReport(
            sampleCount: sampleResults.count,
            meanPixelPrecision: sampleResults.reduce(0.0) { $0 + $1.detection.pixelPrecision } / Double(count),
            meanPixelRecall: sampleResults.reduce(0.0) { $0 + $1.detection.pixelRecall } / Double(count),
            meanPixelF1: sampleResults.reduce(0.0) { $0 + $1.detection.pixelF1 } / Double(count),
            meanPixelIoU: sampleResults.reduce(0.0) { $0 + $1.detection.pixelIoU } / Double(count),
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
            print("Benchmark (\(aggregate.sampleCount) samples) in \(String(format: "%.2f", aggregate.totalElapsedSeconds))s, peak \(String(format: "%.1f", aggregate.peakFootprintMB)) MB")
            print("  Detection:   F1=\(String(format: "%.3f", aggregate.meanPixelF1)), IoU=\(String(format: "%.3f", aggregate.meanPixelIoU)), DustRec=\(String(format: "%.3f", aggregate.meanDustRecall)), HairRec=\(String(format: "%.3f", aggregate.meanHairRecall))")
            print("  Shield FPs:  text=\(aggregate.totalFPOverlappingTextShield), edge=\(aggregate.totalFPOverlappingEdgeShield), texture=\(aggregate.totalFPOverlappingTextureShield)")
            print("  Restoration: PSNR16=\(String(format: "%.2f", aggregate.meanPSNR16Bit)) dB, SSIM=\(String(format: "%.4f", aggregate.meanSSIMLocal)), dE2000=\(String(format: "%.3f", aggregate.meanDeltaE2000)) (P95 \(String(format: "%.3f", aggregate.p95DeltaE2000)))")
            print("  Invariance:  outsideMaskDiffs=\(aggregate.totalOutsideMaskDiffs), bitDepthMatch=\(aggregate.allBitDepthMatch), iccMatch=\(aggregate.allICCMatch)")
        }
    }

    private static func runDoctor(args: [String]) throws {
        let parsed = try parse(args, valueOptions: [])
        let snap = ResourceGovernor.shared.snapshot()
        let metalDev = MTLCreateSystemDefaultDevice()
        let lamaURL = LaMaInpainter.resolveModelURL()
        let report = CLIDoctorReport(
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            activeProcessorCount: snap.activeProcessorCount,
            physicalMemoryGB: Double(snap.physicalMemoryBytes) / (1024.0 * 1024.0 * 1024.0),
            physFootprintMB: snap.physFootprintMB,
            thermalState: snap.thermalStateLabel,
            recommendedBatchConcurrency: snap.recommendedConcurrency,
            metalAvailable: metalDev != nil,
            metalDeviceName: metalDev?.name,
            lamaCoreMLAvailable: lamaURL != nil,
            lamaModelPath: lamaURL?.path,
            lamaCandidatePaths: LaMaInpainter.candidateModelURLs().map { $0.path }
        )

        if parsed.hasFlag("json") {
            try printJSON(report)
        } else {
            print("DustGone Doctor")
            print("  macOS:       \(report.osVersion)")
            print("  CPU / RAM:   \(report.activeProcessorCount) cores, \(String(format: "%.1f", report.physicalMemoryGB)) GB RAM")
            print("  Footprint:   \(String(format: "%.1f", report.physFootprintMB)) MB (thermal: \(report.thermalState), recommended batch concurrency: \(report.recommendedBatchConcurrency))")
            print("  Metal GPU:   \(report.metalAvailable ? (report.metalDeviceName ?? "available") : "unavailable")")
            print("  LaMa CoreML: \(report.lamaCoreMLAvailable ? (report.lamaModelPath ?? "available") : "not installed (optional)")")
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
          doctor                     Inspect system, Metal, memory, and LaMa CoreML status
          mcp                        Run stdio JSON-RPC 2.0 MCP server

        COMMON OPTIONS:
          --profile <name>           mattePlastic, glossyPlastic, metal, brushedMetal, fdmPrint, complexTexture, custom
          --mode <mode>              automatic, semiAutomatic, manual
          --algorithm <alg>          adaptive, harmonic, directional, telea, navierStokes, patchTexture, lamaCoreML
          --allow-ml                 Enable optional CoreML LaMaFP32 when installed
          --out <path>               Output file path (clean / mask)
          --out-dir <dir>            Output directory (batch)
          --format <fmt>             tiff-lzw, tiff-uncompressed, tiff-packbits, png, jpeg
          --dry-run                  Simulate without writing output files
          --json                     Emit machine-readable JSON output
        """)
    }
}
