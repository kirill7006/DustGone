import Foundation

// MARK: - Studio Export Recipe Types

public enum ExportDestinationMode: Codable, Equatable, Sendable {
    case subfolderNextToOriginal(String)
    case customFolder(URL)
    case mirrorSubfolderTree(baseRoot: URL, outputRoot: URL)

    public var displayName: String {
        switch self {
        case .subfolderNextToOriginal(let sub):
            return "Subfolder: \(sub)"
        case .customFolder(let url):
            return "Folder: \(url.lastPathComponent)"
        case .mirrorSubfolderTree(_, let outputRoot):
            return "Mirror Tree -> \(outputRoot.lastPathComponent)"
        }
    }
}

public enum ExportCollisionPolicy: String, Codable, CaseIterable, Sendable {
    case appendNumericSuffix
    case skipExisting
    case overwritePreviousExport

    public var displayName: String {
        switch self {
        case .appendNumericSuffix: return "Append Numeric Suffix"
        case .skipExisting: return "Skip Existing"
        case .overwritePreviousExport: return "Overwrite Previous Export"
        }
    }
}

public enum ExportPostAction: String, Codable, CaseIterable, Sendable {
    case none
    case revealInFinder

    public var displayName: String {
        switch self {
        case .none: return "None"
        case .revealInFinder: return "Reveal in Finder"
        }
    }
}

public enum ExportRecipeError: Error, LocalizedError, Sendable {
    case wouldOverwriteSource(inputURL: URL, outputURL: URL)
    case invalidDestination(String)

    public var errorDescription: String? {
        switch self {
        case .wouldOverwriteSource(let inputURL, let outputURL):
            return "Refusing to export '\(outputURL.path)' because it resolves to the source image '\(inputURL.path)'."
        case .invalidDestination(let reason):
            return "Invalid export destination: \(reason)"
        }
    }
}

public struct ExportResolution: Equatable, Sendable {
    public let outputURL: URL
    public let shouldSkip: Bool

    public init(outputURL: URL, shouldSkip: Bool) {
        self.outputURL = outputURL
        self.shouldSkip = shouldSkip
    }
}

/// Non-destructive studio export recipe supporting presets, custom destinations,
/// `{name}` / `{profile}` / `{counter}` naming templates, collision policies,
/// and strict source-overwrite refusal.
public struct ExportRecipe: Identifiable, Codable, Equatable, Sendable {
    public let id: UUID
    public var name: String
    public var format: ImageFormat
    public var bitDepth: Int?
    public var jpegQuality: Float
    public var convertToSRGB: Bool
    public var destinationMode: ExportDestinationMode
    public var namingTemplate: String
    public var collisionPolicy: ExportCollisionPolicy
    public var postExportAction: ExportPostAction
    public var isBuiltIn: Bool

    public init(
        id: UUID = UUID(),
        name: String,
        format: ImageFormat = .tiffLZW,
        bitDepth: Int? = 16,
        jpegQuality: Float = 0.92,
        convertToSRGB: Bool = false,
        destinationMode: ExportDestinationMode = .subfolderNextToOriginal("Cleaned"),
        namingTemplate: String = "{name}",
        collisionPolicy: ExportCollisionPolicy = .appendNumericSuffix,
        postExportAction: ExportPostAction = .none,
        isBuiltIn: Bool = false
    ) {
        self.id = id
        self.name = name
        self.format = format
        self.bitDepth = bitDepth
        self.jpegQuality = min(max(jpegQuality, 0.1), 1.0)
        self.convertToSRGB = convertToSRGB
        self.destinationMode = destinationMode
        self.namingTemplate = namingTemplate
        self.collisionPolicy = collisionPolicy
        self.postExportAction = postExportAction
        self.isBuiltIn = isBuiltIn
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try c.decodeIfPresent(UUID.self, forKey: .id) ?? UUID()
        self.name = try c.decode(String.self, forKey: .name)
        self.format = try c.decode(ImageFormat.self, forKey: .format)
        self.bitDepth = try c.decodeIfPresent(Int.self, forKey: .bitDepth)
        self.jpegQuality = min(max(try c.decodeIfPresent(Float.self, forKey: .jpegQuality) ?? 0.92, 0.1), 1.0)
        self.convertToSRGB = try c.decodeIfPresent(Bool.self, forKey: .convertToSRGB) ?? false
        self.destinationMode = try c.decode(ExportDestinationMode.self, forKey: .destinationMode)
        self.namingTemplate = try c.decodeIfPresent(String.self, forKey: .namingTemplate) ?? "{name}"
        self.collisionPolicy = try c.decodeIfPresent(ExportCollisionPolicy.self, forKey: .collisionPolicy) ?? .appendNumericSuffix
        self.postExportAction = try c.decodeIfPresent(ExportPostAction.self, forKey: .postExportAction) ?? .none
        self.isBuiltIn = try c.decodeIfPresent(Bool.self, forKey: .isBuiltIn) ?? false
    }

    /// Effective `ImageFormat` synced with `jpegQuality` when exporting JPEG.
    public var effectiveFormat: ImageFormat {
        switch format {
        case .jpeg:
            return .jpeg(quality: min(max(jpegQuality, 0.1), 1.0))
        default:
            return format
        }
    }

    /// Effective bit depth (8 or 16) honoring `format.supports16Bit`.
    public var effectiveBitDepth: Int? {
        if !effectiveFormat.supports16Bit {
            return 8
        }
        if let bitDepth {
            return bitDepth == 8 ? 8 : 16
        }
        return nil
    }

    // MARK: - Built-In Studio Presets

    public static let tiff16LZW = ExportRecipe(
        id: UUID(uuidString: "A1000001-0000-4000-8000-000000000001")!,
        name: "16-bit TIFF LZW",
        format: .tiffLZW,
        bitDepth: 16,
        jpegQuality: 0.92,
        convertToSRGB: false,
        destinationMode: .subfolderNextToOriginal("Cleaned"),
        namingTemplate: "{name}",
        collisionPolicy: .appendNumericSuffix,
        postExportAction: .none,
        isBuiltIn: true
    )

    public static let tiff16Uncompressed = ExportRecipe(
        id: UUID(uuidString: "A1000001-0000-4000-8000-000000000002")!,
        name: "16-bit TIFF Uncompressed",
        format: .tiffUncompressed,
        bitDepth: 16,
        jpegQuality: 0.92,
        convertToSRGB: false,
        destinationMode: .subfolderNextToOriginal("Cleaned"),
        namingTemplate: "{name}",
        collisionPolicy: .appendNumericSuffix,
        postExportAction: .none,
        isBuiltIn: true
    )

    public static let png16 = ExportRecipe(
        id: UUID(uuidString: "A1000001-0000-4000-8000-000000000003")!,
        name: "16-bit PNG",
        format: .png,
        bitDepth: 16,
        jpegQuality: 0.92,
        convertToSRGB: false,
        destinationMode: .subfolderNextToOriginal("Cleaned"),
        namingTemplate: "{name}_clean",
        collisionPolicy: .appendNumericSuffix,
        postExportAction: .none,
        isBuiltIn: true
    )

    public static let webJpeg92SRGB = ExportRecipe(
        id: UUID(uuidString: "A1000001-0000-4000-8000-000000000004")!,
        name: "Web JPEG 92% sRGB",
        format: .jpeg(quality: 0.92),
        bitDepth: 8,
        jpegQuality: 0.92,
        convertToSRGB: true,
        destinationMode: .subfolderNextToOriginal("Web_JPEG"),
        namingTemplate: "{name}_web",
        collisionPolicy: .appendNumericSuffix,
        postExportAction: .none,
        isBuiltIn: true
    )

    public static let builtInPresets: [ExportRecipe] = [
        .tiff16LZW,
        .tiff16Uncompressed,
        .png16,
        .webJpeg92SRGB
    ]

    // MARK: - Naming Template & Path Resolution

    /// Renders the output filename (including extension) for preview or export without touching disk.
    public func renderedFileName(
        for inputURL: URL,
        profile: MaterialProfile = .autoMaterial,
        counter: Int = 1
    ) -> String {
        let stem = renderedStem(for: inputURL, profile: profile, counter: counter)
        return "\(stem).\(effectiveFormat.fileExtension)"
    }

    /// Preview string shown in Export Recipe editors (relative folder + filename).
    public func previewOutputPath(
        sampleFileName: String = "IMG_0001.tiff",
        profile: MaterialProfile = .autoMaterial,
        counter: Int = 1
    ) -> String {
        let sampleInput = URL(fileURLWithPath: "/SampleRoot/\(sampleFileName)")
        let fileName = renderedFileName(for: sampleInput, profile: profile, counter: counter)
        switch destinationMode {
        case .subfolderNextToOriginal(let sub):
            let cleanSub = sanitizeSubfolderComponent(sub)
            return "\(cleanSub)/\(fileName)"
        case .customFolder(let folder):
            return folder.appendingPathComponent(fileName).path
        case .mirrorSubfolderTree(_, let outputRoot):
            return outputRoot.appendingPathComponent(fileName).path
        }
    }

    /// Resolves destination folder + filename for `inputURL`, enforcing `collisionPolicy`
    /// and ALWAYS throwing `ExportRecipeError.wouldOverwriteSource` if the resolved output
    /// points to the same file as `inputURL`.
    public func resolveOutputURL(
        for inputURL: URL,
        profile: MaterialProfile = .autoMaterial,
        counter: Int = 1,
        reservedPaths: Set<String> = [],
        fileExists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }
    ) throws -> ExportResolution {
        let directory = try resolveDestinationDirectory(for: inputURL)
        let baseStem = renderedStem(for: inputURL, profile: profile, counter: counter)
        let ext = effectiveFormat.fileExtension

        let primaryURL = directory.appendingPathComponent("\(baseStem).\(ext)", isDirectory: false)
        try ensureNotSource(inputURL: inputURL, outputURL: primaryURL)

        let primaryCanonical = canonicalPath(primaryURL)
        let exists = fileExists(primaryURL) || reservedPaths.contains(primaryCanonical)

        switch collisionPolicy {
        case .overwritePreviousExport:
            return ExportResolution(outputURL: primaryURL, shouldSkip: false)

        case .skipExisting:
            return ExportResolution(outputURL: primaryURL, shouldSkip: exists)

        case .appendNumericSuffix:
            if !exists {
                return ExportResolution(outputURL: primaryURL, shouldSkip: false)
            }
            for suffixIndex in 1...10_000 {
                let candidate = directory.appendingPathComponent("\(baseStem)_\(suffixIndex).\(ext)", isDirectory: false)
                try ensureNotSource(inputURL: inputURL, outputURL: candidate)
                let candCanonical = canonicalPath(candidate)
                if !fileExists(candidate) && !reservedPaths.contains(candCanonical) {
                    return ExportResolution(outputURL: candidate, shouldSkip: false)
                }
            }
            throw ExportRecipeError.invalidDestination("Exceeded numeric suffix limit for \(primaryURL.lastPathComponent)")
        }
    }

    public func resolveDestinationDirectory(for inputURL: URL) throws -> URL {
        let inputDir = inputURL.deletingLastPathComponent()
        switch destinationMode {
        case .subfolderNextToOriginal(let rawSub):
            let sub = sanitizeSubfolderComponent(rawSub)
            return inputDir.appendingPathComponent(sub, isDirectory: true)

        case .customFolder(let folder):
            guard !folder.path.isEmpty else {
                throw ExportRecipeError.invalidDestination("Custom output folder is empty.")
            }
            return folder

        case .mirrorSubfolderTree(let baseRoot, let outputRoot):
            guard !outputRoot.path.isEmpty else {
                throw ExportRecipeError.invalidDestination("Mirror output root folder is empty.")
            }
            let baseParts = baseRoot.resolvingSymlinksInPath().standardizedFileURL.pathComponents
            let dirParts = inputDir.resolvingSymlinksInPath().standardizedFileURL.pathComponents
            if dirParts.count >= baseParts.count && Array(dirParts.prefix(baseParts.count)) == baseParts {
                var target = outputRoot
                for part in dirParts.dropFirst(baseParts.count) where part != "/" && part != "." && part != ".." {
                    target = target.appendingPathComponent(part, isDirectory: true)
                }
                return target
            }
            return outputRoot
        }
    }

    // MARK: - Helpers

    private func renderedStem(for inputURL: URL, profile: MaterialProfile, counter: Int) -> String {
        let baseName = inputURL.deletingPathExtension().lastPathComponent
        let profileSlug = sanitizeToken(profile.rawValue)
        let counterString = String(format: "%03d", max(1, counter))

        var rendered = namingTemplate.trimmingCharacters(in: .whitespacesAndNewlines)
        if rendered.isEmpty {
            rendered = "{name}"
        }
        rendered = rendered
            .replacingOccurrences(of: "{name}", with: baseName)
            .replacingOccurrences(of: "{profile}", with: profileSlug)
            .replacingOccurrences(of: "{counter}", with: counterString)

        let sanitized = sanitizeToken(rendered)
        return sanitized.isEmpty ? "\(baseName)_clean" : sanitized
    }

    private func sanitizeSubfolderComponent(_ raw: String) -> String {
        let trimmed = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
            .replacingOccurrences(of: "\0", with: "")
        if trimmed.isEmpty || trimmed == "." || trimmed == ".." {
            return "Cleaned"
        }
        return trimmed
    }

    private func sanitizeToken(_ raw: String) -> String {
        raw
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: ":", with: "_")
            .replacingOccurrences(of: "\0", with: "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func canonicalPath(_ url: URL) -> String {
        url.resolvingSymlinksInPath().standardizedFileURL.path
    }

    private func ensureNotSource(inputURL: URL, outputURL: URL) throws {
        let inCanon = inputURL.resolvingSymlinksInPath().standardizedFileURL
        let outCanon = outputURL.resolvingSymlinksInPath().standardizedFileURL
        if inCanon == outCanon {
            throw ExportRecipeError.wouldOverwriteSource(inputURL: inputURL, outputURL: outputURL)
        }
        if FileManager.default.fileExists(atPath: inCanon.path),
           FileManager.default.fileExists(atPath: outCanon.path),
           let inID = try? inCanon.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier as? NSObject,
           let outID = try? outCanon.resourceValues(forKeys: [.fileResourceIdentifierKey]).fileResourceIdentifier as? NSObject,
           inID == outID {
            throw ExportRecipeError.wouldOverwriteSource(inputURL: inputURL, outputURL: outputURL)
        }
    }
}
