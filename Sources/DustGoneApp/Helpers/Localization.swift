import Foundation

/// Localization helper supporting `DustGone.app/Contents/Resources`, SwiftPM `Bundle.module`
/// (when available), source tree fallback in `swift run`, and runtime language overrides
/// for deterministic EN/RU screenshot rendering.
@MainActor
public final class LocalizationManager {
    public static let shared = LocalizationManager()

    /// Optional explicit language override (`"en"` or `"ru"`). When `nil`, uses system/app locale.
    public var languageOverride: String? {
        didSet {
            reloadDictionaries()
        }
    }

    private var enTable: [String: String] = [:]
    private var ruTable: [String: String] = [:]

    private init() {
        reloadDictionaries()
    }

    public var effectiveLanguage: String {
        if let override = languageOverride, !override.isEmpty {
            return override.lowercased().hasPrefix("ru") ? "ru" : "en"
        }
        let preferred = Bundle.main.preferredLocalizations.first ?? Locale.preferredLanguages.first ?? "en"
        return preferred.lowercased().hasPrefix("ru") ? "ru" : "en"
    }

    public func reloadDictionaries() {
        enTable = Self.loadStringsTable(language: "en")
        ruTable = Self.loadStringsTable(language: "ru")
    }

    public func string(_ key: String) -> String {
        let lang = effectiveLanguage
        if lang == "ru", let val = ruTable[key] {
            return val
        }
        if let val = enTable[key] {
            return val
        }
        let bundleVal = Bundle.main.localizedString(forKey: key, value: nil, table: nil)
        if bundleVal != key {
            return bundleVal
        }
        return key
    }

    public func format(_ key: String, _ args: CVarArg...) -> String {
        let template = string(key)
        return String(format: template, locale: Locale(identifier: effectiveLanguage), arguments: args)
    }

    private static func loadStringsTable(language: String) -> [String: String] {
        var candidateURLs: [URL] = []

        // 1. Inside .app bundle (Contents/Resources/<lang>.lproj/Localizable.strings)
        if let url = Bundle.main.url(
            forResource: "Localizable",
            withExtension: "strings",
            subdirectory: nil,
            localization: language
        ) {
            candidateURLs.append(url)
        }
        if let resURL = Bundle.main.resourceURL {
            candidateURLs.append(
                resURL
                    .appendingPathComponent("\(language).lproj", isDirectory: true)
                    .appendingPathComponent("Localizable.strings")
            )
        }

        // 2. Any loaded bundle (including DustGone_DustGoneApp.bundle)
        for bundle in Bundle.allBundles {
            if let url = bundle.url(
                forResource: "Localizable",
                withExtension: "strings",
                subdirectory: nil,
                localization: language
            ) {
                candidateURLs.append(url)
            }
            if let resURL = bundle.resourceURL {
                candidateURLs.append(
                    resURL
                        .appendingPathComponent("\(language).lproj", isDirectory: true)
                        .appendingPathComponent("Localizable.strings")
                )
            }
        }

        // 3. SwiftPM bundle next to executable (for `swift run` or CLI/App binary)
        if let exeURL = Bundle.main.executableURL {
            let exeDir = exeURL.deletingLastPathComponent()
            let pmBundle = exeDir.appendingPathComponent("DustGone_DustGoneApp.bundle", isDirectory: true)
            candidateURLs.append(
                pmBundle
                    .appendingPathComponent("Contents/Resources/\(language).lproj/Localizable.strings")
            )
            candidateURLs.append(
                pmBundle
                    .appendingPathComponent("\(language).lproj/Localizable.strings")
            )
        }

        // 4. Development source tree fallback (`swift run` from repo root)
        let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
        candidateURLs.append(
            cwd.appendingPathComponent("Sources/DustGoneApp/Resources/\(language).lproj/Localizable.strings")
        )

        // 5. Compile-time source file relative fallback
        let thisFile = URL(fileURLWithPath: #filePath)
        let appRoot = thisFile.deletingLastPathComponent().deletingLastPathComponent()
        candidateURLs.append(
            appRoot.appendingPathComponent("Resources/\(language).lproj/Localizable.strings")
        )

        let fm = FileManager.default
        for url in candidateURLs where fm.fileExists(atPath: url.path) {
            if let dict = NSDictionary(contentsOf: url) as? [String: String] {
                return dict
            }
        }
        return [:]
    }
}

@MainActor
@inline(__always)
func L(_ key: String) -> String {
    LocalizationManager.shared.string(key)
}

@MainActor
@inline(__always)
func LF(_ key: String, _ args: CVarArg...) -> String {
    let template = LocalizationManager.shared.string(key)
    return String(format: template, locale: Locale(identifier: LocalizationManager.shared.effectiveLanguage), arguments: args)
}
