import Compression
import CryptoKit
import Darwin
import Foundation

/// Captures source file metadata used to detect external modifications (e.g. Capture One re-exports).
public struct SourceFileFingerprint: Codable, Equatable, Sendable {
    public let standardizedPath: String
    public let fileSize: UInt64
    public let modificationTimestamp: TimeInterval

    public init(standardizedPath: String, fileSize: UInt64, modificationTimestamp: TimeInterval) {
        self.standardizedPath = standardizedPath
        self.fileSize = fileSize
        self.modificationTimestamp = modificationTimestamp
    }

    public static func capture(for url: URL) -> SourceFileFingerprint? {
        let std = url.standardizedFileURL
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: std.path) else {
            return nil
        }
        let size = (attrs[.size] as? NSNumber)?.uint64Value ?? 0
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return SourceFileFingerprint(
            standardizedPath: std.path,
            fileSize: size,
            modificationTimestamp: mtime
        )
    }
}

public enum SparseDeltaError: Error, LocalizedError, Sendable {
    case corruptHeader
    case dimensionMismatch(expectedW: Int, expectedH: Int, gotW: Int, gotH: Int)
    case decompressionFailed

    public var errorDescription: String? {
        switch self {
        case .corruptHeader:
            return "Prepared sparse 16-bit delta header is corrupt."
        case let .dimensionMismatch(ew, eh, gw, gh):
            return "Prepared sparse delta dimension mismatch: expected \(ew)x\(eh), got \(gw)x\(gh)."
        case .decompressionFailed:
            return "Failed to decompress prepared sparse 16-bit pixel delta."
        }
    }
}

/// Lossless LZFSE-compressed binary delta containing only modified 16-bit `(R, G, B)` pixels inside `changedMask`.
public enum SparseDelta16: Sendable {
    private static let magic: UInt32 = 0x4447_3136 // "DG16"
    private static let headerBytes = 24
    private static let flagLZFSE: UInt32 = 1

    public static func capture(workingBuffer: ImageBuffer16, changedMask: BitMask) -> Data {
        let width = workingBuffer.width
        let height = workingBuffer.height
        let changedCount = changedMask.setPixelCount
        let wordCount = changedMask.words.count

        let packed = workingBuffer.extractSparseRGB16(mask: changedMask)
        let maskByteCount = wordCount * MemoryLayout<UInt64>.size
        let pixelByteCount = packed.count * MemoryLayout<UInt16>.size
        let rawPayloadSize = maskByteCount + pixelByteCount

        var rawPayload = Data(count: rawPayloadSize)
        if rawPayloadSize > 0 {
            rawPayload.withUnsafeMutableBytes { dstRaw in
                guard let dstBase = dstRaw.baseAddress else { return }
                if maskByteCount > 0 {
                    changedMask.words.withUnsafeBytes { wBytes in
                        if let wBase = wBytes.baseAddress {
                            dstBase.copyMemory(from: wBase, byteCount: maskByteCount)
                        }
                    }
                }
                if pixelByteCount > 0 {
                    packed.withUnsafeBytes { pBytes in
                        if let pBase = pBytes.baseAddress {
                            dstBase.advanced(by: maskByteCount).copyMemory(from: pBase, byteCount: pixelByteCount)
                        }
                    }
                }
            }
        }

        var flags: UInt32 = 0
        var storedPayload = rawPayload
        if rawPayloadSize >= 64 {
            let dstCap = rawPayloadSize + 4096
            var compressed = Data(count: dstCap)
            let compBytes = rawPayload.withUnsafeBytes { srcRaw -> Int in
                compressed.withUnsafeMutableBytes { dstRaw -> Int in
                    guard let s = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let d = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                        return 0
                    }
                    return compression_encode_buffer(d, dstCap, s, rawPayloadSize, nil, COMPRESSION_LZFSE)
                }
            }
            if compBytes > 0 && compBytes < rawPayloadSize {
                compressed.count = compBytes
                storedPayload = compressed
                flags = flagLZFSE
            }
        }

        var out = Data(capacity: headerBytes + storedPayload.count)
        appendUInt32(&out, magic)
        appendUInt32(&out, flags)
        appendInt32(&out, Int32(width))
        appendInt32(&out, Int32(height))
        appendInt32(&out, Int32(changedCount))
        appendInt32(&out, Int32(wordCount))
        out.append(storedPayload)
        return out
    }

    @discardableResult
    public static func apply(data: Data, onto buffer: inout ImageBuffer16) throws -> BitMask {
        guard data.count >= headerBytes else {
            throw SparseDeltaError.corruptHeader
        }
        let magicVal = readUInt32(data, offset: 0)
        guard magicVal == magic else {
            throw SparseDeltaError.corruptHeader
        }
        let flags = readUInt32(data, offset: 4)
        let w = Int(readInt32(data, offset: 8))
        let h = Int(readInt32(data, offset: 12))
        let changedCount = Int(readInt32(data, offset: 16))
        let wordCount = Int(readInt32(data, offset: 20))

        guard w == buffer.width, h == buffer.height else {
            throw SparseDeltaError.dimensionMismatch(expectedW: buffer.width, expectedH: buffer.height, gotW: w, gotH: h)
        }
        let expectedWords = (w * h + 63) >> 6
        guard changedCount >= 0, wordCount == expectedWords else {
            throw SparseDeltaError.corruptHeader
        }

        let maskByteCount = wordCount * MemoryLayout<UInt64>.size
        let pixelByteCount = changedCount * 3 * MemoryLayout<UInt16>.size
        let expectedPayloadSize = maskByteCount + pixelByteCount
        let compressedSlice = data.subdata(in: headerBytes..<data.count)

        let rawPayload: Data
        if (flags & flagLZFSE) != 0 {
            guard expectedPayloadSize > 0 else {
                throw SparseDeltaError.corruptHeader
            }
            var decoded = Data(count: expectedPayloadSize)
            let decBytes = compressedSlice.withUnsafeBytes { srcRaw -> Int in
                decoded.withUnsafeMutableBytes { dstRaw -> Int in
                    guard let s = srcRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                          let d = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                        return 0
                    }
                    return compression_decode_buffer(d, expectedPayloadSize, s, compressedSlice.count, nil, COMPRESSION_LZFSE)
                }
            }
            guard decBytes == expectedPayloadSize else {
                throw SparseDeltaError.decompressionFailed
            }
            rawPayload = decoded
        } else {
            guard compressedSlice.count == expectedPayloadSize else {
                throw SparseDeltaError.corruptHeader
            }
            rawPayload = compressedSlice
        }

        var mask = BitMask(width: w, height: h)
        if expectedPayloadSize == 0 {
            return mask
        }

        var words = [UInt64](repeating: 0, count: wordCount)
        var packed = [UInt16](repeating: 0, count: changedCount * 3)
        rawPayload.withUnsafeBytes { srcRaw in
            guard let sBase = srcRaw.baseAddress else { return }
            if maskByteCount > 0 {
                words.withUnsafeMutableBytes { dstW in
                    if let dW = dstW.baseAddress {
                        dW.copyMemory(from: sBase, byteCount: maskByteCount)
                    }
                }
            }
            if pixelByteCount > 0 {
                packed.withUnsafeMutableBytes { dstP in
                    if let dP = dstP.baseAddress {
                        dP.copyMemory(from: sBase.advanced(by: maskByteCount), byteCount: pixelByteCount)
                    }
                }
            }
        }

        // Reconstruct BitMask via direct word-matched coordinates without touching unset pixels.
        let totalPixels = w * h
        for wordIdx in 0..<wordCount {
            var word = words[wordIdx]
            if word == 0 { continue }
            let basePixel = wordIdx << 6
            while word != 0 {
                let bit = word.trailingZeroBitCount
                let p = basePixel + bit
                if p >= totalPixels { break }
                mask.set(p % w, p / w, true)
                word &= (word &- 1)
            }
        }
        guard mask.setPixelCount == changedCount else {
            throw SparseDeltaError.corruptHeader
        }
        buffer.applySparseRGB16(packed, mask: mask)
        return mask
    }

    private static func appendUInt32(_ data: inout Data, _ v: UInt32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendInt32(_ data: inout Data, _ v: Int32) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func readUInt32(_ data: Data, offset: Int) -> UInt32 {
        var v: UInt32 = 0
        _ = withUnsafeMutableBytes(of: &v) { dst in
            data.copyBytes(to: dst, from: offset..<(offset + 4))
        }
        return UInt32(littleEndian: v)
    }

    private static func readInt32(_ data: Data, offset: Int) -> Int32 {
        var v: Int32 = 0
        _ = withUnsafeMutableBytes(of: &v) { dst in
            data.copyBytes(to: dst, from: offset..<(offset + 4))
        }
        return Int32(littleEndian: v)
    }
}

/// Codable detection artifact payload stored alongside sparse pixel deltas.
public struct PreparedDetectionPayload: Codable, Sendable {
    public let width: Int
    public let height: Int
    public let candidates: [DefectCandidate]
    public let elapsedSeconds: Double

    public init(width: Int, height: Int, candidates: [DefectCandidate], elapsedSeconds: Double) {
        self.width = width
        self.height = height
        self.candidates = candidates
        self.elapsedSeconds = elapsedSeconds
    }

    public func toDetectionResult() -> DetectionResult {
        var confirmed = BitMask(width: width, height: height)
        var uncertain = BitMask(width: width, height: height)
        for cand in candidates {
            if cand.tier == .confirmed {
                confirmed.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
            } else {
                uncertain.union(cand.localMask, offsetX: cand.bounds.x, offsetY: cand.bounds.y)
            }
        }
        return DetectionResult(
            width: width,
            height: height,
            candidates: candidates,
            confirmedMask: confirmed,
            uncertainMask: uncertain
        )
    }
}

public enum PreparedCacheKey: Sendable {
    private static let algorithmCacheVersion = 130

    private struct DetectionHashInput: Codable {
        let version: Int
        let source: SourceFileFingerprint
        let profile: MaterialProfile
        let mode: ProcessingMode
        let settings: RetouchSettings
        let zones: [RetouchZone]
        let sampleDustSensitivityBoost: Float
    }

    private struct ResultHashInput: Codable {
        let detectionFingerprint: String
        let candidateOverrides: [CandidateSpatialOverride]
        let manualActions: [EditHistoryRecord]
        let maskExpansion: Int
        let restorationIntensity: Float
        let allowML: Bool
        let includeUncertain: Bool
    }

    public static func detectionFingerprint(
        source: SourceFileFingerprint,
        profile: MaterialProfile,
        mode: ProcessingMode,
        settings: RetouchSettings,
        zones: [RetouchZone],
        sampleDustSensitivityBoost: Float
    ) -> String {
        let input = DetectionHashInput(
            version: algorithmCacheVersion,
            source: source,
            profile: profile,
            mode: mode,
            settings: settings,
            zones: zones,
            sampleDustSensitivityBoost: sampleDustSensitivityBoost
        )
        return sha256Hex(of: input)
    }

    public static func resultFingerprint(
        detectionFingerprint: String,
        candidateOverrides: [CandidateSpatialOverride],
        manualActions: [EditHistoryRecord],
        maskExpansion: Int,
        restorationIntensity: Float,
        allowML: Bool,
        includeUncertain: Bool = false
    ) -> String {
        let input = ResultHashInput(
            detectionFingerprint: detectionFingerprint,
            candidateOverrides: candidateOverrides,
            manualActions: manualActions,
            maskExpansion: maskExpansion,
            restorationIntensity: restorationIntensity,
            allowML: allowML,
            includeUncertain: includeUncertain
        )
        return sha256Hex(of: input)
    }

    private static func sha256Hex<T: Encodable>(of value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(value) else {
            return UUID().uuidString
        }
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }
}

public struct LoadedPreparedEntry: Sendable {
    public let sourceFingerprint: SourceFileFingerprint
    public let detectionFingerprint: String
    public let resultFingerprint: String
    public let editState: ImageEditState
    public let detection: DetectionResult
    public let deltaData: Data
    public let appliedDefectCount: Int
    public let changedPixelCount: Int
}

/// Ephemeral session-scoped sparse 16-bit delta and detection cache stored on disk under an
/// LRU byte budget and deleted automatically on session shutdown (`clearAllSync()` / `deinit`).
public final class SessionPreparedCache: @unchecked Sendable {
    private struct StoredMeta: Codable {
        let keyHash: String
        let sourceFingerprint: SourceFileFingerprint
        let detectionFingerprint: String
        let resultFingerprint: String
        let editState: ImageEditState
        let appliedDefectCount: Int
        let changedPixelCount: Int
        let detectionFileName: String
        let deltaFileName: String
        let totalBytes: Int64
        var lastAccessEpoch: TimeInterval
    }

    public let cacheDirectory: URL
    public let maxBytes: Int64
    private let ownsDirectory: Bool
    private let lock = NSLock()
    private var entriesByPath: [String: StoredMeta] = [:]
    private var totalCachedBytes: Int64 = 0

    public init(maxBytes: Int64 = 1_500_000_000, rootDirectory: URL? = nil) {
        self.maxBytes = max(16_000_000, maxBytes)
        if let rootDirectory {
            self.cacheDirectory = rootDirectory
            self.ownsDirectory = false
        } else {
            let pid = ProcessInfo.processInfo.processIdentifier
            self.cacheDirectory = FileManager.default.temporaryDirectory
                .appendingPathComponent("DustGoneSessionCache-\(pid)-\(UUID().uuidString)", isDirectory: true)
            self.ownsDirectory = true
            Self.cleanupStaleProcessDirectories()
        }
    }

    deinit {
        if ownsDirectory {
            clearAllSync()
        }
    }

    public var currentBytes: Int64 {
        lock.withLock { totalCachedBytes }
    }

    public var entryCount: Int {
        lock.withLock { entriesByPath.count }
    }

    public func store(
        url: URL,
        editState: ImageEditState,
        detection: DetectionResult,
        deltaData: Data,
        appliedDefectCount: Int,
        changedPixelCount: Int,
        includeUncertain: Bool = false
    ) {
        guard let sourceFP = SourceFileFingerprint.capture(for: url) else { return }
        let detFP = PreparedCacheKey.detectionFingerprint(
            source: sourceFP,
            profile: editState.profile,
            mode: editState.mode,
            settings: editState.settings,
            zones: editState.zones,
            sampleDustSensitivityBoost: editState.sampleDustSensitivityBoost
        )
        let resFP = PreparedCacheKey.resultFingerprint(
            detectionFingerprint: detFP,
            candidateOverrides: editState.candidateOverrides,
            manualActions: editState.manualActions,
            maskExpansion: editState.maskExpansion,
            restorationIntensity: editState.restorationIntensity,
            allowML: editState.allowML,
            includeUncertain: includeUncertain
        )

        let payload = PreparedDetectionPayload(
            width: detection.width,
            height: detection.height,
            candidates: detection.candidates,
            elapsedSeconds: (detection.diagnostics?.stageTimingsMs["total"] ?? 0.0) / 1000.0
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let detData = try? encoder.encode(payload) else { return }

        let keyHash = Self.pathHash(sourceFP.standardizedPath)
        let detFileName = "\(keyHash).detect.json"
        let deltaFileName = "\(keyHash).delta.dg16"
        let totalSize = Int64(detData.count + deltaData.count)

        lock.lock()
        defer { lock.unlock() }

        let fm = FileManager.default
        try? fm.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)

        if let prev = entriesByPath[sourceFP.standardizedPath] {
            totalCachedBytes = max(0, totalCachedBytes - prev.totalBytes)
        }

        let detURL = cacheDirectory.appendingPathComponent(detFileName, isDirectory: false)
        let deltaURL = cacheDirectory.appendingPathComponent(deltaFileName, isDirectory: false)
        do {
            try detData.write(to: detURL, options: .atomic)
            try deltaData.write(to: deltaURL, options: .atomic)
        } catch {
            try? fm.removeItem(at: detURL)
            try? fm.removeItem(at: deltaURL)
            return
        }

        let meta = StoredMeta(
            keyHash: keyHash,
            sourceFingerprint: sourceFP,
            detectionFingerprint: detFP,
            resultFingerprint: resFP,
            editState: editState,
            appliedDefectCount: appliedDefectCount,
            changedPixelCount: changedPixelCount,
            detectionFileName: detFileName,
            deltaFileName: deltaFileName,
            totalBytes: totalSize,
            lastAccessEpoch: Date().timeIntervalSince1970
        )
        entriesByPath[sourceFP.standardizedPath] = meta
        totalCachedBytes += totalSize
        evictIfNeededLocked(excludingPath: sourceFP.standardizedPath)
    }

    public func hasValidEntry(for url: URL) -> Bool {
        guard let currentFP = SourceFileFingerprint.capture(for: url) else { return false }
        return lock.withLock {
            guard let meta = entriesByPath[currentFP.standardizedPath] else { return false }
            guard meta.sourceFingerprint == currentFP else { return false }
            let deltaURL = cacheDirectory.appendingPathComponent(meta.deltaFileName, isDirectory: false)
            let detURL = cacheDirectory.appendingPathComponent(meta.detectionFileName, isDirectory: false)
            let fm = FileManager.default
            return fm.fileExists(atPath: deltaURL.path) && fm.fileExists(atPath: detURL.path)
        }
    }

    public func loadEntry(for url: URL, expectedResultFingerprint: String) -> LoadedPreparedEntry? {
        guard let currentFP = SourceFileFingerprint.capture(for: url) else { return nil }
        let meta: StoredMeta? = lock.withLock {
            guard var m = entriesByPath[currentFP.standardizedPath] else { return nil }
            guard m.sourceFingerprint == currentFP, m.resultFingerprint == expectedResultFingerprint else {
                return nil
            }
            m.lastAccessEpoch = Date().timeIntervalSince1970
            entriesByPath[currentFP.standardizedPath] = m
            return m
        }
        guard let meta else { return nil }
        return readEntryFromDisk(meta: meta)
    }

    public func loadLatestEntry(for url: URL) -> LoadedPreparedEntry? {
        guard let currentFP = SourceFileFingerprint.capture(for: url) else { return nil }
        let meta: StoredMeta? = lock.withLock {
            guard var m = entriesByPath[currentFP.standardizedPath] else { return nil }
            guard m.sourceFingerprint == currentFP else { return nil }
            m.lastAccessEpoch = Date().timeIntervalSince1970
            entriesByPath[currentFP.standardizedPath] = m
            return m
        }
        guard let meta else { return nil }
        return readEntryFromDisk(meta: meta)
    }

    public func invalidate(for url: URL) {
        let stdPath = url.standardizedFileURL.path
        lock.withLock {
            removeEntryLocked(path: stdPath)
        }
    }

    public func clearAllSync() {
        lock.lock()
        let dir = cacheDirectory
        entriesByPath.removeAll()
        totalCachedBytes = 0
        lock.unlock()
        try? FileManager.default.removeItem(at: dir)
    }

    private func readEntryFromDisk(meta: StoredMeta) -> LoadedPreparedEntry? {
        let detURL = cacheDirectory.appendingPathComponent(meta.detectionFileName, isDirectory: false)
        let deltaURL = cacheDirectory.appendingPathComponent(meta.deltaFileName, isDirectory: false)
        guard let detData = try? Data(contentsOf: detURL),
              let deltaData = try? Data(contentsOf: deltaURL),
              let payload = try? JSONDecoder().decode(PreparedDetectionPayload.self, from: detData) else {
            lock.withLock { removeEntryLocked(path: meta.sourceFingerprint.standardizedPath) }
            return nil
        }
        return LoadedPreparedEntry(
            sourceFingerprint: meta.sourceFingerprint,
            detectionFingerprint: meta.detectionFingerprint,
            resultFingerprint: meta.resultFingerprint,
            editState: meta.editState,
            detection: payload.toDetectionResult(),
            deltaData: deltaData,
            appliedDefectCount: meta.appliedDefectCount,
            changedPixelCount: meta.changedPixelCount
        )
    }

    private func removeEntryLocked(path: String) {
        guard let existing = entriesByPath.removeValue(forKey: path) else { return }
        totalCachedBytes = max(0, totalCachedBytes - existing.totalBytes)
        let fm = FileManager.default
        try? fm.removeItem(at: cacheDirectory.appendingPathComponent(existing.detectionFileName, isDirectory: false))
        try? fm.removeItem(at: cacheDirectory.appendingPathComponent(existing.deltaFileName, isDirectory: false))
    }

    private func evictIfNeededLocked(excludingPath: String) {
        guard totalCachedBytes > maxBytes else { return }
        let sorted = entriesByPath
            .filter { $0.key != excludingPath }
            .sorted { $0.value.lastAccessEpoch < $1.value.lastAccessEpoch }
        for (path, _) in sorted {
            if totalCachedBytes <= maxBytes { break }
            removeEntryLocked(path: path)
        }
    }

    private static func pathHash(_ path: String) -> String {
        let digest = SHA256.hash(data: Data(path.utf8))
        return digest.prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    private static func cleanupStaleProcessDirectories() {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory
        guard let contents = try? fm.contentsOfDirectory(at: tempDir, includingPropertiesForKeys: nil) else {
            return
        }
        let prefix = "DustGoneSessionCache-"
        for item in contents where item.lastPathComponent.hasPrefix(prefix) {
            let suffix = item.lastPathComponent.dropFirst(prefix.count)
            if let dash = suffix.firstIndex(of: "-"), let pid = Int32(suffix[..<dash]) {
                if kill(pid, 0) != 0 && errno == ESRCH {
                    try? fm.removeItem(at: item)
                }
            }
        }
    }
}
