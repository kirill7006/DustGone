import CoreGraphics
@testable import DustGoneCore
import Foundation
import XCTest

final class V130BatchCacheAndPerfTests: XCTestCase {

    private var tempDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("DustGoneV130Tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let tempDir, FileManager.default.fileExists(atPath: tempDir.path) {
            try? FileManager.default.removeItem(at: tempDir)
        }
        try super.tearDownWithError()
    }

    private func makeSyntheticBuffer16(width: Int, height: Int, seedOffset: Float = 0) -> ImageBuffer16 {
        var u16 = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                var r: Float = 0.50 + 0.08 * Float(x) / Float(max(1, width)) + seedOffset
                var g: Float = 0.49 + 0.07 * Float(y) / Float(max(1, height)) + seedOffset
                var b: Float = 0.47 + 0.06 * Float(x + y) / Float(max(1, width + height)) + seedOffset

                if y > (height * 2) / 3 {
                    let ridge = 0.040 * sinf(2.0 * Float.pi * Float(y) / 8.0)
                    r += ridge; g += ridge; b += ridge
                }

                // Bright dust speck
                let d1x = Float(x - width / 4)
                let d1y = Float(y - height / 4)
                if d1x * d1x + d1y * d1y <= 9.0 {
                    r += 0.34; g += 0.34; b += 0.33
                }

                // Dark dust speck
                let d2x = Float(x - (width * 3) / 4)
                let d2y = Float(y - height / 3)
                if d2x * d2x + d2y * d2y <= 8.0 {
                    r -= 0.28; g -= 0.28; b -= 0.28
                }

                // Curved hair across upper-center
                let x0 = width / 5
                let x1 = (width * 4) / 5
                if x >= x0 && x <= x1 {
                    let fx = Float(x - width / 2)
                    let yCurve = Float(height) * 0.45 + 0.0022 * fx * fx
                    let dy = abs(Float(y) - yCurve)
                    if dy <= 1.25 {
                        let att = 0.27 * expf(-0.45 * dy * dy)
                        r -= att; g -= att; b -= att
                    }
                }

                let idx = (y * width + x) * 3
                u16[idx] = UInt16((min(max(r, 0), 1) * 65535.0).rounded())
                u16[idx + 1] = UInt16((min(max(g, 0), 1) * 65535.0).rounded())
                u16[idx + 2] = UInt16((min(max(b, 0), 1) * 65535.0).rounded())
            }
        }
        return ImageBuffer16(
            width: width,
            height: height,
            sourceBitDepth: 16,
            pixels: u16,
            colorSpace: ColorSpaceManager.sRGB
        )
    }

    func testSparseDelta16RoundTripIsBitExactAndZeroOutsideDiffs() throws {
        let w = 256
        let h = 256
        let orig = makeSyntheticBuffer16(width: w, height: h)
        var modified = orig
        var mask = BitMask(width: w, height: h)

        var packedManual: [UInt16] = []
        var manualCoords: [(Int, Int)] = []
        for y in 40..<70 {
            for x in 50..<85 where ((x - 67) * (x - 67) + (y - 55) * (y - 55)) <= 120 {
                mask.set(x, y, true)
                manualCoords.append((x, y))
                packedManual.append(UInt16((x * 313 + y * 17) & 0xFFFF))
                packedManual.append(UInt16((x * 197 + y * 73) & 0xFFFF))
                packedManual.append(UInt16((x * 89 + y * 401) & 0xFFFF))
            }
        }
        modified.applySparseRGB16(packedManual, mask: mask)

        let deltaData = SparseDelta16.capture(workingBuffer: modified, changedMask: mask)
        // LZFSE compressed delta should be dramatically smaller than raw 16-bit frame (~384 KB)
        XCTAssertLessThan(deltaData.count, w * h * 6 / 4)

        var target = orig
        let appliedMask = try SparseDelta16.apply(data: deltaData, onto: &target)
        XCTAssertEqual(appliedMask, mask)
        XCTAssertEqual(target.pixels, modified.pixels, "Hydrated buffer must match modified 16-bit pixels bit-for-bit")

        var outsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !mask[x, y] {
                let p = (y * w + x) * 3
                if target.pixels[p] != orig.pixels[p] ||
                   target.pixels[p + 1] != orig.pixels[p + 1] ||
                   target.pixels[p + 2] != orig.pixels[p + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0)

        // Empty mask round-trip check
        let emptyMask = BitMask(width: w, height: h)
        let emptyDelta = SparseDelta16.capture(workingBuffer: orig, changedMask: emptyMask)
        var target2 = orig
        let appliedEmpty = try SparseDelta16.apply(data: emptyDelta, onto: &target2)
        XCTAssertEqual(appliedEmpty.setPixelCount, 0)
        XCTAssertEqual(target2.pixels, orig.pixels)
    }

    func testSessionPreparedCacheLifecycleFingerprintInvalidationAndCleanup() async throws {
        let w = 220
        let h = 220
        let buf = makeSyntheticBuffer16(width: w, height: h)
        let imgURL = tempDir.appendingPathComponent("cache_lifecycle.tiff")
        try PrecisionImageIO.save(buf, to: imgURL, format: .tiffLZW)

        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.useANECascade = false
        settings.detectorBackend = .classicalPhysics
        let session = try await RetouchSession.load(url: imgURL, profile: .mattePlastic, mode: .automatic, settings: settings)
        _ = try await session.detect(includeProtectionMaps: false)
        _ = try await session.restore(options: RestorationOptions(allowML: false))

        let captured = await session.capturePreparedState(maskExpansion: 1, restorationIntensity: 1.0, allowML: false)
        let cache = SessionPreparedCache(maxBytes: 128_000_000)
        let cacheDir = cache.cacheDirectory
        cache.store(
            url: imgURL,
            editState: captured.editState,
            detection: captured.detection,
            deltaData: captured.deltaData,
            appliedDefectCount: captured.appliedDefectCount,
            changedPixelCount: captured.changedPixelCount,
            includeUncertain: false
        )

        XCTAssertTrue(cache.hasValidEntry(for: imgURL))
        XCTAssertNotNil(cache.loadLatestEntry(for: imgURL))

        guard let fp = SourceFileFingerprint.capture(for: imgURL) else {
            return XCTFail("Missing SourceFileFingerprint")
        }
        let detFP = PreparedCacheKey.detectionFingerprint(
            source: fp,
            profile: captured.editState.profile,
            mode: captured.editState.mode,
            settings: captured.editState.settings,
            zones: captured.editState.zones,
            sampleDustSensitivityBoost: captured.editState.sampleDustSensitivityBoost
        )
        let resFP = PreparedCacheKey.resultFingerprint(
            detectionFingerprint: detFP,
            candidateOverrides: captured.editState.candidateOverrides,
            manualActions: captured.editState.manualActions,
            maskExpansion: 1,
            restorationIntensity: 1.0,
            allowML: false,
            includeUncertain: false
        )
        XCTAssertNotNil(cache.loadEntry(for: imgURL, expectedResultFingerprint: resFP))

        // Different restoration intensity must miss exact result fingerprint lookup
        let changedIntensityFP = PreparedCacheKey.resultFingerprint(
            detectionFingerprint: detFP,
            candidateOverrides: captured.editState.candidateOverrides,
            manualActions: captured.editState.manualActions,
            maskExpansion: 1,
            restorationIntensity: 0.75,
            allowML: false,
            includeUncertain: false
        )
        XCTAssertNil(cache.loadEntry(for: imgURL, expectedResultFingerprint: changedIntensityFP))

        // Updating source file modification date & bytes invalidates cached entry automatically
        let buf2 = makeSyntheticBuffer16(width: w, height: h, seedOffset: 0.03)
        try PrecisionImageIO.save(buf2, to: imgURL, format: .tiffLZW)
        XCTAssertFalse(cache.hasValidEntry(for: imgURL))
        XCTAssertNil(cache.loadLatestEntry(for: imgURL))

        // Re-store then verify synchronous session-shutdown cleanup removes temp cache dir completely
        cache.store(
            url: imgURL,
            editState: captured.editState,
            detection: captured.detection,
            deltaData: captured.deltaData,
            appliedDefectCount: captured.appliedDefectCount,
            changedPixelCount: captured.changedPixelCount,
            includeUncertain: false
        )
        XCTAssertTrue(FileManager.default.fileExists(atPath: cacheDir.path))
        cache.clearAllSync()
        XCTAssertFalse(FileManager.default.fileExists(atPath: cacheDir.path))
        XCTAssertEqual(cache.entryCount, 0)
    }

    func testRetouchSessionHydrateAndBatchZeroRecomputeExportMatchesFullPipeline() async throws {
        let w = 240
        let h = 240
        let buf = makeSyntheticBuffer16(width: w, height: h)
        let imgURL = tempDir.appendingPathComponent("sample_item.tiff")
        try PrecisionImageIO.save(buf, to: imgURL, format: .tiffLZW)

        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.useANECascade = false
        settings.detectorBackend = .classicalPhysics

        let sessionA = try await RetouchSession.load(url: imgURL, profile: .mattePlastic, mode: .automatic, settings: settings)
        _ = try await sessionA.detect(includeProtectionMaps: false)
        _ = try await sessionA.restore(options: RestorationOptions(allowML: false, maskExpansion: 1))
        _ = try await sessionA.applySpotHeal(at: MaskPoint(x: 110, y: 120), searchRadius: 16.0)

        let origPixels = await sessionA.originalBuffer.pixels
        let expectedWorkPixels = await sessionA.workingBuffer.pixels
        let expectedChangedMask = await sessionA.changedMask
        let captured = await sessionA.capturePreparedState(maskExpansion: 1, restorationIntensity: 1.0, allowML: false)

        let cache = SessionPreparedCache()
        defer { cache.clearAllSync() }
        cache.store(
            url: imgURL,
            editState: captured.editState,
            detection: captured.detection,
            deltaData: captured.deltaData,
            appliedDefectCount: captured.appliedDefectCount,
            changedPixelCount: captured.changedPixelCount,
            includeUncertain: false
        )

        // Hydrate fresh session from prepared cache with zero detect()/restore() calls
        let hydrated = try await RetouchSession.load(url: imgURL, profile: .autoMaterial, mode: .manual)
        let entry = try XCTUnwrap(cache.loadLatestEntry(for: imgURL))
        try await hydrated.hydrateFromPrepared(
            editState: entry.editState,
            detection: entry.detection,
            deltaData: entry.deltaData,
            appliedDefectCount: entry.appliedDefectCount
        )

        let hydratedPixels = await hydrated.workingBuffer.pixels
        let hydratedMask = await hydrated.changedMask
        XCTAssertEqual(hydratedPixels, expectedWorkPixels)
        XCTAssertEqual(hydratedMask, expectedChangedMask)

        var outsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !hydratedMask[x, y] {
                let p = (y * w + x) * 3
                if hydratedPixels[p] != origPixels[p] ||
                   hydratedPixels[p + 1] != origPixels[p + 1] ||
                   hydratedPixels[p + 2] != origPixels[p + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0)

        // Zero-recompute batch export must match uncached export bit-for-bit on 16-bit TIFF
        let cachedOutURL = tempDir.appendingPathComponent("out_cached.tiff")
        let uncachedOutURL = tempDir.appendingPathComponent("out_uncached.tiff")
        let batchManager = BatchQueueManager()
        let opts = RestorationOptions(allowML: false, restorationIntensity: 1.0, maskExpansion: 1)

        let cachedSummary = await batchManager.processBatch(
            items: [BatchItemSpec(inputURL: imgURL, outputURL: cachedOutURL, format: .tiffLZW, bitDepth: 16, editState: captured.editState)],
            profile: .mattePlastic,
            mode: .automatic,
            settings: settings,
            restorationOptions: opts,
            requestedMaxConcurrency: 1,
            preparedCache: cache
        )
        XCTAssertEqual(cachedSummary.completedCount, 1)
        XCTAssertEqual(cachedSummary.items.first?.usedPreparedCache, true)

        let uncachedSummary = await batchManager.processBatch(
            items: [BatchItemSpec(inputURL: imgURL, outputURL: uncachedOutURL, format: .tiffLZW, bitDepth: 16, editState: captured.editState)],
            profile: .mattePlastic,
            mode: .automatic,
            settings: settings,
            restorationOptions: opts,
            requestedMaxConcurrency: 1,
            preparedCache: nil
        )
        XCTAssertEqual(uncachedSummary.completedCount, 1)
        XCTAssertEqual(uncachedSummary.items.first?.usedPreparedCache, false)

        let cachedDisk = try PrecisionImageIO.load(url: cachedOutURL)
        let uncachedDisk = try PrecisionImageIO.load(url: uncachedOutURL)
        XCTAssertEqual(cachedDisk.pixels, uncachedDisk.pixels, "Zero-recompute batch export must be 16-bit bit-identical to full pipeline")

        // Mismatched setting in BatchItemSpec must gracefully fall back to full pipeline (usedPreparedCache == false)
        var modifiedState = captured.editState
        modifiedState.restorationIntensity = 0.60
        let fallbackURL = tempDir.appendingPathComponent("out_fallback.tiff")
        let fallbackSummary = await batchManager.processBatch(
            items: [BatchItemSpec(inputURL: imgURL, outputURL: fallbackURL, format: .tiffLZW, bitDepth: 16, editState: modifiedState)],
            profile: .mattePlastic,
            mode: .automatic,
            settings: settings,
            restorationOptions: opts,
            requestedMaxConcurrency: 1,
            preparedCache: cache
        )
        XCTAssertEqual(fallbackSummary.completedCount, 1)
        XCTAssertEqual(fallbackSummary.items.first?.usedPreparedCache, false)
    }

    func testTrackBParallelDetectorsAreBitExactDeterministic() throws {
        // Use dimensions >= 280x280 so pixelCount >= 65_536 triggers every Track B concurrent branch
        let w = 300
        let h = 280
        let buf = makeSyntheticBuffer16(width: w, height: h)
        let rect = PixelRect(x: 0, y: 0, width: w, height: h)
        let roi = buf.extractFloat32ROI(rect: rect)

        var settings = MaterialProfile.autoMaterial.defaultSettings
        settings.useANECascade = false

        let maps1 = ProtectionMaps.compute(from: buf, settings: settings)
        let maps2 = ProtectionMaps.compute(from: buf, settings: settings)
        XCTAssertEqual(maps1.edgeShield, maps2.edgeShield)
        XCTAssertEqual(maps1.textShield, maps2.textShield)
        XCTAssertEqual(maps1.textureShield, maps2.textureShield)
        XCTAssertEqual(maps1.specularShield, maps2.specularShield)

        let lStar = LocalTangentField.computeCIELStar(roi: roi)
        let hair1 = HairDetector.detect(luma: lStar, width: w, height: h, scales: HairDetector.extendedScales, sensitivity: 0.72)
        let hair2 = HairDetector.detect(luma: lStar, width: w, height: h, scales: HairDetector.extendedScales, sensitivity: 0.72)
        XCTAssertEqual(hair1.brightHairMask, hair2.brightHairMask)
        XCTAssertEqual(hair1.darkHairMask, hair2.darkHairMask)
        XCTAssertEqual(hair1.ridgeStrength, hair2.ridgeStrength)
        XCTAssertEqual(hair1.estimatedScale, hair2.estimatedScale)

        let tf1 = LocalTangentField.computeForDustSegANE(lStar: lStar, width: w, height: h)
        let tf2 = LocalTangentField.computeForDustSegANE(lStar: lStar, width: w, height: h)
        XCTAssertEqual(tf1.tx, tf2.tx)
        XCTAssertEqual(tf1.ty, tf2.ty)
        XCTAssertEqual(tf1.coherence, tf2.coherence)
        XCTAssertEqual(tf1.sobelGradMag, tf2.sobelGradMag)

        let spec1 = SpecializedDetectors.detectTextureAwareLoGMAD(
            lStar: lStar, tangentField: tf1, width: w, height: h,
            isAnodizedMetal: false, isComplexTexture: false, sensitivity: 0.60, hairSensitivity: 0.72
        )
        let spec2 = SpecializedDetectors.detectTextureAwareLoGMAD(
            lStar: lStar, tangentField: tf2, width: w, height: h,
            isAnodizedMetal: false, isComplexTexture: false, sensitivity: 0.60, hairSensitivity: 0.72
        )
        XCTAssertEqual(spec1.brightDustMask, spec2.brightDustMask)
        XCTAssertEqual(spec1.darkDustMask, spec2.darkDustMask)
        XCTAssertEqual(spec1.hairMask, spec2.hairMask)
        XCTAssertEqual(spec1.protectMask, spec2.protectMask)

        let zones1 = try MaterialZoneClassifier.classifyZones(in: buf)
        let zones2 = try MaterialZoneClassifier.classifyZones(in: buf)
        XCTAssertEqual(zones1.count, zones2.count)
        for (z1, z2) in zip(zones1, zones2) {
            XCTAssertEqual(z1.kind, z2.kind)
            XCTAssertEqual(z1.rect, z2.rect)
            XCTAssertEqual(z1.mask, z2.mask)
            XCTAssertEqual(z1.materialOverride, z2.materialOverride)
        }
    }

    func testConcurrentManualEditsAndCapturePreparedStateAreReentrancySafe() async throws {
        let w = 256
        let h = 256
        let orig = makeSyntheticBuffer16(width: w, height: h)
        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.useANECascade = false
        settings.detectorBackend = .classicalPhysics

        let session = RetouchSession(buffer: orig, profile: .mattePlastic, mode: .automatic, settings: settings)
        _ = try await session.detect(includeProtectionMaps: false)
        _ = try await session.restore(options: RestorationOptions(allowML: false, maskExpansion: 1))

        // Stress actor re-entrancy across overlapping buffer checkouts (brush/spotHeal)
        // and concurrent readers/mutators (eraser, capturePreparedState, renderPreview, undo/redo).
        for round in 0..<3 {
            let offset = Float(round * 6)
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask {
                    _ = try await session.applyBrushStroke(
                        points: [MaskPoint(x: 80 + offset, y: 80), MaskPoint(x: 108 + offset, y: 92)],
                        radius: 6.0,
                        options: RestorationOptions(allowML: false)
                    )
                }
                group.addTask {
                    _ = try await session.applyEraserStroke(
                        points: [MaskPoint(x: 80 + offset, y: 80), MaskPoint(x: 96 + offset, y: 86)],
                        radius: 5.0,
                        restoreOriginalPixels: true
                    )
                }
                group.addTask {
                    _ = try await session.applySpotHeal(
                        at: MaskPoint(x: 140 + offset, y: 140),
                        searchRadius: 16.0,
                        options: RestorationOptions(allowML: false)
                    )
                }
                group.addTask {
                    let captured = await session.capturePreparedState(
                        maskExpansion: 1,
                        restorationIntensity: 1.0,
                        allowML: false
                    )
                    var verifyBuf = orig
                    let appliedMask = try SparseDelta16.apply(data: captured.deltaData, onto: &verifyBuf)
                    XCTAssertEqual(verifyBuf.width, w)
                    XCTAssertEqual(verifyBuf.height, h)
                    var outsideDiffs = 0
                    for y in 0..<h {
                        for x in 0..<w where !appliedMask[x, y] {
                            let idx = (y * w + x) * 3
                            if verifyBuf.pixels[idx] != orig.pixels[idx] ||
                               verifyBuf.pixels[idx + 1] != orig.pixels[idx + 1] ||
                               verifyBuf.pixels[idx + 2] != orig.pixels[idx + 2] {
                                outsideDiffs += 1
                            }
                        }
                    }
                    XCTAssertEqual(outsideDiffs, 0)
                }
                group.addTask {
                    let cg = try await session.renderPreview(maxDimension: 256, showOriginal: false)
                    XCTAssertEqual(cg.width, w)
                    XCTAssertEqual(cg.height, h)
                }
                group.addTask {
                    _ = await session.undo()
                    _ = await session.redo()
                }
                try await group.waitForAll()
            }
        }

        // Verify final session state remains consistent with 0 outside-mask pixel diffs.
        let finalWork = await session.workingBuffer
        let finalMask = await session.changedMask
        XCTAssertEqual(finalWork.width, w)
        XCTAssertEqual(finalWork.height, h)
        var finalOutsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !finalMask[x, y] {
                let idx = (y * w + x) * 3
                if finalWork.pixels[idx] != orig.pixels[idx] ||
                   finalWork.pixels[idx + 1] != orig.pixels[idx + 1] ||
                   finalWork.pixels[idx + 2] != orig.pixels[idx + 2] {
                    finalOutsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(finalOutsideDiffs, 0)
    }
}
