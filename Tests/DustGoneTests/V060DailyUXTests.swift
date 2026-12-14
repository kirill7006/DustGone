import CoreGraphics
import Foundation
import XCTest
@testable import DustGoneCore

final class V060DailyUXTests: XCTestCase {

    // MARK: - Helpers

    private func makeBuffer(
        width: Int,
        height: Int,
        pixel: (Int, Int) -> (Float, Float, Float)
    ) -> ImageBuffer16 {
        var pixels = [UInt16](repeating: 0, count: width * height * 3)
        for y in 0..<height {
            for x in 0..<width {
                let (r, g, b) = pixel(x, y)
                let base = (y * width + x) * 3
                pixels[base] = UInt16((min(max(r, 0.0), 1.0) * 65535.0).rounded())
                pixels[base + 1] = UInt16((min(max(g, 0.0), 1.0) * 65535.0).rounded())
                pixels[base + 2] = UInt16((min(max(b, 0.0), 1.0) * 65535.0).rounded())
            }
        }
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        return ImageBuffer16(width: width, height: height, sourceBitDepth: 16, pixels: pixels, colorSpace: srgb)
    }

    // MARK: - 1. QuantizedProbabilityCache + < 50 ms Rethreshold

    func testQuantizedProbabilityCacheAndFastRethreshold() async throws {
        let w = 256, h = 256
        let buf = makeBuffer(width: w, height: h) { x, y in
            let dxS = x - 90, dyS = y - 90
            if dxS * dxS + dyS * dyS <= 9 {
                return (52_000.0 / 65535.0, 52_000.0 / 65535.0, 52_000.0 / 65535.0)
            }
            let dxSub = x - 170, dySub = y - 170
            if dxSub * dxSub + dySub * dySub <= 9 {
                return (28_600.0 / 65535.0, 28_600.0 / 65535.0, 28_600.0 / 65535.0)
            }
            return (0.38, 0.38, 0.38)
        }

        // Verify exact 4 bytes/pixel cache invariant
        let maps = DenseANEProbabilityMaps(
            rect: PixelRect(x: 10, y: 20, width: 100, height: 80),
            brightDust: [Float](repeating: 0.85, count: 8000),
            darkDust: [Float](repeating: 0.10, count: 8000),
            hair: [Float](repeating: 0.02, count: 8000),
            protect: [Float](repeating: 0.00, count: 8000),
            tileCount: 1,
            skippedTileCount: 0,
            elapsedMs: 1.0,
            modelStatus: "test"
        )
        let qCache = QuantizedProbabilityCache(maps: maps)
        XCTAssertEqual(qCache.byteCount, 4 * 8000, "Quantized cache must use strictly 4 bytes/pixel")
        let p = try XCTUnwrap(qCache.probabilities(atX: 50, y: 50))
        XCTAssertEqual(p.bright, 0.85, accuracy: 0.01)
        XCTAssertEqual(p.dark, 0.10, accuracy: 0.01)

        // End-to-end session rethreshold test
        var initialSettings = MaterialProfile.mattePlastic.defaultSettings
        initialSettings.sensitivity = 0.65
        let session = RetouchSession(buffer: buf, profile: .mattePlastic, mode: .automatic, settings: initialSettings)
        let det = try await session.detect()

        if det.probabilityCache != nil {
            XCTAssertEqual(
                det.probabilityCache?.byteCount,
                4 * (det.probabilityCache?.rect.area ?? 0),
                "Session probability cache must maintain 4 B/px sizing"
            )
        }
        let hasCache = await session.hasProbabilityCache
        XCTAssertTrue(hasCache)

        var highSens = initialSettings
        highSens.sensitivity = 0.92
        var lowThreshold = highSens
        lowThreshold.confidenceAutoThreshold = 0.55

        let t0 = CFAbsoluteTimeGetCurrent()
        let fastRes = await session.rethresholdFromCache(settings: lowThreshold)
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        XCTAssertNotNil(fastRes)
        XCTAssertLessThan(elapsedMs, 50.0, "rethresholdFromCache must run in < 50 ms (got \(elapsedMs) ms)")

        var strictSettings = initialSettings
        strictSettings.sensitivity = 0.25
        strictSettings.confidenceAutoThreshold = 0.90
        let strictRes = await session.rethresholdFromCache(settings: strictSettings)
        XCTAssertNotNil(strictRes)
        XCTAssertLessThanOrEqual(
            strictRes?.confirmedMask.setPixelCount ?? 0,
            fastRes?.confirmedMask.setPixelCount ?? 0,
            "Raising confidence threshold / lowering sensitivity must not increase confirmed pixels"
        )
    }

    // MARK: - 2. Uncertain Tier Band Precision

    func testUncertainTierBandBounds() throws {
        var mask = BitMask(width: 4, height: 4)
        mask.set(1, 1, true)
        mask.set(2, 1, true)

        func makeCached(aneCore: Float) -> CachedDetectionCandidate {
            let cand = DefectCandidate(
                type: .brightDust,
                confidence: 0.5,
                tier: .uncertain,
                bounds: PixelRect(x: 10, y: 10, width: 4, height: 4),
                area: 2,
                aspectRatio: 1.0,
                meanContrastSigma: 4.5,
                recommendedAlgorithm: .harmonic,
                localMask: mask
            )
            let fv = CalibrationFeatureVector(
                aneCore: aneCore,
                aneProtMean: 0.0,
                area: 2,
                aspectRatio: 1.0,
                meanRawContrast: 0.12,
                meanChromaContrast: 0.01,
                meanTexture: 0.0,
                meanEdgeBand16: 0.0,
                defectType: .brightDust
            )
            return CachedDetectionCandidate(
                baseCandidate: cand,
                featureVector: fv,
                isHybridANE: true,
                isConfidentANEPath: true,
                aneCore: aneCore,
                aneProtMean: 0.0,
                meanText: 0.0,
                meanRawContrast: 0.12,
                basePhysConf: 0.50,
                allowPhysBoost: false,
                usesClassicalFallback: false,
                baseConfidence: 0.0
            )
        }

        var settings = MaterialProfile.mattePlastic.defaultSettings
        settings.sensitivity = 0.60
        settings.confidenceAutoThreshold = 0.75
        // Expected floor = max(0.46, min(0.64, 0.75 - 0.22)) = 0.53
        let lowCached = makeCached(aneCore: 0.35)   // below floor 0.53 (rawAneConf ~ 0.51)
        let midCached = makeCached(aneCore: 0.43)   // in [0.53, 0.75) -> .uncertain (rawAneConf ~ 0.66)
        let highCached = makeCached(aneCore: 0.70)  // >= 0.75 -> .confirmed

        let pool = [lowCached, midCached, highCached]
        let result = DefectDetector.rethresholdFromCache(
            cachedCandidates: pool,
            width: 64,
            height: 64,
            settings: settings
        )

        XCTAssertEqual(result.candidates.count, 2, "Below-floor candidate must be excluded cleanly")
        XCTAssertEqual(result.candidates.filter { $0.tier == .confirmed }.count, 1)
        XCTAssertEqual(result.candidates.filter { $0.tier == .uncertain }.count, 1)
    }

    // MARK: - 3. SessionCalibrationAdapter Fit, Bounds, & Codable Round-Trip

    func testSessionCalibrationAdapterAndCodableRoundTrip() throws {
        XCTAssertNil(
            SessionCalibrationAdapter.fit(positiveSamples: [], negativeSamples: []),
            "Empty sample sets must return nil"
        )

        var positives: [CalibrationFeatureVector] = []
        var negatives: [CalibrationFeatureVector] = []
        for _ in 0..<6 {
            positives.append(CalibrationFeatureVector(
                aneCore: 0.62, aneProtMean: 0.05, area: 14, aspectRatio: 1.3,
                meanRawContrast: 0.18, meanChromaContrast: 0.03, meanTexture: 0.05,
                meanEdgeBand16: 0.02, defectType: .brightDust
            ))
            negatives.append(CalibrationFeatureVector(
                aneCore: 0.38, aneProtMean: 0.52, area: 95, aspectRatio: 2.8,
                meanRawContrast: 0.05, meanChromaContrast: 0.01, meanTexture: 0.68,
                meanEdgeBand16: 0.58, defectType: .darkDust
            ))
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        let fitted = try XCTUnwrap(SessionCalibrationAdapter.fit(positiveSamples: positives, negativeSamples: negatives))
        let fitMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        XCTAssertLessThan(fitMs, 150.0, "Logistic calibration fit must stay lightweight even in Debug/background (got \(fitMs) ms)")
        XCTAssertEqual(fitted.positiveCount, 6)
        XCTAssertEqual(fitted.negativeCount, 6)

        let posDelta = fitted.confidenceDelta(for: positives[0])
        let negDelta = fitted.confidenceDelta(for: negatives[0])
        XCTAssertGreaterThan(posDelta, 0.0, "Positive defect exemplar should get positive confidence boost")
        XCTAssertLessThan(negDelta, 0.0, "Negative FP exemplar should get negative confidence penalty")
        XCTAssertLessThanOrEqual(abs(posDelta), 0.22 + 1e-5)
        XCTAssertLessThanOrEqual(abs(negDelta), 0.22 + 1e-5)

        var settings = MaterialProfile.fdmPrint.defaultSettings
        settings.sessionCalibration = fitted
        let encoded = try JSONEncoder().encode(settings)
        let decoded = try JSONDecoder().decode(RetouchSettings.self, from: encoded)
        XCTAssertEqual(decoded.sessionCalibration, fitted)
        XCTAssertEqual(decoded, settings)
    }

    // MARK: - 4. Single-Click Bidirectional Geodesic Smart Hair Trace

    func testSingleClickBidirectionalHairTrace() {
        let w = 180, h = 140
        var pixels = [UInt16](repeating: UInt16((0.35 * 65535.0).rounded()), count: w * h * 3)

        // Paint a smooth diagonal-curved bright lint strand of length ~70 px through (90, 70)
        for s in -35...35 {
            let x = 90 + s
            let y = Int((70.0 + 0.35 * Float(s) + 8.0 * sin(Float(s) * 0.06)).rounded())
            for dy in -1...1 {
                for dx in -1...1 where dx * dx + dy * dy <= 1 {
                    let px = x + dx
                    let py = y + dy
                    guard px >= 0, px < w, py >= 0, py < h else { continue }
                    let base = (py * w + px) * 3
                    for c in 0..<3 { pixels[base + c] = 52_000 }
                }
            }
        }
        let srgb = CGColorSpace(name: CGColorSpace.sRGB)!
        let buf = ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: pixels, colorSpace: srgb)

        // Single click near the center of the strand
        let trace = MaskProcessor.hairTraceMask(
            in: buf,
            guidePoints: [MaskPoint(x: 90, y: 70)],
            brushWidth: 2.2,
            snapRadius: 6.0
        )

        XCTAssertFalse(trace.rect.isEmpty, "Single-click trace must produce a non-empty rect")
        XCTAssertGreaterThan(trace.localMask.setPixelCount, 40, "Bidirectional trace should cover strand pixels")
        XCTAssertGreaterThan(trace.rect.width, 30, "Single-click trace must trace along both arms of the hair (width=\(trace.rect.width))")

        // Verify the traced rect spans both left of x=90 and right of x=90
        XCTAssertLessThan(trace.rect.x, 78, "Backward arm must trace well left of click (minX=\(trace.rect.x))")
        XCTAssertGreaterThan(trace.rect.maxX, 102, "Forward arm must trace well right of click (maxX=\(trace.rect.maxX))")
    }
}
