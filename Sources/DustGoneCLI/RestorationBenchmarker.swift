import Accelerate
import CoreGraphics
import DustGoneCore
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Pure restoration benchmark harness evaluating exact in-mask fidelity and
/// clean-neighbor preservation across synthetic 16-bit and real macro textures.
enum RestorationBenchmarker {

    struct RegimeMetrics: Codable {
        let regime: String
        let algorithm: String
        let defectCount: Int
        let trueMaskPixels: Int
        let changedMaskPixels: Int
        let psnr16Bit: Double
        let ssimLocal: Double
        let deltaE2000Mean: Double
        let deltaE2000P95: Double
        let sharpnessRatio: Double
        let seamJumpRatio: Double
        let collateralPixelRatio: Double
        let cleanRingPSNR: Double
        let cleanRingDiffPixels: Int
        let trueCleanCollateralRatio: Double
        let trueCleanRingPSNR: Double
        let outsideChangedMaskDiffs: Int
        let msPerDefect: Double
    }

    struct AlgorithmSummary: Codable {
        let algorithm: String
        let meanPSNR16Bit: Double
        let meanSSIMLocal: Double
        let meanDeltaE2000: Double
        let meanP95DeltaE2000: Double
        let meanSharpnessRatio: Double
        let meanSeamJumpRatio: Double
        let meanCollateralPixelRatio: Double
        let meanCleanRingPSNR: Double
        let meanTrueCleanCollateralRatio: Double
        let meanTrueCleanRingPSNR: Double
        let totalOutsideChangedMaskDiffs: Int
        let meanMsPerDefect: Double
        let regimes: [RegimeMetrics]
    }

    struct BenchmarkReport: Codable {
        let version: String
        let timestamp: String
        let algorithms: [AlgorithmSummary]
    }

    struct TestCase {
        let name: String
        let profile: MaterialProfile
        let clean: ImageBuffer16
        let dirty: ImageBuffer16
        let candidates: [DefectCandidate]
        let trueMask: BitMask
        let stripCenter: (Int, Int)
    }

    private struct SplitMix64 {
        var state: UInt64
        init(seed: UInt64) { self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }
        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }
        mutating func nextFloat() -> Float {
            Float(nextUInt64() >> 40) / Float(1 << 24)
        }
        mutating func nextGaussian() -> Float {
            let u1 = max(1e-7, nextFloat())
            let u2 = nextFloat()
            return sqrtf(-2.0 * logf(u1)) * cosf(2.0 * .pi * u2)
        }
    }

    static func run(
        algorithms: [RestorationAlgorithm],
        regimesFilter: Set<String>?,
        realSamplesDir: URL?,
        outURL: URL?,
        stripsDir: URL?
    ) async throws -> BenchmarkReport {
        let cases = try buildTestCases(filter: regimesFilter, realSamplesDir: realSamplesDir)
        let router = RestorationRouter()
        var summaries: [AlgorithmSummary] = []

        if let stripsDir {
            try FileManager.default.createDirectory(at: stripsDir, withIntermediateDirectories: true)
        }

        for algo in algorithms {
            var regimeResults: [RegimeMetrics] = []
            for tc in cases {
                var workBuf = tc.dirty
                var settings = tc.profile.defaultSettings
                settings.preferredAlgorithm = algo

                let options = RestorationOptions(
                    allowML: false,
                    allowMicroInpaint: false,
                    algorithmOverride: algo,
                    restorationIntensity: 1.0,
                    featherRadiusOverride: settings.featherRadius
                )

                let t0 = CFAbsoluteTimeGetCurrent()
                let res = try await router.restore(
                    buffer: &workBuf,
                    candidates: tc.candidates,
                    settings: settings,
                    profile: tc.profile,
                    options: options
                )
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let msPerDefect = elapsedMs / Double(max(1, tc.candidates.count))

                let eval = try QualityEvaluator.evaluateRestoration(
                    dirtyInput: tc.dirty,
                    restored: workBuf,
                    cleanGroundTruth: tc.clean,
                    evaluationMask: tc.trueMask,
                    changedMask: res.changedMask
                )

                let (collateralRatio, ringPSNR, ringDiffPixels, trueCleanCollat, trueCleanPSNR) = computeCollateralAndRingPSNR(
                    clean: tc.clean,
                    dirty: tc.dirty,
                    restored: workBuf,
                    trueMask: tc.trueMask,
                    changedMask: res.changedMask
                )

                let rm = RegimeMetrics(
                    regime: tc.name,
                    algorithm: algo.rawValue,
                    defectCount: tc.candidates.count,
                    trueMaskPixels: tc.trueMask.setPixelCount,
                    changedMaskPixels: res.changedMask.setPixelCount,
                    psnr16Bit: eval.psnr16Bit.isFinite ? eval.psnr16Bit : 99.0,
                    ssimLocal: eval.ssimLocal,
                    deltaE2000Mean: eval.deltaE2000Mean,
                    deltaE2000P95: eval.deltaE2000P95,
                    sharpnessRatio: eval.sharpnessPreservationRatio,
                    seamJumpRatio: eval.boundarySeamJumpRatio,
                    collateralPixelRatio: collateralRatio,
                    cleanRingPSNR: ringPSNR.isFinite ? ringPSNR : 99.0,
                    cleanRingDiffPixels: ringDiffPixels,
                    trueCleanCollateralRatio: trueCleanCollat,
                    trueCleanRingPSNR: trueCleanPSNR.isFinite ? trueCleanPSNR : 99.0,
                    outsideChangedMaskDiffs: eval.outsideMaskDiffCount,
                    msPerDefect: msPerDefect
                )
                regimeResults.append(rm)

                if let stripsDir {
                    let stripURL = stripsDir.appendingPathComponent("\(tc.name)_\(algo.rawValue).png")
                    try writeComparisonStrip(
                        clean: tc.clean,
                        dirty: tc.dirty,
                        restored: workBuf,
                        center: tc.stripCenter,
                        to: stripURL
                    )
                }
            }

            let count = Double(max(1, regimeResults.count))
            let summary = AlgorithmSummary(
                algorithm: algo.rawValue,
                meanPSNR16Bit: regimeResults.map(\.psnr16Bit).reduce(0, +) / count,
                meanSSIMLocal: regimeResults.map(\.ssimLocal).reduce(0, +) / count,
                meanDeltaE2000: regimeResults.map(\.deltaE2000Mean).reduce(0, +) / count,
                meanP95DeltaE2000: regimeResults.map(\.deltaE2000P95).reduce(0, +) / count,
                meanSharpnessRatio: regimeResults.map(\.sharpnessRatio).reduce(0, +) / count,
                meanSeamJumpRatio: regimeResults.map(\.seamJumpRatio).reduce(0, +) / count,
                meanCollateralPixelRatio: regimeResults.map(\.collateralPixelRatio).reduce(0, +) / count,
                meanCleanRingPSNR: regimeResults.map(\.cleanRingPSNR).reduce(0, +) / count,
                meanTrueCleanCollateralRatio: regimeResults.map(\.trueCleanCollateralRatio).reduce(0, +) / count,
                meanTrueCleanRingPSNR: regimeResults.map(\.trueCleanRingPSNR).reduce(0, +) / count,
                totalOutsideChangedMaskDiffs: regimeResults.map(\.outsideChangedMaskDiffs).reduce(0, +),
                meanMsPerDefect: regimeResults.map(\.msPerDefect).reduce(0, +) / count,
                regimes: regimeResults
            )
            summaries.append(summary)
        }

        let fmt = ISO8601DateFormatter()
        let report = BenchmarkReport(
            version: "bench-restore",
            timestamp: fmt.string(from: Date()),
            algorithms: summaries
        )

        if let outURL {
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            try data.write(to: outURL)
        }

        return report
    }

    // MARK: - Test Case Builders

    private static func buildTestCases(
        filter: Set<String>?,
        realSamplesDir: URL?
    ) throws -> [TestCase] {
        var cases: [TestCase] = []
        let want: (String) -> Bool = { name in
            guard let filter else { return true }
            return filter.contains(name)
        }

        if want("smooth_16bit_ramp") { cases.append(makeSmoothRampCase()) }
        if want("fdm_0deg") { cases.append(makeFDM0DegCase()) }
        if want("fdm_35deg") { cases.append(makeFDM35DegCase()) }
        if want("fdm_curved") { cases.append(makeFDMCurvedCase()) }
        if want("near_edge_1px") { cases.append(makeNearEdge1PxCase()) }
        if want("optical_halo_usm") { cases.append(makeOpticalHaloUSMCase()) }
        if want("curved_hair") { cases.append(makeCurvedHairCase()) }
        if want("hair_with_shadow") { cases.append(makeHairWithShadowCase()) }
        if want("hair_long_curved_fdm") { cases.append(makeHairLongCurvedFDMCase()) }
        if want("hair_defocused_wide") { cases.append(makeHairDefocusedWideCase()) }
        if want("slight_defocus_dust_smooth") { cases.append(makeSlightDefocusDustSmoothCase()) }
        if want("slight_defocus_dust_fdm") { cases.append(makeSlightDefocusDustFDMCase()) }
        if want("smudge_semi_transparent_textured") { cases.append(makeSmudgeTexturedCase()) }
        if want("smudge_semi_transparent_smooth") { cases.append(makeSmudgeSmoothCase()) }
        if want("real_macro_patches"), let dir = realSamplesDir {
            if let realCase = try makeRealMacroCase(dir: dir) {
                cases.append(realCase)
            }
        }
        return cases
    }

    private static let srgbCS = CGColorSpace(name: CGColorSpace.sRGB)!

    private static func makeFloatCanvas(
        width w: Int,
        height h: Int,
        generator: (_ x: Int, _ y: Int) -> (Float, Float, Float)
    ) -> [Float] {
        var out = [Float](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                let (r, g, b) = generator(x, y)
                let base = (y * w + x) * 3
                out[base] = min(max(r, 0), 1)
                out[base + 1] = min(max(g, 0), 1)
                out[base + 2] = min(max(b, 0), 1)
            }
        }
        return out
    }

    private static func makeBuffer16(width w: Int, height h: Int, floatRGB: [Float]) -> ImageBuffer16 {
        var u16 = [UInt16](repeating: 0, count: floatRGB.count)
        for i in floatRGB.indices {
            let v = min(max(floatRGB[i], 0.0), 1.0)
            u16[i] = UInt16((v * 65535.0).rounded())
        }
        return ImageBuffer16(width: w, height: h, sourceBitDepth: 16, pixels: u16, colorSpace: srgbCS)
    }

    private static func addGaussianNoise(_ img: inout [Float], sigma: Float, seed: UInt64) {
        guard sigma > 0 else { return }
        var rng = SplitMix64(seed: seed)
        for i in img.indices {
            img[i] = min(max(img[i] + rng.nextGaussian() * sigma, 0.0), 1.0)
        }
    }

    private struct DefectSpec {
        let type: DefectType
        let cx: Float
        let cy: Float
        let radius: Float
        let rgb: (Float, Float, Float)
        let angle: Float
        let elongation: Float
    }

    private static func paintSpeck(
        onto img: inout [Float],
        mask: inout BitMask,
        w: Int,
        h: Int,
        spec: DefectSpec,
        alphaThreshold: Float = 0.12
    ) {
        let pad = Int(ceilf(spec.radius * max(1.0, spec.elongation))) + 3
        let x0 = max(0, Int(floorf(spec.cx)) - pad)
        let x1 = min(w - 1, Int(ceilf(spec.cx)) + pad)
        let y0 = max(0, Int(floorf(spec.cy)) - pad)
        let y1 = min(h - 1, Int(ceilf(spec.cy)) + pad)
        let ca = cosf(spec.angle)
        let sa = sinf(spec.angle)
        let rx = max(0.8, spec.radius)
        let ry = max(0.8, spec.radius / max(1.0, spec.elongation))

        for y in y0...y1 {
            for x in x0...x1 {
                let dx = Float(x) - spec.cx
                let dy = Float(y) - spec.cy
                let u = (dx * ca + dy * sa) / rx
                let v = (-dx * sa + dy * ca) / ry
                let d = sqrtf(u * u + v * v)
                let a = 1.0 / (1.0 + expf((d - 1.0) * 3.8))
                guard a > 0.005 else { continue }
                let base = (y * w + x) * 3
                img[base] = img[base] * (1 - a) + spec.rgb.0 * a
                img[base + 1] = img[base + 1] * (1 - a) + spec.rgb.1 * a
                img[base + 2] = img[base + 2] * (1 - a) + spec.rgb.2 * a
                if a >= alphaThreshold {
                    mask.set(x, y, true)
                }
            }
        }
    }

    private static func paintCurvedHair(
        onto img: inout [Float],
        mask: inout BitMask,
        w: Int,
        h: Int,
        p0: (Float, Float),
        p1: (Float, Float),
        p2: (Float, Float),
        halfWidth: Float,
        rgb: (Float, Float, Float),
        opacity: Float = 0.88
    ) {
        let steps = 220
        var curvePts: [(Float, Float)] = []
        curvePts.reserveCapacity(steps + 1)
        for s in 0...steps {
            let t = Float(s) / Float(steps)
            let it = 1.0 - t
            let x = it * it * p0.0 + 2 * it * t * p1.0 + t * t * p2.0
            let y = it * it * p0.1 + 2 * it * t * p1.1 + t * t * p2.1
            curvePts.append((x, y))
        }
        let minX = max(0, Int(floorf(min(p0.0, min(p1.0, p2.0)) - halfWidth - 3)))
        let maxX = min(w - 1, Int(ceilf(max(p0.0, max(p1.0, p2.0)) + halfWidth + 3)))
        let minY = max(0, Int(floorf(min(p0.1, min(p1.1, p2.1)) - halfWidth - 3)))
        let maxY = min(h - 1, Int(ceilf(max(p0.1, max(p1.1, p2.1)) + halfWidth + 3)))

        for y in minY...maxY {
            for x in minX...maxX {
                var minDistSq: Float = 1e9
                for pt in curvePts {
                    let dx = Float(x) - pt.0
                    let dy = Float(y) - pt.1
                    let d2 = dx * dx + dy * dy
                    if d2 < minDistSq { minDistSq = d2 }
                }
                let dist = sqrtf(minDistSq)
                let a = opacity / (1.0 + expf((dist - halfWidth) * 4.5))
                guard a > 0.01 else { continue }
                let base = (y * w + x) * 3
                img[base] = img[base] * (1 - a) + rgb.0 * a
                img[base + 1] = img[base + 1] * (1 - a) + rgb.1 * a
                img[base + 2] = img[base + 2] * (1 - a) + rgb.2 * a
                if a >= 0.08 {
                    mask.set(x, y, true)
                }
            }
        }
    }

    private static func buildCandidates(
        from mask: BitMask,
        defaultType: DefectType = .brightDust
    ) -> [DefectCandidate] {
        let w = mask.width
        let h = mask.height
        var visited = [Bool](repeating: false, count: w * h)
        var candidates: [DefectCandidate] = []
        var stack: [(Int, Int)] = []

        for y in 0..<h {
            for x in 0..<w where mask[x, y] && !visited[y * w + x] {
                var pts: [(Int, Int)] = []
                stack.append((x, y))
                visited[y * w + x] = true
                var minX = x, maxX = x, minY = y, maxY = y
                while let (cx, cy) = stack.popLast() {
                    pts.append((cx, cy))
                    minX = min(minX, cx); maxX = max(maxX, cx)
                    minY = min(minY, cy); maxY = max(maxY, cy)
                    for dy in -1...1 {
                        for dx in -1...1 {
                            let nx = cx + dx, ny = cy + dy
                            guard nx >= 0, nx < w, ny >= 0, ny < h else { continue }
                            let idx = ny * w + nx
                            if mask[nx, ny] && !visited[idx] {
                                visited[idx] = true
                                stack.append((nx, ny))
                            }
                        }
                    }
                }
                let bw = maxX - minX + 1
                let bh = maxY - minY + 1
                var local = BitMask(width: bw, height: bh)
                for (px, py) in pts {
                    local.set(px - minX, py - minY, true)
                }
                let longSide = Float(max(bw, bh))
                let shortSide = max(1.0, Float(min(bw, bh)))
                let aspect = longSide / shortSide
                let isHair = (defaultType != .smudge) && (aspect >= 3.2 || (pts.count >= 25 && longSide >= 16))
                let dtype: DefectType = isHair ? .hairOrLint : defaultType
                candidates.append(DefectCandidate(
                    type: dtype,
                    confidence: 0.96,
                    tier: .confirmed,
                    bounds: PixelRect(x: minX, y: minY, width: bw, height: bh),
                    area: pts.count,
                    aspectRatio: aspect,
                    meanContrastSigma: 8.0,
                    recommendedAlgorithm: .adaptive,
                    isEnabled: true,
                    localMask: local
                ))
            }
        }
        return candidates
    }

    private static func erodeMaskByOne(_ mask: BitMask) -> BitMask {
        let w = mask.width, h = mask.height
        var out = BitMask(width: w, height: h)
        for y in 1..<(h - 1) {
            for x in 1..<(w - 1) where mask[x, y] {
                if mask[x - 1, y] && mask[x + 1, y] && mask[x, y - 1] && mask[x, y + 1] {
                    out.set(x, y, true)
                }
            }
        }
        return out.isEmpty ? mask : out
    }

    private static func makeSmoothRampCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let nx = Float(x) / Float(w - 1)
            let ny = Float(y) / Float(h - 1)
            let base = 0.14 + 0.62 * (0.65 * nx + 0.35 * ny) + 0.04 * sinf(nx * 3.1) * cosf(ny * 2.5)
            return (base * 1.03, base, base * 0.96)
        }
        addGaussianNoise(&clean, sigma: 0.0005, seed: 101)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        let specs: [DefectSpec] = [
            .init(type: .brightDust, cx: 70, cy: 70, radius: 2.2, rgb: (0.92, 0.91, 0.89), angle: 0.3, elongation: 1.3),
            .init(type: .darkDust, cx: 128, cy: 112, radius: 3.1, rgb: (0.06, 0.05, 0.06), angle: 1.0, elongation: 1.5),
            .init(type: .brightDust, cx: 185, cy: 84, radius: 2.8, rgb: (0.95, 0.94, 0.93), angle: 0.0, elongation: 1.0),
            .init(type: .darkDust, cx: 88, cy: 180, radius: 3.6, rgb: (0.04, 0.04, 0.05), angle: 0.7, elongation: 1.7),
            .init(type: .brightDust, cx: 160, cy: 175, radius: 1.9, rgb: (0.88, 0.88, 0.87), angle: 0.2, elongation: 1.2)
        ]
        for s in specs { paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: s) }
        return TestCase(
            name: "smooth_16bit_ramp",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (128, 112)
        )
    }

    private static func makeFDM0DegCase() -> TestCase {
        let w = 256, h = 256
        var rng = SplitMix64(seed: 202)
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let nx = Float(x) / Float(w)
            let phase = Float(y) / 5.5 * 2.0 * .pi
            let ridge = 0.055 * sinf(phase) + 0.015 * sinf(2.0 * phase)
            let shading = 0.20 + 0.14 * nx
            let micro = 0.004 * sinf(Float(x) * 0.6)
            let v = shading + ridge + micro
            return (v * 0.98, v, v * 1.04)
        }
        addGaussianNoise(&clean, sigma: 0.0022, seed: 203)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        let specs: [DefectSpec] = [
            .init(type: .brightDust, cx: 80, cy: 88, radius: 2.8, rgb: (0.88, 0.87, 0.85), angle: 0.2, elongation: 1.4),
            .init(type: .brightDust, cx: 132, cy: 130, radius: 3.4, rgb: (0.91, 0.90, 0.89), angle: 0.8, elongation: 1.6),
            .init(type: .darkDust, cx: 180, cy: 100, radius: 2.6, rgb: (0.04, 0.04, 0.04), angle: 0.1, elongation: 1.2),
            .init(type: .brightDust, cx: 105, cy: 175, radius: 2.2, rgb: (0.85, 0.84, 0.82), angle: 0.0, elongation: 1.1)
        ]
        for s in specs { paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: s) }
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: w, h: h, p0: (140, 155), p1: (165, 175), p2: (192, 198), halfWidth: 0.85, rgb: (0.82, 0.81, 0.80))
        _ = rng.nextUInt64()
        return TestCase(
            name: "fdm_0deg",
            profile: .fdmDark,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (132, 130)
        )
    }

    private static func makeFDM35DegCase() -> TestCase {
        let w = 256, h = 256
        let ang: Float = 35.0 * .pi / 180.0
        let ca = cosf(ang), sa = sinf(ang)
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let coord = Float(x) * (-sa) + Float(y) * ca
            let phase = coord / 6.0 * 2.0 * .pi
            let ridge = 0.062 * sinf(phase) + 0.018 * sinf(2.0 * phase + 0.4)
            let base = 0.24 + 0.12 * (Float(x + y) / Float(w + h)) + ridge
            return (base, base * 0.99, base * 0.97)
        }
        addGaussianNoise(&clean, sigma: 0.0020, seed: 303)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        let specs: [DefectSpec] = [
            .init(type: .brightDust, cx: 90, cy: 96, radius: 3.0, rgb: (0.90, 0.89, 0.87), angle: 0.4, elongation: 1.5),
            .init(type: .brightDust, cx: 144, cy: 138, radius: 3.8, rgb: (0.93, 0.92, 0.90), angle: 1.1, elongation: 1.3),
            .init(type: .darkDust, cx: 175, cy: 86, radius: 2.5, rgb: (0.05, 0.05, 0.05), angle: 0.0, elongation: 1.2)
        ]
        for s in specs { paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: s) }
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: w, h: h, p0: (96, 152), p1: (125, 165), p2: (155, 185), halfWidth: 0.9, rgb: (0.86, 0.85, 0.83))
        return TestCase(
            name: "fdm_35deg",
            profile: .fdmDark,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (144, 138)
        )
    }

    private static func makeFDMCurvedCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let dx = Float(x) - 20.0
            let dy = Float(y) - 240.0
            let r = sqrtf(dx * dx + dy * dy)
            let phase = r / 5.8 * 2.0 * .pi
            let ridge = 0.055 * sinf(phase) + 0.014 * sinf(2.0 * phase)
            let base = 0.28 + 0.14 * (Float(x) / Float(w)) + ridge
            return (base * 0.97, base, base * 1.03)
        }
        addGaussianNoise(&clean, sigma: 0.0020, seed: 404)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: .init(type: .brightDust, cx: 112, cy: 118, radius: 3.0, rgb: (0.90, 0.90, 0.89), angle: 0.2, elongation: 1.3))
        paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: .init(type: .darkDust, cx: 165, cy: 145, radius: 2.7, rgb: (0.04, 0.04, 0.04), angle: 0.5, elongation: 1.4))
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: w, h: h, p0: (80, 150), p1: (124, 118), p2: (168, 128), halfWidth: 0.95, rgb: (0.87, 0.87, 0.86))
        return TestCase(
            name: "fdm_curved",
            profile: .fdmPrint,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (124, 124)
        )
    }

    private static func makeNearEdge1PxCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            // Warm plastic surface (x < 128) meeting crisp studio dark shadow/edge (x >= 128)
            // plus a dark horizontal engraved line near y = 175
            let edgeBlend = 1.0 / (1.0 + expf((Float(x) - 128.0) * 3.5))
            let darkVal: (Float, Float, Float) = (0.07, 0.075, 0.085)
            let warmVal: (Float, Float, Float) = (0.68 - 0.0005 * Float(y), 0.62 - 0.0004 * Float(y), 0.52 - 0.0003 * Float(y))
            var r = darkVal.0 * (1 - edgeBlend) + warmVal.0 * edgeBlend
            var g = darkVal.1 * (1 - edgeBlend) + warmVal.1 * edgeBlend
            var b = darkVal.2 * (1 - edgeBlend) + warmVal.2 * edgeBlend
            if x >= 40 && x <= 115 && abs(y - 175) <= 1 {
                r *= 0.25; g *= 0.25; b *= 0.25
            }
            return (r, g, b)
        }
        addGaussianNoise(&clean, sigma: 0.0012, seed: 505)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        // Dust specs centered just 3-4 px from x=128 edge (edges touch x=126..127 -> 1 px from dark side!)
        let specs: [DefectSpec] = [
            .init(type: .darkDust, cx: 123.5, cy: 90, radius: 2.4, rgb: (0.08, 0.08, 0.08), angle: 0.0, elongation: 1.0),
            .init(type: .brightDust, cx: 132.5, cy: 132, radius: 2.3, rgb: (0.88, 0.87, 0.85), angle: 0.0, elongation: 1.0),
            .init(type: .brightDust, cx: 80, cy: 170.5, radius: 2.2, rgb: (0.90, 0.90, 0.88), angle: 0.0, elongation: 1.2)
        ]
        for s in specs { paintSpeck(onto: &dirty, mask: &trueMask, w: w, h: h, spec: s) }
        return TestCase(
            name: "near_edge_1px",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (126, 110)
        )
    }

    private static func makeOpticalHaloUSMCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let v = 0.44 + 0.14 * (Float(x) / Float(w)) - 0.06 * (Float(y) / Float(h))
            return (v * 0.96, v, v * 1.05)
        }
        addGaussianNoise(&clean, sigma: 0.0010, seed: 606)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        // Paint dust with optical PSF wing + subtle USM dark ring in ground truth,
        // while supplying -1px eroded tight candidates to test HaloRefiner precision.
        let centers: [(Float, Float, Float, (Float, Float, Float))] = [
            (85, 92, 3.2, (0.92, 0.91, 0.89)),
            (142, 128, 3.8, (0.94, 0.93, 0.92)),
            (175, 168, 2.8, (0.06, 0.06, 0.06))
        ]
        for (cx, cy, rad, col) in centers {
            let maxR = Int(ceilf(rad + 4))
            for y in max(0, Int(cy) - maxR)...min(h - 1, Int(cy) + maxR) {
                for x in max(0, Int(cx) - maxR)...min(w - 1, Int(cx) + maxR) {
                    let d = hypotf(Float(x) - cx, Float(y) - cy)
                    let coreA = 1.0 / (1.0 + expf((d - rad) * 3.0))
                    // Subtle optical wing + slight USM opposite overshoot around rad+0.8
                    let ringW = 0.18 * expf(-powf(d - (rad + 0.9), 2.0) / 1.1)
                    let base = (y * w + x) * 3
                    let signBias: Float = col.0 > 0.5 ? -ringW * 0.25 : ringW * 0.25
                    dirty[base] = min(max(dirty[base] * (1 - coreA) + col.0 * coreA + signBias, 0), 1)
                    dirty[base + 1] = min(max(dirty[base + 1] * (1 - coreA) + col.1 * coreA + signBias, 0), 1)
                    dirty[base + 2] = min(max(dirty[base + 2] * (1 - coreA) + col.2 * coreA + signBias, 0), 1)
                    if coreA >= 0.05 || ringW >= 0.08 {
                        trueMask.set(x, y, true)
                    }
                }
            }
        }
        let tightMask = erodeMaskByOne(trueMask)
        return TestCase(
            name: "optical_halo_usm",
            profile: .metal,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: tightMask),
            trueMask: trueMask,
            stripCenter: (142, 128)
        )
    }

    private static func makeCurvedHairCase() -> TestCase {
        let w = 256, h = 256
        var rng = SplitMix64(seed: 707)
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            // Brushed satin texture along 12 deg
            let u = Float(x) * cosf(0.21) + Float(y) * sinf(0.21)
            let v = -Float(x) * sinf(0.21) + Float(y) * cosf(0.21)
            let brush = 0.022 * sinf(v * 1.45) + 0.010 * sinf(v * 3.1 + 0.7) + 0.003 * sinf(u * 0.15)
            let base = 0.38 + 0.18 * (Float(x) / Float(w)) + brush
            return (base * 0.99, base, base * 1.02)
        }
        addGaussianNoise(&clean, sigma: 0.0018, seed: 708)
        _ = rng.nextUInt64()
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: w, h: h, p0: (64, 96), p1: (128, 72), p2: (188, 128), halfWidth: 0.95, rgb: (0.90, 0.89, 0.86))
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: w, h: h, p0: (78, 180), p1: (132, 134), p2: (192, 168), halfWidth: 0.85, rgb: (0.06, 0.06, 0.07))
        return TestCase(
            name: "curved_hair",
            profile: .brushedMetal,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask, defaultType: .hairOrLint),
            trueMask: trueMask,
            stripCenter: (130, 120)
        )
    }

    private static func makeHairWithShadowCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let v = 0.48 + 0.16 * (Float(x) / Float(w)) - 0.06 * (Float(y) / Float(h))
            return (v * 1.02, v, v * 0.96)
        }
        addGaussianNoise(&clean, sigma: 0.0012, seed: 801)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        var coreOnlyMask = BitMask(width: w, height: h)
        // Soft parallel drop shadow slightly below/right of the bright filament
        paintCurvedHair(
            onto: &dirty, mask: &trueMask, w: w, h: h,
            p0: (56, 134), p1: (128, 92), p2: (198, 140),
            halfWidth: 1.5, rgb: (0.14, 0.14, 0.15), opacity: 0.42
        )
        // Main bright hair filament (candidate mask knows only this core)
        paintCurvedHair(
            onto: &dirty, mask: &coreOnlyMask, w: w, h: h,
            p0: (54, 131), p1: (126, 89), p2: (196, 137),
            halfWidth: 1.0, rgb: (0.93, 0.92, 0.90), opacity: 0.92
        )
        trueMask.union(coreOnlyMask)
        return TestCase(
            name: "hair_with_shadow",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: coreOnlyMask, defaultType: .hairOrLint),
            trueMask: trueMask,
            stripCenter: (126, 94)
        )
    }

    private static func makeHairLongCurvedFDMCase() -> TestCase {
        let w = 256, h = 256
        let ang: Float = 28.0 * .pi / 180.0
        let ca = cosf(ang), sa = sinf(ang)
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let coord = Float(x) * (-sa) + Float(y) * ca
            let ridge = 0.055 * sinf(coord / 5.8 * 2.0 * .pi)
            let v = 0.22 + 0.24 * (Float(x) / Float(w)) + ridge
            return (v * 0.98, v, v * 1.03)
        }
        addGaussianNoise(&clean, sigma: 0.0018, seed: 802)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        paintCurvedHair(
            onto: &dirty, mask: &trueMask, w: w, h: h,
            p0: (32, 168), p1: (128, 62), p2: (224, 156),
            halfWidth: 1.0, rgb: (0.90, 0.89, 0.87), opacity: 0.90
        )
        return TestCase(
            name: "hair_long_curved_fdm",
            profile: .fdmPrint,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask, defaultType: .hairOrLint),
            trueMask: trueMask,
            stripCenter: (128, 108)
        )
    }

    private static func makeHairDefocusedWideCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let brush = 0.015 * sinf(Float(y) * 1.1)
            let v = 0.34 + 0.14 * (Float(x) / Float(w)) + brush
            return (v * 1.01, v, v * 0.98)
        }
        addGaussianNoise(&clean, sigma: 0.0015, seed: 803)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        paintCurvedHair(
            onto: &dirty, mask: &trueMask, w: w, h: h,
            p0: (58, 165), p1: (128, 112), p2: (196, 138),
            halfWidth: 3.4, rgb: (0.86, 0.85, 0.84), opacity: 0.62
        )
        return TestCase(
            name: "hair_defocused_wide",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask, defaultType: .hairOrLint),
            trueMask: trueMask,
            stripCenter: (128, 128)
        )
    }

    private static func gaussianBlurRGB(_ img: [Float], w: Int, h: Int, sigma: Float) -> [Float] {
        guard sigma > 0.25 else { return img }
        let rad = max(1, Int(ceilf(sigma * 3.0)))
        var kern = [Float](repeating: 0, count: rad * 2 + 1)
        var kSum: Float = 0
        for i in -rad...rad {
            let v = expf(-0.5 * Float(i * i) / (sigma * sigma))
            kern[i + rad] = v
            kSum += v
        }
        for i in kern.indices { kern[i] /= kSum }

        var tmp = [Float](repeating: 0, count: img.count)
        for y in 0..<h {
            for x in 0..<w {
                var sr: Float = 0, sg: Float = 0, sb: Float = 0
                for k in -rad...rad {
                    let sx = min(max(x + k, 0), w - 1)
                    let wt = kern[k + rad]
                    let idx = (y * w + sx) * 3
                    sr += wt * img[idx]
                    sg += wt * img[idx + 1]
                    sb += wt * img[idx + 2]
                }
                let outIdx = (y * w + x) * 3
                tmp[outIdx] = sr
                tmp[outIdx + 1] = sg
                tmp[outIdx + 2] = sb
            }
        }
        var out = [Float](repeating: 0, count: img.count)
        for y in 0..<h {
            for x in 0..<w {
                var sr: Float = 0, sg: Float = 0, sb: Float = 0
                for k in -rad...rad {
                    let sy = min(max(y + k, 0), h - 1)
                    let wt = kern[k + rad]
                    let idx = (sy * w + x) * 3
                    sr += wt * tmp[idx]
                    sg += wt * tmp[idx + 1]
                    sb += wt * tmp[idx + 2]
                }
                let outIdx = (y * w + x) * 3
                out[outIdx] = sr
                out[outIdx + 1] = sg
                out[outIdx + 2] = sb
            }
        }
        return out
    }

    private static func paintOpticalDefocusedSpeck(
        onto img: inout [Float],
        trueMask: inout BitMask,
        coreMask: inout BitMask,
        w: Int,
        h: Int,
        cx: Float,
        cy: Float,
        coreRadius: Float,
        psfSigma: Float,
        rgb: (Float, Float, Float),
        peakOpacity: Float = 0.88,
        elongation: Float = 1.25,
        angle: Float = 0.35
    ) {
        let effSigma = max(1.0, hypotf(coreRadius * 0.55, psfSigma))
        let pad = Int(ceilf(effSigma * 3.5 + coreRadius)) + 2
        let x0 = max(0, Int(floorf(cx)) - pad)
        let x1 = min(w - 1, Int(ceilf(cx)) + pad)
        let y0 = max(0, Int(floorf(cy)) - pad)
        let y1 = min(h - 1, Int(ceilf(cy)) + pad)
        let ca = cosf(angle), sa = sinf(angle)

        for y in y0...y1 {
            for x in x0...x1 {
                let dx = Float(x) - cx
                let dy = Float(y) - cy
                let u = dx * ca + dy * sa
                let v = (-dx * sa + dy * ca) * elongation
                let dist = hypotf(u, v)
                let sigmaLocal = effSigma
                let a = peakOpacity * expf(-0.5 * (dist * dist) / (sigmaLocal * sigmaLocal))
                guard a > 0.004 else { continue }
                let base = (y * w + x) * 3
                img[base] = img[base] * (1 - a) + rgb.0 * a
                img[base + 1] = img[base + 1] * (1 - a) + rgb.1 * a
                img[base + 2] = img[base + 2] * (1 - a) + rgb.2 * a
                if a >= 0.03 {
                    trueMask.set(x, y, true)
                }
                if a >= peakOpacity * 0.42 {
                    coreMask.set(x, y, true)
                }
            }
        }
    }

    private static func paintSemiTransparentSmudge(
        onto img: inout [Float],
        trueMask: inout BitMask,
        coreMask: inout BitMask,
        w: Int,
        h: Int,
        cx: Float,
        cy: Float,
        radiusX: Float,
        radiusY: Float,
        angle: Float,
        opacity: Float,
        stainRGB: (Float, Float, Float)
    ) {
        let maxR = Int(ceilf(max(radiusX, radiusY) * 2.1)) + 3
        let x0 = max(0, Int(floorf(cx)) - maxR)
        let x1 = min(w - 1, Int(ceilf(cx)) + maxR)
        let y0 = max(0, Int(floorf(cy)) - maxR)
        let y1 = min(h - 1, Int(ceilf(cy)) + maxR)
        let ca = cosf(angle), sa = sinf(angle)

        for y in y0...y1 {
            for x in x0...x1 {
                let dx = Float(x) - cx
                let dy = Float(y) - cy
                let u = (dx * ca + dy * sa) / max(2.0, radiusX)
                let v = (-dx * sa + dy * ca) / max(2.0, radiusY)
                let r2 = u * u + v * v
                let a = opacity * expf(-1.35 * r2)
                guard a > 0.004 else { continue }
                let base = (y * w + x) * 3
                img[base] = img[base] * (1 - a) + stainRGB.0 * a
                img[base + 1] = img[base + 1] * (1 - a) + stainRGB.1 * a
                img[base + 2] = img[base + 2] * (1 - a) + stainRGB.2 * a
                if a >= opacity * 0.05 {
                    trueMask.set(x, y, true)
                }
                if a >= opacity * 0.35 {
                    coreMask.set(x, y, true)
                }
            }
        }
    }

    private static func makeSlightDefocusDustSmoothCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let nx = Float(x) / Float(w - 1)
            let ny = Float(y) / Float(h - 1)
            let v = 0.22 + 0.44 * (0.60 * nx + 0.40 * ny) + 0.03 * sinf(nx * 3.0)
            return (v * 1.02, v, v * 0.97)
        }
        addGaussianNoise(&clean, sigma: 0.0016, seed: 901)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        var coreMask = BitMask(width: w, height: h)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 74, cy: 78, coreRadius: 2.0, psfSigma: 1.6, rgb: (0.91, 0.90, 0.88), peakOpacity: 0.72)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 132, cy: 120, coreRadius: 2.5, psfSigma: 2.2, rgb: (0.06, 0.06, 0.07), peakOpacity: 0.70, elongation: 1.2)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 184, cy: 88, coreRadius: 2.4, psfSigma: 2.8, rgb: (0.93, 0.92, 0.90), peakOpacity: 0.65)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 108, cy: 182, coreRadius: 2.8, psfSigma: 3.2, rgb: (0.08, 0.07, 0.07), peakOpacity: 0.62)
        return TestCase(
            name: "slight_defocus_dust_smooth",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: coreMask),
            trueMask: trueMask,
            stripCenter: (132, 120)
        )
    }

    private static func makeSlightDefocusDustFDMCase() -> TestCase {
        let w = 256, h = 256
        let ang: Float = 22.0 * .pi / 180.0
        let ca = cosf(ang), sa = sinf(ang)
        let sharpClean = makeFloatCanvas(width: w, height: h) { x, y in
            let coord = Float(x) * (-sa) + Float(y) * ca
            let ridge = 0.052 * sinf(coord / 6.0 * 2.0 * .pi) + 0.014 * sinf(coord / 3.0 * 2.0 * .pi)
            let base = 0.24 + 0.16 * (Float(x) / Float(w)) + ridge
            return (base * 0.98, base, base * 1.03)
        }
        var clean = gaussianBlurRGB(sharpClean, w: w, h: h, sigma: 1.55)
        addGaussianNoise(&clean, sigma: 0.0018, seed: 902)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        var coreMask = BitMask(width: w, height: h)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 88, cy: 92, coreRadius: 2.2, psfSigma: 1.8, rgb: (0.90, 0.89, 0.87), peakOpacity: 0.72)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 142, cy: 132, coreRadius: 2.6, psfSigma: 2.4, rgb: (0.92, 0.91, 0.89), peakOpacity: 0.68)
        paintOpticalDefocusedSpeck(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 176, cy: 176, coreRadius: 2.2, psfSigma: 2.1, rgb: (0.04, 0.04, 0.05), peakOpacity: 0.70)
        return TestCase(
            name: "slight_defocus_dust_fdm",
            profile: .fdmDark,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: coreMask),
            trueMask: trueMask,
            stripCenter: (142, 132)
        )
    }

    private static func makeSmudgeTexturedCase() -> TestCase {
        let w = 256, h = 256
        var rng = SplitMix64(seed: 903)
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let nx = Float(x) / Float(w)
            let ny = Float(y) / Float(h)
            let bead = 0.020 * sinf(Float(x) * 0.78) * cosf(Float(y) * 0.82)
                + 0.012 * sinf(Float(y) * 1.15 + 0.4)
                + 0.008 * rng.nextGaussian()
            let base = 0.42 + 0.14 * nx - 0.08 * ny + bead
            return (base * 1.01, base, base * 0.98)
        }
        addGaussianNoise(&clean, sigma: 0.0014, seed: 904)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        var coreMask = BitMask(width: w, height: h)
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 78, cy: 84, radiusX: 16, radiusY: 13, angle: 0.3, opacity: 0.14, stainRGB: (0.08, 0.07, 0.06))
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 146, cy: 136, radiusX: 20, radiusY: 15, angle: -0.4, opacity: 0.13, stainRGB: (0.14, 0.10, 0.05))
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 184, cy: 76, radiusX: 14, radiusY: 12, angle: 0.7, opacity: 0.12, stainRGB: (0.90, 0.90, 0.88))
        return TestCase(
            name: "smudge_semi_transparent_textured",
            profile: .mattePlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: coreMask, defaultType: .smudge),
            trueMask: trueMask,
            stripCenter: (146, 136)
        )
    }

    private static func makeSmudgeSmoothCase() -> TestCase {
        let w = 256, h = 256
        var clean = makeFloatCanvas(width: w, height: h) { x, y in
            let nx = Float(x) / Float(w)
            let ny = Float(y) / Float(h)
            let base = 0.50 + 0.16 * (0.7 * nx - 0.3 * ny)
            return (base * 0.97, base, base * 1.04)
        }
        addGaussianNoise(&clean, sigma: 0.0010, seed: 905)
        var dirty = clean
        var trueMask = BitMask(width: w, height: h)
        var coreMask = BitMask(width: w, height: h)
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 82, cy: 86, radiusX: 18, radiusY: 14, angle: 0.2, opacity: 0.12, stainRGB: (0.10, 0.09, 0.08))
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 148, cy: 138, radiusX: 21, radiusY: 16, angle: 0.6, opacity: 0.11, stainRGB: (0.86, 0.85, 0.82))
        paintSemiTransparentSmudge(onto: &dirty, trueMask: &trueMask, coreMask: &coreMask, w: w, h: h, cx: 178, cy: 82, radiusX: 15, radiusY: 13, angle: -0.3, opacity: 0.10, stainRGB: (0.20, 0.14, 0.10))
        return TestCase(
            name: "smudge_semi_transparent_smooth",
            profile: .glossyPlastic,
            clean: makeBuffer16(width: w, height: h, floatRGB: clean),
            dirty: makeBuffer16(width: w, height: h, floatRGB: dirty),
            candidates: buildCandidates(from: coreMask, defaultType: .smudge),
            trueMask: trueMask,
            stripCenter: (148, 138)
        )
    }

    private static func makeRealMacroCase(dir: URL) throws -> TestCase? {
        let urls = collectImageURLs(in: dir)
        guard let sampleURL = urls.first(where: { $0.lastPathComponent.hasSuffix(".jpg") || $0.lastPathComponent.hasSuffix(".png") }) ?? urls.first else {
            return nil
        }
        let full = try PrecisionImageIO.load(url: sampleURL)
        let cropW = min(256, full.width)
        let cropH = min(256, full.height)
        guard cropW >= 64 && cropH >= 64 else { return nil }
        let ox = max(0, (full.width - cropW) / 2)
        let oy = max(0, (full.height - cropH) / 2)
        let roi = full.extractFloat32ROI(rect: PixelRect(x: ox, y: oy, width: cropW, height: cropH))
        var clean = [Float](repeating: 0, count: cropW * cropH * 3)
        for i in 0..<(cropW * cropH) {
            clean[i * 3] = roi.red[i]
            clean[i * 3 + 1] = roi.green[i]
            clean[i * 3 + 2] = roi.blue[i]
        }
        var dirty = clean
        var trueMask = BitMask(width: cropW, height: cropH)
        let cx = Float(cropW) * 0.5
        let cy = Float(cropH) * 0.5
        paintSpeck(onto: &dirty, mask: &trueMask, w: cropW, h: cropH, spec: .init(type: .brightDust, cx: cx - 35, cy: cy - 28, radius: 2.8, rgb: (0.91, 0.90, 0.88), angle: 0.3, elongation: 1.4))
        paintSpeck(onto: &dirty, mask: &trueMask, w: cropW, h: cropH, spec: .init(type: .darkDust, cx: cx + 28, cy: cy - 12, radius: 3.1, rgb: (0.05, 0.05, 0.05), angle: 0.9, elongation: 1.5))
        paintCurvedHair(onto: &dirty, mask: &trueMask, w: cropW, h: cropH, p0: (cx - 42, cy + 20), p1: (cx + 4, cy + 44), p2: (cx + 46, cy + 16), halfWidth: 0.9, rgb: (0.87, 0.86, 0.84))
        return TestCase(
            name: "real_macro_patches",
            profile: .complexTexture,
            clean: makeBuffer16(width: cropW, height: cropH, floatRGB: clean),
            dirty: makeBuffer16(width: cropW, height: cropH, floatRGB: dirty),
            candidates: buildCandidates(from: trueMask),
            trueMask: trueMask,
            stripCenter: (Int(cx), Int(cy))
        )
    }

    // MARK: - Collateral & Clean-Ring Metrics

    private static func computeCollateralAndRingPSNR(
        clean: ImageBuffer16,
        dirty: ImageBuffer16,
        restored: ImageBuffer16,
        trueMask: BitMask,
        changedMask: BitMask
    ) -> (collateralRatio: Double, cleanRingPSNR: Double, cleanRingDiffPixels: Int, trueCleanCollateralRatio: Double, trueCleanRingPSNR: Double) {
        let w = clean.width, h = clean.height
        let trueDilated = MaskProcessor.dilateMask(trueMask, radius: 3)

        var collateralCount = 0
        var ringCount = 0
        var ringDiffPixels = 0
        var ringSqErr = 0.0

        var trueCleanCollateralCount = 0
        var trueCleanRingCount = 0
        var trueCleanRingSqErr = 0.0
        let tailThresh: Int32 = 132 // ~0.002 norm optical tail threshold separating dirty wing from clean background

        for y in 0..<h {
            for x in 0..<w {
                let isTrue = trueMask[x, y]
                let isChanged = changedMask[x, y]
                let base = (y * w + x) * 3
                var isDirtyTail = false
                if !isTrue {
                    let maxDirtyDiff = max(
                        abs(Int32(dirty.pixels[base]) - Int32(clean.pixels[base])),
                        max(
                            abs(Int32(dirty.pixels[base + 1]) - Int32(clean.pixels[base + 1])),
                            abs(Int32(dirty.pixels[base + 2]) - Int32(clean.pixels[base + 2]))
                        )
                    )
                    isDirtyTail = maxDirtyDiff > tailThresh
                }

                if isChanged && !isTrue {
                    collateralCount += 1
                    if !isDirtyTail {
                        trueCleanCollateralCount += 1
                    }
                }
                if !isTrue && trueDilated[x, y] {
                    ringCount += 1
                    var changed = false
                    for c in 0..<3 {
                        let d = Double(restored.pixels[base + c]) - Double(clean.pixels[base + c])
                        if d != 0 { changed = true }
                        ringSqErr += d * d
                        if !isDirtyTail {
                            trueCleanRingSqErr += d * d
                        }
                    }
                    if changed { ringDiffPixels += 1 }
                    if !isDirtyTail { trueCleanRingCount += 1 }
                }
            }
        }

        let collateralRatio = Double(collateralCount) / Double(max(1, trueMask.setPixelCount))
        let mse = ringCount > 0 ? ringSqErr / Double(ringCount * 3) : 0.0
        let ringPSNR = mse > 1e-12 ? 20.0 * log10(65535.0 / sqrt(mse)) : 99.0

        let trueCleanCollatRatio = Double(trueCleanCollateralCount) / Double(max(1, trueMask.setPixelCount))
        let trueCleanMse = trueCleanRingCount > 0 ? trueCleanRingSqErr / Double(trueCleanRingCount * 3) : 0.0
        let trueCleanRingPSNR = trueCleanMse > 1e-12 ? 20.0 * log10(65535.0 / sqrt(trueCleanMse)) : 99.0
        return (collateralRatio, ringPSNR, ringDiffPixels, trueCleanCollatRatio, trueCleanRingPSNR)
    }

    // MARK: - Visual 400% Inspection Strips

    private static func writeComparisonStrip(
        clean: ImageBuffer16,
        dirty: ImageBuffer16,
        restored: ImageBuffer16,
        center: (Int, Int),
        to url: URL
    ) throws {
        let cropSize = 64
        let zoom = 4
        let tile = cropSize * zoom
        let ox = min(max(0, center.0 - cropSize / 2), max(0, clean.width - cropSize))
        let oy = min(max(0, center.1 - cropSize / 2), max(0, clean.height - cropSize))
        let outW = tile * 4 + 6 // 4 panels with 2px dividers
        let outH = tile
        var rgb = [UInt8](repeating: 32, count: outW * outH * 3)

        func blitPanel(panelIdx: Int, src: ImageBuffer16?, diffAgainst: ImageBuffer16?) {
            let xOff = panelIdx * (tile + 2)
            for py in 0..<cropSize {
                for px in 0..<cropSize {
                    let base = ((oy + py) * clean.width + (ox + px)) * 3
                    let r8: UInt8
                    let g8: UInt8
                    let b8: UInt8
                    if let diffAgainst {
                        let dr = min(255, Int(abs(Int32(restored.pixels[base]) - Int32(diffAgainst.pixels[base])) >> 8) * 10)
                        let dg = min(255, Int(abs(Int32(restored.pixels[base + 1]) - Int32(diffAgainst.pixels[base + 1])) >> 8) * 10)
                        let db = min(255, Int(abs(Int32(restored.pixels[base + 2]) - Int32(diffAgainst.pixels[base + 2])) >> 8) * 10)
                        let mag = max(dr, max(dg, db))
                        r8 = UInt8(min(255, mag))
                        g8 = UInt8(min(255, (dr + dg + db) / 4))
                        b8 = UInt8(min(255, max(0, 40 - mag / 3)))
                    } else if let s = src {
                        r8 = UInt8(s.pixels[base] >> 8)
                        g8 = UInt8(s.pixels[base + 1] >> 8)
                        b8 = UInt8(s.pixels[base + 2] >> 8)
                    } else {
                        r8 = 0; g8 = 0; b8 = 0
                    }
                    for zy in 0..<zoom {
                        let oyOut = py * zoom + zy
                        let rowBase = oyOut * outW
                        for zx in 0..<zoom {
                            let idx = (rowBase + xOff + px * zoom + zx) * 3
                            rgb[idx] = r8
                            rgb[idx + 1] = g8
                            rgb[idx + 2] = b8
                        }
                    }
                }
            }
        }

        blitPanel(panelIdx: 0, src: clean, diffAgainst: nil)
        blitPanel(panelIdx: 1, src: dirty, diffAgainst: nil)
        blitPanel(panelIdx: 2, src: restored, diffAgainst: nil)
        blitPanel(panelIdx: 3, src: nil, diffAgainst: clean)

        var rgba = [UInt8](repeating: 255, count: outW * outH * 4)
        for i in 0..<(outW * outH) {
            rgba[i * 4] = rgb[i * 3]
            rgba[i * 4 + 1] = rgb[i * 3 + 1]
            rgba[i * 4 + 2] = rgb[i * 3 + 2]
        }
        let data = Data(rgba) as CFData
        guard let provider = CGDataProvider(data: data),
              let cg = CGImage(
                width: outW,
                height: outH,
                bitsPerComponent: 8,
                bitsPerPixel: 32,
                bytesPerRow: outW * 4,
                space: srgbCS,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: false,
                intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            return
        }
        CGImageDestinationAddImage(dest, cg, nil)
        CGImageDestinationFinalize(dest)
    }
}
