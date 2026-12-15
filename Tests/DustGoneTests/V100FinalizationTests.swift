import CoreGraphics
@testable import DustGoneCore
import Foundation
import XCTest

final class V100FinalizationTests: XCTestCase {

    // MARK: - 1. Smart Mask-Free Auto Foreground Settings Defaults

    func testSmartAutoForegroundDefaultsOnlyOnAutoMaterialAndZeroVisibleAutoIsolate() {
        let autoSettings = MaterialProfile.autoMaterial.defaultSettings
        XCTAssertTrue(autoSettings.smartAutoForeground, ".autoMaterial should enable silent smartAutoForeground by default")
        XCTAssertFalse(autoSettings.autoIsolateOnOpen)
        XCTAssertFalse(autoSettings.autoIsolateSubject)
        XCTAssertFalse(autoSettings.autoDetectMaterialZones)

        for profile in MaterialProfile.allCases where profile != .autoMaterial {
            let s = profile.defaultSettings
            XCTAssertFalse(s.smartAutoForeground, "\(profile.rawValue) must not enable smartAutoForeground by default")
            XCTAssertFalse(s.autoIsolateOnOpen)
        }
    }

    // MARK: - 2. ImageEditState Schema Version & Legacy Decode

    func testImageEditStateSchemaVersionRoundTripAndLegacyDecode() throws {
        let current = ImageEditState()
        XCTAssertEqual(current.schemaVersion, ImageEditState.currentSchemaVersion)
        XCTAssertEqual(current.schemaVersion, 2)

        let data = try JSONEncoder().encode(current)
        let decoded = try JSONDecoder().decode(ImageEditState.self, from: data)
        XCTAssertEqual(decoded.schemaVersion, 2)
        XCTAssertEqual(decoded.settings.smartAutoForeground, true)

        // Legacy payload without schemaVersion should decode as version 1 so v1.0 discards stale pre-v1.0 disk sessions
        let legacyJSON = """
        {
          "profile": "autoMaterial",
          "mode": "automatic"
        }
        """.data(using: .utf8)!
        let legacy = try JSONDecoder().decode(ImageEditState.self, from: legacyJSON)
        XCTAssertEqual(legacy.schemaVersion, 1)
        XCTAssertLessThan(legacy.schemaVersion, ImageEditState.currentSchemaVersion)
    }

    // MARK: - 3. Mask-Free Auto Session Keeps Zones Empty & Outside-Mask Pixels Bit-Exact

    func testMaskFreeAutoMaterialSessionKeepsZonesEmptyAndZeroOutsideDiffs() async throws {
        // 800x800 frame crosses the 768px threshold for smartAutoForeground internal routing
        let w = 800, h = 800
        var pixels = [UInt16](repeating: 44_000, count: w * h * 3)
        // Paint a centered dark plastic product block [200..<600, 200..<600]
        for y in 200..<600 {
            for x in 200..<600 {
                let idx = (y * w + x) * 3
                pixels[idx] = 12_000
                pixels[idx + 1] = 12_200
                pixels[idx + 2] = 12_400
            }
        }
        // Paint bright dust specks inside the product block
        for (sx, sy) in [(320, 340), (470, 430)] {
            for dy in -2...2 {
                for dx in -2...2 where dx * dx + dy * dy <= 5 {
                    let idx = ((sy + dy) * w + (sx + dx)) * 3
                    pixels[idx] = 56_000
                    pixels[idx + 1] = 56_000
                    pixels[idx + 2] = 56_000
                }
            }
        }

        let buf = ImageBuffer16(
            width: w,
            height: h,
            sourceBitDepth: 16,
            pixels: pixels,
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!
        )
        let session = RetouchSession(buffer: buf, profile: .autoMaterial, mode: .automatic)
        _ = try await session.detect(includeProtectionMaps: false)

        let sessionZones = await session.zones
        XCTAssertTrue(sessionZones.isEmpty, "Mask-free Auto mode must keep user-visible session.zones empty")

        let rest = try await session.restore()
        let work = await session.workingBuffer
        let orig = await session.originalBuffer
        var outsideDiffs = 0
        for y in 0..<h {
            for x in 0..<w where !rest.changedMask[x, y] {
                let b = (y * w + x) * 3
                if work.pixels[b] != orig.pixels[b] ||
                   work.pixels[b + 1] != orig.pixels[b + 1] ||
                   work.pixels[b + 2] != orig.pixels[b + 2] {
                    outsideDiffs += 1
                }
            }
        }
        XCTAssertEqual(outsideDiffs, 0, "Pixels outside changedMask must remain 100% bit-identical")
    }
}
