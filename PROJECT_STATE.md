# DustGone Project State & Readiness Assessment

**Version:** `0.3.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6.0 Release

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` + `eval_v1` / `test_v2` (`allBitDepthMatch=true`, `allICCMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffCount == 0` across `real_fdm_dev`, `real_fdm_holdout`, `web_test`, `eval_v1`, `test_v2`, and GUI functional test |
| **Capture One-Style `Segmentation/` Zones** | Vision ANE `SubjectIsolator`, `MaterialZoneClassifier` (`FDM`/`Plastic`/`Glass` + `Display Digits Protect`), `AutoBrushSelector` (`A`/`P`), optional `SAM2ZoneSegmenter` (`S`) | **PASS** | `V030ZoneAndANETests` + `0` candidates outside subject / inside digit-protect zones on `real_fdm_dev` (5) & `real_fdm_holdout` (4) |
| **94.5% ANE Dense Segmentation (`DustSegANE`)** | Bundled `[1,6,512,512] -> [1,4,512,512]` FP16 U-Net verified active on ANE via `MLComputePlan` | **PASS** | `dustgone doctor`: `DustSegANE.mlmodelc` **`69/73` ops (`94.5%`) ANE** (`0` CPU); `web_test` `ObjPrec 0.027 -> 0.341`, `PixF1 0.028 -> 0.355` (`9.9×` faster) |
| **Real Macro Precision & Speedup (`real_fdm_dev` + `real_fdm_holdout`)** | Eliminate wood-table and LCD-digit false positives on real Canon macro photos | **PASS** | `hybrid` cut wood FPs `7.51M -> 0 px` (dev) & `5.88M -> 3.27K px` (holdout), digit FPs `-99.87%` (`270K -> 344` dev, `214K -> 307` holdout), `7.4×–9.2×` faster (`32–36s -> 3.9–4.4s`) |
| **Scene-Linear Restoration & `DirectionalLayerInpainter`** | Angle-rotated 1D FDM layer-line restoration, `HaloRefiner`, RK2 `DirectionalInpainter`, `PoissonBlender`, `SensorNoiseModel` | **PASS** | `RestorationTests`, `V020UpgradeTests`, `V030ZoneAndANETests` |
| **Resolution Scaling (12–60 MP, `.hybrid` + Auto-Zones)** | 24 MP `< 15s`; clean scaling up to 60 MP | **PASS** | `12 MP: 5.02s` (`1.48 GB`), `24 MP: 10.06s` (`2.17 GB`), `45 MP: 16.29s` (`2.50 GB`), `60 MP: 24.50s` (`2.80 GB`) |
| **Batch Throughput & Cancellation** | 10/20/50 batch stability, flat memory, `0` lingering processes | **PASS** | `50` images in `22.91s` (`0.458 s/img`), flat `732–744 MB` process peak, `0` failed, `0` lingering processes |
| **Memory Leak Checks (24 MP `.hybrid`)** | `0` leaks on 24 MP clean with `DustSegANE` + Vision ANE | **PASS** | `/usr/bin/leaks --atExit`: `0 leaks for 0 total leaked bytes` (`101,985` nodes) |
| **Native macOS GUI & Localization** | SwiftUI + AppKit canvas (`Fit`–`800%`), Light/Dark, EN/RU, Zones card, Auto/Protect brushes (`A`/`P`), `ANE 94.5%` telemetry popover | **PASS** | `--gui-functional-test` (`passed: true` in `27.35 s`), 4 visually verified screenshots in `docs/screenshots/` |
| **CLI & Stdio MCP Server** | `analyze`, `mask`, `clean`, `batch`, `profiles` (10 profiles), `benchmark`, `dump-proposals`, `doctor`, `mcp` | **PASS** | `PipelineAndMemoryTests` + `dustgone doctor` |
| **Full Unit & Integration Test Suite** | `swift test` clean pass (including clean-clone verification) | **PASS** | **`36/36`** tests pass across 6 suites (`0` failures) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines requires Developer ID signing + notarization (`notarytool`) or local clearance in Privacy & Security.

---

## 3. Honest Limitations & Known Trade-Offs

1. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`). Capture One / Lightroom users must export a 16-bit RGB TIFF (`Edit With` or `Process Recipe`) rather than pointing DustGone directly at `.CR3`/`.NEF`/`.ARW`/`.IIQ` RAW files.
2. **Dark-Ground Subtle Hair Recall & Large Occluded Defects (`PixRec` / `hybrid` Trade-Off):**
   - On very dark FDM surfaces or low-contrast out-of-focus hairs (`fdmDark`), `hybrid` intentionally prioritizes ultra-low false positives (`0–3,267 px` wood/digit FPs) over aggressive dark-surface sensitivity, which can leave faint/low-contrast dark hairs for manual Spot Heal (`J`), Hair Trace (`L`), or Auto Mask Brush (`A`) cleanup, or for `classicalPhysics` (`--backend classicalPhysics`) with higher sensitivity.
   - Similarly, on clean-room synthetic datasets (`eval_v1`, `test_v2`), `classicalPhysics` retains higher synthetic recall (`0.772` / `0.710` obj recall vs `0.506` / `0.467` for `hybrid`), while `hybrid` and `denseANE` achieve higher pixel precision (`0.70–0.80`) and dramatically cleaner real-world macro separation.
   - Large occluded multi-ridge defects remain best handled by `LaMaFP32` (`--allow-ml`) or manual brush strokes rather than pure local directional interpolation.
3. **Optional External Core ML Models Not Bundled in Git:**
   - `SAM2_1Tiny` (`apple/coreml-sam2.1-tiny`, ~80 MB compiled) is installed separately via `./scripts/install_v3_models.sh`.
   - `LaMaFP32.mlmodelc` is installed optionally via `./scripts/install_optional_lama_coreml.sh`, and `MicroInpaintFP32.mlmodelc` remains opt-in (`--allow-micro-inpaint`).
4. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
