# DustGone Project State & Readiness Assessment

**Version:** `0.7.0` | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6 Release (`230 MB` `.app` bundle)

---

## 1. Readiness Criteria Checklist

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` + 12/24/45/60 MP `clean` (`bits=16`, `iccMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffs == 0` across `Real-Macro-Holdout` (5×24 MP), `eval_v1` (18), `test_v2` (24), 12/24/45/60 MP TIFFs, and GUI test |
| **`93.1%` ANE `DustSegANE` (`ConvNeXt_Small_UNet`)** | Bundled `[1,6,512,512] -> [1,4,512,512]` FP16 `MLProgram` (`107.8 MB`, zero BatchNorm) active on ANE | **PASS** | `dustgone doctor`: **`637/684` ops (`93.1%`) ANE**, `47` GPU, **`0` CPU**; `weight.bin` SHA-256 `cab5403c...` |
| **Unseen Real Studio Macro Improvement (`v0.6.0` vs `v0.5.1`)** | Substantial real-photo dust & hair recall lift while cutting forbidden structural FPs | **PASS** | `Real-Macro-Holdout` (5×24 MP): Dust Recall **`5.8×`** (`0.0476 → 0.2762`), Hair Recall **`0.0 → 0.1304`**, ObjP **`0.1351 → 0.2066`**, ForbidFP **`-19.6%`** (`11,933 → 9,589 px`), `outDiffs=0` |
| **Daily Zero-Fuss UX (`Phase 4`)** | `< 50 ms` slider/toggle rethreshold (`QuantizedProbabilityCache` `4 B/px`), pure-Swift `SessionCalibrationAdapter` (`< 15 ms`), single-click bidirectional hair trace | **PASS** | `V060DailyUXTests` (`4/4` PASS: `4 B/px`, `< 50 ms` cache, `9 ms` logistic calibration round-trip, single-click geodesic trace) |
| **LaMa vs Classical 16-Bit A/B/C (`Phase 5`)** | Evidence-driven choice on 16-bit restoration quality, Peak RAM, speed, and bundle size | **PASS** | Classical outperforms forced `LaMaFP32` on 16-bit PSNR (`12.00 vs 11.90 dB` `eval_v1`; `15.77 vs 15.65 dB` `test_v2`), `1.5×` faster, `1.1 GB` less Peak RSS; `LaMaFP32` kept optional |
| **macOS 27.2.1 Non-Blocking `HSplitView` Inspector & Canvas** | `idleUpdateNSViewCount == 0`, strict `NSThemeFrame.hitTest` & real `NSEvent` clicks inside `WindowGroup` | **PASS** | `--gui-functional-test`: `passed=true` (`23/24` hitTested, `0` errors); `--verify-windowgroup-inspector`: `passed=true` (`23` hitTested, `0` errors) |
| **GUI Screenshots & Localization** | Crisp Retina screenshots in Light EN, Dark EN, Light RU, Dark RU, Split, and 200% Zoom using public CC0 imagery | **PASS** | 6 freshly captured PNGs in `docs/screenshots/` (`ANE 93.1%`, `Calibrate for Series / Подстроить под серию` visible, `plutil -lint` OK) |
| **Zero Clean-Neighbor Collateral & Restoration (`v0.7.0`)** | `FrequencySelectiveInpainter` (2D FFT FSR), `PoissonBlender.seamlessHeal`, single-pass `HaloRefiner`, zero outer-feather bloat | **PASS** | `bench-restore` (`adaptive`): **`46.21 dB`** (`+0.60 dB` vs `v0.6.0`), Collateral **`7.1×` lower** (`1.763 → 0.248`), `TrueCleanCollat=0.027`, `TrueCleanRingPSNR=70.85 dB`, `OutDiff=0` |
| **Resolution Scaling & Idle Footprint (`12–60 MP`)** | Bounded Peak RAM `<= 3.5 GB`, idle physical footprint `< 150 MB`, ICC & 16-bit preserved, `0` outside diffs | **PASS** | `24 MP` RSS **`1,740.1 MB`** (`2.11 GiB` peak footprint); `60 MP` RSS **`2,080.8 MB`** (`2.33 GiB` peak footprint); `outDiffs=0` |
| **Memory Leak Checks (`Release dustgone`)** | `0` leaks with `/usr/bin/leaks --atExit` on Release CLI | **PASS** | `/usr/bin/leaks --atExit`: **`0 leaks for 0 total leaked bytes`** (`133,647` nodes, `1.2G` phys / `2.1G` peak) |
| **Full Unit & Integration Test Suite** | `swift test -j 2 --parallel --num-workers 2` clean pass | **PASS** | **`60/60`** tests pass across 10 suites (`0` failures) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines requires Developer ID signing + notarization (`notarytool`) or local clearance in Privacy & Security.

---

## 3. Honest Limitations & Known Trade-Offs

1. **Unseen Real Macro Holdout Trade-Offs (24 MP FDM + Beveled Plastic):**
   - Upgrading to `ConvNeXt_Small_UNet` + diagonal Zhang-Suen tolerance + macro-bevel invariants improved real-macro dust recall **`5.8×`** (`0.0476 → 0.2762`) and hair recall (`0.0 → 0.1304`) while cutting forbidden-geometry FPs (`11,933 → 9,589 px`). Remaining hairline segments near sharp bevel contrast transitions or dense chamfer fillets can still require a single click with the updated bidirectional `Hair Trace` (`L`) or exclusion via `Protect Brush` (`P`).
2. **Macro Anomaly Filtering vs Dust Focus on Industrial Datasets:**
   - Because `v0.6.0` applies a diagonal-span macro-bevel invariant (`area >= 550 && area / hypot(w, h) >= 6.8`) to protect molded seams and wall rims on product photos, large structural anomalies (`> 550 px` cracked capsules or missing hardware parts in `VisA`/`MVTec`) are intentionally filtered, reducing pixel F1 on industrial anomaly benchmarks while protecting real studio casings.
3. **No Built-in Camera RAW Demosaicing:** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`) rather than raw camera sensor formats (`.CR3`/`.NEF`/`.ARW`/`.IIQ`).
4. **Optional External Core ML Models Not Bundled in Git:**
   - `SAM2_1Tiny` (`apple/coreml-sam2.1-tiny`) is installed separately via `./scripts/install_v3_models.sh`.
   - `LaMaFP32.mlmodelc` is installed optionally via `./scripts/install_optional_lama_coreml.sh` (excluded by default because Phase 5 measured classical 16-bit restoration ahead on PSNR, speed, and RAM).
   - `MicroInpaintANE.mlmodelc` remains excluded from the default `.app` bundle (`PatchMatch v2` is default; `--allow-micro-inpaint` is opt-in only).
5. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
