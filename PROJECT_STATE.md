# DustGone Project State & Readiness Assessment

**Version:** `1.3.0` (`main`, `release/v1.2.0` preserved at `49e4c69dc35d70b9f20d6810a526f8316bad315a`) | **Platform:** macOS 15.0+ (Apple Silicon `arm64`) | **Build:** Swift 6 Release

---

## 0. `v1.3.0` Release Summary (`main`)

| Area | Implemented / Measured Status | Evidence |
| :--- | :--- | :--- |
| **Track A — Ephemeral Sparse 16-Bit Session Cache & Left-Gallery Pre-Cleaning** | Added `Clean Unprocessed (N)` in the left gallery sidebar with per-row badges + cancel bar (`MainWorkspaceView.swift`, `InspectorView.swift` untouched), LZFSE `SparseDelta16` `SessionPreparedCache` (1.5 GB LRU, stale-PID cleanup, deleted on `applicationWillTerminate`), instant preview hydration, and Fast Path 1/2 zero-recompute batch export | `V130BatchCacheAndPerfTests` (`5/5` PASS): bit-identical 16-bit TIFF batch output vs uncached pipeline (`0` outside diffs), cache invalidation & exit cleanup verified; `--gui-functional-test` `editStateSaveRestoreVerified: true` |
| **Track B — Zero-Quality-Loss CPU & Cache Perf Optimizations** | Parallelized `ProtectionMaps`, `HairDetector` scales, `DefectDetector` Top-Hat/Z-scores, `LocalTangentField` blurs, `SpecializedDetectors` blurs (`count >= 65_536`), unsafe-pointer `DustSegANEDetector` channel packing, and row-major `MaterialZoneClassifier.boxBlur` | Same-session 24 MP warm: **`-10.8%`** wall (`10,533.1 → 9,397.2 ms`), **`-12.3%`** engine `total`; Suite B (`5×24 MP`): `15.06 s` mean (`outDiffs=0`); Suite C (`13` CC0): **`200.35 → 175.72 s`** (`-12.3%`), identical `1,922 / 1,811`; Suite A+ 100% bit-exact |
| **Actor Re-entrancy & Manual Edit Serialization** | Added `RetouchSession` checkout gate (`beginWorkingBufferCheckout` / `endWorkingBufferCheckout` + `waitForWorkingBufferReady()`), `isBusy` continuity during cache hydration, and `@MainActor` FIFO serialization in `AppViewModel` | `81/81` XCTest PASS (`15` suites), `/usr/bin/leaks --atExit`: **`0 leaks`**, live `--gui-functional-test`: `passed: true` (`idleUpdateNSViewCount: 0`) & `--verify-windowgroup-inspector`: `passed=true` |

## 0-v1.2. `v1.2.0` Summary (`release/v1.2.0`)

| Area | Implemented / Measured Status | Evidence |
| :--- | :--- | :--- |
| **Track 1 — Parallel & Cache Perf Optimization** | Parallelized `DetectTileContext` 5× (`SpecializedDetectors` LUTs + `localSigma` + `hairMask` + `destripe` + `wth`/`bth` tile work), replaced dynamic `[tIdx]` dict lookups with flat slices, and parallelized O(1) integral `HF` noise & CCL passes with zero quality loss | Same-session 24 MP warm `analyze`: Wall **`18.15 → 12.38 s`** (**`1.47×`**), `fusionAndCCL` **`3,059.0 → 220.1 ms`** (**`13.9×`**); Suite B `fusionAndCCL` **`2,570.6 → 363.3 ms`** (**`7.08×`**), Peak RSS `-123.5 MB` |
| **Track 2 — Curved Dark Hairs & Seam Suppression** | Perpendicular flank persistence check in `ProtectionMaps.computeTextureShield` + isolated `dhMask` curved dark-hair rescue pass + ruler-straight dark-seam/engraving invariant (`isRulerStraightDarkSeam`) | `Suite A+ hybrid long_dark_hair`: **`5/6 → 6/6`**, PixF1 **`0.525 → 0.9136`**, PSNR **`17.47 → 41.84 dB` (`+24.37 dB`)**; `neg_dark_seams_engraving`: **`0` FPs / `0 px`** in both `hybrid` and `classicalPhysics`; `Suite B ForbidFP`: `3,584 → 3,574 px`, `outDiffs = 0` |
| **Track 3 — Out-of-Focus Dust A/B** | Tested `isJointDefocusDust` threshold relaxation and **cleanly reverted** under Adopt-Only-If-Proven gate (`pix_f1 0.7437 vs 0.7462`, `+1 px` holdout FP, `0` recall gain) | Preserved `defocus_dust 17/17 (50.64 dB)` & `defocus_soft 9/9 (53.36 dB)` |
| **Track 4 — Focused Studio UX** | Added reading-order Defect-Jump HUD (`Tab` / `Shift+Tab`, `X` toggle enabled) and one-click `Smudge Spot` (`O`, `MaskProcessor.smartSmudgeSpotMask` -> `SmudgeInpainter` with ROI Undo); `InspectorView.swift` untouched | `--gui-functional-test` (`passed=true`, `idleUpdateNSViewCount=0`) & `--verify-windowgroup-inspector` (`passed=true`); **`76/76` XCTest PASS**; `/usr/bin/leaks` **`0` leaks** |

---

## 1. Readiness Criteria Checklist (`v1.1.0` Baseline + `exp/v1.2`)

| Criterion | Target / Expectation | Verified Status | Evidence |
| :--- | :--- | :---: | :--- |
| **Zero-Error 16-Bit I/O & Color** | 16-bit TIFF/PNG round-trip, ICC byte match (`sRGB`, `Display P3`, `Adobe RGB`, `ProPhoto RGB`), EXIF `1...8` normalization, non-destructive overwrite guard | **PASS** | `ImageIO16BitTests` + 12/24/45/60 MP `clean` (`bits=16`, `iccMatch=true`) |
| **Bit-Exact Background Invariance** | `0` modified pixels outside feathered defect masks (`featherAlpha == 0`) | **PASS** | `outsideMaskDiffs == 0` across `Real-Macro-Holdout` (5×24 MP), `eval_v1` (18), `test_v2` (24), 12/24/45/60 MP TIFFs, and GUI test |
| **`93.1%` ANE `DustSegANE` (`ConvNeXt_Small_UNet`)** | Bundled `[1,6,512,512] -> [1,4,512,512]` FP16 `MLProgram` (`107.8 MB`, zero BatchNorm) active on ANE | **PASS** | `dustgone doctor`: **`637/684` ops (`93.1%`) ANE**, `47` GPU, **`0` CPU**; `weight.bin` SHA-256 `cab5403c...` |
| **Unseen Real Studio Macro Improvement (`v0.6.0` vs `v0.5.1`)** | Substantial real-photo dust & hair recall lift while cutting forbidden structural FPs | **PASS** | `Real-Macro-Holdout` (5×24 MP): Dust Recall **`5.8×`** (`0.0476 → 0.2762`), Hair Recall **`0.0 → 0.1304`**, ObjP **`0.1351 → 0.2066`**, ForbidFP **`-19.6%`** (`11,933 → 9,589 px`), `outDiffs=0` |
| **Daily Zero-Fuss UX (`Phase 4`)** | `< 50 ms` slider/toggle rethreshold (`QuantizedProbabilityCache` `4 B/px`), pure-Swift `SessionCalibrationAdapter` (`< 15 ms`), single-click bidirectional hair trace | **PASS** | `V060DailyUXTests` (`4/4` PASS: `4 B/px`, `< 50 ms` cache, `9 ms` logistic calibration round-trip, single-click geodesic trace) |
| **LaMa vs Classical 16-Bit A/B/C (`Phase 5`)** | Evidence-driven choice on 16-bit restoration quality, Peak RAM, speed, and bundle size | **PASS** | Classical outperforms forced `LaMaFP32` on 16-bit PSNR (`12.00 vs 11.90 dB` `eval_v1`; `15.77 vs 15.65 dB` `test_v2`), `1.5×` faster, `1.1 GB` less Peak RSS; `LaMaFP32` kept optional |
| **macOS `HSplitView` Streamlined Inspector, Overlay Isolation & RU/EN Shortcuts (`v1.0.0`)** | `idleUpdateNSViewCount == 0`, strict `NSThemeFrame.hitTest`, pure unmasked `Split`, viewport-clamped divider `Fit–800%`, zone hide with active zone tool, physical-keycode EN/RU shortcuts | **PASS** | `--gui-functional-test`: `passed=true` (`13/13` hitTested, `0` errors); `--verify-windowgroup-inspector`: `passed=true` (`13` hitTested, `0` errors) |
| **GUI Screenshots & Localization** | Crisp Retina screenshots in Light EN, Dark EN, Light RU, Dark RU, Split, and 200% Zoom using public CC0 imagery | **PASS** | 6 freshly captured PNGs in `docs/screenshots/` (`ANE 93.1%`, `Calibrate for Series / Подстроить под серию` visible, `plutil -lint` OK) |
| **Zero Clean-Neighbor Collateral & Restoration (`v0.7.0`)** | `FrequencySelectiveInpainter` (2D FFT FSR), `PoissonBlender.seamlessHeal`, single-pass `HaloRefiner`, zero outer-feather bloat | **PASS** | `bench-restore` (`adaptive`): **`46.21 dB`** (`+0.60 dB` vs `v0.6.0`), Collateral **`7.1×` lower** (`1.763 → 0.248`), `TrueCleanCollat=0.027`, `TrueCleanRingPSNR=70.85 dB`, `OutDiff=0` |
| **Mask-Free Canvas & Full-Auto Batch Separation (`v0.8.0`)** | Zero auto-masks on interactive GUI open (`autoIsolateOnOpen = false`); inspector `ZoneKind` switching + undo/redo; seamless Full-Auto Batch for untouched frames & CLI `autoMaterial` | **PASS** | `V080HairAndWorkflowTests` (`testAllProfilesDefaultToMaskFreeInteractiveStartup`, `setZoneKind` Undo/Redo, 16-bit full-auto batch) |
| **Shadow-Aware Hair Removal (`v0.8.0`)** | Capture parallel opposite-polarity drop-shadow skirt & bridge collinear fragments (`HairMaskRefiner`) + ribbon synthesis (`RibbonHairInpainter`) across 11 regimes | **PASS** | `bench-restore` (`adaptive`, `0.8.0`): **`45.39 dB`** (vs `43.96`), SSIM **`0.9758`** (vs `0.9148`), `hair_with_shadow` **`21.49 → 36.28 dB`** (`SSIM 0.3027 → 0.9765`), `OutDiff=0` |
| **Mask-Free Smart `Auto (Recommended)` Mode (`v1.0.0`)** | `smartAutoForeground = true` (`sens=0.56, hair=0.72, thr=0.75`) keeps `session.zones` empty while achieving fast internal subject focus & full holdout accuracy | **PASS** | `V100FinalizationTests` (`3/3` PASS); 5-frame holdout `13.9 s/frame`, `visibleZones=0`, `DustR=0.2810` (`59/210`), `HairR=0.0870` (`2/23`), `ForbidFP=5,584` (`exp=1`) |
| **Smudge & Slight-Defocus Upgrade (`v1.1.0`)** | 4-quadrant PSF skirt capture, round defocus classification, pure-Laplace `SmudgeInpainter` (`0` dome overshoot), `2×` grid `detectSmudges` with wood-grain clutter veto | **PASS** | `bench-restore` New-4 **`48.72 dB`** (`+5.90 dB` vs `42.82`); Suite A `hybrid`: `defocus` **`50.64 dB`** (`+5.30 dB`), `smudge` **`8/10`** (`0.80` vs `0.40`, PixF1 `5.0×`); unmasked `mattePlastic` FPs `71 → 1`; Suite C `1,944` vs `1,943` |
| **Resolution Scaling & Idle Footprint (`12–60 MP`)** | Bounded Peak RAM `<= 3.5 GB`, idle physical footprint `< 150 MB`, ICC & 16-bit preserved, `0` outside diffs | **PASS** | Release `1.1.0` CLI: `24 MP` **`1.11 GiB` RSS (`2.08 GiB` peak footprint)**; `60 MP` **`1.57 GiB` RSS (`2.33 GiB` peak footprint)**; `zoneCount=0`, `bits=16`, `outDiffs=0` |
| **Memory Leak Checks (`Release dustgone`)** | `0` leaks with `/usr/bin/leaks --atExit` on Release CLI | **PASS** | `/usr/bin/leaks --atExit` (12 MP): **`0 leaks for 0 total leaked bytes`** (`138,370` nodes, `1.0G` phys / `1.6G` peak) |
| **Full Unit & Integration Test Suite** | `swift test -j 2 --parallel --num-workers 2` clean pass | **PASS** | **`73/73`** tests pass across 13 suites (`0` failures, incl. `V110SmudgeAndDefocusTests`) |

---

## 2. Code Signing & Distribution Status

- **Current Signing Mode:** **Ad-hoc local code signature** (`codesign --force --deep --sign - build/Release/DustGone.app`), verified strictly via `codesign --verify --deep --strict`.
- **Notarization / Developer ID Status:** **Not signed with an Apple Developer ID certificate and not Apple-notarized.**
  - Running on the local build machine works immediately.
  - Distributing the `.app` bundle to other macOS machines requires Developer ID signing + notarization (`notarytool`) or clearing the Gatekeeper quarantine flag (`xattr -cr /Applications/DustGone.app`).
- **Open-Source Split Licensing & GitHub Release Readiness:**
  - Source code (`Sources/`, `Tests/`, `scripts/`), `DustClassifierANE`, and CC0/Public Domain samples are licensed under **Apache-2.0** (`LICENSE`, `NOTICE`); pretrained `DustSegANE v0.6.0` weights are licensed separately under **CC BY-NC-SA 4.0** (`MODEL_LICENSE.md`, `THIRD_PARTY_LICENSES.md`).
  - Added `.github/workflows/macos-ci.yml` (`macos-15`), `CONTRIBUTING.md`, `.github/` issue/PR templates, `scripts/download_models.sh` (with `weight.bin` SHA-256 verification), `scripts/package_release.sh`, `scripts/README.md`, and graceful `XCTSkip` in ANE model tests when `DustSegANE` weights are absent.

---

## 3. Honest Limitations & Known Trade-Offs

1. **Unseen Real Macro Holdout Trade-Offs (24 MP FDM + Beveled Plastic):**
   - Upgrading to `ConvNeXt_Small_UNet` + diagonal Zhang-Suen tolerance + macro-bevel invariants + strict internal `autoMaterial` zone isolation on full-auto frames lifts real-macro dust recall (`0.2762`), cuts forbidden structural FPs by **`65%`** (`9,589 → 3,353 px`), and maintains clean LCD/edge safety. Tightly gated `DustSegANE_v8` fine-tuning (`<= 923 MB` RSS) scored lower on real macro holdout (`DustR=0.081` vs `0.2762`, `HairR=0.000` vs `0.0870`), so the adopt-only-if-better gate retained the proven `v0.6.0` ANE weights (`637/684` ops = `93.1%` ANE). Remaining very faint hairline segments in high-glare bevels can be healed in one click via the upgraded `Hair Trace` (`L`, now shadow-skirt aware).
2. **Macro Anomaly Filtering vs Dust Focus on Industrial Datasets:**
   - Because `v0.6.0` applies a diagonal-span macro-bevel invariant (`area >= 550 && area / hypot(w, h) >= 6.8`) to protect molded seams and wall rims on product photos, large structural anomalies (`> 550 px` cracked capsules or missing hardware parts in `VisA`/`MVTec`) are intentionally filtered, reducing pixel F1 on industrial anomaly benchmarks while protecting real studio casings.
3. **No Built-in Camera RAW Demosaicing (Capture One -> 16-Bit TIFF Recommended):** DustGone operates exclusively on rendered 16-bit/8-bit raster files (`TIFF`, `PNG`, `JPEG`) rather than raw camera sensor formats (`.CR3`/`.NEF`/`.ARW`/`.IIQ`). Theoretical evaluation confirmed that pre-cleaning RAWs and exporting third-party Linear or Bayer DNGs degrades Capture One's proprietary demosaicing, camera ICC color science, highlight recovery, and lens profiles; exporting 16-bit TIFF from Capture One into DustGone remains strictly superior.
4. **Optional External Core ML Models Not Bundled in Git:**
   - `SAM2_1Tiny` (`apple/coreml-sam2.1-tiny`) is installed separately via `./scripts/install_v3_models.sh`.
   - `LaMaFP32.mlmodelc` is installed optionally via `./scripts/install_optional_lama_coreml.sh` (excluded by default because Phase 5 measured classical 16-bit restoration ahead on PSNR, speed, and RAM).
   - `MicroInpaintANE.mlmodelc` remains excluded from the default `.app` bundle (`PatchMatch v2` is default; `--allow-micro-inpaint` is opt-in only).
5. **Energy Telemetry Unmeasured Without `sudo`:** `powermetrics` requires superuser privileges and was not invoked; thermal state remained `.nominal` throughout all benchmarks.
