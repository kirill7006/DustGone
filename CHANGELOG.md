# Changelog

All notable changes to **DustGone** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] - 2026-12-16

Session Sparse 16-bit Delta Cache, Left-Gallery "Clean Unprocessed", Zero-Recompute Batch Export, Zero-Quality-Loss Track B Parallel Optimizations, and Actor Re-entrancy Hardening (`release/v1.2.0` preserved at `49e4c69`).

### Added & Improved

- **Ephemeral Session Prepared Cache & Zero-Recompute Export (`ImageBuffer16.swift`, `SessionPreparedCache.swift`, `RetouchSession.swift`, `BatchQueueManager.swift`, `AppViewModel.swift`, `DustGoneApp.swift`):**
  - Added LZFSE-compressed **Sparse 16-bit Pixel Deltas (`SparseDelta16`)** storing strictly the changed `(R, G, B)` UInt16 pixels inside `changedMask` with exact bit-for-bit restoration and `0` outside-mask pixel diffs.
  - Added `SessionPreparedCache` (ephemeral temp storage deleted on app termination via `AppDelegate.applicationWillTerminate`, stale-PID directory cleanup on launch, bounded `1.5 GB` LRU cap, and automatic invalidation on source file size/mtime or recipe changes).
  - Switching gallery photos and running batch exports (`BatchQueueManager`) use **Fast Path 1** (active in-memory session) or **Fast Path 2** (`SessionPreparedCache` sparse delta hit) to skip redundant `detect()` and `restore()` recomputation while remaining 100% bit-identical to full-pipeline 16-bit TIFF export.
- **Left-Gallery Batch Pre-Cleaning (`MainWorkspaceView.swift`, `AppViewModel.swift`, EN/RU `Localizable.strings`):**
  - Added **`Clean Unprocessed (N)`** / **`Очистить необработанные (N)`** directly above the left gallery list, processing strictly unprepared items sequentially with per-row status badges (`unprepared`, `queued`, `preparing`, `prepared`), inline progress + cancel bar, and `All Ready` / `Все готовы` completion indicator; kept `InspectorView.swift` untouched.
- **Track B Zero-Quality-Loss CPU & Cache Optimizations (`ProtectionMaps.swift`, `HairDetector.swift`, `DefectDetector.swift`, `LocalTangentField.swift`, `DustSegANEDetector.swift`, `MaterialZoneClassifier.swift`, `SpecializedDetectors.swift`):**
  - Parallelized the 4 `ProtectionMaps` shields, `HairDetector` Hessian scales (with deterministic ascending-order merge), `DefectDetector` multi-scale Top-Hat and Z-score passes, `LocalTangentField.computeForDustSegANE` tensor blurs, and `SpecializedDetectors.detectTextureAwareLoGMAD` Gaussian blurs (`count >= 65_536`), rewrote `MaterialZoneClassifier.boxBlur` vertical pass to row-major running column sums, and switched `DustSegANEDetector.buildSixChannelFeatures` to unsafe pointer assembly.
  - Reduced warm 24 MP runtime (`10,533.1 → 9,397.2 ms`, **`-10.8%`** wall / **`-12.3%`** engine `total`) and 13-photo CC0 batch elapsed time (`200.35 → 175.72 s`, **`-12.3%`**) with **100% bit-identical** detection counts and restoration metrics across `Suite A+`, `Suite B Holdout`, and `Suite C`.
- **Stability & Concurrency Hardening (`RetouchSession.swift`, `AppViewModel.swift`):**
  - Added an actor-level `workingBuffer` checkout gate (`beginWorkingBufferCheckout` / `endWorkingBufferCheckout` + `waitForWorkingBufferReady()`) so concurrent calls never observe a transient `0×0` placeholder across `await`, kept `isBusy` active across prepared-cache hydration in `AppViewModel.loadAndProcessItem`, and serialized interactive manual edits/undo/redo/reset on `@MainActor`.
- **Theoretical Investigation — RAW vs Capture One -> 16-Bit TIFF:**
  - Evaluated RAW -> DustGone -> DNG export vs **Capture One -> 16-bit TIFF -> DustGone**: kept RAW demosaicing excluded because exporting third-party Linear or Bayer DNGs forfeits Capture One's proprietary demosaicing, lab-calibrated ICC color science, HDR highlight recovery, and lens profiles.
- **Tests & Verification (`Tests/DustGoneTests/V130BatchCacheAndPerfTests.swift`):**
  - Added 5 unit/integration tests (`SparseDelta16` round-trip, cache lifecycle/invalidation/cleanup, hydrate + zero-recompute batch export bit-equality, deterministic parallel Track B kernels, and concurrent `RetouchSession` re-entrancy stress) — **`81/81` PASS** across 15 suites, `/usr/bin/leaks --atExit` **`0` leaks**, live `--gui-functional-test` (`passed: true`, `editStateSaveRestoreVerified: true`) and `--verify-windowgroup-inspector` (`passed=true`).

## [1.2.0] - 2026-12-16

Performance optimization, long curved dark-hair detection & structural seam filtering, and focused studio UX improvements (`release/v1.1.0` preserved at `f9c80e0`).

### Added & Improved

- **Performance & Memory Optimizations (`DefectDetector.swift`, `DustSegANEDetector.swift`, `MorphologyEngine.swift`, `ProtectionMaps.swift`, `QuantizedProbabilityCache.swift`, `SpecializedDetectors.swift`, `SubjectIsolator.swift`):**
  - Parallelized heavy per-tile computations, vectorized integral noise/CCL passes, added deterministic `QuantizedProbabilityCache`, and eliminated redundant dictionary lookups in hot fusion loops — delivering **`1.47×` warm 24 MP wall speedup** (`18,151.8 → 12,381.1 ms`), **`13.9×` faster `fusionAndCCL`** (`3,059.0 → 220.1 ms`), **`7.08×` faster Suite B `fusionAndCCL`** (`2,570.6 → 363.3 ms`), and **`-123.5 MB` Peak RSS** (`950.2 → 826.7 MB`) on 5×24 MP real macro frames with `0` outside-mask diffs.
- **Long Curved Dark Hairs & Straight Seam Filtering (`ProtectionMaps.swift`, `DefectDetector.swift`, `HairDetector.swift`):**
  - Added `O(1)` weighted fine gradient energy (`eFine`) and perpendicular flank persistence checks (`d = 11, 15, 19`) in `ProtectionMaps.computeTextureShield` so isolated curved dark hairs on smooth matte/glossy surfaces stay unshielded (`< 0.05`) while periodic FDM layer ridges stay shielded.
  - Added isolated `dhMask` Curved Dark-Hair Rescue Pass, extended Hessian scales for `hairSensitivity >= 0.40`, `isRulerStraightDarkSeam` structural seam/groove suppression, and endpoint stub absorption in `finalizeCandidates` — raising `Suite A+ long_dark_hair` from `5/6 (17.47 dB, PixF1 0.525)` to **`6/6 (41.84 dB, PixF1 0.9136)`** while eliminating `neg_dark_seams_engraving` false positives (`3/1,764 px` -> **`0/0 px`** in `hybrid`, `2/3,040 px` -> **`0/0 px`** in `classicalPhysics`) and lowering `Suite B ForbidFP` (`3,584 → 3,574 px`).
  - Restored zero-noise bright compact speck fallback (`role & 2 == 0 || aneProt < 0.35`) in `isUltraCleanCompact` / `isUltraCleanCompactSpeck`.
- **Track 3 Out-of-Focus A/B (Evaluated & Reverted):**
  - Evaluated relaxing `isJointDefocusDust`; measured no recall benefit and `+1 px` `Suite B ForbidFP`, so Track 3 was reverted cleanly under the evidence gate.
- **Studio UX — Defect-Jump Navigation & One-Click Smudge Spot (`MaskProcessor.swift`, `RetouchTypes.swift`, `RetouchSession.swift`, `AppViewModel.swift`, `PhotoCanvasNSView.swift`, `MainWorkspaceView.swift`, `en/ru Localizable.strings`):**
  - Added top-right reading-order defect-jump HUD (`Tab` / `Shift+Tab` previous/next candidate, `X` toggle enabled) with canvas auto-pan/focus (`focusRequestSeq`), keeping `InspectorView.swift` untouched.
  - Added one-click `Smudge Spot` (`drop.halffull`, shortcut `O`, `MaskProcessor.smartSmudgeSpotMask` -> `RetouchSession.applySmartSmudgeSpot` -> `SmudgeInpainter` with ROI Undo/Redo).
- **Tests (`Tests/DustGoneTests/V120HairsDefocusAndUXTests.swift`):**
  - Added 3 unit/integration tests verifying bit-exact parallel detector determinism, curved dark-hair isolation vs periodic FDM ridges + straight seam rejection, and one-click `Smudge Spot` + ROI Undo (`76/76` total unit tests pass; `/usr/bin/leaks`: `0 leaks`; GUI functional & WindowGroup inspector checks passed).

## [1.1.0] - 2026-12-15

Smudge & Slightly-Out-of-Focus Dust Detection and Texture-Preserving Restoration Upgrade (`SmudgeInpainter`, 4-Quadrant `HaloRefiner`, Compact Round-Defocus Routing, Fast `2×` Grid `detectSmudges`, and Verified A/B Gates).

### Added & Improved

- **Frequency-Separated Texture-Preserving `SmudgeInpainter` (`SmudgeInpainter.swift`, `RestorationRouter.swift`):**
  - Added scene-linear `SmudgeInpainter` for `.smudge` regions: reconstructs the low-frequency surface from clean `!mask` pixels using `ROIOps.normalizedGaussianBlur` + **pure Laplace PDE (`useBiharmonicRefinement: false`)** (strictly satisfying the Maximum Principle with zero interior dome overshoot when masks end partway down a haze skirt), recovers zero-dome interior high-frequency micro-texture (`ratioHF`), finishes via `PoissonBlender.seamlessHeal` (`maxIterations: 340`), falls back to `PatchTexture` on opaque blotches, and leaves `!mask` pixels bit-identical (`0` diffs).
  - Expanded `RestorationBenchmarker` (`bench-restore`) from 11 to **15 regimes** adding `slight_defocus_dust_smooth`, `slight_defocus_dust_fdm`, `smudge_semi_transparent_textured`, and `smudge_semi_transparent_smooth`.
- **4-Quadrant Defocus Sigma, Smudge Skirts & Compact Defocus Routing (`HaloRefiner.swift`, `DefectDetector.swift`, `RestorationRouter.swift`):**
  - Added `HaloRefiner.estimateEffectiveDefocusSigma(..., edgeShield:)` with 4-quadrant directional uniformity (`>= 3/4` quads positive) and monotonic skirt decay checks so isotropic defocused PSF specks expand to capture soft skirts (`sizeCap <= 7.0`, edge cutoff `0.22`) while asymmetric macro chamfers stay uninflated (`sigma <= 1.0`).
  - Expanded `HaloRefiner.refineCandidateMask` (`defectType == .smudge`) to sample clean background outside wider smudge skirts (`sizeCap <= 10.0`).
  - Routed `.smudge` to `SmudgeInpainter` and low-HF defocused dust (`effDefSigma >= 1.45 && hfStd < 0.0055`) to `.frequencySelective`.
  - Fixed round slightly-defocused dust (`aspectRatio < 1.65`, `circularity >= 0.55`, `maxSpan <= 15`, `area <= 115`) in `DefectDetector` so circular blurred specks classify as `.brightDust`/`.darkDust` rather than `.hairOrLint` (boosting `defocus_fdm_ridges` `34.0 → 42.8 dB`).
- **Fast `2×` Grid `detectSmudges` & Clutter-Vetoed Hybrid Fusion (`SpecializedDetectors.swift`, `DefectDetector.swift`):**
  - Moved `SpecializedDetectors.detectSmudges` per-pixel filtering, 4-axis bilateral checks, and BFS onto the `2×` downsampled grid (`CIE L*` + `(a*, b*)` against `4×` wide blurs), adding texture/gradient vetoes (`meanTex2x < 0.16`, `meanGradOut <= 0.015`, `meanGradIn <= 1.35 * meanGradOut + 0.014`) and a **per-tile clutter veto** (`<= 6` components and `<= 4%` tile area) so wood-grain and wave backgrounds produce `0` FPs.
  - Tightened `isVerifiedSmudge` / `isVerifiedHybridSmudge` (`smudgeConfirmedVotes >= 60`, shield/texture guards, legacy `area >= 180` floor) — cutting false smudges on unmasked `mattePlastic` 24 MP real macro from `71` (pre-tuning prototype) down to **`1`**.
- **Rejected Hypothesis Documented (Adopt-Only-If-Proven Gate):**
  - Evaluated lowering `SpecializedDetectors.detectDefocusedBokeh` (`sigmaBlur >= 1.35/1.55`, `area <= 900`) on real macro holdout frames; it added `+456..+893 px` false positives on illuminated macro chamfers with no synthetic recall gain (`17/17` already met by ANE + Top-Hat) and was reverted to `v1.0.0` bounds.
- **New Unit Tests (`Tests/DustGoneTests/V110SmudgeAndDefocusTests.swift`):**
  - Added 4 tests verifying `HaloRefiner.estimateEffectiveDefocusSigma` quadrant uniformity, `SmudgeInpainter` zero-dome Laplace + HF texture preservation + opaque fallback, round defocused dust classification (P3 + 16-bit + `0` outside diffs), and end-to-end 16-bit smudge detection/toggle/clutter-veto safety (**`73/73`** total Swift tests pass).

## [1.0.0] - 2026-12-15

Production Finalization Release: Streamlined Studio Inspector & Toolbar, Fixed Mask/Zone Hiding & Zoomed Before/After Split, Layout-Independent RU/EN Shortcuts, and Calibrated Smart Mask-Free `Auto (Recommended)` Mode.

### Added & Fixed

- **Mask/Zone Overlay Hiding & Before/After Split Fixes (`PhotoCanvasNSView.swift`, `MainWorkspaceView.swift`, `AppViewModel.swift`):**
  - Removed forced `|| activeTool.isZoneTool` zone-overlay drawing so hiding zone overlays (`Z` or eye icon) works deterministically at all times; defaulted `showZoneOverlay = false`.
  - Removed zone overlays from `.splitBeforeAfter` so both `BEFORE` and `AFTER` sides render 100% pure pixels with zero tinted masks.
  - Added `splitReferenceRect(for:)` clamping the draggable Before/After divider, pill handle, and `BEFORE`/`AFTER` badges inside the visible zoomed viewport across `Fit`–`800%` zoom, widened drag tolerance (`24 pt`), and added `.resizeLeftRight` hover cursor feedback.
  - Added physical ANSI keycode mapping in `WindowKeyMonitorView` so all single-key shortcuts (`V`, `J`, `L`, `B`, `E`, `K`, `A`, `P`, `S`, `H`, `M` Mask toggle, `Z` Zone toggle, `N`, `[`, `]`, Hold `\`) work identically in Russian and English keyboard layouts.
- **Streamlined Studio Inspector & Toolbar (`InspectorView.swift`, `MainWorkspaceView.swift`, `en.lproj` & `ru.lproj/Localizable.strings`, `GUIRunner.swift`):**
  - Removed duplicate titlebar Spot Check toggle and duplicate studio-strip `Select Subject` / `Auto Zones` buttons.
  - Simplified the right Inspector to everyday controls (Mode, `Auto (Recommended)` profile, 3 primary sliders `Sensitivity` / `Restoration Intensity` / `Brush Size`, Defect Types, Zones), moving `DetectorBackend`, `Smart Subject Focus`, `Auto-Isolate on Open`, `Out-of-Focus Dust`, `Halo Refinement`, `Text & Digit Protection`, and `ANE Cascade` into collapsed `Advanced Settings`, and showing Series Calibration only once calibration samples exist.
  - Fixed `setAutoIsolateOnOpen` to synchronize `autoIsolateSubject`, bumped `ImageEditState.currentSchemaVersion` to `2` so stale pre-`v1.0` disk sessions are ignored cleanly, and updated `GUIRunner` + screenshot capture.
- **Smart Mask-Free `Auto (Recommended)` Mode (`RetouchTypes.swift`, `DefectDetector.swift`, `BatchQueueManager.swift`, `DustGoneCLI.swift`):**
  - Added `RetouchSettings.smartAutoForeground` (enabled by default on `.autoMaterial`, paired with empirically verified Pareto defaults `sensitivity = 0.56`, `hairSensitivity = 0.72`, `confidenceAutoThreshold = 0.75`, `textProtectionStrength = 0.85`).
  - When no user non-protect zone exists on frames `>= 768 px`, `DefectDetector` silently isolates the product subject and material/LCD zones internally while keeping `session.zones` empty (`[]`), cutting real-macro inference to `13.9 s/frame` (`DustR 0.2810`, `HairR 0.0870`, `ForbidFP 5,584` vs `5,802` at `sens=0.60`).
- **Release `1.0.0` Verification:**
  - `swift test -j 2 --parallel --num-workers 2`: **`69/69` PASS** (including 3 new tests in `Tests/DustGoneTests/V100FinalizationTests.swift`).
  - `build/Release/DustGone.app` (`230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass, `plutil -lint` OK, `dustgone 1.0.0`, `DustSegANE` `93.1%` ANE `637/684` ops, `bench-restore` `45.39 dB` / `outDiff=0`), `--gui-functional-test` (`hitTested=13/13`, `errors=[]`) & `--verify-windowgroup-inspector` (`passed=true`), 24 MP RSS `1.98 GiB` (`62.53 s`) / 60 MP RSS `2.27 GiB` (`128.51 s`), `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`**.

## [0.8.0] - 2026-12-15

Mask-Free Interactive Startup & Full-Auto Untouched Batch Separation, Shadow-Aware Hair Removal Breakthrough (`HairMaskRefiner` + `RibbonHairInpainter` + 4-Scale `HairDetector`), Tightened `.hybrid` Recall Lift, `ZoneKind` Inspector Switching, and RAM-Bounded `DustSegANE_v8` Holdout Gate.

### Added

- **Mask-Free Interactive Open & Full-Auto Batch Separation (`RetouchTypes.swift`, `RetouchSession.swift`, `AppViewModel.swift`, `BatchSheetView.swift`, `BatchQueueManager.swift`, `DustGoneCLI.swift`):**
  - Set `autoIsolateOnOpen = false`, `autoIsolateSubject = false`, and `autoDetectMaterialZones = false` across all `MaterialProfile.defaultSettings` so GUI opens photos cleanly with zero automatic masks.
  - Added `RetouchSession.setZoneKind(id:kind:)` + inline inspector `ZoneKind` menu (`InspectorView.swift`, EN/RU localization) with full Undo/Redo support.
  - Added `batchFullAutoForUntouched` (`⌘⇧⌥E`, `menu.batch_export_full_auto`) and `hasExplicitUserEdits(for:)` in `AppViewModel`: untouched frames automatically run internal Vision Subject + Material + LCD Digit zones with `.hybrid` detection, while edited frames preserve user edits/zones verbatim; headless CLI `--profile autoMaterial` mirrors full-auto zone setup by default (`--no-auto-*` still overrides).
- **Shadow-Aware Hair Refiner & Ribbon Inpainter (`HairMaskRefiner.swift`, `RibbonHairInpainter.swift`, `MaskProcessor.swift`, `RestorationRouter.swift`):**
  - Added `HairMaskRefiner` (`refineHairMask` expanding orthogonal width + one-sided opposite-polarity drop-shadow skirts bounded strictly by `edgeShield`/`textShield`, plus `bridgeHairFragments` linking collinear strands within `3–14 px` and `<= 28°`) wired into `.hairOrLint` candidates and single-click `Hair Trace` (`L`).
  - Added `RibbonHairInpainter` for thin and curved hair envelopes (`FrequencySelectiveInpainter`, Criminisi `PatchTextureInpainter`, orthogonal harmonic + sensor noise, and Voronoi `48×48` + `PoissonBlender.seamlessHeal` tiling for mega-strands).
  - Expanded `RestorationBenchmarker` (`bench-restore`) from 8 to **11 regimes** adding `hair_with_shadow`, `hair_long_curved_fdm`, and `hair_defocused_wide`.
- **New Unit Tests (`Tests/DustGoneTests/V080HairAndWorkflowTests.swift`):**
  - Added 6 tests verifying mask-free startup defaults, `setZoneKind` Undo/Redo, `HairMaskRefiner` drop-shadow capture + shield stop, collinear fragment bridging, `RibbonHairInpainter` PSNR & `0` outside diffs, and 16-bit non-destructive full-auto batch (**`66/66`** total Swift tests pass).

### Improved & Evaluated

- **Hair Restoration & Hybrid Recall (`HairDetector.swift`, `DefectDetector.swift`):**
  - Added 4-scale `HairDetector.extendedScales` (`[1.0, 2.0, 3.2, 4.5]`) for large/high-recall frames, tightened `.hybrid` Joint Sub-Threshold `ANE × Physics` + ANE-gated `0.5×` Pass B rescue, ANE-boosted `Sample Dust` (`K`), and `area >= 8` guard on `isUltraCleanHairCandidate` (`0` text/barcode FPs).
  - Measured 11-regime `bench-restore` (`adaptive` `0.8.0` vs `0.7.0`): PSNR **`43.96 → 45.39 dB`**, SSIM **`0.9148 → 0.9758`**, dE2000 **`1.37/3.01 → 0.81/1.52`**, `TrueCleanRingPSNR` **`77.47 → 79.88 dB`**, **`hair_with_shadow` `+14.79 dB` (`21.49 → 36.28 dB`, SSIM `0.3027 → 0.9765`, dE `6.54 → 0.50`)**, `fdm_curved` **`39.29 → 42.01 dB`**, `hair_defocused_wide` **`47.15 → 49.38 dB`**, `OutDiff = 0`.
- **RAM-Bounded `DustSegANE_v8` Fine-Tune & Adopt-Only-If-Better Gate (`scripts/prepare_v8_hair_dust_shards.py`, `scripts/train_dustseg_v4.py --freeze-encoder`):**
  - Trained 4-epoch fine-tune candidate (`RSS <= 923.1 MB`, `MPS <= 463.0 MB`, `637/684` ops = `93.1%` ANE) and benchmarked Pre-FT vs Post-FT on the 5-frame unseen real macro holdout: Post-FT reduced recall (`DustR 0.081 vs 0.2762`, `HairR 0.000 vs 0.0870`, `ObjP 0.1417 vs 0.1886`), so the strict adoption gate retained `build/models/DustSegANE.mlpackage` (`ForbidFP_px = 3353` — `-65%` vs `v0.6.0` unmasked run, `outDiffs = 0`).
- **Release `0.8.0` Verification (`M2 Pro`, `16 GB`, macOS `27.2.1`):**
  - `build/Release/DustGone.app` (`230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass, `plutil -lint` OK, `dustgone 0.8.0`), `DustSegANE` `93.1%` ANE (`637/684` ops, `0` CPU), `--gui-functional-test` (`idleUpdateNSViewCount=0`, `hitTested=21/22`, `errors=[]`) & `--verify-windowgroup-inspector` (`passed=true`, `hitTested=21`, `errors=[]`), 24 MP RSS `2.00 GiB` (`2.11 GiB` peak footprint) / 60 MP RSS `2.22 GiB` (`2.39 GiB` peak footprint), `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`**.

## [0.7.0] - 2026-12-15

Precision Restoration & Zero-Clean-Neighbor-Collateral Upgrade (`FrequencySelectiveInpainter` via `vDSP_fft2d_zop`, `PoissonBlender.seamlessHeal`, Single-Pass `HaloRefiner`, Scene-Linear Fractional Blending, Criminisi + Top-3 `PatchTextureInpainter`, and `bench-restore`).

### Added

- **Frequency Selective Reconstruction (`Sources/DustGoneCore/Restoration/FrequencySelectiveInpainter.swift`):**
  - Implemented Seiler & Kaup IEEE TIP 2015 Frequency Selective Reconstruction via `Accelerate` 2D FFT (`vDSP_fft2d_zop`) using `32×32` / `64×64` blocks and confidence-ordered overlapping `32×32` progressive tiles, exact 2×2 Hermitian conjugate Gram updates (zero inner-loop FFTs), and a 4-neighbor geodesic edge barrier (`edgeShield` / `textShield` / raw RGB jump). Wired `.frequencySelective` into `RestorationAlgorithm`, `RestorationRouter`, CLI (`--algorithm frequencySelective`), `MCPServer`, `InspectorView`, and EN/RU `Localizable.strings`.
- **Georgiev / Pérez Exact Dirichlet `PoissonBlender.seamlessHeal` (`PoissonBlender.swift`):**
  - Added Red-Black SOR gradient-domain solver `seamlessHeal(donor:target:coreMask:mixedGradients:lambda:)` eliminating donor exposure offsets cleanly while preserving exact Dirichlet boundaries outside `coreMask`.
- **Restoration Benchmark Subcommand (`Sources/DustGoneCLI/RestorationBenchmarker.swift`, `dustgone bench-restore`):**
  - Added reproducible 8-regime 16-bit restoration & clean-neighbor harness (`smooth_16bit_ramp`, `fdm_0deg`, `fdm_35deg`, `fdm_curved`, `near_edge_1px`, `optical_halo_usm`, `curved_hair`, `real_macro_patches`) with 400%-zoomed comparison strips and `trueCleanCollateralRatio` / `trueCleanRingPSNR` telemetry.
- **New Unit Tests (`Tests/DustGoneTests/V070RestorationPrecisionTests.swift`):**
  - Added 6 tests verifying FSR periodic ridge quality & geodesic edge barriers, `PoissonBlender.seamlessHeal`, `isHaloRefined` zero double-growth invariance, noise-free `DirectionalLayerInpainter` precision, and scene-linear fractional blending (**`60/60`** total tests pass).

### Improved & Fixed

- **Zero Clean-Neighbor Collateral & Single-Pass `HaloRefiner` (`DefectDetector.swift`, `HaloRefiner.swift`, `RestorationRouter.swift`):**
  - Added `DefectCandidate.isHaloRefined` so candidates refined at detection time are not re-grown inside `RestorationRouter`; excluded outer low-alpha `featherAlpha` pixels from `combinedMask` for automatic defects; tightened `HaloRefiner` shield cutoffs (`0.35`), removed dark-ground feather bloat, added a clean-annulus tangent reference (`bgSigma > 0.012`), and clamped false high `estimateLocalDefocusSigma` on featureless 16-bit gradients.
  - Added shared `blendFractionalInLinearLightIfNeeded` so fractional opacity mixes in scene-linear Float32 light prior to delinearization.
- **Upgraded Classical Inpainters & Evidence-Driven `RestorationRouter` (`PatchTextureInpainter.swift`, `DirectionalLayerInpainter.swift`, `HarmonicInpainter.swift`, `RestorationRouter.swift`):**
  - Upgraded `PatchTextureInpainter` to Criminisi priority (`C(p) * D(p)`), Top-3 Boltzmann-weighted donor blending, `seamlessHeal` boundary integration, noise-gated synthesis (`stdDev > 0.0012`), and `1.00×` crispness matching (removing `1.12×` unsharp overshoot).
  - Filtered `HarmonicInpainter` Phase 2 outer ring to prevent Biharmonic inward halo bowls, guarded `DirectionalLayerInpainter` endpoints against `1 px` dust skirts without injecting fake grain on clean ramps, and routed near-edge (`nearProtectedEdge`) + small non-glass specks (`<= 36 px`) to `.frequencySelective`, curved non-FDM hairs to `.patchTexture`, FDM hairs to `.directional`, and FDM specks (`<= 650 px`) to `.patchTexture`.
  - Measured `v0.7.0` improvements (`adaptive` vs `v0.6.0` baseline): PSNR **`45.61 → 46.21 dB`**, dE2000 **`0.92/1.80 → 0.90/1.75`**, Collateral Ratio **`1.763 → 0.248` (`-85.9%`)**, `TrueCleanCollateralRatio = 0.027`, **`TrueCleanRingPSNR = 70.85 dB`**, `OutDiff = 0`.
- **Release `v0.7.0` Verification:**
  - `build/Release/DustGone.app` (`230 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass), `DustSegANE` `93.1%` ANE (`637/684` ops, `0` CPU), `--gui-functional-test` & `--verify-windowgroup-inspector` `passed: true` (`23/24` hitTested, `0` errors), 24 MP RSS `1,740.1 MB` / 60 MP RSS `2,080.8 MB`, and `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`**.

## [0.6.0] - 2026-12-15

ConvNeXt-Small ANE Semantic Detector (`93.1%` ANE, Zero BatchNorm), Sub-50 ms `QuantizedProbabilityCache`, One-Click `SessionCalibrationAdapter` ("Calibrate for Series"), Single-Click Bidirectional Geodesic Hair Trace, and Phase 5 LaMa A/B/C Evaluation.

### Added

- **`DustSegANE` `v0.6.0` (`ConvNeXt_Small_UNet`, `93.1%` ANE, Zero `BatchNorm`):**
  - Replaced `ResNet34-UNet` with an ImageNet-22K/1K pretrained **`convnext_small.fb_in22k_ft_in1k`** (`timm`) 4-stage hierarchical encoder + `GroupNorm` decoder (`107.8 MB` FP16 `MLProgram`), verified via `MLComputePlan` at **`637 / 684` ops (`93.1%`) on ANE** (`47` GPU, **`0` CPU**).
  - Trained via `scripts/train_dustseg_v4.py` across a curated multi-domain corpus (`VisA` + `MVTec AD` + CC0 surfaces + hard real studio surfaces + `Synth-16bit`) prepared by `scripts/prepare_v6_corpus.py`.
- **`QuantizedProbabilityCache` (`4 B/px`) & `< 50 ms` Live Rethresholding (`DefectDetector.swift`, `RetouchSession.swift`, `AppViewModel.swift`):**
  - Packs `brightDust`/`darkDust`/`hair`/`protect` probabilities into a `UInt8 × 4` cache (`4 bytes/pixel` over `activeRect`) alongside `CachedDetectionCandidate` metadata, allowing sensitivity sliders, `confidenceAutoThreshold`, and defect-type filters to update in **`< 50 ms`** without re-running Core ML/ANE.
- **One-Click Series Calibration (`SessionCalibrationAdapter.swift`, `InspectorView.swift`, EN/RU `Localizable.strings`):**
  - Pure-Swift L2-regularized logistic calibrator (`fit < 15 ms`) adapts detection confidence (`[-0.22, +0.22]`) to recurring dust characteristics across a studio photography batch using user approvals/rejections and manual tool strokes, persisted inside `RetouchSettings` (`Copy/Apply Settings`).
- **Single-Click Bidirectional Geodesic Smart Hair Trace (`MaskProcessor.swift`):**
  - Single-click `Hair Trace` (`L`) traces bidirectionally (`±140 px`, +/- `HairDetector` orientations with polarity consistency) along curved hairs from one seed click.
- **New Test Coverage (`Tests/DustGoneTests/V060DailyUXTests.swift`):**
  - Added 4 targeted unit/integration tests covering `4 B/px` cache sizing & `< 50 ms` rethresholding, `.uncertain` tier band bounds, `SessionCalibrationAdapter` fitting & `Codable` round-trip, and single-click bidirectional hair tracing (**`54/54`** total Swift tests pass).

### Evaluated & Fixed

- **Macro Geometry & Hair Tolerance (`DefectDetector.swift`):**
  - Added diagonal Zhang-Suen skeleton foreshortening tolerance (`aspectRatio >= 2.3, meanWidth < 6.8, circularity < 0.35`) and universal macro-bevel/seam invariance (`area >= 550 && area / hypot(w, h) >= 6.8`), boosting unseen real-macro `Dust Recall` **`5.8×`** (`0.0476 → 0.2762`), `Hair Recall` (`0.0 → 0.1304`), `ObjP` (`0.1351 → 0.2066`), and cutting forbidden-geometry FPs **`-19.6%`** (`11,933 → 9,589 px`) with `0` outside-mask pixel differences.
- **Phase 5 LaMa vs Classical 16-Bit A/B/C Evaluation:**
  - Verified paired 16-bit restoration across `eval_v1` (18 frames) and `test_v2` (24 frames): native 16-bit classical restoration (`Harmonic` + `Directional` + `PatchTexture v2` + Screened Poisson) outperformed forced `LaMaFP32` on 16-bit PSNR (`12.00 vs 11.90 dB` and `15.77 vs 15.65 dB`), ran **`1.5×` faster**, and saved **`~1.1 GB` Peak RSS** + **`195.4 MB`** bundle size; `LaMaFP32` remains strictly optional (`scripts/install_optional_lama_coreml.sh`).
- **Release `v0.6.0` Verification:**
  - `DustGone.app` (`229 MB`, ad-hoc signed, `codesign --verify --deep --strict` pass), `78 MB` idle physical footprint (`173.2 MB` RSS), `12–60 MP` 16-bit TIFF Peak RSS `1.26–1.96 GB` (`<= 2.56 GB` peak footprint, `iccMatch=true`, `outsideMaskDiffs=0`), `--gui-functional-test` & `--verify-windowgroup-inspector` `passed: true` (`23/24` hitTested, `0` errors), `/usr/bin/leaks --atExit` **`0 leaks for 0 total leaked bytes`**.

## [0.5.1] - 2026-12-13

macOS `27.2.1` Trailing Inspector Hit-Testing Fix (`HSplitView`), Strict Production `WindowGroup` Click Verification, and Version Alignment.

### Fixed

- **Trailing Inspector Mouse Hit-Testing on macOS `27.2.1` (`MainWorkspaceView.swift`):**
  - Replaced SwiftUI `.inspector(isPresented:)` (whose `.fullSizeContentView` coordinate shift on macOS `27.2.1` / `sdk 15.0` caused `NSThemeFrame.hitTest(_:)` to hit `PlatformGroupContainer` instead of inspector controls and swallow real mouse clicks) with a native trailing `HSplitView` inside the `detail` column preserving the `⌥⌘I` toggle and width bounds (`280…380 pt`).
- **Strict Real `WindowGroup` + `NSThemeFrame` Verification (`GUIRunner.swift`, `DustGoneApp.swift`):**
  - Upgraded `--gui-functional-test` (`styleMask: .fullSizeContentView`, strict `NSThemeFrame.hitTest(_:)` check, real `NSEvent` `leftMouseDown`/`leftMouseUp` on `NSSegmentedControl`, bordered `NSButton`, `NSSlider`, and `Toggle`) and added `--verify-windowgroup-inspector` inside the production `DustGoneSwiftUIApp` `WindowGroup`.
- **Version Metadata Alignment (`v0.5.1`):** Updated `Info.plist`, `dustgone --version`, and `MCPServer` `serverInfo`.

## [0.5.0] - 2026-12-13

Pretrained `ResNet34-UNet + Full-Res 512x512 Detail Stem` `DustSegANE v3` (`98.6%` ANE), ANE-primary `.hybrid` fusion, scale-gated dual-scale context, passive LCD digit protection, sub-millisecond incremental dirty-rect preview, and macOS `27.2.1` non-blocking `.inspector` & canvas stability fixes.

### Added

- **`DustSegANE v3` (`DustSegResNet34UNet + Full-Res 512x512 Detail Stem`, `98.6%` ANE)**
  - Upgraded `DustSegANE` from a custom shallow U-Net (`v0.4.0`, `94.5%` ANE) to an ImageNet-pretrained `ResNet34` encoder (`3 -> 6` channel `conv1` expansion) paired with a parallel full-resolution `512x512` dilated Detail Stem (`scripts/train_dustseg_v3.py`), verified at **`140 / 142` ops (`98.6%`) on the Apple Neural Engine** (`MLComputePlan`, `2` GPU, `0` CPU).
  - Built and curated the `v5` open-licensed multi-material macro corpus (`scripts/prepare_v5_corpus.py`: `485` PolyHaven CC0 + Wikimedia Commons works across 9 material/defocus/hard-negative buckets; `v5_val_bench` `160` tiles, `v5_test_bench` `200` tiles, `real_web_dirty` `65` photos), lifting `v5_val_bench` pixel F1 to `0.6516` (`0.000148` hard-negative FP rate).
- **Scale-Gated Dual-Scale Context & Passive Reflective LCD Protection**
  - `DustSegANEDetector.fuseDualScaleMaps`: raised context pass threshold to `>= 768 px` (leaving `512x512` tiles untouched), softened crisp native speck resistance (`cProtEff = cP * 0.55`), and gated context defect lifting (`liftB`/`liftD`/`liftH`) strictly to `ctxScale >= 0.35` so large-image downsampling never turns cutouts/vent holes into pseudo-dust while global `protect` stays active at all resolutions.
  - `MaterialZoneClassifier.detectPassiveLCDDigitProtectZone`: automatically protects passive monochrome LCD numerals, decimal dots, `%` slashes, and degree marks (`bgMeanL >= 0.14`) under every profile while leaving dark black FDM/matte plastic housings unblocked (`autoDetectMaterialZones` defaults to `false` outside `.autoMaterial`, dark glass requires `localStd <= 0.024` and `coherence < 0.34`, `<= 42%` glass-area cap).
  - `SubjectIsolator.fillInteriorHoles`: fills only small interior holes (`<= max(192, 4% fg area)`) and skips colored exterior cutouts.
- **Incremental Dirty-Rect Preview, Diagnostic Suites & Comparative Harness**
  - `RetouchSession.updateDisplayPreview(in:)` + `setCandidateEnabledAndRestore` / `setUncertainCandidatesEnabledAndRestore` update only affected preview rectangles (`0.21–0.58 ms` on `3840x2560`, bit-for-bit identical to full-buffer rebuilds).
  - Added `V050AccuracyAndReliabilityTests` (`49/49` total Swift tests pass), `scripts/benchmark_v5.py`, and live `1440x900` `NSWindow` `hitTest` / `NSEvent` click / idle-rebuild verification in `GUIRunner.swift`.

### Improved & Fixed

- **Multi-Material & Real-World Accuracy (`v5_test_bench`, 200 Unseen Tiles, `outside_mask_diffs = 0`):**
  - `v050_hybrid` achieved **`3.35×` higher object precision** (`0.2207 → 0.7390`), **`4.48×` higher object recall** (`0.1172 → 0.5253`), **`7.55×` higher Pixel F1** (`0.0392 → 0.2958`), **`55.2%` fewer object FPs** (`1,405 → 630`), **`96.9%` fewer bare wood FPs** (`194 → 6`), **`+8.96 dB` PSNR** (`17.93 → 26.89 dB`), and `v050_denseANE` pushed Pixel F1 to **`0.3679`** (`0.457 s/tile`).
  - Real public dirty web slice (`real_web_dirty`, 20 photos): `v050_hybrid` and `v050_denseANE` cut wood-grain FPs **`97.1%–97.7%`** (`69,841 → 2,011 / 1,598 px`); studio LCD digit FPs dropped **`64.1%`** vs Round 4 (`3,759 → 1,350 px`) with real LCD numerals & decimal dots `100%` intact.
- **macOS `27.2.1` GUI Responsiveness & Inspector Hit-Testing (`DustGoneApp`):**
  - Eliminated idle `updateNSView` rebuild storms in `PhotoCanvasNSView` (`idleUpdateNSViewCount = 0` over 500 ms) via cached zoom metrics, diffed property writes, and active-gated `pulseTimer`.
  - Scoped `.onDrop` strictly to `sidebarGallery` and `centerCanvasStage` (never wrapping `.inspector`), switched inspector/batch pickers to `.pickerStyle(.menu)`, moved row selection taps off parent containers (`zoneRow`/`candidateRow`), and fixed `scheduleSettingsReapply` debounce cancellation (`debounceCancelNotStuckVerified = true`), achieving `17/17` verified `NSView.hitTest(_:)` controls in `--gui-functional-test`.
- **Release Diagnostics:** `12 MP: 7.14s`, `24 MP: 12.52s`, `45 MP: 21.25s`, `60 MP: 28.78s`; `50 × 12 MP` batch in `147.97s` (`2.959 s/img`, `0` failures, `0` lingering processes); `/usr/bin/leaks --atExit` on `24 MP` **`0 leaks for 0 total leaked bytes`**.

## [0.4.0] - 2026-12-13

Universal multi-material retouching (`0°…180°` `LocalTangentField` + `DefocusMap`), `DustSegANE v2` (94.5% ANE), `autoMaterial` profile, macOS HIG overhaul, Export Recipes & non-blocking Queue, and studio triage shortcuts.

### Added

- **Universal Multi-Material & Defocus Detection (`LocalTangentField`, `DefocusMap`, `DustSegANE v2`)**
  - `LocalTangentField`: Perceptual CIE `L*` (`[0, 1]` via fast LUTs) + full `0°…180°` structure-tensor unit tangents `(tx, ty)`, orientation coherence, `thetaDeg`, Sobel gradient magnitude, and all-angle 1D tangent median residuals.
  - `DefocusMap`: Multi-scale gradient-energy blur estimator (`sigmaBlur` in `0.5…10.0`) driving `defocusDustSensitivity` out-of-focus bokeh dust/hair detection and defocus-adaptive `HaloRefiner v2` matting.
  - `DustSegANE v2`: Retrained `[1,6,512,512] -> [1,4,512,512]` FP16 U-Net on the open-licensed 114-image `v4` multi-material corpus (PolyHaven CC0 + Wikimedia Commons), using CIE `L*` + `0°…180°` tangent residual in channel 4 (`69/73` ops = `94.5%` ANE via `MLComputePlan`; `v4_val` mean defect F1 improved `0.3793 → 0.4261`).
  - `autoMaterial` profile (`Auto Material by Zone`, `11` total profiles), geodesic hair-tip tracking (`enableHairTipTracking`), and `DefectDetector.sampleDustCalibration` (`Sample Dust` `K`).
- **`DirectionalLayerInpainter v2`, `HaloRefiner v2`, `PatchMatch v2` & Restoration A/B Audit**
  - `DirectionalLayerInpainter v2`: Full `0°…180°` CIE `L*` Scharr structure-tensor rotation with exact zero-loss fast paths at `0°/180°` and `90°` and clean-donor Catmull-Rom resampling.
  - `HaloRefiner v2`: Scales optical PSF halo capture and feathering proportionally to `localDefocusSigma`.
  - Evaluated `MicroInpaintInpainter` (`MicroInpaintANE.mlmodelc`, 100% ANE) vs `PatchTextureInpainter` (`PatchMatch v2`): `PatchMatch v2` outperformed on `eval_v1` and `test_v2` PSNR, SSIM, $\Delta E_{00}$, and seam jump ratio, so `MicroInpaintANE` was excluded from the default `.app` bundle and kept opt-in only.
- **macOS HIG Workspace Overhaul, Studio Triage & `ExportRecipe` Queue (`DustGoneApp`, `DustGoneCore`)**
  - 2-column `NavigationSplitView` + native trailing `.inspector`, `.navigationTitle`/`.navigationSubtitle`, `.principal` toolbar (`Original | Result | Split | Mask`, `Spot Check`), `PhotoCanvasAppKitView` `clipsToBounds` + `clampedPanOffset` zoom clamping (`Fit`–`800%`).
  - `Spot Check` (`H`) non-destructive preview, `Sample Dust` (`K`), Fast Triage (`N`/`⇧N`/`Return`/`Delete`), hold `\` Before view, `[`/`]` brush sizing, and guarded `WindowKeyMonitorView` (never steals `TextField`/`NSTextView` input).
  - `ImageEditState` per-image persistence across gallery switching, Copy/Apply Settings & Zones (`⇧⌘C`/`⇧⌘V`), and non-blocking `ExportQueuePanelView` backed by `ExportRecipe` (`{name}`/`{profile}`/`{counter}`, `appendNumericSuffix`/`skipExisting`/`overwritePreviousExport`, `wouldOverwriteSource` refusal).
- **CLI, MCP, Tests & Release Automation**
  - CLI & `MCPServer` updated for `autoMaterial`, `--defocus-dust`, `--no-hair-tip-tracking`, and `v0.4.0` diagnostics; added `V040UniversalTests` (`43/43` total tests) and `scripts/benchmark_v4.py`.

### Improved

- **Multi-Material & Defocus Accuracy (`v4_test_multimat`, 162 tiles):** `v040_denseANE` boosted object precision `2.03×` (`0.2726 → 0.5538`), object recall `1.61×` (`0.1615 → 0.2604`), cut object FPs `46.8%` (`1,177 → 626`), and cut protect FPs `72.4%` (`41,393 → 11,407 px`). `v040_hybrid` raised `defocused` object recall `1.79×` (`0.1336 → 0.2397`) and `fabric_leather_ceramic` recall `2.91×` (`0.2334 → 0.6788`), while cutting unseen `real_fdm_holdout` wood FPs `96.1%` (`3,267 → 128 px`).
- **Release Diagnostics:** `12 MP: 6.56s`, `24 MP: 11.79s`, `45 MP: 19.62s`, `60 MP: 27.26s`; `50 × 12 MP` batch in `142.32s` (`2.846 s/img`, `0` failures); `/usr/bin/leaks --atExit` `0 leaks for 0 total leaked bytes`; `--gui-functional-test` `passed: true` (`23.64 s`).

## [0.3.0] - 2026-12-13

Major Capture One-style Auto-Zone segmentation, 94.5% ANE dense segmentation (`DustSegANE`), material-specialized 16-bit physics, and directional FDM layer restoration release.

### Added

- **Capture One-Style `Segmentation/` Subsystem (`ZoneTypes`, `SubjectIsolator`, `MaterialZoneClassifier`, `AutoBrushSelector`, `SAM2ZoneSegmenter`)**
  - `SubjectIsolator`: Apple Vision ANE (`VNGenerateForegroundInstanceMaskRequest`) foreground subject isolation creating compact local-rect `.subjectAuto` zones to exclude table/wood/backdrop regions.
  - `MaterialZoneClassifier`: Automatic classification of `.materialFDM`, `.materialPlastic`, `.materialGlass` inclusion zones plus `.protect` (`Display Digits Protect`) masks shielding LCD numerals and silkscreened labels.
  - `AutoBrushSelector`: Interactive CIE L\*a\*b\* + Sobel geodesic edge-snapping Auto Mask (`A`) and Protect (`P`) brushes with `⌥`-subtract mode.
  - `SAM2ZoneSegmenter`: Optional Core ML `apple/coreml-sam2.1-tiny` actor (`S` click-to-segment) with embedding caching and automatic idle unload (`scripts/install_v3_models.sh`).
- **94.5% ANE Dense Segmentation (`DustSegANEDetector`) & `DetectorBackend` Modes**
  - Bundled `DustSegANE.mlmodelc` (`[1,6,512,512] -> [1,4,512,512]` FP16 U-Net) verified at **`69/73` ops (`94.5%`) ANE** via `MLComputePlan`, outputting `brightDust`, `darkDust`, `hair`, and `protect` probability maps with Hann-window tiling and zone tile skipping.
  - Selectable `DetectorBackend` (`.hybrid` default, `.classicalPhysics`, `.denseANE`) in GUI, CLI (`--backend`), and MCP tools.
- **16-Bit `SpecializedDetectors`, `DirectionalLayerInpainter` & 3 New Material Profiles**
  - `SpecializedDetectors`: Native 16-bit Float32 FDM 1D row-median & layer-angle (`dominantAngleDeg`), smooth molded plastic, and glass/display detectors.
  - `DirectionalLayerInpainter`: Catmull-Rom rotated 1D directional layer-line interpolation with matched directional micro-texture and bit-exact outside-mask preservation.
  - Added `fdmDark`, `fdmLight`, and `glassDisplay` material profiles (`10` total profiles) plus `dustLightDetection`, `dustDarkDetection`, `textProtectionStrength`, and `inpaintRadius` controls.
- **`ANEDiagnostics` (`MLComputePlan`), GUI Zones UI, CLI/MCP & Release Bundling**
  - Live `ANE %` telemetry pill and `MLComputePlan` popover in `DustGoneApp`, Zones & Masks inspector card, EN/RU localization updates, and `V030ZoneAndANETests`.
  - Updated `dustgone doctor`, `analyze`/`mask`/`clean`/`batch` flags (`--backend`, `--auto-subject`, `--auto-zones`, `--zone-masking`, `--light-dust`, `--dark-dust`, `--text-protection`, `--inpaint-radius`), `MCPServer`, `scripts/build_app.sh` (`DustSegANE.mlmodelc` bundling), `scripts/train_dustseg_ane.py`, and `scripts/benchmark_v3_real.py`.

### Improved

- **Real-World Macro Precision & Speed (`real_fdm_dev` & `real_fdm_holdout`):**
  - Default `hybrid` + Auto-Zones eliminated `100%` of wood-grain false positives on `real_fdm_dev` (`7,509,366 → 0 px`) and `99.94%` on unseen `real_fdm_holdout` (`5,878,572 → 3,267 px`), cut LCD digit false positives by **`99.86–99.87%`** (`270,457 → 344 px` dev; `214,381 → 307 px` holdout), and accelerated end-to-end processing by **`7.4×–9.2×`** (`32.15s → 4.36s` dev; `35.62s → 3.87s` holdout) with `0` outside-mask pixel diffs.
- **Paired Web Macro (`web_test`, 100 tiles):** `denseANE` boosted object precision `12.5×` (`0.0273 → 0.3409`), Pixel F1 `12.5×` (`0.0284 → 0.3550`), cut wood FPs `99.8%` (`606,569 → 1,424 px`), and ran `9.9×` faster (`1.827s → 0.184s/tile`).
- **Release Stability:** `12 MP: 5.02s`, `24 MP: 10.06s`, `45 MP: 16.29s`, `60 MP: 24.50s`; 50-image batch in `22.91s` (`0.458 s/img`, flat `743.6 MB` process peak); `0` memory leaks (`/usr/bin/leaks --atExit` on 24 MP).

---

## [0.2.0] - 2026-12-12

Major accuracy, matting, linear-light color, and performance release introducing the bundled Two-Stage ANE Cascade classifier, PSF + USM `HaloRefiner`, Scene-Linear Screened `PoissonBlender`, RK2 streamline `DirectionalInpainter`, and `SensorNoiseModel`, plus head-to-head open-source comparative benchmarks.

### Added

- **Two-Stage ANE Cascade Classifier (`DustPatchClassifier` & `DustClassifierANE.mlpackage`)**
  - Bundled `DualScaleDefectNet` FP16 Core ML model (`294.4 KB` `.mlpackage`, `304.6 KB` compiled `.mlmodelc`) running in batched mode (`batchSize = 32`, `MLComputeUnits.all` ANE+GPU) across 8 semantic classes (`brightDust`, `darkDust`, `hairOrLint`, `smudge`, `cleanSurfaceTexture`, `structuralEdgeOrBevel`, `textLogoOrBarcode`, `specularGlare`) with temperature calibration (`T = 0.95`) and a calibrated pure-Swift 16-feature fallback.
  - `ProposalFeatureVector` (16 classical morphological/shield/symmetry features) + `8 x 64 x 64` dual-scale patch extractor (`1x` residual/mask + `3x` context/Scharr gradient) in `DefectDetector` and `dustgone dump-proposals`.
- **Optical PSF + USM `HaloRefiner` (`HaloRefiner.swift`)**
  - Local clean-annulus plane fitting and radial Euclidean distance-shell expansion capturing soft Airy/Gaussian PSF halo tails and 1–2 px opposite-polarity sharpening rings while stopping cleanly at `edgeShield` and `textShield` boundaries.
- **Scene-Linear ROI Restoration, `PoissonBlender`, RK2 `DirectionalInpainter` & `SensorNoiseModel`**
  - Analytical scene-linear transfer conversions (`sRGB` / `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and `ColorSync`/`vImage` custom-ICC linearization inside `ColorSpaceManager`.
  - `PoissonBlender`: Float32 Red-Black SOR screened gradient-domain solver `(Delta - lambda) u = div(grad(base) + grad(hfDetail)) - lambda * base` with physical ROI clamping.
  - `DirectionalInpainter` upgraded with double-angle harmonic orientation diffusion `(cos 2θ, sin 2θ)`, forward/backward RK2 streamline tracing, cross-stream monotonic cubic Hermite interpolation, and streamline-curved HF donor transfer.
  - `SensorNoiseModel`: Signal-dependent Poisson-Gaussian noise estimation (`sigma^2(I) = max(0, a * I + b)`) and 4-neighbor Laplacian variance matching.
  - Opt-in experimental `MicroInpaintInpainter` (`MicroInpaintFP32.mlmodelc`, `[1,3,128,128]` Float32, `--allow-micro-inpaint`; kept disabled by default per ablation).
- **GUI, CLI, MCP, Dataset & Comparative Benchmark Upgrades**
  - GUI Inspector controls for `Halo Refinement`, `ANE Cascade Filter` (`ANE Ready` badge), `Linear-Light Restoration`, and per-candidate semantic class & ANE confidence badges in EN/RU (`--gui-functional-test` updated to verify all v0.2.0 controls).
  - CLI flags `--no-ane-cascade`, `--no-halo-refinement`, `--halo-strength`, `--no-linear-light`, `--allow-micro-inpaint`, and `dump-proposals`; MCP `dustgone_analyze` / `dustgone_clean` updated with ANE cascade metadata and options.
  - `DustGoneTestGen` expanded with `v2` paired synthetic datasets (`train_v2`, `val_v2`, `test_v2` with curved hairs, Airy/PSF halos, USM rings, and barcodes) and `8` additional CC0/Public Domain photographs in `testdata/real_samples/` (total `13`: `7` `real_dev`, `6` held-out `real_test`).
  - `scripts/train_v2_models.py`, `scripts/compare_open_source.py` (head-to-head against `ishaanpilar/pristine`, OpenCV `TELEA`/`NS`, `skimage_biharmonic`, and `Big-LaMa` `uint8`/`Float32`), `V020UpgradeTests.swift`, and `v0.1.0` vs `v0.2.0` visual comparison crops in `testdata/examples/`.

### Improved

- **Detection & Restoration Quality:** On held-out `eval_v1`, hair recall improved `+16.6 pp` (`0.559 → 0.725`), dust recall `+6.6 pp` (`0.750 → 0.816`), simple-surface object precision reached `0.983` (`matte/glossy = 1.000`), SSIM improved `0.6216 → 0.6989`, and mean $\Delta E_{00}$ dropped `12.021 → 9.711`. On harder `test_v2`, object precision jumped `0.732 → 0.818`, hair recall `0.768 → 0.820`, PSNR `17.49 → 19.11 dB`, and SSIM `0.6990 → 0.7553`.
- **12–60 MP Scaling Speed:** End-to-end Release wall times improved up to `1.89×` (`12 MP: 6.20s → 4.44s`, `24 MP: 12.84s → 9.76s`, `45 MP: 22.69s → 11.71s`, `60 MP: 30.77s → 16.25s`), with `0` memory leaks (`/usr/bin/leaks --atExit`) and `0` outside-mask pixel differences.

---

## [0.1.0] - 2026-12-12

Initial release of **DustGone**, a native macOS 15+ (Swift 6) 16-bit precision dust, lint, hair, and smudge removal toolkit for product and macro photography.

### Added

- **Lossless 16-Bit Image I/O & Color Management (`DustGoneCore`)**
  - `ImageBuffer16` and `PrecisionImageIO` for lossless 16-bit (48-bpp RGB / 64-bpp RGBA) and 8-bit load/export across uncompressed, LZW, and PackBits TIFF, PNG, and 8-bit JPEG.
  - Exact bijective EXIF orientation normalization (`1...8` to canonical upright coordinates, exporting with orientation `1`).
  - Bit-exact ICC profile preservation (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) and EXIF/TIFF/IPTC/XMP metadata preservation.
  - Strict non-destructive export guard (`PrecisionImageIOError.cannotOverwriteSource`) preventing source file overwrites.
  - `ColorSpaceManager` providing Float32 ROI color space conversions, CIE L\*a\*b\*, and CIEDE2000 ($\Delta E_{00}$) evaluation without 8-bit clamping.
  - Accelerate/vDSP `extractFloat32ROI` and `applyRestoredROI` guaranteeing 100% bit-for-bit pixel invariance outside feathered defect masks (`outsideMaskDiffCount == 0`).

- **Precision-First Detection & Mask Processing**
  - `MorphologyEngine`: O(1)-per-pixel separable van Herk / Gil-Werman morphological filtering, multi-scale pyramids, Difference-of-Gaussians, and robust local z-scores on Float32 luminance/chroma buffers.
  - `HairDetector`: Multi-scale Hessian eigenvalue (`sigma` 1.0, 2.0, 3.2) Frangi/Steger curvilinear ridgeness with bilateral background symmetry check and tangent-guided hysteresis linking.
  - `ProtectionMaps`: Structural `edgeShield`, `textShield`, anisotropic/periodic `textureShield` (for FDM 3D prints and brushed metal), and `specularShield`.
  - `DefectDetector`: Tiled, cooperatively cancellable detection with 8-connected component analysis, Zhang-Suen skeleton metrics, and `.confirmed` / `.uncertain` confidence tiering across `MaterialProfile` presets (`mattePlastic`, `glossyPlastic`, `metal`, `brushedMetal`, `fdmPrint`, `complexTexture`, `custom`).
  - `MaskProcessor`: Felzenszwalb-Huttenlocher EDT mask expansion, raised-cosine/Gaussian feathering, and manual `brush`, `eraser`, `spotHealMask`, and ridge-snapped `hairTraceMask` tools.

- **Float32 ROI Restoration & Optional Core ML LaMa Backend**
  - Native Float32 ROI inpainters without `uint8` quantization: `HarmonicInpainter` (Red-Black SOR Laplace/biharmonic), `DirectionalInpainter` (structure-tensor Hermite + directional HF transfer), `TeleaInpainter` (Float32 Fast Marching Method), `NavierStokesInpainter`, and `PatchTextureInpainter` (frequency-separated `vDSP_distancesq` synthesis).
  - `RestorationRouter` with adaptive per-defect algorithm selection and explicit algorithm overrides.
  - `LaMaInpainter` actor supporting optional local Core ML `LaMaFP32.mlmodelc` (`[1,3,512,512]` Float32 tensor I/O) with automatic unload on batch completion or after 30s of inactivity.

- **Pipeline, Quality Control & Resource Governance**
  - `RetouchSession` actor with ROI-delta `EditHistory` Undo/Redo, candidate approval/rejection, and `PreviewCache` (<= 128 MB LRU).
  - `BatchQueueManager` with `ResourceGovernor` (`task_vm_info` `phys_footprint` monitoring and macOS thermal throttling).
  - `QualityEvaluator` reporting detection precision/recall/F1/IoU, shield false-positive tracking, inside-mask 16-bit PSNR/SSIM/CIEDE2000/sharpness/boundary seam metrics, and `verifyExportIntegrity`.

- **CLI & Stdio MCP Server (`dustgone`)**
  - Subcommands: `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `doctor`, `mcp`.
  - Stdio JSON-RPC 2.0 MCP server (`dustgone mcp`) exposing `dustgone_analyze`, `dustgone_clean`, `dustgone_batch`, `dustgone_profiles`, and `dustgone_verify_16bit`.

- **Testing, Benchmarks, Documentation & CI**
  - `dustgone-testgen` deterministic 16-bit synthetic paired dataset generator (`calibration`, `evaluation`, and `12MP–60MP` performance frames) and 5 CC0/Public Domain real product/macro photographs in `testdata/real_samples/`.
  - `scripts/lama_experiment.py` (DFT-matmul Core ML Float32 Big-LaMa conversion and 16-bit `uint8` vs `Float32` precision benchmark) and `scripts/install_optional_lama_coreml.sh`.
  - Documentation & integration files: `docs/CAPTURE_ONE_WORKFLOW.md`, `docs/MCP_CONFIG.md`, `.gitea/workflows/macos-ci.yml`, `THIRD_PARTY_LICENSES.md`, and `CHANGELOG.md`.
