# DustGone Architecture (`v1.3.0`)

## 1. High-Level Modular Design

DustGone strictly separates core 16-bit image processing (`DustGoneCore`) from interfaces (`DustGoneCLI`, `DustGoneApp`, `DustGoneTestGen`):

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Interfaces                                                              │
│  ├── Sources/DustGoneApp     (macOS HIG 2-col SplitView + .inspector,   │
│  │                            ExportQueuePanelView, PhotoCanvasNSView)  │
│  ├── Sources/DustGoneCLI     (CLI commands + stdio JSON-RPC 2.0 MCP)    │
│  └── Sources/DustGoneTestGen (Deterministic 16-bit synthetic generator) │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ imports DustGoneCore (zero AppKit/SwiftUI)
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Sources/DustGoneCore                                                    │
│  ├── Models/             RetouchTypes, ImageEditState, EditHistory      │
│  ├── ImageIO/            ImageBuffer16, PrecisionImageIO (16/8-bit)     │
│  ├── ColorManagement/    ColorSpaceManager (Linear Light, Lab, dE2000)  │
│  ├── Segmentation/       ZoneTypes, SubjectIsolator (Vision ANE),       │
│  │                       MaterialZoneClassifier (FDM/Plastic/Glass+LCD),│
│  │                       AutoBrushSelector (Lab+Sobel geodesic brush),  │
│  │                       SAM2ZoneSegmenter (optional SAM 2.1 Tiny)      │
│  ├── Detection/          LocalTangentField (0°…180° CIE L* tensor),     │
│  │                       DefocusMap (multi-scale bokeh sigmaBlur),      │
│  │                       MorphologyEngine, HairDetector, ProtectionMaps,│
│  │                       SpecializedDetectors (FDM/Plastic/Glass 16b),  │
│  │                       DefectDetector (ANE-primary Hybrid Fusion),    │
│  │                       DustSegANEDetector (ConvNeXt-Small U-Net,      │
│  │                       GroupNorm/LayerNorm, dual-scale context),      │
│  │                       QuantizedProbabilityCache (4 B/px <50ms cache),│
│  │                       SessionCalibrationAdapter (logistic adapter),  │
│  │                       DustPatchClassifier (Stage 2 ANE Cascade)      │
│  ├── MaskProcessing/     MaskProcessor (EDT dilation, 1-click hair trace│
│  │                       along structure-tensor ridges),                │
│  │                       HaloRefiner (defocus/USM + tangent FDM skirt), │
│  │                       HairMaskRefiner (shadow-skirt + fragment bridge)│
│  ├── Restoration/        RestorationRouter, PoissonBlender (blend +     │
│  │                       Dirichlet seamlessHeal),                       │
│  │                       FrequencySelectiveInpainter (vDSP 2D FFT FSR), │
│  │                       DirectionalLayerInpainter (0°…180°, no-grain), │
│  │                       DirectionalInpainter (RK2 streamline),         │
│  │                       HarmonicInpainter (clean-ring biharmonic),     │
│  │                       RibbonHairInpainter (shadow-aware ribbon fill),│
│  │                       TeleaInpainter, NavierStokesInpainter,         │
│  │                       PatchTextureInpainter (Criminisi + Top-3),     │
│  │                       SensorNoiseModel, LaMaInpainter, MicroInpaint  │
│  ├── Diagnostics/        ANEDiagnostics (macOS 15+ MLComputePlan audit) │
│  ├── Pipeline/           RetouchSession (actor, checkout-gated,        │
│  │                       dirty-rect preview), SessionPreparedCache      │
│  │                       (ephemeral LZFSE SparseDelta16 1.5 GB LRU),    │
│  │                       ExportRecipe, BatchQueueManager (zero-recompute│
│  │                       prepared fast path)                            │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/     QualityEvaluator (eval metrics & integrity)    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ bundled & optional Core ML resources
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Bundled:   DustSegANE.mlmodelc (ConvNeXt_Small_UNet, 93.1% ANE) + Classifier │
│ Optional:  SAM2_1Tiny/*.mlmodelc, LaMaFP32.mlmodelc, MicroInpaintANE        │
└─────────────────────────────────────────────────────────────────────────┘
```

`DustGoneCore` links only native Apple frameworks (`ImageIO`, `CoreGraphics`, `ColorSync`, `Accelerate`, `Metal`, `CoreML`, `Vision`, `UniformTypeIdentifiers`), allowing headless execution in CLI, MCP, XCTest, and background batch tasks without `NSApplication` or UI dependencies.

---

## 2. Precision-First 16-Bit Image I/O & Scene-Linear Color Pipeline

### `ImageBuffer16` & `PrecisionImageIO`
- **Direct 16-bit / 8-bit Decode:** Uses `CGImageSourceCreateWithURL` (`kCGImageSourceShouldCache: false`) and reads raw pixel values directly from `CGDataProvider` (handling 16-bit big/little endian, `bytesPerRow` stride, RGB/RGBA/Grayscale) or a color-space-preserving `vImage` fallback without premultiplication or sRGB clamping.
- **Original 8-bit Bijection:** Tracks `sourceBitDepth` (`8` or `16`) and preserves exact original `UInt8` representation for 8-bit sources (`pixels8`) while operating uniformly on `[UInt16]` / `Float32` ROIs. Untouched alpha channels (`alpha: [UInt16]?`) are preserved separately.
- **Bijective EXIF Orientation:** Orientations `1...8` are normalized to canonical upright coordinates using exact integer pixel index remapping on load and written with `kCGImagePropertyOrientation = 1` on export.
- **Non-Destructive Guard:** `PrecisionImageIO.validateNonDestructive(sourceURL:destinationURL:)` resolves symlinks and standardizes paths, throwing `PrecisionImageIOError.cannotOverwriteSource` if source and destination resolve to the same file.
- **Lossless Export:** Writes 48-bpp RGB / 64-bpp RGBA 16-bit TIFF (`tiffUncompressed`, `tiffLZW`, `tiffPackBits`), 16-bit PNG, or 8-bit TIFF/PNG/JPEG via `CGDataProvider` (`order16Host`), preserving embedded ICC profiles (`iccProfileData`) and EXIF/TIFF/IPTC/XMP metadata dictionaries.

### Bit-Exact ROI Compositing & Scene-Linear `ColorSpaceManager`
- **Accelerate/vDSP ROI Extraction (`extractFloat32ROI`):** Converts only the padded defect bounding box (`PixelRect`) from `[UInt16]` to planar `Float32` (`PlanarFloatROI`) in `[0.0, 1.0]` using `vDSP_vfltu16` + `vDSP_vsdiv`.
- **Scene-Linear ROI Restoration (`linearLightRestoration`):** Converts local `PlanarFloatROI` buffers into physical linear-light radiance using exact analytical transfer functions (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto / ROMM RGB`) or `ColorSync`/`vImage` linearized counterparts for custom ICC profiles before solving inpainting PDEs or Poisson blending, preventing dark gamma-space averaging halos.
- **Bit-Exact Outside-Mask Invariance (`applyRestoredROI`):** Composites `restored` back into `[UInt16]` using `featherAlpha`. Every pixel with `featherAlpha == 0` is **never written**, guaranteeing `outsideMaskDiffCount == 0`.

---

## 3. `Segmentation/` Subsystem (Zones, Hole Filtering & Passive LCD Protection)

All zones are stored as compact `RetouchZone` structs (`ZoneTypes.swift`) holding `BitMask` data strictly in local `rect` coordinates so multi-zone 24–60 MP sessions consume minimal RAM:

1. **`SubjectIsolator` (Apple Vision ANE + Filtered Hole Fill):**
   - Runs `VNGenerateForegroundInstanceMaskRequest` on a downscaled frame (`defaultMaxDimension = 1536`), applies joint bilateral matte refinement, fills **only** small enclosed interior holes (`<= max(192, 4% of foreground area)`) via `fillInteriorHoles` while skipping colored exterior cutouts (`meanChroma > 0.16` matching exterior background L1 RGB `< 0.18`), and erodes exterior boundaries slightly on high-res frames to drop bright chamfer rims.
2. **`MaterialZoneClassifier` (Automatic Zones + Passive Reflective LCD Protection):**
   - `RetouchSettings.autoDetectMaterialZones` defaults to `false` on single-material profiles (`fdmPrint`, `mattePlastic`, etc.) and `true` strictly on `.autoMaterial`, preventing dark matte plastic or black FDM housings from being misclassified as glass.
   - Dark glass detection requires smooth uniform low-coherence glass (`meanL <= 0.28`, `meanChroma <= 0.08`, `localStd <= 0.024`, `coherence < 0.34`) and caps digit protection at `<= 42%` of glass area (`minArea = 10` grid px).
   - **Passive Reflective LCD Protection (`detectPassiveLCDDigitProtectZone`):** Exposed cleanly for `DefectDetector.detect` whenever `textProtectionStrength >= 0.40` and `max(width, height) >= 768` without emitting material overrides. Uses a `bgMeanL >= 0.14` luminance floor with opposing-background uniform stroke verification, morphological closing + hole fill (`lcdGrown`), and keeps major dark strokes (`area >= 8`) plus nearby small decimal dots, `%` slashes, and degree symbols (`area >= 2` within `24` grid px) so passive LCD readouts remain untouched under every profile.
3. **`AutoBrushSelector` (CIE Lab + Sobel Geodesic Auto Brush):**
   - Interactive Auto Mask (`A`) and Protect (`P`) brushes executing edge-aware geodesic region growing in CIE L\*a\*b\* + Sobel gradient space inside a bounded stroke ROI (`maxWorkingGridDim = 640`), supporting additive and `⌥`-subtract strokes.
4. **`SAM2ZoneSegmenter` (Optional `SAM 2.1 Tiny` Core ML):**
   - Actor managing `apple/coreml-sam2.1-tiny` (`ImageEncoder`, `PromptEncoder`, `MaskDecoder`, `1024x1024` BGRA input) with per-buffer embedding caching, `MLComputeUnits.all`, and automatic idle unloading (`S` key click-to-segment).

---

## 4. `v0.6.0` `DustSegANE` (`ConvNeXt_Small_UNet`), Fast Caching & Daily Series Calibration

1. **`DustSegANE` (`ConvNeXt_Small_UNet` GroupNorm / LayerNorm, `93.1%` ANE):**
   - Fixed-shape `[1, 6, 512, 512] -> [1, 4, 512, 512]` FP16 `MLProgram` (`107.8 MB`) verified at **`637 / 684` ops (`93.1%`) on the Apple Neural Engine** (`47` GPU, **`0` CPU** via `MLComputePlan`).
   - **Architecture (`scripts/train_dustseg_v4.py`):**
     - **Encoder:** ImageNet-22K/1K pretrained **`convnext_small.fb_in22k_ft_in1k`** (`timm`, 4-stage hierarchical ConvNeXt blocks with depthwise `7×7` convolutions and `LayerNorm2d`) expanded cleanly on stem conv (`3 -> 6` channels for CIE `L*` 2D residual, `0°…180°` tangent residual, and Sobel magnitude) with **`GroupNorm` decoder blocks (zero `BatchNorm`)** and a parallel full-resolution `512×512` detail stem.
   - **Diagonal Hair Tolerance & Macro-Bevel Invariants (`DefectDetector.swift`):**
     - Zhang-Suen thinning foreshortens `45°` diagonal thin hairs (`aspectRatio >= 2.3`), so thin curvilinear strands (`meanWidth < 6.8 && circularity < 0.35`) retain `.hairOrLint` routing, while non-smudge blobs `>= 550 px` with bounding-diagonal thickness `area / hypot(w, h) >= 6.8 px` are vetoed cleanly as molded seams, wall rims, or corner highlights without touching speckles (`< 550 px`) or curved hairs (`<= 4.9 px`).
   - **Scale-Gated Dual-Scale Context (`DustSegANEDetector.swift`):**
     - Runs a bounded `0.5x` (`<= 960 px`) context pass when `max(activeRect.width, activeRect.height) >= 768`; context defect lifting is gated to `ctxScale >= 0.35` so downsampled large-frame cutouts never trigger false specks, while global `protect` operates across all scales.
2. **`QuantizedProbabilityCache` (`4 B/px`) & `SessionCalibrationAdapter`:**
   - `QuantizedProbabilityCache` packs `[0, 1]` ANE maps into `4 × [UInt8]` arrays over `activeRect` (`4 bytes/pixel` — 4× smaller than `Float32` maps) while `CachedDetectionCandidate` preserves post-detection feature scalars & halos. Adjusting sensitivity sliders, `confidenceAutoThreshold`, or defect-type toggles runs `RetouchSession.rethresholdFromCache(settings:)` in **`< 50 ms`** with zero ANE re-execution.
   - `SessionCalibrationAdapter` extracts 10 normalized morphology/ANE/shield features (`CalibrationFeatureVector`) from user-rejected candidates, approved uncertain candidates, and manual tool edits, fitting a lightweight pure-Swift L2-regularized logistic calibration (`SessionCalibrationWeights`, strictly bounded `[-0.22, +0.22]`, `< 15 ms`, serialized in `RetouchSettings`).
   - `MaskProcessor.hairTraceMask` adds a **single-click bidirectional (`±140 px`) geodesic ridge tracer** along local structure-tensor orientations with polarity consistency so hovering hairs can be traced cleanly from one click.

---

## 5. `v0.7.0` Restoration Precision, Zero Clean-Neighbor Collateral & Incremental Preview

- **Zero Clean-Neighbor Collateral & Single-Pass `HaloRefiner`:**
  - `DefectCandidate.isHaloRefined` prevents double halo growth across `DefectDetector` and `RestorationRouter`.
  - `HaloRefiner` adds a clean-annulus **structure-tensor tangent reference** (`bgSigma > 0.012`), tightens edge/text shield barriers to `0.35`, removes unconditional dark-ground feather bloat, and `RestorationRouter` keeps automatic candidates strictly bounded to `refinement.coreBoolMask` (`featherAlpha` never expands `combinedMask` into clean neighbors).
  - `estimateLocalDefocusSigma` verifies true defect edge decay and background gradient support before triggering high-sigma defocus expansion, preventing false bokeh expansion on clean 16-bit ramps.
  - Fractional blending (`intensity < 1.0`, manual feathered brushes, and region masks) executes in **scene-linear light** (`blendFractionalInLinearLightIfNeeded`) via `ColorSpaceManager` before delinearizing to `ImageBuffer16`.
- **`FrequencySelectiveInpainter` (Seiler & Kaup IEEE TIP 2015 via `vDSP_fft2d_zop`):**
  - Solves Hermitian sparse 2D DFT reconstruction in power-of-2 (`32×32` / `64×64` + confidence-ordered overlapping `32×32` progressive tiles) without inner-loop FFTs, solving exact 2×2 conjugate Gram steps and enforcing a 4-neighbor geodesic edge barrier (`edgeShield` / `textShield` / raw RGB step) for near-edge dust/lint without cross-border bleed.
- **Upgraded Classical Inpainters & Evidence-Driven `RestorationRouter`:**
  - **`PoissonBlender.seamlessHeal`:** Georgiev / Pérez exact Dirichlet gradient-domain Red-Black SOR solver eliminating constant donor exposure offsets while keeping `!coreMask` bit-identical.
  - **`PatchTextureInpainter`:** Upgraded to **Criminisi confidence × boundary isophote priority**, **Top-3 Boltzmann-weighted donor aggregation** + `±1 px` phase refinement, `PoissonBlender.seamlessHeal` boundary integration, noise-gated synthesis (`stdDev > 0.0012`), and crispness parity (`1.00×` target Laplacian, capped `<= 0.35`, zero `1.12×` unsharp overshoot).
  - **`HarmonicInpainter` & `DirectionalLayerInpainter`:** Outer `1 px` clean-ring boundary filtering prevents Biharmonic Phase 2 inward halo bowls; horizontal runs guard `[0]` taps against `1 px` dust skirts and omit fake grain on smooth/noise-free ramps.
  - **`RestorationRouter.selectAlgorithm`:** Routes `isNearProtectedBoundary` (`edgeShield > 0.35`, `textShield > 0.35`, or sharp ring contrast step `> 0.24`) and small non-glass specks (`area <= 36`) to `.frequencySelective`, FDM filaments (`.hairOrLint`) to `.directional`, periodic anisotropic FDM specks (`<= 650 px`) and non-FDM curved hairs to `.patchTexture`, and complex/large spans to `.patchTexture` / `.frequencySelective`.
- **Incremental Dirty-Rect Display Preview (`RetouchSession.updateDisplayPreview(in:)`):**
  - Instead of re-downsampling the entire 10–60 MP `workingBuffer` after localized interactive edits (Spot Heal, Brush, Eraser, Hair Trace, candidate toggle `setCandidateEnabledAndRestore`, Undo/Redo), `RetouchSession` maps `dirtyRect` into the cached display buffer (`cachedDisplayPreview`), temporarily nils the tuple to avoid copy-on-write duplication, and blits only the dirty rectangle via `blitDownscaledRegion(...)`.
  - Measured at **`0.21–0.58 ms`** on `3840x2560` (`< 30 ms` target) and verified **bit-for-bit identical** to a full-buffer rebuild.

---

## 6. `v0.8.0` Mask-Free Workflow, Shadow-Aware Hair Removal & Hybrid Recall Upgrade

- **Mask-Free Interactive Startup vs. Full-Auto Batch & Headless CLI Separation:**
  - `MaterialProfile.defaultSettings` and `RetouchSettings.init` set `autoIsolateOnOpen = false`, `autoIsolateSubject = false`, and `autoDetectMaterialZones = false`, so interactive GUI frames always start clean with zero auto-masks.
  - `RetouchSession.setZoneKind(id:kind:)` supports live zone reclassification (`Object`, `FDM Surface`, `Plastic`, `Brushed Metal`, `Glass / Display`, `Protect`) with undo/redo.
  - `BatchSheetView` (`batchFullAutoForUntouched`, `⌥⇧⌘E`) and `AppViewModel.startRecipeBatch` classify frames via `hasExplicitUserEdits(for:)`: untouched frames use `AppViewModel.fullAutoSettings` (`autoIsolateSubject = true`, `autoDetectMaterialZones = true`, `useZoneMasking = true`, `.hybrid`), while edited frames replay user zones/masks/overrides verbatim. Headless CLI `--profile autoMaterial` mirrors full-auto zone isolation (overridable via `--no-auto-subject` / `--no-auto-zones`).
- **`HairMaskRefiner` + `RibbonHairInpainter` + 4-Scale `HairDetector`:**
  - `HairDetector.extendedScales` (`[1.0, 2.0, 3.2, 4.5]`) activates on high-resolution frames (`>= 1024 px` with `defocusDustSensitivity >= 0.45`, `>= 2048 px`, or high-recall mode), capturing wider defocused lint strands while avoiding small synthetic text/barcode false positives.
  - `HairMaskRefiner.refineHairMask` expands `.hairOrLint` masks orthogonally across both core width (`0.8 px/step`, up to `2 px`) and one-sided opposite-polarity drop-shadow skirts (`up to 4 px`), stopping strictly at `edgeShield`/`textShield` guards; `bridgeHairFragments` reconnects collinear fragments within `3–14 px` and `<= 28°`.
  - `RibbonHairInpainter` routes `.hairOrLint` and manual `Hair Trace` (`L`) masks (`<= 220 px` span / `<= 4000 px` or tiled Voronoi `48×48` for mega-strands) through direct `FrequencySelectiveInpainter`, Criminisi `PatchTextureInpainter`, or orthogonal harmonic + sensor-noise ribbon synthesis, leaving pixels outside the refined mask bit-exact.
- **Tightened `.hybrid` Dust & Hair Recall (`DefectDetector.swift`):**
  - Tightened `isJointSubThresholdDust` (`aneMaxDust >= 0.36`, `dustPolZ >= 2.5`, `dustPolAmp >= 0.020`, shield guards), `isJointSubThresholdHair`, `jointAneBoost`, ANE-gated `0.5×` coarse soft-dust Pass B rescue, and ANE-corroborated `Sample Dust` (`K`) calibration; `isUltraCleanHairCandidate` enforces `area >= 8` to prevent single-character stroke FPs.
  - Offline RAM-bounded (`<= 923 MB` RSS) `DustSegANE_v8` fine-tuning (`scripts/train_dustseg_v4.py --freeze-encoder`) was evaluated via the strict Pre-FT vs Post-FT real-macro holdout gate and rejected (`DustR 0.081 vs 0.2762`), keeping the proven `v0.6.0` `ConvNeXt_Small_UNet` (`93.1%` ANE) weights.

---

## 7. `v1.0.0` Studio UX Polish, Smart Silent Auto Mode & Non-Blocking HIG GUI (`DustGoneApp`)

- **Silent `smartAutoForeground` (`RetouchTypes.swift`, `DefectDetector.swift`):**
  - `RetouchSettings.smartAutoForeground` defaults to `true` strictly on `.autoMaterial` (`sensitivity: 0.56`, `hairSensitivity: 0.72`, `confidenceAutoThreshold: 0.75`, `textProtectionStrength: 0.85`). When `zones` contains no explicit non-protect user zone and `max(width, height) >= 768`, `DefectDetector` silently isolates foreground subject + classifies material/LCD zones internally while keeping `session.zones` empty (`[]`) — matching zoned batch recall/speed without cluttering the GUI.
- **Strict Overlay Isolation, Viewport-Clamped Split & Schema `v2` Persistence (`PhotoCanvasNSView.swift`, `AppViewModel.swift`):**
  - Zone overlays render **only** when `showZoneOverlay == true` (never forced by active zone brushes) and are completely suppressed in `.splitBeforeAfter`, `.original`, and Hold-`\` Before preview.
  - `splitReferenceRect(for:)` intersects `imgRect` with `bounds` so the draggable `< >` Split divider, handle, and `BEFORE`/`AFTER` pills remain visible and interactive across `Fit`–`800%` zoom, paired with `.resizeLeftRight` hover cursor feedback.
  - `WindowKeyMonitorView` matches physical ANSI keycodes in addition to characters so single-key shortcuts (`V/J/L/B/E/K/A/P/S/H/M/Z/N/[/]/\`) behave identically in RU and EN keyboard layouts.
  - `ImageEditState.currentSchemaVersion = 2` ignores legacy pre-`v1.0` disk session caches containing old auto-zones.
- **2-Column `NavigationSplitView` + Trailing `HSplitView` Inspector (`MainWorkspaceView`, `InspectorView`):**
  - Primary inspector focuses on Mode, `Auto (Recommended)` profile, 3 daily sliders (`Sensitivity`, `Intensity`, `Brush Size`), Defect Types, and explicit Zones; secondary/research sliders and `DetectorBackend` live inside collapsed `Advanced Settings` (`13/13` verified `NSThemeFrame.hitTest(_:)` controls across `GUIRunner` and `WindowGroup`).
- **Zero-Storm `PhotoCanvasNSView` (`PhotoCanvasAppKitView`):**
  - Caches zoom metrics inside `PhotoCanvasAppKitView` and its `Coordinator`, diffs every property in `updateNSView`, and gates `pulseTimer` strictly on active visible uncertain overlays, eliminating idle SwiftUI/AppKit rebuild storms (`idleUpdateNSViewCount == 0` over 500 ms).
  - `clipsToBounds = true`, `layer?.masksToBounds = true`, and `clampedPanOffset(_:scale:)` clamp zoomed frames (`Fit`–`800%`) cleanly inside the canvas stage.
- **`ImageEditState`, `ExportRecipe`, `BatchQueueManager`, `DustGoneCLI` & `MCPServer`:**
  - Compact `Codable` per-image recipes, `{name}` / `{profile}` / `{counter}` export templates with `wouldOverwriteSource` refusal, adaptive `ResourceGovernor` concurrency, single-binary CLI (`analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `bench-restore`, `dump-proposals`, `doctor`, `mcp`), and live `--gui-functional-test` + `--capture-ui-screenshots` automation.

---

## 8. `v1.1.0` Smudge & Slight-Defocus Pipeline (`SmudgeInpainter`, 4-Quadrant `HaloRefiner`, Fast `2×` `detectSmudges`)

- **Texture-Preserving Scene-Linear `SmudgeInpainter`:**
  - `SmudgeInpainter.inpaint` reconstructs the low-frequency substrate from clean `!mask` pixels using `ROIOps.normalizedGaussianBlur` + pure Laplace PDE (`useBiharmonicRefinement: false`, honoring the Maximum Principle so partial masks never extrude into bright interior domes), extracts zero-dome high-frequency detail (`hfRaw - dome`) when surface micro-texture survives inside the haze (`ratioHF`), blends seamlessly via `PoissonBlender.seamlessHeal` (`maxIterations: 340`), falls back to `PatchTextureInpainter` for opaque foreign blotches, and enforces bit-exact `!mask` pixel preservation.
- **4-Quadrant `HaloRefiner.estimateEffectiveDefocusSigma` & Soft Routing:**
  - Evaluates 4-quadrant directional uniformity (`>= 3/4` quadrants positive, `posFrac >= 0.60`, monotonic radial decay) on `r1`/`r2` outer rings (`edgeShield <= 0.25`) so isotropic defocused PSF specks capture their soft skirts (`sizeCap <= 7.0`, edge stop `0.22`) without inflating asymmetric macro chamfers.
  - `HaloRefiner.refineCandidateMask` uses wider clean annuli and `sizeCap <= 10.0` for `.smudge` candidates, while `RestorationRouter` routes `.smudge` to `SmudgeInpainter` and low-HF defocused specks (`effDefSigma >= 1.45 && hfStd < 0.0055`) to `.frequencySelective`.
- **Compact Defocused Dust Guard (`DefectDetector.swift`):**
  - Compact round blurred specks (`aspectRatio < 1.65`, `circularity >= 0.55` or `bboxFill >= 0.52`, `maxSpan <= 15`, `area <= 115`) avoid false `.hairOrLint` routing in both `evaluateTileCandidate` and Hybrid Path 1.
- **`2×` Grid `SpecializedDetectors.detectSmudges` & Clutter Veto:**
  - Runs CIE `L*` + `(a*, b*)` band-pass filtering against `4×` wide blurs, 4-axis bilateral checks, and BFS strictly on the `2×` grid (`+0.22 s` stage overhead on 24 MP), enforcing structural shield caps, interior roughness/surround-flatness (`meanGradOut <= 0.015`, `meanGradIn <= 1.35 * meanGradOut + 0.014`), and a **per-tile clutter veto** (`<= 6` components and `<= 4%` tile area) paired with `isVerifiedSmudge` (`smudgeMask` confirmed-only ANE bypass in `.hybrid`).

---

## 9. `v1.2.0` Performance, Curved Dark-Hair Rescue & Studio UX

- **Parallel Tile Pipeline & Flat Fusion (`DefectDetector.swift`, `DustSegANEDetector.swift`, `QuantizedProbabilityCache.swift`):**
  - Parallelizes per-tile specialized detection, `localSigma`, `HairDetector`, destriping, and top-hat stages across bounded worker groups while replacing dynamic `[tIdx]` hash-map lookups in fusion/CCL loops with direct flat arrays, cutting warm 24 MP `fusionAndCCL` from `3,059.0 ms` to `220.1 ms` (`13.9×`) and total wall time `1.47×` with identical detections and `0` outside-mask diffs.
- **Texture-Shield Flank Persistence & Isolated Curved Dark-Hair Rescue (`ProtectionMaps.swift`, `DefectDetector.swift`):**
  - `ProtectionMaps.computeTextureShield` computes O(1) `boxFilter(radius: 2)` weighted gradient energy (`eFine`) and verifies texture persistence along perpendicular flanks (`d = 11, 15, 19`), preventing smooth-surface curved dark hairs (`textureShield < 0.05`) from being misclassified as periodic ridges.
  - `DefectDetector` adds an isolated `dhMask` curved dark-hair pass (with straight-seam suppression `isRulerStraightDarkSeam` and ANE endpoint stub absorption) so curved dark hairs connect end-to-end (`41.84 dB`, `6/6`) without letting structural seams swallow nearby compact specks (`neg_dark_seams_engraving = 0` FPs).
- **Canvas Defect Navigation & One-Click `Smudge Spot` (`MainWorkspaceView.swift`, `PhotoCanvasNSView.swift`, `MaskProcessor.swift`, `RetouchSession.swift`):**
  - Adds reading-order defect navigation (`Tab` / `Shift+Tab`, `X` toggle enabled) with canvas focus synchronization and one-click `Smudge Spot` (`O`, `MaskProcessor.smartSmudgeSpotMask` -> `SmudgeInpainter` with ROI Undo/Redo), keeping `InspectorView.swift` clean.
