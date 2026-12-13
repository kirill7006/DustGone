# DustGone Architecture (`v0.5.0`)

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
│  │                       DustSegANEDetector (v3 ResNet34-UNet +         │
│  │                       512x512 Detail Stem, scale-gated context),     │
│  │                       DustPatchClassifier (Stage 2 ANE Cascade)      │
│  ├── MaskProcessing/     MaskProcessor (EDT dilation, tools),           │
│  │                       HaloRefiner v2 (defocus-scaled PSF/USM hull)   │
│  ├── Restoration/        RestorationRouter, PoissonBlender,             │
│  │                       DirectionalLayerInpainter v2 (0°…180°),        │
│  │                       DirectionalInpainter (RK2 streamline),         │
│  │                       HarmonicInpainter, TeleaInpainter,             │
│  │                       NavierStokesInpainter, PatchTextureInpainter   │
│  │                       (PatchMatch v2), SensorNoiseModel,             │
│  │                       LaMaInpainter, MicroInpaintInpainter (opt-in)  │
│  ├── Diagnostics/        ANEDiagnostics (macOS 15+ MLComputePlan audit) │
│  ├── Pipeline/           RetouchSession (actor, dirty-rect preview),    │
│  │                       ExportRecipe, BatchQueueManager                │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/     QualityEvaluator (eval metrics & integrity)    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ bundled & optional Core ML resources
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Bundled:   DustSegANE.mlmodelc (v3, 98.6% ANE) + DustClassifierANE      │
│ Optional:  SAM2_1Tiny/*.mlmodelc, LaMaFP32.mlmodelc, MicroInpaintANE    │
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

## 4. `v0.5.0` `DustSegANE v3` & ANE-Primary `.hybrid` Detection Pipeline

1. **`DustSegANE v3` (`DustSegResNet34UNet + Full-Res 512x512 Detail Stem`, 98.6% ANE):**
   - Fixed-shape `[1, 6, 512, 512] -> [1, 4, 512, 512]` FP16 `MLProgram` verified at **`140 / 142` ops (`98.6%`) on the Apple Neural Engine** (`2` GPU, `0` CPU via `MLComputePlan`).
   - **Architecture (`scripts/train_dustseg_v3.py`):**
     - **Encoder:** ImageNet-pretrained `ResNet34` backbone with `3 -> 6` channel `conv1` expansion (preserving RGB filters in `ch0..2` and luminance-projected edge filters in `ch3..5`).
     - **Parallel Full-Resolution `512x512` Detail Stem:** `Conv3x3 -> BN -> ReLU -> ResBlock -> DilatedConv3x3(d=2) -> BN -> ReLU` preserving 1–2 px sub-resolution pinpoint specks directly into the final `512x512` merge (`concat([up1, detail512]) -> ResBlock(48) -> Conv1x1(4)`).
   - **Tensor Contract (`[v4-dustseg-spec]`):** `ch0..2` sRGB R/G/B; `ch3` CIE `L*` 2D local residual; `ch4` CIE `L*` `0°…180°` `LocalTangentField` 1D tangent median residual; `ch5` Sobel gradient magnitude of CIE `L*`.
   - **Scale-Gated Dual-Scale Context (`DustSegANEDetector.swift`):**
     - Runs a bounded `0.5x` (`<= 960 px`) global context pass when `max(activeRect.width, activeRect.height) >= 768` (leaving single `512x512` tiles untouched).
     - In `fuseDualScaleMaps`, computes `ctxScale = min(scaleX, scaleY)`. Context defect lifting (`liftB`, `liftD`, `liftH`) is **strictly gated to `ctxScale >= 0.35`** (true `~0.5x` multi-scale context for bokeh dust and long hairs), while setting `liftB = liftD = liftH = 0` at large-image downsampling (`ctxScale < 0.35`, e.g., `24 MP` `0.085x`) so structural cutouts and vent holes are never misinterpreted as pseudo-dust, while global context `protect` (`outP`, `natDamp`) remains active at all scales. Crisp native specks (`nDef >= 0.50 && nP < 0.25 && cP < 0.78`) resist mild context border spillover (`cProtEff = cP * 0.55`).
     - Uses a smooth, continuous sensitivity-calibrated `confidence` curve (`adjCore = coreScore + (sens - 0.60) * 0.14`, mapping `>= 0.43 -> 0.78..0.98` and `< 0.43 -> 0.46..0.76`) with zero dead-zone cliff.
2. **ANE-Primary `.hybrid` Fusion (`DefectDetector.swift`):**
   - Runs a full 8-connected ANE hysteresis flood-fill over `coreRect` (`aneHystActive`) inside `detectInTile`, skipping legacy classical `dustQueue` growth and 1-px `rim` dilation so `DustSegANE` boundaries remain crisp (`PixF1` `0.296–0.368` on `v5_test_bench`), while preserving `isUltraCleanCompact` (`bgNoise < 0.002`, zero-shield high-contrast micro-specks) and a tight zero-shield high-contrast textured exception.
   - `finalizeCandidates(useDenseANEFusion: true)` promotes `isConfidentANE` (with periodic-ridge wave rejection) and `isUltraCleanCompactSpeck`, dropping noisy classical leftovers while retaining `LocalTangentField` (`0°…180°`), `DefocusMap`, and `DustClassifierANE` (`130.8K` Stage 2 patch scores).

---

## 5. Restoration & Incremental Preview (`RetouchSession`)

- **`HaloRefiner v2` (`MaskProcessing`):** Fits a local clean-annulus plane $B(x,y)$ and MAD $\sigma_{\text{bg}}$, clamps `3×3` neighbor residuals (`<= 2.5 * residualMag[idx]`) so boundary smoothing remains monotonic across sensitivity steps, and scales radial PSF/USM capture proportionally to `localDefocusSigma`.
- **`DirectionalLayerInpainter v2`, `PatchMatch v2`, `PoissonBlender`, `SensorNoiseModel`:** Clean-donor `0°…180°` rotated layer-line interpolation, multi-scale `vDSP_distancesq` patch synthesis, screened Red-Black SOR Poisson blending in scene-linear Float32, and signal-dependent Poisson-Gaussian grain matching. (`MicroInpaintANE` remains opt-in only via `--allow-micro-inpaint`.)
- **Incremental Dirty-Rect Display Preview (`RetouchSession.updateDisplayPreview(in:)`):**
  - Instead of re-downsampling the entire 10–60 MP `workingBuffer` after localized interactive edits (Spot Heal, Brush, Eraser, Hair Trace, candidate toggle `setCandidateEnabledAndRestore`, Undo/Redo), `RetouchSession` maps `dirtyRect` into the cached display buffer (`cachedDisplayPreview`), temporarily nils the tuple to avoid copy-on-write duplication, and blits only the dirty rectangle via `blitDownscaledRegion(...)`.
  - Measured at **`0.21–0.58 ms`** on `3840x2560` (`< 30 ms` target) and verified **bit-for-bit identical** to a full-buffer rebuild.

---

## 6. Studio Architecture & Non-Blocking macOS 27.2.1 HIG GUI (`DustGoneApp`)

- **2-Column `NavigationSplitView` + Native `.inspector(isPresented:)` (`MainWorkspaceView`, `InspectorView`):**
  - Drag-and-drop `.onDrop` modifiers are scoped strictly to `sidebarGallery` and `centerCanvasStage` (never wrapping `.inspector`), ensuring SwiftUI's trailing inspector controls never get occluded on macOS `27.2.1`.
  - All inspector and batch dropdowns use `.pickerStyle(.menu)` (`NSPopUpButton` backed); `zoneRow` / `candidateRow` selection taps are bound to text/icon areas rather than parent containers so embedded visibility/invert/material controls receive direct AppKit hits (`17/17` verified via `NSView.hitTest(_:)`).
  - Zone and candidate actions remain enabled during background processing; `scheduleSettingsReapply` avoids setting `isProcessing = true` before its debounce sleep and verifies task generation in `defer` guards so cancelled debounces never wedge `isBusy`.
- **Zero-Storm `PhotoCanvasNSView` (`PhotoCanvasAppKitView`):**
  - Caches zoom metrics inside `PhotoCanvasAppKitView` and its `Coordinator`, diffs every property in `updateNSView`, and gates `pulseTimer` strictly on active visible uncertain overlays, eliminating idle SwiftUI/AppKit rebuild storms (`idleUpdateNSViewCount == 0` over 500 ms).
  - `clipsToBounds = true`, `layer?.masksToBounds = true`, and `clampedPanOffset(_:scale:)` clamp zoomed frames (`Fit`–`800%`) cleanly inside the canvas stage.
- **`ImageEditState`, `ExportRecipe`, `BatchQueueManager`, `DustGoneCLI` & `MCPServer`:**
  - Compact `Codable` per-image recipes, `{name}` / `{profile}` / `{counter}` export templates with `wouldOverwriteSource` refusal, adaptive `ResourceGovernor` concurrency, single-binary CLI (`analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `dump-proposals`, `doctor`, `mcp`), and live `--gui-functional-test` + `--capture-ui-screenshots` automation.
