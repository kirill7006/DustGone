# DustGone Architecture (`v0.4.0`)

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
│  │                       DefectDetector (Stage 1 & Hybrid Fusion),      │
│  │                       DustSegANEDetector (v2 [1,6,512,512] U-Net),   │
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
│  ├── Pipeline/           RetouchSession (actor), ExportRecipe,          │
│  │                       BatchQueueManager (per-item ImageEditState)    │
│  ├── ResourceManagement/ ResourceGovernor, PreviewCache (<= 128 MB LRU) │
│  └── QualityControl/     QualityEvaluator (eval metrics & integrity)    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ bundled & optional Core ML resources
┌───────────────────────────────▼─────────────────────────────────────────┐
│ Bundled:   DustSegANE.mlmodelc (v2, 94.5% ANE) + DustClassifierANE      │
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

## 3. `Segmentation/` Subsystem (Zones & Masks)

All zones are stored as compact `RetouchZone` structs (`ZoneTypes.swift`) holding `BitMask` data strictly in local `rect` coordinates so multi-zone 24–60 MP sessions consume minimal RAM:

1. **`SubjectIsolator` (Apple Vision ANE):**
   - Runs `VNGenerateForegroundInstanceMaskRequest` on a downscaled frame (`defaultMaxDimension = 1536`), refines boundaries, fills interior holes, and emits a `.subjectAuto` inclusion zone excluding wooden tables, cloth backdrops, and studio sweeps.
   - Controlled by `autoIsolateOnOpen` (enabled by default in `.autoMaterial` and standard profiles).
2. **`MaterialZoneClassifier`:**
   - Analyzes the image (or isolated subject ROI, `defaultMaxAnalysisDimension = 1024`) using luminance, chroma, local standard deviation, and structure-tensor periodicity/orientation to emit typed material inclusion zones:
     - `.materialFDM` (`fdmDark` / `fdmLight` override + estimated `dominantAngleDeg`)
     - `.materialPlastic` (`mattePlastic` / `glossyPlastic` override)
     - `.materialGlass` (`glassDisplay` override)
     - `.protect` (`Display Digits Protect` mask automatically shielding high-contrast LCD numerals, silkscreened text, and indicators inside glass/bezel zones).
   - Powers the `autoMaterial` profile (`Auto Material by Zone`) which routes each zone to its matched material detector/restorer automatically.
3. **`AutoBrushSelector` (CIE Lab + Sobel Geodesic Auto Brush):**
   - Interactive Auto Mask (`A`) and Protect (`P`) brushes executing edge-aware geodesic region growing in CIE L\*a\*b\* + Sobel gradient space inside a bounded stroke ROI (`maxWorkingGridDim = 640`), supporting additive and `⌥`-subtract strokes.
4. **`SAM2ZoneSegmenter` (Optional `SAM 2.1 Tiny` Core ML):**
   - Actor managing `apple/coreml-sam2.1-tiny` (`ImageEncoder`, `PromptEncoder`, `MaskDecoder`, `1024x1024` BGRA input) with per-buffer embedding caching, `MLComputeUnits.all`, and automatic idle unloading (`S` key click-to-segment).

---

## 4. `v0.4.0` Universal Detection Subsystem (`LocalTangentField`, `DefocusMap`, `DustSegANE v2`)

DustGone supports three selectable `DetectorBackend` modes (`hybrid` default, `classicalPhysics`, `denseANE`), bounded strictly to active inclusion zones and clipped against `.protect` zones:

1. **`LocalTangentField` (`0°…180°` Structure Tensor + Perceptual CIE `L*`):**
   - Computes perceptual CIE `L*` normalized to `[0, 1]` via fast `4096`-entry sRGB-linear and `8192`-entry Lab transfer LUTs (`computeCIELStar`).
   - Evaluates a full `0°…180°` structure tensor over `L*`, outputting per-pixel unit tangents `(tx, ty)`, orientation coherence `((lambda+ - lambda-) / (lambda+ + lambda-))^2`, `thetaDeg` in `[0, 180)`, Sobel gradient magnitude `sobelGradMag`, and 1D tangent-aligned median residuals (replacing axis-aligned horizontal-only row residuals so diagonal brushed metal, curved FDM layers, leather grain, and fabric weaves are modeled uniformly at any angle).
2. **`DefocusMap` & Out-of-Focus Bokeh Pipeline:**
   - Runs multi-scale gradient-energy probe ratios (`sigma = 1.5`, `3.2`) downsampled `2x` when larger than `384 px` (`estimateScale`) to estimate per-pixel optical blur `sigmaBlur` in `[0.5, 10.0]` and `isDefocusedMask` (`sigmaBlur >= defocusedThreshold`, eroded `14 px` away from sharp silhouettes).
   - Drives `defocusDustSensitivity` multi-scale LoG/DoG soft-speck & blurred-hair proposals inside defocused interiors while passing `localDefocusSigma` into `HaloRefiner v2`.
3. **`DustSegANEDetector` (`DustSegANE.mlmodelc` v2, 94.5% ANE):**
   - Fixed-shape `[1, 6, 512, 512] -> [1, 4, 512, 512]` FP16 U-Net running on Apple Neural Engine (`69/73` ops ANE, `4` GPU, `0` CPU via `MLComputePlan`).
   - **v2 `[v4-dustseg-spec]` Tensor Contract:**
     - `ch0..2`: sRGB R, G, B in `[0, 1]`
     - `ch3`: CIE `L*` 2D local residual `clamp((lStar - median15(lStar)) * 4.0 + 0.5, 0, 1)`
     - `ch4`: CIE `L*` `0°…180°` `LocalTangentField` 1D tangent median residual `clamp((lStar - tangentMedian19(lStar, tx, ty)) * 4.0 + 0.5, 0, 1)`
     - `ch5`: Sobel edge/gradient magnitude of CIE `L*`
   - Outputs `brightDust`, `darkDust`, `hair`, and `protect` probability maps tiled with Hann-window blending (`tileStride = 448`) and early zone-mask tile skipping.
4. **`SpecializedDetectors` & `DefectDetector` (`.hybrid` Fusion + `Sample Dust`):**
   - `SpecializedDetectors` provides 16-bit Float32 tangent-aligned FDM/brushed detectors (`estimatedLayerAngleDeg`, `layerCoherence`), smooth plastic, and glass/display detectors, plus geodesic hair-tip tracking (`enableHairTipTracking`).
   - `DefectDetector.sampleDustCalibration(at:)` powers the interactive Sample Dust eyedropper (`K`), probing local CIE `L*`, tangent Z-score, and ANE score to boost sensitivity and promote missed specks.

---

## 5. `HaloRefiner v2`, `DirectionalLayerInpainter v2`, `PatchMatch v2` & `MicroInpaintInpainter` A/B Outcome

1. **`HaloRefiner v2` (`MaskProcessing`):** Fits a local clean-annulus plane $B(x,y)$ and MAD $\sigma_{\text{bg}}$, radially expanding each core mask across Euclidean distance shells to capture soft optical PSF halos and 1–2 px USM rings while stopping strictly at `edgeShield` and `textShield`. Accepts `localDefocusSigma` from `DefocusMap` so soft out-of-focus bokeh defects expand and feather proportionally to optical blur `sigmaBlur`.
2. **`DirectionalLayerInpainter v2` (`Restoration`):** Operates across the full `0°…180°` (`(-90°, +90]`) range using `CIE L*` Scharr structure tensors (with exact zero-loss fast paths at `0°/180°` and `90°` via lossless transpose), rotates the ROI by `-layerAngleDeg` using strictly clean-donor Catmull-Rom bicubic / normalized bilinear resampling (`0` bleed from masked dust), interpolates masked runs with matched directional micro-texture, rotates back, and leaves outside-mask pixels bit-identical.
3. **`PatchTextureInpainter` (`PatchMatch v2`) vs `MicroInpaintInpainter` A/B Outcome:**
   - `PatchTextureInpainter` (`PatchMatch v2`) synthesizes multi-scale frequency-separated texture patches (`vDSP_distancesq`) inside `PoissonBlender` and `SensorNoiseModel`.
   - `MicroInpaintInpainter` (`MicroInpaintANE.mlmodelc`, `[1,4,128,128]` Float16, `100%` ANE) was benchmarked head-to-head against `PatchMatch v2` on `eval_v1` (18) and `test_v2` (24). `PatchMatch v2` outperformed `MicroInpaintANE` across PSNR (`11.533` vs `11.521` / `16.122` vs `15.991` dB), SSIM (`0.5319` vs `0.5229` / `0.7043` vs `0.6988`), $\Delta E_{00}$ (`16.624` vs `17.312` / `7.524` vs `7.731`), and seam jump ratio (`9.8105` vs `9.8466` / `1.2939` vs `1.3081`). `MicroInpaintANE` was therefore **excluded from the default `.app` bundle** and kept strictly opt-in (`--allow-micro-inpaint`).
4. **`DirectionalInpainter` (RK2 Streamline + Cubic Hermite) & `PoissonBlender`:** Double-angle harmonic orientation diffusion $(\cos 2\theta, \sin 2\theta)$ + forward/backward RK2 streamline tracing + screened Red-Black SOR Poisson solver $(\Delta - \lambda) u = \operatorname{div}(\nabla\text{base} + \nabla\text{hfDetail}) - \lambda\,\text{base}$.

---

## 6. Studio Architecture: `ImageEditState`, `ExportRecipe`, Batch Replay & Apple HIG GUI

- **`ImageEditState` & Per-Image Session Persistence (`Models/RetouchTypes.swift`, `Pipeline/RetouchSession.swift`, `AppViewModel.swift`):**
  - Compact `Codable` recipe storing `profile`, `mode`, `settings`, `zones`, `CandidateSpatialOverride`s (matched by UUID first, then spatial IoU/centroid), `recordedManualActions` (brush/eraser/spot/hair-trace strokes), `maskExpansion`, `restorationIntensity`, `allowML`, and `sampleDustSensitivityBoost`.
  - Saved synchronously in memory and on disk when switching gallery photos, allowing instant non-destructive switching and headless replay during batch export.
- **`ExportRecipe` & `BatchQueueManager` (`Pipeline/ExportRecipe.swift`, `Pipeline/BatchQueueManager.swift`):**
  - Non-destructive export presets supporting `16-bit TIFF` (`LZW`/`Uncompressed`/`PackBits`), `16-bit PNG`, and `JPEG`, optional `convertToSRGB`, three `ExportDestinationMode`s (`.subfolderNextToOriginal`, `.customFolder`, `.mirrorSubfolderTree`), `{name}` / `{profile}` / `{counter}` naming templates, `ExportCollisionPolicy` (`.appendNumericSuffix`, `.skipExisting`, `.overwritePreviousExport`), `ExportPostAction` (`.none`, `.revealInFinder`), and strict `ExportRecipeError.wouldOverwriteSource` refusal.
  - `BatchQueueManager` replays each item's `ImageEditState` under `ResourceGovernor` adaptive concurrency (`min(4, max(2, cores/2))` + Mach `phys_footprint` & thermal throttling).
- **Apple macOS HIG 2-Column `.splitView` + `.inspector` + `clipsToBounds` (`DustGoneApp`):**
  - `MainWorkspaceView`: 2-column `NavigationSplitView` (Sidebar Gallery with `All | Selected | Edited` filters + Detail Canvas Stage) paired with native trailing `.inspector(isPresented:)` (`InspectorView`), `.navigationTitle` / `.navigationSubtitle`, native window `.toolbar` (`.principal` View Mode segmented picker + `Spot Check` toggle; `.primaryAction` Zoom, Export, Export Queue, Inspector toggle), docked non-blocking `ExportQueuePanelView` drawer, and guarded `WindowKeyMonitorView` (never steals keystrokes from `NSTextView` / `NSTextField` or sheets).
  - `PhotoCanvasNSView`: Flipped AppKit `PhotoCanvasAppKitView` with `clipsToBounds = true`, `layer?.masksToBounds = true`, and `clampedPanOffset(_:scale:)` so zoomed-in frames (`Fit`–`800%`) never bleed into the toolbar, sidebar, or inspector; supports non-destructive `Spot Check` (`H`) high-contrast loupe preview, `Sample Dust` (`K`), fast triage (`N`/`Enter`/`Delete`), and hold-`\` Before view.
  - **`DustGoneCLI` & `MCPServer`:** Single executable (`dustgone`) supporting `analyze`, `mask`, `clean`, `batch`, `profiles`, `benchmark`, `dump-proposals`, `doctor`, and `mcp` (stdio JSON-RPC 2.0 with `autoMaterial`, `defocusDustSensitivity`, `enableHairTipTracking`, zones, backend, and protection parameters).
